//! Pure-Rust, zero-dependency audio synthesis, room acoustics, and spectral noise reduction:
//! - `synth`: signal & noise generator (`sine`, `square`, `triangle`, `sawtooth`, `whitenoise`, `pinknoise`, `brownnoise`, frequency sweeps)
//! - `reverb`: Schroeder/Freeverb stereo algorithmic reverb (8 damped combs + 4 allpasses + pre-delay)
//! - `echo`: multi-tap delay line with tail extension
//! - `delay`: per-channel sample/time delay
//! - `noiseprof` / `noisered`: STFT/iSTFT spectral-subtraction noise profiling and reduction

use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;

use crate::codec::decode_file;
use crate::dsp::{BiquadEffect, RateEffect};
use crate::effect::{parse_sox_position, Effect};
use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, FileFormatOptions, MAX_BUFFER_SAMPLES};
use crate::mel::{istft_f32, stft_complex_f32};
use crate::pipeline::AudioBuffer;
use crate::spectrogram::fft_radix2;
use crate::time_effects::{PitchEffect, TempoEffect};

// ============================================================================
// 1. synth
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SynthWave {
    Sine,
    Square,
    Triangle,
    Sawtooth,
    WhiteNoise,
    PinkNoise,
    BrownNoise,
}

impl SynthWave {
    fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "sine" | "sin" => Some(Self::Sine),
            "square" | "squ" => Some(Self::Square),
            "triangle" | "tri" => Some(Self::Triangle),
            "sawtooth" | "saw" => Some(Self::Sawtooth),
            "whitenoise" | "noise" | "white" => Some(Self::WhiteNoise),
            "pinknoise" | "pink" => Some(Self::PinkNoise),
            "brownnoise" | "brown" => Some(Self::BrownNoise),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SynthVoice {
    wave: SynthWave,
    freq_start: f64,
    freq_end: f64,
}

fn parse_synth_freq_spec(spec: &str) -> Result<(f64, f64)> {
    if let Some((a, b)) = spec.split_once('/') {
        let f1 = parse_hz_token(a)?;
        let f2 = parse_hz_token(b)?;
        Ok((f1, f2))
    } else {
        let f = parse_hz_token(spec)?;
        Ok((f, f))
    }
}

fn parse_hz_token(spec: &str) -> Result<f64> {
    let (num, mult) = if let Some(s) = spec.strip_suffix('k') {
        (s, 1000.0)
    } else if let Some(s) = spec.strip_suffix('K') {
        (s, 1000.0)
    } else {
        (spec, 1.0)
    };
    let v: f64 = num
        .parse()
        .map_err(|_| CoreError::InvalidInput(format!("invalid synth frequency '{spec}'")))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(CoreError::InvalidInput(format!(
            "synth frequency must be positive finite Hz, got '{spec}'"
        )));
    }
    Ok(v * mult)
}

/// Deterministic XorShift64* PRNG for reproducible noise synthesis.
struct SynthRng(u64);

impl SynthRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[inline]
    fn next_uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        // Map top 53 bits to [-1.0, 1.0]
        let u = ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u * 2.0 - 1.0
    }
}

/// SoX-compatible `synth [length] [type [freq[/freq2]]]...` signal and noise generator.
pub struct SynthEffect {
    length_spec: Option<String>,
    mix_with_input: bool,
    voices: Vec<SynthVoice>,
}

impl SynthEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut idx = 0usize;
        let mut length_spec = None;
        let mut mix_with_input = false;

        if let Some(first) = args.first() {
            if SynthWave::parse(first).is_none()
                && first != "mix"
                && first != "create"
                && first != "mod"
            {
                length_spec = Some(first.clone());
                idx = 1;
            }
        }

        let mut voices = Vec::new();
        while idx < args.len() {
            let tok = args[idx].as_str();
            if tok == "mix" {
                mix_with_input = true;
                idx += 1;
                continue;
            }
            if tok == "create" {
                mix_with_input = false;
                idx += 1;
                continue;
            }
            let Some(wave) = SynthWave::parse(tok) else {
                return Err(CoreError::InvalidInput(format!(
                    "unknown synth waveform '{tok}'"
                )));
            };
            idx += 1;

            let (freq_start, freq_end) = match wave {
                SynthWave::WhiteNoise | SynthWave::PinkNoise | SynthWave::BrownNoise => {
                    (440.0, 440.0)
                }
                _ => {
                    if let Some(next_tok) = args.get(idx) {
                        if SynthWave::parse(next_tok).is_none()
                            && next_tok != "mix"
                            && next_tok != "create"
                        {
                            idx += 1;
                            parse_synth_freq_spec(next_tok)?
                        } else {
                            (440.0, 440.0)
                        }
                    } else {
                        (440.0, 440.0)
                    }
                }
            };
            voices.push(SynthVoice {
                wave,
                freq_start,
                freq_end,
            });
        }

        if voices.is_empty() {
            voices.push(SynthVoice {
                wave: SynthWave::Sine,
                freq_start: 440.0,
                freq_end: 440.0,
            });
        }

        Ok(Self {
            length_spec,
            mix_with_input,
            voices,
        })
    }
}

impl Effect for SynthEffect {
    fn name(&self) -> &'static str {
        "synth"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let sr = fmt.sample_rate;
        let sr_f = f64::from(sr);
        let ch = fmt.channels as usize;

        let out_frames = match &self.length_spec {
            Some(spec) if spec != "0" => parse_sox_position(spec, sr)?,
            _ => {
                if input.frames() > 0 {
                    input.frames()
                } else {
                    sr as usize // default 1.0s when null input and no length given
                }
            }
        };

        let total_samples = out_frames
            .checked_mul(ch)
            .ok_or_else(|| CoreError::LimitExceeded("synth buffer size overflow".to_string()))?;
        if total_samples > MAX_BUFFER_SAMPLES {
            return Err(CoreError::LimitExceeded(
                "synth output exceeds MAX_BUFFER_SAMPLES".to_string(),
            ));
        }

        let mut out = if self.mix_with_input && input.frames() > 0 {
            let mut buf = vec![0.0_f64; total_samples];
            let copy_n = buf.len().min(input.samples().len());
            buf[..copy_n].copy_from_slice(&input.samples()[..copy_n]);
            buf
        } else {
            vec![0.0_f64; total_samples]
        };

        let inv_n = if out_frames > 1 {
            1.0 / ((out_frames - 1) as f64)
        } else {
            0.0
        };

        for c in 0..ch {
            let voice = self.voices[c % self.voices.len()];
            let mut phase = 0.0_f64;
            let mut rng = SynthRng::new(0x9E37_79B9_7F4A_7C15_u64.wrapping_add((c as u64) * 1013));
            // Paul Kellet 7-pole pink noise state
            let mut b0 = 0.0_f64;
            let mut b1 = 0.0_f64;
            let mut b2 = 0.0_f64;
            let mut b3 = 0.0_f64;
            let mut b4 = 0.0_f64;
            let mut b5 = 0.0_f64;
            let mut b6 = 0.0_f64;
            let mut brown = 0.0_f64;

            let log_ratio = if voice.freq_start > 0.0 && voice.freq_end > 0.0 {
                (voice.freq_end / voice.freq_start).ln()
            } else {
                0.0
            };

            for f in 0..out_frames {
                let sample = match voice.wave {
                    SynthWave::Sine
                    | SynthWave::Square
                    | SynthWave::Triangle
                    | SynthWave::Sawtooth => {
                        let frac = (f as f64) * inv_n;
                        let freq = if (voice.freq_end - voice.freq_start).abs() < 1e-12 {
                            voice.freq_start
                        } else {
                            voice.freq_start * (log_ratio * frac).exp()
                        };
                        let val = match voice.wave {
                            SynthWave::Sine => (2.0 * PI * phase).sin(),
                            SynthWave::Square => {
                                if phase < 0.5 {
                                    1.0
                                } else {
                                    -1.0
                                }
                            }
                            SynthWave::Triangle => {
                                if phase < 0.25 {
                                    4.0 * phase
                                } else if phase < 0.75 {
                                    2.0 - 4.0 * phase
                                } else {
                                    4.0 * phase - 4.0
                                }
                            }
                            SynthWave::Sawtooth => 2.0 * phase - 1.0,
                            _ => 0.0,
                        };
                        phase = (phase + freq / sr_f).fract();
                        val
                    }
                    SynthWave::WhiteNoise => rng.next_uniform(),
                    SynthWave::PinkNoise => {
                        let white = rng.next_uniform();
                        b0 = 0.99886 * b0 + white * 0.0555179;
                        b1 = 0.99332 * b1 + white * 0.0750759;
                        b2 = 0.96900 * b2 + white * 0.1538520;
                        b3 = 0.86650 * b3 + white * 0.3104856;
                        b4 = 0.55000 * b4 + white * 0.5329522;
                        b5 = -0.7616 * b5 - white * 0.0168980;
                        let pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
                        b6 = white * 0.115926;
                        pink.clamp(-1.0, 1.0)
                    }
                    SynthWave::BrownNoise => {
                        let white = rng.next_uniform();
                        brown = (brown + 0.02 * white) / 1.02;
                        (brown * 3.5).clamp(-1.0, 1.0)
                    }
                };
                if self.mix_with_input && input.frames() > 0 {
                    out[f * ch + c] = (out[f * ch + c] + sample).clamp(-1.0, 1.0);
                } else {
                    out[f * ch + c] = sample;
                }
            }
        }

        AudioBuffer::from_interleaved(fmt, out)
    }
}

// ============================================================================
// 2. reverb (Freeverb / Schroeder algorithmic stereo reverb)
// ============================================================================

const COMB_TUNINGS_44K: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_TUNINGS_44K: [usize; 4] = [556, 441, 341, 225];
const STEREO_SPREAD_44K: usize = 23;

struct CombFilter {
    buf: Vec<f64>,
    idx: usize,
    filter_store: f64,
    feedback: f64,
    damp1: f64,
    damp2: f64,
}

impl CombFilter {
    fn new(len: usize, feedback: f64, damp: f64) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            idx: 0,
            filter_store: 0.0,
            feedback,
            damp1: damp,
            damp2: 1.0 - damp,
        }
    }

    #[inline]
    fn process(&mut self, input: f64) -> f64 {
        let output = self.buf[self.idx];
        self.filter_store = output * self.damp2 + self.filter_store * self.damp1;
        self.buf[self.idx] = input + self.filter_store * self.feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

struct AllpassFilter {
    buf: Vec<f64>,
    idx: usize,
}

impl AllpassFilter {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f64) -> f64 {
        let buf_out = self.buf[self.idx];
        let output = -input + buf_out;
        self.buf[self.idx] = input + buf_out * 0.5;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        output
    }
}

/// SoX-compatible `reverb [-w|--wet-only] [reverberance=50] [hf_damping=50] [room_scale=100] [stereo_depth=100] [pre_delay_ms=0] [wet_gain_db=0]`.
pub struct ReverbEffect {
    wet_only: bool,
    reverberance: f64,
    hf_damping: f64,
    room_scale: f64,
    stereo_depth: f64,
    pre_delay_ms: f64,
    wet_gain_db: f64,
}

impl ReverbEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut idx = 0usize;
        let mut wet_only = false;
        if let Some(first) = args.first() {
            if first == "-w" || first == "--wet-only" {
                wet_only = true;
                idx = 1;
            }
        }
        let parse_pct = |pos: usize, default: f64, name: &str| -> Result<f64> {
            match args.get(pos) {
                Some(s) => {
                    let v: f64 = s.parse().map_err(|_| {
                        CoreError::InvalidInput(format!("invalid reverb {name} '{s}'"))
                    })?;
                    if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                        return Err(CoreError::InvalidInput(format!(
                            "reverb {name} must be in [0, 100], got {v}"
                        )));
                    }
                    Ok(v)
                }
                None => Ok(default),
            }
        };
        let reverberance = parse_pct(idx, 50.0, "reverberance")?;
        let hf_damping = parse_pct(idx + 1, 50.0, "hf_damping")?;
        let room_scale = parse_pct(idx + 2, 100.0, "room_scale")?;
        let stereo_depth = parse_pct(idx + 3, 100.0, "stereo_depth")?;
        let pre_delay_ms = match args.get(idx + 4) {
            Some(s) => {
                let v: f64 = s.parse().map_err(|_| {
                    CoreError::InvalidInput(format!("invalid reverb pre_delay '{s}'"))
                })?;
                if !v.is_finite() || !(0.0..=500.0).contains(&v) {
                    return Err(CoreError::InvalidInput(format!(
                        "reverb pre_delay_ms must be in [0, 500], got {v}"
                    )));
                }
                v
            }
            None => 0.0,
        };
        let wet_gain_db = match args.get(idx + 5) {
            Some(s) => {
                let v: f64 = s.parse().map_err(|_| {
                    CoreError::InvalidInput(format!("invalid reverb wet_gain_db '{s}'"))
                })?;
                if !v.is_finite() || !(-40.0..=20.0).contains(&v) {
                    return Err(CoreError::InvalidInput(format!(
                        "reverb wet_gain_db must be in [-40, 20], got {v}"
                    )));
                }
                v
            }
            None => 0.0,
        };

        Ok(Self {
            wet_only,
            reverberance,
            hf_damping,
            room_scale,
            stereo_depth,
            pre_delay_ms,
            wet_gain_db,
        })
    }
}

impl Effect for ReverbEffect {
    fn name(&self) -> &'static str {
        "reverb"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let sr = f64::from(fmt.sample_rate);
        let ch = fmt.channels as usize;
        let frames = input.frames();
        if frames == 0 || ch == 0 {
            return Ok(input.clone());
        }

        let rate_scale = sr / 44_100.0;
        let room_mul = 0.5 + 0.5 * (self.room_scale / 100.0);
        let feedback = 0.70 + 0.28 * (self.reverberance / 100.0);
        let damp = 0.05 + 0.75 * (self.hf_damping / 100.0);
        let wet_gain = 10.0_f64.powf(self.wet_gain_db / 20.0) * 0.35;
        let pre_delay_samples = (self.pre_delay_ms * 0.001 * sr).round() as usize;
        let spread_base = ((STEREO_SPREAD_44K as f64) * (self.stereo_depth / 100.0) * rate_scale)
            .round() as usize;

        let mut combs: Vec<Vec<CombFilter>> = Vec::with_capacity(ch);
        let mut allpasses: Vec<Vec<AllpassFilter>> = Vec::with_capacity(ch);
        let mut pre_delays: Vec<Vec<f64>> = Vec::with_capacity(ch);
        let mut pre_idx: Vec<usize> = vec![0; ch];

        for c in 0..ch {
            let spread = (c % 2) * spread_base;
            let c_filters = COMB_TUNINGS_44K
                .iter()
                .map(|&t| {
                    let len = (((t as f64) * rate_scale * room_mul).round() as usize)
                        .saturating_add(spread)
                        .max(1);
                    CombFilter::new(len, feedback, damp)
                })
                .collect();
            let a_filters = ALLPASS_TUNINGS_44K
                .iter()
                .map(|&t| {
                    let len = (((t as f64) * rate_scale * room_mul).round() as usize)
                        .saturating_add(spread)
                        .max(1);
                    AllpassFilter::new(len)
                })
                .collect();
            combs.push(c_filters);
            allpasses.push(a_filters);
            pre_delays.push(vec![0.0; pre_delay_samples.max(1)]);
        }

        let src = input.samples();
        let mut out = vec![0.0_f64; src.len()];

        for f in 0..frames {
            for c in 0..ch {
                let dry = src[f * ch + c];
                let delayed_in = if pre_delay_samples > 0 {
                    let pd = &mut pre_delays[c];
                    let pi = pre_idx[c];
                    let val = pd[pi];
                    pd[pi] = dry;
                    pre_idx[c] = (pi + 1) % pd.len();
                    val
                } else {
                    dry
                };

                let scaled_in = delayed_in * 0.03;
                let mut acc = 0.0_f64;
                for comb in &mut combs[c] {
                    acc += comb.process(scaled_in);
                }
                for ap in &mut allpasses[c] {
                    acc = ap.process(acc);
                }
                let wet = acc * wet_gain;
                out[f * ch + c] = if self.wet_only { wet } else { dry + wet };
            }
        }

        AudioBuffer::from_interleaved(fmt, out)
    }
}

// ============================================================================
// 3. echo
// ============================================================================

/// SoX-compatible `echo <gain-in> <gain-out> <delay_ms> <decay> [<delay_ms> <decay> ...]`.
pub struct EchoEffect {
    gain_in: f64,
    gain_out: f64,
    taps: Vec<(f64, f64)>, // (delay_ms, decay)
}

impl EchoEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        #[allow(clippy::manual_is_multiple_of)]
        if args.len() < 4 || (args.len() - 2) % 2 != 0 {
            return Err(CoreError::InvalidInput(
                "echo requires: <gain-in> <gain-out> <delay_ms> <decay> [<delay_ms> <decay> ...]"
                    .to_string(),
            ));
        }
        let gain_in: f64 = args[0]
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid echo gain-in '{}'", args[0])))?;
        let gain_out: f64 = args[1]
            .parse()
            .map_err(|_| CoreError::InvalidInput(format!("invalid echo gain-out '{}'", args[1])))?;
        if !gain_in.is_finite() || !gain_out.is_finite() {
            return Err(CoreError::InvalidInput(
                "echo gains must be finite".to_string(),
            ));
        }
        let mut taps = Vec::new();
        for pair in args[2..].chunks_exact(2) {
            let delay_ms: f64 = pair[0].parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid echo delay_ms '{}'", pair[0]))
            })?;
            let decay: f64 = pair[1].parse().map_err(|_| {
                CoreError::InvalidInput(format!("invalid echo decay '{}'", pair[1]))
            })?;
            if !delay_ms.is_finite() || delay_ms <= 0.0 || !decay.is_finite() || decay < 0.0 {
                return Err(CoreError::InvalidInput(
                    "echo delay_ms must be > 0 and decay >= 0".to_string(),
                ));
            }
            taps.push((delay_ms, decay));
        }
        Ok(Self {
            gain_in,
            gain_out,
            taps,
        })
    }
}

impl Effect for EchoEffect {
    fn name(&self) -> &'static str {
        "echo"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let sr = f64::from(fmt.sample_rate);
        let ch = fmt.channels as usize;
        let in_frames = input.frames();
        if in_frames == 0 || ch == 0 {
            return Ok(input.clone());
        }

        let tap_frames: Vec<(usize, f64)> = self
            .taps
            .iter()
            .map(|&(ms, decay)| (((ms * 0.001 * sr).round() as usize).max(1), decay))
            .collect();
        let max_delay = tap_frames.iter().map(|&(d, _)| d).max().unwrap_or(0);
        let out_frames = in_frames.saturating_add(max_delay);
        let total_samples = out_frames
            .checked_mul(ch)
            .ok_or_else(|| CoreError::LimitExceeded("echo buffer overflow".to_string()))?;
        if total_samples > MAX_BUFFER_SAMPLES {
            return Err(CoreError::LimitExceeded(
                "echo output exceeds MAX_BUFFER_SAMPLES".to_string(),
            ));
        }

        let src = input.samples();
        let mut out = vec![0.0_f64; total_samples];
        for f in 0..out_frames {
            for c in 0..ch {
                let mut acc = if f < in_frames {
                    src[f * ch + c] * self.gain_in
                } else {
                    0.0
                };
                for &(d, decay) in &tap_frames {
                    if f >= d && (f - d) < in_frames {
                        acc += src[(f - d) * ch + c] * self.gain_in * decay;
                    }
                }
                out[f * ch + c] = acc * self.gain_out;
            }
        }
        AudioBuffer::from_interleaved(fmt, out)
    }
}

// ============================================================================
// 4. delay
// ============================================================================

/// SoX-compatible per-channel `delay <pos1> [pos2 ...]`.
pub struct DelayEffect {
    positions: Vec<String>,
}

impl DelayEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        if args.is_empty() {
            return Err(CoreError::InvalidInput(
                "delay requires at least one position argument".to_string(),
            ));
        }
        Ok(Self {
            positions: args.to_vec(),
        })
    }
}

impl Effect for DelayEffect {
    fn name(&self) -> &'static str {
        "delay"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let sr = fmt.sample_rate;
        let ch = fmt.channels as usize;
        let in_frames = input.frames();
        if in_frames == 0 || ch == 0 {
            return Ok(input.clone());
        }

        let mut delays = vec![0usize; ch];
        for (c, spec) in self.positions.iter().enumerate().take(ch) {
            delays[c] = parse_sox_position(spec, sr)?;
        }
        let max_delay = delays.iter().copied().max().unwrap_or(0);
        let out_frames = in_frames.saturating_add(max_delay);
        let total_samples = out_frames
            .checked_mul(ch)
            .ok_or_else(|| CoreError::LimitExceeded("delay buffer overflow".to_string()))?;
        if total_samples > MAX_BUFFER_SAMPLES {
            return Err(CoreError::LimitExceeded(
                "delay output exceeds MAX_BUFFER_SAMPLES".to_string(),
            ));
        }

        let src = input.samples();
        let mut out = vec![0.0_f64; total_samples];
        for c in 0..ch {
            let d = delays[c];
            for f in 0..in_frames {
                out[(f + d) * ch + c] = src[f * ch + c];
            }
        }
        AudioBuffer::from_interleaved(fmt, out)
    }
}

// ============================================================================
// 5. noiseprof & noisered (STFT/iSTFT spectral-subtraction noise reduction)
// ============================================================================

const NOISE_N_FFT: usize = 2048;
const NOISE_HOP: usize = 512;

fn compute_noise_profile_bins(mono_f32: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
    let spec = stft_complex_f32(mono_f32, sample_rate, NOISE_N_FFT, NOISE_HOP, true)?;
    let n_bins = spec.n_bins;
    let n_frames = spec.n_frames;
    let mut profile = vec![0.0_f32; n_bins];
    if n_frames == 0 {
        return Ok(profile);
    }
    let inv_frames = 1.0_f32 / (n_frames as f32);
    for (b, slot) in profile.iter_mut().enumerate().take(n_bins) {
        let mut sum = 0.0_f32;
        let row = b * n_frames;
        for t in 0..n_frames {
            let re = spec.re[row + t];
            let im = spec.im[row + t];
            sum += (re * re + im * im).sqrt();
        }
        *slot = sum * inv_frames;
    }
    Ok(profile)
}

fn auto_estimate_noise_profile_bins(
    real: &[f32],
    imag: &[f32],
    n_bins: usize,
    n_frames: usize,
) -> Vec<f32> {
    let mut profile = vec![0.0_f32; n_bins];
    if n_frames == 0 {
        return profile;
    }
    let mut mags = Vec::with_capacity(n_frames);
    let pct_idx = ((n_frames as f64) * 0.15).floor() as usize;
    let pct_idx = pct_idx.min(n_frames - 1);
    for (b, slot) in profile.iter_mut().enumerate().take(n_bins) {
        mags.clear();
        let row = b * n_frames;
        for t in 0..n_frames {
            let re = real[row + t];
            let im = imag[row + t];
            mags.push((re * re + im * im).sqrt());
        }
        mags.sort_by(|a, b| a.total_cmp(b));
        *slot = mags[pct_idx];
    }
    profile
}

/// SoX-compatible `noiseprof [profile_file]` — writes average STFT magnitude profile and passes audio through.
pub struct NoiseProfEffect {
    profile_path: Option<PathBuf>,
}

impl NoiseProfEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let profile_path = args.first().map(PathBuf::from);
        Ok(Self { profile_path })
    }
}

impl Effect for NoiseProfEffect {
    fn name(&self) -> &'static str {
        "noiseprof"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let ch = input.format().channels as usize;
        let frames = input.frames();
        if frames == 0 || ch == 0 {
            return Ok(input.clone());
        }
        let inv_ch = 1.0_f64 / (ch as f64);
        let mut mono = Vec::with_capacity(frames);
        for frame in input.samples().chunks_exact(ch) {
            let sum: f64 = frame.iter().sum();
            mono.push((sum * inv_ch) as f32);
        }
        let profile = compute_noise_profile_bins(&mono, input.format().sample_rate)?;

        let mut text = String::with_capacity(profile.len() * 18);
        text.push_str("# unsetsox noiseprof n_fft=2048 hop=512\n");
        for (i, &mag) in profile.iter().enumerate() {
            text.push_str(&format!("{i} {mag:.8e}\n"));
        }

        if let Some(path) = &self.profile_path {
            fs::write(path, text)?;
        }
        Ok(input.clone())
    }
}

/// SoX-compatible `noisered [profile_file|"auto"] [amount=0.5]` spectral-subtraction denoiser.
pub struct NoiseRedEffect {
    profile_path: Option<PathBuf>,
    amount: f32,
}

impl NoiseRedEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let mut profile_path: Option<PathBuf> = None;
        let mut amount = 0.5_f32;

        if let Some(first) = args.first() {
            if first == "auto" {
                profile_path = None;
            } else if let Ok(v) = first.parse::<f32>() {
                amount = v;
            } else {
                profile_path = Some(PathBuf::from(first));
            }
        }
        if let Some(second) = args.get(1) {
            amount = second.parse::<f32>().map_err(|_| {
                CoreError::InvalidInput(format!("invalid noisered amount '{second}'"))
            })?;
        }
        if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
            return Err(CoreError::InvalidInput(format!(
                "noisered amount must be in [0.0, 1.0], got {amount}"
            )));
        }
        Ok(Self {
            profile_path,
            amount,
        })
    }

    fn load_profile(&self) -> Result<Option<Vec<f32>>> {
        let Some(path) = &self.profile_path else {
            return Ok(None);
        };
        let content = fs::read_to_string(path)?;
        let n_bins = NOISE_N_FFT / 2 + 1;
        let mut profile = vec![0.0_f32; n_bins];
        let mut parsed_any = false;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            if let (Some(idx_s), Some(val_s)) = (parts.next(), parts.next()) {
                if let (Ok(idx), Ok(val)) = (idx_s.parse::<usize>(), val_s.parse::<f32>()) {
                    if idx < n_bins && val.is_finite() && val >= 0.0 {
                        profile[idx] = val;
                        parsed_any = true;
                    }
                }
            }
        }
        if !parsed_any {
            return Err(CoreError::InvalidInput(format!(
                "no valid noise profile entries found in '{}'",
                path.display()
            )));
        }
        Ok(Some(profile))
    }
}

impl Effect for NoiseRedEffect {
    fn name(&self) -> &'static str {
        "noisered"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let fmt = input.format();
        let ch = fmt.channels as usize;
        let frames = input.frames();
        if frames == 0 || ch == 0 || self.amount == 0.0 {
            return Ok(input.clone());
        }

        let loaded_profile = self.load_profile()?;
        if self.amount <= 0.0 {
            return Ok(input.clone());
        }
        // Scale over-subtraction factor and exponential spectral floor smoothly from amount in (0, 1]
        let alpha = 0.5 + 3.5 * self.amount;
        let floor_gain = 0.015_f32.powf(self.amount).clamp(0.015, 1.0);

        let src = input.samples();
        let mut out = vec![0.0_f64; src.len()];
        let mut ch_in = vec![0.0_f32; frames];

        for c in 0..ch {
            for f in 0..frames {
                ch_in[f] = src[f * ch + c] as f32;
            }
            let mut spec = stft_complex_f32(&ch_in, fmt.sample_rate, NOISE_N_FFT, NOISE_HOP, true)?;
            let n_bins = spec.n_bins;
            let n_frames = spec.n_frames;
            let noise_bins = match &loaded_profile {
                Some(p) => p.clone(),
                None => auto_estimate_noise_profile_bins(&spec.re, &spec.im, n_bins, n_frames),
            };

            // Apply smoothed Wiener / spectral-subtraction mask per bin
            for (b, &bin_noise) in noise_bins.iter().enumerate().take(n_bins) {
                let row = b * n_frames;
                let n_mag = bin_noise * alpha;
                let mut prev_gain = 1.0_f32;
                for t in 0..n_frames {
                    let re = spec.re[row + t];
                    let im = spec.im[row + t];
                    let mag = (re * re + im * im).sqrt();
                    let raw_gain = if mag > 1e-12 {
                        ((mag - n_mag) / mag).clamp(floor_gain, 1.0)
                    } else {
                        floor_gain
                    };
                    // Light temporal smoothing suppresses musical-noise artifacts
                    let smooth_gain = 0.35 * prev_gain + 0.65 * raw_gain;
                    prev_gain = smooth_gain;
                    spec.re[row + t] = re * smooth_gain;
                    spec.im[row + t] = im * smooth_gain;
                }
            }

            let cleaned = istft_f32(
                &spec.re,
                &spec.im,
                n_bins,
                n_frames,
                NOISE_HOP,
                true,
                Some(frames),
            )?;
            let copy_len = cleaned.len().min(frames);
            for f in 0..copy_len {
                out[f * ch + c] = f64::from(cleaned[f]);
            }
        }

        AudioBuffer::from_interleaved(fmt, out)
    }
}

// ============================================================================
// 6. convolve (Uniformly Partitioned FFT Overlap-Add RIR Convolution Reverb)
// ============================================================================

const CONV_BLOCK_SIZE: usize = 2048;
const CONV_FFT_SIZE: usize = CONV_BLOCK_SIZE * 2;

/// In-place inverse radix-2 FFT built via conjugate symmetry on `fft_radix2`.
fn ifft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    if n <= 1 || n != im.len() || !n.is_power_of_two() {
        return;
    }
    for v in im.iter_mut() {
        *v = -*v;
    }
    fft_radix2(re, im);
    let inv_n = 1.0_f64 / (n as f64);
    for i in 0..n {
        re[i] *= inv_n;
        im[i] = -im[i] * inv_n;
    }
}

/// Uniformly partitioned FFT overlap-add linear convolution of `signal` with `ir`.
///
/// Complexity: O((N + M) log B) with 1 IFFT per output block (`B = 2048`, `N_fft = 4096`).
/// Returns `signal.len() + ir.len() - 1` samples (or `signal.len()` when `preserve_length = true`).
fn convolve_1d_partitioned(signal: &[f64], ir: &[f64], preserve_length: bool) -> Vec<f64> {
    if signal.is_empty() || ir.is_empty() {
        return vec![0.0_f64; signal.len()];
    }
    let full_len = signal.len().saturating_add(ir.len()).saturating_sub(1);
    let out_len = if preserve_length {
        signal.len()
    } else {
        full_len
    };

    let block = CONV_BLOCK_SIZE;
    let fft_n = CONV_FFT_SIZE;
    let n_ir_parts = ir.len().div_ceil(block);
    let n_sig_blocks = signal.len().div_ceil(block);
    let n_out_blocks = if preserve_length {
        n_sig_blocks
    } else {
        n_sig_blocks + n_ir_parts - 1
    };

    // Precompute FFT of each IR partition once.
    let mut ir_re = Vec::with_capacity(n_ir_parts);
    let mut ir_im = Vec::with_capacity(n_ir_parts);
    for p in 0..n_ir_parts {
        let start = p * block;
        let end = (start + block).min(ir.len());
        let mut re = vec![0.0_f64; fft_n];
        let mut im = vec![0.0_f64; fft_n];
        re[..(end - start)].copy_from_slice(&ir[start..end]);
        fft_radix2(&mut re, &mut im);
        ir_re.push(re);
        ir_im.push(im);
    }

    // Frequency-domain delay line (FDL) ring buffer of the last `n_ir_parts` input-block FFTs.
    let mut fdl_re = vec![vec![0.0_f64; fft_n]; n_ir_parts];
    let mut fdl_im = vec![vec![0.0_f64; fft_n]; n_ir_parts];
    let mut acc_re = vec![0.0_f64; fft_n];
    let mut acc_im = vec![0.0_f64; fft_n];
    let mut out = vec![0.0_f64; out_len];

    for k in 0..n_out_blocks {
        let slot = k % n_ir_parts;
        let x_re = &mut fdl_re[slot];
        let x_im = &mut fdl_im[slot];
        x_re.fill(0.0);
        x_im.fill(0.0);
        if k < n_sig_blocks {
            let start = k * block;
            let end = (start + block).min(signal.len());
            x_re[..(end - start)].copy_from_slice(&signal[start..end]);
            fft_radix2(x_re, x_im);
        }

        acc_re.fill(0.0);
        acc_im.fill(0.0);
        let max_p = (k + 1).min(n_ir_parts);
        for p in 0..max_p {
            let src_idx = k - p;
            if src_idx >= n_sig_blocks {
                continue;
            }
            let fdl_slot = src_idx % n_ir_parts;
            let xr = &fdl_re[fdl_slot];
            let xi = &fdl_im[fdl_slot];
            let hr = &ir_re[p];
            let hi = &ir_im[p];
            for bin in 0..fft_n {
                let ar = xr[bin];
                let ai = xi[bin];
                let br = hr[bin];
                let bi = hi[bin];
                acc_re[bin] += ar * br - ai * bi;
                acc_im[bin] += ar * bi + ai * br;
            }
        }

        ifft_radix2(&mut acc_re, &mut acc_im);
        let base = k * block;
        if base < out_len {
            let copy_len = fft_n.min(out_len - base);
            for i in 0..copy_len {
                out[base + i] += acc_re[i];
            }
        }
    }

    out
}

/// Convolves `input` with an impulse response buffer `ir` (e.g. a real Room Impulse Response).
///
/// - Automatically resamples `ir` to `input.format().sample_rate` if sample rates differ.
/// - Supports mono-IR -> multi-channel audio, matched stereo-IR -> stereo audio, and mono audio -> stereo IR.
/// - When `normalize` is `true`, scales each IR channel to unit L2 energy (`||h||_2 = 1`) so loudness stays stable.
/// - `wet` in `[0.0, 1.0]` blends dry (`1 - wet`) and convolved (`wet`) signal.
/// - When `preserve_length` is `true`, trims the reverb tail to `input.frames()` (ideal for batched ASR/PyTorch tensors).
pub fn convolve_buffer(
    input: &AudioBuffer,
    ir: &AudioBuffer,
    wet: f64,
    normalize: bool,
    preserve_length: bool,
) -> Result<AudioBuffer> {
    if !wet.is_finite() || !(0.0..=1.0).contains(&wet) {
        return Err(CoreError::InvalidInput(format!(
            "convolve wet mix {wet} must be in 0.0..=1.0"
        )));
    }
    let in_fmt = input.format();
    let in_frames = input.frames();
    if in_frames == 0 || ir.frames() == 0 {
        return Ok(input.clone());
    }

    // Resample IR to match input sample rate if needed.
    let resampled_ir: AudioBuffer = if ir.format().sample_rate != in_fmt.sample_rate {
        let mut rate = RateEffect::from_args(&[in_fmt.sample_rate.to_string()])?;
        rate.process(ir)?
    } else {
        ir.clone()
    };

    let in_ch = in_fmt.channels as usize;
    let ir_ch = resampled_ir.format().channels as usize;
    let out_ch = if in_ch == 1 && ir_ch > 1 {
        ir_ch
    } else {
        in_ch
    };
    let ir_frames = resampled_ir.frames();
    let out_frames = if preserve_length {
        in_frames
    } else {
        in_frames.saturating_add(ir_frames).saturating_sub(1)
    };

    let total_samples = out_frames
        .checked_mul(out_ch)
        .ok_or_else(|| CoreError::InvalidInput("convolve output size overflow".to_string()))?;
    if total_samples > MAX_BUFFER_SAMPLES {
        return Err(CoreError::InvalidInput(format!(
            "convolve output ({total_samples} samples) exceeds safety limit {MAX_BUFFER_SAMPLES}"
        )));
    }

    let in_src = input.samples();
    let ir_src = resampled_ir.samples();
    let dry = 1.0 - wet;
    let mut out = vec![0.0_f64; total_samples];

    let mut sig_ch = vec![0.0_f64; in_frames];
    let mut h_ch = vec![0.0_f64; ir_frames];

    for c in 0..out_ch {
        let src_c = c.min(in_ch - 1);
        let ir_c = if ir_ch == 1 { 0 } else { c % ir_ch };

        for f in 0..in_frames {
            sig_ch[f] = in_src[f * in_ch + src_c];
        }
        let mut energy = 0.0_f64;
        for f in 0..ir_frames {
            let v = ir_src[f * ir_ch + ir_c];
            h_ch[f] = v;
            energy += v * v;
        }
        if normalize && energy > 1e-24 {
            let scale = 1.0 / energy.sqrt();
            for v in &mut h_ch {
                *v *= scale;
            }
        }

        let wet_sig = convolve_1d_partitioned(&sig_ch, &h_ch, preserve_length);
        for f in 0..out_frames {
            let d = if f < in_frames { sig_ch[f] } else { 0.0 };
            out[f * out_ch + c] = dry * d + wet * wet_sig[f];
        }
    }

    let out_fmt = AudioFormat::try_new(in_fmt.sample_rate, out_ch as u32)?;
    AudioBuffer::from_interleaved(out_fmt, out)
}

/// Partitioned FFT convolution reverb effect: `convolve <ir_file> [wet=1.0] [normalize=true|false] [trim=false|true]`.
pub struct ConvolveEffect {
    ir_path: PathBuf,
    wet: f64,
    normalize: bool,
    preserve_length: bool,
}

impl ConvolveEffect {
    pub fn from_args(args: &[String]) -> Result<Self> {
        let Some(first) = args.first() else {
            return Err(CoreError::InvalidInput(
                "convolve requires an impulse response audio file path".to_string(),
            ));
        };
        let ir_path = PathBuf::from(first);
        let mut wet = 1.0_f64;
        let mut normalize = true;
        let mut preserve_length = false;

        if let Some(w_str) = args.get(1) {
            wet = w_str
                .parse::<f64>()
                .map_err(|_| CoreError::InvalidInput(format!("invalid convolve wet '{w_str}'")))?;
            if !wet.is_finite() || !(0.0..=1.0).contains(&wet) {
                return Err(CoreError::InvalidInput(format!(
                    "convolve wet '{w_str}' must be in 0.0..=1.0"
                )));
            }
        }
        if let Some(norm_str) = args.get(2) {
            normalize = parse_bool_flag(norm_str, "convolve normalize")?;
        }
        if let Some(trim_str) = args.get(3) {
            preserve_length = parse_bool_flag(trim_str, "convolve trim")?;
        }
        if args.len() > 4 {
            return Err(CoreError::InvalidInput(
                "convolve accepts at most 4 arguments: <ir_path> [wet] [normalize] [trim]"
                    .to_string(),
            ));
        }

        Ok(Self {
            ir_path,
            wet,
            normalize,
            preserve_length,
        })
    }
}

fn parse_bool_flag(s: &str, label: &str) -> Result<bool> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" | "trim" | "norm" | "normalize" => Ok(true),
        "false" | "0" | "no" | "off" | "raw" | "full" => Ok(false),
        other => Err(CoreError::InvalidInput(format!(
            "invalid {label} flag '{other}' (expected true/false)"
        ))),
    }
}

impl Effect for ConvolveEffect {
    fn name(&self) -> &'static str {
        "convolve"
    }

    fn negotiate(&mut self, input_format: AudioFormat) -> Result<AudioFormat> {
        Ok(input_format)
    }

    fn process(&mut self, input: &AudioBuffer) -> Result<AudioBuffer> {
        let (_meta, ir_buf) = decode_file(&self.ir_path, &FileFormatOptions::default())?;
        convolve_buffer(
            input,
            &ir_buf,
            self.wet,
            self.normalize,
            self.preserve_length,
        )
    }
}

// ============================================================================
// 7. Deterministic Pure-Rust AI Audio Augmentation Pipeline (GIL-free)
// ============================================================================

/// Noise color for additive SNR-calibrated noise augmentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AugmentNoiseKind {
    White,
    Pink,
    Brown,
}

impl AugmentNoiseKind {
    pub fn from_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "white" | "whitenoise" => Ok(Self::White),
            "pink" | "pinknoise" => Ok(Self::Pink),
            "brown" | "brownnoise" => Ok(Self::Brown),
            other => Err(CoreError::InvalidInput(format!(
                "unsupported noise_type '{other}' (expected white, pink, or brown)"
            ))),
        }
    }
}

/// Configuration for stochastic, deterministic-seeded AI audio augmentation.
#[derive(Debug, Clone)]
pub struct AugmentConfig {
    pub gain_db: Option<(f64, f64)>,
    pub pitch_cents: Option<(f64, f64)>,
    pub tempo: Option<(f64, f64)>,
    pub reverb_prob: f64,
    pub reverb_room: (f64, f64),
    pub rir_prob: f64,
    pub rir_wet: (f64, f64),
    pub noise_prob: f64,
    pub noise_snr_db: (f64, f64),
    pub noise_type: AugmentNoiseKind,
    pub bandpass_prob: f64,
    pub bandpass_freq: (f64, f64),
    pub bandpass_q: (f64, f64),
    pub preserve_length: bool,
}

impl Default for AugmentConfig {
    fn default() -> Self {
        Self {
            gain_db: Some((-6.0, 6.0)),
            pitch_cents: None,
            tempo: None,
            reverb_prob: 0.0,
            reverb_room: (20.0, 75.0),
            rir_prob: 0.0,
            rir_wet: (0.4, 1.0),
            noise_prob: 0.0,
            noise_snr_db: (10.0, 30.0),
            noise_type: AugmentNoiseKind::White,
            bandpass_prob: 0.0,
            bandpass_freq: (800.0, 2200.0),
            bandpass_q: (0.6, 1.8),
            preserve_length: true,
        }
    }
}

/// Fast deterministic SplitMix64 PRNG (zero external crates, reproducible across platforms).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        a + (b - a) * self.next_f64()
    }

    fn bernoulli(&mut self, p: f64) -> bool {
        p > 0.0 && (p >= 1.0 || self.next_f64() < p)
    }
}

fn add_snr_calibrated_noise(
    buf: &AudioBuffer,
    snr_db: f64,
    kind: AugmentNoiseKind,
    rng: &mut SplitMix64,
) -> Result<AudioBuffer> {
    let samples = buf.samples();
    if samples.is_empty() {
        return Ok(buf.clone());
    }
    let sig_power = samples.iter().map(|v| v * v).sum::<f64>() / (samples.len() as f64);
    if sig_power <= 1e-24 {
        return Ok(buf.clone());
    }

    let mut noise = vec![0.0_f64; samples.len()];
    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut b3 = 0.0_f64;
    let mut b4 = 0.0_f64;
    let mut b5 = 0.0_f64;
    let mut b6 = 0.0_f64;
    let mut brown = 0.0_f64;

    for slot in &mut noise {
        let white = rng.next_f64() * 2.0 - 1.0;
        *slot = match kind {
            AugmentNoiseKind::White => white,
            AugmentNoiseKind::Pink => {
                b0 = 0.99886 * b0 + white * 0.0555179;
                b1 = 0.99332 * b1 + white * 0.0750759;
                b2 = 0.96900 * b2 + white * 0.1538520;
                b3 = 0.86650 * b3 + white * 0.3104856;
                b4 = 0.55000 * b4 + white * 0.5329522;
                b5 = -0.7616 * b5 - white * 0.0168980;
                let pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
                b6 = white * 0.115926;
                pink * 0.11
            }
            AugmentNoiseKind::Brown => {
                brown = (brown + 0.02 * white).clamp(-1.0, 1.0);
                brown
            }
        };
    }

    let noise_power = noise.iter().map(|v| v * v).sum::<f64>() / (noise.len() as f64);
    if noise_power <= 1e-24 {
        return Ok(buf.clone());
    }
    let target_noise_power = sig_power / 10.0_f64.powf(snr_db / 10.0);
    let scale = (target_noise_power / noise_power).sqrt();

    let mut out = Vec::with_capacity(samples.len());
    for (&s, &n) in samples.iter().zip(noise.iter()) {
        out.push((s + n * scale).clamp(-1.0, 1.0));
    }
    AudioBuffer::from_interleaved(buf.format(), out)
}

/// Applies a deterministic-seeded stochastic audio augmentation pipeline to `input`.
///
/// Pre-decoded `rir_buffers` are shared read-only across threads in `augment_batch`.
pub fn augment_buffer(
    input: &AudioBuffer,
    cfg: &AugmentConfig,
    rir_buffers: &[AudioBuffer],
    seed: u64,
) -> Result<AudioBuffer> {
    let mut rng = SplitMix64::new(seed);
    let mut buf = input.clone();

    // 1. Optional tempo perturbation
    if let Some((lo, hi)) = cfg.tempo {
        let factor = rng.uniform(lo, hi);
        if (factor - 1.0).abs() > 1e-3 && factor > 0.05 {
            let mut eff = TempoEffect::from_args(&[format!("{factor:.4}")])?;
            buf = eff.process(&buf)?;
        }
    }

    // 2. Optional pitch shift (in cents)
    if let Some((lo, hi)) = cfg.pitch_cents {
        let cents = rng.uniform(lo, hi);
        if cents.abs() > 1.0 {
            let mut eff = PitchEffect::from_args(&[format!("{cents:.2}")])?;
            buf = eff.process(&buf)?;
        }
    }

    // 3. Optional room acoustics: prefer real RIR convolution when provided, else algorithmic reverb
    if !rir_buffers.is_empty() && rng.bernoulli(cfg.rir_prob) {
        let idx = (rng.next_u64() as usize) % rir_buffers.len();
        let wet = rng.uniform(cfg.rir_wet.0, cfg.rir_wet.1).clamp(0.0, 1.0);
        buf = convolve_buffer(&buf, &rir_buffers[idx], wet, true, cfg.preserve_length)?;
    } else if rng.bernoulli(cfg.reverb_prob) {
        let room = rng
            .uniform(cfg.reverb_room.0, cfg.reverb_room.1)
            .clamp(0.0, 100.0);
        let mut eff = ReverbEffect::from_args(&[format!("{room:.1}")])?;
        buf = eff.process(&buf)?;
    }

    // 4. Optional bandpass EQ (microphone / telephony simulation)
    if rng.bernoulli(cfg.bandpass_prob) {
        let nyq = f64::from(buf.format().sample_rate) * 0.45;
        let freq = rng
            .uniform(cfg.bandpass_freq.0, cfg.bandpass_freq.1)
            .clamp(80.0, nyq);
        let q = rng
            .uniform(cfg.bandpass_q.0, cfg.bandpass_q.1)
            .clamp(0.2, 8.0);
        let mut eff = BiquadEffect::bandpass(&[format!("{freq:.1}"), format!("{q:.2}")])?;
        buf = eff.process(&buf)?;
    }

    // 5. Optional SNR-calibrated additive noise
    if rng.bernoulli(cfg.noise_prob) {
        let snr = rng.uniform(cfg.noise_snr_db.0, cfg.noise_snr_db.1);
        buf = add_snr_calibrated_noise(&buf, snr, cfg.noise_type, &mut rng)?;
    }

    // 6. Optional random gain
    if let Some((lo, hi)) = cfg.gain_db {
        let db = rng.uniform(lo, hi);
        if db.abs() > 1e-3 {
            let lin = 10.0_f64.powf(db / 20.0);
            let out: Vec<f64> = buf
                .samples()
                .iter()
                .map(|&v| (v * lin).clamp(-1.0, 1.0))
                .collect();
            buf = AudioBuffer::from_interleaved(buf.format(), out)?;
        }
    }

    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::build_effect;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn synth_generates_accurate_sine_and_noise_waveforms() {
        let fmt = AudioFormat {
            sample_rate: 16_000,
            channels: 1,
        };
        let empty = AudioBuffer::try_zeros(fmt, 0).ok();
        assert!(empty.is_some());
        if let Some(empty) = empty {
            let mut eff = SynthEffect::from_args(&args(&["1", "sine", "440"])).ok();
            assert!(eff.is_some());
            if let Some(ref mut e) = eff {
                let out = e.process(&empty).ok();
                assert!(out.is_some());
                if let Some(buf) = out {
                    assert_eq!(buf.frames(), 16_000);
                    let peak = buf.samples().iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
                    assert!((peak - 1.0).abs() < 1e-3);
                }
            }

            for wave in [
                "pinknoise",
                "brownnoise",
                "whitenoise",
                "square",
                "triangle",
                "sawtooth",
            ] {
                let mut e = SynthEffect::from_args(&args(&["0.25", wave])).ok();
                assert!(e.is_some());
                if let Some(ref mut ef) = e {
                    let res = ef.process(&empty).ok();
                    assert!(res.is_some());
                    if let Some(b) = res {
                        assert_eq!(b.frames(), 4_000);
                        let rms = (b.samples().iter().map(|v| v * v).sum::<f64>()
                            / (b.samples().len() as f64))
                            .sqrt();
                        assert!(rms > 0.05 && rms <= 1.0, "wave={wave} rms={rms}");
                    }
                }
            }
        }
    }

    #[test]
    fn reverb_echo_and_delay_produce_expected_acoustics() {
        let sr = 16_000u32;
        let fmt = AudioFormat {
            sample_rate: sr,
            channels: 2,
        };
        // Short impulse at frame 100
        let mut samples = vec![0.0_f64; 16_000 * 2];
        samples[100 * 2] = 0.8;
        samples[100 * 2 + 1] = 0.8;
        let buf = AudioBuffer::from_interleaved(fmt, samples).ok();
        assert!(buf.is_some());
        if let Some(buf) = buf {
            // 1. Reverb creates a non-zero decay tail after the impulse
            let rev = build_effect("reverb", &args(&["60", "40", "100"]))
                .and_then(|mut e| e.process(&buf));
            assert!(rev.is_ok());
            if let Ok(r) = rev {
                assert_eq!(r.frames(), buf.frames());
                let tail_energy: f64 = r.samples()[2000 * 2..8000 * 2].iter().map(|v| v * v).sum();
                assert!(tail_energy > 1e-5, "reverb tail too quiet: {tail_energy}");
            }

            // 2. Echo places tap at exact delay offset
            let echo = build_effect("echo", &args(&["0.8", "0.9", "100", "0.5"]))
                .and_then(|mut e| e.process(&buf));
            assert!(echo.is_ok());
            if let Ok(e) = echo {
                assert_eq!(e.frames(), 16_000 + 1_600);
                // Impulse at 100 -> echo at 100 + 1600 = 1700
                let tap_val = e.samples()[1700 * 2];
                assert!((tap_val - (0.8 * 0.8 * 0.5 * 0.9)).abs() < 1e-9);
            }

            // 3. Delay shifts right channel by 0.05s (800 frames)
            let delayed =
                build_effect("delay", &args(&["0", "0.05"])).and_then(|mut e| e.process(&buf));
            assert!(delayed.is_ok());
            if let Ok(d) = delayed {
                assert_eq!(d.frames(), 16_000 + 800);
                assert!((d.samples()[100 * 2] - 0.8).abs() < 1e-12);
                assert!((d.samples()[900 * 2 + 1] - 0.8).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn noiseprof_and_noisered_reduce_stationary_white_noise() {
        let sr = 16_000u32;
        let fmt = AudioFormat {
            sample_rate: sr,
            channels: 1,
        };
        let empty = AudioBuffer::try_zeros(fmt, 0).ok();
        assert!(empty.is_some());
        if let Some(empty) = empty {
            let noise_only = SynthEffect::from_args(&args(&["0.5", "whitenoise"]))
                .and_then(|mut e| e.process(&empty))
                .ok();
            assert!(noise_only.is_some());
            if let Some(mut noise_buf) = noise_only {
                // Scale noise down to -26 dB (~0.05)
                let scaled_noise: Vec<f64> =
                    noise_buf.samples().iter().map(|&v| v * 0.08).collect();
                noise_buf = AudioBuffer::from_interleaved(fmt, scaled_noise.clone())
                    .ok()
                    .unwrap_or(noise_buf);

                // Build signal = 0.5s noise + 0.5s (440 Hz tone + noise)
                let mut combined = scaled_noise.clone();
                for (i, &n) in scaled_noise.iter().enumerate() {
                    let t = (i as f64) / f64::from(sr);
                    let tone = 0.5 * (2.0 * PI * 440.0 * t).sin();
                    combined.push(tone + n);
                }
                let sig_buf = AudioBuffer::from_interleaved(fmt, combined).ok();
                assert!(sig_buf.is_some());
                if let Some(sig_buf) = sig_buf {
                    let prof_path = std::env::temp_dir().join("unsetsox_test_noiseprof_unit.prof");
                    let prof_str = prof_path.to_string_lossy().into_owned();
                    let _ = build_effect("noiseprof", &args(&[&prof_str]))
                        .and_then(|mut e| e.process(&noise_buf));
                    let cleaned = build_effect("noisered", &args(&[&prof_str, "0.6"]))
                        .and_then(|mut e| e.process(&sig_buf));
                    let _ = fs::remove_file(&prof_path);
                    assert!(cleaned.is_ok());
                    if let Ok(c) = cleaned {
                        let rms_before =
                            (sig_buf.samples()[..8000].iter().map(|v| v * v).sum::<f64>() / 8000.0)
                                .sqrt();
                        let rms_after = (c.samples()[..8000].iter().map(|v| v * v).sum::<f64>()
                            / 8000.0)
                            .sqrt();
                        assert!(
                            rms_after < rms_before * 0.35,
                            "expected >=9 dB noise reduction, before={rms_before} after={rms_after}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn convolve_partitioned_fft_matches_direct_time_domain_convolution() {
        // Test across multiple block boundaries (signal=5000, ir=2500 > block_size=2048)
        let sig: Vec<f64> = (0..5000)
            .map(|i| ((i as f64) * 0.13).sin() * 0.4 + ((i as f64) * 0.037).cos() * 0.2)
            .collect();
        let ir: Vec<f64> = (0..2500)
            .map(|i| (-0.002 * (i as f64)).exp() * ((i as f64) * 0.21).cos())
            .collect();

        let fast = convolve_1d_partitioned(&sig, &ir, false);
        assert_eq!(fast.len(), sig.len() + ir.len() - 1);

        // Spot-check exact direct time-domain convolution at start, block boundaries, middle, and tail
        for &idx in &[0usize, 17, 2047, 2048, 2049, 4096, 5123, 7498] {
            let mut direct = 0.0_f64;
            let k_start = idx.saturating_sub(ir.len() - 1);
            let k_end = idx.min(sig.len() - 1);
            for k in k_start..=k_end {
                direct += sig[k] * ir[idx - k];
            }
            assert!(
                (fast[idx] - direct).abs() < 1e-9,
                "mismatch at idx={idx}: fast={} direct={direct}",
                fast[idx]
            );
        }
    }

    #[test]
    fn convolve_buffer_and_augment_pipeline_are_deterministic() {
        let fmt = AudioFormat {
            sample_rate: 16_000,
            channels: 1,
        };
        let tone: Vec<f64> = (0..8000)
            .map(|i| 0.3 * (2.0 * PI * 440.0 * (i as f64) / 16_000.0).sin())
            .collect();
        let sig = AudioBuffer::from_interleaved(fmt, tone).ok();
        let ir_fmt = AudioFormat {
            sample_rate: 16_000,
            channels: 2,
        };
        let mut ir_samples = vec![0.0_f64; 1600 * 2];
        ir_samples[0] = 1.0;
        ir_samples[1] = 0.9;
        ir_samples[400 * 2] = 0.35;
        ir_samples[450 * 2 + 1] = 0.3;
        let ir = AudioBuffer::from_interleaved(ir_fmt, ir_samples).ok();

        if let (Some(sig), Some(ir)) = (sig, ir) {
            let conv = convolve_buffer(&sig, &ir, 0.8, true, true);
            assert!(conv.is_ok());
            if let Ok(c) = conv {
                assert_eq!(c.format().channels, 2);
                assert_eq!(c.frames(), 8000);
            }

            let cfg = AugmentConfig {
                gain_db: Some((-3.0, 3.0)),
                rir_prob: 1.0,
                rir_wet: (0.5, 0.9),
                noise_prob: 1.0,
                noise_snr_db: (15.0, 25.0),
                noise_type: AugmentNoiseKind::Pink,
                bandpass_prob: 0.5,
                ..AugmentConfig::default()
            };
            let a1 = augment_buffer(&sig, &cfg, std::slice::from_ref(&ir), 12345);
            let a2 = augment_buffer(&sig, &cfg, std::slice::from_ref(&ir), 12345);
            assert!(a1.is_ok() && a2.is_ok());
            if let (Ok(b1), Ok(b2)) = (a1, a2) {
                assert_eq!(b1.samples(), b2.samples());
            }
        }
    }
}
