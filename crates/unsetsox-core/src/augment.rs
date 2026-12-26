//! Pure-Rust, zero-dependency audio synthesis, room acoustics, and spectral noise reduction:
//! - `synth`: signal & noise generator (`sine`, `square`, `triangle`, `sawtooth`, `whitenoise`, `pinknoise`, `brownnoise`, frequency sweeps)
//! - `reverb`: Schroeder/Freeverb stereo algorithmic reverb (8 damped combs + 4 allpasses + pre-delay)
//! - `echo`: multi-tap delay line with tail extension
//! - `delay`: per-channel sample/time delay
//! - `noiseprof` / `noisered`: STFT/iSTFT spectral-subtraction noise profiling and reduction

use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;

use crate::effect::{parse_sox_position, Effect};
use crate::error::{CoreError, Result};
use crate::format::{AudioFormat, MAX_BUFFER_SAMPLES};
use crate::mel::{istft_f32, stft_complex_f32};
use crate::pipeline::AudioBuffer;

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
}
