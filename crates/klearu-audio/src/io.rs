//! Pure-Rust audio buffer, RIFF/WAVE I/O, Hann-windowed polyphase sinc resampler,
//! and reproducible synthetic signal generators.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{AudioError, Result};

/// Interleaved multi-channel (or mono) floating-point PCM audio buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioBuffer {
    /// Sample rate in Hz (e.g., `16000`, `24000`, `48000`).
    pub sample_rate: u32,
    /// Number of interleaved channels (`1` = mono, `2` = stereo).
    pub channels: usize,
    /// Interleaved samples in nominal `[-1.0, 1.0]` range (`len = num_frames * channels`).
    pub samples: Vec<f32>,
}

impl AudioBuffer {
    /// Create a validated [`AudioBuffer`].
    pub fn new(sample_rate: u32, channels: usize, samples: Vec<f32>) -> Result<Self> {
        if sample_rate == 0 {
            return Err(AudioError::InvalidConfig(
                "sample_rate must be > 0".to_string(),
            ));
        }
        if channels == 0 {
            return Err(AudioError::InvalidConfig(
                "channels must be > 0".to_string(),
            ));
        }
        if samples.len() % channels != 0 {
            return Err(AudioError::DimensionMismatch {
                expected: (samples.len() / channels) * channels,
                actual: samples.len(),
                context: format!("interleaved samples for {channels} channels"),
            });
        }
        Ok(Self {
            sample_rate,
            channels,
            samples,
        })
    }

    /// Construct a single-channel (mono) audio buffer.
    pub fn mono(sample_rate: u32, samples: Vec<f32>) -> Self {
        assert!(sample_rate > 0, "sample_rate must be > 0");
        Self {
            sample_rate,
            channels: 1,
            samples,
        }
    }

    /// Number of time frames (`samples.len() / channels`).
    #[inline]
    pub fn num_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels
        }
    }

    /// Duration in seconds.
    #[inline]
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / self.sample_rate as f64
        }
    }

    /// Extract a single channel's samples (`0 <= ch < channels`).
    pub fn channel_samples(&self, ch: usize) -> Result<Vec<f32>> {
        if ch >= self.channels {
            return Err(AudioError::InvalidConfig(format!(
                "channel index {ch} out of range for {} channels",
                self.channels
            )));
        }
        let n_frames = self.num_frames();
        let mut out = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            out.push(self.samples[f * self.channels + ch]);
        }
        Ok(out)
    }

    /// Downmix to mono by arithmetic mean across channels (returns a clone if already mono).
    pub fn to_mono(&self) -> AudioBuffer {
        if self.channels == 1 {
            return self.clone();
        }
        let n_frames = self.num_frames();
        let inv_ch = 1.0_f32 / (self.channels as f32);
        let mut mono = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let base = f * self.channels;
            let mut acc = 0.0_f32;
            for c in 0..self.channels {
                acc += self.samples[base + c];
            }
            mono.push(acc * inv_ch);
        }
        AudioBuffer {
            sample_rate: self.sample_rate,
            channels: 1,
            samples: mono,
        }
    }

    /// Root-mean-square amplitude across all samples (`0.0` if empty).
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = self
            .samples
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum();
        (sum_sq / self.samples.len() as f64).sqrt() as f32
    }

    /// Peak absolute amplitude across all samples (`0.0` if empty).
    pub fn peak(&self) -> f32 {
        self.samples
            .iter()
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()))
    }

    /// Return a peak-normalized copy whose maximum absolute sample equals `target_peak`.
    /// Leaves silent buffers (`peak < 1e-12`) unchanged.
    pub fn peak_normalize(&self, target_peak: f32) -> AudioBuffer {
        let pk = self.peak();
        if pk < 1e-12 || !target_peak.is_finite() || target_peak <= 0.0 {
            return self.clone();
        }
        let scale = target_peak / pk;
        let samples = self.samples.iter().map(|&s| s * scale).collect();
        AudioBuffer {
            sample_rate: self.sample_rate,
            channels: self.channels,
            samples,
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust RIFF/WAVE Reader & Writer (PCM16 + IEEE Float32, Mono & Stereo)
// ---------------------------------------------------------------------------

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Decode a RIFF/WAVE byte buffer into an [`AudioBuffer`].
///
/// Supports mono, stereo, and multi-channel 16-bit integer PCM (`audio_format = 1`),
/// 32-bit IEEE float (`audio_format = 3`), and `WAVE_FORMAT_EXTENSIBLE` wrappers.
pub fn read_wav_bytes(data: &[u8]) -> Result<AudioBuffer> {
    if data.len() < 12 {
        return Err(AudioError::InvalidWav(
            "WAV buffer shorter than 12-byte RIFF header".to_string(),
        ));
    }
    if &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(AudioError::InvalidWav(
            "missing RIFF/WAVE header magic".to_string(),
        ));
    }

    let mut pos = 12usize;
    let mut fmt_audio_format: Option<u16> = None;
    let mut fmt_channels: Option<usize> = None;
    let mut fmt_sample_rate: Option<u32> = None;
    let mut fmt_bits_per_sample: Option<u16> = None;
    let mut raw_data: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        pos += 8;
        if pos + chunk_size > data.len() {
            return Err(AudioError::InvalidWav(format!(
                "chunk {:?} truncated: need {} bytes, have {}",
                std::str::from_utf8(chunk_id).unwrap_or("????"),
                chunk_size,
                data.len() - pos
            )));
        }
        let payload = &data[pos..pos + chunk_size];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(AudioError::InvalidWav(format!(
                    "fmt chunk too short ({} bytes)",
                    payload.len()
                )));
            }
            let mut audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]) as usize;
            let sample_rate =
                u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

            if audio_format == WAVE_FORMAT_EXTENSIBLE {
                if payload.len() < 40 {
                    return Err(AudioError::InvalidWav(
                        "WAVE_FORMAT_EXTENSIBLE fmt chunk shorter than 40 bytes".to_string(),
                    ));
                }
                // Subformat GUID first 2 bytes identify PCM (1) or IEEE float (3).
                audio_format = u16::from_le_bytes([payload[24], payload[25]]);
            }

            fmt_audio_format = Some(audio_format);
            fmt_channels = Some(channels);
            fmt_sample_rate = Some(sample_rate);
            fmt_bits_per_sample = Some(bits_per_sample);
        } else if chunk_id == b"data" {
            raw_data = Some(payload);
        }

        pos += chunk_size;
        if chunk_size % 2 == 1 && pos < data.len() {
            pos += 1; // RIFF word-alignment pad byte
        }
    }

    let audio_format = fmt_audio_format
        .ok_or_else(|| AudioError::InvalidWav("missing fmt chunk".to_string()))?;
    let channels =
        fmt_channels.ok_or_else(|| AudioError::InvalidWav("missing channel count".to_string()))?;
    let sample_rate =
        fmt_sample_rate.ok_or_else(|| AudioError::InvalidWav("missing sample rate".to_string()))?;
    let bits_per_sample = fmt_bits_per_sample
        .ok_or_else(|| AudioError::InvalidWav("missing bits_per_sample".to_string()))?;
    let pcm_bytes =
        raw_data.ok_or_else(|| AudioError::InvalidWav("missing data chunk".to_string()))?;

    if channels == 0 || sample_rate == 0 {
        return Err(AudioError::InvalidWav(format!(
            "invalid fmt parameters: channels={channels}, sample_rate={sample_rate}"
        )));
    }

    let samples: Vec<f32> = match (audio_format, bits_per_sample) {
        (WAVE_FORMAT_PCM, 16) => {
            if pcm_bytes.len() % (2 * channels) != 0 {
                return Err(AudioError::InvalidWav(format!(
                    "PCM16 data byte length {} not divisible by frame size {}",
                    pcm_bytes.len(),
                    2 * channels
                )));
            }
            let mut out = Vec::with_capacity(pcm_bytes.len() / 2);
            for pair in pcm_bytes.chunks_exact(2) {
                let v = i16::from_le_bytes([pair[0], pair[1]]);
                out.push((v as f32) / 32768.0_f32);
            }
            out
        }
        (WAVE_FORMAT_PCM, 24) => {
            if pcm_bytes.len() % (3 * channels) != 0 {
                return Err(AudioError::InvalidWav(
                    "PCM24 data byte length not aligned to frame size".to_string(),
                ));
            }
            let mut out = Vec::with_capacity(pcm_bytes.len() / 3);
            for tri in pcm_bytes.chunks_exact(3) {
                let raw = (tri[0] as i32) | ((tri[1] as i32) << 8) | ((tri[2] as i32) << 16);
                let signed = (raw << 8) >> 8;
                out.push((signed as f32) / 8_388_608.0_f32);
            }
            out
        }
        (WAVE_FORMAT_PCM, 32) => {
            if pcm_bytes.len() % (4 * channels) != 0 {
                return Err(AudioError::InvalidWav(
                    "PCM32 data byte length not aligned to frame size".to_string(),
                ));
            }
            let mut out = Vec::with_capacity(pcm_bytes.len() / 4);
            for quad in pcm_bytes.chunks_exact(4) {
                let v = i32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                out.push((v as f64 / 2_147_483_648.0_f64) as f32);
            }
            out
        }
        (WAVE_FORMAT_IEEE_FLOAT, 32) => {
            if pcm_bytes.len() % (4 * channels) != 0 {
                return Err(AudioError::InvalidWav(format!(
                    "IEEE float32 data byte length {} not divisible by frame size {}",
                    pcm_bytes.len(),
                    4 * channels
                )));
            }
            let mut out = Vec::with_capacity(pcm_bytes.len() / 4);
            for quad in pcm_bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
            }
            out
        }
        (fmt, bits) => {
            return Err(AudioError::InvalidWav(format!(
                "unsupported WAV format={fmt}, bits_per_sample={bits} (expected PCM 16/24/32 or IEEE float 32)"
            )));
        }
    };

    AudioBuffer::new(sample_rate, channels, samples)
}

/// Read a WAV file from disk into an [`AudioBuffer`].
pub fn read_wav(path: impl AsRef<Path>) -> Result<AudioBuffer> {
    let bytes = fs::read(path)?;
    read_wav_bytes(&bytes)
}

/// Encode an [`AudioBuffer`] into canonical 16-bit PCM RIFF/WAVE bytes.
pub fn encode_wav_pcm16(buf: &AudioBuffer) -> Result<Vec<u8>> {
    validate_wav_buffer(buf)?;
    let bytes_per_sample = 2u16;
    let channels_u16 = u16::try_from(buf.channels)
        .map_err(|_| AudioError::InvalidConfig("too many channels for WAV".to_string()))?;
    let data_bytes = buf
        .samples
        .len()
        .checked_mul(bytes_per_sample as usize)
        .ok_or_else(|| AudioError::InvalidWav("WAV data size overflow".to_string()))?;
    let data_u32 = u32::try_from(data_bytes)
        .map_err(|_| AudioError::InvalidWav("WAV exceeds 4 GiB RIFF limit".to_string()))?;

    let mut out = Vec::with_capacity(44 + data_bytes);
    write_wav_header(
        &mut out,
        WAVE_FORMAT_PCM,
        channels_u16,
        buf.sample_rate,
        16,
        data_u32,
    );
    for &s in &buf.samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0_f32, 1.0_f32)
        } else {
            0.0_f32
        };
        let q = if clamped <= -1.0_f32 {
            i16::MIN
        } else {
            (clamped * 32767.0_f32).round().clamp(-32768.0, 32767.0) as i16
        };
        out.extend_from_slice(&q.to_le_bytes());
    }
    Ok(out)
}

/// Write an [`AudioBuffer`] to disk as a 16-bit PCM WAV file.
pub fn write_wav_pcm16(path: impl AsRef<Path>, buf: &AudioBuffer) -> Result<()> {
    let bytes = encode_wav_pcm16(buf)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Encode an [`AudioBuffer`] into canonical 32-bit IEEE float RIFF/WAVE bytes.
pub fn encode_wav_f32(buf: &AudioBuffer) -> Result<Vec<u8>> {
    validate_wav_buffer(buf)?;
    let bytes_per_sample = 4u16;
    let channels_u16 = u16::try_from(buf.channels)
        .map_err(|_| AudioError::InvalidConfig("too many channels for WAV".to_string()))?;
    let data_bytes = buf
        .samples
        .len()
        .checked_mul(bytes_per_sample as usize)
        .ok_or_else(|| AudioError::InvalidWav("WAV data size overflow".to_string()))?;
    let data_u32 = u32::try_from(data_bytes)
        .map_err(|_| AudioError::InvalidWav("WAV exceeds 4 GiB RIFF limit".to_string()))?;

    let mut out = Vec::with_capacity(44 + data_bytes);
    write_wav_header(
        &mut out,
        WAVE_FORMAT_IEEE_FLOAT,
        channels_u16,
        buf.sample_rate,
        32,
        data_u32,
    );
    for &s in &buf.samples {
        let v = if s.is_finite() { s } else { 0.0_f32 };
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Write an [`AudioBuffer`] to disk as a 32-bit IEEE float WAV file.
pub fn write_wav_f32(path: impl AsRef<Path>, buf: &AudioBuffer) -> Result<()> {
    let bytes = encode_wav_f32(buf)?;
    fs::write(path, bytes)?;
    Ok(())
}

fn validate_wav_buffer(buf: &AudioBuffer) -> Result<()> {
    if buf.sample_rate == 0 {
        return Err(AudioError::InvalidConfig(
            "sample_rate must be > 0".to_string(),
        ));
    }
    if buf.channels == 0 {
        return Err(AudioError::InvalidConfig(
            "channels must be > 0".to_string(),
        ));
    }
    if buf.samples.len() % buf.channels != 0 {
        return Err(AudioError::DimensionMismatch {
            expected: (buf.samples.len() / buf.channels) * buf.channels,
            actual: buf.samples.len(),
            context: "WAV buffer samples".to_string(),
        });
    }
    Ok(())
}

fn write_wav_header(
    out: &mut Vec<u8>,
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data_bytes: u32,
) {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * (block_align as u32);
    let riff_size = 36u32.saturating_add(data_bytes);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM/IEEE standard fmt chunk size
    out.extend_from_slice(&audio_format.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
}

// ---------------------------------------------------------------------------
// Exact Hann-Windowed Polyphase Sinc Resampler (16k / 24k / 48k & arbitrary)
// ---------------------------------------------------------------------------

#[inline]
fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn sinc_f64(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Resample an [`AudioBuffer`] to `target_sr` Hz using exact Hann-windowed polyphase
/// sinc interpolation with anti-aliasing low-pass cutoff when downsampling.
///
/// Uses a precomputed rational polyphase filter table whenever `target_sr / gcd(src, target) <= 512`
/// (covering `16000 <-> 24000 <-> 48000 Hz` and `22050 <-> 44100 Hz` with minimal phases).
pub fn resample_linear_or_sinc(buf: &AudioBuffer, target_sr: u32) -> AudioBuffer {
    resample_sinc(buf, target_sr, 16)
}

/// Resample an [`AudioBuffer`] to `target_sr` Hz using Hann-windowed polyphase sinc
/// interpolation with configurable `half_taps` zero-crossings per side.
pub fn resample_sinc(buf: &AudioBuffer, target_sr: u32, half_taps: usize) -> AudioBuffer {
    if target_sr == 0 || buf.sample_rate == 0 || buf.channels == 0 {
        return buf.clone();
    }
    if buf.sample_rate == target_sr || buf.samples.is_empty() {
        return AudioBuffer {
            sample_rate: target_sr,
            channels: buf.channels,
            samples: buf.samples.clone(),
        };
    }

    let in_frames = buf.num_frames();
    let channels = buf.channels;
    let src_sr = buf.sample_rate;
    let out_frames = ((in_frames as f64) * (target_sr as f64) / (src_sr as f64))
        .round()
        .max(1.0) as usize;

    let ratio = (target_sr as f64) / (src_sr as f64);
    let inv_ratio = (src_sr as f64) / (target_sr as f64);
    // Anti-aliasing low-pass cutoff (<= 1.0 of source Nyquist)
    let cutoff = ratio.min(1.0);
    let half_taps = half_taps.max(4);
    let radius = ((half_taps as f64) / cutoff).ceil() as isize;
    let radius_f = radius as f64;
    let kernel_len = (2 * radius) as usize;

    let g = gcd_u32(src_sr, target_sr);
    let up = (target_sr / g) as usize;
    let down = (src_sr / g) as usize;

    let mut out_samples = vec![0.0_f32; out_frames * channels];

    if up <= 512 {
        // Exact rational polyphase filterbank: phase p = (out_idx * down) % up,
        // fractional offset frac = p / up in [0, 1).
        let mut poly_kernels = vec![0.0_f64; up * kernel_len];
        for p in 0..up {
            let frac = (p as f64) / (up as f64);
            let k_row = &mut poly_kernels[p * kernel_len..(p + 1) * kernel_len];
            let mut w_sum = 0.0_f64;
            for t in 0..kernel_len {
                // Tap offset k in [-(radius - 1) ..= radius] relative to base_idx = floor(pos)
                let rel = (t as isize) - (radius - 1);
                let x = frac - (rel as f64);
                if x.abs() < radius_f {
                    let win = 0.5 * (1.0 + (PI * x / radius_f).cos());
                    let w = cutoff * sinc_f64(cutoff * x) * win;
                    k_row[t] = w;
                    w_sum += w;
                }
            }
            if w_sum.abs() > 1e-12 {
                let inv = 1.0 / w_sum;
                for w in k_row.iter_mut() {
                    *w *= inv;
                }
            }
        }

        let in_max = (in_frames - 1) as isize;
        for o in 0..out_frames {
            let num = o * down;
            let base_idx = (num / up) as isize;
            let phase = num % up;
            let k_row = &poly_kernels[phase * kernel_len..(phase + 1) * kernel_len];

            for c in 0..channels {
                let mut acc = 0.0_f64;
                for t in 0..kernel_len {
                    let w = k_row[t];
                    if w == 0.0 {
                        continue;
                    }
                    let src_i = (base_idx + (t as isize) - (radius - 1)).clamp(0, in_max) as usize;
                    acc += w * (buf.samples[src_i * channels + c] as f64);
                }
                out_samples[o * channels + c] = acc as f32;
            }
        }
    } else {
        // Direct Hann-windowed sinc interpolation for irrational / large-ratio conversions
        let in_max = (in_frames - 1) as isize;
        let mut weights = vec![0.0_f64; kernel_len];
        for o in 0..out_frames {
            let pos = (o as f64) * inv_ratio;
            let base_idx = pos.floor() as isize;
            let frac = pos - (base_idx as f64);

            let mut w_sum = 0.0_f64;
            for t in 0..kernel_len {
                let rel = (t as isize) - (radius - 1);
                let x = frac - (rel as f64);
                if x.abs() < radius_f {
                    let win = 0.5 * (1.0 + (PI * x / radius_f).cos());
                    let w = cutoff * sinc_f64(cutoff * x) * win;
                    weights[t] = w;
                    w_sum += w;
                } else {
                    weights[t] = 0.0;
                }
            }
            let inv_sum = if w_sum.abs() > 1e-12 { 1.0 / w_sum } else { 1.0 };

            for c in 0..channels {
                let mut acc = 0.0_f64;
                for t in 0..kernel_len {
                    let w = weights[t];
                    if w == 0.0 {
                        continue;
                    }
                    let src_i = (base_idx + (t as isize) - (radius - 1)).clamp(0, in_max) as usize;
                    acc += w * (buf.samples[src_i * channels + c] as f64);
                }
                out_samples[o * channels + c] = (acc * inv_sum) as f32;
            }
        }
    }

    AudioBuffer {
        sample_rate: target_sr,
        channels,
        samples: out_samples,
    }
}

// ---------------------------------------------------------------------------
// Synthetic Acoustic Test Signal Generators
// ---------------------------------------------------------------------------

/// Synthesize a realistic voiced harmonic speech-like signal with pitch `f0_hz`
/// filtered through a cascaded all-pole vocal-tract formant bank at `formants_hz`.
///
/// Using exact 2-pole resonators per formant makes this both perceptually vowel-like
/// and an ideal ground-truth signal for verifying Levinson–Durbin LPC formant recovery.
pub fn synth_harmonic_speech_like(
    sample_rate: u32,
    duration_secs: f32,
    f0_hz: f32,
    formants_hz: &[f32],
) -> AudioBuffer {
    let n = ((sample_rate as f64) * (duration_secs.max(0.001) as f64)).round() as usize;
    let sr = sample_rate as f64;
    let nyquist = 0.48 * sr;
    let f0 = (f0_hz as f64).clamp(40.0, nyquist * 0.5);

    // 1. Bandlimited glottal-like harmonic excitation with gentle natural spectral tilt
    let max_h = ((nyquist / f0).floor() as usize).clamp(1, 60);
    let mut exc = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) / sr;
        // Subtle 4.5 Hz pitch vibrato (+/- 0.4%)
        let phase_base = 2.0 * PI * f0 * (t + (0.004 / (2.0 * PI * 4.5)) * (1.0 - (2.0 * PI * 4.5 * t).cos()));
        let mut s = 0.0_f64;
        for h in 1..=max_h {
            let hf = h as f64;
            let amp = 1.0 / hf.powf(0.85);
            s += amp * (hf * phase_base).cos();
        }
        exc[i] = s;
    }

    // 2. Cascade exact 2nd-order all-pole vocal-tract resonators for each formant
    let mut sig = exc;
    for (idx, &f_hz) in formants_hz.iter().enumerate() {
        let f = f_hz as f64;
        if f <= 20.0 || f >= nyquist {
            continue;
        }
        // Narrow realistic vocal-tract formant bandwidths (70..160 Hz)
        let bw = 70.0 + 30.0 * (idx as f64);
        let r = (-PI * bw / sr).exp();
        let omega = 2.0 * PI * f / sr;
        let a1 = -2.0 * r * omega.cos();
        let a2 = r * r;
        let gain = (1.0 - r) * (1.0 + r * r - 2.0 * r * omega.cos()).sqrt().max(1e-3);

        let mut y = vec![0.0_f64; n];
        let mut y1 = 0.0_f64;
        let mut y2 = 0.0_f64;
        for i in 0..n {
            let cur = gain * sig[i] - a1 * y1 - a2 * y2;
            y[i] = cur;
            y2 = y1;
            y1 = cur;
        }
        sig = y;
    }

    // 3. Smooth fade-in / fade-out envelope (up to 15 ms each side)
    apply_fade_f64(&mut sig, sample_rate, 0.015);
    let samples: Vec<f32> = sig.into_iter().map(|v| v as f32).collect();
    AudioBuffer::mono(sample_rate, samples).peak_normalize(0.85)
}

/// Synthesize a smooth linear frequency-sweep chirp from `f_start_hz` to `f_end_hz`.
pub fn synth_chirp(
    sample_rate: u32,
    duration_secs: f32,
    f_start_hz: f32,
    f_end_hz: f32,
) -> AudioBuffer {
    let dur = duration_secs.max(0.001) as f64;
    let n = ((sample_rate as f64) * dur).round() as usize;
    let sr = sample_rate as f64;
    let f0 = f_start_hz as f64;
    let f1 = f_end_hz as f64;
    let rate = (f1 - f0) / dur;

    let mut sig = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) / sr;
        let phase = 2.0 * PI * (f0 * t + 0.5 * rate * t * t);
        sig[i] = phase.sin();
    }

    apply_fade_f64(&mut sig, sample_rate, 0.01);
    let samples: Vec<f32> = sig.into_iter().map(|v| v as f32).collect();
    AudioBuffer::mono(sample_rate, samples).peak_normalize(0.85)
}

/// Synthesize a polyphonic harmonic chord containing fundamentals `freqs_hz` plus
/// overtones (`1x, 2x, 3x, 4x`) with natural exponential decay envelope.
pub fn synth_chord(sample_rate: u32, duration_secs: f32, freqs_hz: &[f32]) -> AudioBuffer {
    let dur = duration_secs.max(0.001) as f64;
    let n = ((sample_rate as f64) * dur).round() as usize;
    let sr = sample_rate as f64;
    let nyquist = 0.48 * sr;
    let overtone_weights = [1.0_f64, 0.45, 0.22, 0.10];

    let mut sig = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) / sr;
        let decay = (-1.2 * t / dur).exp();
        let mut acc = 0.0_f64;
        for &f in freqs_hz {
            let f_base = f as f64;
            if f_base <= 0.0 {
                continue;
            }
            for (h_idx, &w) in overtone_weights.iter().enumerate() {
                let fh = f_base * ((h_idx + 1) as f64);
                if fh < nyquist {
                    acc += w * (2.0 * PI * fh * t).sin();
                }
            }
        }
        sig[i] = acc * decay;
    }

    apply_fade_f64(&mut sig, sample_rate, 0.015);
    let samples: Vec<f32> = sig.into_iter().map(|v| v as f32).collect();
    AudioBuffer::mono(sample_rate, samples).peak_normalize(0.85)
}

fn apply_fade_f64(sig: &mut [f64], sample_rate: u32, fade_secs: f64) {
    let n = sig.len();
    let fade = (((sample_rate as f64) * fade_secs).round() as usize).min(n / 4);
    if fade == 0 {
        return;
    }
    for i in 0..fade {
        let w = 0.5 * (1.0 - (PI * (i as f64) / (fade as f64)).cos());
        sig[i] *= w;
        sig[n - 1 - i] *= w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wav_pcm16_and_f32_mono_stereo_roundtrip() {
        let mono = synth_chord(24_000, 0.15, &[261.63, 329.63, 392.00]);
        let pcm_bytes = encode_wav_pcm16(&mono).unwrap();
        let decoded_pcm = read_wav_bytes(&pcm_bytes).unwrap();
        assert_eq!(decoded_pcm.sample_rate, 24_000);
        assert_eq!(decoded_pcm.channels, 1);
        assert_eq!(decoded_pcm.samples.len(), mono.samples.len());
        let max_pcm_err = mono
            .samples
            .iter()
            .zip(decoded_pcm.samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_pcm_err < 1e-4, "PCM16 max err too high: {max_pcm_err}");

        // Stereo IEEE float32 exact bit-for-bit roundtrip
        let left = synth_chirp(48_000, 0.1, 220.0, 880.0);
        let right = synth_harmonic_speech_like(48_000, 0.1, 140.0, &[700.0, 1220.0, 2600.0]);
        let frames = left.num_frames().min(right.num_frames());
        let mut stereo_samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            stereo_samples.push(left.samples[i]);
            stereo_samples.push(right.samples[i]);
        }
        let stereo = AudioBuffer::new(48_000, 2, stereo_samples).unwrap();
        let f32_bytes = encode_wav_f32(&stereo).unwrap();
        let decoded_f32 = read_wav_bytes(&f32_bytes).unwrap();
        assert_eq!(decoded_f32, stereo);

        let downmixed = decoded_f32.to_mono();
        assert_eq!(downmixed.channels, 1);
        assert_eq!(downmixed.num_frames(), frames);
        assert!(downmixed.rms() > 0.05);
    }

    #[test]
    fn test_polyphase_sinc_resampler_16k_24k_48k_preserves_tone() {
        // Pure 440 Hz sine wave at 48 kHz -> downsample to 16 kHz -> upsample to 24 kHz -> back to 48 kHz
        let sr = 48_000u32;
        let dur = 0.25_f64;
        let n = (sr as f64 * dur) as usize;
        let f = 440.0_f64;
        let samples: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * f * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let orig = AudioBuffer::mono(sr, samples);

        let at_16k = resample_linear_or_sinc(&orig, 16_000);
        assert_eq!(at_16k.sample_rate, 16_000);
        assert_eq!(at_16k.num_frames(), 4_000);

        let at_24k = resample_linear_or_sinc(&at_16k, 24_000);
        assert_eq!(at_24k.sample_rate, 24_000);
        assert_eq!(at_24k.num_frames(), 6_000);

        let back_48k = resample_linear_or_sinc(&at_24k, 48_000);
        assert_eq!(back_48k.sample_rate, 48_000);
        assert_eq!(back_48k.num_frames(), n);

        // Compare interior (excluding 64-sample filter edge transients)
        let mut sig_pow = 0.0_f64;
        let mut err_pow = 0.0_f64;
        for i in 128..(n - 128) {
            let a = orig.samples[i] as f64;
            let b = back_48k.samples[i] as f64;
            sig_pow += a * a;
            err_pow += (a - b) * (a - b);
        }
        let snr_db = 10.0 * (sig_pow / err_pow.max(1e-20)).log10();
        assert!(
            snr_db > 45.0,
            "48k->16k->24k->48k sinc resampling SNR too low: {snr_db:.2} dB"
        );
    }

    #[test]
    fn test_peak_normalize_and_silence_safety() {
        let silent = AudioBuffer::mono(16_000, vec![0.0; 1024]);
        assert_eq!(silent.rms(), 0.0);
        let norm = silent.peak_normalize(0.9);
        assert_eq!(norm.peak(), 0.0);

        let tone = synth_chirp(16_000, 0.1, 300.0, 1200.0).peak_normalize(0.5);
        assert!((tone.peak() - 0.5).abs() < 1e-6);
    }
}
