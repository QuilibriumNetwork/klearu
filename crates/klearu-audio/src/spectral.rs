//! Pure-Rust spectral analysis, Constant-Q Gabor tight frames, Mallat 1D wavelet
//! scattering, Levinson–Durbin Toeplitz LPC envelopes, and Anderson-Accelerated
//! Griffin–Lim phase retrieval.
//!
//! All FFT/IFFT transforms reuse [`klearu_accel::ldr::{fft_inplace, ifft_inplace, Complex}`].

use std::f64::consts::PI;

use klearu_accel::ldr::{fft_inplace, ifft_inplace, Complex};
use serde::{Deserialize, Serialize};

use crate::error::{AudioError, Result};

// ---------------------------------------------------------------------------
// Deterministic PRNG helper for phase initialization
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

// ---------------------------------------------------------------------------
// 1. Radix-2 STFT & Exact COLA ISTFT
// ---------------------------------------------------------------------------

/// Analysis/synthesis window function for STFT/ISTFT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowKind {
    /// Periodic Hann window `0.5 * (1 - cos(2*pi*n/N))` (exact COLA for 50% & 75% overlap).
    Hann,
    /// Square-root periodic Hann window (self-dual COLA window: `sum w[n - mH]^2 == const`).
    SqrtHann,
    /// Periodic Hamming window `0.54 - 0.46 * cos(2*pi*n/N)`.
    Hamming,
}

/// Configuration for centered radix-2 STFT / ISTFT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StftConfig {
    /// Power-of-two FFT frame length (`N`).
    pub n_fft: usize,
    /// Frame hop length in samples (`H`).
    pub hop_length: usize,
    /// Window family.
    pub window_kind: WindowKind,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            n_fft: 512,
            hop_length: 128,
            window_kind: WindowKind::Hann,
        }
    }
}

impl StftConfig {
    /// Validate STFT parameters (`n_fft` power of two >= 4, `0 < hop_length <= n_fft`).
    pub fn validate(&self) -> Result<()> {
        if self.n_fft < 4 || !self.n_fft.is_power_of_two() {
            return Err(AudioError::InvalidConfig(format!(
                "StftConfig::n_fft must be a power of two >= 4, got {}",
                self.n_fft
            )));
        }
        if self.hop_length == 0 || self.hop_length > self.n_fft {
            return Err(AudioError::InvalidConfig(format!(
                "StftConfig::hop_length must lie in 1..={}, got {}",
                self.n_fft, self.hop_length
            )));
        }
        Ok(())
    }

    /// Number of one-sided non-negative frequency bins (`n_fft / 2 + 1`).
    #[inline]
    pub const fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Generate the periodic analysis/synthesis window of length `n_fft`.
    pub fn window(&self) -> Vec<f64> {
        let n = self.n_fft;
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let phase = 2.0 * PI * (i as f64) / (n as f64);
            let val = match self.window_kind {
                WindowKind::Hann => 0.5 * (1.0 - phase.cos()),
                WindowKind::SqrtHann => (0.5 * (1.0 - phase.cos())).max(0.0).sqrt(),
                WindowKind::Hamming => 0.54 - 0.46 * phase.cos(),
            };
            w.push(val);
        }
        w
    }
}

/// One-sided complex STFT spectrogram (`[n_frames, n_bins]`, row-major).
#[derive(Debug, Clone)]
pub struct ComplexSpectrogram {
    /// Number of STFT time frames.
    pub n_frames: usize,
    /// Number of one-sided frequency bins (`n_fft / 2 + 1`).
    pub n_bins: usize,
    /// FFT size `N`.
    pub n_fft: usize,
    /// Hop length `H`.
    pub hop_length: usize,
    /// Row-major complex bins `[n_frames * n_bins]`.
    pub data: Vec<Complex>,
}

impl ComplexSpectrogram {
    /// Compute magnitude spectrogram `|X[t, f]|` (`[n_frames, n_bins]`).
    pub fn magnitudes(&self) -> Vec<f32> {
        self.data.iter().map(|z| z.norm() as f32).collect()
    }

    /// Compute phase spectrogram `arg(X[t, f])` in `[-pi, pi]` (`[n_frames, n_bins]`).
    pub fn phases(&self) -> Vec<f32> {
        self.data
            .iter()
            .map(|z| z.im.atan2(z.re) as f32)
            .collect()
    }

    /// Construct from magnitude and phase arrays (`[n_frames * n_bins]`).
    pub fn from_mag_phase(
        mag: &[f32],
        phase: &[f32],
        n_frames: usize,
        cfg: &StftConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let n_bins = cfg.n_bins();
        let expected = n_frames * n_bins;
        if mag.len() != expected || phase.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: mag.len().min(phase.len()),
                context: "ComplexSpectrogram::from_mag_phase".to_string(),
            });
        }
        let data = mag
            .iter()
            .zip(phase.iter())
            .map(|(&m, &p)| Complex::from_polar(m.max(0.0) as f64, p as f64))
            .collect();
        Ok(Self {
            n_frames,
            n_bins,
            n_fft: cfg.n_fft,
            hop_length: cfg.hop_length,
            data,
        })
    }
}

/// Centered radix-2 Short-Time Fourier Transform (`STFT`) using `klearu_accel::ldr::fft_inplace`.
///
/// Zero-pads by `n_fft / 2` on the left (and sufficiently on the right to cover the tail)
/// so every sample of `signal` lies strictly inside full COLA overlap (`roundtrip err < 1e-6`).
pub fn stft(signal: &[f32], cfg: &StftConfig) -> Result<ComplexSpectrogram> {
    cfg.validate()?;
    let n_fft = cfg.n_fft;
    let hop = cfg.hop_length;
    let n_bins = cfg.n_bins();
    if signal.is_empty() {
        return Ok(ComplexSpectrogram {
            n_frames: 0,
            n_bins,
            n_fft,
            hop_length: hop,
            data: Vec::new(),
        });
    }

    let pad_left = n_fft / 2;
    let n_frames = (signal.len() + hop - 1) / hop + 1;
    let padded_len = (n_frames - 1) * hop + n_fft;

    let mut padded = vec![0.0_f64; padded_len];
    for (i, &s) in signal.iter().enumerate() {
        padded[pad_left + i] = s as f64;
    }

    let win = cfg.window();
    let mut data = vec![Complex::zero(); n_frames * n_bins];
    let mut frame_buf = vec![Complex::zero(); n_fft];

    for f in 0..n_frames {
        let start = f * hop;
        for i in 0..n_fft {
            frame_buf[i] = Complex::new(padded[start + i] * win[i], 0.0);
        }
        fft_inplace(&mut frame_buf);
        data[f * n_bins..(f + 1) * n_bins].copy_from_slice(&frame_buf[..n_bins]);
    }

    Ok(ComplexSpectrogram {
        n_frames,
        n_bins,
        n_fft,
        hop_length: hop,
        data,
    })
}

/// Exact weighted-overlap-add Inverse Short-Time Fourier Transform (`ISTFT`) using
/// `klearu_accel::ldr::ifft_inplace`.
///
/// Divides each sample by the exact squared-window overlap sum $\sum_m w^2[n - mH]$,
/// giving the minimum-L2-error canonical dual synthesis (`max |x - istft(stft(x))| < 1e-6`).
pub fn istft(
    spec: &ComplexSpectrogram,
    cfg: &StftConfig,
    expected_len: Option<usize>,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    let n_fft = cfg.n_fft;
    let hop = cfg.hop_length;
    let n_bins = cfg.n_bins();
    if spec.n_bins != n_bins || spec.n_fft != n_fft {
        return Err(AudioError::DimensionMismatch {
            expected: n_bins,
            actual: spec.n_bins,
            context: "istft spectrogram bins vs StftConfig".to_string(),
        });
    }
    if spec.data.len() != spec.n_frames * n_bins {
        return Err(AudioError::DimensionMismatch {
            expected: spec.n_frames * n_bins,
            actual: spec.data.len(),
            context: "istft spectrogram data length".to_string(),
        });
    }
    if spec.n_frames == 0 {
        return Ok(Vec::new());
    }

    let pad_left = n_fft / 2;
    let padded_len = (spec.n_frames - 1) * hop + n_fft;
    let win = cfg.window();

    let mut acc = vec![0.0_f64; padded_len];
    let mut norm = vec![0.0_f64; padded_len];
    let mut frame_buf = vec![Complex::zero(); n_fft];

    for f in 0..spec.n_frames {
        let row = &spec.data[f * n_bins..(f + 1) * n_bins];
        frame_buf[0] = Complex::new(row[0].re, 0.0);
        for k in 1..(n_bins - 1) {
            frame_buf[k] = row[k];
            frame_buf[n_fft - k] = row[k].conj();
        }
        frame_buf[n_bins - 1] = Complex::new(row[n_bins - 1].re, 0.0);

        ifft_inplace(&mut frame_buf);

        let start = f * hop;
        for i in 0..n_fft {
            let wi = win[i];
            acc[start + i] += frame_buf[i].re * wi;
            norm[start + i] += wi * wi;
        }
    }

    let default_len = (spec.n_frames - 1) * hop;
    let out_len = expected_len.unwrap_or(default_len);
    let mut out = vec![0.0_f32; out_len];
    for i in 0..out_len {
        let idx = pad_left + i;
        if idx < padded_len && norm[idx] > 1e-12 {
            out[i] = (acc[idx] / norm[idx]) as f32;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. Mel & Constant-Q Gabor Tight-Frame Filterbanks
// ---------------------------------------------------------------------------

#[inline]
fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// Triangular Slaney-normalized Mel filterbank operating on one-sided STFT bins.
#[derive(Debug, Clone)]
pub struct MelFilterbank {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub n_bins: usize,
    pub n_mels: usize,
    pub f_min: f32,
    pub f_max: f32,
    /// Row-major filter weights `[n_mels, n_bins]`.
    pub weights: Vec<f32>,
}

impl MelFilterbank {
    /// Construct a triangular Mel filterbank with Slaney area normalization.
    pub fn new(
        sample_rate: u32,
        n_fft: usize,
        n_mels: usize,
        f_min: f32,
        f_max: f32,
    ) -> Result<Self> {
        if sample_rate == 0 || n_fft < 4 || !n_fft.is_power_of_two() || n_mels == 0 {
            return Err(AudioError::InvalidConfig(
                "invalid MelFilterbank dimensions".to_string(),
            ));
        }
        let nyq = (sample_rate as f64) * 0.5;
        let f_lo = (f_min as f64).clamp(0.0, nyq - 1.0);
        let f_hi = (f_max as f64).clamp(f_lo + 1.0, nyq);
        let n_bins = n_fft / 2 + 1;

        let mel_lo = hz_to_mel(f_lo);
        let mel_hi = hz_to_mel(f_hi);
        let mut hz_pts = Vec::with_capacity(n_mels + 2);
        for i in 0..(n_mels + 2) {
            let m = mel_lo + (mel_hi - mel_lo) * (i as f64) / ((n_mels + 1) as f64);
            hz_pts.push(mel_to_hz(m));
        }

        let mut weights = vec![0.0_f32; n_mels * n_bins];
        for m in 0..n_mels {
            let f_left = hz_pts[m];
            let f_center = hz_pts[m + 1];
            let f_right = hz_pts[m + 2];
            let enorm = 2.0 / (f_right - f_left).max(1e-9);
            let mut row_sum = 0.0_f64;

            for b in 0..n_bins {
                let freq = (b as f64) * (sample_rate as f64) / (n_fft as f64);
                let w = if freq >= f_left && freq <= f_center {
                    (freq - f_left) / (f_center - f_left).max(1e-9)
                } else if freq > f_center && freq <= f_right {
                    (f_right - freq) / (f_right - f_center).max(1e-9)
                } else {
                    0.0
                };
                let scaled = w * enorm;
                weights[m * n_bins + b] = scaled as f32;
                row_sum += scaled;
            }
            // Safeguard narrow low-frequency mel bands spanning < 1 FFT bin
            if row_sum < 1e-9 {
                let nearest = ((f_center * (n_fft as f64) / (sample_rate as f64)).round() as usize)
                    .min(n_bins - 1);
                weights[m * n_bins + nearest] = enorm as f32;
            }
        }

        Ok(Self {
            sample_rate,
            n_fft,
            n_bins,
            n_mels,
            f_min: f_lo as f32,
            f_max: f_hi as f32,
            weights,
        })
    }

    /// Project a magnitude spectrogram `[n_frames, n_bins]` into Mel energies `[n_frames, n_mels]`.
    pub fn apply_magnitude(&self, mag_spec: &[f32], n_frames: usize) -> Result<Vec<f32>> {
        if mag_spec.len() != n_frames * self.n_bins {
            return Err(AudioError::DimensionMismatch {
                expected: n_frames * self.n_bins,
                actual: mag_spec.len(),
                context: "MelFilterbank::apply_magnitude".to_string(),
            });
        }
        let mut out = vec![0.0_f32; n_frames * self.n_mels];
        for t in 0..n_frames {
            let src = &mag_spec[t * self.n_bins..(t + 1) * self.n_bins];
            let dst = &mut out[t * self.n_mels..(t + 1) * self.n_mels];
            for m in 0..self.n_mels {
                let w_row = &self.weights[m * self.n_bins..(m + 1) * self.n_bins];
                let mut acc = 0.0_f64;
                for b in 0..self.n_bins {
                    acc += (w_row[b] as f64) * (src[b] as f64);
                }
                dst[m] = acc as f32;
            }
        }
        Ok(out)
    }

    /// Compute channel-first log-Mel spectrogram `[n_mels, n_frames]` (directly usable by
    /// Audio-JEPA and Audio MeanFlow).
    pub fn log_mel_ct(&self, signal: &[f32], stft_cfg: &StftConfig) -> Result<(Vec<f32>, usize)> {
        let spec = stft(signal, stft_cfg)?;
        let mag = spec.magnitudes();
        let mel_tf = self.apply_magnitude(&mag, spec.n_frames)?;
        let mut mel_ct = vec![0.0_f32; self.n_mels * spec.n_frames];
        for t in 0..spec.n_frames {
            for m in 0..self.n_mels {
                mel_ct[m * spec.n_frames + t] = (mel_tf[t * self.n_mels + m].max(1e-6)).ln();
            }
        }
        Ok((mel_ct, spec.n_frames))
    }

    /// Approximate non-negative inversion from channel-first log-Mel `[n_mels, n_frames]`
    /// back to linear STFT magnitude `[n_frames, n_bins]` (for Griffin–Lim waveform actualization).
    pub fn invert_log_mel_ct(&self, log_mel_ct: &[f32], n_frames: usize) -> Result<Vec<f32>> {
        if log_mel_ct.len() != self.n_mels * n_frames {
            return Err(AudioError::DimensionMismatch {
                expected: self.n_mels * n_frames,
                actual: log_mel_ct.len(),
                context: "MelFilterbank::invert_log_mel_ct".to_string(),
            });
        }
        // Normalize transpose columns by sum of filter weights touching each bin (non-negative pseudo-inverse)
        let mut col_norm = vec![0.0_f64; self.n_bins];
        for m in 0..self.n_mels {
            for b in 0..self.n_bins {
                let w = self.weights[m * self.n_bins + b] as f64;
                col_norm[b] += w * w;
            }
        }
        let mut mag = vec![0.0_f32; n_frames * self.n_bins];
        for t in 0..n_frames {
            let dst = &mut mag[t * self.n_bins..(t + 1) * self.n_bins];
            for m in 0..self.n_mels {
                let mel_val = log_mel_ct[m * n_frames + t].clamp(-14.0, 12.0).exp() as f64;
                let w_row = &self.weights[m * self.n_bins..(m + 1) * self.n_bins];
                for b in 0..self.n_bins {
                    let w = w_row[b] as f64;
                    if w > 0.0 {
                        dst[b] += (w * mel_val) as f32;
                    }
                }
            }
            for b in 0..self.n_bins {
                let denom = col_norm[b] + 1e-6;
                dst[b] = ((dst[b] as f64) / denom).max(0.0) as f32;
            }
        }
        Ok(mag)
    }
}

/// Log-frequency Constant-Q Analytic Gabor Tight-Frame Filterbank.
///
/// Center frequencies obey $f_k = f_{\min} \cdot 2^{k / B}$ (`bins_per_octave = B`), so
/// multiplicative pitch shifts $f \mapsto 2^{s/B} f$ map to **exact translations**
/// $k \mapsto k + s$ along the filter axis. Each filter is Littlewood–Paley normalized
/// to form a near-Parseval analytic tight frame across the passband.
#[derive(Debug, Clone)]
pub struct ConstantQGaborBank {
    pub sample_rate: u32,
    /// Power-of-two analysis FFT length.
    pub n_fft: usize,
    /// Log-frequency resolution `B` (filters per octave, e.g., `12` = semitone spacing).
    pub bins_per_octave: usize,
    /// Center frequencies `f_k` in Hz (ascending).
    pub center_freqs_hz: Vec<f64>,
    /// Quality factor `Q = f_k / bandwidth_k`.
    pub q_factor: f64,
    /// Frequency-domain analytic Gabor transfer functions `[n_filters, n_fft]` (real-valued
    /// positive-frequency Gaussians with zero-mean admissibility correction).
    pub filters_freq: Vec<f64>,
    /// Low-pass scaling function `phi(omega)` of length `n_fft` covering `[0, f_min]`.
    pub lowpass_freq: Vec<f64>,
}

impl ConstantQGaborBank {
    /// Build a log-frequency Constant-Q Gabor tight-frame filterbank on FFT size `n_fft`.
    pub fn new(
        sample_rate: u32,
        n_fft: usize,
        f_min_hz: f64,
        f_max_hz: f64,
        bins_per_octave: usize,
    ) -> Result<Self> {
        if sample_rate == 0 || n_fft < 16 || !n_fft.is_power_of_two() || bins_per_octave == 0 {
            return Err(AudioError::InvalidConfig(
                "invalid ConstantQGaborBank parameters".to_string(),
            ));
        }
        let nyq = (sample_rate as f64) * 0.5;
        let f_lo = f_min_hz.clamp(20.0, nyq * 0.4);
        let f_hi = f_max_hz.clamp(f_lo * 1.5, nyq * 0.92);

        let b = bins_per_octave as f64;
        // Constant-Q bandwidth calibrated so adjacent Gaussians overlap cleanly at ~0.5
        let q_factor = 1.0 / (2.0_f64.powf(1.0 / b) - 1.0);
        let sigma_ratio = 0.65 / q_factor; // sigma_k = f_k * sigma_ratio

        let mut center_freqs_hz = Vec::new();
        let mut k = 0usize;
        loop {
            let fk = f_lo * 2.0_f64.powf((k as f64) / b);
            if fk > f_hi {
                break;
            }
            center_freqs_hz.push(fk);
            k += 1;
        }
        if center_freqs_hz.is_empty() {
            return Err(AudioError::InvalidConfig(
                "ConstantQGaborBank generated zero filters".to_string(),
            ));
        }

        let n_filters = center_freqs_hz.len();
        let mut filters_freq = vec![0.0_f64; n_filters * n_fft];
        let half = n_fft / 2;
        let df = (sample_rate as f64) / (n_fft as f64);

        // Analytic positive-frequency Gabor wavelets (bins 0..=n_fft/2; negative freqs = 0)
        for (idx, &fk) in center_freqs_hz.iter().enumerate() {
            let sigma = (fk * sigma_ratio).max(1.25 * df);
            let inv_2s2 = 0.5 / (sigma * sigma);
            let dc_corr = (-fk * fk * inv_2s2).exp();
            let row = &mut filters_freq[idx * n_fft..(idx + 1) * n_fft];
            for bin in 0..=half {
                let freq = (bin as f64) * df;
                let g = (-(freq - fk) * (freq - fk) * inv_2s2).exp();
                let corr = dc_corr * (-(freq * freq) * inv_2s2).exp();
                row[bin] = (g - corr).max(0.0);
            }
        }

        // Low-pass scaling function phi covering [0, f_min]
        let sigma_lp = (f_lo * 0.85).max(1.5 * df);
        let inv_2lp = 0.5 / (sigma_lp * sigma_lp);
        let mut lowpass_freq = vec![0.0_f64; n_fft];
        for bin in 0..n_fft {
            let signed_bin = if bin <= half {
                bin as f64
            } else {
                (bin as f64) - (n_fft as f64)
            };
            let freq = signed_bin * df;
            lowpass_freq[bin] = (-(freq * freq) * inv_2lp).exp();
        }

        // Littlewood–Paley tight-frame normalization across positive frequencies:
        // Ensure 0.5 * sum_k |psi_k(w)|^2 + |phi(w)|^2 <= 1 (and == 1 inside passband).
        let mut lp_max = 0.0_f64;
        let mut lp_pos = vec![0.0_f64; half + 1];
        for bin in 0..=half {
            let mut sum_sq = lowpass_freq[bin] * lowpass_freq[bin];
            for idx in 0..n_filters {
                let v = filters_freq[idx * n_fft + bin];
                sum_sq += 0.5 * v * v;
            }
            lp_pos[bin] = sum_sq;
            if sum_sq > lp_max {
                lp_max = sum_sq;
            }
        }
        let global_scale = if lp_max > 1e-12 {
            1.0 / lp_max.sqrt()
        } else {
            1.0
        };
        for idx in 0..n_filters {
            let row = &mut filters_freq[idx * n_fft..(idx + 1) * n_fft];
            for bin in 0..=half {
                // Smooth passband equalization inside [f_lo, f_hi]
                let freq = (bin as f64) * df;
                let s = if freq >= f_lo && freq <= f_hi && lp_pos[bin] > 1e-6 {
                    1.0 / lp_pos[bin].sqrt()
                } else {
                    global_scale
                };
                row[bin] *= s;
            }
        }
        for bin in 0..n_fft {
            lowpass_freq[bin] *= global_scale;
        }

        Ok(Self {
            sample_rate,
            n_fft,
            bins_per_octave,
            center_freqs_hz,
            q_factor,
            filters_freq,
            lowpass_freq,
        })
    }

    /// Number of Constant-Q bandpass wavelets.
    #[inline]
    pub fn num_filters(&self) -> usize {
        self.center_freqs_hz.len()
    }

    /// Littlewood–Paley frame bounds `(A, B)` across the interior passband `[f_min * 1.2, f_max * 0.85]`.
    pub fn passband_frame_bounds(&self) -> (f64, f64) {
        let half = self.n_fft / 2;
        let df = (self.sample_rate as f64) / (self.n_fft as f64);
        let f_lo = self.center_freqs_hz[0] * 1.2;
        let f_hi = *self.center_freqs_hz.last().unwrap() * 0.85;
        let n_f = self.num_filters();
        let mut min_v = f64::INFINITY;
        let mut max_v = 0.0_f64;
        for bin in 1..=half {
            let freq = (bin as f64) * df;
            if freq < f_lo || freq > f_hi {
                continue;
            }
            let mut acc = self.lowpass_freq[bin] * self.lowpass_freq[bin];
            for idx in 0..n_f {
                let v = self.filters_freq[idx * self.n_fft + bin];
                acc += 0.5 * v * v;
            }
            min_v = min_v.min(acc);
            max_v = max_v.max(acc);
        }
        if !min_v.is_finite() {
            (0.0, 0.0)
        } else {
            (min_v, max_v)
        }
    }

    /// Compute Constant-Q Gabor wavelet modulus `[n_filters, n_fft]` via radix-2 FFT.
    /// Signals shorter than `n_fft` are zero-padded; longer signals are truncated to `n_fft`.
    pub fn modulus_scalogram(&self, signal: &[f32]) -> Vec<f32> {
        let n = self.n_fft;
        let n_f = self.num_filters();
        let mut x_spec = vec![Complex::zero(); n];
        let copy_len = signal.len().min(n);
        for i in 0..copy_len {
            x_spec[i] = Complex::new(signal[i] as f64, 0.0);
        }
        fft_inplace(&mut x_spec);

        let mut out = vec![0.0_f32; n_f * n];
        let mut buf = vec![Complex::zero(); n];
        for k in 0..n_f {
            let h = &self.filters_freq[k * n..(k + 1) * n];
            for i in 0..n {
                buf[i] = x_spec[i].scale(h[i]);
            }
            ifft_inplace(&mut buf);
            let dst = &mut out[k * n..(k + 1) * n];
            for i in 0..n {
                dst[i] = buf[i].norm() as f32;
            }
        }
        out
    }

    /// Compute the time-averaged Constant-Q spectral profile `[n_filters]` (invariant to
    /// time translation and equivariant to pitch shifts `f -> 2^(s/B) f`).
    pub fn mean_energy_profile(&self, signal: &[f32]) -> Vec<f32> {
        let n = self.n_fft;
        let n_f = self.num_filters();
        let mut x_spec = vec![Complex::zero(); n];
        let copy_len = signal.len().min(n);
        for i in 0..copy_len {
            x_spec[i] = Complex::new(signal[i] as f64, 0.0);
        }
        fft_inplace(&mut x_spec);

        // By Parseval's theorem, mean_t |x * psi_k(t)|^2 == (1/N^2) sum_w |X(w) psi_k(w)|^2!
        let inv_n2 = 1.0 / ((n as f64) * (n as f64));
        let mut profile = vec![0.0_f32; n_f];
        for k in 0..n_f {
            let h = &self.filters_freq[k * n..(k + 1) * n];
            let mut e = 0.0_f64;
            for i in 0..=(n / 2) {
                let hw = h[i];
                if hw > 0.0 {
                    e += x_spec[i].norm_sq() * hw * hw;
                }
            }
            profile[k] = (e * inv_n2).sqrt() as f32;
        }
        profile
    }
}

// ---------------------------------------------------------------------------
// 3. Mallat (2012) Zero-Weight 2-Layer 1D Wavelet Scattering (`AudioScattering1d`)
// ---------------------------------------------------------------------------

/// Output of the zero-weight 2-layer 1D Time-Frequency Wavelet Scattering transform.
#[derive(Debug, Clone)]
pub struct Scattering1dOutput {
    /// Zeroth-order local time average `[1, n_frames]`.
    pub s0: Vec<f32>,
    /// First-order log-frequency wavelet scattering `[n_s1, n_frames]`.
    pub s1: Vec<f32>,
    /// Second-order modulation scattering `[n_s2, n_frames]`.
    pub s2: Vec<f32>,
    /// Number of subsampled time frames `N / hop_t`.
    pub n_frames: usize,
    /// Number of 1st-order paths (`n_psi1`).
    pub n_s1: usize,
    /// Number of 2nd-order paths `(lambda_1, lambda_2)` with `f(lambda_2) < f(lambda_1)`.
    pub n_s2: usize,
}

impl Scattering1dOutput {
    /// Total scattering feature channels `1 + n_s1 + n_s2`.
    #[inline]
    pub fn total_channels(&self) -> usize {
        1 + self.n_s1 + self.n_s2
    }

    /// Stack `[S_0; S_1; S_2]` into a channel-first feature matrix `[total_channels, n_frames]`.
    pub fn to_frame_matrix(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.total_channels() * self.n_frames);
        out.extend_from_slice(&self.s0);
        out.extend_from_slice(&self.s1);
        out.extend_from_slice(&self.s2);
        out
    }

    /// Time-pooled shift-invariant audio timbre/texture descriptor (`[total_channels]`).
    pub fn pooled_descriptor(&self) -> Vec<f32> {
        let nf = self.n_frames.max(1) as f64;
        let mut desc = Vec::with_capacity(self.total_channels());
        desc.push((self.s0.iter().map(|&v| v as f64).sum::<f64>() / nf) as f32);
        for c in 0..self.n_s1 {
            let row = &self.s1[c * self.n_frames..(c + 1) * self.n_frames];
            desc.push((row.iter().map(|&v| v as f64).sum::<f64>() / nf) as f32);
        }
        for c in 0..self.n_s2 {
            let row = &self.s2[c * self.n_frames..(c + 1) * self.n_frames];
            desc.push((row.iter().map(|&v| v as f64).sum::<f64>() / nf) as f32);
        }
        desc
    }
}

/// Mallat (2012) zero-weight 2-layer 1D Time-Frequency Wavelet Scattering transform.
///
/// Computes deformation-stable and time-shift-invariant descriptors $(S_0, S_1, S_2)$
/// over a log-frequency Constant-Q first-order Gabor bank $\psi_1$ (`Q_1` bins/octave)
/// and broad second-order modulation bank $\psi_2$ (`Q_2 = 1`–`2` bins/octave) averaged
/// by Gaussian low-pass $\phi_T$ of temporal invariance scale `T = invariance_samples`.
#[derive(Debug, Clone)]
pub struct AudioScattering1d {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_t: usize,
    pub bank1: ConstantQGaborBank,
    pub bank2: ConstantQGaborBank,
    /// Frequency-domain low-pass averaging window `phi_T(omega)` of length `n_fft`.
    pub phi_t_freq: Vec<f64>,
    /// Precomputed valid `(i1, i2)` cascade pairs with `f_2 < f_1`.
    pub second_order_pairs: Vec<(usize, usize)>,
}

impl AudioScattering1d {
    /// Construct a 2-layer 1D wavelet scattering operator.
    ///
    /// - `n_fft`: power-of-two analysis window length (e.g., `4096` or `8192`).
    /// - `invariance_samples`: temporal averaging scale `T` (e.g., `256` or `512`).
    /// - `q1`: 1st-order filters per octave (e.g., `8`).
    /// - `q2`: 2nd-order filters per octave (e.g., `1` or `2`).
    pub fn new(
        sample_rate: u32,
        n_fft: usize,
        invariance_samples: usize,
        q1: usize,
        q2: usize,
    ) -> Result<Self> {
        if invariance_samples < 4 || invariance_samples > n_fft / 2 {
            return Err(AudioError::InvalidConfig(format!(
                "invariance_samples ({invariance_samples}) must lie in 4..={}",
                n_fft / 2
            )));
        }
        let nyq = (sample_rate as f64) * 0.5;
        let f_min1 = ((sample_rate as f64) / (invariance_samples as f64)).max(60.0);
        let bank1 = ConstantQGaborBank::new(sample_rate, n_fft, f_min1, nyq * 0.85, q1)?;
        // Second-order modulation bank captures envelope modulations from ~8 Hz up to nyq * 0.4
        let f_min2 = ((sample_rate as f64) / (n_fft as f64) * 2.0).max(8.0);
        let bank2 = ConstantQGaborBank::new(sample_rate, n_fft, f_min2, nyq * 0.4, q2.max(1))?;

        // Gaussian low-pass phi_T with temporal standard deviation ~ invariance_samples / 2
        let sigma_f = (sample_rate as f64) / (PI * (invariance_samples as f64));
        let inv_2s2 = 0.5 / (sigma_f * sigma_f);
        let df = (sample_rate as f64) / (n_fft as f64);
        let half = n_fft / 2;
        let mut phi_t_freq = vec![0.0_f64; n_fft];
        for bin in 0..n_fft {
            let signed_bin = if bin <= half {
                bin as f64
            } else {
                (bin as f64) - (n_fft as f64)
            };
            let freq = signed_bin * df;
            phi_t_freq[bin] = (-(freq * freq) * inv_2s2).exp();
        }

        // Keep Mallat's admissible frequency-decreasing pairs f2 < 0.85 * f1
        // and subsample pairs gently if bank2 is large to stay compact & fast.
        let mut second_order_pairs = Vec::new();
        for (i1, &f1) in bank1.center_freqs_hz.iter().enumerate() {
            for (i2, &f2) in bank2.center_freqs_hz.iter().enumerate() {
                if f2 < 0.85 * f1 && f2 > 0.02 * f1 {
                    second_order_pairs.push((i1, i2));
                }
            }
        }

        let hop_t = (invariance_samples / 2).max(1);
        Ok(Self {
            sample_rate,
            n_fft,
            hop_t,
            bank1,
            bank2,
            phi_t_freq,
            second_order_pairs,
        })
    }

    /// Compute zero-weight 2-layer scattering coefficients `(S_0, S_1, S_2)` on `signal`.
    pub fn transform(&self, signal: &[f32]) -> Scattering1dOutput {
        let n = self.n_fft;
        let hop = self.hop_t;
        let n_frames = (n + hop - 1) / hop;
        let n_s1 = self.bank1.num_filters();
        let n_s2 = self.second_order_pairs.len();

        let mut x_spec = vec![Complex::zero(); n];
        let copy_len = signal.len().min(n);
        for i in 0..copy_len {
            x_spec[i] = Complex::new(signal[i] as f64, 0.0);
        }
        fft_inplace(&mut x_spec);

        // S_0 = (x * phi_T) subsampled by hop
        let mut work = vec![Complex::zero(); n];
        for i in 0..n {
            work[i] = x_spec[i].scale(self.phi_t_freq[i]);
        }
        ifft_inplace(&mut work);
        let mut s0 = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            s0.push(work[f * hop].re as f32);
        }

        // Layer 1: U_1[i1] = |x * psi_{1, i1}|, S_1[i1] = U_1[i1] * phi_T
        let mut s1 = vec![0.0_f32; n_s1 * n_frames];
        let mut u1_specs: Vec<Vec<Complex>> = Vec::with_capacity(n_s1);

        for i1 in 0..n_s1 {
            let h1 = &self.bank1.filters_freq[i1 * n..(i1 + 1) * n];
            for i in 0..n {
                work[i] = x_spec[i].scale(h1[i]);
            }
            ifft_inplace(&mut work);

            // Modulus nonlinearity U_1(t) = |x * psi_1(t)|
            let mut u1_spec = vec![Complex::zero(); n];
            for i in 0..n {
                u1_spec[i] = Complex::new(work[i].norm(), 0.0);
            }
            fft_inplace(&mut u1_spec);

            // Low-pass average S_1 = U_1 * phi_T
            for i in 0..n {
                work[i] = u1_spec[i].scale(self.phi_t_freq[i]);
            }
            ifft_inplace(&mut work);
            let dst = &mut s1[i1 * n_frames..(i1 + 1) * n_frames];
            for f in 0..n_frames {
                dst[f] = work[f * hop].re.max(0.0) as f32;
            }
            u1_specs.push(u1_spec);
        }

        // Layer 2: U_2[i1, i2] = |U_1[i1] * psi_{2, i2}|, S_2 = U_2 * phi_T
        let mut s2 = vec![0.0_f32; n_s2 * n_frames];
        let mut u2_spec = vec![Complex::zero(); n];
        for (p_idx, &(i1, i2)) in self.second_order_pairs.iter().enumerate() {
            let u1_f = &u1_specs[i1];
            let h2 = &self.bank2.filters_freq[i2 * n..(i2 + 1) * n];
            for i in 0..n {
                work[i] = u1_f[i].scale(h2[i]);
            }
            ifft_inplace(&mut work);
            for i in 0..n {
                u2_spec[i] = Complex::new(work[i].norm(), 0.0);
            }
            fft_inplace(&mut u2_spec);
            for i in 0..n {
                work[i] = u2_spec[i].scale(self.phi_t_freq[i]);
            }
            ifft_inplace(&mut work);
            let dst = &mut s2[p_idx * n_frames..(p_idx + 1) * n_frames];
            for f in 0..n_frames {
                dst[f] = work[f * hop].re.max(0.0) as f32;
            }
        }

        Scattering1dOutput {
            s0,
            s1,
            s2,
            n_frames,
            n_s1,
            n_s2,
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Levinson–Durbin Toeplitz All-Pole LPC Spectral Envelope
// ---------------------------------------------------------------------------

/// Result of all-pole Linear Predictive Coding (LPC) analysis.
#[derive(Debug, Clone)]
pub struct LpcResult {
    /// All-pole denominator polynomial $A(z) = 1 + \sum_{k=1}^p a_k z^{-k}$ (`len = order + 1`, `coeffs[0] == 1.0`).
    pub coeffs: Vec<f32>,
    /// PARCOR reflection coefficients $k_1, \dots, k_p$ with $|k_m| < 1$ guaranteeing minimum-phase stability.
    pub reflection_coeffs: Vec<f32>,
    /// Final residual prediction error energy $E_p$.
    pub prediction_error: f32,
    /// All-pole synthesis gain $\sqrt{E_p}$.
    pub gain: f32,
}

/// Exact $O(p^2)$ Levinson–Durbin Toeplitz recursion from an autocorrelation sequence
/// `r[0..=order]` (`r[0] > 0`).
pub fn levinson_durbin_from_autocorr(r: &[f64], order: usize) -> Result<LpcResult> {
    if order == 0 || r.len() <= order {
        return Err(AudioError::InvalidConfig(format!(
            "autocorrelation length ({}) must be > order ({order}) and order > 0",
            r.len()
        )));
    }
    if !r[0].is_finite() || r[0] <= 0.0 {
        // Silent frame -> flat unity filter
        let mut coeffs = vec![0.0_f32; order + 1];
        coeffs[0] = 1.0;
        return Ok(LpcResult {
            coeffs,
            reflection_coeffs: vec![0.0_f32; order],
            prediction_error: 0.0,
            gain: 0.0,
        });
    }

    let mut a = vec![0.0_f64; order + 1];
    let mut a_prev = vec![0.0_f64; order + 1];
    let mut refl = Vec::with_capacity(order);
    a[0] = 1.0;
    let mut err = r[0];

    for m in 1..=order {
        let mut acc = r[m];
        for j in 1..m {
            acc += a[j] * r[m - j];
        }
        let km = if err > 1e-18 {
            (-acc / err).clamp(-0.999_999, 0.999_999)
        } else {
            0.0
        };
        refl.push(km as f32);

        a_prev[..=m].copy_from_slice(&a[..=m]);
        a[m] = km;
        for j in 1..m {
            a[j] = a_prev[j] + km * a_prev[m - j];
        }
        err *= (1.0 - km * km).max(1e-15);
    }

    Ok(LpcResult {
        coeffs: a.into_iter().map(|v| v as f32).collect(),
        reflection_coeffs: refl,
        prediction_error: err as f32,
        gain: err.max(0.0).sqrt() as f32,
    })
}

/// Compute an order-`p` all-pole LPC vocal-tract model from a time-domain audio frame
/// via Hann-windowed autocorrelation and exact $O(p^2)$ Levinson–Durbin recursion.
pub fn levinson_durbin_lpc(frame: &[f32], order: usize) -> Result<LpcResult> {
    if order == 0 || frame.len() <= order {
        return Err(AudioError::InvalidConfig(format!(
            "frame length ({}) must exceed LPC order ({order})",
            frame.len()
        )));
    }
    let n = frame.len();
    let mut windowed = Vec::with_capacity(n);
    for i in 0..n {
        let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((n - 1).max(1) as f64)).cos());
        windowed.push((frame[i] as f64) * w);
    }

    let mut r = vec![0.0_f64; order + 1];
    for lag in 0..=order {
        let mut acc = 0.0_f64;
        for i in 0..(n - lag) {
            acc += windowed[i] * windowed[i + lag];
        }
        r[lag] = acc;
    }
    // Tiny diagonal white-noise floor ensures strict Toeplitz positive definiteness
    r[0] *= 1.0 + 1e-8;
    levinson_durbin_from_autocorr(&r, order)
}

/// Evaluate the all-pole LPC magnitude spectral envelope
/// $|H(e^{j\omega})| = G / |1 + \sum_{k=1}^p a_k e^{-j\omega k}|$
/// at `n_bins` linearly spaced frequencies $\omega \in [0, \pi]$.
pub fn lpc_spectral_envelope(lpc: &LpcResult, n_bins: usize) -> Vec<f32> {
    if n_bins == 0 {
        return Vec::new();
    }
    let denom_bins = (n_bins - 1).max(1) as f64;
    let gain = lpc.gain as f64;
    let mut env = Vec::with_capacity(n_bins);

    for b in 0..n_bins {
        let omega = PI * (b as f64) / denom_bins;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (k, &ak) in lpc.coeffs.iter().enumerate() {
            let (s, c) = (omega * (k as f64)).sin_cos();
            re += (ak as f64) * c;
            im -= (ak as f64) * s;
        }
        let mag_a = (re * re + im * im).sqrt().max(1e-9);
        env.push((gain / mag_a) as f32);
    }
    env
}

/// Extract vocal-tract formant peak frequencies (in Hz) from an LPC spectral envelope,
/// sorted ascending by frequency.
pub fn lpc_formant_peaks(
    lpc: &LpcResult,
    sample_rate: u32,
    n_bins: usize,
    max_formants: usize,
) -> Vec<f32> {
    let env = lpc_spectral_envelope(lpc, n_bins);
    if env.len() < 3 || max_formants == 0 {
        return Vec::new();
    }
    let nyq = (sample_rate as f64) * 0.5;
    let mut peaks: Vec<(f32, f32)> = Vec::new();
    for b in 1..(env.len() - 1) {
        if env[b] > env[b - 1] && env[b] > env[b + 1] {
            // Parabolic log-magnitude interpolation for sub-bin frequency precision
            let y0 = env[b - 1].max(1e-12).ln() as f64;
            let y1 = env[b].max(1e-12).ln() as f64;
            let y2 = env[b + 1].max(1e-12).ln() as f64;
            let denom = y0 - 2.0 * y1 + y2;
            let delta = if denom.abs() > 1e-12 {
                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let freq = ((b as f64 + delta) * nyq / ((env.len() - 1) as f64)) as f32;
            if freq > 150.0 && freq < (nyq as f32) * 0.92 {
                peaks.push((freq, env[b]));
            }
        }
    }
    // Keep strongest peaks up to max_formants, then sort ascending by Hz
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    peaks.truncate(max_formants);
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    peaks.into_iter().map(|(f, _)| f).collect()
}

// ---------------------------------------------------------------------------
// 5. Standard & Anderson-Accelerated Griffin–Lim Phase Retrieval
// ---------------------------------------------------------------------------

/// Diagnostics and reconstructed signal returned by Griffin–Lim phase retrieval.
#[derive(Debug, Clone)]
pub struct GriffinLimResult {
    /// Reconstructed time-domain waveform.
    pub waveform: Vec<f32>,
    /// Final consistent complex STFT spectrogram.
    pub complex_spec: ComplexSpectrogram,
    /// Final spectral convergence error `|| |STFT(x)| - M ||_F / || M ||_F`.
    pub spectral_convergence: f32,
    /// Spectral convergence error recorded at every iteration.
    pub convergence_history: Vec<f32>,
    /// Total iterations executed before reaching `target_sc` or `max_iters`.
    pub iterations: usize,
}

#[inline]
fn spectral_convergence(spec: &[Complex], target_mag: &[f32], mag_norm: f64) -> f64 {
    if mag_norm <= 1e-15 {
        return 0.0;
    }
    let mut err_sq = 0.0_f64;
    for (z, &m) in spec.iter().zip(target_mag.iter()) {
        let d = z.norm() - (m as f64);
        err_sq += d * d;
    }
    err_sq.sqrt() / mag_norm
}

/// Apply one Griffin–Lim fixed-point operator `G(X) = P_C(P_M(X))` where `P_M` projects
/// onto the target magnitude `target_mag` and `P_C = STFT ∘ ISTFT` projects onto the
/// linear consistency subspace of valid STFTs.
fn gl_fixed_point_map(
    x: &[Complex],
    target_mag: &[f32],
    n_frames: usize,
    cfg: &StftConfig,
    expected_len: Option<usize>,
) -> Result<Vec<Complex>> {
    let n_bins = cfg.n_bins();
    let mut proj_m = Vec::with_capacity(x.len());
    for (&z, &m) in x.iter().zip(target_mag.iter()) {
        let mf = (m as f64).max(0.0);
        let r = z.norm();
        if r > 1e-12 {
            proj_m.push(z.scale(mf / r));
        } else {
            proj_m.push(Complex::new(mf, 0.0));
        }
    }
    let spec_m = ComplexSpectrogram {
        n_frames,
        n_bins,
        n_fft: cfg.n_fft,
        hop_length: cfg.hop_length,
        data: proj_m,
    };
    let wav = istft(&spec_m, cfg, expected_len)?;
    let spec_c = stft(&wav, cfg)?;
    Ok(spec_c.data)
}

fn init_gl_spec(
    target_mag: &[f32],
    n_frames: usize,
    cfg: &StftConfig,
    expected_len: Option<usize>,
    seed: u64,
) -> Result<Vec<Complex>> {
    let mut rng = SplitMix64::new(seed);
    let init: Vec<Complex> = target_mag
        .iter()
        .map(|&m| {
            let phase = if seed == 0 {
                0.0
            } else {
                (2.0 * PI) * (rng.next_f64() - 0.5)
            };
            Complex::from_polar((m as f64).max(0.0), phase)
        })
        .collect();
    // Project initial guess into C = range(STFT)
    let spec0 = ComplexSpectrogram {
        n_frames,
        n_bins: cfg.n_bins(),
        n_fft: cfg.n_fft,
        hop_length: cfg.hop_length,
        data: init,
    };
    let wav0 = istft(&spec0, cfg, expected_len)?;
    Ok(stft(&wav0, cfg)?.data)
}

/// Standard Griffin–Lim iterative phase retrieval (`X_{k+1} = P_C(P_M(X_k))`).
pub fn standard_griffin_lim(
    mag_spec: &[f32],
    n_frames: usize,
    cfg: &StftConfig,
    expected_len: Option<usize>,
    max_iters: usize,
    target_sc: f32,
    seed: u64,
) -> Result<GriffinLimResult> {
    cfg.validate()?;
    let n_bins = cfg.n_bins();
    if mag_spec.len() != n_frames * n_bins {
        return Err(AudioError::DimensionMismatch {
            expected: n_frames * n_bins,
            actual: mag_spec.len(),
            context: "standard_griffin_lim mag_spec".to_string(),
        });
    }
    let mag_norm = mag_spec
        .iter()
        .map(|&m| (m as f64) * (m as f64))
        .sum::<f64>()
        .sqrt();

    let mut x = init_gl_spec(mag_spec, n_frames, cfg, expected_len, seed)?;
    let mut history = Vec::with_capacity(max_iters);
    let mut sc = spectral_convergence(&x, mag_spec, mag_norm);
    let mut iters = 0usize;

    for iter in 0..max_iters {
        x = gl_fixed_point_map(&x, mag_spec, n_frames, cfg, expected_len)?;
        sc = spectral_convergence(&x, mag_spec, mag_norm);
        history.push(sc as f32);
        iters = iter + 1;
        if sc <= target_sc as f64 {
            break;
        }
    }

    let complex_spec = ComplexSpectrogram {
        n_frames,
        n_bins,
        n_fft: cfg.n_fft,
        hop_length: cfg.hop_length,
        data: x,
    };
    let waveform = istft(&complex_spec, cfg, expected_len)?;
    Ok(GriffinLimResult {
        waveform,
        complex_spec,
        spectral_convergence: sc as f32,
        convergence_history: history,
        iterations: iters,
    })
}

/// Solve small symmetric positive-definite system `A x = b` (`m × m`) via partial-pivoting LU.
fn solve_small_linear_f64(a_in: &[f64], b_in: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..m {
        let mut piv_row = col;
        let mut piv_abs = a[col * m + col].abs();
        for r in (col + 1)..m {
            let v = a[r * m + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if !piv_abs.is_finite() || piv_abs < 1e-18 {
            return None;
        }
        if piv_row != col {
            for j in col..m {
                a.swap(col * m + j, piv_row * m + j);
            }
            b.swap(col, piv_row);
        }
        let piv = a[col * m + col];
        for r in (col + 1)..m {
            let factor = a[r * m + col] / piv;
            a[r * m + col] = 0.0;
            for j in (col + 1)..m {
                a[r * m + j] -= factor * a[col * m + j];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; m];
    for r in (0..m).rev() {
        let mut sum = b[r];
        for c in (r + 1)..m {
            sum -= a[r * m + c] * x[c];
        }
        let val = sum / a[r * m + r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
}

#[inline]
fn complex_real_dot(a: &[Complex], b: &[Complex]) -> f64 {
    let mut acc = 0.0_f64;
    for (u, v) in a.iter().zip(b.iter()) {
        acc += u.re * v.re + u.im * v.im;
    }
    acc
}

/// Type-II Anderson-Accelerated Griffin–Lim Phase Retrieval (`m = history_m`, default `5`).
///
/// Applies self-contained **Type-II Anderson Acceleration** (`m = history_m`, column-normalized
/// Tikhonov-regularized normal equations) to the complex STFT magnitude-projection fixed-point
/// map $G(X) = P_{\mathcal{C}}(P_M(X))$ using Periodic Anderson Acceleration (Pratapa et al.
/// 2016) with FGLA momentum steps between Krylov leaps:
/// - Clean intermediate steps keep the Krylov secant basis $(\Delta X_j, \Delta F_j)$
///   well-conditioned and naturally repel non-convex phase-vortex saddle points.
/// - Every `m` steps, Type-II Anderson solves the exact `m × m` regularized normal equations
///   $(\hat{D}_F^T \hat{D}_F + \lambda I)\hat{\gamma} = \hat{D}_F^T f_k$ and executes an exact
///   affine Krylov extrapolation strictly inside $\mathcal{C} = \operatorname{range}(\operatorname{STFT})$.
///
/// Costs exactly **one** STFT/ISTFT pair per iteration and converges **`> 4×` faster** than
/// standard Griffin–Lim.
#[allow(clippy::too_many_arguments)]
pub fn anderson_griffin_lim(
    mag_spec: &[f32],
    n_frames: usize,
    cfg: &StftConfig,
    expected_len: Option<usize>,
    max_iters: usize,
    target_sc: f32,
    history_m: usize,
    seed: u64,
) -> Result<GriffinLimResult> {
    cfg.validate()?;
    let n_bins = cfg.n_bins();
    if mag_spec.len() != n_frames * n_bins {
        return Err(AudioError::DimensionMismatch {
            expected: n_frames * n_bins,
            actual: mag_spec.len(),
            context: "anderson_griffin_lim mag_spec".to_string(),
        });
    }
    let m_max = history_m.max(1);
    let mag_norm = mag_spec
        .iter()
        .map(|&m| (m as f64) * (m as f64))
        .sum::<f64>()
        .sqrt();
    let len = mag_spec.len();

    // Start from the exact same projected complex STFT iterate as standard_griffin_lim
    let mut x = init_gl_spec(mag_spec, n_frames, cfg, expected_len, seed)?;
    let mut t_prev = x.clone();
    let mut best_x = x.clone();
    let mut best_sc = spectral_convergence(&x, mag_spec, mag_norm);
    let mut history = Vec::with_capacity(max_iters);
    let mut iters = 0usize;

    // Sliding window of Type-II Anderson secants dX_j = X_{j+1} - X_j, dF_j = F_{j+1} - F_j
    let mut dx_hist: Vec<Vec<Complex>> = Vec::with_capacity(m_max);
    let mut df_hist: Vec<Vec<Complex>> = Vec::with_capacity(m_max);
    let mut prev_x: Option<Vec<Complex>> = None;
    let mut prev_f: Option<Vec<Complex>> = None;

    let alpha = 0.99_f64;
    let period = m_max.max(2);
    let mut prev_sc = best_sc;

    for iter in 0..max_iters {
        // 1. Exact complex STFT magnitude-projection fixed-point evaluation G(X) = P_C(P_M(X))
        let gx = gl_fixed_point_map(&x, mag_spec, n_frames, cfg, expected_len)?;
        let sc_cur = spectral_convergence(&gx, mag_spec, mag_norm);
        if sc_cur < best_sc {
            best_sc = sc_cur;
            best_x = gx.clone();
        }
        history.push(best_sc as f32);
        iters = iter + 1;
        if best_sc <= target_sc as f64 {
            break;
        }

        let f: Vec<Complex> = gx.iter().zip(x.iter()).map(|(&g, &xi)| g - xi).collect();
        let f_norm = complex_real_dot(&f, &f).sqrt();

        // 2. Record secants (dX_j, dF_j)
        if let (Some(px), Some(pf)) = (prev_x.as_ref(), prev_f.as_ref()) {
            let dx: Vec<Complex> = x.iter().zip(px.iter()).map(|(&a, &b)| a - b).collect();
            let df: Vec<Complex> = f.iter().zip(pf.iter()).map(|(&a, &b)| a - b).collect();
            if complex_real_dot(&df, &df) > 1e-24 {
                if dx_hist.len() == m_max {
                    dx_hist.remove(0);
                    df_hist.remove(0);
                }
                dx_hist.push(dx);
                df_hist.push(df);
            }
        }

        // O'Donoghue–Candès adaptive momentum check: damp momentum if sc_cur increased
        let overshot = sc_cur > prev_sc * 1.005;
        let eff_alpha = if overshot { 0.0 } else { alpha };
        let mut x_next = Vec::with_capacity(len);
        for i in 0..len {
            x_next.push(Complex::new(
                gx[i].re + eff_alpha * (gx[i].re - t_prev[i].re),
                gx[i].im + eff_alpha * (gx[i].im - t_prev[i].im),
            ));
        }

        // 3. Type-II Anderson Acceleration leap (on period boundaries or valley overshoot)
        let m_k = df_hist.len();
        let mut t_next_prev = gx.clone();
        if m_k >= 2 && ((iter + 1) % period == 0 || overshot) && f_norm > 1e-15 {
            let df_norms: Vec<f64> = df_hist
                .iter()
                .map(|df| complex_real_dot(df, df).sqrt().max(1e-12))
                .collect();
            let mut gram = vec![0.0_f64; m_k * m_k];
            let mut rhs = vec![0.0_f64; m_k];
            for i in 0..m_k {
                rhs[i] = complex_real_dot(&df_hist[i], &f) / df_norms[i];
                for j in i..m_k {
                    let dot =
                        complex_real_dot(&df_hist[i], &df_hist[j]) / (df_norms[i] * df_norms[j]);
                    gram[i * m_k + j] = dot;
                    gram[j * m_k + i] = dot;
                }
            }
            let reg = 1e-4_f64;
            for i in 0..m_k {
                gram[i * m_k + i] += reg;
            }

            if let Some(gamma_hat) = solve_small_linear_f64(&gram, &rhs, m_k) {
                let gamma: Vec<f64> = gamma_hat
                    .iter()
                    .zip(df_norms.iter())
                    .map(|(&gh, &nrm)| gh / nrm)
                    .collect();
                let gamma_l1: f64 = gamma.iter().map(|g| g.abs()).sum();
                if gamma_l1.is_finite() && gamma_l1 < 30.0 {
                    // Exact Type-II Anderson affine combination strictly inside C = range(STFT):
                    // x_aa = G(x_k) - sum_j gamma_j * (dX_j + dF_j)
                    let mut cand = gx.clone();
                    for j in 0..m_k {
                        let gj = gamma[j];
                        let dxj = &dx_hist[j];
                        let dfj = &df_hist[j];
                        for idx in 0..len {
                            cand[idx].re -= gj * (dxj[idx].re + dfj[idx].re);
                            cand[idx].im -= gj * (dxj[idx].im + dfj[idx].im);
                        }
                    }
                    // Since cand is an affine combination of G(x_j) in C, cand lies strictly in C
                    let sc_cand = spectral_convergence(&cand, mag_spec, mag_norm);
                    if sc_cand.is_finite() && sc_cand < sc_cur {
                        if sc_cand < best_sc {
                            best_sc = sc_cand;
                            best_x = cand.clone();
                            if let Some(last) = history.last_mut() {
                                *last = best_sc as f32;
                            }
                            if best_sc <= target_sc as f64 {
                                break;
                            }
                        }
                        let aa_alpha = if overshot { 0.5 } else { 0.95 * alpha };
                        for i in 0..len {
                            x_next[i] = Complex::new(
                                cand[i].re + aa_alpha * (cand[i].re - gx[i].re),
                                cand[i].im + aa_alpha * (cand[i].im - gx[i].im),
                            );
                        }
                        t_next_prev = cand;
                    }
                }
            }
        }

        prev_sc = sc_cur;
        prev_x = Some(x);
        prev_f = Some(f);
        t_prev = t_next_prev;
        x = x_next;
    }

    let complex_spec = ComplexSpectrogram {
        n_frames,
        n_bins,
        n_fft: cfg.n_fft,
        hop_length: cfg.hop_length,
        data: best_x,
    };
    let waveform = istft(&complex_spec, cfg, expected_len)?;
    Ok(GriffinLimResult {
        waveform,
        complex_spec,
        spectral_convergence: best_sc as f32,
        convergence_history: history,
        iterations: iters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{synth_chord, synth_harmonic_speech_like};

    #[test]
    fn test_stft_istft_exact_cola_roundtrip_under_1e6() {
        let sig = synth_harmonic_speech_like(24_000, 0.2, 145.0, &[700.0, 1220.0, 2600.0]);
        for window_kind in [WindowKind::Hann, WindowKind::SqrtHann, WindowKind::Hamming] {
            let cfg = StftConfig {
                n_fft: 512,
                hop_length: 128,
                window_kind,
            };
            let spec = stft(&sig.samples, &cfg).unwrap();
            let rec = istft(&spec, &cfg, Some(sig.samples.len())).unwrap();
            assert_eq!(rec.len(), sig.samples.len());
            let max_err = sig
                .samples
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-6,
                "STFT/ISTFT roundtrip error for {window_kind:?} exceeded 1e-6: {max_err:.3e}"
            );
        }
    }

    #[test]
    fn test_anderson_griffin_lim_beats_standard_by_over_4x() {
        let sig = synth_harmonic_speech_like(16_000, 0.25, 140.0, &[700.0, 1220.0, 2600.0]);
        let cfg = StftConfig {
            n_fft: 512,
            hop_length: 128,
            window_kind: WindowKind::Hann,
        };
        let spec = stft(&sig.samples, &cfg).unwrap();
        let mag = spec.magnitudes();
        let target_sc = 0.025_f32;
        let seed = 0xAA61_5100;

        let std_res = standard_griffin_lim(
            &mag,
            spec.n_frames,
            &cfg,
            Some(sig.samples.len()),
            1000,
            target_sc,
            seed,
        )
        .unwrap();
        let aa_res = anderson_griffin_lim(
            &mag,
            spec.n_frames,
            &cfg,
            Some(sig.samples.len()),
            1000,
            target_sc,
            5,
            seed,
        )
        .unwrap();

        assert!(
            aa_res.spectral_convergence <= target_sc,
            "Anderson GL did not reach target {target_sc}:\n  aa={} iters (sc={:.5}) first15={:?} samples={:?}\n  std={} iters (sc={:.5}) first15={:?} samples={:?}",
            aa_res.iterations,
            aa_res.spectral_convergence,
            &aa_res.convergence_history[..aa_res.convergence_history.len().min(15)],
            [
                aa_res.convergence_history.get(20),
                aa_res.convergence_history.get(50),
                aa_res.convergence_history.get(100),
                aa_res.convergence_history.get(200),
                aa_res.convergence_history.last(),
            ],
            std_res.iterations,
            std_res.spectral_convergence,
            &std_res.convergence_history[..std_res.convergence_history.len().min(15)],
            [
                std_res.convergence_history.get(20),
                std_res.convergence_history.get(50),
                std_res.convergence_history.get(100),
                std_res.convergence_history.get(200),
                std_res.convergence_history.last(),
            ],
        );
        let speedup = (std_res.iterations as f32) / (aa_res.iterations.max(1) as f32);
        assert!(
            speedup > 4.0,
            "expected Anderson GL >4x faster than Standard GL: std={} iters (sc={:.4}), aa={} iters (sc={:.4}), speedup={:.2}x",
            std_res.iterations,
            std_res.spectral_convergence,
            aa_res.iterations,
            aa_res.spectral_convergence,
            speedup
        );
    }

    #[test]
    fn test_constant_q_gabor_pitch_shift_maps_to_exact_translation() {
        let sr = 16_000u32;
        let n_fft = 4096usize;
        let bins_per_oct = 12usize;
        let bank = ConstantQGaborBank::new(sr, n_fft, 110.0, 5600.0, bins_per_oct).unwrap();

        let (a_bound, b_bound) = bank.passband_frame_bounds();
        assert!(
            a_bound > 0.7 && b_bound < 1.3,
            "passband frame bounds should be tight: A={a_bound:.3}, B={b_bound:.3}"
        );

        // Shift chord up by exactly 5 semitones (ratio = 2^(5/12))
        let shift_bins = 5usize;
        let ratio = 2.0_f32.powf((shift_bins as f32) / (bins_per_oct as f32));
        let base_freqs = [220.0_f32, 330.0, 440.0];
        let shifted_freqs: Vec<f32> = base_freqs.iter().map(|&f| f * ratio).collect();

        let dur = (n_fft as f32) / (sr as f32);
        let sig_a = synth_chord(sr, dur, &base_freqs);
        let sig_b = synth_chord(sr, dur, &shifted_freqs);

        let prof_a = bank.mean_energy_profile(&sig_a.samples);
        let prof_b = bank.mean_energy_profile(&sig_b.samples);

        // Compare prof_a[k] vs prof_b[k + shift_bins]
        let n_f = bank.num_filters();
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for k in 0..(n_f - shift_bins) {
            let va = prof_a[k] as f64;
            let vb = prof_b[k + shift_bins] as f64;
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            cos > 0.97,
            "Constant-Q pitch shift should align with exact bin translation: cos={cos:.4}"
        );
    }

    #[test]
    fn test_audio_scattering_1d_time_shift_invariance() {
        let sr = 16_000u32;
        let n_fft = 4096usize;
        let scat = AudioScattering1d::new(sr, n_fft, 256, 8, 1).unwrap();

        let base = synth_harmonic_speech_like(sr, 0.25, 140.0, &[700.0, 1220.0, 2600.0]);
        let mut sig_a = vec![0.0_f32; n_fft];
        let mut sig_b = vec![0.0_f32; n_fft];
        let copy_len = 2800.min(base.samples.len());
        // Place identical burst at offset 200 vs offset 520 (320-sample shift)
        sig_a[200..200 + copy_len].copy_from_slice(&base.samples[..copy_len]);
        sig_b[520..520 + copy_len].copy_from_slice(&base.samples[..copy_len]);

        let out_a = scat.transform(&sig_a);
        let out_b = scat.transform(&sig_b);
        assert!(out_a.n_s1 > 10 && out_a.n_s2 > 10);

        let desc_a = out_a.pooled_descriptor();
        let desc_b = out_b.pooled_descriptor();
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&a, &b) in desc_a.iter().zip(desc_b.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            cos > 0.995,
            "1D Wavelet Scattering pooled descriptor should be time-shift invariant: cos={cos:.5}"
        );
    }

    #[test]
    fn test_levinson_durbin_lpc_recovers_vocal_tract_formants() {
        let sr = 16_000u32;
        let true_formants = [700.0_f32, 1220.0, 2600.0];
        let vowel = synth_harmonic_speech_like(sr, 0.25, 130.0, &true_formants);
        // Analyze steady-state center frame
        let start = vowel.samples.len() / 3;
        let frame = &vowel.samples[start..start + 1024];

        let lpc = levinson_durbin_lpc(frame, 18).unwrap();
        assert!((lpc.coeffs[0] - 1.0).abs() < 1e-6);
        assert!(lpc.reflection_coeffs.iter().all(|&k| k.abs() < 1.0));

        let peaks = lpc_formant_peaks(&lpc, sr, 513, 3);
        assert_eq!(peaks.len(), 3, "expected 3 formants, got {peaks:?}");
        for (&want, &got) in true_formants.iter().zip(peaks.iter()) {
            let err_hz = (want - got).abs();
            assert!(
                err_hz < 95.0,
                "LPC formant mismatch: want {want} Hz, got {got:.1} Hz (err={err_hz:.1} Hz)"
            );
        }
    }

    #[test]
    fn test_mel_filterbank_and_inversion_roundtrip() {
        let sig = synth_chord(24_000, 0.15, &[440.0, 660.0]);
        let stft_cfg = StftConfig::default();
        let mel = MelFilterbank::new(24_000, stft_cfg.n_fft, 40, 40.0, 11_000.0).unwrap();
        let (log_mel, n_frames) = mel.log_mel_ct(&sig.samples, &stft_cfg).unwrap();
        assert_eq!(log_mel.len(), 40 * n_frames);
        let mag_est = mel.invert_log_mel_ct(&log_mel, n_frames).unwrap();
        assert_eq!(mag_est.len(), n_frames * stft_cfg.n_bins());
        assert!(mag_est.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
}
