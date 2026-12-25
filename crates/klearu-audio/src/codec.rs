//! Continuous neural audio codec (Mimi/DAC/EnCodec-inspired strided 1D-Conv encoder
//! & transposed 1D-Conv decoder), `safetensors` checkpoint I/O, and
//! `Leech 2.5-bit + Compact WY-16` weight compression via `klearu_accel::{leech, wy}`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use half::bf16;
use klearu_accel::blas::{sgemm_nn, sgemm_tn};
use klearu_accel::e8::HadamardMode;
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits, LEECH_GROUP_SIZE};
use klearu_accel::wy::{peak_coherence, CompactWy};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::error::{AudioError, Result};
use crate::io::AudioBuffer;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Activation Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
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
    fn next_f64_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos()) as f32
    }
}

#[inline]
fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let val = *v;
        *v = val / (1.0 + (-val).exp());
    }
}

// ---------------------------------------------------------------------------
// 1D Convolution & Transposed 1D Convolution Primitives (BLAS-3 Accelerated)
// ---------------------------------------------------------------------------

/// 1D strided convolution operating on channel-first `[c_in, t_in]` tensors.
#[derive(Debug, Clone)]
pub struct Conv1dLayer {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad_left: usize,
    pub pad_right: usize,
    /// Row-major weights `[c_out, c_in * kernel]`.
    pub weight: Vec<f32>,
    /// Per-channel bias `[c_out]`.
    pub bias: Vec<f32>,
}

impl Conv1dLayer {
    fn new_kaiming(
        c_in: usize,
        c_out: usize,
        kernel: usize,
        stride: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        let total_pad = kernel.saturating_sub(stride);
        let pad_left = total_pad / 2;
        let pad_right = total_pad - pad_left;
        let fan_in = (c_in * kernel).max(1) as f32;
        let std = (1.0 / fan_in).sqrt();
        let weight = (0..c_out * c_in * kernel)
            .map(|_| rng.next_normal_f32() * std)
            .collect();
        let bias = vec![0.0_f32; c_out];
        Self {
            c_in,
            c_out,
            kernel,
            stride,
            pad_left,
            pad_right,
            weight,
            bias,
        }
    }

    /// Forward pass: `[c_in, t_in] -> ([c_out, t_out], t_out)`.
    pub fn forward(&self, x_ct: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        debug_assert_eq!(x_ct.len(), self.c_in * t_in);
        let padded_len = t_in + self.pad_left + self.pad_right;
        let t_out = if padded_len >= self.kernel {
            (padded_len - self.kernel) / self.stride + 1
        } else {
            0
        };
        if t_out == 0 {
            return (Vec::new(), 0);
        }

        let k_dim = self.c_in * self.kernel;
        let mut col = vec![0.0_f32; k_dim * t_out];
        for c in 0..self.c_in {
            let x_row = &x_ct[c * t_in..(c + 1) * t_in];
            for k in 0..self.kernel {
                let col_row = &mut col[(c * self.kernel + k) * t_out..(c * self.kernel + k + 1) * t_out];
                for o in 0..t_out {
                    let pos = (o * self.stride + k) as isize - (self.pad_left as isize);
                    if pos >= 0 && (pos as usize) < t_in {
                        col_row[o] = x_row[pos as usize];
                    }
                }
            }
        }

        let mut out = vec![0.0_f32; self.c_out * t_out];
        sgemm_nn(
            self.c_out,
            t_out,
            k_dim,
            1.0,
            &self.weight,
            k_dim,
            &col,
            t_out,
            0.0,
            &mut out,
            t_out,
        );
        for c in 0..self.c_out {
            let b = self.bias[c];
            if b != 0.0 {
                let row = &mut out[c * t_out..(c + 1) * t_out];
                for v in row.iter_mut() {
                    *v += b;
                }
            }
        }
        (out, t_out)
    }

    #[inline]
    pub fn weight_count(&self) -> usize {
        self.weight.len()
    }
}

/// Transposed 1D convolution (upsampling) operating on channel-first `[c_in, t_in]` tensors.
#[derive(Debug, Clone)]
pub struct ConvTranspose1dLayer {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad_left: usize,
    pub pad_right: usize,
    /// Row-major weights `[c_in, c_out * kernel]`.
    pub weight: Vec<f32>,
    /// Per-channel bias `[c_out]`.
    pub bias: Vec<f32>,
}

impl ConvTranspose1dLayer {
    fn new_kaiming(
        c_in: usize,
        c_out: usize,
        kernel: usize,
        stride: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        let total_pad = kernel.saturating_sub(stride);
        let pad_left = total_pad / 2;
        let pad_right = total_pad - pad_left;
        // Scale by stride/kernel so overlap-add preserves variance
        let fan_in = (c_in * kernel).max(1) as f32;
        let std = ((stride as f32) / fan_in).sqrt();
        let weight = (0..c_in * c_out * kernel)
            .map(|_| rng.next_normal_f32() * std)
            .collect();
        let bias = vec![0.0_f32; c_out];
        Self {
            c_in,
            c_out,
            kernel,
            stride,
            pad_left,
            pad_right,
            weight,
            bias,
        }
    }

    /// Forward pass: `[c_in, t_in] -> ([c_out, t_out], t_out)` where `t_out = t_in * stride`.
    pub fn forward(&self, x_ct: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        debug_assert_eq!(x_ct.len(), self.c_in * t_in);
        if t_in == 0 {
            return (Vec::new(), 0);
        }
        let t_out = (t_in - 1) * self.stride + self.kernel - self.pad_left - self.pad_right;
        let m_col = self.c_out * self.kernel;

        // col_out[c_out * kernel, t_in] = weight^T[c_out * kernel, c_in] @ x[c_in, t_in]
        let mut col_out = vec![0.0_f32; m_col * t_in];
        sgemm_tn(
            m_col,
            t_in,
            self.c_in,
            1.0,
            &self.weight,
            m_col,
            x_ct,
            t_in,
            0.0,
            &mut col_out,
            t_in,
        );

        let mut out = vec![0.0_f32; self.c_out * t_out];
        for c in 0..self.c_out {
            let b = self.bias[c];
            let out_row = &mut out[c * t_out..(c + 1) * t_out];
            if b != 0.0 {
                out_row.fill(b);
            }
            for k in 0..self.kernel {
                let col_row = &col_out[(c * self.kernel + k) * t_in..(c * self.kernel + k + 1) * t_in];
                for t in 0..t_in {
                    let pos = (t * self.stride + k) as isize - (self.pad_left as isize);
                    if pos >= 0 && (pos as usize) < t_out {
                        out_row[pos as usize] += col_row[t];
                    }
                }
            }
        }
        (out, t_out)
    }

    #[inline]
    pub fn weight_count(&self) -> usize {
        self.weight.len()
    }
}

/// Residual 1D-Conv stage paired with a strided downsampling conv (encoder).
#[derive(Debug, Clone)]
pub struct EncoderStage {
    pub res_conv: Conv1dLayer,
    pub down_conv: Conv1dLayer,
}

/// Transposed 1D-Conv upsampler paired with a residual 1D-Conv refinement (decoder).
#[derive(Debug, Clone)]
pub struct DecoderStage {
    pub up_conv: ConvTranspose1dLayer,
    pub res_conv: Conv1dLayer,
}

// ---------------------------------------------------------------------------
// ContinuousAudioCodecConfig & ContinuousAudioCodec
// ---------------------------------------------------------------------------

/// Configuration for [`ContinuousAudioCodec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousAudioCodecConfig {
    /// Target audio sample rate in Hz (e.g., `24000` or `16000`).
    pub sample_rate: u32,
    /// Continuous latent channel count `C_a` (e.g., `32` or `64`).
    pub latent_dim: usize,
    /// Initial stem channel count (doubles per stage up to `8 * base_channels`).
    pub base_channels: usize,
    /// Encoder downsampling strides (mirrored in reverse by the decoder).
    /// Default `[4, 4, 5, 6]` has product `480`, yielding `50.0 Hz` at `24 kHz`.
    pub strides: Vec<usize>,
    /// Strided kernel multiplier (`kernel_size = stride * kernel_mult`, default `2`).
    pub kernel_mult: usize,
    /// Deterministic weight initialization seed.
    pub seed: u64,
}

impl Default for ContinuousAudioCodecConfig {
    fn default() -> Self {
        Self::default_24khz_50hz()
    }
}

impl ContinuousAudioCodecConfig {
    /// Mimi/DAC-style `24 kHz` continuous codec operating at `50.0 Hz` (`hop = 480`).
    pub fn default_24khz_50hz() -> Self {
        Self {
            sample_rate: 24_000,
            latent_dim: 64,
            base_channels: 16,
            strides: vec![4, 4, 5, 6],
            kernel_mult: 2,
            seed: 0xC0DE_C024,
        }
    }

    /// Ultra-low-frame-rate `24 kHz` continuous codec operating at `12.5 Hz` (`hop = 1920`).
    pub fn default_24khz_12_5hz() -> Self {
        Self {
            sample_rate: 24_000,
            latent_dim: 64,
            base_channels: 16,
            strides: vec![4, 5, 6, 16],
            kernel_mult: 2,
            seed: 0xC0DE_C012,
        }
    }

    /// Lightweight `16 kHz` `50.0 Hz` continuous codec (`hop = 320`, fast CPU training/eval).
    pub fn compact_16khz() -> Self {
        Self {
            sample_rate: 16_000,
            latent_dim: 32,
            base_channels: 12,
            strides: vec![4, 4, 5, 4],
            kernel_mult: 2,
            seed: 0xC0DE_C016,
        }
    }

    /// Validate all fields.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 {
            return Err(AudioError::InvalidConfig(
                "ContinuousAudioCodecConfig::sample_rate must be > 0".to_string(),
            ));
        }
        if self.latent_dim == 0 || self.base_channels == 0 {
            return Err(AudioError::InvalidConfig(
                "latent_dim and base_channels must be > 0".to_string(),
            ));
        }
        if self.strides.is_empty() || self.strides.iter().any(|&s| s == 0) {
            return Err(AudioError::InvalidConfig(
                "strides must be non-empty positive integers".to_string(),
            ));
        }
        if self.kernel_mult == 0 {
            return Err(AudioError::InvalidConfig(
                "kernel_mult must be >= 1".to_string(),
            ));
        }
        Ok(())
    }

    /// Total temporal compression ratio (waveform samples per continuous latent frame).
    #[inline]
    pub fn hop_length(&self) -> usize {
        self.strides.iter().product()
    }

    /// Latent frame rate in Hz (`sample_rate / hop_length`).
    #[inline]
    pub fn frame_rate_hz(&self) -> f32 {
        (self.sample_rate as f32) / (self.hop_length().max(1) as f32)
    }

    fn stage_channels(&self) -> Vec<usize> {
        let cap = self.base_channels.saturating_mul(8);
        let mut chs = Vec::with_capacity(self.strides.len() + 1);
        let mut cur = self.base_channels;
        chs.push(cur);
        for _ in 0..self.strides.len() {
            cur = (cur * 2).min(cap);
            chs.push(cur);
        }
        chs
    }
}

/// Continuous neural audio autoencoder mapping waveforms `[T]` <-> continuous latent
/// sequences `[C_a, T_a]` at `12.5–50 Hz` with zero discrete VQ quantization loss.
#[derive(Debug, Clone)]
pub struct ContinuousAudioCodec {
    pub config: ContinuousAudioCodecConfig,
    pub enc_stem: Conv1dLayer,
    pub enc_stages: Vec<EncoderStage>,
    pub enc_proj: Conv1dLayer,
    pub dec_proj: Conv1dLayer,
    pub dec_stages: Vec<DecoderStage>,
    pub dec_head: Conv1dLayer,
}

impl ContinuousAudioCodec {
    /// Initialize a deterministic [`ContinuousAudioCodec`] from `config`.
    pub fn new(config: ContinuousAudioCodecConfig) -> Result<Self> {
        config.validate()?;
        let mut rng = SplitMix64::new(config.seed);
        let chs = config.stage_channels();
        let n_stages = config.strides.len();

        let enc_stem = Conv1dLayer::new_kaiming(1, chs[0], 7, 1, &mut rng);
        let mut enc_stages = Vec::with_capacity(n_stages);
        for i in 0..n_stages {
            let s = config.strides[i];
            let k = (s * config.kernel_mult).max(s);
            let res_conv = Conv1dLayer::new_kaiming(chs[i], chs[i], 3, 1, &mut rng);
            let down_conv = Conv1dLayer::new_kaiming(chs[i], chs[i + 1], k, s, &mut rng);
            enc_stages.push(EncoderStage {
                res_conv,
                down_conv,
            });
        }
        let enc_proj = Conv1dLayer::new_kaiming(chs[n_stages], config.latent_dim, 3, 1, &mut rng);

        let dec_proj = Conv1dLayer::new_kaiming(config.latent_dim, chs[n_stages], 3, 1, &mut rng);
        let mut dec_stages = Vec::with_capacity(n_stages);
        for i in (0..n_stages).rev() {
            let s = config.strides[i];
            let k = (s * config.kernel_mult).max(s);
            let up_conv = ConvTranspose1dLayer::new_kaiming(chs[i + 1], chs[i], k, s, &mut rng);
            let res_conv = Conv1dLayer::new_kaiming(chs[i], chs[i], 3, 1, &mut rng);
            dec_stages.push(DecoderStage { up_conv, res_conv });
        }
        let dec_head = Conv1dLayer::new_kaiming(chs[0], 1, 7, 1, &mut rng);

        Ok(Self {
            config,
            enc_stem,
            enc_stages,
            enc_proj,
            dec_proj,
            dec_stages,
            dec_head,
        })
    }

    /// Total number of convolutional weight parameters (excluding 1D biases).
    pub fn weight_count(&self) -> usize {
        let mut n = self.enc_stem.weight_count()
            + self.enc_proj.weight_count()
            + self.dec_proj.weight_count()
            + self.dec_head.weight_count();
        for s in &self.enc_stages {
            n += s.res_conv.weight_count() + s.down_conv.weight_count();
        }
        for s in &self.dec_stages {
            n += s.up_conv.weight_count() + s.res_conv.weight_count();
        }
        n
    }

    /// Total number of bias parameters across all layers.
    pub fn bias_count(&self) -> usize {
        let mut n = self.enc_stem.bias.len()
            + self.enc_proj.bias.len()
            + self.dec_proj.bias.len()
            + self.dec_head.bias.len();
        for s in &self.enc_stages {
            n += s.res_conv.bias.len() + s.down_conv.bias.len();
        }
        for s in &self.dec_stages {
            n += s.up_conv.bias.len() + s.res_conv.bias.len();
        }
        n
    }

    /// Encode a mono waveform `[T]` into continuous channel-first latents `([C_a, T_a], T_a)`.
    ///
    /// Automatically right-pads the waveform with zeros to the nearest multiple of `hop_length`.
    pub fn encode(&self, waveform: &[f32]) -> Result<(Vec<f32>, usize)> {
        if waveform.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let hop = self.config.hop_length();
        let t_padded = ((waveform.len() + hop - 1) / hop) * hop;
        let mut x = vec![0.0_f32; t_padded];
        x[..waveform.len()].copy_from_slice(waveform);

        let (mut h, mut t) = self.enc_stem.forward(&x, t_padded);
        silu_inplace(&mut h);

        for stage in &self.enc_stages {
            let (mut r, _) = stage.res_conv.forward(&h, t);
            silu_inplace(&mut r);
            for (hi, ri) in h.iter_mut().zip(r.iter()) {
                *hi += *ri;
            }
            let (mut next_h, next_t) = stage.down_conv.forward(&h, t);
            silu_inplace(&mut next_h);
            h = next_h;
            t = next_t;
        }

        let (latents, t_frames) = self.enc_proj.forward(&h, t);
        Ok((latents, t_frames))
    }

    /// Decode continuous channel-first latents `[C_a, T_a]` back into a mono waveform `[T_a * hop]`.
    pub fn decode(&self, latents_ct: &[f32], t_frames: usize) -> Result<Vec<f32>> {
        let expected = self.config.latent_dim * t_frames;
        if latents_ct.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: latents_ct.len(),
                context: "ContinuousAudioCodec::decode latents_ct".to_string(),
            });
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }

        let (mut h, mut t) = self.dec_proj.forward(latents_ct, t_frames);
        silu_inplace(&mut h);

        for stage in &self.dec_stages {
            let (mut up, next_t) = stage.up_conv.forward(&h, t);
            silu_inplace(&mut up);
            let (mut r, _) = stage.res_conv.forward(&up, next_t);
            silu_inplace(&mut r);
            for (ui, ri) in up.iter_mut().zip(r.iter()) {
                *ui += *ri;
            }
            h = up;
            t = next_t;
        }

        let (mut wav, _) = self.dec_head.forward(&h, t);
        for s in wav.iter_mut() {
            *s = s.tanh();
        }
        Ok(wav)
    }

    /// Convenience helper encoding an [`AudioBuffer`] (auto-downmixed to mono).
    pub fn encode_buffer(&self, buf: &AudioBuffer) -> Result<(Vec<f32>, usize)> {
        let mono = buf.to_mono();
        self.encode(&mono.samples)
    }

    /// Convenience helper decoding continuous latents into a mono [`AudioBuffer`].
    pub fn decode_to_buffer(&self, latents_ct: &[f32], t_frames: usize) -> Result<AudioBuffer> {
        let wav = self.decode(latents_ct, t_frames)?;
        Ok(AudioBuffer::mono(self.config.sample_rate, wav))
    }

    // -----------------------------------------------------------------------
    // Safetensors Serialization & Deserialization
    // -----------------------------------------------------------------------

    /// Serialize all codec weights and biases to `safetensors` bytes (with JSON config metadata).
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

        let mut push_f32 = |name: String, shape: Vec<usize>, slice: &[f32]| {
            let mut bytes = Vec::with_capacity(slice.len() * 4);
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            owned.push((name, shape, bytes));
        };

        push_f32(
            "encoder.stem.weight".to_string(),
            vec![self.enc_stem.c_out, self.enc_stem.c_in, self.enc_stem.kernel],
            &self.enc_stem.weight,
        );
        push_f32(
            "encoder.stem.bias".to_string(),
            vec![self.enc_stem.c_out],
            &self.enc_stem.bias,
        );
        for (i, st) in self.enc_stages.iter().enumerate() {
            push_f32(
                format!("encoder.stage.{i}.res.weight"),
                vec![st.res_conv.c_out, st.res_conv.c_in, st.res_conv.kernel],
                &st.res_conv.weight,
            );
            push_f32(
                format!("encoder.stage.{i}.res.bias"),
                vec![st.res_conv.c_out],
                &st.res_conv.bias,
            );
            push_f32(
                format!("encoder.stage.{i}.down.weight"),
                vec![st.down_conv.c_out, st.down_conv.c_in, st.down_conv.kernel],
                &st.down_conv.weight,
            );
            push_f32(
                format!("encoder.stage.{i}.down.bias"),
                vec![st.down_conv.c_out],
                &st.down_conv.bias,
            );
        }
        push_f32(
            "encoder.proj.weight".to_string(),
            vec![self.enc_proj.c_out, self.enc_proj.c_in, self.enc_proj.kernel],
            &self.enc_proj.weight,
        );
        push_f32(
            "encoder.proj.bias".to_string(),
            vec![self.enc_proj.c_out],
            &self.enc_proj.bias,
        );

        push_f32(
            "decoder.proj.weight".to_string(),
            vec![self.dec_proj.c_out, self.dec_proj.c_in, self.dec_proj.kernel],
            &self.dec_proj.weight,
        );
        push_f32(
            "decoder.proj.bias".to_string(),
            vec![self.dec_proj.c_out],
            &self.dec_proj.bias,
        );
        for (i, st) in self.dec_stages.iter().enumerate() {
            push_f32(
                format!("decoder.stage.{i}.up.weight"),
                vec![st.up_conv.c_in, st.up_conv.c_out, st.up_conv.kernel],
                &st.up_conv.weight,
            );
            push_f32(
                format!("decoder.stage.{i}.up.bias"),
                vec![st.up_conv.c_out],
                &st.up_conv.bias,
            );
            push_f32(
                format!("decoder.stage.{i}.res.weight"),
                vec![st.res_conv.c_out, st.res_conv.c_in, st.res_conv.kernel],
                &st.res_conv.weight,
            );
            push_f32(
                format!("decoder.stage.{i}.res.bias"),
                vec![st.res_conv.c_out],
                &st.res_conv.bias,
            );
        }
        push_f32(
            "decoder.head.weight".to_string(),
            vec![self.dec_head.c_out, self.dec_head.c_in, self.dec_head.kernel],
            &self.dec_head.weight,
        );
        push_f32(
            "decoder.head.bias".to_string(),
            vec![self.dec_head.c_out],
            &self.dec_head.bias,
        );

        let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(owned.len());
        for (name, shape, bytes) in &owned {
            let tv = TensorView::new(Dtype::F32, shape.clone(), bytes)
                .map_err(|e| AudioError::Safetensors(e.to_string()))?;
            views.push((name.as_str(), tv));
        }

        let mut meta = HashMap::new();
        let cfg_json = serde_json::to_string(&self.config)
            .map_err(|e| AudioError::Safetensors(e.to_string()))?;
        meta.insert("klearu_audio_codec_config".to_string(), cfg_json);

        safetensors::serialize(views, &Some(meta))
            .map_err(|e| AudioError::Safetensors(e.to_string()))
    }

    /// Save codec weights to a `.safetensors` file on disk.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_safetensors_bytes()?;
        fs::write(path, bytes)?;
        Ok(())
    }

    /// Load codec weights from `safetensors` bytes into a codec matching `config`.
    pub fn from_safetensors_bytes(bytes: &[u8], config: ContinuousAudioCodecConfig) -> Result<Self> {
        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| AudioError::Safetensors(e.to_string()))?;
        let mut codec = Self::new(config)?;

        let load_vec = |name: &str, expected_len: usize| -> Result<Vec<f32>> {
            let view = st
                .tensor(name)
                .map_err(|e| AudioError::Safetensors(format!("missing tensor {name}: {e}")))?;
            if view.dtype() != Dtype::F32 {
                return Err(AudioError::Safetensors(format!(
                    "tensor {name} expected F32, got {:?}",
                    view.dtype()
                )));
            }
            let raw = view.data();
            if raw.len() != expected_len * 4 {
                return Err(AudioError::DimensionMismatch {
                    expected: expected_len,
                    actual: raw.len() / 4,
                    context: format!("safetensors tensor {name}"),
                });
            }
            let mut out = Vec::with_capacity(expected_len);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        };

        codec.enc_stem.weight = load_vec("encoder.stem.weight", codec.enc_stem.weight.len())?;
        codec.enc_stem.bias = load_vec("encoder.stem.bias", codec.enc_stem.bias.len())?;
        for (i, st_layer) in codec.enc_stages.iter_mut().enumerate() {
            st_layer.res_conv.weight = load_vec(
                &format!("encoder.stage.{i}.res.weight"),
                st_layer.res_conv.weight.len(),
            )?;
            st_layer.res_conv.bias = load_vec(
                &format!("encoder.stage.{i}.res.bias"),
                st_layer.res_conv.bias.len(),
            )?;
            st_layer.down_conv.weight = load_vec(
                &format!("encoder.stage.{i}.down.weight"),
                st_layer.down_conv.weight.len(),
            )?;
            st_layer.down_conv.bias = load_vec(
                &format!("encoder.stage.{i}.down.bias"),
                st_layer.down_conv.bias.len(),
            )?;
        }
        codec.enc_proj.weight = load_vec("encoder.proj.weight", codec.enc_proj.weight.len())?;
        codec.enc_proj.bias = load_vec("encoder.proj.bias", codec.enc_proj.bias.len())?;

        codec.dec_proj.weight = load_vec("decoder.proj.weight", codec.dec_proj.weight.len())?;
        codec.dec_proj.bias = load_vec("decoder.proj.bias", codec.dec_proj.bias.len())?;
        for (i, st_layer) in codec.dec_stages.iter_mut().enumerate() {
            st_layer.up_conv.weight = load_vec(
                &format!("decoder.stage.{i}.up.weight"),
                st_layer.up_conv.weight.len(),
            )?;
            st_layer.up_conv.bias = load_vec(
                &format!("decoder.stage.{i}.up.bias"),
                st_layer.up_conv.bias.len(),
            )?;
            st_layer.res_conv.weight = load_vec(
                &format!("decoder.stage.{i}.res.weight"),
                st_layer.res_conv.weight.len(),
            )?;
            st_layer.res_conv.bias = load_vec(
                &format!("decoder.stage.{i}.res.bias"),
                st_layer.res_conv.bias.len(),
            )?;
        }
        codec.dec_head.weight = load_vec("decoder.head.weight", codec.dec_head.weight.len())?;
        codec.dec_head.bias = load_vec("decoder.head.bias", codec.dec_head.bias.len())?;

        Ok(codec)
    }

    /// Load codec weights from a `.safetensors` file on disk.
    pub fn load_safetensors(
        path: impl AsRef<Path>,
        config: ContinuousAudioCodecConfig,
    ) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_safetensors_bytes(&bytes, config)
    }

    // -----------------------------------------------------------------------
    // Leech 2.5-bit + Compact WY-16 Weight Compression
    // -----------------------------------------------------------------------

    fn flatten_all_biases(&self) -> Vec<f32> {
        let mut all = Vec::with_capacity(self.bias_count());
        all.extend_from_slice(&self.enc_stem.bias);
        for s in &self.enc_stages {
            all.extend_from_slice(&s.res_conv.bias);
            all.extend_from_slice(&s.down_conv.bias);
        }
        all.extend_from_slice(&self.enc_proj.bias);
        all.extend_from_slice(&self.dec_proj.bias);
        for s in &self.dec_stages {
            all.extend_from_slice(&s.up_conv.bias);
            all.extend_from_slice(&s.res_conv.bias);
        }
        all.extend_from_slice(&self.dec_head.bias);
        all
    }

    fn restore_from_flat_weights(&mut self, weights: &[f32], biases: &[f32]) -> Result<()> {
        if weights.len() < self.weight_count() || biases.len() < self.bias_count() {
            return Err(AudioError::DimensionMismatch {
                expected: self.weight_count(),
                actual: weights.len(),
                context: "restore_from_flat_weights".to_string(),
            });
        }
        let mut w_off = 0usize;
        let mut b_off = 0usize;
        let mut copy_w = |dst: &mut [f32]| {
            let n = dst.len();
            dst.copy_from_slice(&weights[w_off..w_off + n]);
            w_off += n;
        };
        let mut copy_b = |dst: &mut [f32]| {
            let n = dst.len();
            dst.copy_from_slice(&biases[b_off..b_off + n]);
            b_off += n;
        };

        copy_w(&mut self.enc_stem.weight);
        copy_b(&mut self.enc_stem.bias);
        for s in &mut self.enc_stages {
            copy_w(&mut s.res_conv.weight);
            copy_b(&mut s.res_conv.bias);
            copy_w(&mut s.down_conv.weight);
            copy_b(&mut s.down_conv.bias);
        }
        copy_w(&mut self.enc_proj.weight);
        copy_b(&mut self.enc_proj.bias);
        copy_w(&mut self.dec_proj.weight);
        copy_b(&mut self.dec_proj.bias);
        for s in &mut self.dec_stages {
            copy_w(&mut s.up_conv.weight);
            copy_b(&mut s.up_conv.bias);
            copy_w(&mut s.res_conv.weight);
            copy_b(&mut s.res_conv.bias);
        }
        copy_w(&mut self.dec_head.weight);
        copy_b(&mut self.dec_head.bias);
        Ok(())
    }

    /// Compress all convolutional weights of this codec using **`Leech 2.5-bit + Compact WY-16`**
    /// (`klearu_accel::wy::CompactWy` outlier-alignment orthogonal rotation followed by
    /// `klearu_accel::leech::ContiguousLeechWeightStore` at `LeechBits::Bit2_5`), achieving
    /// `~5×` compression vs BF16 with high reconstruction cosine similarity.
    ///
    /// Normalizes each convolutional tensor to unit RMS before packing into the 192-column
    /// Leech+WY bank (storing one `f32` scale per layer) so shallow high-variance layers
    /// (`1×7` stem) and deep low-variance layers receive identical 12.9 dB lattice precision.
    pub fn compress_leech_wy(&self, wy_rank: usize) -> (CompressedAudioCodec, CodecCompressionReport) {
        let (norm_w, layer_scales, raw_w) = self.flatten_normalized_weights();
        let flat_b = self.flatten_all_biases();
        let total_weights = norm_w.len();

        // Pack into 192-column (exact 2 * LEECH_GROUP_SIZE) row-major matrix for zero group padding waste
        let cols = if total_weights >= 2 * LEECH_GROUP_SIZE {
            2 * LEECH_GROUP_SIZE
        } else {
            LEECH_GROUP_SIZE
        };
        let rows = total_weights.div_ceil(cols).max(1);
        let mut padded = vec![0.0_f32; rows * cols];
        padded[..total_weights].copy_from_slice(&norm_w);

        let (bank, bank_stats) = compress_matrix_leech_wy(&padded, rows, cols, wy_rank);
        let recon_norm = bank.decompress_f32();
        let recon_w = self.unscale_flattened_weights(&recon_norm[..total_weights], &layer_scales);

        let (weight_cosine, sqnr_db) = cosine_and_sqnr(&raw_w, &recon_w);
        let bias_bytes = flat_b.len() * 2; // stored as bf16
        let scale_bytes = layer_scales.len() * 4;
        let biases_bf16: Vec<bf16> = flat_b.iter().map(|&v| bf16::from_f32(v)).collect();

        let fp32_bytes = (total_weights + flat_b.len()) * 4;
        let bf16_bytes = (total_weights + flat_b.len()) * 2;
        let compressed_bytes = bank.memory_bytes() + bias_bytes + scale_bytes;
        let effective_bpw =
            (compressed_bytes as f32 * 8.0) / ((total_weights + flat_b.len()).max(1) as f32);

        let compressed = CompressedAudioCodec {
            config: self.config.clone(),
            total_weights,
            layer_scales,
            weight_bank: bank,
            biases_bf16,
        };

        let report = CodecCompressionReport {
            total_weights,
            fp32_bytes,
            bf16_bytes,
            compressed_bytes,
            effective_bpw,
            compression_vs_bf16: (bf16_bytes as f32) / (compressed_bytes.max(1) as f32),
            compression_vs_fp32: (fp32_bytes as f32) / (compressed_bytes.max(1) as f32),
            weight_cosine,
            sqnr_db,
            coherence_before_wy: bank_stats.coherence_before_wy,
            coherence_after_wy: bank_stats.coherence_after_wy,
            wy_rank_used: bank_stats.wy_rank_used,
        };

        (compressed, report)
    }

    fn layer_weight_slices(&self) -> Vec<&[f32]> {
        let mut out: Vec<&[f32]> =
            Vec::with_capacity(4 + 2 * self.enc_stages.len() + 2 * self.dec_stages.len());
        out.push(&self.enc_stem.weight);
        for s in &self.enc_stages {
            out.push(&s.res_conv.weight);
            out.push(&s.down_conv.weight);
        }
        out.push(&self.enc_proj.weight);
        out.push(&self.dec_proj.weight);
        for s in &self.dec_stages {
            out.push(&s.up_conv.weight);
            out.push(&s.res_conv.weight);
        }
        out.push(&self.dec_head.weight);
        out
    }

    fn flatten_normalized_weights(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let slices = self.layer_weight_slices();
        let total = self.weight_count();
        let mut norm_all = Vec::with_capacity(total);
        let mut raw_all = Vec::with_capacity(total);
        let mut scales = Vec::with_capacity(slices.len());
        for sl in slices {
            let rms = (sl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                / (sl.len().max(1) as f64))
                .sqrt() as f32;
            let s = if rms > 1e-12 { rms } else { 1.0 };
            scales.push(s);
            let inv_s = 1.0 / s;
            for &v in sl {
                raw_all.push(v);
                norm_all.push(v * inv_s);
            }
        }
        (norm_all, scales, raw_all)
    }

    fn unscale_flattened_weights(&self, norm_w: &[f32], scales: &[f32]) -> Vec<f32> {
        let slices = self.layer_weight_slices();
        let mut out = Vec::with_capacity(norm_w.len());
        let mut off = 0usize;
        for (sl, &s) in slices.iter().zip(scales.iter()) {
            let n = sl.len();
            for &v in &norm_w[off..off + n] {
                out.push(v * s);
            }
            off += n;
        }
        out
    }
}

/// Statistics from compressing a single matrix with `Leech 2.5-bit + Compact WY`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LeechWyMatrixStats {
    pub coherence_before_wy: f32,
    pub coherence_after_wy: f32,
    pub wy_rank_used: usize,
    pub compression_vs_bf16: f32,
    pub reconstruction_cosine: f32,
    pub sqnr_db: f32,
}

/// A 2D weight matrix `[rows, cols]` compressed via **Compact WY Householder outlier
/// alignment** (`bf16` Householder basis `Y`) + **Leech Lattice $\Lambda_{24}$ 2.5-bit**
/// vector quantization (`ContiguousLeechWeightStore`).
#[derive(Debug, Clone)]
pub struct LeechWyMatrix {
    pub rows: usize,
    pub cols: usize,
    pub wy_rank: usize,
    /// Quantized Householder basis vectors `[wy_rank, cols]` in `bf16` (exact orthogonal `Q`
    /// is deterministically rebuilt via `CompactWy::from_householders`).
    pub wy_vectors_bf16: Vec<bf16>,
    /// Leech 2.5-bit quantized rotated weights `W Q`.
    pub leech_store: ContiguousLeechWeightStore,
}

impl LeechWyMatrix {
    /// Total compressed byte footprint (Leech 2.5-bit codes + group scales + bf16 WY Householders).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.leech_store.memory_bytes() + self.wy_vectors_bf16.len() * 2
    }

    /// Rebuild the exact orthogonal [`CompactWy`] operator from stored `bf16` Householder vectors.
    pub fn rebuild_wy(&self) -> CompactWy {
        if self.wy_rank == 0 {
            return CompactWy::identity(self.cols);
        }
        let mut vecs = Vec::with_capacity(self.wy_rank);
        for j in 0..self.wy_rank {
            let row = &self.wy_vectors_bf16[j * self.cols..(j + 1) * self.cols];
            vecs.push(row.iter().map(|v| v.to_f32()).collect());
        }
        CompactWy::from_householders(self.cols, &vecs)
    }

    /// Dequantize Leech $\Lambda_{24}$ codes and invert the exact WY rotation:
    /// $\hat{W} = \widehat{(W Q)} Q^T$.
    pub fn decompress_f32(&self) -> Vec<f32> {
        let w_rot_hat = self.leech_store.to_f32_row_major();
        if self.wy_rank == 0 {
            return w_rot_hat;
        }
        let wy = self.rebuild_wy();
        let mut w_hat = vec![0.0_f32; self.rows * self.cols];
        // CompactWy::apply computes Out = X Q^T = (W Q) Q^T = W!
        wy.apply(&w_rot_hat, self.rows, &mut w_hat);
        w_hat
    }
}

/// Compress an arbitrary row-major matrix `w [rows, cols]` with `CompactWy` (`k = wy_rank`,
/// typically `16`) followed by `Leech 2.5-bit` Hadamard-rotated $\Lambda_{24}$ quantization.
pub fn compress_matrix_leech_wy(
    w: &[f32],
    rows: usize,
    cols: usize,
    wy_rank: usize,
) -> (LeechWyMatrix, LeechWyMatrixStats) {
    assert_eq!(w.len(), rows * cols, "compress_matrix_leech_wy shape mismatch");
    let coh_before = peak_coherence(w);

    let k_eff = wy_rank.min(rows).min(cols);
    let (wy_vectors_bf16, wy_exact, actual_k) = if k_eff > 0 {
        let wy_fit = CompactWy::fit_outlier_alignment(w, rows, cols, k_eff);
        let k_actual = wy_fit.k;
        // Extract each column j of wy_fit.y [cols, k_actual], quantize to bf16, and rebuild exact Q
        // so encode and decode share the bit-identical orthogonal matrix!
        let mut vecs_bf16 = Vec::with_capacity(k_actual * cols);
        let mut vecs_f32 = Vec::with_capacity(k_actual);
        for j in 0..k_actual {
            let mut v = Vec::with_capacity(cols);
            for r in 0..cols {
                let qb = bf16::from_f32(wy_fit.y[r * k_actual + j]);
                vecs_bf16.push(qb);
                v.push(qb.to_f32());
            }
            vecs_f32.push(v);
        }
        let wy_exact = CompactWy::from_householders(cols, &vecs_f32);
        (vecs_bf16, wy_exact, k_actual)
    } else {
        (Vec::new(), CompactWy::identity(cols), 0)
    };

    let mut w_rot = vec![0.0_f32; rows * cols];
    wy_exact.apply_right(w, rows, &mut w_rot);
    let coh_after = peak_coherence(&w_rot);

    // Use HadamardMode::None because CompactWy already rotated dominant singular vectors onto
    // maximally-flat orthonormal targets (a block FWHT on top of DCT-0 would re-concentrate DC).
    let leech_store = ContiguousLeechWeightStore::from_f32_row_major(
        rows,
        cols,
        &w_rot,
        LeechBits::Bit2_5,
        HadamardMode::None,
    );

    let mat = LeechWyMatrix {
        rows,
        cols,
        wy_rank: actual_k,
        wy_vectors_bf16,
        leech_store,
    };

    let recon = mat.decompress_f32();
    let (cos, sqnr_db) = cosine_and_sqnr(w, &recon);
    let bf16_bytes = (rows * cols * 2) as f32;
    let stats = LeechWyMatrixStats {
        coherence_before_wy: coh_before,
        coherence_after_wy: coh_after,
        wy_rank_used: actual_k,
        compression_vs_bf16: bf16_bytes / (mat.memory_bytes().max(1) as f32),
        reconstruction_cosine: cos,
        sqnr_db,
    };

    (mat, stats)
}

/// Compressed [`ContinuousAudioCodec`] stored in `Leech 2.5-bit + Compact WY-16` format.
#[derive(Debug, Clone)]
pub struct CompressedAudioCodec {
    pub config: ContinuousAudioCodecConfig,
    pub total_weights: usize,
    pub layer_scales: Vec<f32>,
    pub weight_bank: LeechWyMatrix,
    pub biases_bf16: Vec<bf16>,
}

impl CompressedAudioCodec {
    /// Total compressed byte size in memory.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.weight_bank.memory_bytes()
            + self.biases_bf16.len() * 2
            + self.layer_scales.len() * 4
    }

    /// Reconstruct an executable [`ContinuousAudioCodec`] from compressed `Leech + WY` storage.
    pub fn decompress(&self) -> Result<ContinuousAudioCodec> {
        let mut codec = ContinuousAudioCodec::new(self.config.clone())?;
        let norm_w = self.weight_bank.decompress_f32();
        let flat_w = codec.unscale_flattened_weights(&norm_w[..self.total_weights], &self.layer_scales);
        let flat_b: Vec<f32> = self.biases_bf16.iter().map(|b| b.to_f32()).collect();
        codec.restore_from_flat_weights(&flat_w, &flat_b)?;
        Ok(codec)
    }
}

/// Summary metrics for `ContinuousAudioCodec::compress_leech_wy`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CodecCompressionReport {
    pub total_weights: usize,
    pub fp32_bytes: usize,
    pub bf16_bytes: usize,
    pub compressed_bytes: usize,
    pub effective_bpw: f32,
    pub compression_vs_bf16: f32,
    pub compression_vs_fp32: f32,
    pub weight_cosine: f32,
    pub sqnr_db: f32,
    pub coherence_before_wy: f32,
    pub coherence_after_wy: f32,
    pub wy_rank_used: usize,
}

fn cosine_and_sqnr(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut dot = 0.0_f64;
    let mut sig_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;
    let mut err_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        sig_sq += xf * xf;
        b_sq += yf * yf;
        let d = xf - yf;
        err_sq += d * d;
    }
    let cos = (dot / (sig_sq.sqrt() * b_sq.sqrt()).max(1e-18)) as f32;
    let sqnr = (10.0 * (sig_sq / err_sq.max(1e-24)).log10()) as f32;
    (cos, sqnr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::synth_harmonic_speech_like;

    #[test]
    fn test_continuous_codec_50hz_encode_decode_and_safetensors_roundtrip() {
        let cfg = ContinuousAudioCodecConfig::default_24khz_50hz();
        assert_eq!(cfg.hop_length(), 480);
        assert!((cfg.frame_rate_hz() - 50.0).abs() < 1e-5);

        let codec = ContinuousAudioCodec::new(cfg.clone()).unwrap();
        let sig = synth_harmonic_speech_like(24_000, 0.2, 140.0, &[700.0, 1220.0, 2600.0]);
        let (latents, t_frames) = codec.encode(&sig.samples).unwrap();
        assert_eq!(t_frames, 10); // 0.2s * 50 Hz = 10 frames
        assert_eq!(latents.len(), cfg.latent_dim * t_frames);
        assert!(latents.iter().all(|v| v.is_finite()));

        let decoded = codec.decode(&latents, t_frames).unwrap();
        assert_eq!(decoded.len(), t_frames * cfg.hop_length());
        assert!(decoded.iter().all(|v| v.is_finite() && v.abs() <= 1.0));

        // Exact bit-for-bit safetensors roundtrip
        let st_bytes = codec.to_safetensors_bytes().unwrap();
        let reloaded = ContinuousAudioCodec::from_safetensors_bytes(&st_bytes, cfg).unwrap();
        let (latents2, t_frames2) = reloaded.encode(&sig.samples).unwrap();
        assert_eq!(t_frames, t_frames2);
        assert_eq!(latents, latents2);
        let decoded2 = reloaded.decode(&latents2, t_frames2).unwrap();
        assert_eq!(decoded, decoded2);
    }

    #[test]
    fn test_codec_leech_2_5bit_plus_wy16_compression_and_fidelity() {
        let cfg = ContinuousAudioCodecConfig::default_24khz_50hz();
        let codec = ContinuousAudioCodec::new(cfg).unwrap();

        let (compressed, report) = codec.compress_leech_wy(16);
        assert_eq!(report.wy_rank_used, 16);
        assert!(
            report.compression_vs_bf16 > 4.8,
            "expected ~5x+ compression vs BF16, got {:.2}x (bpw={:.3})",
            report.compression_vs_bf16,
            report.effective_bpw
        );
        assert!(
            report.weight_cosine > 0.96,
            "expected Leech 2.5-bit + WY-16 weight cosine > 0.96, got {:.4}",
            report.weight_cosine
        );
        assert!(
            report.sqnr_db > 11.5,
            "expected SQNR > 11.5 dB, got {:.2} dB",
            report.sqnr_db
        );

        // Verify decompressed codec executes cleanly and closely matches FP32 latent output
        let decomp = compressed.decompress().unwrap();
        let probe = synth_harmonic_speech_like(24_000, 0.1, 150.0, &[600.0, 1400.0]);
        let (lat_orig, tf) = codec.encode(&probe.samples).unwrap();
        let (lat_comp, tf2) = decomp.encode(&probe.samples).unwrap();
        assert_eq!(tf, tf2);
        let (lat_cos, _) = cosine_and_sqnr(&lat_orig, &lat_comp);
        assert!(
            lat_cos > 0.90,
            "compressed codec latent cosine too low: {lat_cos:.4}"
        );
    }

    #[test]
    fn test_wy16_slashes_spiked_weight_coherence_before_leech() {
        let mut rng = SplitMix64::new(0x5B1C_E001);
        let rows = 128;
        let cols = 192;
        let mut w: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal_f32() * 0.15).collect();
        // Inject heavy-tail outlier channels typical of trained neural audio codecs
        for r in 0..rows {
            w[r * cols + 11] += 6.5 * (0.5 + rng.next_normal_f32().abs());
            w[r * cols + 77] -= 5.5 * (0.5 + rng.next_normal_f32().abs());
            w[r * cols + 143] += 5.0 * rng.next_normal_f32();
        }
        let (_mat, stats) = compress_matrix_leech_wy(&w, rows, cols, 16);
        assert!(
            stats.coherence_after_wy < stats.coherence_before_wy * 0.55,
            "WY-16 should cut peak coherence: before={:.2}, after={:.2}",
            stats.coherence_before_wy,
            stats.coherence_after_wy
        );
        assert!(
            stats.reconstruction_cosine > 0.97,
            "Leech+WY cosine on spiked matrix: {:.4}",
            stats.reconstruction_cosine
        );
    }
}
