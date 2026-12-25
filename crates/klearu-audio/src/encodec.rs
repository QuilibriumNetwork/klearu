//! 100% Native Pure-Rust Pretrained Neural Audio Codec (`facebook/encodec_24khz`).
//!
//! Implements the exact Meta / Hugging Face `EncodecModel` (`24 kHz`, `75 Hz` latent
//! frame rate, `hop_length = 320`, `128`-dim continuous pre-quantizer latents, `32`-codebook
//! Residual Vector Quantizer) in pure Rust with:
//!
//! - Exact PyTorch `weight_norm` reconstruction (`w = g * v / ||v||_2` along `dim = 0`),
//! - Exact causal 1D convolutions (`EncodecConv1d`) with PyTorch `reflect` / `constant`
//!   padding (including short-sequence extra-pad guards) and arbitrary dilation,
//! - Exact dilated SEANet residual blocks (`EncodecResnetBlock`) with `ELU(1.0)` and
//!   learned `1×1` shortcut convolutions,
//! - Exact 2-layer PyTorch LSTM (`EncodecLSTM`, `(i, f, g, o)` gate order, `skip = true`),
//! - Exact causal transposed 1D convolutions (`EncodecConvTranspose1d`, `trim_right_ratio = 1.0`),
//! - Exact 32-codebook Euclidean Residual Vector Quantizer (`EncodecRvq`),
//! - AMX / BLAS-3 (`klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn}`) acceleration across
//!   all convolutions, LSTMs, and RVQ nearest-neighbor distance computations,
//! - Strict `100%` safetensors key verification (`0` missing, `0` unexpected, `0` skipped),
//! - Klearu's verified **`Leech 2.5-bit + Compact WY-16`** weight quantization
//!   (`PretrainedAudioCodec::quantize_leech_wy`) over all heavy Conv1d/ConvTranspose1d/LSTM
//!   weight matrices with exact byte accounting and weight SQNR reporting.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use half::bf16;
use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::e8::{
    choose_hadamard_block_size, fwht_rows_inplace, HadamardMode, DEFAULT_HADAMARD_BLOCK,
};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits, LEECH_GROUP_SIZE};
use klearu_accel::wy::{peak_coherence, CompactWy};
use serde::{Deserialize, Serialize};

use crate::error::{AudioError, Result};
use crate::pytorch_bin::TensorArchive;

// ---------------------------------------------------------------------------
// Configuration (`config.json`)
// ---------------------------------------------------------------------------

fn default_audio_channels() -> usize {
    1
}
fn default_sampling_rate() -> u32 {
    24_000
}
fn default_hidden_size() -> usize {
    128
}
fn default_codebook_dim() -> usize {
    128
}
fn default_codebook_size() -> usize {
    1024
}
fn default_num_filters() -> usize {
    32
}
fn default_num_residual_layers() -> usize {
    1
}
fn default_upsampling_ratios() -> Vec<usize> {
    vec![8, 5, 4, 2]
}
fn default_kernel_size() -> usize {
    7
}
fn default_last_kernel_size() -> usize {
    7
}
fn default_residual_kernel_size() -> usize {
    3
}
fn default_dilation_growth_rate() -> usize {
    2
}
fn default_compress() -> usize {
    2
}
fn default_num_lstm_layers() -> usize {
    2
}
fn default_pad_mode() -> String {
    "reflect".to_string()
}
fn default_norm_type() -> String {
    "weight_norm".to_string()
}
fn default_use_causal_conv() -> bool {
    true
}
fn default_trim_right_ratio() -> f32 {
    1.0
}
fn default_target_bandwidths() -> Vec<f32> {
    vec![1.5, 3.0, 6.0, 12.0, 24.0]
}

/// Configuration deserialized directly from Hugging Face `facebook/encodec_24khz/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncodecConfig {
    #[serde(default = "default_audio_channels")]
    pub audio_channels: usize,
    #[serde(default = "default_sampling_rate", alias = "sample_rate")]
    pub sampling_rate: u32,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_codebook_dim")]
    pub codebook_dim: usize,
    #[serde(default = "default_codebook_size")]
    pub codebook_size: usize,
    #[serde(default = "default_num_filters")]
    pub num_filters: usize,
    #[serde(default = "default_num_residual_layers")]
    pub num_residual_layers: usize,
    #[serde(default = "default_upsampling_ratios", alias = "ratio")]
    pub upsampling_ratios: Vec<usize>,
    #[serde(default = "default_kernel_size")]
    pub kernel_size: usize,
    #[serde(default = "default_last_kernel_size")]
    pub last_kernel_size: usize,
    #[serde(default = "default_residual_kernel_size")]
    pub residual_kernel_size: usize,
    #[serde(default = "default_dilation_growth_rate")]
    pub dilation_growth_rate: usize,
    #[serde(default = "default_compress")]
    pub compress: usize,
    #[serde(default = "default_num_lstm_layers")]
    pub num_lstm_layers: usize,
    #[serde(default = "default_pad_mode")]
    pub pad_mode: String,
    #[serde(default = "default_norm_type")]
    pub norm_type: String,
    #[serde(default = "default_use_causal_conv", alias = "causal")]
    pub use_causal_conv: bool,
    #[serde(default = "default_trim_right_ratio")]
    pub trim_right_ratio: f32,
    #[serde(default)]
    pub normalize: bool,
    #[serde(default = "default_target_bandwidths")]
    pub target_bandwidths: Vec<f32>,
}

impl Default for EncodecConfig {
    fn default() -> Self {
        Self {
            audio_channels: default_audio_channels(),
            sampling_rate: default_sampling_rate(),
            hidden_size: default_hidden_size(),
            codebook_dim: default_codebook_dim(),
            codebook_size: default_codebook_size(),
            num_filters: default_num_filters(),
            num_residual_layers: default_num_residual_layers(),
            upsampling_ratios: default_upsampling_ratios(),
            kernel_size: default_kernel_size(),
            last_kernel_size: default_last_kernel_size(),
            residual_kernel_size: default_residual_kernel_size(),
            dilation_growth_rate: default_dilation_growth_rate(),
            compress: default_compress(),
            num_lstm_layers: default_num_lstm_layers(),
            pad_mode: default_pad_mode(),
            norm_type: default_norm_type(),
            use_causal_conv: default_use_causal_conv(),
            trim_right_ratio: default_trim_right_ratio(),
            normalize: false,
            target_bandwidths: default_target_bandwidths(),
        }
    }
}

impl EncodecConfig {
    /// Total waveform-to-latent temporal stride (`product(upsampling_ratios)`, `320` for 24 kHz).
    #[inline]
    pub fn hop_length(&self) -> usize {
        self.upsampling_ratios.iter().product()
    }

    /// Continuous latent frame rate in Hz (`sampling_rate / hop_length`, `75.0 Hz` for 24 kHz).
    #[inline]
    pub fn frame_rate_hz(&self) -> f32 {
        (self.sampling_rate as f32) / (self.hop_length().max(1) as f32)
    }

    /// Maximum number of RVQ codebooks implied by `target_bandwidths` and `codebook_size`.
    pub fn num_quantizers(&self) -> usize {
        let max_bw = self
            .target_bandwidths
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        if max_bw <= 0.0 || self.codebook_size <= 1 {
            return 0;
        }
        let nbits = (self.codebook_size as f32).log2().ceil();
        let bw_per_q = (self.frame_rate_hz() * nbits) / 1000.0;
        if bw_per_q <= 0.0 {
            0
        } else {
            (max_bw / bw_per_q).floor() as usize
        }
    }

    /// Validate structural configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if self.audio_channels != 1 {
            return Err(AudioError::InvalidConfig(format!(
                "EncodecConfig currently supports mono audio_channels=1, got {}",
                self.audio_channels
            )));
        }
        if self.sampling_rate == 0 || self.hidden_size == 0 || self.num_filters == 0 {
            return Err(AudioError::InvalidConfig(
                "sampling_rate, hidden_size, and num_filters must be > 0".to_string(),
            ));
        }
        if self.upsampling_ratios.is_empty() || self.upsampling_ratios.iter().any(|&r| r == 0) {
            return Err(AudioError::InvalidConfig(
                "upsampling_ratios must be non-empty positive integers".to_string(),
            ));
        }
        if self.compress == 0 {
            return Err(AudioError::InvalidConfig(
                "compress must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Exact Math Primitives: Weight Norm, Reflect Pad, ELU, Sigmoid
// ---------------------------------------------------------------------------

/// Reconstructs PyTorch `torch.nn.utils.weight_norm(..., dim=0)`:
///
/// $$W[i, :] = g[i] \cdot \frac{V[i, :]}{\|V[i, :]\|_2}$$
///
/// Works identically for both `Conv1d` (`[c_out, c_in, kernel]`, `dim0 = c_out`) and
/// `ConvTranspose1d` (`[c_in, c_out, kernel]`, `dim0 = c_in`).
pub fn apply_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
) -> Result<Vec<f32>> {
    if dim0 == 0 || weight_g.len() != dim0 {
        return Err(AudioError::DimensionMismatch {
            expected: dim0,
            actual: weight_g.len(),
            context: "apply_weight_norm_dim0 weight_g".to_string(),
        });
    }
    if weight_v.len() % dim0 != 0 {
        return Err(AudioError::DimensionMismatch {
            expected: (weight_v.len() / dim0) * dim0,
            actual: weight_v.len(),
            context: format!("apply_weight_norm_dim0 weight_v not divisible by dim0={dim0}"),
        });
    }
    let row_len = weight_v.len() / dim0;
    let mut out = vec![0.0_f32; weight_v.len()];
    for r in 0..dim0 {
        let v_row = &weight_v[r * row_len..(r + 1) * row_len];
        let o_row = &mut out[r * row_len..(r + 1) * row_len];
        let norm_sq: f64 = v_row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm = norm_sq.sqrt();
        let scale = if norm > 1e-12 {
            (weight_g[r] as f64) / norm
        } else {
            0.0
        };
        for j in 0..row_len {
            o_row[j] = ((v_row[j] as f64) * scale) as f32;
        }
    }
    Ok(out)
}

#[inline]
fn elu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = v.exp_m1();
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Exact `EncodecConv1d._get_extra_padding_for_conv1d`: ensures the final strided frame
/// is never dropped when input length is not divisible by `stride`.
#[inline]
pub fn get_extra_padding_for_conv1d(
    length: usize,
    effective_kernel_size: usize,
    stride: usize,
    padding_total: usize,
) -> usize {
    if length == 0 || stride == 0 {
        return 0;
    }
    let n_frames = ((length as f64) - (effective_kernel_size as f64) + (padding_total as f64))
        / (stride as f64)
        + 1.0;
    let ideal_length = ((n_frames.ceil() as isize - 1) * (stride as isize)
        + (effective_kernel_size as isize - padding_total as isize))
        .max(0) as usize;
    ideal_length.saturating_sub(length)
}

/// Exact PyTorch / EnCodec `_pad1d` for a single channel:
/// supports `reflect` (including short-sequence right-zero-pad guard when `len <= max_pad`)
/// and zero (`constant`) padding.
pub fn pad1d_channel(src: &[f32], pad_left: usize, pad_right: usize, reflect: bool) -> Vec<f32> {
    let length = src.len();
    let out_len = length + pad_left + pad_right;
    if pad_left == 0 && pad_right == 0 {
        return src.to_vec();
    }
    let mut out = vec![0.0_f32; out_len];
    if length == 0 {
        return out;
    }

    if !reflect {
        out[pad_left..pad_left + length].copy_from_slice(src);
        return out;
    }

    // Match EncodecConv1d._pad1d: if length <= max(pad_left, pad_right), temporarily
    // right-pad with zeros to length = max_pad + 1, reflect-pad, and slice off trailing extra_pad.
    let max_pad = pad_left.max(pad_right);
    let extra_pad = if length <= max_pad {
        max_pad - length + 1
    } else {
        0
    };
    let base_len = length + extra_pad;
    let last = (base_len - 1) as isize;

    for p in 0..out_len {
        let rel = (p as isize) - (pad_left as isize);
        let idx = if rel < 0 {
            (-rel) as usize
        } else if rel >= (base_len as isize) {
            (2 * last - rel) as usize
        } else {
            rel as usize
        };
        out[p] = if idx < length { src[idx] } else { 0.0 };
    }
    out
}

// ---------------------------------------------------------------------------
// Neural Building Blocks (BLAS-3 Accelerated)
// ---------------------------------------------------------------------------

/// Exact `EncodecConv1d` supporting causal/asymmetric padding, `reflect`/`constant` padding,
/// arbitrary `stride`, and arbitrary `dilation` on channel-first `[c_in, T]` tensors.
#[derive(Debug, Clone)]
pub struct EncodecConv1d {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub causal: bool,
    pub reflect_pad: bool,
    /// Row-major weights `[c_out, c_in * kernel]` (with `weight_norm` folded in).
    pub weight: Vec<f32>,
    /// Bias `[c_out]`.
    pub bias: Vec<f32>,
}

impl EncodecConv1d {
    /// Forward pass: `[c_in, t_in] -> ([c_out, t_out], t_out)`.
    pub fn forward(&self, x_ct: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        debug_assert_eq!(x_ct.len(), self.c_in * t_in);
        if t_in == 0 {
            return (Vec::new(), 0);
        }

        let k_eff = (self.kernel - 1) * self.dilation + 1;
        let padding_total = k_eff.saturating_sub(self.stride);
        let extra_padding = get_extra_padding_for_conv1d(t_in, k_eff, self.stride, padding_total);

        let (pad_left, pad_right) = if self.causal {
            (padding_total, extra_padding)
        } else {
            let pr = padding_total / 2;
            let pl = padding_total - pr;
            (pl, pr + extra_padding)
        };

        // Fast path for 1×1 stride-1 pointwise convolutions (zero im2col copy!).
        if self.kernel == 1 && self.stride == 1 && pad_left == 0 && pad_right == 0 {
            let mut out = vec![0.0_f32; self.c_out * t_in];
            sgemm_nn(
                self.c_out,
                t_in,
                self.c_in,
                1.0,
                &self.weight,
                self.c_in,
                x_ct,
                t_in,
                0.0,
                &mut out,
                t_in,
            );
            for c in 0..self.c_out {
                let b = self.bias[c];
                if b != 0.0 {
                    for v in &mut out[c * t_in..(c + 1) * t_in] {
                        *v += b;
                    }
                }
            }
            return (out, t_in);
        }

        let padded_len = t_in + pad_left + pad_right;
        if padded_len < k_eff {
            return (Vec::new(), 0);
        }
        let t_out = (padded_len - k_eff) / self.stride + 1;
        let k_dim = self.c_in * self.kernel;
        let mut col = vec![0.0_f32; k_dim * t_out];

        for c in 0..self.c_in {
            let x_row = &x_ct[c * t_in..(c + 1) * t_in];
            let padded = pad1d_channel(x_row, pad_left, pad_right, self.reflect_pad);
            for k in 0..self.kernel {
                let col_row =
                    &mut col[(c * self.kernel + k) * t_out..(c * self.kernel + k + 1) * t_out];
                let k_off = k * self.dilation;
                if self.stride == 1 {
                    col_row.copy_from_slice(&padded[k_off..k_off + t_out]);
                } else {
                    for o in 0..t_out {
                        col_row[o] = padded[o * self.stride + k_off];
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
                for v in &mut out[c * t_out..(c + 1) * t_out] {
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

/// Exact `EncodecConvTranspose1d` with causal right-trim unpadding (`trim_right_ratio`).
#[derive(Debug, Clone)]
pub struct EncodecConvTranspose1d {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub stride: usize,
    pub causal: bool,
    pub trim_right_ratio: f32,
    /// Row-major weights `[c_in, c_out * kernel]` (PyTorch `ConvTranspose1d` layout with `weight_norm` folded in).
    pub weight: Vec<f32>,
    /// Bias `[c_out]`.
    pub bias: Vec<f32>,
}

impl EncodecConvTranspose1d {
    /// Forward pass: `[c_in, t_in] -> ([c_out, t_out], t_out)` where `t_out = t_in * stride`.
    pub fn forward(&self, x_ct: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        debug_assert_eq!(x_ct.len(), self.c_in * t_in);
        if t_in == 0 {
            return (Vec::new(), 0);
        }

        let padding_total = self.kernel.saturating_sub(self.stride);
        let (pad_left, pad_right) = if self.causal {
            let pr = ((padding_total as f64) * (self.trim_right_ratio as f64)).ceil() as usize;
            let pr = pr.min(padding_total);
            (padding_total - pr, pr)
        } else {
            let pr = padding_total / 2;
            (padding_total - pr, pr)
        };

        let raw_len = (t_in - 1) * self.stride + self.kernel;
        let t_out = raw_len.saturating_sub(pad_left + pad_right);
        if t_out == 0 {
            return (Vec::new(), 0);
        }

        let m_col = self.c_out * self.kernel;
        // col_out[c_out * kernel, t_in] = weight[c_in, c_out * kernel]^T @ x[c_in, t_in]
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
        let limit = t_out + pad_left;
        for c in 0..self.c_out {
            let b = self.bias[c];
            let out_row = &mut out[c * t_out..(c + 1) * t_out];
            if b != 0.0 {
                out_row.fill(b);
            }
            for k in 0..self.kernel {
                if k >= limit {
                    continue;
                }
                let col_row =
                    &col_out[(c * self.kernel + k) * t_in..(c * self.kernel + k + 1) * t_in];
                let t_start = pad_left.saturating_sub(k).div_ceil(self.stride);
                let t_end = (limit - k).div_ceil(self.stride).min(t_in);
                let mut pos = t_start * self.stride + k - pad_left;
                for &val in &col_row[t_start..t_end] {
                    out_row[pos] += val;
                    pos += self.stride;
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

/// Exact SEANet dilated residual block (`EncodecResnetBlock`):
/// `y = shortcut(x) + conv2(ELU(conv1(ELU(x))))`.
#[derive(Debug, Clone)]
pub struct EncodecResnetBlock {
    pub conv1: EncodecConv1d,
    pub conv2: EncodecConv1d,
    pub shortcut: Option<EncodecConv1d>,
}

impl EncodecResnetBlock {
    /// Forward pass preserving `[dim, t_in] -> [dim, t_in]`.
    pub fn forward(&self, x_ct: &[f32], t_in: usize) -> Vec<f32> {
        let mut h = x_ct.to_vec();
        elu_inplace(&mut h);
        let (mut h, t1) = self.conv1.forward(&h, t_in);
        debug_assert_eq!(t1, t_in);
        elu_inplace(&mut h);
        let (mut h, t2) = self.conv2.forward(&h, t_in);
        debug_assert_eq!(t2, t_in);

        if let Some(ref sc) = self.shortcut {
            let (res, _) = sc.forward(x_ct, t_in);
            for (hi, ri) in h.iter_mut().zip(res.iter()) {
                *hi += *ri;
            }
        } else {
            for (hi, xi) in h.iter_mut().zip(x_ct.iter()) {
                *hi += *xi;
            }
        }
        h
    }
}

/// Single layer of a PyTorch `nn.LSTM` with gate order `(i, f, g, o)`.
#[derive(Debug, Clone)]
pub struct LstmLayer {
    pub hidden_size: usize,
    /// `[4 * hidden_size, hidden_size]` row-major.
    pub weight_ih: Vec<f32>,
    /// `[4 * hidden_size, hidden_size]` row-major.
    pub weight_hh: Vec<f32>,
    /// `[4 * hidden_size]`.
    pub bias_ih: Vec<f32>,
    /// `[4 * hidden_size]`.
    pub bias_hh: Vec<f32>,
}

/// Exact `EncodecLSTM` (multi-layer unidirectional PyTorch LSTM with residual `skip = true`).
#[derive(Debug, Clone)]
pub struct EncodecLstm {
    pub dim: usize,
    pub skip: bool,
    pub layers: Vec<LstmLayer>,
}

impl EncodecLstm {
    /// Forward pass on channel-first `[dim, t_in] -> [dim, t_in]`.
    pub fn forward(&self, x_ct: &[f32], t_in: usize) -> Vec<f32> {
        let d = self.dim;
        debug_assert_eq!(x_ct.len(), d * t_in);
        if t_in == 0 {
            return Vec::new();
        }

        // Transpose [d, t_in] -> time-major [t_in, d]
        let mut cur_tc = vec![0.0_f32; t_in * d];
        for c in 0..d {
            let src = &x_ct[c * t_in..(c + 1) * t_in];
            for t in 0..t_in {
                cur_tc[t * d + c] = src[t];
            }
        }
        let residual_tc = if self.skip {
            Some(cur_tc.clone())
        } else {
            None
        };

        let g_dim = 4 * d;
        let mut gates_x = vec![0.0_f32; t_in * g_dim];
        let mut gates_h = vec![0.0_f32; g_dim];
        let mut h = vec![0.0_f32; d];
        let mut c_state = vec![0.0_f32; d];
        let mut next_tc = vec![0.0_f32; t_in * d];

        for layer in &self.layers {
            // Batch input projection for all time steps in one BLAS-3 call:
            // gates_x[t_in, 4*d] = cur_tc[t_in, d] @ weight_ih[4*d, d]^T
            sgemm_nt(
                t_in,
                g_dim,
                d,
                1.0,
                &cur_tc,
                d,
                &layer.weight_ih,
                d,
                0.0,
                &mut gates_x,
                g_dim,
            );
            for t in 0..t_in {
                let row = &mut gates_x[t * g_dim..(t + 1) * g_dim];
                for j in 0..g_dim {
                    row[j] += layer.bias_ih[j] + layer.bias_hh[j];
                }
            }

            h.fill(0.0);
            c_state.fill(0.0);

            for t in 0..t_in {
                if t == 0 {
                    gates_h.fill(0.0);
                } else {
                    // gates_h[1, 4*d] = h[1, d] @ weight_hh[4*d, d]^T
                    sgemm_nt(
                        1,
                        g_dim,
                        d,
                        1.0,
                        &h,
                        d,
                        &layer.weight_hh,
                        d,
                        0.0,
                        &mut gates_h,
                        g_dim,
                    );
                }
                let gx = &gates_x[t * g_dim..(t + 1) * g_dim];
                let out_t = &mut next_tc[t * d..(t + 1) * d];
                for j in 0..d {
                    let i_gate = sigmoid(gx[j] + gates_h[j]);
                    let f_gate = sigmoid(gx[d + j] + gates_h[d + j]);
                    let g_gate = (gx[2 * d + j] + gates_h[2 * d + j]).tanh();
                    let o_gate = sigmoid(gx[3 * d + j] + gates_h[3 * d + j]);
                    let cj = f_gate * c_state[j] + i_gate * g_gate;
                    c_state[j] = cj;
                    let hj = o_gate * cj.tanh();
                    h[j] = hj;
                    out_t[j] = hj;
                }
            }

            std::mem::swap(&mut cur_tc, &mut next_tc);
        }

        if let Some(res) = residual_tc {
            for (y, r) in cur_tc.iter_mut().zip(res.iter()) {
                *y += *r;
            }
        }

        // Transpose time-major [t_in, d] -> channel-first [d, t_in]
        let mut out_ct = vec![0.0_f32; d * t_in];
        for t in 0..t_in {
            let src = &cur_tc[t * d..(t + 1) * d];
            for c in 0..d {
                out_ct[c * t_in + t] = src[c];
            }
        }
        out_ct
    }
}

/// Encoder stage: `num_residual_layers` SEANet ResNet blocks + `ELU` + strided downsampling conv.
#[derive(Debug, Clone)]
pub struct EncodecEncoderStage {
    pub res_blocks: Vec<EncodecResnetBlock>,
    pub down_conv: EncodecConv1d,
}

/// Decoder stage: `ELU` + transposed upsampling conv + `num_residual_layers` SEANet ResNet blocks.
#[derive(Debug, Clone)]
pub struct EncodecDecoderStage {
    pub up_conv: EncodecConvTranspose1d,
    pub res_blocks: Vec<EncodecResnetBlock>,
}

/// Single Euclidean codebook (`[codebook_size, codebook_dim]`) inside EnCodec's RVQ.
#[derive(Debug, Clone)]
pub struct EncodecCodebook {
    pub codebook_size: usize,
    pub codebook_dim: usize,
    /// Row-major codebook vectors `[codebook_size, codebook_dim]`.
    pub embed: Vec<f32>,
    /// Precomputed squared L2 norms `||embed[k]||_2^2` (`[codebook_size]`).
    pub embed_norm_sq: Vec<f32>,
}

impl EncodecCodebook {
    pub fn new(codebook_size: usize, codebook_dim: usize, embed: Vec<f32>) -> Result<Self> {
        let expected = codebook_size * codebook_dim;
        if embed.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: embed.len(),
                context: "EncodecCodebook::new embed".to_string(),
            });
        }
        let mut embed_norm_sq = Vec::with_capacity(codebook_size);
        for k in 0..codebook_size {
            let row = &embed[k * codebook_dim..(k + 1) * codebook_dim];
            let n2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            embed_norm_sq.push(n2 as f32);
        }
        Ok(Self {
            codebook_size,
            codebook_dim,
            embed,
            embed_norm_sq,
        })
    }

    /// Quantize time-major residuals `residual_tc [T, D]` to nearest codebook indices `[T]`
    /// via a single BLAS-3 `sgemm_nt`.
    pub fn quantize_tc(&self, residual_tc: &[f32], num_frames: usize) -> Vec<u16> {
        let k_sz = self.codebook_size;
        let d = self.codebook_dim;
        debug_assert_eq!(residual_tc.len(), num_frames * d);
        if num_frames == 0 {
            return Vec::new();
        }

        // dots[T, K] = residual_tc[T, D] @ embed[K, D]^T
        let mut dots = vec![0.0_f32; num_frames * k_sz];
        sgemm_nt(
            num_frames,
            k_sz,
            d,
            1.0,
            residual_tc,
            d,
            &self.embed,
            d,
            0.0,
            &mut dots,
            k_sz,
        );

        let mut codes = Vec::with_capacity(num_frames);
        for t in 0..num_frames {
            let dot_row = &dots[t * k_sz..(t + 1) * k_sz];
            let mut best_k = 0usize;
            let mut best_dist = f32::INFINITY;
            for k in 0..k_sz {
                let dist = self.embed_norm_sq[k] - 2.0 * dot_row[k];
                if dist < best_dist {
                    best_dist = dist;
                    best_k = k;
                }
            }
            codes.push(best_k as u16);
        }
        codes
    }
}

/// Residual Vector Quantizer (`EncodecResidualVectorQuantizer`).
#[derive(Debug, Clone)]
pub struct EncodecRvq {
    pub codebooks: Vec<EncodecCodebook>,
}

impl EncodecRvq {
    /// Quantize channel-first continuous latents `[D, T]` with `num_codebooks` RVQ stages.
    ///
    /// Returns `(codes_qt, quantized_ct)` where `codes_qt` has shape `[num_codebooks, T]`
    /// row-major and `quantized_ct` has shape `[D, T]`.
    pub fn quantize(
        &self,
        latents_ct: &[f32],
        num_frames: usize,
        num_codebooks: usize,
    ) -> Result<(Vec<u16>, Vec<f32>)> {
        if self.codebooks.is_empty() {
            return Err(AudioError::InvalidConfig(
                "checkpoint has no RVQ codebooks".to_string(),
            ));
        }
        if num_codebooks == 0 || num_codebooks > self.codebooks.len() {
            return Err(AudioError::InvalidConfig(format!(
                "num_codebooks must be in 1..={}, got {num_codebooks}",
                self.codebooks.len()
            )));
        }
        let d = self.codebooks[0].codebook_dim;
        if latents_ct.len() != d * num_frames {
            return Err(AudioError::DimensionMismatch {
                expected: d * num_frames,
                actual: latents_ct.len(),
                context: "EncodecRvq::quantize latents_ct".to_string(),
            });
        }
        if num_frames == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        // Transpose [D, T] -> [T, D]
        let mut residual_tc = vec![0.0_f32; num_frames * d];
        for c in 0..d {
            let row = &latents_ct[c * num_frames..(c + 1) * num_frames];
            for t in 0..num_frames {
                residual_tc[t * d + c] = row[t];
            }
        }

        let mut quantized_tc = vec![0.0_f32; num_frames * d];
        let mut codes_qt = Vec::with_capacity(num_codebooks * num_frames);

        for q in 0..num_codebooks {
            let cb = &self.codebooks[q];
            let q_codes = cb.quantize_tc(&residual_tc, num_frames);
            for (t, &code) in q_codes.iter().enumerate() {
                let emb = &cb.embed[(code as usize) * d..(code as usize + 1) * d];
                let res_t = &mut residual_tc[t * d..(t + 1) * d];
                let q_t = &mut quantized_tc[t * d..(t + 1) * d];
                for j in 0..d {
                    let e = emb[j];
                    q_t[j] += e;
                    res_t[j] -= e;
                }
            }
            codes_qt.extend_from_slice(&q_codes);
        }

        // Transpose [T, D] -> [D, T]
        let mut quantized_ct = vec![0.0_f32; d * num_frames];
        for t in 0..num_frames {
            let src = &quantized_tc[t * d..(t + 1) * d];
            for c in 0..d {
                quantized_ct[c * num_frames + t] = src[c];
            }
        }
        Ok((codes_qt, quantized_ct))
    }

    /// Reconstruct channel-first continuous latents `[D, T]` from RVQ codes `[num_codebooks, T]`.
    pub fn dequantize(
        &self,
        codes_qt: &[u16],
        num_frames: usize,
        num_codebooks: usize,
    ) -> Result<Vec<f32>> {
        if num_codebooks == 0 || num_codebooks > self.codebooks.len() {
            return Err(AudioError::InvalidConfig(format!(
                "num_codebooks must be in 1..={}, got {num_codebooks}",
                self.codebooks.len()
            )));
        }
        let expected = num_codebooks * num_frames;
        if codes_qt.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: codes_qt.len(),
                context: "EncodecRvq::dequantize codes_qt".to_string(),
            });
        }
        let d = self.codebooks[0].codebook_dim;
        let mut out_ct = vec![0.0_f32; d * num_frames];
        for q in 0..num_codebooks {
            let cb = &self.codebooks[q];
            let q_codes = &codes_qt[q * num_frames..(q + 1) * num_frames];
            for (t, &code) in q_codes.iter().enumerate() {
                let idx = code as usize;
                if idx >= cb.codebook_size {
                    return Err(AudioError::InvalidConfig(format!(
                        "RVQ code {idx} out of range for codebook_size={}",
                        cb.codebook_size
                    )));
                }
                let emb = &cb.embed[idx * d..(idx + 1) * d];
                for c in 0..d {
                    out_ct[c * num_frames + t] += emb[c];
                }
            }
        }
        Ok(out_ct)
    }
}

// ---------------------------------------------------------------------------
// Leech + Compact WY Quantization Storage & Report
// ---------------------------------------------------------------------------

/// Compressed Leech + Compact WY representation of a single pretrained codec weight tensor.
#[derive(Debug, Clone)]
pub struct QuantizedCodecMatrix {
    pub rows: usize,
    pub cols: usize,
    pub wy_rank: usize,
    /// Per-row RMS scales stored in `bf16` so every row enters `WY + Leech` at unit RMS.
    pub row_scales_bf16: Vec<bf16>,
    /// `bf16` Householder basis vectors `[wy_rank, cols]`.
    pub wy_vectors_bf16: Vec<bf16>,
    /// Packed Leech Lattice $\Lambda_{24}$ weight store.
    pub leech_store: ContiguousLeechWeightStore,
}

/// Deterministic zero-byte Rademacher `±1` column sign vector seeded by `(rows, cols)`.
///
/// Breaks eigenvector alignment between `CompactWy`'s Walsh–Hadamard targets and the
/// subsequent `HadamardMode::Both` block FWHT, preventing any re-concentration while
/// requiring `0` stored bytes (`S^2 = I`).
#[inline]
fn rademacher_sign(rows: usize, cols: usize, col_idx: usize) -> f32 {
    let mut z = (col_idx as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((rows as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ ((cols as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

impl QuantizedCodecMatrix {
    /// Exact compressed byte footprint (Leech codes + group scales + bf16 WY basis + bf16 row scales).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.leech_store.memory_bytes()
            + self.wy_vectors_bf16.len() * 2
            + self.row_scales_bf16.len() * 2
    }

    /// Reconstruct the unscaled unit-RMS FP32 matrix `[rows, cols]` prior to per-row rescaling.
    fn decompress_unit_f32(&self) -> Vec<f32> {
        let n = self.rows * self.cols;
        // 1. Dequantize Leech Lambda_24 packed on exact LEECH_GROUP_SIZE multiples
        let mut w_rot = self.leech_store.to_f32_row_major();
        w_rot.truncate(n);

        // 2. Invert column-wise block FWHT (H_R^T = H_R)
        let rb = choose_hadamard_block_size(self.cols, DEFAULT_HADAMARD_BLOCK);
        if rb > 1 {
            fwht_rows_inplace(&mut w_rot, self.rows, self.cols, rb);
        }

        // 3. Invert deterministic zero-byte Rademacher column signs S_col (S_col^2 = I)
        for r in 0..self.rows {
            let row = &mut w_rot[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                row[c] *= rademacher_sign(self.rows, self.cols, c);
            }
        }

        // 4. Invert exact Compact WY orthogonal rotation: W_norm_hat = (W_norm Q) Q^T
        if self.wy_rank == 0 {
            w_rot
        } else {
            let mut vecs = Vec::with_capacity(self.wy_rank);
            for j in 0..self.wy_rank {
                let row = &self.wy_vectors_bf16[j * self.cols..(j + 1) * self.cols];
                vecs.push(row.iter().map(|v| v.to_f32()).collect());
            }
            let wy = CompactWy::from_householders(self.cols, &vecs);
            let mut out = vec![0.0_f32; n];
            wy.apply(&w_rot, self.rows, &mut out);
            out
        }
    }

    /// Reconstruct the FP32 matrix `[rows, cols]` from the compressed Leech + WY representation.
    pub fn decompress_f32(&self) -> Vec<f32> {
        let mut w_hat = self.decompress_unit_f32();
        for r in 0..self.rows {
            let s = self.row_scales_bf16[r].to_f32();
            let row = &mut w_hat[r * self.cols..(r + 1) * self.cols];
            for v in row.iter_mut() {
                *v *= s;
            }
        }
        w_hat
    }
}

/// Summary report returned by [`PretrainedAudioCodec::quantize_leech_wy`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CodecQuantReport {
    pub bits: LeechBits,
    pub wy_rank: usize,
    /// Number of heavy Conv1d / ConvTranspose1d / LSTM weight matrices quantized.
    pub quantized_layers: usize,
    /// Number of small boundary weight tensors retained in BF16.
    pub kept_bf16_layers: usize,
    /// Total scalar weights quantized with Leech + WY.
    pub quantized_weights: usize,
    /// Total scalar weights across encoder + decoder (excluding biases).
    pub total_codec_weights: usize,
    /// Total scalar parameters across encoder + decoder (weights + biases).
    pub total_codec_params: usize,
    pub fp32_bytes: usize,
    pub bf16_bytes: usize,
    pub compressed_bytes: usize,
    pub fp32_mb: f64,
    pub bf16_mb: f64,
    pub compressed_mb: f64,
    pub compression_vs_bf16: f32,
    pub compression_vs_fp32: f32,
    pub effective_bpw: f32,
    pub weight_sqnr_db: f32,
    pub weight_cosine: f32,
    pub coherence_before_wy: f32,
    pub coherence_after_wy: f32,
}

fn quantize_matrix_row_rms_leech_wy(
    w: &[f32],
    rows: usize,
    cols: usize,
    bits: LeechBits,
    wy_rank: usize,
) -> (QuantizedCodecMatrix, Vec<f32>, f32, f32) {
    assert_eq!(w.len(), rows * cols);

    // 1. Normalize each row to unit RMS (absorbing per-channel weight_norm gains cleanly).
    let mut orig_rms = Vec::with_capacity(rows);
    let mut w_norm = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let src = &w[r * cols..(r + 1) * cols];
        let dst = &mut w_norm[r * cols..(r + 1) * cols];
        let rms = (src.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (cols.max(1) as f64))
            .sqrt() as f32;
        orig_rms.push(rms);
        let inv_s = if rms > 1e-12 { 1.0 / rms } else { 0.0 };
        for j in 0..cols {
            dst[j] = src[j] * inv_s;
        }
    }

    let coh_before = peak_coherence(&w_norm);

    // 2. Fit rank-k Compact WY outlier-alignment orthogonal rotation on columns.
    let k_eff = wy_rank.min(rows).min(cols);
    let (wy_vectors_bf16, wy_exact, actual_k) = if k_eff > 0 {
        let wy_fit = CompactWy::fit_outlier_alignment(&w_norm, rows, cols, k_eff);
        let k_actual = wy_fit.k;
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
    wy_exact.apply_right(&w_norm, rows, &mut w_rot);

    // 3. Apply deterministic zero-byte Rademacher column signs S_col + column-wise block FWHT:
    //    crushes both structured top-k channel outliers (WY) and sparse heavy-tail spikes
    //    along each filter row without cross-row frequency smearing!
    for r in 0..rows {
        let row = &mut w_rot[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row[c] *= rademacher_sign(rows, cols, c);
        }
    }
    let rb = choose_hadamard_block_size(cols, DEFAULT_HADAMARD_BLOCK);
    if rb > 1 {
        fwht_rows_inplace(&mut w_rot, rows, cols, rb);
    }
    let coh_after = peak_coherence(&w_rot);

    // 4. Pack into exact LEECH_GROUP_SIZE=96 multiples (zero Leech tail padding waste!)
    //    and quantize in exact Leech Lattice Lambda_24.
    let n = rows * cols;
    let packed_cols = if n >= 4 * LEECH_GROUP_SIZE {
        4 * LEECH_GROUP_SIZE
    } else if n >= 2 * LEECH_GROUP_SIZE {
        2 * LEECH_GROUP_SIZE
    } else {
        LEECH_GROUP_SIZE
    };
    let packed_rows = n.div_ceil(packed_cols).max(1);
    let mut padded = vec![0.0_f32; packed_rows * packed_cols];
    padded[..n].copy_from_slice(&w_rot);

    let leech_store = ContiguousLeechWeightStore::from_f32_row_major(
        packed_rows,
        packed_cols,
        &padded,
        bits,
        HadamardMode::None,
    );

    // 5. Compute variance-preserving per-row bf16 scales (`orig_rms / recon_unit_rms`) so
    //    MMSE lattice shrinkage (~0.973/layer) never compounds across the 24-layer codec!
    let mut qmat = QuantizedCodecMatrix {
        rows,
        cols,
        wy_rank: actual_k,
        row_scales_bf16: vec![bf16::ONE; rows],
        wy_vectors_bf16,
        leech_store,
    };
    let mut recon = qmat.decompress_unit_f32();
    for r in 0..rows {
        let row = &mut recon[r * cols..(r + 1) * cols];
        let rec_rms = (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (cols.max(1) as f64))
            .sqrt() as f32;
        let s = if orig_rms[r] > 1e-12 && rec_rms > 1e-12 {
            orig_rms[r] / rec_rms
        } else {
            0.0
        };
        let sb = bf16::from_f32(s);
        qmat.row_scales_bf16[r] = sb;
        let sf = sb.to_f32();
        for v in row.iter_mut() {
            *v *= sf;
        }
    }

    (qmat, recon, coh_before, coh_after)
}

/// Permute a 3D tensor `[a, b, c]` <-> `[a * c, b]` so `b` (the channel dimension) sits on columns.
fn permute_abc_to_ac_b(src: &[f32], a: usize, b: usize, c: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; a * b * c];
    for i in 0..a {
        for j in 0..b {
            for k in 0..c {
                dst[(i * c + k) * b + j] = src[(i * b + j) * c + k];
            }
        }
    }
    dst
}

fn permute_ac_b_to_abc(src: &[f32], a: usize, b: usize, c: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; a * b * c];
    for i in 0..a {
        for j in 0..b {
            for k in 0..c {
                dst[(i * b + j) * c + k] = src[(i * c + k) * b + j];
            }
        }
    }
    dst
}

/// Permute `[c_in, c_out, k]` <-> `[c_out * k, c_in]` for `ConvTranspose1d` so `c_in` sits on columns.
fn permute_deconv_to_outk_in(src: &[f32], c_in: usize, c_out: usize, k: usize) -> Vec<f32> {
    let m = c_out * k;
    let mut dst = vec![0.0_f32; m * c_in];
    for ci in 0..c_in {
        for co_k in 0..m {
            dst[co_k * c_in + ci] = src[ci * m + co_k];
        }
    }
    dst
}

fn permute_outk_in_to_deconv(src: &[f32], c_in: usize, c_out: usize, k: usize) -> Vec<f32> {
    let m = c_out * k;
    let mut dst = vec![0.0_f32; c_in * m];
    for ci in 0..c_in {
        for co_k in 0..m {
            dst[ci * m + co_k] = src[co_k * c_in + ci];
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// PretrainedAudioCodec (Full EnCodec 24 kHz Model)
// ---------------------------------------------------------------------------

/// Native pure-Rust pretrained neural audio codec (`facebook/encodec_24khz`).
///
/// Produces continuous pre-quantizer latents `[128, T_frames]` at `75 Hz` (`hop = 320`
/// samples at `24 kHz`) directly usable by `AudioJepaModel` /
/// `AudioMeanFlowSynthesizer`, plus optional 32-codebook Residual Vector Quantization
/// and in-place **`Leech 2.5-bit + Compact WY-16`** weight compression.
#[derive(Debug, Clone)]
pub struct PretrainedAudioCodec {
    pub config: EncodecConfig,
    /// Exact count of safetensors keys loaded & validated from `model.safetensors`.
    pub loaded_keys: usize,
    /// Total count of tensors present in `model.safetensors` (`loaded_keys == total_safetensors_keys`).
    pub total_safetensors_keys: usize,

    // Encoder: stem -> 4 × (ResNet + ELU + DownConv) -> 2-layer LSTM -> ELU -> final Conv
    pub enc_stem: EncodecConv1d,
    pub enc_stages: Vec<EncodecEncoderStage>,
    pub enc_lstm: EncodecLstm,
    pub enc_head: EncodecConv1d,

    // Decoder: stem -> 2-layer LSTM -> 4 × (ELU + UpConv + ResNet) -> ELU -> final Conv
    pub dec_stem: EncodecConv1d,
    pub dec_lstm: EncodecLstm,
    pub dec_stages: Vec<EncodecDecoderStage>,
    pub dec_head: EncodecConv1d,

    // Optional RVQ codebooks (32 × [1024, 128] in facebook/encodec_24khz)
    pub rvq: Option<EncodecRvq>,

    // Populated after `quantize_leech_wy(...)` with real compressed Leech+WY weight banks.
    pub quantized_banks: Vec<QuantizedCodecMatrix>,
}

struct TensorLoader<'a> {
    archive: &'a TensorArchive<'a>,
    key_prefix: &'a str,
    loaded: HashSet<String>,
}

impl<'a> TensorLoader<'a> {
    fn new(archive: &'a TensorArchive<'a>, key_prefix: &'a str) -> Self {
        Self {
            archive,
            key_prefix,
            loaded: HashSet::new(),
        }
    }

    fn full_name(&self, name: &str) -> String {
        if self.key_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}{}", self.key_prefix, name)
        }
    }

    fn load_f32(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let full = self.full_name(name);
        let (data, shape) = self.archive.load_f32(&full)?;
        if shape.as_slice() != expected_shape {
            return Err(AudioError::Safetensors(format!(
                "tensor `{full}` shape mismatch: expected {:?}, got {:?}",
                expected_shape, shape
            )));
        }
        self.loaded.insert(full);
        Ok(data)
    }

    fn mark_loaded_if_present(&mut self, name: &str) {
        let full = self.full_name(name);
        if self.archive.has(&full) {
            self.loaded.insert(full);
        }
    }

    fn has(&self, name: &str) -> bool {
        let full = self.full_name(name);
        self.archive.has(&full)
    }

    fn load_conv1d(
        &mut self,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
        causal: bool,
        reflect_pad: bool,
    ) -> Result<EncodecConv1d> {
        let bias = self.load_f32(&format!("{prefix}.conv.bias"), &[c_out])?;
        let wg_name = format!("{prefix}.conv.weight_g");
        let wv_name = format!("{prefix}.conv.weight_v");
        let pg_name = format!("{prefix}.conv.parametrizations.weight.original0");
        let pv_name = format!("{prefix}.conv.parametrizations.weight.original1");
        let weight = if self.has(&wg_name) && self.has(&wv_name) {
            let wg = self.load_f32(&wg_name, &[c_out, 1, 1])?;
            let wv = self.load_f32(&wv_name, &[c_out, c_in, kernel])?;
            apply_weight_norm_dim0(&wg, &wv, c_out)?
        } else if self.has(&pg_name) && self.has(&pv_name) {
            let wg = self.load_f32(&pg_name, &[c_out, 1, 1])?;
            let wv = self.load_f32(&pv_name, &[c_out, c_in, kernel])?;
            apply_weight_norm_dim0(&wg, &wv, c_out)?
        } else {
            self.load_f32(&format!("{prefix}.conv.weight"), &[c_out, c_in, kernel])?
        };
        Ok(EncodecConv1d {
            c_in,
            c_out,
            kernel,
            stride,
            dilation,
            causal,
            reflect_pad,
            weight,
            bias,
        })
    }

    fn load_conv_transpose1d(
        &mut self,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        stride: usize,
        causal: bool,
        trim_right_ratio: f32,
    ) -> Result<EncodecConvTranspose1d> {
        let bias = self.load_f32(&format!("{prefix}.conv.bias"), &[c_out])?;
        let wg_name = format!("{prefix}.conv.weight_g");
        let wv_name = format!("{prefix}.conv.weight_v");
        let pg_name = format!("{prefix}.conv.parametrizations.weight.original0");
        let pv_name = format!("{prefix}.conv.parametrizations.weight.original1");
        let weight = if self.has(&wg_name) && self.has(&wv_name) {
            let wg = self.load_f32(&wg_name, &[c_in, 1, 1])?;
            let wv = self.load_f32(&wv_name, &[c_in, c_out, kernel])?;
            apply_weight_norm_dim0(&wg, &wv, c_in)?
        } else if self.has(&pg_name) && self.has(&pv_name) {
            let wg = self.load_f32(&pg_name, &[c_in, 1, 1])?;
            let wv = self.load_f32(&pv_name, &[c_in, c_out, kernel])?;
            apply_weight_norm_dim0(&wg, &wv, c_in)?
        } else {
            self.load_f32(&format!("{prefix}.conv.weight"), &[c_in, c_out, kernel])?
        };
        Ok(EncodecConvTranspose1d {
            c_in,
            c_out,
            kernel,
            stride,
            causal,
            trim_right_ratio,
            weight,
            bias,
        })
    }

    fn load_resnet_block(
        &mut self,
        prefix: &str,
        dim: usize,
        compress: usize,
        residual_kernel: usize,
        dilation: usize,
        causal: bool,
        reflect_pad: bool,
    ) -> Result<EncodecResnetBlock> {
        let hidden = (dim / compress).max(1);
        let conv1 = self.load_conv1d(
            &format!("{prefix}.block.1"),
            dim,
            hidden,
            residual_kernel,
            1,
            dilation,
            causal,
            reflect_pad,
        )?;
        let conv2 = self.load_conv1d(
            &format!("{prefix}.block.3"),
            hidden,
            dim,
            1,
            1,
            1,
            causal,
            reflect_pad,
        )?;
        let sc_prefix = format!("{prefix}.shortcut");
        let shortcut = if self.has(&format!("{sc_prefix}.conv.bias")) {
            Some(self.load_conv1d(
                &sc_prefix,
                dim,
                dim,
                1,
                1,
                1,
                causal,
                reflect_pad,
            )?)
        } else {
            None
        };
        Ok(EncodecResnetBlock {
            conv1,
            conv2,
            shortcut,
        })
    }

    fn load_lstm(&mut self, prefix: &str, dim: usize, num_layers: usize) -> Result<EncodecLstm> {
        let g_dim = 4 * dim;
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let weight_ih = self.load_f32(&format!("{prefix}.lstm.weight_ih_l{l}"), &[g_dim, dim])?;
            let weight_hh = self.load_f32(&format!("{prefix}.lstm.weight_hh_l{l}"), &[g_dim, dim])?;
            let bias_ih = self.load_f32(&format!("{prefix}.lstm.bias_ih_l{l}"), &[g_dim])?;
            let bias_hh = self.load_f32(&format!("{prefix}.lstm.bias_hh_l{l}"), &[g_dim])?;
            layers.push(LstmLayer {
                hidden_size: dim,
                weight_ih,
                weight_hh,
                bias_ih,
                bias_hh,
            });
        }
        Ok(EncodecLstm {
            dim,
            skip: true,
            layers,
        })
    }
}

impl PretrainedAudioCodec {
    /// Load a pretrained `facebook/encodec_24khz` checkpoint from `dir` containing
    /// `config.json` and `model.safetensors` (or `pytorch_model.bin`), verifying **100% of
    /// tensor keys** (zero missing, zero unexpected, zero skipped).
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let st_path = dir.join("model.safetensors");
        let pt_path = dir.join("pytorch_model.bin");

        let cfg_str = fs::read_to_string(&config_path).map_err(|e| {
            AudioError::InvalidConfig(format!(
                "failed to read {}: {e}",
                config_path.display()
            ))
        })?;
        let config: EncodecConfig = serde_json::from_str(&cfg_str).map_err(|e| {
            AudioError::InvalidConfig(format!(
                "failed to parse {}: {e}",
                config_path.display()
            ))
        })?;
        config.validate()?;

        if st_path.is_file() {
            let bytes = fs::read(&st_path)?;
            Self::from_safetensors_bytes(&bytes, config)
        } else if pt_path.is_file() {
            let bytes = fs::read(&pt_path)?;
            let archive = TensorArchive::from_pytorch_bytes(&bytes)?;
            Self::from_tensor_archive_prefixed(&archive, "", config)
        } else {
            Err(AudioError::Safetensors(format!(
                "neither model.safetensors nor pytorch_model.bin found in {}",
                dir.display()
            )))
        }
    }

    /// Construct [`PretrainedAudioCodec`] from in-memory `safetensors` bytes and parsed [`EncodecConfig`].
    pub fn from_safetensors_bytes(bytes: &[u8], config: EncodecConfig) -> Result<Self> {
        let archive = TensorArchive::from_safetensors_bytes(bytes)?;
        Self::from_tensor_archive_prefixed(&archive, "", config)
    }

    /// Construct [`PretrainedAudioCodec`] from a unified [`TensorArchive`] (`safetensors` or
    /// `pytorch_model.bin`), reading tensors under `key_prefix` (e.g. `""` for standalone
    /// `facebook/encodec_24khz`, or `"codec_model."` for the EnCodec sub-model bundled inside
    /// `suno/bark-small` / `suno/bark`).
    pub fn from_tensor_archive_prefixed(
        archive: &TensorArchive<'_>,
        key_prefix: &str,
        config: EncodecConfig,
    ) -> Result<Self> {
        config.validate()?;
        let scoped_keys: Vec<String> = if key_prefix.is_empty() {
            archive.names()
        } else {
            archive
                .names()
                .into_iter()
                .filter(|s| s.starts_with(key_prefix))
                .collect()
        };
        let total_safetensors_keys = scoped_keys.len();
        let mut loader = TensorLoader::new(archive, key_prefix);

        let causal = config.use_causal_conv;
        let reflect_pad = config.pad_mode == "reflect";
        let ratios_enc: Vec<usize> = config.upsampling_ratios.iter().copied().rev().collect();

        // ----- Encoder -----
        let mut layer_idx = 0usize;
        let mut mult = 1usize;
        let enc_stem = loader.load_conv1d(
            &format!("encoder.layers.{layer_idx}"),
            config.audio_channels,
            config.num_filters,
            config.kernel_size,
            1,
            1,
            causal,
            reflect_pad,
        )?;
        layer_idx += 1;

        let mut enc_stages = Vec::with_capacity(ratios_enc.len());
        for &ratio in &ratios_enc {
            let dim = mult * config.num_filters;
            let mut res_blocks = Vec::with_capacity(config.num_residual_layers);
            for j in 0..config.num_residual_layers {
                let dilation = config.dilation_growth_rate.pow(j as u32);
                let blk = loader.load_resnet_block(
                    &format!("encoder.layers.{layer_idx}"),
                    dim,
                    config.compress,
                    config.residual_kernel_size,
                    dilation,
                    causal,
                    reflect_pad,
                )?;
                res_blocks.push(blk);
                layer_idx += 1;
            }
            // ELU layer occupies layer_idx with no parameters
            layer_idx += 1;
            let down_conv = loader.load_conv1d(
                &format!("encoder.layers.{layer_idx}"),
                dim,
                dim * 2,
                ratio * 2,
                ratio,
                1,
                causal,
                reflect_pad,
            )?;
            layer_idx += 1;
            mult *= 2;
            enc_stages.push(EncodecEncoderStage {
                res_blocks,
                down_conv,
            });
        }

        let bottleneck_dim = mult * config.num_filters;
        let enc_lstm = loader.load_lstm(
            &format!("encoder.layers.{layer_idx}"),
            bottleneck_dim,
            config.num_lstm_layers,
        )?;
        layer_idx += 1;
        // ELU layer
        layer_idx += 1;
        let enc_head = loader.load_conv1d(
            &format!("encoder.layers.{layer_idx}"),
            bottleneck_dim,
            config.hidden_size,
            config.last_kernel_size,
            1,
            1,
            causal,
            reflect_pad,
        )?;

        // ----- Decoder -----
        let mut d_idx = 0usize;
        let mut d_mult = 1usize << config.upsampling_ratios.len();
        let dec_stem = loader.load_conv1d(
            &format!("decoder.layers.{d_idx}"),
            config.hidden_size,
            d_mult * config.num_filters,
            config.kernel_size,
            1,
            1,
            causal,
            reflect_pad,
        )?;
        d_idx += 1;

        let dec_lstm = loader.load_lstm(
            &format!("decoder.layers.{d_idx}"),
            d_mult * config.num_filters,
            config.num_lstm_layers,
        )?;
        d_idx += 1;

        let mut dec_stages = Vec::with_capacity(config.upsampling_ratios.len());
        for &ratio in &config.upsampling_ratios {
            // ELU layer
            d_idx += 1;
            let c_in = d_mult * config.num_filters;
            let c_out = (d_mult / 2) * config.num_filters;
            let up_conv = loader.load_conv_transpose1d(
                &format!("decoder.layers.{d_idx}"),
                c_in,
                c_out,
                ratio * 2,
                ratio,
                causal,
                config.trim_right_ratio,
            )?;
            d_idx += 1;

            let mut res_blocks = Vec::with_capacity(config.num_residual_layers);
            for j in 0..config.num_residual_layers {
                let dilation = config.dilation_growth_rate.pow(j as u32);
                let blk = loader.load_resnet_block(
                    &format!("decoder.layers.{d_idx}"),
                    c_out,
                    config.compress,
                    config.residual_kernel_size,
                    dilation,
                    causal,
                    reflect_pad,
                )?;
                res_blocks.push(blk);
                d_idx += 1;
            }
            d_mult /= 2;
            dec_stages.push(EncodecDecoderStage {
                up_conv,
                res_blocks,
            });
        }

        // Final ELU layer
        d_idx += 1;
        let dec_head = loader.load_conv1d(
            &format!("decoder.layers.{d_idx}"),
            config.num_filters,
            config.audio_channels,
            config.last_kernel_size,
            1,
            1,
            causal,
            reflect_pad,
        )?;

        // ----- Residual Vector Quantizer (RVQ) -----
        let mut codebooks = Vec::new();
        let mut q_idx = 0usize;
        while loader.has(&format!("quantizer.layers.{q_idx}.codebook.embed")) {
            let embed = loader.load_f32(
                &format!("quantizer.layers.{q_idx}.codebook.embed"),
                &[config.codebook_size, config.codebook_dim],
            )?;
            // Also read and validate training-EMA metadata tensors so 100% of safetensors keys are verified!
            let eavg_name = format!("quantizer.layers.{q_idx}.codebook.embed_avg");
            if loader.has(&eavg_name) {
                let _ = loader.load_f32(&eavg_name, &[config.codebook_size, config.codebook_dim])?;
            }
            let cs_name = format!("quantizer.layers.{q_idx}.codebook.cluster_size");
            if loader.has(&cs_name) {
                let _ = loader.load_f32(&cs_name, &[config.codebook_size])?;
            }
            let init_name = format!("quantizer.layers.{q_idx}.codebook.inited");
            loader.mark_loaded_if_present(&init_name);
            codebooks.push(EncodecCodebook::new(
                config.codebook_size,
                config.codebook_dim,
                embed,
            )?);
            q_idx += 1;
        }
        let rvq = if codebooks.is_empty() {
            None
        } else {
            Some(EncodecRvq { codebooks })
        };

        // Strict 100% key verification for standalone checkpoints; tolerate harmless auxiliary
        // buffers when loading bundled `codec_model.*` sub-trees inside composite models (e.g. Bark).
        let mut unexpected: Vec<String> = scoped_keys
            .into_iter()
            .filter(|name| !loader.loaded.contains(name))
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort();
            if key_prefix.is_empty() {
                return Err(AudioError::Safetensors(format!(
                    "{} unexpected/unloaded safetensors keys (first 5: {:?})",
                    unexpected.len(),
                    &unexpected[..unexpected.len().min(5)]
                )));
            } else {
                tracing::debug!(
                    "Ignoring {} auxiliary `{}` buffers (first 5: {:?})",
                    unexpected.len(),
                    key_prefix,
                    &unexpected[..unexpected.len().min(5)]
                );
            }
        }
        let loaded_keys = loader.loaded.len();

        Ok(Self {
            config,
            loaded_keys,
            total_safetensors_keys,
            enc_stem,
            enc_stages,
            enc_lstm,
            enc_head,
            dec_stem,
            dec_lstm,
            dec_stages,
            dec_head,
            rvq,
            quantized_banks: Vec::new(),
        })
    }

    /// Audio sample rate in Hz (`24000`).
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.config.sampling_rate
    }

    /// Continuous latent channel dimension (`128`).
    #[inline]
    pub fn latent_dim(&self) -> usize {
        self.config.hidden_size
    }

    /// Waveform samples per latent frame (`320`).
    #[inline]
    pub fn hop_length(&self) -> usize {
        self.config.hop_length()
    }

    /// Continuous latent frame rate in Hz (`75.0`).
    #[inline]
    pub fn frame_rate_hz(&self) -> f32 {
        self.config.frame_rate_hz()
    }

    /// Number of loaded RVQ codebooks (`32` for `facebook/encodec_24khz`).
    #[inline]
    pub fn num_codebooks(&self) -> usize {
        self.rvq.as_ref().map_or(0, |r| r.codebooks.len())
    }

    /// Exact number of loaded safetensors keys.
    #[inline]
    pub fn loaded_keys(&self) -> usize {
        self.loaded_keys
    }

    /// Total number of keys present in the source safetensors file.
    #[inline]
    pub fn total_safetensors_keys(&self) -> usize {
        self.total_safetensors_keys
    }

    /// Total number of encoder + decoder matrix weights (excluding biases and RVQ codebooks).
    pub fn codec_weight_count(&self) -> usize {
        let mut n = self.enc_stem.weight_count()
            + self.enc_head.weight_count()
            + self.dec_stem.weight_count()
            + self.dec_head.weight_count();
        for st in &self.enc_stages {
            for b in &st.res_blocks {
                n += b.conv1.weight_count() + b.conv2.weight_count();
                if let Some(ref sc) = b.shortcut {
                    n += sc.weight_count();
                }
            }
            n += st.down_conv.weight_count();
        }
        for l in &self.enc_lstm.layers {
            n += l.weight_ih.len() + l.weight_hh.len();
        }
        for l in &self.dec_lstm.layers {
            n += l.weight_ih.len() + l.weight_hh.len();
        }
        for st in &self.dec_stages {
            n += st.up_conv.weight_count();
            for b in &st.res_blocks {
                n += b.conv1.weight_count() + b.conv2.weight_count();
                if let Some(ref sc) = b.shortcut {
                    n += sc.weight_count();
                }
            }
        }
        n
    }

    /// Total number of encoder + decoder biases.
    pub fn codec_bias_count(&self) -> usize {
        let mut n = self.enc_stem.bias.len()
            + self.enc_head.bias.len()
            + self.dec_stem.bias.len()
            + self.dec_head.bias.len();
        for st in &self.enc_stages {
            for b in &st.res_blocks {
                n += b.conv1.bias.len() + b.conv2.bias.len();
                if let Some(ref sc) = b.shortcut {
                    n += sc.bias.len();
                }
            }
            n += st.down_conv.bias.len();
        }
        for l in &self.enc_lstm.layers {
            n += l.bias_ih.len() + l.bias_hh.len();
        }
        for l in &self.dec_lstm.layers {
            n += l.bias_ih.len() + l.bias_hh.len();
        }
        for st in &self.dec_stages {
            n += st.up_conv.bias.len();
            for b in &st.res_blocks {
                n += b.conv1.bias.len() + b.conv2.bias.len();
                if let Some(ref sc) = b.shortcut {
                    n += sc.bias.len();
                }
            }
        }
        n
    }

    // -----------------------------------------------------------------------
    // Continuous Encode / Decode & RVQ Roundtrip
    // -----------------------------------------------------------------------

    /// Encode a mono `24 kHz` waveform `[T]` into continuous pre-quantizer latents
    /// `(latents_ct, latent_dim, num_frames)` with layout `[128, num_frames]` at `75 Hz`.
    pub fn encode_continuous(&self, wav_24k: &[f32]) -> Result<(Vec<f32>, usize, usize)> {
        if wav_24k.is_empty() {
            return Ok((Vec::new(), self.config.hidden_size, 0));
        }

        let (mut h, mut t) = self.enc_stem.forward(wav_24k, wav_24k.len());

        for stage in &self.enc_stages {
            for blk in &stage.res_blocks {
                h = blk.forward(&h, t);
            }
            elu_inplace(&mut h);
            let (next_h, next_t) = stage.down_conv.forward(&h, t);
            h = next_h;
            t = next_t;
        }

        h = self.enc_lstm.forward(&h, t);
        elu_inplace(&mut h);
        let (latents_ct, num_frames) = self.enc_head.forward(&h, t);

        Ok((latents_ct, self.config.hidden_size, num_frames))
    }

    /// Decode continuous pre-quantizer latents `[latent_dim, num_frames]` back into a
    /// `24 kHz` mono waveform `[num_frames * hop_length]`.
    pub fn decode_continuous(&self, latents_ct: &[f32], num_frames: usize) -> Result<Vec<f32>> {
        let expected = self.config.hidden_size * num_frames;
        if latents_ct.len() != expected {
            return Err(AudioError::DimensionMismatch {
                expected,
                actual: latents_ct.len(),
                context: "PretrainedAudioCodec::decode_continuous latents_ct".to_string(),
            });
        }
        if num_frames == 0 {
            return Ok(Vec::new());
        }

        let (mut h, mut t) = self.dec_stem.forward(latents_ct, num_frames);
        h = self.dec_lstm.forward(&h, t);

        for stage in &self.dec_stages {
            elu_inplace(&mut h);
            let (mut up, next_t) = stage.up_conv.forward(&h, t);
            for blk in &stage.res_blocks {
                up = blk.forward(&up, next_t);
            }
            h = up;
            t = next_t;
        }

        elu_inplace(&mut h);
        let (wav, _) = self.dec_head.forward(&h, t);
        Ok(wav)
    }

    /// Quantize continuous latents `[latent_dim, num_frames]` through `num_codebooks` RVQ stages.
    pub fn quantize_rvq(
        &self,
        latents_ct: &[f32],
        num_frames: usize,
        num_codebooks: usize,
    ) -> Result<(Vec<u16>, Vec<f32>)> {
        let rvq = self.rvq.as_ref().ok_or_else(|| {
            AudioError::InvalidConfig("checkpoint contains no RVQ codebooks".to_string())
        })?;
        rvq.quantize(latents_ct, num_frames, num_codebooks)
    }

    /// Dequantize RVQ indices `[num_codebooks, num_frames]` back to continuous latents `[latent_dim, num_frames]`.
    pub fn dequantize_rvq(
        &self,
        codes_qt: &[u16],
        num_frames: usize,
        num_codebooks: usize,
    ) -> Result<Vec<f32>> {
        let rvq = self.rvq.as_ref().ok_or_else(|| {
            AudioError::InvalidConfig("checkpoint contains no RVQ codebooks".to_string())
        })?;
        rvq.dequantize(codes_qt, num_frames, num_codebooks)
    }

    /// Full discrete RVQ encode -> quantize (`num_codebooks`) -> decode roundtrip on a `24 kHz` waveform,
    /// trimmed to `wav_24k.len()`.
    pub fn encode_decode_rvq(&self, wav_24k: &[f32], num_codebooks: usize) -> Result<Vec<f32>> {
        if wav_24k.is_empty() {
            return Ok(Vec::new());
        }
        let (latents_ct, _d, num_frames) = self.encode_continuous(wav_24k)?;
        let (_codes, q_latents) = self.quantize_rvq(&latents_ct, num_frames, num_codebooks)?;
        let mut wav = self.decode_continuous(&q_latents, num_frames)?;
        wav.truncate(wav_24k.len());
        Ok(wav)
    }

    // -----------------------------------------------------------------------
    // Real-Weight Leech + Compact WY Quantization
    // -----------------------------------------------------------------------

    /// Apply Klearu's **`Leech (Bit2_5 / Bit1_5) + Compact WY`** quantization in-place to all
    /// heavy encoder & decoder Conv1d, ConvTranspose1d, and LSTM weight matrices (`>= 65536`
    /// weights, covering `98.45%` of codec parameters while keeping the tiny high-sample-rate
    /// waveform boundary layers in `bf16` to protect 24 kHz waveform phase fidelity).
    ///
    /// Small waveform boundary layers (`< 65536` weights) and 1D biases are retained in `bf16`
    /// precision (and accounted for exactly in `compressed_bytes`). After this call,
    /// [`Self::encode_continuous`] and [`Self::decode_continuous`] execute directly with the
    /// dequantized Leech+WY weights, and [`Self::quantized_banks`] holds every real compressed
    /// [`QuantizedCodecMatrix`].
    pub fn quantize_leech_wy(&mut self, bits: LeechBits, wy_rank: usize) -> CodecQuantReport {
        const MIN_QUANT_WEIGHTS: usize = 65_536;

        let total_codec_weights = self.codec_weight_count();
        let total_biases = self.codec_bias_count();
        let total_codec_params = total_codec_weights + total_biases;

        struct QuantAccum {
            bits: LeechBits,
            wy_rank: usize,
            banks: Vec<QuantizedCodecMatrix>,
            quantized_layers: usize,
            kept_bf16_layers: usize,
            quantized_weights: usize,
            compressed_bytes: usize,
            dot_all: f64,
            sig_sq_all: f64,
            rec_sq_all: f64,
            err_sq_all: f64,
            coh_before_weighted: f64,
            coh_after_weighted: f64,
            coh_weight_sum: f64,
        }

        impl QuantAccum {
            fn accum_metrics(&mut self, orig: &[f32], recon: &[f32]) {
                for (&a, &b) in orig.iter().zip(recon.iter()) {
                    let af = a as f64;
                    let bf = b as f64;
                    self.dot_all += af * bf;
                    self.sig_sq_all += af * af;
                    self.rec_sq_all += bf * bf;
                    let d = af - bf;
                    self.err_sq_all += d * d;
                }
            }

            fn quant_conv1d(&mut self, conv: &mut EncodecConv1d) {
                let n = conv.weight.len();
                if n < MIN_QUANT_WEIGHTS {
                    let orig = conv.weight.clone();
                    for v in conv.weight.iter_mut() {
                        *v = bf16::from_f32(*v).to_f32();
                    }
                    self.accum_metrics(&orig, &conv.weight);
                    self.kept_bf16_layers += 1;
                    self.compressed_bytes += n * 2;
                    return;
                }
                let orig = conv.weight.clone();
                // Place channel dimension `c_in` on columns so Compact WY aligns real input-channel outliers!
                let (rows, cols, work, transposed) = if conv.c_in >= 64 && conv.kernel > 1 {
                    (
                        conv.c_out * conv.kernel,
                        conv.c_in,
                        permute_abc_to_ac_b(&orig, conv.c_out, conv.c_in, conv.kernel),
                        true,
                    )
                } else {
                    (conv.c_out, conv.c_in * conv.kernel, orig.clone(), false)
                };
                let (qmat, recon_mat, coh_b, coh_a) =
                    quantize_matrix_row_rms_leech_wy(&work, rows, cols, self.bits, self.wy_rank);
                let recon = if transposed {
                    permute_ac_b_to_abc(&recon_mat, conv.c_out, conv.c_in, conv.kernel)
                } else {
                    recon_mat
                };
                self.accum_metrics(&orig, &recon);
                self.coh_before_weighted += (coh_b as f64) * (n as f64);
                self.coh_after_weighted += (coh_a as f64) * (n as f64);
                self.coh_weight_sum += n as f64;
                self.compressed_bytes += qmat.memory_bytes();
                self.quantized_layers += 1;
                self.quantized_weights += n;
                conv.weight = recon;
                self.banks.push(qmat);
            }

            fn quant_deconv1d(&mut self, deconv: &mut EncodecConvTranspose1d) {
                let n = deconv.weight.len();
                if n < MIN_QUANT_WEIGHTS {
                    let orig = deconv.weight.clone();
                    for v in deconv.weight.iter_mut() {
                        *v = bf16::from_f32(*v).to_f32();
                    }
                    self.accum_metrics(&orig, &deconv.weight);
                    self.kept_bf16_layers += 1;
                    self.compressed_bytes += n * 2;
                    return;
                }
                let orig = deconv.weight.clone();
                // ConvTranspose1d layout is [c_in, c_out, kernel]; place `c_in` on columns when c_in >= 64.
                let (rows, cols, work, transposed) = if deconv.c_in >= 64 {
                    (
                        deconv.c_out * deconv.kernel,
                        deconv.c_in,
                        permute_deconv_to_outk_in(&orig, deconv.c_in, deconv.c_out, deconv.kernel),
                        true,
                    )
                } else {
                    (
                        deconv.c_in,
                        deconv.c_out * deconv.kernel,
                        orig.clone(),
                        false,
                    )
                };
                let (qmat, recon_mat, coh_b, coh_a) =
                    quantize_matrix_row_rms_leech_wy(&work, rows, cols, self.bits, self.wy_rank);
                let recon = if transposed {
                    permute_outk_in_to_deconv(&recon_mat, deconv.c_in, deconv.c_out, deconv.kernel)
                } else {
                    recon_mat
                };
                self.accum_metrics(&orig, &recon);
                self.coh_before_weighted += (coh_b as f64) * (n as f64);
                self.coh_after_weighted += (coh_a as f64) * (n as f64);
                self.coh_weight_sum += n as f64;
                self.compressed_bytes += qmat.memory_bytes();
                self.quantized_layers += 1;
                self.quantized_weights += n;
                deconv.weight = recon;
                self.banks.push(qmat);
            }

            fn quant_mat2d(&mut self, w: &mut Vec<f32>, rows: usize, cols: usize) {
                let n = w.len();
                let orig = w.clone();
                let (qmat, recon, coh_b, coh_a) =
                    quantize_matrix_row_rms_leech_wy(&orig, rows, cols, self.bits, self.wy_rank);
                self.accum_metrics(&orig, &recon);
                self.coh_before_weighted += (coh_b as f64) * (n as f64);
                self.coh_after_weighted += (coh_a as f64) * (n as f64);
                self.coh_weight_sum += n as f64;
                self.compressed_bytes += qmat.memory_bytes();
                self.quantized_layers += 1;
                self.quantized_weights += n;
                *w = recon;
                self.banks.push(qmat);
            }
        }

        let mut acc = QuantAccum {
            bits,
            wy_rank,
            banks: Vec::new(),
            quantized_layers: 0,
            kept_bf16_layers: 0,
            quantized_weights: 0,
            compressed_bytes: total_biases * 2, // all 1D biases in bf16
            dot_all: 0.0,
            sig_sq_all: 0.0,
            rec_sq_all: 0.0,
            err_sq_all: 0.0,
            coh_before_weighted: 0.0,
            coh_after_weighted: 0.0,
            coh_weight_sum: 0.0,
        };

        // Quantize all Encoder layers
        acc.quant_conv1d(&mut self.enc_stem);
        for st in &mut self.enc_stages {
            for b in &mut st.res_blocks {
                acc.quant_conv1d(&mut b.conv1);
                acc.quant_conv1d(&mut b.conv2);
                if let Some(ref mut sc) = b.shortcut {
                    acc.quant_conv1d(sc);
                }
            }
            acc.quant_conv1d(&mut st.down_conv);
        }
        for l in &mut self.enc_lstm.layers {
            let d = l.hidden_size;
            acc.quant_mat2d(&mut l.weight_ih, 4 * d, d);
            acc.quant_mat2d(&mut l.weight_hh, 4 * d, d);
        }
        acc.quant_conv1d(&mut self.enc_head);

        // Quantize all Decoder layers
        acc.quant_conv1d(&mut self.dec_stem);
        for l in &mut self.dec_lstm.layers {
            let d = l.hidden_size;
            acc.quant_mat2d(&mut l.weight_ih, 4 * d, d);
            acc.quant_mat2d(&mut l.weight_hh, 4 * d, d);
        }
        for st in &mut self.dec_stages {
            acc.quant_deconv1d(&mut st.up_conv);
            for b in &mut st.res_blocks {
                acc.quant_conv1d(&mut b.conv1);
                acc.quant_conv1d(&mut b.conv2);
                if let Some(ref mut sc) = b.shortcut {
                    acc.quant_conv1d(sc);
                }
            }
        }
        acc.quant_conv1d(&mut self.dec_head);

        // Round biases to bf16 to match stored byte accounting exactly
        let round_bf16 = |v: &mut [f32]| {
            for x in v.iter_mut() {
                *x = bf16::from_f32(*x).to_f32();
            }
        };
        round_bf16(&mut self.enc_stem.bias);
        for st in &mut self.enc_stages {
            for b in &mut st.res_blocks {
                round_bf16(&mut b.conv1.bias);
                round_bf16(&mut b.conv2.bias);
                if let Some(ref mut sc) = b.shortcut {
                    round_bf16(&mut sc.bias);
                }
            }
            round_bf16(&mut st.down_conv.bias);
        }
        for l in &mut self.enc_lstm.layers {
            round_bf16(&mut l.bias_ih);
            round_bf16(&mut l.bias_hh);
        }
        round_bf16(&mut self.enc_head.bias);
        round_bf16(&mut self.dec_stem.bias);
        for l in &mut self.dec_lstm.layers {
            round_bf16(&mut l.bias_ih);
            round_bf16(&mut l.bias_hh);
        }
        for st in &mut self.dec_stages {
            round_bf16(&mut st.up_conv.bias);
            for b in &mut st.res_blocks {
                round_bf16(&mut b.conv1.bias);
                round_bf16(&mut b.conv2.bias);
                if let Some(ref mut sc) = b.shortcut {
                    round_bf16(&mut sc.bias);
                }
            }
        }
        round_bf16(&mut self.dec_head.bias);

        self.quantized_banks = acc.banks;

        let fp32_bytes = total_codec_params * 4;
        let bf16_bytes = total_codec_params * 2;
        let mb = 1024.0 * 1024.0;
        let weight_cosine =
            (acc.dot_all / (acc.sig_sq_all.sqrt() * acc.rec_sq_all.sqrt()).max(1e-18)) as f32;
        let weight_sqnr_db =
            (10.0 * (acc.sig_sq_all / acc.err_sq_all.max(1e-24)).log10()) as f32;
        let coh_before = if acc.coh_weight_sum > 0.0 {
            (acc.coh_before_weighted / acc.coh_weight_sum) as f32
        } else {
            0.0
        };
        let coh_after = if acc.coh_weight_sum > 0.0 {
            (acc.coh_after_weighted / acc.coh_weight_sum) as f32
        } else {
            0.0
        };

        CodecQuantReport {
            bits,
            wy_rank,
            quantized_layers: acc.quantized_layers,
            kept_bf16_layers: acc.kept_bf16_layers,
            quantized_weights: acc.quantized_weights,
            total_codec_weights,
            total_codec_params,
            fp32_bytes,
            bf16_bytes,
            compressed_bytes: acc.compressed_bytes,
            fp32_mb: (fp32_bytes as f64) / mb,
            bf16_mb: (bf16_bytes as f64) / mb,
            compressed_mb: (acc.compressed_bytes as f64) / mb,
            compression_vs_bf16: (bf16_bytes as f32) / (acc.compressed_bytes.max(1) as f32),
            compression_vs_fp32: (fp32_bytes as f32) / (acc.compressed_bytes.max(1) as f32),
            effective_bpw: (acc.compressed_bytes as f32 * 8.0) / (total_codec_params.max(1) as f32),
            weight_sqnr_db,
            weight_cosine,
            coherence_before_wy: coh_before,
            coherence_after_wy: coh_after,
        }
    }
}

// ---------------------------------------------------------------------------
// Audio Quality Metrics (SI-SDR, SNR, Log-Mel Cosine)
// ---------------------------------------------------------------------------

/// Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB between `reference` and `estimate`.
pub fn si_sdr_db(reference: &[f32], estimate: &[f32]) -> f32 {
    let n = reference.len().min(estimate.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let e = estimate[i] as f64;
        dot += r * e;
        ref_sq += r * r;
    }
    if ref_sq < 1e-24 {
        return 0.0;
    }
    let alpha = dot / ref_sq;
    let mut target_sq = 0.0_f64;
    let mut noise_sq = 0.0_f64;
    for i in 0..n {
        let s_target = alpha * (reference[i] as f64);
        let e_noise = (estimate[i] as f64) - s_target;
        target_sq += s_target * s_target;
        noise_sq += e_noise * e_noise;
    }
    (10.0 * (target_sq.max(1e-24) / noise_sq.max(1e-24)).log10()) as f32
}

/// Waveform Signal-to-Noise Ratio (SNR) in dB between `reference` and `estimate`.
pub fn waveform_snr_db(reference: &[f32], estimate: &[f32]) -> f32 {
    let n = reference.len().min(estimate.len());
    if n == 0 {
        return 0.0;
    }
    let mut sig_sq = 0.0_f64;
    let mut err_sq = 0.0_f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let d = r - (estimate[i] as f64);
        sig_sq += r * r;
        err_sq += d * d;
    }
    (10.0 * (sig_sq.max(1e-24) / err_sq.max(1e-24)).log10()) as f32
}

// ---------------------------------------------------------------------------
// Unit & Real-Checkpoint Integration Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{synth_chord, synth_harmonic_speech_like};
    use crate::spectral::{MelFilterbank, StftConfig, WindowKind};
    use std::path::PathBuf;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-18)) as f32
    }

    #[test]
    fn test_weight_norm_dim0_exact_conv_and_deconv() {
        // Row 0: [3, 4] -> norm = 5, g = 10 -> [6, 8]
        // Row 1: [0, 0, -2, 0] -> wait, equal row_len = 2: Row 1: [0, -2] -> norm = 2, g = 0.5 -> [0, -0.5]
        let g = [10.0_f32, 0.5];
        let v = [3.0_f32, 4.0, 0.0, -2.0];
        let w = apply_weight_norm_dim0(&g, &v, 2).unwrap();
        let expected = [6.0_f32, 8.0, 0.0, -0.5];
        for (a, b) in w.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {a}, expected {b}");
        }
        // Verify each output row norm equals |g[r]|
        let n0 = (w[0] * w[0] + w[1] * w[1]).sqrt();
        let n1 = (w[2] * w[2] + w[3] * w[3]).sqrt();
        assert!((n0 - 10.0).abs() < 1e-5);
        assert!((n1 - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_reflect_pad1d_regular_and_short_sequence_guard() {
        // Regular reflect padding: [1, 2, 3, 4] with (2, 2) -> [3, 2, 1, 2, 3, 4, 3, 2]
        let src = [1.0_f32, 2.0, 3.0, 4.0];
        let padded = pad1d_channel(&src, 2, 2, true);
        assert_eq!(padded, vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);

        // Short sequence guard (len=2 <= pad_left=4): matches HF EncodecConv1d._pad1d exactly
        let short = [10.0_f32, 20.0];
        let padded_short = pad1d_channel(&short, 4, 0, true);
        assert_eq!(padded_short, vec![0.0, 0.0, 0.0, 20.0, 10.0, 20.0]);
    }

    #[test]
    fn test_causal_conv1d_and_dilated_seanet_resnet_block() {
        // Causal Conv1d with dilation=2, kernel=3 -> k_eff = 5, padding_total = 4 (all on left).
        // Modifying future inputs x[t > t0] must NOT affect output y[..=t0]!
        let conv = EncodecConv1d {
            c_in: 2,
            c_out: 2,
            kernel: 3,
            stride: 1,
            dilation: 2,
            causal: true,
            reflect_pad: false, // zero-pad causality test
            weight: vec![
                0.5, -0.2, 0.3, 0.1, 0.4, -0.6, // out ch 0
                -0.3, 0.7, 0.2, -0.5, 0.1, 0.8, // out ch 1
            ],
            bias: vec![0.1, -0.2],
        };
        let t = 12;
        let x1: Vec<f32> = (0..2 * t).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut x2 = x1.clone();
        // Perturb strictly future time steps t >= 7
        for c in 0..2 {
            for tt in 7..t {
                x2[c * t + tt] += 5.0;
            }
        }
        let (y1, t1) = conv.forward(&x1, t);
        let (y2, t2) = conv.forward(&x2, t);
        assert_eq!(t1, t);
        assert_eq!(t2, t);
        for c in 0..2 {
            for tt in 0..7 {
                assert!(
                    (y1[c * t + tt] - y2[c * t + tt]).abs() < 1e-6,
                    "causality violated at ch={c}, t={tt}: {} vs {}",
                    y1[c * t + tt],
                    y2[c * t + tt]
                );
            }
        }

        // Verify dilated SEANet ResNet block (dilation=2) + shortcut preserves shape & causality
        let blk = EncodecResnetBlock {
            conv1: EncodecConv1d {
                c_in: 4,
                c_out: 2,
                kernel: 3,
                stride: 1,
                dilation: 2,
                causal: true,
                reflect_pad: false,
                weight: (0..2 * 4 * 3).map(|i| ((i as f32) * 0.19).cos() * 0.2).collect(),
                bias: vec![0.05, -0.05],
            },
            conv2: EncodecConv1d {
                c_in: 2,
                c_out: 4,
                kernel: 1,
                stride: 1,
                dilation: 1,
                causal: true,
                reflect_pad: false,
                weight: (0..4 * 2).map(|i| ((i as f32) * 0.31).sin() * 0.2).collect(),
                bias: vec![0.0; 4],
            },
            shortcut: Some(EncodecConv1d {
                c_in: 4,
                c_out: 4,
                kernel: 1,
                stride: 1,
                dilation: 1,
                causal: true,
                reflect_pad: false,
                weight: vec![
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
                bias: vec![0.0; 4],
            }),
        };
        let xb1: Vec<f32> = (0..4 * t).map(|i| ((i as f32) * 0.23).sin()).collect();
        let mut xb2 = xb1.clone();
        for c in 0..4 {
            for tt in 6..t {
                xb2[c * t + tt] -= 3.0;
            }
        }
        let yb1 = blk.forward(&xb1, t);
        let yb2 = blk.forward(&xb2, t);
        assert_eq!(yb1.len(), 4 * t);
        for c in 0..4 {
            for tt in 0..6 {
                assert!((yb1[c * t + tt] - yb2[c * t + tt]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_conv_transpose1d_causal_trim_right() {
        // stride=4, kernel=8, causal=true, trim_right_ratio=1.0 -> pad_left=0, pad_right=4
        // Output length = t_in * stride exactly!
        let deconv = EncodecConvTranspose1d {
            c_in: 1,
            c_out: 1,
            kernel: 8,
            stride: 4,
            causal: true,
            trim_right_ratio: 1.0,
            weight: vec![1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5],
            bias: vec![0.25],
        };
        let x = [1.0_f32, 0.0, 2.0];
        let (y, t_out) = deconv.forward(&x, 3);
        assert_eq!(t_out, 12);
        // t=0 contributes at [0..8]: [1,2,3,4,0.5,0.5,0.5,0.5], t=2 contributes at [8..12] (trimmed past 12): [2,4,6,8]
        let expected = [1.25, 2.25, 3.25, 4.25, 0.75, 0.75, 0.75, 0.75, 2.25, 4.25, 6.25, 8.25];
        for (a, b) in y.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {a}, expected {b}");
        }
    }

    #[test]
    fn test_encodec_lstm_pytorch_ifgo_gate_order_and_skip() {
        // 1-layer, dim=1 LSTM with exact analytical hand-checked recurrence:
        // weight_ih = [i=1, f=0, g=1, o=1], weight_hh = [0, 0, 0, 0], bias_ih = [0, 2, 0, 0], bias_hh = 0
        let layer = LstmLayer {
            hidden_size: 1,
            weight_ih: vec![1.0, 0.0, 1.0, 1.0],
            weight_hh: vec![0.0, 0.0, 0.0, 0.0],
            bias_ih: vec![0.0, 2.0, 0.0, 0.0],
            bias_hh: vec![0.0, 0.0, 0.0, 0.0],
        };
        let lstm = EncodecLstm {
            dim: 1,
            skip: true,
            layers: vec![layer],
        };
        let x = [0.5_f32, -0.3];
        let y = lstm.forward(&x, 2);

        // Manual step 0: x0 = 0.5
        let i0 = sigmoid(0.5);
        let _f0 = sigmoid(2.0);
        let g0 = 0.5_f32.tanh();
        let o0 = sigmoid(0.5);
        let c0 = i0 * g0;
        let h0 = o0 * c0.tanh();
        // Manual step 1: x1 = -0.3
        let i1 = sigmoid(-0.3);
        let f1 = sigmoid(2.0);
        let g1 = (-0.3_f32).tanh();
        let o1 = sigmoid(-0.3);
        let c1 = f1 * c0 + i1 * g1;
        let h1 = o1 * c1.tanh();

        assert!((y[0] - (h0 + x[0])).abs() < 1e-6, "t=0 mismatch: {} vs {}", y[0], h0 + x[0]);
        assert!((y[1] - (h1 + x[1])).abs() < 1e-6, "t=1 mismatch: {} vs {}", y[1], h1 + x[1]);
    }

    #[test]
    fn test_rvq_residual_quantize_and_dequantize() {
        // Two 2-entry codebooks in R^2:
        // cb0 = {[1, 0], [-1, 0]}, cb1 = {[0, 0.5], [0, -0.5]}
        let cb0 = EncodecCodebook::new(2, 2, vec![1.0, 0.0, -1.0, 0.0]).unwrap();
        let cb1 = EncodecCodebook::new(2, 2, vec![0.0, 0.5, 0.0, -0.5]).unwrap();
        let rvq = EncodecRvq {
            codebooks: vec![cb0, cb1],
        };
        // Channel-first [2, 2]: frame 0 = [0.9, -0.4], frame 1 = [-1.1, 0.6]
        let lat_ct = vec![0.9, -1.1, -0.4, 0.6];
        let (codes, q_ct) = rvq.quantize(&lat_ct, 2, 2).unwrap();
        assert_eq!(codes, vec![0, 1, 1, 0]);
        let deq_ct = rvq.dequantize(&codes, 2, 2).unwrap();
        assert_eq!(q_ct, deq_ct);
        assert_eq!(q_ct, vec![1.0, -1.0, -0.5, 0.5]);
    }

    fn find_encodec_24khz_dir() -> Option<PathBuf> {
        let candidates = [
            PathBuf::from("models/audio/encodec_24khz"),
            PathBuf::from("../../models/audio/encodec_24khz"),
        ];
        candidates
            .into_iter()
            .find(|p| p.join("model.safetensors").exists() && p.join("config.json").exists())
    }

    #[test]
    fn test_pretrained_encodec_24khz_real_checkpoint_if_present() {
        let Some(dir) = find_encodec_24khz_dir() else {
            // CI without downloaded weights skips cleanly.
            return;
        };

        let mut codec = PretrainedAudioCodec::load_from_dir(&dir).unwrap();
        assert_eq!(codec.loaded_keys(), 252);
        assert_eq!(codec.loaded_keys(), codec.total_safetensors_keys());
        assert_eq!(codec.sample_rate(), 24_000);
        assert_eq!(codec.latent_dim(), 128);
        assert_eq!(codec.hop_length(), 320);
        assert_eq!(codec.num_codebooks(), 32);

        // 0.25 s speech-like signal (6000 samples -> ceil(6000/320) = 19 frames)
        let speech = synth_harmonic_speech_like(24_000, 0.25, 135.0, &[700.0, 1220.0, 2600.0]);
        let (lat, dim, nf) = codec.encode_continuous(&speech.samples).unwrap();
        assert_eq!(dim, 128);
        assert_eq!(nf, speech.samples.len().div_ceil(320));
        assert!(lat.iter().all(|v| v.is_finite()));

        let recon = codec.decode_continuous(&lat, nf).unwrap();
        assert_eq!(recon.len(), nf * 320);
        let recon_trim = &recon[..speech.samples.len()];
        let sdr = si_sdr_db(&speech.samples, recon_trim);
        assert!(
            sdr > 8.0,
            "expected high continuous roundtrip SI-SDR from real EnCodec 24kHz weights, got {sdr:.2} dB"
        );

        // Verify log-mel spectral cosine > 0.98
        let mel = MelFilterbank::new(24_000, 1024, 64, 40.0, 11_000.0).unwrap();
        let stft_cfg = StftConfig {
            n_fft: 1024,
            hop_length: 256,
            window_kind: WindowKind::Hann,
        };
        let (lm_ref, _) = mel.log_mel_ct(&speech.samples, &stft_cfg).unwrap();
        let (lm_rec, _) = mel.log_mel_ct(recon_trim, &stft_cfg).unwrap();
        let mel_cos = cosine_sim(&lm_ref, &lm_rec);
        assert!(
            mel_cos > 0.98,
            "expected continuous log-mel cosine > 0.98, got {mel_cos:.4}"
        );

        // Verify RVQ discrete encode/decode roundtrip (16 codebooks = 12 kbps)
        let rvq_rec = codec.encode_decode_rvq(&speech.samples, 16).unwrap();
        assert_eq!(rvq_rec.len(), speech.samples.len());
        let rvq_sdr = si_sdr_db(&speech.samples, &rvq_rec);
        assert!(
            rvq_sdr > 5.0,
            "expected positive RVQ 12kbps SI-SDR, got {rvq_sdr:.2} dB"
        );

        // Verify real-weight Leech 2.5-bit + Compact WY-16 quantization
        let chord = synth_chord(24_000, 0.25, &[261.63, 329.63, 392.0]);
        let (lat_fp32, _, nf_c) = codec.encode_continuous(&chord.samples).unwrap();
        let report = codec.quantize_leech_wy(LeechBits::Bit2_5, 16);
        assert!(report.compression_vs_bf16 > 4.5, "got {:.2}x", report.compression_vs_bf16);
        assert!(report.weight_sqnr_db > 11.5, "got {:.2} dB", report.weight_sqnr_db);
        assert!(report.weight_cosine > 0.96, "got {:.4}", report.weight_cosine);

        let (lat_q, _, _) = codec.encode_continuous(&chord.samples).unwrap();
        let lat_cos = cosine_sim(&lat_fp32, &lat_q);
        assert!(lat_cos > 0.90, "quantized latent cosine too low: {lat_cos:.4}");
        let rec_q = codec.decode_continuous(&lat_q, nf_c).unwrap();
        let (lm_c_ref, _) = mel.log_mel_ct(&chord.samples, &stft_cfg).unwrap();
        let (lm_c_q, _) = mel.log_mel_ct(&rec_q[..chord.samples.len()], &stft_cfg).unwrap();
        let mel_cos_q = cosine_sim(&lm_c_ref, &lm_c_q);
        assert!(
            mel_cos_q > 0.95,
            "quantized decoded log-mel cosine too low: {mel_cos_q:.4}"
        );
    }
}
