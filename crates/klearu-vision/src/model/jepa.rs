//! Native Joint-Embedding Predictive Architecture (JEPA) Vision Models.
//!
//! Implements production CPU-accelerated (BLAS SGEMM + NEON SIMD + multi-threaded
//! lattice quantization) inference for the three public Hugging Face JEPA families:
//!
//! 1. [`LeJepaModel`] (`OK-AI/lejepa-vitb16-pretrain-in1k`, `model_type: "vitv2"`):
//!    Standard ViT-B/16 with CLS token, learned absolute position embeddings, fused QKV,
//!    and optional 3-layer **SIGReg Projector MLP** (`768 -> 2048 -> 2048 -> 64`, GELU).
//! 2. [`IJepaModel`] (`facebook/ijepa_vith14_1k`, `model_type: "ijepa"`):
//!    ViT-H/14 (`1280d, 32L, 16H, inter=5120`) with **no CLS token** (`16×16 = 256` patches)
//!    and separate Q/K/V projections.
//! 3. [`VJepa2Model`] (`facebook/vjepa2-vitl-fpc64-256` & `facebook/vjepa2-vitg-fpc64-256`,
//!    `model_type: "vjepa2"`):
//!    3D tubelet Conv3d patch embedding (`[hidden, 3, 2, 16, 16]`), factorized 3D RoPE
//!    (`d_dim = h_dim = w_dim = 2 * ((head_dim / 3) / 2)`), ViT-L/G encoder, AND the
//!    real 12-layer V-JEPA 2 spatiotemporal masked Predictor (`384d, 12L, 12H -> hidden`).
//!
//! Every attention & MLP linear layer uses [`JepaLinear`], supporting seamless in-place
//! conversion between FP32 (`Dense`), `Bf16`, zero-LUT Hadamard + $E_8$ lattice (`E8`),
//! zero-LUT Hadamard + Leech $\Lambda_{24}$ lattice with optional Compact WY outlier
//! alignment (`Leech`), and curvature-guided **Hutchinson++ Auto-Mixed-Precision Leech**!

use klearu_accel::bf16::ContiguousBf16WeightStore;
use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_accel::e8::{
    choose_hadamard_block_size, fwht_block_inplace, fwht_rows_inplace, ContiguousE8WeightStore,
    E8Bits, HadamardMode, PreparedE8Input, DEFAULT_HADAMARD_BLOCK,
};
use klearu_accel::hutchinson::{
    auto_assign_leech_precision, estimate_layer_sensitivity, realized_bpw, LayerBudgetSpec,
    PrecisionChoice,
};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::wy::CompactWy;

use crate::error::{Result, VisionError};
use crate::layers::{gelu_inplace, LayerNorm, LinearBias};
use crate::model::vit::ViTPatchEmbed;

// ===========================================================================
// Configurations
// ===========================================================================

/// Configuration for [`LeJepaModel`] (`OK-AI/lejepa-vitb16-pretrain-in1k`, `model_type: "vitv2"`).
#[derive(Debug, Clone)]
pub struct LeJepaConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub in_channels: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_hidden_dim: usize,
    pub num_register_tokens: usize,
    pub layer_norm_eps: f32,
}

impl LeJepaConfig {
    pub fn vit_b16() -> Self {
        Self {
            image_size: 224,
            patch_size: 16,
            in_channels: 3,
            embed_dim: 768,
            depth: 12,
            num_heads: 12,
            mlp_hidden_dim: 3072,
            num_register_tokens: 0,
            layer_norm_eps: 1e-6,
        }
    }

    pub fn num_patches(&self) -> usize {
        (self.image_size / self.patch_size).pow(2)
    }

    pub fn from_hf_config(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| VisionError::InvalidConfig(e.to_string()))?;
        let image_size = v["image_size"]
            .as_u64()
            .or_else(|| v["img_size"].as_u64())
            .unwrap_or(224) as usize;
        let patch_size = v["patch_size"].as_u64().unwrap_or(16) as usize;
        let in_channels = v["in_chans"]
            .as_u64()
            .or_else(|| v["num_channels"].as_u64())
            .unwrap_or(3) as usize;
        let embed_dim = v["embed_dim"]
            .as_u64()
            .or_else(|| v["hidden_size"].as_u64())
            .unwrap_or(768) as usize;
        let depth = v["depth"]
            .as_u64()
            .or_else(|| v["num_hidden_layers"].as_u64())
            .unwrap_or(12) as usize;
        let num_heads = v["num_heads"]
            .as_u64()
            .or_else(|| v["num_attention_heads"].as_u64())
            .unwrap_or(12) as usize;
        let mlp_ratio = v["mlp_ratio"].as_f64().unwrap_or(4.0);
        let mlp_hidden_dim = v["intermediate_size"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or_else(|| ((embed_dim as f64) * mlp_ratio).round() as usize);
        let num_register_tokens = v["num_register_tokens"].as_u64().unwrap_or(0) as usize;
        let layer_norm_eps = v["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32;

        Ok(Self {
            image_size,
            patch_size,
            in_channels,
            embed_dim,
            depth,
            num_heads,
            mlp_hidden_dim,
            num_register_tokens,
            layer_norm_eps,
        })
    }
}

/// Configuration for [`IJepaModel`] (`facebook/ijepa_vith14_1k`, `model_type: "ijepa"`).
#[derive(Debug, Clone)]
pub struct IJepaConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub in_channels: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub layer_norm_eps: f32,
}

impl IJepaConfig {
    pub fn vit_h14() -> Self {
        Self {
            image_size: 224,
            patch_size: 14,
            in_channels: 3,
            hidden_size: 1280,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            intermediate_size: 5120,
            layer_norm_eps: 1e-6,
        }
    }

    pub fn num_patches(&self) -> usize {
        (self.image_size / self.patch_size).pow(2)
    }

    pub fn from_hf_config(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| VisionError::InvalidConfig(e.to_string()))?;
        let image_size = v["image_size"].as_u64().unwrap_or(224) as usize;
        let patch_size = v["patch_size"].as_u64().unwrap_or(14) as usize;
        let in_channels = v["num_channels"]
            .as_u64()
            .or_else(|| v["in_chans"].as_u64())
            .unwrap_or(3) as usize;
        let hidden_size = v["hidden_size"].as_u64().unwrap_or(1280) as usize;
        let num_hidden_layers = v["num_hidden_layers"].as_u64().unwrap_or(32) as usize;
        let num_attention_heads = v["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let mlp_ratio = v["mlp_ratio"].as_f64().unwrap_or(4.0);
        let intermediate_size = v["intermediate_size"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or_else(|| ((hidden_size as f64) * mlp_ratio).round() as usize);
        let layer_norm_eps = v["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32;

        Ok(Self {
            image_size,
            patch_size,
            in_channels,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            layer_norm_eps,
        })
    }
}

/// Configuration for [`VJepa2Model`] (`facebook/vjepa2-vitl-fpc64-256` & `vjepa2-vitg-fpc64-256`).
#[derive(Debug, Clone)]
pub struct VJepa2Config {
    pub image_size: usize,
    pub crop_size: usize,
    pub patch_size: usize,
    pub tubelet_size: usize,
    pub in_channels: usize,
    pub frames_per_clip: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub layer_norm_eps: f32,
    pub pred_hidden_size: usize,
    pub pred_num_hidden_layers: usize,
    pub pred_num_attention_heads: usize,
    pub pred_intermediate_size: usize,
    pub pred_num_mask_tokens: usize,
}

impl VJepa2Config {
    pub fn vit_l_256() -> Self {
        Self {
            image_size: 256,
            crop_size: 256,
            patch_size: 16,
            tubelet_size: 2,
            in_channels: 3,
            frames_per_clip: 64,
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            intermediate_size: 4096,
            layer_norm_eps: 1e-6,
            pred_hidden_size: 384,
            pred_num_hidden_layers: 12,
            pred_num_attention_heads: 12,
            pred_intermediate_size: 1536,
            pred_num_mask_tokens: 10,
        }
    }

    pub fn vit_g_256() -> Self {
        Self {
            hidden_size: 1408,
            num_hidden_layers: 40,
            num_attention_heads: 22,
            intermediate_size: 6144,
            ..Self::vit_l_256()
        }
    }

    pub fn from_hf_config(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| VisionError::InvalidConfig(e.to_string()))?;
        let image_size = v["image_size"].as_u64().unwrap_or(256) as usize;
        let crop_size = v["crop_size"].as_u64().unwrap_or(image_size as u64) as usize;
        let patch_size = v["patch_size"].as_u64().unwrap_or(16) as usize;
        let tubelet_size = v["tubelet_size"].as_u64().unwrap_or(2) as usize;
        let in_channels = v["in_chans"]
            .as_u64()
            .or_else(|| v["num_channels"].as_u64())
            .unwrap_or(3) as usize;
        let frames_per_clip = v["frames_per_clip"].as_u64().unwrap_or(64) as usize;
        let hidden_size = v["hidden_size"].as_u64().unwrap_or(1024) as usize;
        let num_hidden_layers = v["num_hidden_layers"].as_u64().unwrap_or(24) as usize;
        let num_attention_heads = v["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let mlp_ratio = v["mlp_ratio"].as_f64().unwrap_or(4.0);
        let intermediate_size = v["intermediate_size"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or_else(|| ((hidden_size as f64) * mlp_ratio).round() as usize);
        let layer_norm_eps = v["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32;

        let pred_hidden_size = v["pred_hidden_size"].as_u64().unwrap_or(384) as usize;
        let pred_num_hidden_layers = v["pred_num_hidden_layers"].as_u64().unwrap_or(12) as usize;
        let pred_num_attention_heads = v["pred_num_attention_heads"].as_u64().unwrap_or(12) as usize;
        let pred_mlp_ratio = v["pred_mlp_ratio"].as_f64().unwrap_or(4.0);
        let pred_intermediate_size = v["pred_intermediate_size"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or_else(|| ((pred_hidden_size as f64) * pred_mlp_ratio).round() as usize);
        let pred_num_mask_tokens = v["pred_num_mask_tokens"].as_u64().unwrap_or(10) as usize;

        Ok(Self {
            image_size,
            crop_size,
            patch_size,
            tubelet_size,
            in_channels,
            frames_per_clip,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            layer_norm_eps,
            pred_hidden_size,
            pred_num_hidden_layers,
            pred_num_attention_heads,
            pred_intermediate_size,
            pred_num_mask_tokens,
        })
    }
}

/// Unified JEPA configuration discriminated by Hugging Face `model_type`.
#[derive(Debug, Clone)]
pub enum JepaConfig {
    LeJepa(LeJepaConfig),
    IJepa(IJepaConfig),
    VJepa2(VJepa2Config),
}

impl JepaConfig {
    pub fn from_hf_config(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| VisionError::InvalidConfig(e.to_string()))?;
        let model_type = v["model_type"].as_str().unwrap_or("");
        match model_type {
            "vitv2" | "lejepa" => Ok(Self::LeJepa(LeJepaConfig::from_hf_config(json)?)),
            "ijepa" => Ok(Self::IJepa(IJepaConfig::from_hf_config(json)?)),
            "vjepa2" => Ok(Self::VJepa2(VJepa2Config::from_hf_config(json)?)),
            other => Err(VisionError::InvalidConfig(format!(
                "Unsupported JEPA model_type '{other}' (expected 'vitv2', 'ijepa', or 'vjepa2')"
            ))),
        }
    }
}

// ===========================================================================
// Quantization Reports & Linear Abstraction (Dense / BF16 / E8 / Leech + WY)
// ===========================================================================

/// Summary statistics from uniform quantization (`quantize_e8` or `quantize_leech`).
#[derive(Debug, Clone)]
pub struct QuantizationReport {
    pub num_layers: usize,
    pub total_linear_params: usize,
    pub weight_sqnr_db: f64,
    pub total_memory_bytes: usize,
    pub bf16_baseline_bytes: usize,
    pub compression_vs_bf16: f64,
    pub effective_bpw: f32,
}

/// Summary statistics from Hutchinson++ curvature-guided Auto-Mixed-Precision Leech quantization.
#[derive(Debug, Clone)]
pub struct MixedLeechStats {
    pub target_bpw: f32,
    pub realized_bpw: f32,
    pub effective_bpw: f32,
    pub num_layers: usize,
    pub num_leech_1_5: usize,
    pub num_leech_2_5: usize,
    pub num_bf16: usize,
    pub weight_sqnr_db: f64,
    pub total_memory_bytes: usize,
    pub bf16_baseline_bytes: usize,
    pub compression_vs_bf16: f64,
    pub layer_choices: Vec<(String, PrecisionChoice, f32)>,
}

/// Linear projection with bias supporting FP32 dense BLAS, BF16, zero-LUT $E_8$,
/// and zero-LUT Leech $\Lambda_{24}$ + optional Compact WY outlier pre-rotation.
pub enum JepaLinear {
    Dense(LinearBias),
    Bf16 {
        store: ContiguousBf16WeightStore,
        bias: Vec<f32>,
    },
    E8 {
        store: ContiguousE8WeightStore,
        bias: Vec<f32>,
    },
    Leech {
        store: ContiguousLeechWeightStore,
        wy: Option<CompactWy>,
        /// Block size for pre-WY right Hadamard transform (`W -> W H_R^T -> W H_R^T Q`).
        /// Applying FWHT *before* Compact WY avoids `H_R^2 = I` cancellation of WY's
        /// Walsh–Hadamard flat targets while still flattening all non-top-k spikes!
        pre_fwht_block: usize,
        bias: Vec<f32>,
    },
}

impl JepaLinear {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self::Dense(LinearBias::new(in_features, out_features))
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Dense(l) => l.in_features(),
            Self::Bf16 { store, .. } => store.row_dim(),
            Self::E8 { store, .. } => store.row_dim(),
            Self::Leech { store, .. } => store.row_dim(),
        }
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Dense(l) => l.out_features(),
            Self::Bf16 { store, .. } => store.num_rows(),
            Self::E8 { store, .. } => store.num_rows(),
            Self::Leech { store, .. } => store.num_rows(),
        }
    }

    #[inline]
    pub fn num_weight_params(&self) -> usize {
        self.in_features() * self.out_features()
    }

    /// Access underlying [`LinearBias`] mutably (used during weight loading).
    pub fn as_dense_mut(&mut self) -> Result<&mut LinearBias> {
        match self {
            Self::Dense(l) => Ok(l),
            _ => Err(VisionError::WeightLoad(
                "Expected dense JepaLinear while loading weights".into(),
            )),
        }
    }

    /// Storage footprint in bytes (weights + scales + optional WY factors + bias).
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Dense(l) => {
                l.in_features() * l.out_features() * std::mem::size_of::<f32>()
                    + l.bias.len() * std::mem::size_of::<f32>()
            }
            Self::Bf16 { store, bias } => {
                store.num_rows() * store.row_dim() * std::mem::size_of::<half::bf16>()
                    + bias.len() * std::mem::size_of::<f32>()
            }
            Self::E8 { store, bias } => {
                store.memory_bytes() + bias.len() * std::mem::size_of::<f32>()
            }
            Self::Leech {
                store,
                wy,
                bias,
                ..
            } => {
                let wy_bytes = wy.as_ref().map_or(0, |q| {
                    (q.y.len() + q.t.len()) * std::mem::size_of::<f32>()
                });
                store.memory_bytes() + wy_bytes + bias.len() * std::mem::size_of::<f32>()
            }
        }
    }

    /// Reconstruct flat row-major `[out_features, in_features]` FP32 weight matrix and bias clone.
    pub fn to_f32_weights_and_bias(&self) -> (Vec<f32>, Vec<f32>) {
        match self {
            Self::Dense(l) => (l.weights.to_dense_row_major(), l.bias.clone()),
            Self::Bf16 { store, bias } => (store.to_f32_row_major(), bias.clone()),
            Self::E8 { store, bias } => (store.to_f32_row_major(), bias.clone()),
            Self::Leech {
                store,
                wy,
                pre_fwht_block,
                bias,
            } => {
                let mut w = store.to_f32_row_major();
                if let Some(q) = wy {
                    // w_rot = W_1 @ Q  =>  W_1 = w_rot @ Q^T  (CompactWy::apply computes Out = X Q^T)
                    let mut unrot = vec![0.0f32; w.len()];
                    q.apply(&w, store.num_rows(), &mut unrot);
                    w = unrot;
                }
                if *pre_fwht_block > 1 {
                    fwht_rows_inplace(&mut w, store.num_rows(), store.row_dim(), *pre_fwht_block);
                }
                (w, bias.clone())
            }
        }
    }

    /// Quantize in-place to BF16 and return `(signal_energy, error_energy)`.
    pub fn quantize_bf16_inplace(&mut self) -> (f64, f64) {
        let (out_f, in_f) = (self.out_features(), self.in_features());
        let (w, bias) = self.to_f32_weights_and_bias();
        let store = ContiguousBf16WeightStore::from_f32_row_major(out_f, in_f, &w);
        let recon = store.to_f32_row_major();
        let (sig, err) = signal_and_error_energy(&w, &recon);
        *self = Self::Bf16 { store, bias };
        (sig, err)
    }

    /// Quantize in-place to Hadamard + $E_8$ lattice and return `(signal_energy, error_energy)`.
    pub fn quantize_e8_inplace(&mut self, bits: E8Bits) -> (f64, f64) {
        let (out_f, in_f) = (self.out_features(), self.in_features());
        let (w, bias) = self.to_f32_weights_and_bias();
        let store = ContiguousE8WeightStore::from_f32_row_major(
            out_f,
            in_f,
            &w,
            bits,
            HadamardMode::Right,
        );
        let recon = store.to_f32_row_major();
        let (sig, err) = signal_and_error_energy(&w, &recon);
        *self = Self::E8 { store, bias };
        (sig, err)
    }

    /// Quantize in-place to optional FWHT + Compact WY + Leech $\Lambda_{24}$ lattice
    /// and return `(signal_energy, error_energy)`.
    ///
    /// When `wy_rank > 0`, applies block FWHT *first* (`W_1 = W H_R^T`), then fits
    /// `CompactWy::fit_outlier_alignment` onto `W_1` (`W_2 = W_1 Q`), and quantizes `W_2`
    /// with `HadamardMode::None`. This prevents `H_R @ H_R = I` cancellation against WY's
    /// maximally-flat Walsh–Hadamard target basis!
    pub fn quantize_leech_inplace(&mut self, bits: LeechBits, wy_rank: usize) -> (f64, f64) {
        let (out_f, in_f) = (self.out_features(), self.in_features());
        let (w, bias) = self.to_f32_weights_and_bias();
        let (store, wy, pre_fwht_block, recon_in_rot, w_in_rot) = if wy_rank > 0 {
            let pre_blk = choose_hadamard_block_size(in_f, DEFAULT_HADAMARD_BLOCK);
            let mut w_pre = w.clone();
            if pre_blk > 1 {
                fwht_rows_inplace(&mut w_pre, out_f, in_f, pre_blk);
            }
            let q = CompactWy::fit_outlier_alignment(&w_pre, out_f, in_f, wy_rank);
            if q.k > 0 {
                let mut w_rot = vec![0.0f32; w_pre.len()];
                q.apply_right(&w_pre, out_f, &mut w_rot);
                let store = ContiguousLeechWeightStore::from_f32_row_major(
                    out_f,
                    in_f,
                    &w_rot,
                    bits,
                    HadamardMode::None,
                );
                let recon_rot = store.to_f32_row_major();
                (store, Some(q), pre_blk, recon_rot, w_rot)
            } else {
                let store = ContiguousLeechWeightStore::from_f32_row_major(
                    out_f,
                    in_f,
                    &w,
                    bits,
                    HadamardMode::Right,
                );
                let recon = store.to_f32_row_major();
                (store, None, 1, recon, w)
            }
        } else {
            let store = ContiguousLeechWeightStore::from_f32_row_major(
                out_f,
                in_f,
                &w,
                bits,
                HadamardMode::Right,
            );
            let recon = store.to_f32_row_major();
            (store, None, 1, recon, w)
        };
        // Both H_R and Q are exact orthogonal transforms so Frobenius SQNR is invariant.
        let (sig, err) = signal_and_error_energy(&w_in_rot, &recon_in_rot);
        *self = Self::Leech {
            store,
            wy,
            pre_fwht_block,
            bias,
        };
        (sig, err)
    }

    /// Batched forward pass: `input [seq_len, in_features]` -> `output [seq_len, out_features]`.
    pub fn forward_batch(&self, input: &[f32], seq_len: usize, output: &mut [f32]) {
        let in_f = self.in_features();
        let out_f = self.out_features();
        debug_assert_eq!(input.len(), seq_len * in_f);
        debug_assert_eq!(output.len(), seq_len * out_f);
        if seq_len == 0 || out_f == 0 {
            return;
        }

        match self {
            Self::Dense(l) => l.forward_batch(input, seq_len, output),
            Self::Bf16 { store, bias } => {
                if seq_len <= 4 {
                    for t in 0..seq_len {
                        let x = &input[t * in_f..(t + 1) * in_f];
                        let y = &mut output[t * out_f..(t + 1) * out_f];
                        for r in 0..out_f {
                            y[r] = store.dot_row(r, x) + bias[r];
                        }
                    }
                } else {
                    let w_f32 = store.to_f32_row_major();
                    sgemm_nt(seq_len, out_f, in_f, 1.0, input, in_f, &w_f32, in_f, 0.0, output, out_f);
                    add_bias_rows(output, seq_len, bias);
                }
            }
            Self::E8 { store, bias } => {
                if seq_len <= 4 {
                    let mut x_rot = vec![0.0f32; in_f];
                    for t in 0..seq_len {
                        x_rot.copy_from_slice(&input[t * in_f..(t + 1) * in_f]);
                        if store.right_block() > 1 {
                            fwht_block_inplace(&mut x_rot, store.right_block());
                        }
                        let prepared = PreparedE8Input::from_rotated(&x_rot);
                        let y = &mut output[t * out_f..(t + 1) * out_f];
                        let quads = out_f / 4;
                        for q in 0..quads {
                            let r = q * 4;
                            let d = store.dot_prepared_4rows(r, &prepared);
                            y[r] = d[0] + bias[r];
                            y[r + 1] = d[1] + bias[r + 1];
                            y[r + 2] = d[2] + bias[r + 2];
                            y[r + 3] = d[3] + bias[r + 3];
                        }
                        for r in (quads * 4)..out_f {
                            y[r] = store.dot_prepared_row(r, &prepared) + bias[r];
                        }
                        if store.left_block() > 1 {
                            for r in 0..out_f {
                                y[r] -= bias[r];
                            }
                            fwht_block_inplace(y, store.left_block());
                            for r in 0..out_f {
                                y[r] += bias[r];
                            }
                        }
                    }
                } else {
                    // Batched vision fast-path: dequantize stored rotated rows once in parallel,
                    // rotate input rows with FWHT, and multiply via Apple AMX / BLAS-3 SGEMM!
                    let w_rot = dequant_e8_rotated_parallel(store);
                    let mut x_rot = input.to_vec();
                    if store.right_block() > 1 {
                        fwht_rows_inplace(&mut x_rot, seq_len, in_f, store.right_block());
                    }
                    sgemm_nt(
                        seq_len, out_f, in_f, 1.0, &x_rot, in_f, &w_rot, in_f, 0.0, output, out_f,
                    );
                    if store.left_block() > 1 {
                        fwht_rows_inplace(output, seq_len, out_f, store.left_block());
                    }
                    add_bias_rows(output, seq_len, bias);
                }
            }
            Self::Leech {
                store,
                wy,
                pre_fwht_block,
                bias,
            } => {
                // If pre-FWHT + Compact WY is active: W_stored = Q(W H_R^T Q_wy).
                // On input X: X_1 = X H_R^T, then X_2 = X_1 Q_wy = wy.apply_inverse(X_1).
                // Then X_2 @ W_stored^T = (X H_R^T Q_wy)(Q_wy^T H_R W^T) = X W^T!
                let mut x_pre = input.to_vec();
                if *pre_fwht_block > 1 {
                    fwht_rows_inplace(&mut x_pre, seq_len, in_f, *pre_fwht_block);
                }
                let mut x_rot = if let Some(q) = wy {
                    let mut tmp = vec![0.0f32; seq_len * in_f];
                    q.apply_inverse(&x_pre, seq_len, &mut tmp);
                    tmp
                } else {
                    x_pre
                };

                if seq_len <= 4 {
                    for t in 0..seq_len {
                        let xr = &mut x_rot[t * in_f..(t + 1) * in_f];
                        store.rotate_input_inplace(xr);
                        let y = &mut output[t * out_f..(t + 1) * out_f];
                        let quads = out_f / 4;
                        for q in 0..quads {
                            let r = q * 4;
                            let d = store.dot_rotated_4rows(r, xr);
                            y[r] = d[0];
                            y[r + 1] = d[1];
                            y[r + 2] = d[2];
                            y[r + 3] = d[3];
                        }
                        for r in (quads * 4)..out_f {
                            y[r] = store.dot_rotated_row(r, xr);
                        }
                        store.unrotate_output_inplace(y);
                        for r in 0..out_f {
                            y[r] += bias[r];
                        }
                    }
                } else {
                    let w_rot = dequant_leech_rotated_parallel(store);
                    if store.right_block() > 1 {
                        fwht_rows_inplace(&mut x_rot, seq_len, in_f, store.right_block());
                    }
                    sgemm_nt(
                        seq_len, out_f, in_f, 1.0, &x_rot, in_f, &w_rot, in_f, 0.0, output, out_f,
                    );
                    if store.left_block() > 1 {
                        fwht_rows_inplace(output, seq_len, out_f, store.left_block());
                    }
                    add_bias_rows(output, seq_len, bias);
                }
            }
        }
    }

    /// Allocating batched forward pass: `[seq_len, in_features]` -> `[seq_len, out_features]`.
    pub fn forward_batch_alloc(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_len * self.out_features()];
        self.forward_batch(input, seq_len, &mut out);
        out
    }

    /// Single-vector forward pass: `[in_features]` -> `[out_features]`.
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        self.forward_batch(input, 1, output);
    }
}

#[inline]
fn add_bias_rows(output: &mut [f32], seq_len: usize, bias: &[f32]) {
    let out_f = bias.len();
    for t in 0..seq_len {
        let row = &mut output[t * out_f..(t + 1) * out_f];
        for (o, &b) in row.iter_mut().zip(bias.iter()) {
            *o += b;
        }
    }
}

fn dequant_e8_rotated_parallel(store: &ContiguousE8WeightStore) -> Vec<f32> {
    let rows = store.num_rows();
    let cols = store.row_dim();
    let mut out = vec![0.0f32; rows * cols];
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows);
    if rows * cols >= 65_536 && max_threads > 1 {
        let rows_per_chunk = rows.div_ceil(max_threads);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in out.chunks_mut(rows_per_chunk * cols).enumerate() {
                let r_start = chunk_idx * rows_per_chunk;
                scope.spawn(move || {
                    let n_rows = chunk.len() / cols;
                    for local_r in 0..n_rows {
                        store.dequantize_rotated_row(
                            r_start + local_r,
                            &mut chunk[local_r * cols..(local_r + 1) * cols],
                        );
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            store.dequantize_rotated_row(r, &mut out[r * cols..(r + 1) * cols]);
        }
    }
    out
}

fn dequant_leech_rotated_parallel(store: &ContiguousLeechWeightStore) -> Vec<f32> {
    let rows = store.num_rows();
    let cols = store.row_dim();
    let mut out = vec![0.0f32; rows * cols];
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows);
    if rows * cols >= 65_536 && max_threads > 1 {
        let rows_per_chunk = rows.div_ceil(max_threads);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in out.chunks_mut(rows_per_chunk * cols).enumerate() {
                let r_start = chunk_idx * rows_per_chunk;
                scope.spawn(move || {
                    let n_rows = chunk.len() / cols;
                    for local_r in 0..n_rows {
                        store.dequantize_rotated_row(
                            r_start + local_r,
                            &mut chunk[local_r * cols..(local_r + 1) * cols],
                        );
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            store.dequantize_rotated_row(r, &mut out[r * cols..(r + 1) * cols]);
        }
    }
    out
}

fn signal_and_error_energy(orig: &[f32], recon: &[f32]) -> (f64, f64) {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&a, &b) in orig.iter().zip(recon.iter()) {
        let af = a as f64;
        let df = af - (b as f64);
        sig += af * af;
        err += df * df;
    }
    (sig, err)
}

fn compute_sqnr_db(sig: f64, err: f64) -> f64 {
    if sig <= 0.0 {
        return 0.0;
    }
    if err <= 1e-30 {
        return 120.0;
    }
    10.0 * (sig / err).log10()
}

/// Apply Hutchinson++ sensitivity estimation (parallel across layers) + concave knapsack
/// bit-budget allocation + Leech/WY/BF16 quantization across a named list of [`JepaLinear`] layers.
fn quantize_layers_auto_mixed_leech(
    mut layers: Vec<(String, &mut JepaLinear)>,
    target_bpw: f32,
    wy_rank: usize,
    total_model_bytes_after: impl Fn(&[(String, &mut JepaLinear)]) -> usize,
    bf16_baseline_bytes: usize,
) -> MixedLeechStats {
    let n = layers.len();
    // 1. Extract FP32 weights + compute Hutchinson++ curvature sensitivity in parallel.
    let layer_dims: Vec<(usize, usize)> = layers
        .iter()
        .map(|(_, l)| (l.out_features(), l.in_features()))
        .collect();
    let mut sensitivities = vec![0.0f32; n];
    let max_threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(1)
        .min(n.max(1));

    // Process in parallel chunks of layers to avoid holding all dense copies simultaneously.
    let layers_ref: Vec<&JepaLinear> = layers.iter().map(|(_, l)| &**l).collect();
    let chunk_size = n.div_ceil(max_threads);
    std::thread::scope(|scope| {
        let mut sens_chunks = sensitivities.chunks_mut(chunk_size);
        let mut idx_start = 0usize;
        while let Some(sc) = sens_chunks.next() {
            let count = sc.len();
            let slice_layers = &layers_ref[idx_start..idx_start + count];
            let slice_dims = &layer_dims[idx_start..idx_start + count];
            let base_idx = idx_start;
            scope.spawn(move || {
                for local in 0..count {
                    let (out_f, in_f) = slice_dims[local];
                    let (w, _) = slice_layers[local].to_f32_weights_and_bias();
                    let seed = 0x4A45_5041_u64
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add((base_idx + local) as u64 * 997 + 17);
                    let curv = estimate_layer_sensitivity(&w, out_f, in_f, None, 18, seed);
                    sc[local] = curv.sensitivity;
                }
            });
            idx_start += count;
        }
    });

    // 2. Solve concave multiple-choice knapsack across {Leech1_5, Leech2_5, Bf16}.
    let specs: Vec<LayerBudgetSpec> = layers
        .iter()
        .enumerate()
        .map(|(i, (name, l))| LayerBudgetSpec {
            name: name.clone(),
            num_params: l.num_weight_params(),
            sensitivity: sensitivities[i],
        })
        .collect();
    let choices = auto_assign_leech_precision(&specs, target_bpw);
    let r_bpw = realized_bpw(&specs, &choices);

    // 3. Apply each assigned precision in-place and accumulate exact weight SQNR.
    let mut num_1_5 = 0usize;
    let mut num_2_5 = 0usize;
    let mut num_bf16 = 0usize;
    let mut total_sig = 0.0f64;
    let mut total_err = 0.0f64;
    let mut total_linear_params = 0usize;
    let mut total_linear_bytes = 0usize;
    let mut layer_choices = Vec::with_capacity(n);

    for (i, (name, linear)) in layers.iter_mut().enumerate() {
        let choice = choices[i];
        total_linear_params += linear.num_weight_params();
        let (sig, err) = match choice {
            PrecisionChoice::Leech1_5 => {
                num_1_5 += 1;
                linear.quantize_leech_inplace(LeechBits::Bit1_5, wy_rank)
            }
            PrecisionChoice::Leech2_5 => {
                num_2_5 += 1;
                linear.quantize_leech_inplace(LeechBits::Bit2_5, wy_rank)
            }
            PrecisionChoice::Bf16 => {
                num_bf16 += 1;
                linear.quantize_bf16_inplace()
            }
        };
        total_sig += sig;
        total_err += err;
        total_linear_bytes += linear.memory_bytes();
        layer_choices.push((name.clone(), choice, sensitivities[i]));
    }

    let total_memory_bytes = total_model_bytes_after(&layers);
    let effective_bpw = if total_linear_params > 0 {
        (total_linear_bytes as f64 * 8.0 / total_linear_params as f64) as f32
    } else {
        0.0
    };
    let compression_vs_bf16 = if total_memory_bytes > 0 {
        bf16_baseline_bytes as f64 / total_memory_bytes as f64
    } else {
        1.0
    };

    MixedLeechStats {
        target_bpw,
        realized_bpw: r_bpw,
        effective_bpw,
        num_layers: n,
        num_leech_1_5: num_1_5,
        num_leech_2_5: num_2_5,
        num_bf16,
        weight_sqnr_db: compute_sqnr_db(total_sig, total_err),
        total_memory_bytes,
        bf16_baseline_bytes,
        compression_vs_bf16,
        layer_choices,
    }
}

// ===========================================================================
// 3D Factorized Rotary Position Embedding (V-JEPA 2)
// ===========================================================================

/// Rotation pairing convention for 3D factorized RoPE in V-JEPA 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rope3dConvention {
    /// Exact Hugging Face / Meta `VJEPA2RopeAttention::rotate_queries_or_keys`:
    /// `emb_cos = [cos(freq), cos(freq)]`, `emb_sin = [sin(freq), sin(freq)]`,
    /// `y = [-x[1], x[0], -x[3], x[2], ...]`, `out = x * emb_cos + y * emb_sin`.
    #[default]
    Vjepa2Hf,
    /// Standard NeoX half-split `rotate_half`:
    /// `out[i] = x[i]*cos(f[i]) - x[i+half]*sin(f[i])`,
    /// `out[i+half] = x[i+half]*cos(f[i]) + x[i]*sin(f[i])`.
    HalfSplit,
    /// Interleaved adjacent complex pairs:
    /// `out[2i] = x[2i]*cos(f[i]) - x[2i+1]*sin(f[i])`,
    /// `out[2i+1] = x[2i+1]*cos(f[i]) + x[2i]*sin(f[i])`.
    Interleaved,
}

/// 3D factorized Rotary Position Embedding (`depth`, `height`, `width`) for V-JEPA 2.
///
/// Splits each attention head (`head_dim`) into three equal even segments:
/// `d_dim = h_dim = w_dim = 2 * ((head_dim / 3) / 2)`, leaving any trailing
/// `head_dim - 3 * axis_dim` dimensions unrotated (e.g. `20 + 20 + 20 + 4 = 64` for
/// the encoder, and `10 + 10 + 10 + 2 = 32` for the 12-layer predictor).
#[derive(Debug, Clone)]
pub struct Rope3d {
    pub head_dim: usize,
    pub d_dim: usize,
    pub h_dim: usize,
    pub w_dim: usize,
    /// Inverse frequencies `1 / 10000^(2*i / axis_dim)` for `i in 0..axis_dim/2`.
    pub inv_freq: Vec<f32>,
    pub convention: Rope3dConvention,
}

impl Rope3d {
    pub fn new(head_dim: usize, theta: f32, convention: Rope3dConvention) -> Self {
        let axis_dim = 2 * ((head_dim / 3) / 2);
        let half = axis_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exp = (i as f32) / (half as f32);
            inv_freq.push(1.0 / theta.powf(exp));
        }
        Self {
            head_dim,
            d_dim: axis_dim,
            h_dim: axis_dim,
            w_dim: axis_dim,
            inv_freq,
            convention,
        }
    }

    #[inline]
    fn rotate_slice(&self, slice: &mut [f32], pos: f32) {
        let dim = slice.len();
        let half = dim / 2;
        if half == 0 {
            return;
        }
        match self.convention {
            Rope3dConvention::Vjepa2Hf => {
                // Exact match to HF `modeling_vjepa2.py::rotate_queries_or_keys`:
                // emb_cos[k] = cos(pos * omega[k % half]), emb_sin[k] = sin(pos * omega[k % half])
                // y[2j] = -x[2j+1], y[2j+1] = x[2j]
                // out[k] = x[k] * emb_cos[k] + y[k] * emb_sin[k]
                let mut cos_v = [0.0f32; 64];
                let mut sin_v = [0.0f32; 64];
                debug_assert!(half <= 64);
                for i in 0..half {
                    let angle = pos * self.inv_freq[i];
                    let (s, c) = angle.sin_cos();
                    cos_v[i] = c;
                    sin_v[i] = s;
                }
                for j in 0..half {
                    let i0 = 2 * j;
                    let i1 = i0 + 1;
                    let c0 = cos_v[i0 % half];
                    let s0 = sin_v[i0 % half];
                    let c1 = cos_v[i1 % half];
                    let s1 = sin_v[i1 % half];
                    let x0 = slice[i0];
                    let x1 = slice[i1];
                    slice[i0] = x0 * c0 - x1 * s0;
                    slice[i1] = x1 * c1 + x0 * s1;
                }
            }
            Rope3dConvention::HalfSplit => {
                for i in 0..half {
                    let angle = pos * self.inv_freq[i];
                    let (s, c) = angle.sin_cos();
                    let x1 = slice[i];
                    let x2 = slice[i + half];
                    slice[i] = x1 * c - x2 * s;
                    slice[i + half] = x2 * c + x1 * s;
                }
            }
            Rope3dConvention::Interleaved => {
                for i in 0..half {
                    let angle = pos * self.inv_freq[i];
                    let (s, c) = angle.sin_cos();
                    let x0 = slice[2 * i];
                    let x1 = slice[2 * i + 1];
                    slice[2 * i] = x0 * c - x1 * s;
                    slice[2 * i + 1] = x1 * c + x0 * s;
                }
            }
        }
    }

    /// Apply 3D RoPE in-place to a single head vector of length `head_dim` at `(t, y, x)`.
    #[inline]
    pub fn apply_head(&self, vec: &mut [f32], pos: (usize, usize, usize)) {
        debug_assert_eq!(vec.len(), self.head_dim);
        let d0 = 0;
        let d1 = d0 + self.d_dim;
        let h1 = d1 + self.h_dim;
        let w1 = h1 + self.w_dim;
        self.rotate_slice(&mut vec[d0..d1], pos.0 as f32);
        self.rotate_slice(&mut vec[d1..h1], pos.1 as f32);
        self.rotate_slice(&mut vec[h1..w1], pos.2 as f32);
    }
}

// ===========================================================================
// Attention & Transformer Block (Shared across LeJEPA, I-JEPA, V-JEPA 2)
// ===========================================================================

/// QKV projection supporting either fused `[3*D, D]` (LeJEPA) or split `Q/K/V` (I-JEPA, V-JEPA 2).
pub enum JepaQkvProj {
    Fused(JepaLinear),
    Split {
        query: JepaLinear,
        key: JepaLinear,
        value: JepaLinear,
    },
}

/// Multi-head self-attention with optional 3D RoPE and BLAS-3 SGEMM attention matmuls.
pub struct JepaAttention {
    pub qkv: JepaQkvProj,
    pub proj: JepaLinear,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl JepaAttention {
    pub fn new_fused(embed_dim: usize, num_heads: usize) -> Self {
        let head_dim = embed_dim / num_heads;
        Self {
            qkv: JepaQkvProj::Fused(JepaLinear::new(embed_dim, embed_dim * 3)),
            proj: JepaLinear::new(embed_dim, embed_dim),
            num_heads,
            head_dim,
        }
    }

    pub fn new_split(embed_dim: usize, num_heads: usize) -> Self {
        let head_dim = embed_dim / num_heads;
        Self {
            qkv: JepaQkvProj::Split {
                query: JepaLinear::new(embed_dim, embed_dim),
                key: JepaLinear::new(embed_dim, embed_dim),
                value: JepaLinear::new(embed_dim, embed_dim),
            },
            proj: JepaLinear::new(embed_dim, embed_dim),
            num_heads,
            head_dim,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let qkv_bytes = match &self.qkv {
            JepaQkvProj::Fused(l) => l.memory_bytes(),
            JepaQkvProj::Split { query, key, value } => {
                query.memory_bytes() + key.memory_bytes() + value.memory_bytes()
            }
        };
        qkv_bytes + self.proj.memory_bytes()
    }

    /// Forward: `[seq_len, dim]` -> `[seq_len, dim]`.
    pub fn forward(
        &self,
        input: &[f32],
        seq_len: usize,
        rope_3d: Option<(&Rope3d, &[(usize, usize, usize)])>,
    ) -> Vec<f32> {
        let dim = self.num_heads * self.head_dim;
        if seq_len == 0 || dim == 0 {
            return Vec::new();
        }
        let hd = self.head_dim;
        let scale = (hd as f32).powf(-0.5);

        let mut attn_output = vec![0.0f32; seq_len * dim];
        let mut scores = vec![0.0f32; seq_len * seq_len];

        match &self.qkv {
            JepaQkvProj::Fused(qkv_lin) => {
                let mut qkv_buf = qkv_lin.forward_batch_alloc(input, seq_len);
                let stride = 3 * dim;

                if let Some((rope, positions)) = rope_3d {
                    debug_assert_eq!(positions.len(), seq_len);
                    for (t, &pos) in positions.iter().enumerate() {
                        let base = t * stride;
                        for h in 0..self.num_heads {
                            let ho = h * hd;
                            rope.apply_head(&mut qkv_buf[base + ho..base + ho + hd], pos);
                            rope.apply_head(
                                &mut qkv_buf[base + dim + ho..base + dim + ho + hd],
                                pos,
                            );
                        }
                    }
                }

                for h in 0..self.num_heads {
                    let ho = h * hd;
                    sgemm_nt(
                        seq_len,
                        seq_len,
                        hd,
                        scale,
                        &qkv_buf[ho..],
                        stride,
                        &qkv_buf[dim + ho..],
                        stride,
                        0.0,
                        &mut scores,
                        seq_len,
                    );
                    softmax_rows_inplace(&mut scores, seq_len);
                    sgemm_nn(
                        seq_len,
                        hd,
                        seq_len,
                        1.0,
                        &scores,
                        seq_len,
                        &qkv_buf[2 * dim + ho..],
                        stride,
                        0.0,
                        &mut attn_output[ho..],
                        dim,
                    );
                }
            }
            JepaQkvProj::Split { query, key, value } => {
                let mut q_buf = query.forward_batch_alloc(input, seq_len);
                let mut k_buf = key.forward_batch_alloc(input, seq_len);
                let v_buf = value.forward_batch_alloc(input, seq_len);

                if let Some((rope, positions)) = rope_3d {
                    debug_assert_eq!(positions.len(), seq_len);
                    for (t, &pos) in positions.iter().enumerate() {
                        let base = t * dim;
                        for h in 0..self.num_heads {
                            let ho = h * hd;
                            rope.apply_head(&mut q_buf[base + ho..base + ho + hd], pos);
                            rope.apply_head(&mut k_buf[base + ho..base + ho + hd], pos);
                        }
                    }
                }

                for h in 0..self.num_heads {
                    let ho = h * hd;
                    sgemm_nt(
                        seq_len,
                        seq_len,
                        hd,
                        scale,
                        &q_buf[ho..],
                        dim,
                        &k_buf[ho..],
                        dim,
                        0.0,
                        &mut scores,
                        seq_len,
                    );
                    softmax_rows_inplace(&mut scores, seq_len);
                    sgemm_nn(
                        seq_len,
                        hd,
                        seq_len,
                        1.0,
                        &scores,
                        seq_len,
                        &v_buf[ho..],
                        dim,
                        0.0,
                        &mut attn_output[ho..],
                        dim,
                    );
                }
            }
        }

        self.proj.forward_batch_alloc(&attn_output, seq_len)
    }
}

#[inline]
fn softmax_rows_inplace(scores: &mut [f32], seq_len: usize) {
    for qi in 0..seq_len {
        let row = &mut scores[qi * seq_len..(qi + 1) * seq_len];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max_v).exp();
            sum += *v;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

/// Pre-Norm Transformer block shared across LeJEPA, I-JEPA, and V-JEPA 2.
pub struct JepaBlock {
    pub norm1: LayerNorm,
    pub attn: JepaAttention,
    pub norm2: LayerNorm,
    pub mlp_fc1: JepaLinear,
    pub mlp_fc2: JepaLinear,
}

impl JepaBlock {
    pub fn new_fused(embed_dim: usize, num_heads: usize, mlp_hidden: usize, eps: f32) -> Self {
        Self {
            norm1: LayerNorm::new(embed_dim, eps),
            attn: JepaAttention::new_fused(embed_dim, num_heads),
            norm2: LayerNorm::new(embed_dim, eps),
            mlp_fc1: JepaLinear::new(embed_dim, mlp_hidden),
            mlp_fc2: JepaLinear::new(mlp_hidden, embed_dim),
        }
    }

    pub fn new_split(embed_dim: usize, num_heads: usize, mlp_hidden: usize, eps: f32) -> Self {
        Self {
            norm1: LayerNorm::new(embed_dim, eps),
            attn: JepaAttention::new_split(embed_dim, num_heads),
            norm2: LayerNorm::new(embed_dim, eps),
            mlp_fc1: JepaLinear::new(embed_dim, mlp_hidden),
            mlp_fc2: JepaLinear::new(mlp_hidden, embed_dim),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let ln_bytes =
            (self.norm1.weight.len() + self.norm1.bias.len() + self.norm2.weight.len() + self.norm2.bias.len())
                * std::mem::size_of::<f32>();
        ln_bytes + self.attn.memory_bytes() + self.mlp_fc1.memory_bytes() + self.mlp_fc2.memory_bytes()
    }

    pub fn collect_linear_layers<'a>(
        &'a mut self,
        prefix: &str,
        out: &mut Vec<(String, &'a mut JepaLinear)>,
    ) {
        match &mut self.attn.qkv {
            JepaQkvProj::Fused(qkv) => out.push((format!("{prefix}.attn.qkv"), qkv)),
            JepaQkvProj::Split { query, key, value } => {
                out.push((format!("{prefix}.attn.query"), query));
                out.push((format!("{prefix}.attn.key"), key));
                out.push((format!("{prefix}.attn.value"), value));
            }
        }
        out.push((format!("{prefix}.attn.proj"), &mut self.attn.proj));
        out.push((format!("{prefix}.mlp.fc1"), &mut self.mlp_fc1));
        out.push((format!("{prefix}.mlp.fc2"), &mut self.mlp_fc2));
    }

    pub fn forward(
        &self,
        tokens: &mut [f32],
        seq_len: usize,
        embed_dim: usize,
        rope_3d: Option<(&Rope3d, &[(usize, usize, usize)])>,
    ) {
        // x = x + attn(norm1(x))
        let mut normed = tokens.to_vec();
        for t in 0..seq_len {
            self.norm1
                .forward(&mut normed[t * embed_dim..(t + 1) * embed_dim]);
        }
        let attn_out = self.attn.forward(&normed, seq_len, rope_3d);
        for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
            *x += a;
        }

        // x = x + fc2(gelu(fc1(norm2(x))))
        normed.copy_from_slice(tokens);
        for t in 0..seq_len {
            self.norm2
                .forward(&mut normed[t * embed_dim..(t + 1) * embed_dim]);
        }
        let mut hidden = self.mlp_fc1.forward_batch_alloc(&normed, seq_len);
        gelu_inplace(&mut hidden);
        let mlp_out = self.mlp_fc2.forward_batch_alloc(&hidden, seq_len);
        for (x, m) in tokens.iter_mut().zip(mlp_out.iter()) {
            *x += m;
        }
    }
}

// ===========================================================================
// 1. LeJepaModel (OK-AI/lejepa-vitb16-pretrain-in1k, model_type: "vitv2")
// ===========================================================================

/// 3-layer SIGReg Projector MLP (`backbone.cva_module_proj.mlp.{0,2,4}`):
/// `in_dim (768) -> hidden1 (2048) -> GELU -> hidden2 (2048) -> GELU -> out_dim (64)`.
pub struct SigRegProjector {
    pub fc0: JepaLinear,
    pub fc1: JepaLinear,
    pub fc2: JepaLinear,
}

impl SigRegProjector {
    pub fn new(in_dim: usize, hidden1: usize, hidden2: usize, out_dim: usize) -> Self {
        Self {
            fc0: JepaLinear::new(in_dim, hidden1),
            fc1: JepaLinear::new(hidden1, hidden2),
            fc2: JepaLinear::new(hidden2, out_dim),
        }
    }

    pub fn forward(&self, embed: &[f32]) -> Vec<f32> {
        self.forward_batch(embed, 1)
    }

    pub fn forward_batch(&self, embeds: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.fc0.forward_batch_alloc(embeds, n);
        gelu_inplace(&mut h);
        let mut h2 = self.fc1.forward_batch_alloc(&h, n);
        gelu_inplace(&mut h2);
        self.fc2.forward_batch_alloc(&h2, n)
    }

    pub fn memory_bytes(&self) -> usize {
        self.fc0.memory_bytes() + self.fc1.memory_bytes() + self.fc2.memory_bytes()
    }
}

/// Native LeJEPA Vision Transformer (`OK-AI/lejepa-vitb16-pretrain-in1k`).
pub struct LeJepaModel {
    pub config: LeJepaConfig,
    pub patch_embed: ViTPatchEmbed,
    pub cls_token: Vec<f32>,
    pub pos_embed: Vec<f32>,
    pub blocks: Vec<JepaBlock>,
    pub norm: LayerNorm,
    pub sigreg_proj: Option<SigRegProjector>,
}

impl LeJepaModel {
    pub fn new(config: LeJepaConfig) -> Self {
        let num_patches = config.num_patches();
        let embed_dim = config.embed_dim;
        let patch_embed = ViTPatchEmbed::new(
            config.in_channels,
            embed_dim,
            config.patch_size,
            config.image_size,
        );
        let cls_token = vec![0.0f32; embed_dim];
        let pos_embed = vec![0.0f32; (1 + num_patches) * embed_dim];
        let blocks = (0..config.depth)
            .map(|_| {
                JepaBlock::new_fused(
                    embed_dim,
                    config.num_heads,
                    config.mlp_hidden_dim,
                    config.layer_norm_eps,
                )
            })
            .collect();
        let norm = LayerNorm::new(embed_dim, config.layer_norm_eps);

        Self {
            config,
            patch_embed,
            cls_token,
            pos_embed,
            blocks,
            norm,
            sigreg_proj: None,
        }
    }

    /// Forward pass returning all final LayerNorm'd tokens `[1 + num_patches, embed_dim]`.
    /// Token `0` is CLS; tokens `1..=num_patches` are spatial patches.
    pub fn forward_tokens(&self, img_chw: &[f32]) -> Vec<f32> {
        let dim = self.config.embed_dim;
        let img_size = self.config.image_size;

        let patch_tokens = self.patch_embed.forward(img_chw, img_size, img_size);
        let num_patches = patch_tokens.len() / dim;
        let seq_len = 1 + num_patches;

        let mut tokens = vec![0.0f32; seq_len * dim];
        tokens[..dim].copy_from_slice(&self.cls_token);
        tokens[dim..].copy_from_slice(&patch_tokens);

        debug_assert_eq!(self.pos_embed.len(), tokens.len());
        for (t, &p) in tokens.iter_mut().zip(self.pos_embed.iter()) {
            *t += p;
        }

        for block in &self.blocks {
            block.forward(&mut tokens, seq_len, dim, None);
        }

        for t in 0..seq_len {
            self.norm.forward(&mut tokens[t * dim..(t + 1) * dim]);
        }

        tokens
    }

    /// Extract the final `[embed_dim]` CLS token representation.
    pub fn forward_cls(&self, img_chw: &[f32]) -> Vec<f32> {
        let tokens = self.forward_tokens(img_chw);
        tokens[..self.config.embed_dim].to_vec()
    }

    /// Extract the mean-pooled `[embed_dim]` representation across all spatial patch tokens
    /// (excluding the leading CLS token).
    pub fn forward_patch_mean(&self, img_chw: &[f32]) -> Vec<f32> {
        let tokens = self.forward_tokens(img_chw);
        let dim = self.config.embed_dim;
        let num_patches = (tokens.len() / dim).saturating_sub(1);
        mean_pool_tokens(&tokens[dim..], num_patches, dim)
    }

    /// Project a `[embed_dim]` representation through the 3-layer SIGReg Projector MLP (`-> [64]`).
    pub fn project_sigreg(&self, embed_768: &[f32]) -> Option<Vec<f32>> {
        self.sigreg_proj.as_ref().map(|p| p.forward(embed_768))
    }

    /// Project a batch `[n, embed_dim]` through the 3-layer SIGReg Projector MLP (`-> [n, 64]`).
    pub fn project_sigreg_batch(&self, embeds: &[f32], n: usize) -> Option<Vec<f32>> {
        self.sigreg_proj
            .as_ref()
            .map(|p| p.forward_batch(embeds, n))
    }

    fn non_linear_bytes(&self) -> usize {
        let pe = (self.patch_embed.proj.weight.len()
            + self.patch_embed.proj.bias.as_ref().map_or(0, |b| b.len())
            + self.cls_token.len()
            + self.pos_embed.len()
            + self.norm.weight.len()
            + self.norm.bias.len())
            * std::mem::size_of::<f32>();
        let block_lns: usize = self
            .blocks
            .iter()
            .map(|b| {
                (b.norm1.weight.len()
                    + b.norm1.bias.len()
                    + b.norm2.weight.len()
                    + b.norm2.bias.len())
                    * std::mem::size_of::<f32>()
            })
            .sum();
        pe + block_lns
    }

    /// Total parameter storage footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        let pe = (self.patch_embed.proj.weight.len()
            + self.patch_embed.proj.bias.as_ref().map_or(0, |b| b.len())
            + self.cls_token.len()
            + self.pos_embed.len()
            + self.norm.weight.len()
            + self.norm.bias.len())
            * std::mem::size_of::<f32>();
        let blocks: usize = self.blocks.iter().map(|b| b.memory_bytes()).sum();
        let proj = self.sigreg_proj.as_ref().map_or(0, |p| p.memory_bytes());
        pe + blocks + proj
    }

    /// Reference BF16 storage footprint (2 bytes per parameter across the entire model).
    pub fn bf16_memory_bytes(&self) -> usize {
        let mut params = self.patch_embed.proj.weight.len()
            + self.patch_embed.proj.bias.as_ref().map_or(0, |b| b.len())
            + self.cls_token.len()
            + self.pos_embed.len()
            + self.norm.weight.len()
            + self.norm.bias.len();
        for b in &self.blocks {
            params += b.norm1.weight.len()
                + b.norm1.bias.len()
                + b.norm2.weight.len()
                + b.norm2.bias.len()
                + b.attn.proj.num_weight_params()
                + b.attn.proj.out_features()
                + b.mlp_fc1.num_weight_params()
                + b.mlp_fc1.out_features()
                + b.mlp_fc2.num_weight_params()
                + b.mlp_fc2.out_features();
            match &b.attn.qkv {
                JepaQkvProj::Fused(l) => params += l.num_weight_params() + l.out_features(),
                JepaQkvProj::Split { query, key, value } => {
                    params += query.num_weight_params()
                        + query.out_features()
                        + key.num_weight_params()
                        + key.out_features()
                        + value.num_weight_params()
                        + value.out_features();
                }
            }
        }
        if let Some(ref p) = self.sigreg_proj {
            params += p.fc0.num_weight_params()
                + p.fc0.out_features()
                + p.fc1.num_weight_params()
                + p.fc1.out_features()
                + p.fc2.num_weight_params()
                + p.fc2.out_features();
        }
        params * 2
    }

    fn collect_linear_layers(&mut self) -> Vec<(String, &mut JepaLinear)> {
        let mut out = Vec::with_capacity(self.blocks.len() * 4 + 3);
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.collect_linear_layers(&format!("backbone.blocks.{i}"), &mut out);
        }
        if let Some(ref mut proj) = self.sigreg_proj {
            out.push(("backbone.cva_module_proj.mlp.0".into(), &mut proj.fc0));
            out.push(("backbone.cva_module_proj.mlp.2".into(), &mut proj.fc1));
            out.push(("backbone.cva_module_proj.mlp.4".into(), &mut proj.fc2));
        }
        out
    }

    pub fn quantize_e8(&mut self, bits: E8Bits) -> QuantizationReport {
        let bf16_bytes = self.bf16_memory_bytes();
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut total_params = 0usize;
        let mut linear_bytes = 0usize;
        let layers = self.collect_linear_layers();
        let num_layers = layers.len();
        for (_, l) in layers {
            total_params += l.num_weight_params();
            let (s, e) = l.quantize_e8_inplace(bits);
            sig += s;
            err += e;
            linear_bytes += l.memory_bytes();
        }
        let mem = self.memory_bytes();
        QuantizationReport {
            num_layers,
            total_linear_params: total_params,
            weight_sqnr_db: compute_sqnr_db(sig, err),
            total_memory_bytes: mem,
            bf16_baseline_bytes: bf16_bytes,
            compression_vs_bf16: bf16_bytes as f64 / mem.max(1) as f64,
            effective_bpw: (linear_bytes as f64 * 8.0 / total_params.max(1) as f64) as f32,
        }
    }

    pub fn quantize_leech(&mut self, bits: LeechBits, wy_rank: usize) -> QuantizationReport {
        let bf16_bytes = self.bf16_memory_bytes();
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut total_params = 0usize;
        let mut linear_bytes = 0usize;
        let layers = self.collect_linear_layers();
        let num_layers = layers.len();
        for (_, l) in layers {
            total_params += l.num_weight_params();
            let (s, e) = l.quantize_leech_inplace(bits, wy_rank);
            sig += s;
            err += e;
            linear_bytes += l.memory_bytes();
        }
        let mem = self.memory_bytes();
        QuantizationReport {
            num_layers,
            total_linear_params: total_params,
            weight_sqnr_db: compute_sqnr_db(sig, err),
            total_memory_bytes: mem,
            bf16_baseline_bytes: bf16_bytes,
            compression_vs_bf16: bf16_bytes as f64 / mem.max(1) as f64,
            effective_bpw: (linear_bytes as f64 * 8.0 / total_params.max(1) as f64) as f32,
        }
    }

    pub fn quantize_auto_mixed_leech(
        &mut self,
        target_bpw: f32,
        wy_rank: usize,
    ) -> MixedLeechStats {
        let non_lin = self.non_linear_bytes();
        let bf16_bytes = self.bf16_memory_bytes();
        let layers = self.collect_linear_layers();
        quantize_layers_auto_mixed_leech(
            layers,
            target_bpw,
            wy_rank,
            |ls| non_lin + ls.iter().map(|(_, l)| l.memory_bytes()).sum::<usize>(),
            bf16_bytes,
        )
    }
}

// ===========================================================================
// 2. IJepaModel (facebook/ijepa_vith14_1k, model_type: "ijepa")
// ===========================================================================

/// Native I-JEPA Vision Transformer (`facebook/ijepa_vith14_1k`, ViT-H/14, no CLS token).
pub struct IJepaModel {
    pub config: IJepaConfig,
    pub patch_embed: ViTPatchEmbed,
    pub pos_embed: Vec<f32>,
    pub blocks: Vec<JepaBlock>,
    pub norm: LayerNorm,
}

impl IJepaModel {
    pub fn new(config: IJepaConfig) -> Self {
        let num_patches = config.num_patches();
        let dim = config.hidden_size;
        let patch_embed = ViTPatchEmbed::new(
            config.in_channels,
            dim,
            config.patch_size,
            config.image_size,
        );
        let pos_embed = vec![0.0f32; num_patches * dim];
        let blocks = (0..config.num_hidden_layers)
            .map(|_| {
                JepaBlock::new_split(
                    dim,
                    config.num_attention_heads,
                    config.intermediate_size,
                    config.layer_norm_eps,
                )
            })
            .collect();
        let norm = LayerNorm::new(dim, config.layer_norm_eps);

        Self {
            config,
            patch_embed,
            pos_embed,
            blocks,
            norm,
        }
    }

    /// Forward pass returning all final LayerNorm'd patch tokens `[num_patches, hidden_size]`
    /// (e.g. `[256, 1280]` for ViT-H/14 @ 224×224).
    pub fn forward_tokens(&self, img_chw: &[f32]) -> Vec<f32> {
        let dim = self.config.hidden_size;
        let img_size = self.config.image_size;

        let mut tokens = self.patch_embed.forward(img_chw, img_size, img_size);
        let seq_len = tokens.len() / dim;

        debug_assert_eq!(self.pos_embed.len(), tokens.len());
        for (t, &p) in tokens.iter_mut().zip(self.pos_embed.iter()) {
            *t += p;
        }

        for block in &self.blocks {
            block.forward(&mut tokens, seq_len, dim, None);
        }

        for t in 0..seq_len {
            self.norm.forward(&mut tokens[t * dim..(t + 1) * dim]);
        }

        tokens
    }

    /// Mean-pooled `[hidden_size]` image representation over all patch tokens.
    pub fn forward_mean(&self, img_chw: &[f32]) -> Vec<f32> {
        let tokens = self.forward_tokens(img_chw);
        let dim = self.config.hidden_size;
        let seq_len = tokens.len() / dim;
        mean_pool_tokens(&tokens, seq_len, dim)
    }

    fn non_linear_bytes(&self) -> usize {
        let pe = (self.patch_embed.proj.weight.len()
            + self.patch_embed.proj.bias.as_ref().map_or(0, |b| b.len())
            + self.pos_embed.len()
            + self.norm.weight.len()
            + self.norm.bias.len())
            * std::mem::size_of::<f32>();
        let block_lns: usize = self
            .blocks
            .iter()
            .map(|b| {
                (b.norm1.weight.len()
                    + b.norm1.bias.len()
                    + b.norm2.weight.len()
                    + b.norm2.bias.len())
                    * std::mem::size_of::<f32>()
            })
            .sum();
        pe + block_lns
    }

    pub fn memory_bytes(&self) -> usize {
        let pe = (self.patch_embed.proj.weight.len()
            + self.patch_embed.proj.bias.as_ref().map_or(0, |b| b.len())
            + self.pos_embed.len()
            + self.norm.weight.len()
            + self.norm.bias.len())
            * std::mem::size_of::<f32>();
        let blocks: usize = self.blocks.iter().map(|b| b.memory_bytes()).sum();
        pe + blocks
    }

    pub fn bf16_memory_bytes(&self) -> usize {
        let mut params = self.patch_embed.proj.weight.len()
            + self.patch_embed.proj.bias.as_ref().map_or(0, |b| b.len())
            + self.pos_embed.len()
            + self.norm.weight.len()
            + self.norm.bias.len();
        for b in &self.blocks {
            params += b.norm1.weight.len()
                + b.norm1.bias.len()
                + b.norm2.weight.len()
                + b.norm2.bias.len()
                + b.attn.proj.num_weight_params()
                + b.attn.proj.out_features()
                + b.mlp_fc1.num_weight_params()
                + b.mlp_fc1.out_features()
                + b.mlp_fc2.num_weight_params()
                + b.mlp_fc2.out_features();
            if let JepaQkvProj::Split { query, key, value } = &b.attn.qkv {
                params += query.num_weight_params()
                    + query.out_features()
                    + key.num_weight_params()
                    + key.out_features()
                    + value.num_weight_params()
                    + value.out_features();
            }
        }
        params * 2
    }

    fn collect_linear_layers(&mut self) -> Vec<(String, &mut JepaLinear)> {
        let mut out = Vec::with_capacity(self.blocks.len() * 6);
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.collect_linear_layers(&format!("encoder.layer.{i}"), &mut out);
        }
        out
    }

    pub fn quantize_e8(&mut self, bits: E8Bits) -> QuantizationReport {
        let bf16_bytes = self.bf16_memory_bytes();
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut total_params = 0usize;
        let mut linear_bytes = 0usize;
        let layers = self.collect_linear_layers();
        let num_layers = layers.len();
        for (_, l) in layers {
            total_params += l.num_weight_params();
            let (s, e) = l.quantize_e8_inplace(bits);
            sig += s;
            err += e;
            linear_bytes += l.memory_bytes();
        }
        let mem = self.memory_bytes();
        QuantizationReport {
            num_layers,
            total_linear_params: total_params,
            weight_sqnr_db: compute_sqnr_db(sig, err),
            total_memory_bytes: mem,
            bf16_baseline_bytes: bf16_bytes,
            compression_vs_bf16: bf16_bytes as f64 / mem.max(1) as f64,
            effective_bpw: (linear_bytes as f64 * 8.0 / total_params.max(1) as f64) as f32,
        }
    }

    pub fn quantize_leech(&mut self, bits: LeechBits, wy_rank: usize) -> QuantizationReport {
        let bf16_bytes = self.bf16_memory_bytes();
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut total_params = 0usize;
        let mut linear_bytes = 0usize;
        let layers = self.collect_linear_layers();
        let num_layers = layers.len();
        for (_, l) in layers {
            total_params += l.num_weight_params();
            let (s, e) = l.quantize_leech_inplace(bits, wy_rank);
            sig += s;
            err += e;
            linear_bytes += l.memory_bytes();
        }
        let mem = self.memory_bytes();
        QuantizationReport {
            num_layers,
            total_linear_params: total_params,
            weight_sqnr_db: compute_sqnr_db(sig, err),
            total_memory_bytes: mem,
            bf16_baseline_bytes: bf16_bytes,
            compression_vs_bf16: bf16_bytes as f64 / mem.max(1) as f64,
            effective_bpw: (linear_bytes as f64 * 8.0 / total_params.max(1) as f64) as f32,
        }
    }

    pub fn quantize_auto_mixed_leech(
        &mut self,
        target_bpw: f32,
        wy_rank: usize,
    ) -> MixedLeechStats {
        let non_lin = self.non_linear_bytes();
        let bf16_bytes = self.bf16_memory_bytes();
        let layers = self.collect_linear_layers();
        quantize_layers_auto_mixed_leech(
            layers,
            target_bpw,
            wy_rank,
            |ls| non_lin + ls.iter().map(|(_, l)| l.memory_bytes()).sum::<usize>(),
            bf16_bytes,
        )
    }
}

// ===========================================================================
// 3. VJepa2Model (facebook/vjepa2-vitl-fpc64-256 & vjepa2-vitg-fpc64-256)
// ===========================================================================

/// 3D Tubelet Patch Embedding matching PyTorch `nn.Conv3d` with
/// `kernel_size = stride = (tubelet_size, patch_size, patch_size)`.
///
/// Weight layout: `[out_channels, in_channels, tubelet_size, patch_size, patch_size]`.
pub struct PatchEmbed3d {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub out_channels: usize,
    pub in_channels: usize,
    pub tubelet_size: usize,
    pub patch_size: usize,
}

impl PatchEmbed3d {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        tubelet_size: usize,
        patch_size: usize,
    ) -> Self {
        let kernel_elems = in_channels * tubelet_size * patch_size * patch_size;
        Self {
            weight: vec![0.0f32; out_channels * kernel_elems],
            bias: vec![0.0f32; out_channels],
            out_channels,
            in_channels,
            tubelet_size,
            patch_size,
        }
    }

    #[inline]
    pub fn kernel_elems(&self) -> usize {
        self.in_channels * self.tubelet_size * self.patch_size * self.patch_size
    }

    pub fn memory_bytes(&self) -> usize {
        (self.weight.len() + self.bias.len()) * std::mem::size_of::<f32>()
    }

    /// Forward pass on a video clip `[T, C, H, W]` -> `(tokens [N, out_channels], grid_t, grid_h, grid_w)`.
    ///
    /// Uses im2col + BLAS-3 `sgemm_nt` matching PyTorch `Conv3d` layout exactly.
    pub fn forward(
        &self,
        video_tchw: &[f32],
        num_frames: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        let c = self.in_channels;
        let ts = self.tubelet_size;
        let ps = self.patch_size;
        assert!(
            num_frames >= ts && num_frames % ts == 0,
            "num_frames ({num_frames}) must be a positive multiple of tubelet_size ({ts})"
        );
        assert!(
            h >= ps && h % ps == 0 && w >= ps && w % ps == 0,
            "spatial dims ({h}x{w}) must be positive multiples of patch_size ({ps})"
        );
        assert_eq!(video_tchw.len(), num_frames * c * h * w);

        let grid_t = num_frames / ts;
        let grid_h = h / ps;
        let grid_w = w / ps;
        let n_tokens = grid_t * grid_h * grid_w;
        let k = self.kernel_elems();

        let mut cols = vec![0.0f32; n_tokens * k];
        for gt in 0..grid_t {
            for gy in 0..grid_h {
                for gx in 0..grid_w {
                    let tok = (gt * grid_h + gy) * grid_w + gx;
                    let dst = &mut cols[tok * k..(tok + 1) * k];
                    let mut idx = 0usize;
                    for ch in 0..c {
                        for kt in 0..ts {
                            let frame = gt * ts + kt;
                            let frame_ch_base = (frame * c + ch) * h * w;
                            for kh in 0..ps {
                                let row_base = frame_ch_base + (gy * ps + kh) * w + gx * ps;
                                dst[idx..idx + ps].copy_from_slice(&video_tchw[row_base..row_base + ps]);
                                idx += ps;
                            }
                        }
                    }
                }
            }
        }

        let mut tokens = vec![0.0f32; n_tokens * self.out_channels];
        sgemm_nt(
            n_tokens,
            self.out_channels,
            k,
            1.0,
            &cols,
            k,
            &self.weight,
            k,
            0.0,
            &mut tokens,
            self.out_channels,
        );
        add_bias_rows(&mut tokens, n_tokens, &self.bias);
        (tokens, grid_t, grid_h, grid_w)
    }
}

/// Meta's real 12-layer V-JEPA 2 Spatiotemporal Predictor (`predictor.*`).
pub struct VJepa2Predictor {
    /// Linear projection `hidden_size -> pred_hidden_size` (`predictor.embeddings.predictor_embeddings`).
    pub embeddings: JepaLinear,
    /// Learnable mask tokens `[pred_num_mask_tokens][pred_hidden_size]` (`predictor.embeddings.mask_tokens`).
    /// Index `0` is the active trained mask token in public V-JEPA 2 checkpoints.
    pub mask_tokens: Vec<Vec<f32>>,
    /// 12 3D-RoPE Transformer blocks (`predictor.layer.{0..12}`).
    pub blocks: Vec<JepaBlock>,
    /// Final predictor LayerNorm (`predictor.layernorm`).
    pub norm: LayerNorm,
    /// Output projection `pred_hidden_size -> hidden_size` (`predictor.proj`).
    pub proj: JepaLinear,
    /// 3D RoPE for predictor attention (`head_dim = 32 -> 10 + 10 + 10 + 2`).
    pub rope: Rope3d,
    pub pred_hidden_size: usize,
    pub out_hidden_size: usize,
}

impl VJepa2Predictor {
    pub fn new(config: &VJepa2Config, rope_convention: Rope3dConvention) -> Self {
        let pdim = config.pred_hidden_size;
        let hdim = config.hidden_size;
        let head_dim = pdim / config.pred_num_attention_heads;
        let blocks = (0..config.pred_num_hidden_layers)
            .map(|_| {
                JepaBlock::new_split(
                    pdim,
                    config.pred_num_attention_heads,
                    config.pred_intermediate_size,
                    config.layer_norm_eps,
                )
            })
            .collect();
        Self {
            embeddings: JepaLinear::new(hdim, pdim),
            mask_tokens: vec![vec![0.0f32; pdim]; config.pred_num_mask_tokens.max(1)],
            blocks,
            norm: LayerNorm::new(pdim, config.layer_norm_eps),
            proj: JepaLinear::new(pdim, hdim),
            rope: Rope3d::new(head_dim, 10000.0, rope_convention),
            pred_hidden_size: pdim,
            out_hidden_size: hdim,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let mask_bytes: usize = self
            .mask_tokens
            .iter()
            .map(|m| m.len() * std::mem::size_of::<f32>())
            .sum();
        let ln_bytes =
            (self.norm.weight.len() + self.norm.bias.len()) * std::mem::size_of::<f32>();
        let blocks: usize = self.blocks.iter().map(|b| b.memory_bytes()).sum();
        mask_bytes + ln_bytes + self.embeddings.memory_bytes() + self.proj.memory_bytes() + blocks
    }

    pub fn non_linear_bytes(&self) -> usize {
        let mask_bytes: usize = self
            .mask_tokens
            .iter()
            .map(|m| m.len() * std::mem::size_of::<f32>())
            .sum();
        let ln_bytes =
            (self.norm.weight.len() + self.norm.bias.len()) * std::mem::size_of::<f32>();
        let block_lns: usize = self
            .blocks
            .iter()
            .map(|b| {
                (b.norm1.weight.len()
                    + b.norm1.bias.len()
                    + b.norm2.weight.len()
                    + b.norm2.bias.len())
                    * std::mem::size_of::<f32>()
            })
            .sum();
        mask_bytes + ln_bytes + block_lns
    }

    pub fn collect_linear_layers<'a>(&'a mut self, out: &mut Vec<(String, &'a mut JepaLinear)>) {
        out.push((
            "predictor.embeddings.predictor_embeddings".into(),
            &mut self.embeddings,
        ));
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.collect_linear_layers(&format!("predictor.layer.{i}"), out);
        }
        out.push(("predictor.proj".into(), &mut self.proj));
    }

    /// Predict representations at `target_pos_3d` given encoded `context_tokens` at `context_pos_3d`.
    ///
    /// Matches HF `VJEPA2Predictor::forward`:
    /// 1. Project context tokens `[N_ctx, hidden_size] -> [N_ctx, pred_hidden_size]`.
    /// 2. Append `N_tgt` copies of `mask_tokens[0]`.
    /// 3. Sort tokens by `(t, y, x)` spatiotemporal order and run 12 3D-RoPE predictor blocks.
    /// 4. Unsort to extract the `N_tgt` target tokens, apply `predictor.layernorm`, and project
    ///    through `predictor.proj` (`pred_hidden_size -> hidden_size`).
    pub fn predict_masked(
        &self,
        context_tokens: &[f32],
        context_pos_3d: &[(usize, usize, usize)],
        target_pos_3d: &[(usize, usize, usize)],
    ) -> Vec<f32> {
        let n_ctx = context_pos_3d.len();
        let n_tgt = target_pos_3d.len();
        assert_eq!(context_tokens.len(), n_ctx * self.out_hidden_size);
        if n_tgt == 0 {
            return Vec::new();
        }
        let pdim = self.pred_hidden_size;
        let ctx_proj = self.embeddings.forward_batch_alloc(context_tokens, n_ctx);
        let mask_tok = &self.mask_tokens[0];

        let total = n_ctx + n_tgt;
        // Build combined (pos, orig_index) and sort by (t, y, x) matching HF `torch.argsort(masks)`.
        let mut order: Vec<(usize, (usize, usize, usize))> = Vec::with_capacity(total);
        for (i, &p) in context_pos_3d.iter().enumerate() {
            order.push((i, p));
        }
        for (i, &p) in target_pos_3d.iter().enumerate() {
            order.push((n_ctx + i, p));
        }
        order.sort_by_key(|&(_, pos)| pos);

        let mut tokens = vec![0.0f32; total * pdim];
        let mut sorted_pos = Vec::with_capacity(total);
        let mut tgt_sorted_slot = vec![0usize; n_tgt];

        for (slot, &(orig_idx, pos)) in order.iter().enumerate() {
            sorted_pos.push(pos);
            let dst = &mut tokens[slot * pdim..(slot + 1) * pdim];
            if orig_idx < n_ctx {
                dst.copy_from_slice(&ctx_proj[orig_idx * pdim..(orig_idx + 1) * pdim]);
            } else {
                dst.copy_from_slice(mask_tok);
                tgt_sorted_slot[orig_idx - n_ctx] = slot;
            }
        }

        for block in &self.blocks {
            block.forward(&mut tokens, total, pdim, Some((&self.rope, &sorted_pos)));
        }

        // Gather target tokens in caller's original `target_pos_3d` order and apply final LayerNorm.
        let mut tgt_hidden = vec![0.0f32; n_tgt * pdim];
        for (ti, &slot) in tgt_sorted_slot.iter().enumerate() {
            let dst = &mut tgt_hidden[ti * pdim..(ti + 1) * pdim];
            dst.copy_from_slice(&tokens[slot * pdim..(slot + 1) * pdim]);
            self.norm.forward(dst);
        }

        self.proj.forward_batch_alloc(&tgt_hidden, n_tgt)
    }
}

/// Native V-JEPA 2 Video World Model (`facebook/vjepa2-vitl-fpc64-256` & `vjepa2-vitg-fpc64-256`).
pub struct VJepa2Model {
    pub config: VJepa2Config,
    pub patch_embed: PatchEmbed3d,
    pub blocks: Vec<JepaBlock>,
    pub norm: LayerNorm,
    pub rope: Rope3d,
    pub predictor: VJepa2Predictor,
}

impl VJepa2Model {
    pub fn new(config: VJepa2Config) -> Self {
        Self::new_with_rope_convention(config, Rope3dConvention::default())
    }

    pub fn new_with_rope_convention(config: VJepa2Config, convention: Rope3dConvention) -> Self {
        let dim = config.hidden_size;
        let head_dim = dim / config.num_attention_heads;
        let patch_embed = PatchEmbed3d::new(
            config.in_channels,
            dim,
            config.tubelet_size,
            config.patch_size,
        );
        let blocks = (0..config.num_hidden_layers)
            .map(|_| {
                JepaBlock::new_split(
                    dim,
                    config.num_attention_heads,
                    config.intermediate_size,
                    config.layer_norm_eps,
                )
            })
            .collect();
        let norm = LayerNorm::new(dim, config.layer_norm_eps);
        let rope = Rope3d::new(head_dim, 10000.0, convention);
        let predictor = VJepa2Predictor::new(&config, convention);

        Self {
            config,
            patch_embed,
            blocks,
            norm,
            rope,
            predictor,
        }
    }

    /// Update 3D RoPE convention on both encoder and predictor.
    pub fn set_rope_convention(&mut self, convention: Rope3dConvention) {
        self.rope.convention = convention;
        self.predictor.rope.convention = convention;
    }

    /// Encode a video clip `[T, 3, H, W]` (`T >= 2`, even) into final LayerNorm'd
    /// spatiotemporal tokens `[grid_t * grid_h * grid_w, hidden_size]`.
    pub fn forward_video_tokens(
        &self,
        video_tchw: &[f32],
        num_frames: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        let dim = self.config.hidden_size;
        let (mut tokens, grid_t, grid_h, grid_w) =
            self.patch_embed.forward(video_tchw, num_frames, h, w);
        let seq_len = grid_t * grid_h * grid_w;

        let mut positions = Vec::with_capacity(seq_len);
        for t in 0..grid_t {
            for y in 0..grid_h {
                for x in 0..grid_w {
                    positions.push((t, y, x));
                }
            }
        }

        for block in &self.blocks {
            block.forward(&mut tokens, seq_len, dim, Some((&self.rope, &positions)));
        }

        for s in 0..seq_len {
            self.norm.forward(&mut tokens[s * dim..(s + 1) * dim]);
        }

        (tokens, grid_t, grid_h, grid_w)
    }

    /// Encode a single `[3, H, W]` image by duplicating it to `T = tubelet_size` (`2`) frames,
    /// matching Hugging Face `VJEPA2` single-image mode.
    pub fn forward_image_tokens(&self, img_chw: &[f32]) -> Vec<f32> {
        let h = self.config.image_size;
        let w = self.config.image_size;
        let ts = self.config.tubelet_size;
        assert_eq!(img_chw.len(), self.config.in_channels * h * w);
        let mut video = Vec::with_capacity(img_chw.len() * ts);
        for _ in 0..ts {
            video.extend_from_slice(img_chw);
        }
        let (tokens, _, _, _) = self.forward_video_tokens(&video, ts, h, w);
        tokens
    }

    /// Mean-pooled `[hidden_size]` representation of a single `[3, H, W]` image.
    pub fn forward_image_mean(&self, img_chw: &[f32]) -> Vec<f32> {
        let tokens = self.forward_image_tokens(img_chw);
        let dim = self.config.hidden_size;
        let seq_len = tokens.len() / dim;
        mean_pool_tokens(&tokens, seq_len, dim)
    }

    /// Run Meta's real 12-layer V-JEPA 2 Predictor to predict latent representations at
    /// `target_pos_3d` given encoded `context_tokens` at `context_pos_3d`.
    pub fn predict_masked(
        &self,
        context_tokens: &[f32],
        context_pos_3d: &[(usize, usize, usize)],
        target_pos_3d: &[(usize, usize, usize)],
    ) -> Vec<f32> {
        self.predictor
            .predict_masked(context_tokens, context_pos_3d, target_pos_3d)
    }

    fn non_linear_bytes(&self) -> usize {
        let enc_other = self.patch_embed.memory_bytes()
            + (self.norm.weight.len() + self.norm.bias.len()) * std::mem::size_of::<f32>();
        let enc_lns: usize = self
            .blocks
            .iter()
            .map(|b| {
                (b.norm1.weight.len()
                    + b.norm1.bias.len()
                    + b.norm2.weight.len()
                    + b.norm2.bias.len())
                    * std::mem::size_of::<f32>()
            })
            .sum();
        enc_other + enc_lns + self.predictor.non_linear_bytes()
    }

    pub fn memory_bytes(&self) -> usize {
        let enc_other = self.patch_embed.memory_bytes()
            + (self.norm.weight.len() + self.norm.bias.len()) * std::mem::size_of::<f32>();
        let enc_blocks: usize = self.blocks.iter().map(|b| b.memory_bytes()).sum();
        enc_other + enc_blocks + self.predictor.memory_bytes()
    }

    pub fn bf16_memory_bytes(&self) -> usize {
        let mut params = self.patch_embed.weight.len()
            + self.patch_embed.bias.len()
            + self.norm.weight.len()
            + self.norm.bias.len()
            + self.predictor.mask_tokens.iter().map(|m| m.len()).sum::<usize>()
            + self.predictor.norm.weight.len()
            + self.predictor.norm.bias.len()
            + self.predictor.embeddings.num_weight_params()
            + self.predictor.embeddings.out_features()
            + self.predictor.proj.num_weight_params()
            + self.predictor.proj.out_features();

        for b in self.blocks.iter().chain(self.predictor.blocks.iter()) {
            params += b.norm1.weight.len()
                + b.norm1.bias.len()
                + b.norm2.weight.len()
                + b.norm2.bias.len()
                + b.attn.proj.num_weight_params()
                + b.attn.proj.out_features()
                + b.mlp_fc1.num_weight_params()
                + b.mlp_fc1.out_features()
                + b.mlp_fc2.num_weight_params()
                + b.mlp_fc2.out_features();
            if let JepaQkvProj::Split { query, key, value } = &b.attn.qkv {
                params += query.num_weight_params()
                    + query.out_features()
                    + key.num_weight_params()
                    + key.out_features()
                    + value.num_weight_params()
                    + value.out_features();
            }
        }
        params * 2
    }

    fn collect_linear_layers(&mut self) -> Vec<(String, &mut JepaLinear)> {
        let mut out =
            Vec::with_capacity(self.blocks.len() * 6 + self.predictor.blocks.len() * 6 + 2);
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.collect_linear_layers(&format!("encoder.layer.{i}"), &mut out);
        }
        self.predictor.collect_linear_layers(&mut out);
        out
    }

    pub fn quantize_e8(&mut self, bits: E8Bits) -> QuantizationReport {
        let bf16_bytes = self.bf16_memory_bytes();
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut total_params = 0usize;
        let mut linear_bytes = 0usize;
        let layers = self.collect_linear_layers();
        let num_layers = layers.len();
        for (_, l) in layers {
            total_params += l.num_weight_params();
            let (s, e) = l.quantize_e8_inplace(bits);
            sig += s;
            err += e;
            linear_bytes += l.memory_bytes();
        }
        let mem = self.memory_bytes();
        QuantizationReport {
            num_layers,
            total_linear_params: total_params,
            weight_sqnr_db: compute_sqnr_db(sig, err),
            total_memory_bytes: mem,
            bf16_baseline_bytes: bf16_bytes,
            compression_vs_bf16: bf16_bytes as f64 / mem.max(1) as f64,
            effective_bpw: (linear_bytes as f64 * 8.0 / total_params.max(1) as f64) as f32,
        }
    }

    pub fn quantize_leech(&mut self, bits: LeechBits, wy_rank: usize) -> QuantizationReport {
        let bf16_bytes = self.bf16_memory_bytes();
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut total_params = 0usize;
        let mut linear_bytes = 0usize;
        let layers = self.collect_linear_layers();
        let num_layers = layers.len();
        for (_, l) in layers {
            total_params += l.num_weight_params();
            let (s, e) = l.quantize_leech_inplace(bits, wy_rank);
            sig += s;
            err += e;
            linear_bytes += l.memory_bytes();
        }
        let mem = self.memory_bytes();
        QuantizationReport {
            num_layers,
            total_linear_params: total_params,
            weight_sqnr_db: compute_sqnr_db(sig, err),
            total_memory_bytes: mem,
            bf16_baseline_bytes: bf16_bytes,
            compression_vs_bf16: bf16_bytes as f64 / mem.max(1) as f64,
            effective_bpw: (linear_bytes as f64 * 8.0 / total_params.max(1) as f64) as f32,
        }
    }

    pub fn quantize_auto_mixed_leech(
        &mut self,
        target_bpw: f32,
        wy_rank: usize,
    ) -> MixedLeechStats {
        let non_lin = self.non_linear_bytes();
        let bf16_bytes = self.bf16_memory_bytes();
        let layers = self.collect_linear_layers();
        quantize_layers_auto_mixed_leech(
            layers,
            target_bpw,
            wy_rank,
            |ls| non_lin + ls.iter().map(|(_, l)| l.memory_bytes()).sum::<usize>(),
            bf16_bytes,
        )
    }
}

/// Unified JEPA model handle returned by [`crate::weight::load_jepa_from_dir`].
pub enum JepaModel {
    LeJepa(LeJepaModel),
    IJepa(IJepaModel),
    VJepa2(VJepa2Model),
}

impl JepaModel {
    pub fn image_size(&self) -> usize {
        match self {
            Self::LeJepa(m) => m.config.image_size,
            Self::IJepa(m) => m.config.image_size,
            Self::VJepa2(m) => m.config.image_size,
        }
    }

    pub fn embed_dim(&self) -> usize {
        match self {
            Self::LeJepa(m) => m.config.embed_dim,
            Self::IJepa(m) => m.config.hidden_size,
            Self::VJepa2(m) => m.config.hidden_size,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::LeJepa(m) => m.memory_bytes(),
            Self::IJepa(m) => m.memory_bytes(),
            Self::VJepa2(m) => m.memory_bytes(),
        }
    }

    pub fn bf16_memory_bytes(&self) -> usize {
        match self {
            Self::LeJepa(m) => m.bf16_memory_bytes(),
            Self::IJepa(m) => m.bf16_memory_bytes(),
            Self::VJepa2(m) => m.bf16_memory_bytes(),
        }
    }

    pub fn quantize_e8(&mut self, bits: E8Bits) -> QuantizationReport {
        match self {
            Self::LeJepa(m) => m.quantize_e8(bits),
            Self::IJepa(m) => m.quantize_e8(bits),
            Self::VJepa2(m) => m.quantize_e8(bits),
        }
    }

    pub fn quantize_leech(&mut self, bits: LeechBits, wy_rank: usize) -> QuantizationReport {
        match self {
            Self::LeJepa(m) => m.quantize_leech(bits, wy_rank),
            Self::IJepa(m) => m.quantize_leech(bits, wy_rank),
            Self::VJepa2(m) => m.quantize_leech(bits, wy_rank),
        }
    }

    pub fn quantize_auto_mixed_leech(
        &mut self,
        target_bpw: f32,
        wy_rank: usize,
    ) -> MixedLeechStats {
        match self {
            Self::LeJepa(m) => m.quantize_auto_mixed_leech(target_bpw, wy_rank),
            Self::IJepa(m) => m.quantize_auto_mixed_leech(target_bpw, wy_rank),
            Self::VJepa2(m) => m.quantize_auto_mixed_leech(target_bpw, wy_rank),
        }
    }
}

/// Mean-pool `[count, dim]` flattened tokens into `[dim]`.
pub fn mean_pool_tokens(tokens: &[f32], count: usize, dim: usize) -> Vec<f32> {
    if count == 0 || dim == 0 {
        return vec![0.0f32; dim];
    }
    let mut mean = vec![0.0f32; dim];
    for t in 0..count {
        let row = &tokens[t * dim..(t + 1) * dim];
        for (m, &v) in mean.iter_mut().zip(row.iter()) {
            *m += v;
        }
    }
    let inv = 1.0 / (count as f32);
    for m in &mut mean {
        *m *= inv;
    }
    mean
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    fn init_linear(lin: &mut JepaLinear, rng: &mut TestRng, scale: f32) {
        let lb = lin.as_dense_mut().unwrap();
        let out_f = lb.out_features();
        let in_f = lb.in_features();
        let mut row = vec![0.0f32; in_f];
        for r in 0..out_f {
            for v in &mut row {
                *v = rng.next_f32() * scale;
            }
            lb.weights.set_weights(r, &row);
            lb.bias[r] = rng.next_f32() * 0.05;
        }
    }

    fn init_block(blk: &mut JepaBlock, rng: &mut TestRng, scale: f32) {
        match &mut blk.attn.qkv {
            JepaQkvProj::Fused(qkv) => init_linear(qkv, rng, scale),
            JepaQkvProj::Split { query, key, value } => {
                init_linear(query, rng, scale);
                init_linear(key, rng, scale);
                init_linear(value, rng, scale);
            }
        }
        init_linear(&mut blk.attn.proj, rng, scale);
        init_linear(&mut blk.mlp_fc1, rng, scale);
        init_linear(&mut blk.mlp_fc2, rng, scale);
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let denom = (na * nb).sqrt();
        if denom > 1e-12 {
            (dot / denom) as f32
        } else {
            0.0
        }
    }

    #[test]
    fn test_jepa_linear_quantization_and_wy_parity() {
        let mut rng = TestRng(0x1234_5678_9ABC_DEF0);
        let (in_f, out_f) = (128, 96);
        let mut dense = JepaLinear::new(in_f, out_f);
        init_linear(&mut dense, &mut rng, 0.2);

        // Add channel outliers so Compact WY has real spikes to align
        {
            let lb = dense.as_dense_mut().unwrap();
            for r in 0..out_f {
                let row = lb.weights.get_weights_mut(r);
                row[7] += 2.5 * rng.next_f32();
                row[63] -= 2.0 * rng.next_f32();
            }
        }

        // Test both tiny batch (seq_len=2, SIMD dot path) and large batch (seq_len=16, BLAS path)
        for &seq_len in &[2usize, 16usize] {
            let x: Vec<f32> = (0..seq_len * in_f).map(|_| rng.next_f32()).collect();
            let y_ref = dense.forward_batch_alloc(&x, seq_len);

            // E8 3-bit
            let (w_orig, b_orig) = dense.to_f32_weights_and_bias();
            let mut lin_e8 = JepaLinear::new(in_f, out_f);
            {
                let lb = lin_e8.as_dense_mut().unwrap();
                for r in 0..out_f {
                    lb.weights.set_weights(r, &w_orig[r * in_f..(r + 1) * in_f]);
                }
                lb.bias.copy_from_slice(&b_orig);
            }
            let (sig, err) = lin_e8.quantize_e8_inplace(E8Bits::Bit3);
            let sqnr_e8 = compute_sqnr_db(sig, err);
            let y_e8 = lin_e8.forward_batch_alloc(&x, seq_len);
            let cos_e8 = cosine_sim(&y_ref, &y_e8);
            assert!(sqnr_e8 > 14.0, "E8 3-bit SQNR too low: {sqnr_e8:.2} dB");
            assert!(cos_e8 > 0.96, "E8 3-bit output cosine too low: {cos_e8:.4}");

            // Leech 2.5-bit + Compact WY rank 8
            let mut lin_leech = JepaLinear::new(in_f, out_f);
            {
                let lb = lin_leech.as_dense_mut().unwrap();
                for r in 0..out_f {
                    lb.weights.set_weights(r, &w_orig[r * in_f..(r + 1) * in_f]);
                }
                lb.bias.copy_from_slice(&b_orig);
            }
            let (sig_l, err_l) = lin_leech.quantize_leech_inplace(LeechBits::Bit2_5, 8);
            let sqnr_leech = compute_sqnr_db(sig_l, err_l);
            let y_leech = lin_leech.forward_batch_alloc(&x, seq_len);

            // First verify exact algebraic parity between Leech+WY forward and reconstructed dense weights!
            let (w_hat, b_hat) = lin_leech.to_f32_weights_and_bias();
            let mut y_check = vec![0.0f32; seq_len * out_f];
            sgemm_nt(
                seq_len, out_f, in_f, 1.0, &x, in_f, &w_hat, in_f, 0.0, &mut y_check, out_f,
            );
            add_bias_rows(&mut y_check, seq_len, &b_hat);
            let max_diff = y_leech
                .iter()
                .zip(y_check.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "Leech+WY forward diverged from reconstructed dense weights (seq_len={seq_len}): max_diff={max_diff}"
            );

            let cos_leech = cosine_sim(&y_ref, &y_leech);
            assert!(
                sqnr_leech > 12.0,
                "Leech 2.5b+WY SQNR too low: {sqnr_leech:.2} dB"
            );
            assert!(
                cos_leech > 0.94,
                "Leech 2.5b+WY output cosine too low (seq_len={seq_len}, sqnr={sqnr_leech:.2}dB): {cos_leech:.4}"
            );
        }
    }

    #[test]
    fn test_lejepa_synthetic_forward_sigreg_and_quant() {
        let mut rng = TestRng(0xA1B2_C3D4_E5F6_0718);
        let cfg = LeJepaConfig {
            image_size: 16,
            patch_size: 8,
            in_channels: 3,
            embed_dim: 96,
            depth: 2,
            num_heads: 3,
            mlp_hidden_dim: 192,
            num_register_tokens: 0,
            layer_norm_eps: 1e-6,
        };
        let mut model = LeJepaModel::new(cfg);
        for v in &mut model.patch_embed.proj.weight {
            *v = rng.next_f32() * 0.1;
        }
        for v in &mut model.cls_token {
            *v = rng.next_f32() * 0.5;
        }
        for v in &mut model.pos_embed {
            *v = rng.next_f32() * 0.5;
        }
        for b in &mut model.blocks {
            init_block(b, &mut rng, 0.06);
        }
        let mut proj = SigRegProjector::new(96, 128, 128, 64);
        init_linear(&mut proj.fc0, &mut rng, 0.06);
        init_linear(&mut proj.fc1, &mut rng, 0.06);
        init_linear(&mut proj.fc2, &mut rng, 0.06);
        model.sigreg_proj = Some(proj);

        let img: Vec<f32> = (0..3 * 16 * 16).map(|_| rng.next_f32()).collect();
        let tokens = model.forward_tokens(&img);
        assert_eq!(tokens.len(), (1 + 4) * 96);
        assert!(tokens.iter().all(|v| v.is_finite()));

        let cls_ref = model.forward_cls(&img);
        let mean_ref = model.forward_patch_mean(&img);
        assert_eq!(cls_ref.len(), 96);
        assert_eq!(mean_ref.len(), 96);

        let sigreg_ref = model.project_sigreg(&cls_ref).expect("SIGReg projector");
        assert_eq!(sigreg_ref.len(), 64);
        assert!(sigreg_ref.iter().all(|v| v.is_finite()));

        let fp32_mem = model.memory_bytes();
        let stats = model.quantize_auto_mixed_leech(2.2, 4);
        assert!(stats.realized_bpw <= 2.25);
        assert!(stats.total_memory_bytes < fp32_mem / 3);
        assert!(stats.weight_sqnr_db > 8.0);

        let cls_q = model.forward_cls(&img);
        let cos = cosine_sim(&cls_ref, &cls_q);
        assert!(cos > 0.90, "LeJEPA auto-mixed Leech CLS cosine={cos:.4}");
    }

    #[test]
    fn test_ijepa_synthetic_forward_no_cls_and_quant() {
        let mut rng = TestRng(0x55AA_33CC_11EE_7799);
        let cfg = IJepaConfig {
            image_size: 16,
            patch_size: 8,
            in_channels: 3,
            hidden_size: 96,
            num_hidden_layers: 2,
            num_attention_heads: 3,
            intermediate_size: 192,
            layer_norm_eps: 1e-6,
        };
        let mut model = IJepaModel::new(cfg);
        for v in &mut model.patch_embed.proj.weight {
            *v = rng.next_f32() * 0.1;
        }
        for v in &mut model.pos_embed {
            *v = rng.next_f32() * 0.5;
        }
        for b in &mut model.blocks {
            init_block(b, &mut rng, 0.06);
        }

        let img: Vec<f32> = (0..3 * 16 * 16).map(|_| rng.next_f32()).collect();
        let tokens = model.forward_tokens(&img);
        // No CLS token: strictly 2x2 = 4 patches
        assert_eq!(tokens.len(), 4 * 96);
        assert!(tokens.iter().all(|v| v.is_finite()));

        let mean_ref = model.forward_mean(&img);
        assert_eq!(mean_ref.len(), 96);

        let rep = model.quantize_leech(LeechBits::Bit2_5, 4);
        assert!(
            rep.compression_vs_bf16 > 2.0,
            "tiny 2L I-JEPA compression_vs_bf16={:.2}",
            rep.compression_vs_bf16
        );
        assert!(rep.weight_sqnr_db > 10.0);

        let mean_q = model.forward_mean(&img);
        let cos = cosine_sim(&mean_ref, &mean_q);
        assert!(cos > 0.92, "I-JEPA Leech 2.5b+WY cosine={cos:.4}");
    }

    #[test]
    fn test_vjepa2_synthetic_tubelet_3drope_predictor_and_quant() {
        let mut rng = TestRng(0xDEAD_C0DE_CAFE_BABE);
        let cfg = VJepa2Config {
            image_size: 16,
            crop_size: 16,
            patch_size: 8,
            tubelet_size: 2,
            in_channels: 3,
            frames_per_clip: 4,
            hidden_size: 96,
            num_hidden_layers: 2,
            num_attention_heads: 3, // head_dim = 32 -> d=10, h=10, w=10, unrot=2
            intermediate_size: 192,
            layer_norm_eps: 1e-6,
            pred_hidden_size: 48,
            pred_num_hidden_layers: 2,
            pred_num_attention_heads: 2, // head_dim = 24 -> d=8, h=8, w=8
            pred_intermediate_size: 96,
            pred_num_mask_tokens: 10,
        };
        let mut model = VJepa2Model::new(cfg);
        assert_eq!(model.rope.d_dim, 10);
        assert_eq!(model.rope.h_dim, 10);
        assert_eq!(model.rope.w_dim, 10);
        assert_eq!(model.predictor.rope.d_dim, 8);

        for v in &mut model.patch_embed.weight {
            *v = rng.next_f32() * 0.1;
        }
        for b in &mut model.blocks {
            init_block(b, &mut rng, 0.06);
        }
        init_linear(&mut model.predictor.embeddings, &mut rng, 0.08);
        for v in &mut model.predictor.mask_tokens[0] {
            *v = rng.next_f32() * 0.5;
        }
        for b in &mut model.predictor.blocks {
            init_block(b, &mut rng, 0.08);
        }
        init_linear(&mut model.predictor.proj, &mut rng, 0.08);

        // 4-frame video [4, 3, 16, 16] -> 2 temporal tubelets × 2 × 2 = 8 tokens
        let video: Vec<f32> = (0..4 * 3 * 16 * 16).map(|_| rng.next_f32()).collect();
        let (tokens, gt, gh, gw) = model.forward_video_tokens(&video, 4, 16, 16);
        assert_eq!((gt, gh, gw), (2, 2, 2));
        assert_eq!(tokens.len(), 8 * 96);
        assert!(tokens.iter().all(|v| v.is_finite()));

        // Single image mode duplicates frame to T=2 -> 1 × 2 × 2 = 4 tokens
        let img = &video[..3 * 16 * 16];
        let img_mean_ref = model.forward_image_mean(img);
        assert_eq!(img_mean_ref.len(), 96);

        // Predict tubelet t=1 (4 target positions) from tubelet t=0 (4 context tokens)
        let ctx_tokens = &tokens[..4 * 96];
        let ctx_pos = vec![(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)];
        let tgt_pos = vec![(1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)];
        let pred_ref = model.predict_masked(ctx_tokens, &ctx_pos, &tgt_pos);
        assert_eq!(pred_ref.len(), 4 * 96);
        assert!(pred_ref.iter().all(|v| v.is_finite()));

        // Verify 3D RoPE shifts representations across distinct temporal coordinates
        let tgt_pos_shifted = vec![(3, 0, 0), (3, 0, 1), (3, 1, 0), (3, 1, 1)];
        let pred_shifted = model.predict_masked(ctx_tokens, &ctx_pos, &tgt_pos_shifted);
        let diff: f32 = pred_ref
            .iter()
            .zip(pred_shifted.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-3, "3D RoPE temporal coordinate must affect predictor output");

        // Quantize with Hutchinson++ Auto-Mixed Leech + WY and verify end-to-end parity
        let stats = model.quantize_auto_mixed_leech(2.2, 4);
        assert!(stats.realized_bpw <= 2.3);
        assert!(stats.weight_sqnr_db > 8.0);
        let img_mean_q = model.forward_image_mean(img);
        let cos = cosine_sim(&img_mean_ref, &img_mean_q);
        assert!(cos > 0.90, "V-JEPA 2 auto-mixed Leech image mean cosine={cos:.4}");

        let pred_q = model.predict_masked(ctx_tokens, &ctx_pos, &tgt_pos);
        let pcos = cosine_sim(&pred_ref, &pred_q);
        assert!(pcos > 0.90, "V-JEPA 2 auto-mixed Leech predictor cosine={pcos:.4}");
    }

    #[test]
    fn test_rope3d_conventions_preserve_or_transform_cleanly() {
        for &conv in &[
            Rope3dConvention::Vjepa2Hf,
            Rope3dConvention::HalfSplit,
            Rope3dConvention::Interleaved,
        ] {
            let rope = Rope3d::new(64, 10000.0, conv);
            assert_eq!((rope.d_dim, rope.h_dim, rope.w_dim), (20, 20, 20));
            let orig: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin()).collect();
            let mut v0 = orig.clone();
            // At origin (0, 0, 0), every convention is exact identity
            rope.apply_head(&mut v0, (0, 0, 0));
            for (a, b) in orig.iter().zip(v0.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
            // Trailing 4 dims [60..64] are always unrotated
            let mut v1 = orig.clone();
            rope.apply_head(&mut v1, (2, 5, 7));
            assert_eq!(&orig[60..64], &v1[60..64]);
            assert!(v1.iter().all(|x| x.is_finite()));
        }
    }
}
