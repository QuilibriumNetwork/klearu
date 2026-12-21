//! NVIDIA CUDA & AMD ROCm HIP GPU inference backend for `klearu-llm`.
//!
//! Built on [`klearu_accel::gpu::ComputeDevice`], exposing a single backend-agnostic
//! GPU transformer runner across both NVIDIA CUDA (`--features cuda`) and AMD ROCm HIP
//! (`--features hip`):
//!
//! - Native BF16 (`sgemm_bf16_nt`) and zero-LUT Leech $\Lambda_{24}$ (`Bit1_5` / `Bit2_5`,
//!   `linear_leech_bf16` with fused block FWHT + Compact WY outlier pre-conditioning) weights
//! - Zero-sync pre-allocated on-device KV cache (`kv_cache_append_bf16`) in HL layout
//!   `[n_kv_heads, max_seq, head_dim]`
//! - Online-softmax GQA FlashAttention (`flash_attention_gqa_bf16`) and multiplier-free
//!   Tropical $(\max, +)$ long-context KV candidate routing (`tropical_attention_candidates_bf16`)
//! - On-device `embedding_lookup_bf16`, `rms_norm_bf16` (including QK-RMSNorm & Qwen3.5
//!   `1 + weight` scaling), full & partial 1D NeoX RoPE (`rope_1d_bf16`), optional attention
//!   output gating (`sigmoid_gate_bf16`), and SwiGLU (`swiglu_bf16`) / Bilinear (`emul_bf16`) MLPs

use std::sync::Arc;

use half::bf16;
use klearu_accel::e8::fwht_block_inplace;
use klearu_accel::gpu::{AttentionMaskMode, ComputeBuffer, ComputeDevice, GpuError};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::wy::CompactWy;

use crate::config::LlmConfig;
use crate::model::attention::KvSparsityConfig;
use crate::model::block::AttentionLayer;
use crate::model::linear::Linear;
use crate::model::mlp::MlpActivation;
use crate::model::rms_norm::RmsNorm;
use crate::model::Model;

// ============================================================================
// Checked Arithmetic Helpers
// ============================================================================

#[inline]
fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .ok_or_else(|| GpuError::InvalidArgument(format!("{label} overflow ({a} * {b})")))
}

// ============================================================================
// Backend Selector (`GpuLlmBackend`)
// ============================================================================

/// Convenience GPU backend selector for `klearu-llm` CUDA / AMD HIP execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuLlmBackend {
    /// Auto-detect an available CUDA or HIP GPU on ordinal 0 (honors `KLEARU_GPU_BACKEND`).
    #[default]
    Auto,
    /// Explicitly open an NVIDIA CUDA device on the given ordinal.
    Cuda(i32),
    /// Explicitly open an AMD ROCm HIP device on the given ordinal.
    Hip(i32),
}

impl GpuLlmBackend {
    /// Parse a CLI / environment device specification (`"auto"`, `"cuda"`, `"cuda:1"`,
    /// `"hip"`, `"hip:0"`, `"rocm"`, `"rocm:1"`). Returns `None` for `"cpu"` or invalid inputs.
    pub fn parse(spec: &str) -> Option<Self> {
        let s = spec.trim().to_ascii_lowercase();
        if s == "auto" {
            return Some(Self::Auto);
        }
        if s == "cuda" {
            return Some(Self::Cuda(0));
        }
        if let Some(ord) = s.strip_prefix("cuda:") {
            return ord.parse::<i32>().ok().map(Self::Cuda);
        }
        if s == "hip" || s == "rocm" {
            return Some(Self::Hip(0));
        }
        if let Some(ord) = s
            .strip_prefix("hip:")
            .or_else(|| s.strip_prefix("rocm:"))
        {
            return ord.parse::<i32>().ok().map(Self::Hip);
        }
        None
    }

    /// Open the selected GPU compute device and JIT-compile all 56 Klearu GPU kernels.
    pub fn open(&self) -> Result<Arc<ComputeDevice>, GpuError> {
        match *self {
            Self::Auto => Ok(Arc::new(ComputeDevice::auto_detect(0)?)),
            Self::Cuda(ordinal) => {
                #[cfg(feature = "cuda")]
                {
                    Ok(Arc::new(ComputeDevice::new_cuda(ordinal)?))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = ordinal;
                    Err(GpuError::LibraryNotFound(
                        "CUDA backend requested, but `klearu-llm` was built without the `cuda` feature"
                            .into(),
                    ))
                }
            }
            Self::Hip(ordinal) => {
                #[cfg(feature = "hip")]
                {
                    Ok(Arc::new(ComputeDevice::new_hip(ordinal)?))
                }
                #[cfg(not(feature = "hip"))]
                {
                    let _ = ordinal;
                    Err(GpuError::LibraryNotFound(
                        "HIP backend requested, but `klearu-llm` was built without the `hip` feature"
                            .into(),
                    ))
                }
            }
        }
    }
}

// ============================================================================
// On-Device Compact WY Factor (`GpuWy`) & Quantized / BF16 Weights (`GpuLlmWeight`)
// ============================================================================

/// On-device BF16 Compact WY orthogonal rotation factor `(Y [dim, k], T [k, k], k)`.
#[derive(Debug)]
pub struct GpuWy {
    pub y: ComputeBuffer,
    pub t: ComputeBuffer,
    pub k: usize,
}

/// Transform `wy.y` (`[dim, k]`, row-major) into `H_R Y` when conjugated across a symmetric
/// orthogonal block-FWHT `H_R` of size `hadamard_block > 1`.
///
/// In `Linear`, weights are quantized as `W_stored = (W Q_pre) H_R` where `Q_pre = I - Y T Y^T`.
/// On GPU, `linear_leech_bf16` applies `H_R` BEFORE WY: `(X H_R) Q_gpu`. Because `H_R^2 = I`
/// and `H_R^T = H_R`, setting `Y_gpu = H_R Y` yields `Q_gpu = H_R Q_pre H_R` and therefore
/// `(X H_R) Q_gpu = (X Q_pre) H_R` identically for every `CompactWy`.
fn conjugate_wy_y_for_hadamard(wy: &CompactWy, hadamard_block: usize) -> Vec<f32> {
    let mut y_host = wy.y.clone();
    if hadamard_block > 1 && wy.k > 0 && wy.dim > 0 && wy.dim % hadamard_block == 0 {
        let mut col = vec![0.0f32; wy.dim];
        for j in 0..wy.k {
            for r in 0..wy.dim {
                col[r] = y_host[r * wy.k + j];
            }
            fwht_block_inplace(&mut col, hadamard_block);
            for r in 0..wy.dim {
                y_host[r * wy.k + j] = col[r];
            }
        }
    }
    y_host
}

impl GpuWy {
    /// Upload a CPU [`CompactWy`] operator as BF16 GPU buffers, conjugating `Y` by the
    /// right-side block-FWHT when `hadamard_block > 1` so `linear_leech_bf16` applies the
    /// exact mathematically equivalent orthogonal rotation.
    pub fn from_compact_wy(
        dev: &ComputeDevice,
        wy: &CompactWy,
        hadamard_block: usize,
    ) -> Result<Option<Self>, GpuError> {
        if wy.k == 0 {
            return Ok(None);
        }
        let y_host = conjugate_wy_y_for_hadamard(wy, hadamard_block);
        let y = dev.upload_f32_as_bf16(&y_host)?;
        let t = dev.upload_f32_as_bf16(&wy.t)?;
        Ok(Some(Self { y, t, k: wy.k }))
    }

    /// Total GPU device memory held by this WY factor in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.y.len_bytes() + self.t.len_bytes()
    }
}

/// Extract contiguous `(codes_bytes, scales_bf16_le_bytes)` directly from a
/// [`ContiguousLeechWeightStore`] in the exact row-major `[out_features, groups_per_row, ...]`
/// layout consumed by `gemv_leech_bf16` and `sgemm_leech_bf16` (zero code repacking).
fn extract_leech_raw_buffers(leech: &ContiguousLeechWeightStore) -> (Vec<u8>, Vec<u8>) {
    let n = leech.num_rows();
    let gpr = leech.groups_per_row();
    let bpg = leech.bits().bytes_per_group96();
    let mut codes = Vec::with_capacity(n * gpr * bpg);
    let mut scale_bytes = Vec::with_capacity(n * gpr * 2);
    for r in 0..n {
        let (rc, rs) = leech.row_slices(r);
        codes.extend_from_slice(rc);
        for &s in rs {
            scale_bytes.extend_from_slice(&s.to_le_bytes());
        }
    }
    (codes, scale_bytes)
}

/// On-device linear layer weights in either native BF16 or zero-LUT Leech $\Lambda_{24}$ format,
/// with optional Compact WY outlier pre-conditioning.
#[derive(Debug)]
pub enum GpuLlmWeight {
    Bf16 {
        weight: ComputeBuffer,
        wy: Option<GpuWy>,
        out_features: usize,
        in_features: usize,
    },
    Leech {
        codes: ComputeBuffer,
        scales: ComputeBuffer,
        bits: LeechBits,
        hadamard_block: usize,
        wy: Option<GpuWy>,
        out_features: usize,
        in_features: usize,
    },
}

impl GpuLlmWeight {
    /// Upload a CPU [`Linear`] layer onto `dev`.
    ///
    /// - **Leech $\Lambda_{24}$** (`left_block == 1`): uploads packed `codes` and BF16 `scales`
    ///   directly with zero code repacking, plus conjugated `input_wy` if present.
    /// - **BF16**: uploads packed row-major BF16 bytes directly without FP32 upcasting.
    /// - **$E_8$ / FP32 / left-Hadamard Leech**: dequantizes/converts once to BF16 on upload so
    ///   any model quantization state transfers cleanly to GPU.
    pub fn from_linear(dev: &ComputeDevice, lin: &Linear) -> Result<Self, GpuError> {
        let out_features = lin.out_features();
        let in_features = lin.in_features();

        if let Some(ref leech) = lin.weights_leech {
            let rb = leech.right_block();
            let valid_right_fwht =
                rb == 1 || ((2..=512).contains(&rb) && rb.is_power_of_two() && in_features % rb == 0);
            if leech.left_block() == 1 && valid_right_fwht {
                let (codes_host, scales_host) = extract_leech_raw_buffers(leech);
                let codes = dev.upload_bytes(&codes_host)?;
                let scales = dev.upload_bytes(&scales_host)?;
                let wy = match lin.input_wy {
                    Some(ref w) => GpuWy::from_compact_wy(dev, w, rb)?,
                    None => None,
                };
                return Ok(Self::Leech {
                    codes,
                    scales,
                    bits: leech.bits(),
                    hadamard_block: rb,
                    wy,
                    out_features,
                    in_features,
                });
            }
            // Fallback for left-sided Hadamard Leech: dequantize once to BF16.
            let flat = leech.to_f32_row_major();
            let weight = dev.upload_f32_as_bf16(&flat)?;
            let wy = match lin.input_wy {
                Some(ref w) => GpuWy::from_compact_wy(dev, w, 1)?,
                None => None,
            };
            return Ok(Self::Bf16 {
                weight,
                wy,
                out_features,
                in_features,
            });
        }

        if let Some(ref bf) = lin.weights_bf16 {
            let mut raw = Vec::with_capacity(checked_mul(
                checked_mul(out_features, in_features, "bf16 linear elems")?,
                2,
                "bf16 linear bytes",
            )?);
            for r in 0..out_features {
                for &v in bf.row(r) {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            let weight = dev.upload_bytes(&raw)?;
            let wy = match lin.input_wy {
                Some(ref w) => GpuWy::from_compact_wy(dev, w, 1)?,
                None => None,
            };
            return Ok(Self::Bf16 {
                weight,
                wy,
                out_features,
                in_features,
            });
        }

        // E8 (dequantized once to BF16), FP32, or unpopulated placeholder.
        let flat = lin.to_f32_row_major();
        let weight = dev.upload_f32_as_bf16(&flat)?;
        let wy = match lin.input_wy {
            Some(ref w) => GpuWy::from_compact_wy(dev, w, 1)?,
            None => None,
        };
        Ok(Self::Bf16 {
            weight,
            wy,
            out_features,
            in_features,
        })
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. } | Self::Leech { out_features, .. } => *out_features,
        }
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. } | Self::Leech { in_features, .. } => *in_features,
        }
    }

    #[inline]
    pub fn is_leech(&self) -> bool {
        matches!(self, Self::Leech { .. })
    }

    #[inline]
    pub fn has_wy(&self) -> bool {
        match self {
            Self::Bf16 { wy, .. } | Self::Leech { wy, .. } => wy.is_some(),
        }
    }

    /// Total GPU device memory held by this linear layer in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { weight, wy, .. } => {
                weight.len_bytes() + wy.as_ref().map_or(0, GpuWy::memory_bytes)
            }
            Self::Leech {
                codes, scales, wy, ..
            } => {
                codes.len_bytes()
                    + scales.len_bytes()
                    + wy.as_ref().map_or(0, GpuWy::memory_bytes)
            }
        }
    }

    /// Compute `out[m, out_features] = [out +] x[m, in_features] @ W^T [+ bias]` directly into
    /// a pre-allocated BF16 destination buffer `out` (zero extra output allocation).
    pub fn forward_into(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        let n = self.out_features();
        let k = self.in_features();
        if m == 0 || n == 0 {
            return Ok(());
        }
        let need_bytes = checked_mul(checked_mul(m, n, "linear out elems")?, 2, "linear out bytes")?;
        if out.len_bytes() < need_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "GpuLlmWeight::forward_into output buffer too small ({} < {need_bytes} bytes)",
                out.len_bytes()
            )));
        }
        match self {
            Self::Bf16 { weight, wy, .. } => {
                if let Some(w) = wy {
                    let x_rot = dev.compact_wy_apply_inverse_bf16(x, &w.y, &w.t, m, k, w.k)?;
                    dev.sgemm_bf16_nt(&x_rot, weight, out, m, n, k, bias, add_c)
                } else {
                    dev.sgemm_bf16_nt(x, weight, out, m, n, k, bias, add_c)
                }
            }
            Self::Leech {
                codes,
                scales,
                bits,
                hadamard_block,
                wy,
                ..
            } => {
                let wy_arg = wy.as_ref().map(|w| (&w.y, &w.t, w.k));
                dev.linear_leech_bf16(
                    x,
                    codes,
                    scales,
                    out,
                    m,
                    n,
                    k,
                    *bits,
                    *hadamard_block,
                    wy_arg,
                    None,
                    bias,
                    add_c,
                )
            }
        }
    }

    /// Compute `[add_c +] x[m, in_features] @ W^T [+ bias]` in BF16 on `dev`.
    ///
    /// When `add_c` is `Some(c_buf)`, performs a fused residual accumulation directly into `c_buf`
    /// and returns a device clone of the updated buffer; when `None`, allocates a fresh output buffer.
    pub fn forward(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        m: usize,
        bias: Option<&ComputeBuffer>,
        add_c: Option<&mut ComputeBuffer>,
    ) -> Result<ComputeBuffer, GpuError> {
        let n = self.out_features();
        if let Some(c_buf) = add_c {
            self.forward_into(dev, x, c_buf, m, bias, true)?;
            dev.clone_buffer(c_buf)
        } else {
            let out_bytes =
                checked_mul(checked_mul(m, n, "linear out elems")?, 2, "linear out bytes")?;
            let out = dev.alloc(out_bytes)?;
            self.forward_into(dev, x, &out, m, bias, false)?;
            Ok(out)
        }
    }
}

// ============================================================================
// Pre-Allocated Zero-Sync On-Device KV Cache (`GpuLlmKvCache`)
// ============================================================================

/// Per-layer on-device BF16 KV cache pair in HL layout `[n_kv_heads, max_seq, head_dim]`.
#[derive(Debug)]
pub struct GpuLayerKvCache {
    pub k_cache: ComputeBuffer,
    pub v_cache: ComputeBuffer,
}

/// Pre-allocated per-layer on-device BF16 KV cache for [`GpuLlmModel`].
///
/// Each layer holds `[n_kv_heads, max_seq, head_dim]` BF16 buffers (`k_cache`, `v_cache`)
/// updated in-place on device with zero host sync via [`ComputeDevice::kv_cache_append_bf16`].
#[derive(Debug)]
pub struct GpuLlmKvCache {
    pub layers: Vec<GpuLayerKvCache>,
    pub n_kv_heads: usize,
    pub max_seq: usize,
    pub head_dim: usize,
    pub current_len: usize,
}

impl GpuLlmKvCache {
    /// Pre-allocate per-layer `[n_kv_heads, max_seq, head_dim]` BF16 KV caches on `dev`.
    pub fn new(
        dev: &ComputeDevice,
        num_layers: usize,
        n_kv_heads: usize,
        max_seq: usize,
        head_dim: usize,
    ) -> Result<Self, GpuError> {
        let layer_elems = checked_mul(
            checked_mul(n_kv_heads, max_seq, "kv_cache heads*max_seq")?,
            head_dim,
            "kv_cache layer_elems",
        )?;
        let layer_bytes = checked_mul(layer_elems, 2, "kv_cache layer_bytes")?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let k_cache = dev.alloc(layer_bytes)?;
            let v_cache = dev.alloc(layer_bytes)?;
            layers.push(GpuLayerKvCache { k_cache, v_cache });
        }
        Ok(Self {
            layers,
            n_kv_heads,
            max_seq,
            head_dim,
            current_len: 0,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.current_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.current_len == 0
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Reset sequence position to 0 without freeing or zeroing device allocations.
    #[inline]
    pub fn reset(&mut self) {
        self.current_len = 0;
    }

    /// Alias for [`Self::reset`].
    #[inline]
    pub fn clear(&mut self) {
        self.reset();
    }

    /// Total GPU device memory held by all layers' K and V caches in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.k_cache.len_bytes() + l.v_cache.len_bytes())
            .sum()
    }
}

// ============================================================================
// Pure-CPU Validation & Conversion Helpers (Unit-Tested Without Drivers)
// ============================================================================

/// Compute effective RMSNorm scale weights (folding `(1.0 + w)` for Qwen3.5 one-plus norms).
fn rms_norm_effective_weights(norm: &RmsNorm) -> Vec<f32> {
    if norm.is_one_plus_weight() {
        norm.weight.iter().map(|&w| 1.0 + w).collect()
    } else {
        norm.weight.clone()
    }
}

/// Validate that `model` uses an architecture supported by [`GpuLlmModel`] (standard full
/// attention across all layers, `head_dim <= 256`, valid GQA & RoPE dimensions, full embedding table).
fn validate_model_for_gpu(model: &Model) -> Result<usize, GpuError> {
    let cfg = &model.config;
    if cfg.hidden_size == 0 || cfg.vocab_size == 0 {
        return Err(GpuError::InvalidArgument(format!(
            "invalid model dimensions: hidden_size={}, vocab_size={}",
            cfg.hidden_size, cfg.vocab_size
        )));
    }
    if model.embedding.weights.num_neurons() != cfg.vocab_size
        || model.embedding.weights.neuron_dim() != cfg.hidden_size
    {
        return Err(GpuError::InvalidArgument(format!(
            "embedding table shape [{}x{}] does not match [vocab_size={}, hidden_size={}]",
            model.embedding.weights.num_neurons(),
            model.embedding.weights.neuron_dim(),
            cfg.vocab_size,
            cfg.hidden_size
        )));
    }
    if cfg.head_dim == 0 || cfg.head_dim > 256 {
        return Err(GpuError::InvalidArgument(format!(
            "flash_attention_gqa_bf16 requires head_dim in 1..=256, got {}",
            cfg.head_dim
        )));
    }
    if cfg.num_kv_heads == 0 || cfg.num_heads % cfg.num_kv_heads != 0 {
        return Err(GpuError::InvalidArgument(format!(
            "invalid GQA head counts: num_heads={}, num_kv_heads={}",
            cfg.num_heads, cfg.num_kv_heads
        )));
    }
    let rotary_dim = model.rope.half_rotary_dim() * 2;
    if rotary_dim == 0 || rotary_dim > cfg.head_dim || rotary_dim % 2 != 0 {
        return Err(GpuError::InvalidArgument(format!(
            "invalid rotary_dim ({rotary_dim}) for head_dim ({})",
            cfg.head_dim
        )));
    }
    for (idx, block) in model.layers.iter().enumerate() {
        match &block.attention {
            AttentionLayer::Standard(attn) => {
                if attn.head_dim() == 0 || attn.head_dim() > 256 {
                    return Err(GpuError::InvalidArgument(format!(
                        "layer {idx} head_dim ({}) out of supported range 1..=256",
                        attn.head_dim()
                    )));
                }
                if attn.num_kv_heads() == 0 || attn.num_heads() % attn.num_kv_heads() != 0 {
                    return Err(GpuError::InvalidArgument(format!(
                        "layer {idx} invalid GQA heads: {}/{}",
                        attn.num_heads(),
                        attn.num_kv_heads()
                    )));
                }
            }
            AttentionLayer::GatedDeltaNet(_) => {
                return Err(GpuError::InvalidArgument(format!(
                    "layer {idx} uses GatedDeltaNet linear-attention recurrence, which is not supported on CUDA/HIP GPU"
                )));
            }
        }
    }
    let rope_max_seq = if cfg.is_qwen35() {
        cfg.max_seq_len.min(8192)
    } else {
        cfg.max_seq_len
    };
    if rope_max_seq == 0 {
        return Err(GpuError::InvalidArgument(
            "model max_seq_len must be >= 1".into(),
        ));
    }
    Ok(rope_max_seq)
}

/// Returns `true` when Tropical $(\max, +)$ middle-window KV candidate routing should run at
/// sequence length `total_seq`.
#[inline]
fn should_use_tropical_kv(cfg: &KvSparsityConfig, total_seq: usize) -> bool {
    if !cfg.enabled || !cfg.tropical_candidates || total_seq < cfg.min_seq_len {
        return false;
    }
    let sink = cfg.sink_tokens.min(total_seq);
    let window = cfg.window_tokens.min(total_seq.saturating_sub(sink));
    let mid_end = total_seq.saturating_sub(window);
    mid_end > sink && (mid_end - sink) > cfg.effective_tropical_top_k()
}

// ============================================================================
// GPU Transformer Model (`GpuLlmModel`)
// ============================================================================

#[derive(Debug)]
struct GpuLlmLayer {
    attn_norm_weight: ComputeBuffer,
    attn_norm_eps: f32,
    q_proj: GpuLlmWeight,
    k_proj: GpuLlmWeight,
    v_proj: GpuLlmWeight,
    o_proj: GpuLlmWeight,
    q_norm_weight: Option<ComputeBuffer>,
    k_norm_weight: Option<ComputeBuffer>,
    qk_norm_eps: f32,
    output_gate: bool,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    mlp_norm_weight: ComputeBuffer,
    mlp_norm_eps: f32,
    gate_proj: GpuLlmWeight,
    up_proj: GpuLlmWeight,
    down_proj: GpuLlmWeight,
    mlp_activation: MlpActivation,
    intermediate_size: usize,
}

impl GpuLlmLayer {
    fn memory_bytes(&self) -> usize {
        self.attn_norm_weight.len_bytes()
            + self.q_proj.memory_bytes()
            + self.k_proj.memory_bytes()
            + self.v_proj.memory_bytes()
            + self.o_proj.memory_bytes()
            + self.q_norm_weight.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.k_norm_weight.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.mlp_norm_weight.len_bytes()
            + self.gate_proj.memory_bytes()
            + self.up_proj.memory_bytes()
            + self.down_proj.memory_bytes()
    }
}

/// Full standard-attention Transformer LLM resident on an NVIDIA CUDA or AMD ROCm HIP GPU.
#[derive(Debug)]
pub struct GpuLlmModel {
    dev: Arc<ComputeDevice>,
    config: LlmConfig,
    kv_sparsity: KvSparsityConfig,
    embedding_table: ComputeBuffer,
    layers: Vec<GpuLlmLayer>,
    final_norm_weight: ComputeBuffer,
    final_norm_eps: f32,
    lm_head: Option<GpuLlmWeight>,
    rope_cos: ComputeBuffer,
    rope_sin: ComputeBuffer,
    rotary_dim: usize,
    rope_max_seq: usize,
}

impl GpuLlmModel {
    /// Upload a CPU [`Model`] (BF16, FP32, Leech $\Lambda_{24}$, $E_8$, Compact WY, or Bilinear)
    /// onto `dev`.
    ///
    /// Returns `Err(GpuError::InvalidArgument(_))` cleanly if any layer uses an unsupported
    /// hybrid architecture (e.g., `GatedDeltaNet` linear-attention recurrence) so callers can
    /// fall back to CPU without panicking.
    pub fn from_model(dev: Arc<ComputeDevice>, model: &Model) -> Result<Self, GpuError> {
        let rope_max_seq = validate_model_for_gpu(model)?;
        let config = model.config.clone();
        let rotary_dim = model.rope.half_rotary_dim() * 2;

        // Upload embedding table [vocab_size, hidden_size] as packed BF16 (stripping CPU SIMD padding).
        let emb_elems = checked_mul(config.vocab_size, config.hidden_size, "embedding elems")?;
        let mut emb_bytes = Vec::with_capacity(checked_mul(emb_elems, 2, "embedding bytes")?);
        for tok in 0..config.vocab_size {
            for &v in model.embedding.weights.get_weights(tok) {
                emb_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        let embedding_table = dev.upload_bytes(&emb_bytes)?;
        drop(emb_bytes);

        // Upload RoPE cos / sin tables [rope_max_seq, half_rotary_dim] in FP32.
        let half_rot = model.rope.half_rotary_dim();
        let rope_elems = checked_mul(rope_max_seq, half_rot, "rope table elems")?;
        let mut cos_flat = Vec::with_capacity(rope_elems);
        let mut sin_flat = Vec::with_capacity(rope_elems);
        for pos in 0..rope_max_seq {
            cos_flat.extend_from_slice(model.rope.cos_at(pos));
            sin_flat.extend_from_slice(model.rope.sin_at(pos));
        }
        let rope_cos = dev.upload_f32(&cos_flat)?;
        let rope_sin = dev.upload_f32(&sin_flat)?;

        // Upload all standard transformer layers.
        let mut layers = Vec::with_capacity(model.layers.len());
        for (idx, block) in model.layers.iter().enumerate() {
            let attn = match &block.attention {
                AttentionLayer::Standard(a) => a,
                AttentionLayer::GatedDeltaNet(_) => {
                    return Err(GpuError::InvalidArgument(format!(
                        "layer {idx} uses GatedDeltaNet linear-attention recurrence, unsupported on GPU"
                    )));
                }
            };

            let attn_norm_w = rms_norm_effective_weights(&block.attn_norm);
            let attn_norm_weight = dev.upload_f32_as_bf16(&attn_norm_w)?;

            let q_proj = GpuLlmWeight::from_linear(&dev, &attn.q_proj)?;
            let k_proj = GpuLlmWeight::from_linear(&dev, &attn.k_proj)?;
            let v_proj = GpuLlmWeight::from_linear(&dev, &attn.v_proj)?;
            let o_proj = GpuLlmWeight::from_linear(&dev, &attn.o_proj)?;

            // Q/K RMSNorm weights in Attention use (1 + weight) scaling (Qwen3.5).
            let q_norm_weight = match &attn.q_norm_weight {
                Some(w) => {
                    let shifted: Vec<f32> = w.iter().map(|&v| 1.0 + v).collect();
                    Some(dev.upload_f32_as_bf16(&shifted)?)
                }
                None => None,
            };
            let k_norm_weight = match &attn.k_norm_weight {
                Some(w) => {
                    let shifted: Vec<f32> = w.iter().map(|&v| 1.0 + v).collect();
                    Some(dev.upload_f32_as_bf16(&shifted)?)
                }
                None => None,
            };

            let mlp_norm_w = rms_norm_effective_weights(&block.mlp_norm);
            let mlp_norm_weight = dev.upload_f32_as_bf16(&mlp_norm_w)?;

            let gate_proj = GpuLlmWeight::from_linear(&dev, &block.mlp.gate_proj)?;
            let up_proj = GpuLlmWeight::from_linear(&dev, &block.mlp.up_proj)?;
            let down_proj = GpuLlmWeight::from_linear(&dev, &block.mlp.down_proj)?;

            layers.push(GpuLlmLayer {
                attn_norm_weight,
                attn_norm_eps: block.attn_norm.eps(),
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm_weight,
                k_norm_weight,
                qk_norm_eps: attn.qk_norm_eps,
                output_gate: attn.output_gate,
                num_heads: attn.num_heads(),
                num_kv_heads: attn.num_kv_heads(),
                head_dim: attn.head_dim(),
                mlp_norm_weight,
                mlp_norm_eps: block.mlp_norm.eps(),
                gate_proj,
                up_proj,
                down_proj,
                mlp_activation: block.mlp.activation,
                intermediate_size: block.mlp.intermediate_size(),
            });
        }

        let final_norm_w = rms_norm_effective_weights(&model.final_norm);
        let final_norm_weight = dev.upload_f32_as_bf16(&final_norm_w)?;
        let lm_head = match &model.lm_head {
            Some(head) => Some(GpuLlmWeight::from_linear(&dev, head)?),
            None => None,
        };

        Ok(Self {
            dev,
            config,
            kv_sparsity: model.kv_sparsity,
            embedding_table,
            layers,
            final_norm_weight,
            final_norm_eps: model.final_norm.eps(),
            lm_head,
            rope_cos,
            rope_sin,
            rotary_dim,
            rope_max_seq,
        })
    }

    /// Borrow the owning GPU [`ComputeDevice`].
    #[inline]
    pub fn device(&self) -> &Arc<ComputeDevice> {
        &self.dev
    }

    /// Borrow the model's [`LlmConfig`].
    #[inline]
    pub fn config(&self) -> &LlmConfig {
        &self.config
    }

    /// Maximum sequence length supported by the uploaded RoPE tables.
    #[inline]
    pub fn rope_max_seq(&self) -> usize {
        self.rope_max_seq
    }

    /// Active KV-cache sparsity configuration (including Tropical KV candidate routing).
    #[inline]
    pub fn kv_sparsity(&self) -> KvSparsityConfig {
        self.kv_sparsity
    }

    /// Update KV-cache sparsity configuration on this GPU model.
    #[inline]
    pub fn set_kv_sparsity(&mut self, cfg: KvSparsityConfig) {
        self.kv_sparsity = cfg;
    }

    /// Allocate a compatible pre-allocated [`GpuLlmKvCache`] with sequence capacity `max_seq`
    /// (clamped to `1..=self.rope_max_seq`).
    pub fn new_kv_cache(&self, max_seq: usize) -> Result<GpuLlmKvCache, GpuError> {
        let cap = max_seq.min(self.rope_max_seq);
        if cap == 0 {
            return Err(GpuError::InvalidArgument(
                "GpuLlmKvCache max_seq must be >= 1".into(),
            ));
        }
        GpuLlmKvCache::new(
            &self.dev,
            self.layers.len(),
            self.config.num_kv_heads,
            cap,
            self.config.head_dim,
        )
    }

    /// Total GPU device memory held by uploaded model weights & tables in bytes.
    pub fn vram_weight_bytes(&self) -> usize {
        let layer_bytes: usize = self.layers.iter().map(GpuLlmLayer::memory_bytes).sum();
        self.embedding_table.len_bytes()
            + layer_bytes
            + self.final_norm_weight.len_bytes()
            + self.lm_head.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.rope_cos.len_bytes()
            + self.rope_sin.len_bytes()
    }

    /// Apply 1D RoPE to `x` in LH layout `[seq, n_heads, head_dim]`, handling both full RoPE
    /// (in-place zero-copy `rope_1d_bf16`) and partial RoPE (`rotary_dim < head_dim`).
    fn apply_rope_lh(
        &self,
        x: &ComputeBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Result<(), GpuError> {
        if self.rotary_dim == head_dim {
            self.dev.rope_1d_bf16(
                x,
                &self.rope_cos,
                &self.rope_sin,
                seq,
                n_heads,
                head_dim,
                pos_offset,
                0,
            )
        } else {
            let rows = checked_mul(seq, n_heads, "partial rope rows")?;
            let pass_dim = head_dim - self.rotary_dim;
            let x_rot = self.dev.slice_cols_bf16(x, rows, head_dim, 0, self.rotary_dim)?;
            self.dev.rope_1d_bf16(
                &x_rot,
                &self.rope_cos,
                &self.rope_sin,
                seq,
                n_heads,
                self.rotary_dim,
                pos_offset,
                0,
            )?;
            let x_pass = self
                .dev
                .slice_cols_bf16(x, rows, head_dim, self.rotary_dim, pass_dim)?;
            let merged = self
                .dev
                .concat_cols_bf16(&x_rot, &x_pass, rows, self.rotary_dim, pass_dim)?;
            let total_bytes = checked_mul(
                checked_mul(rows, head_dim, "partial rope elems")?,
                2,
                "partial rope bytes",
            )?;
            self.dev.copy_d2d(x, 0, &merged, 0, total_bytes)
        }
    }

    /// Execute multiplier-free Tropical $(\max, +)$ KV candidate routing followed by exact
    /// FlashAttention over sinks ∪ top-k middle keys ∪ local sliding window.
    #[allow(clippy::too_many_arguments)]
    fn run_tropical_attention(
        &self,
        layer: &GpuLlmLayer,
        q_hl: &ComputeBuffer,
        layer_kv: &GpuLayerKvCache,
        attn_out_hl: &ComputeBuffer,
        seq: usize,
        pos_offset: usize,
        max_seq: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let n_q = layer.num_heads;
        let n_kv = layer.num_kv_heads;
        let hd = layer.head_dim;
        let gqa = n_q / n_kv;
        let row_bytes = checked_mul(hd, 2, "tropical row_bytes")?;
        let cfg = &self.kv_sparsity;
        let k_budget = cfg.effective_tropical_top_k();

        let q_grp = self.dev.alloc(checked_mul(gqa, row_bytes, "tropical q_grp")?)?;
        let q_one = self.dev.alloc(row_bytes)?;
        let o_one = self.dev.alloc(row_bytes)?;
        let mut q_tok_opt: Option<ComputeBuffer> = None;
        let mut o_tok_opt: Option<ComputeBuffer> = None;
        let mut sel_indices: Vec<u32> = Vec::new();

        for t in 0..seq {
            let causal_len = pos_offset + t + 1;
            let sink = cfg.sink_tokens.min(causal_len);
            let window = cfg.window_tokens.min(causal_len.saturating_sub(sink));
            let mid_start = sink;
            let mid_end = causal_len.saturating_sub(window);
            let sparse_this_tok = causal_len >= cfg.min_seq_len
                && mid_end > mid_start
                && (mid_end - mid_start) > k_budget;

            if !sparse_this_tok {
                let q_tok = match q_tok_opt {
                    Some(ref b) => b,
                    None => {
                        let b = self.dev.alloc(checked_mul(n_q, row_bytes, "tropical q_tok")?)?;
                        q_tok_opt.insert(b)
                    }
                };
                let o_tok = match o_tok_opt {
                    Some(ref b) => b,
                    None => {
                        let b = self.dev.alloc(checked_mul(n_q, row_bytes, "tropical o_tok")?)?;
                        o_tok_opt.insert(b)
                    }
                };
                for qh in 0..n_q {
                    self.dev.copy_d2d(
                        q_tok,
                        qh * row_bytes,
                        q_hl,
                        (qh * seq + t) * row_bytes,
                        row_bytes,
                    )?;
                }
                self.dev.flash_attention_gqa_bf16(
                    q_tok,
                    &layer_kv.k_cache,
                    &layer_kv.v_cache,
                    o_tok,
                    1,
                    max_seq,
                    n_q,
                    n_kv,
                    hd,
                    scale,
                    AttentionMaskMode::Causal as u32,
                    pos_offset + t,
                )?;
                for qh in 0..n_q {
                    self.dev.copy_d2d(
                        attn_out_hl,
                        (qh * seq + t) * row_bytes,
                        o_tok,
                        qh * row_bytes,
                        row_bytes,
                    )?;
                }
                continue;
            }

            let mid_len = mid_end - mid_start;
            let k_mid = if k_budget > 0 {
                Some(self.dev.alloc(checked_mul(mid_len, row_bytes, "tropical k_mid")?)?)
            } else {
                None
            };

            for kv_h in 0..n_kv {
                if seq == 1 {
                    self.dev.copy_d2d(
                        &q_grp,
                        0,
                        q_hl,
                        (kv_h * gqa) * row_bytes,
                        gqa * row_bytes,
                    )?;
                } else {
                    for local_h in 0..gqa {
                        let qh = kv_h * gqa + local_h;
                        self.dev.copy_d2d(
                            &q_grp,
                            local_h * row_bytes,
                            q_hl,
                            (qh * seq + t) * row_bytes,
                            row_bytes,
                        )?;
                    }
                }

                let cands = if let Some(ref k_mid_buf) = k_mid {
                    let k_mid_off = (kv_h * max_seq + mid_start) * row_bytes;
                    self.dev
                        .copy_d2d(k_mid_buf, 0, &layer_kv.k_cache, k_mid_off, mid_len * row_bytes)?;
                    self.dev.tropical_attention_candidates_bf16(
                        &q_grp, k_mid_buf, gqa, mid_len, hd, k_budget,
                    )?
                } else {
                    vec![Vec::new(); gqa]
                };

                let kv_row_base = (kv_h * max_seq) as u32;
                for (local_h, mut mid_sel) in cands.into_iter().enumerate() {
                    let qh = kv_h * gqa + local_h;
                    mid_sel.sort_unstable();

                    sel_indices.clear();
                    sel_indices.reserve(sink + mid_sel.len() + (causal_len - mid_end));
                    for pos in 0..sink {
                        sel_indices.push(kv_row_base + pos as u32);
                    }
                    for rel in mid_sel {
                        sel_indices.push(kv_row_base + (mid_start + rel) as u32);
                    }
                    for pos in mid_end..causal_len {
                        sel_indices.push(kv_row_base + pos as u32);
                    }

                    let sel_len = sel_indices.len();
                    if sel_len == 0 {
                        self.dev.memset_zero(&o_one, row_bytes)?;
                    } else {
                        let idx_buf = self.dev.upload_u32(&sel_indices)?;
                        let sel_bytes = checked_mul(sel_len, row_bytes, "tropical sel bytes")?;
                        let k_sel = self.dev.alloc(sel_bytes)?;
                        let v_sel = self.dev.alloc(sel_bytes)?;
                        self.dev
                            .gather_rows_bf16(&layer_kv.k_cache, &idx_buf, &k_sel, sel_len, hd)?;
                        self.dev
                            .gather_rows_bf16(&layer_kv.v_cache, &idx_buf, &v_sel, sel_len, hd)?;
                        self.dev
                            .copy_d2d(&q_one, 0, &q_grp, local_h * row_bytes, row_bytes)?;
                        self.dev.flash_attention_gqa_bf16(
                            &q_one,
                            &k_sel,
                            &v_sel,
                            &o_one,
                            1,
                            sel_len,
                            1,
                            1,
                            hd,
                            scale,
                            AttentionMaskMode::None as u32,
                            0,
                        )?;
                    }
                    self.dev.copy_d2d(
                        attn_out_hl,
                        (qh * seq + t) * row_bytes,
                        &o_one,
                        0,
                        row_bytes,
                    )?;
                }
            }
        }

        Ok(())
    }

    /// Run embedding lookup, all transformer layers, KV-cache updates, and `final_norm`,
    /// returning the post-final-norm BF16 hidden state `[1, hidden_size]` of the last token
    /// resident on device.
    fn forward_last_hidden_device(
        &self,
        tokens: &[u32],
        kv: &mut GpuLlmKvCache,
    ) -> Result<ComputeBuffer, GpuError> {
        let seq = tokens.len();
        if seq == 0 {
            return Err(GpuError::InvalidArgument(
                "forward_tokens requires at least one token".into(),
            ));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= self.config.vocab_size {
                return Err(GpuError::InvalidArgument(format!(
                    "token[{i}]={tok} out of range for vocab_size={}",
                    self.config.vocab_size
                )));
            }
        }
        if kv.layers.len() != self.layers.len()
            || kv.n_kv_heads != self.config.num_kv_heads
            || kv.head_dim != self.config.head_dim
        {
            return Err(GpuError::InvalidArgument(format!(
                "KV cache shape (layers={}, kv_heads={}, head_dim={}) mismatches model (layers={}, kv_heads={}, head_dim={})",
                kv.layers.len(),
                kv.n_kv_heads,
                kv.head_dim,
                self.layers.len(),
                self.config.num_kv_heads,
                self.config.head_dim
            )));
        }

        let pos_offset = kv.current_len;
        let total_seq = pos_offset
            .checked_add(seq)
            .ok_or_else(|| GpuError::InvalidArgument("sequence position overflow".into()))?;
        if total_seq > kv.max_seq {
            return Err(GpuError::InvalidArgument(format!(
                "KV cache capacity exceeded: pos_offset({pos_offset}) + seq({seq}) > max_seq({})",
                kv.max_seq
            )));
        }
        if total_seq > self.rope_max_seq {
            return Err(GpuError::InvalidArgument(format!(
                "RoPE table capacity exceeded: total_seq({total_seq}) > rope_max_seq({})",
                self.rope_max_seq
            )));
        }

        let hidden_size = self.config.hidden_size;
        let hidden_bytes = checked_mul(
            checked_mul(seq, hidden_size, "hidden elems")?,
            2,
            "hidden bytes",
        )?;

        let tok_buf = self.dev.upload_u32(tokens)?;
        let hidden = self.dev.alloc(hidden_bytes)?;
        self.dev
            .embedding_lookup_bf16(&self.embedding_table, &tok_buf, &hidden, seq, hidden_size)?;

        // Pre-allocate reusable scratch buffers across all transformer layers.
        let norm_buf = self.dev.alloc(hidden_bytes)?;
        let max_q_dim = self
            .layers
            .iter()
            .map(|l| l.num_heads * l.head_dim)
            .max()
            .unwrap_or(0);
        let max_kv_dim = self
            .layers
            .iter()
            .map(|l| l.num_kv_heads * l.head_dim)
            .max()
            .unwrap_or(0);
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.intermediate_size)
            .max()
            .unwrap_or(0);

        let q_bytes = checked_mul(checked_mul(seq, max_q_dim, "q elems")?, 2, "q bytes")?;
        let kv_bytes = checked_mul(checked_mul(seq, max_kv_dim, "kv elems")?, 2, "kv bytes")?;
        let mlp_bytes = checked_mul(checked_mul(seq, max_inter, "mlp elems")?, 2, "mlp bytes")?;

        let q_lh = self.dev.alloc(q_bytes)?;
        let k_lh = self.dev.alloc(kv_bytes)?;
        let v_lh = self.dev.alloc(kv_bytes)?;
        let attn_lh = self.dev.alloc(q_bytes)?;
        let gate_buf = self.dev.alloc(mlp_bytes)?;
        let up_buf = self.dev.alloc(mlp_bytes)?;

        // For seq == 1, LH [1, H, D] and HL [H, 1, D] are memory-identical so HL scratch
        // buffers are only needed for multi-token prefill.
        let hl_scratch = if seq > 1 {
            Some((
                self.dev.alloc(q_bytes)?,
                self.dev.alloc(kv_bytes)?,
                self.dev.alloc(kv_bytes)?,
                self.dev.alloc(q_bytes)?,
            ))
        } else {
            None
        };

        let use_tropical = should_use_tropical_kv(&self.kv_sparsity, total_seq);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let q_dim = layer.num_heads * layer.head_dim;

            // 1. Pre-attention RMSNorm
            self.dev.rms_norm_bf16(
                &hidden,
                Some(&layer.attn_norm_weight),
                &norm_buf,
                seq,
                hidden_size,
                layer.attn_norm_eps,
            )?;

            // 2. Q / K / V projections (Leech + FWHT + WY or BF16 + WY)
            layer
                .k_proj
                .forward_into(&self.dev, &norm_buf, &k_lh, seq, None, false)?;
            layer
                .v_proj
                .forward_into(&self.dev, &norm_buf, &v_lh, seq, None, false)?;

            let gate_opt = if layer.output_gate {
                let qg = layer.q_proj.forward(&self.dev, &norm_buf, seq, None, None)?;
                let head_rows = checked_mul(seq, layer.num_heads, "q_gate rows")?;
                let q_sliced = self.dev.slice_cols_bf16(
                    &qg,
                    head_rows,
                    layer.head_dim * 2,
                    0,
                    layer.head_dim,
                )?;
                let g_sliced = self.dev.slice_cols_bf16(
                    &qg,
                    head_rows,
                    layer.head_dim * 2,
                    layer.head_dim,
                    layer.head_dim,
                )?;
                self.dev
                    .copy_d2d(&q_lh, 0, &q_sliced, 0, seq * q_dim * 2)?;
                Some(g_sliced)
            } else {
                layer
                    .q_proj
                    .forward_into(&self.dev, &norm_buf, &q_lh, seq, None, false)?;
                None
            };

            // 3. Optional per-head QK RMSNorm (in-place on [seq * n_heads, head_dim])
            if let Some(ref qw) = layer.q_norm_weight {
                self.dev.rms_norm_bf16(
                    &q_lh,
                    Some(qw),
                    &q_lh,
                    seq * layer.num_heads,
                    layer.head_dim,
                    layer.qk_norm_eps,
                )?;
            }
            if let Some(ref kw) = layer.k_norm_weight {
                self.dev.rms_norm_bf16(
                    &k_lh,
                    Some(kw),
                    &k_lh,
                    seq * layer.num_kv_heads,
                    layer.head_dim,
                    layer.qk_norm_eps,
                )?;
            }

            // 4. 1D NeoX RoPE (full or partial rotary_dim)
            self.apply_rope_lh(&q_lh, seq, layer.num_heads, layer.head_dim, pos_offset)?;
            self.apply_rope_lh(&k_lh, seq, layer.num_kv_heads, layer.head_dim, pos_offset)?;

            // 5. Permute Q/K/V from LH to HL (zero-cost alias when seq == 1)
            let (q_hl_ref, k_hl_ref, v_hl_ref, attn_out_hl) = if let Some((
                ref q_hl,
                ref k_hl,
                ref v_hl,
                ref attn_hl,
            )) = hl_scratch
            {
                self.dev
                    .permute_lh_to_hl_bf16(&q_lh, q_hl, seq, layer.num_heads, layer.head_dim)?;
                self.dev.permute_lh_to_hl_bf16(
                    &k_lh,
                    k_hl,
                    seq,
                    layer.num_kv_heads,
                    layer.head_dim,
                )?;
                self.dev.permute_lh_to_hl_bf16(
                    &v_lh,
                    v_hl,
                    seq,
                    layer.num_kv_heads,
                    layer.head_dim,
                )?;
                (q_hl, k_hl, v_hl, attn_hl)
            } else {
                (&q_lh, &k_lh, &v_lh, &attn_lh)
            };

            // 6. Zero-sync on-device KV-cache append
            let layer_kv = &kv.layers[layer_idx];
            self.dev.kv_cache_append_bf16(
                k_hl_ref,
                &layer_kv.k_cache,
                layer.num_kv_heads,
                seq,
                kv.max_seq,
                pos_offset,
                layer.head_dim,
            )?;
            self.dev.kv_cache_append_bf16(
                v_hl_ref,
                &layer_kv.v_cache,
                layer.num_kv_heads,
                seq,
                kv.max_seq,
                pos_offset,
                layer.head_dim,
            )?;

            // 7. GQA FlashAttention (or Tropical (max, +) sparse KV routing)
            let scale = 1.0f32 / (layer.head_dim as f32).sqrt();
            if use_tropical {
                self.run_tropical_attention(
                    layer,
                    q_hl_ref,
                    layer_kv,
                    attn_out_hl,
                    seq,
                    pos_offset,
                    kv.max_seq,
                    scale,
                )?;
            } else {
                // Pass l_kv = kv.max_seq so head stride matches kv_cache_append_bf16;
                // Causal mode with causal_offset = pos_offset bounds reads strictly to
                // 0..(pos_offset + lq + 1) with zero copying.
                self.dev.flash_attention_gqa_bf16(
                    q_hl_ref,
                    &layer_kv.k_cache,
                    &layer_kv.v_cache,
                    attn_out_hl,
                    seq,
                    kv.max_seq,
                    layer.num_heads,
                    layer.num_kv_heads,
                    layer.head_dim,
                    scale,
                    AttentionMaskMode::Causal as u32,
                    pos_offset,
                )?;
            }

            // 8. Permute HL -> LH (when seq > 1) + optional sigmoid output gate
            if let Some((_, _, _, ref attn_hl)) = hl_scratch {
                self.dev.permute_hl_to_lh_bf16(
                    attn_hl,
                    &attn_lh,
                    seq,
                    layer.num_heads,
                    layer.head_dim,
                )?;
            }
            if let Some(ref gate) = gate_opt {
                self.dev
                    .sigmoid_gate_bf16(&attn_lh, gate, &attn_lh, seq * q_dim)?;
            }

            // 9. Output projection with fused residual add into `hidden`
            layer
                .o_proj
                .forward_into(&self.dev, &attn_lh, &hidden, seq, None, true)?;

            // 10. Pre-MLP RMSNorm
            self.dev.rms_norm_bf16(
                &hidden,
                Some(&layer.mlp_norm_weight),
                &norm_buf,
                seq,
                hidden_size,
                layer.mlp_norm_eps,
            )?;

            // 11. Gated MLP (SwiGLU or Bilinear) + down_proj with fused residual add
            layer
                .gate_proj
                .forward_into(&self.dev, &norm_buf, &gate_buf, seq, None, false)?;
            layer
                .up_proj
                .forward_into(&self.dev, &norm_buf, &up_buf, seq, None, false)?;
            let mlp_elems = checked_mul(seq, layer.intermediate_size, "mlp act elems")?;
            match layer.mlp_activation {
                MlpActivation::SwiGlu => {
                    self.dev
                        .swiglu_bf16(&gate_buf, &up_buf, &gate_buf, mlp_elems)?;
                }
                MlpActivation::Bilinear => {
                    self.dev
                        .emul_bf16(&gate_buf, &up_buf, &gate_buf, mlp_elems)?;
                }
            }
            layer
                .down_proj
                .forward_into(&self.dev, &gate_buf, &hidden, seq, None, true)?;
        }

        // Advance KV length only after all layers enqueue cleanly.
        kv.current_len = total_seq;

        // 12. Extract last token only & apply final RMSNorm
        if seq == 1 {
            self.dev.rms_norm_bf16(
                &hidden,
                Some(&self.final_norm_weight),
                &hidden,
                1,
                hidden_size,
                self.final_norm_eps,
            )?;
            Ok(hidden)
        } else {
            let row_bytes = checked_mul(hidden_size, 2, "last_hidden bytes")?;
            let last_h = self.dev.alloc(row_bytes)?;
            let last_off = (seq - 1) * row_bytes;
            self.dev.copy_d2d(&last_h, 0, &hidden, last_off, row_bytes)?;
            self.dev.rms_norm_bf16(
                &last_h,
                Some(&self.final_norm_weight),
                &last_h,
                1,
                hidden_size,
                self.final_norm_eps,
            )?;
            Ok(last_h)
        }
    }

    /// Run LM head (or tied `embedding_table`) on a single-token `[1, hidden_size]` BF16 buffer,
    /// returning `[1, vocab_size]` BF16 logits on device.
    fn run_lm_head_device(&self, last_h: &ComputeBuffer) -> Result<ComputeBuffer, GpuError> {
        if let Some(ref head) = self.lm_head {
            head.forward(&self.dev, last_h, 1, None, None)
        } else {
            let logits_bytes = checked_mul(self.config.vocab_size, 2, "logits bytes")?;
            let logits = self.dev.alloc(logits_bytes)?;
            self.dev.sgemm_bf16_nt(
                last_h,
                &self.embedding_table,
                &logits,
                1,
                self.config.vocab_size,
                self.config.hidden_size,
                None,
                false,
            )?;
            Ok(logits)
        }
    }

    /// Prefill (or continue) a sequence of `tokens` on GPU, updating `kv` in-place, and return
    /// vocabulary logits (`Vec<f32>` of length `vocab_size`) for the last token only.
    pub fn forward_tokens(
        &self,
        tokens: &[u32],
        kv: &mut GpuLlmKvCache,
    ) -> Result<Vec<f32>, GpuError> {
        let last_h = self.forward_last_hidden_device(tokens, kv)?;
        let logits_bf16 = self.run_lm_head_device(&last_h)?;
        self.dev
            .download_bf16_as_f32(&logits_bf16, self.config.vocab_size)
    }

    /// Decode a single autoregressive `token` at `kv.current_len` on GPU, updating `kv` in-place,
    /// and return vocabulary logits (`Vec<f32>` of length `vocab_size`).
    pub fn decode_token(&self, token: u32, kv: &mut GpuLlmKvCache) -> Result<Vec<f32>, GpuError> {
        self.forward_tokens(&[token], kv)
    }

    /// Prefill `tokens` on GPU and return the post-final-norm hidden state (`Vec<f32>` of length
    /// `hidden_size`) for the last token without running `lm_head`.
    pub fn forward_tokens_hidden(
        &self,
        tokens: &[u32],
        kv: &mut GpuLlmKvCache,
    ) -> Result<Vec<f32>, GpuError> {
        let last_h = self.forward_last_hidden_device(tokens, kv)?;
        self.dev
            .download_bf16_as_f32(&last_h, self.config.hidden_size)
    }

    /// Decode a single `token` on GPU and return its post-final-norm hidden state (`Vec<f32>` of
    /// length `hidden_size`) without running `lm_head`.
    pub fn decode_token_hidden(
        &self,
        token: u32,
        kv: &mut GpuLlmKvCache,
    ) -> Result<Vec<f32>, GpuError> {
        self.forward_tokens_hidden(&[token], kv)
    }

    /// Project a host post-final-norm hidden vector (`len == hidden_size`) through the GPU
    /// LM head (or tied embedding table) and download vocabulary logits.
    pub fn apply_lm_head(&self, hidden: &[f32]) -> Result<Vec<f32>, GpuError> {
        if hidden.len() != self.config.hidden_size {
            return Err(GpuError::InvalidArgument(format!(
                "apply_lm_head: expected hidden len {}, got {}",
                self.config.hidden_size,
                hidden.len()
            )));
        }
        let h_buf = self.dev.upload_f32_as_bf16(hidden)?;
        let logits_bf16 = self.run_lm_head_device(&h_buf)?;
        self.dev
            .download_bf16_as_f32(&logits_bf16, self.config.vocab_size)
    }
}

// ============================================================================
// Pure-CPU Unit Tests (Zero GPU Driver Required)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_accel::e8::HadamardMode;

    #[test]
    fn test_gpu_llm_backend_parse() {
        assert_eq!(GpuLlmBackend::parse("auto"), Some(GpuLlmBackend::Auto));
        assert_eq!(GpuLlmBackend::parse("AUTO"), Some(GpuLlmBackend::Auto));
        assert_eq!(GpuLlmBackend::parse("cuda"), Some(GpuLlmBackend::Cuda(0)));
        assert_eq!(GpuLlmBackend::parse("cuda:2"), Some(GpuLlmBackend::Cuda(2)));
        assert_eq!(GpuLlmBackend::parse("hip"), Some(GpuLlmBackend::Hip(0)));
        assert_eq!(GpuLlmBackend::parse("hip:1"), Some(GpuLlmBackend::Hip(1)));
        assert_eq!(GpuLlmBackend::parse("rocm"), Some(GpuLlmBackend::Hip(0)));
        assert_eq!(GpuLlmBackend::parse("rocm:3"), Some(GpuLlmBackend::Hip(3)));
        assert_eq!(GpuLlmBackend::parse("cpu"), None);
        assert_eq!(GpuLlmBackend::parse(""), None);
        assert_eq!(GpuLlmBackend::parse("cuda:notanint"), None);
        assert_eq!(GpuLlmBackend::parse("metal"), None);
    }

    #[test]
    fn test_gpu_llm_backend_open_without_drivers_returns_clean_err() {
        for backend in [
            GpuLlmBackend::Auto,
            GpuLlmBackend::Cuda(0),
            GpuLlmBackend::Hip(0),
        ] {
            let res = backend.open();
            #[cfg(target_os = "macos")]
            assert!(
                matches!(res, Err(GpuError::LibraryNotFound(_))),
                "expected Err(GpuError::LibraryNotFound(_)) for {backend:?} on macOS, got {:?}",
                res.err()
            );
            #[cfg(not(target_os = "macos"))]
            if let Err(e) = res {
                assert!(
                    matches!(e, GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }),
                    "unexpected error variant for {backend:?}: {e:?}"
                );
            }
        }
    }

    #[test]
    fn test_rms_norm_effective_weights_standard_and_one_plus() {
        let mut standard = RmsNorm::new(3, 1e-5);
        standard.weight = vec![0.5, 1.0, 2.0];
        assert_eq!(rms_norm_effective_weights(&standard), vec![0.5, 1.0, 2.0]);

        let mut one_plus = RmsNorm::new_one_plus(3, 1e-6);
        one_plus.weight = vec![0.25, -0.5, 0.0];
        assert_eq!(rms_norm_effective_weights(&one_plus), vec![1.25, 0.5, 1.0]);
    }

    #[test]
    fn test_wy_hadamard_conjugation_exact_equivalence() {
        let (out_f, in_f, k_rank) = (64, 64, 4);
        let raw: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32) * 0.17).sin() * 0.4 + if i % in_f == 7 { 8.0 } else { 0.0 })
            .collect();
        let mut lin = Linear::from_f32(klearu_accel::memory::ContiguousWeightStore::from_row_major(
            out_f, in_f, &raw,
        ));
        lin.quantize_to_leech_with_wy(LeechBits::Bit2_5, HadamardMode::Right, k_rank);

        let leech = lin.weights_leech.as_ref().unwrap();
        let wy_pre = lin.input_wy.as_ref().unwrap();
        let rb = leech.right_block();
        assert!(rb > 1);

        let x: Vec<f32> = (0..in_f).map(|i| ((i as f32) * 0.31).cos()).collect();

        // CPU order: x -> (x Q_pre) -> ((x Q_pre) H_R)
        let mut cpu_path = vec![0.0f32; in_f];
        wy_pre.apply_inverse(&x, 1, &mut cpu_path);
        fwht_block_inplace(&mut cpu_path, rb);

        // GPU linear_leech_bf16 order: x -> (x H_R) -> ((x H_R) Q_gpu) with Y_gpu = H_R Y_pre
        let y_gpu = conjugate_wy_y_for_hadamard(wy_pre, rb);
        let wy_gpu = CompactWy {
            y: y_gpu,
            t: wy_pre.t.clone(),
            dim: wy_pre.dim,
            k: wy_pre.k,
        };
        let mut x_h = x.clone();
        fwht_block_inplace(&mut x_h, rb);
        let mut gpu_path = vec![0.0f32; in_f];
        wy_gpu.apply_inverse(&x_h, 1, &mut gpu_path);

        for (a, b) in cpu_path.iter().zip(gpu_path.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "WY+FWHT conjugation mismatch: cpu={a}, gpu={b}"
            );
        }
    }

    #[test]
    fn test_extract_leech_raw_buffers_matches_kl24_payload() {
        let (rows, cols) = (8, 128);
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.23).sin() * 0.3)
            .collect();
        for bits in [LeechBits::Bit1_5, LeechBits::Bit2_5] {
            let store = ContiguousLeechWeightStore::from_f32_row_major(
                rows,
                cols,
                &data,
                bits,
                HadamardMode::Right,
            );
            let (codes, scales) = extract_leech_raw_buffers(&store);
            let serialized = store.to_bytes();
            let codes_len = rows * store.groups_per_row() * bits.bytes_per_group96();
            assert_eq!(codes.len(), codes_len);
            assert_eq!(scales.len(), rows * store.groups_per_row() * 2);
            assert_eq!(&codes[..], &serialized[28..28 + codes_len]);
            assert_eq!(&scales[..], &serialized[28 + codes_len..]);
        }
    }

    #[test]
    fn test_validate_model_accepts_standard_and_rejects_gated_deltanet() {
        let std_cfg = LlmConfig {
            vocab_size: 32,
            hidden_size: 32,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            num_layers: 2,
            max_seq_len: 64,
            ..LlmConfig::default()
        };
        let std_model = Model::new(std_cfg);
        assert_eq!(validate_model_for_gpu(&std_model).unwrap(), 64);

        let hybrid_cfg = LlmConfig {
            vocab_size: 32,
            hidden_size: 32,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            num_layers: 2,
            max_seq_len: 64,
            model_type: Some("qwen3_5_text".into()),
            layer_types: Some(vec!["linear_attention".into(), "full_attention".into()]),
            linear_num_key_heads: 4,
            linear_num_value_heads: 4,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            ..LlmConfig::default()
        };
        let hybrid_model = Model::new(hybrid_cfg);
        let err = validate_model_for_gpu(&hybrid_model).unwrap_err();
        assert!(
            matches!(err, GpuError::InvalidArgument(ref msg) if msg.contains("GatedDeltaNet")),
            "expected InvalidArgument mentioning GatedDeltaNet, got {err:?}"
        );
    }

    #[test]
    fn test_should_use_tropical_kv_trigger() {
        let mut cfg = KvSparsityConfig::default();
        assert!(!should_use_tropical_kv(&cfg, 2048));

        cfg = KvSparsityConfig::tropical_default(64);
        cfg.min_seq_len = 512;
        cfg.sink_tokens = 4;
        cfg.window_tokens = 128;
        assert!(!should_use_tropical_kv(&cfg, 511));
        assert!(should_use_tropical_kv(&cfg, 512)); // mid_len = 380 > 64

        // If middle window is smaller than or equal to top_k, stay on exact dense FlashAttention.
        cfg.tropical_top_k = 400;
        assert!(!should_use_tropical_kv(&cfg, 512)); // mid_len = 380 <= 400
        assert!(should_use_tropical_kv(&cfg, 600)); // mid_len = 468 > 400
    }
}
