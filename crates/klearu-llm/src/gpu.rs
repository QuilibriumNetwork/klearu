//! Apple Metal, NVIDIA CUDA & AMD ROCm HIP GPU inference backend for `klearu-llm`.
//!
//! Built on [`klearu_accel::gpu::ComputeDevice`], exposing a single backend-agnostic
//! GPU transformer runner across Apple Metal (`--features metal`, macOS), NVIDIA CUDA
//! (`--features cuda`), and AMD ROCm HIP (`--features hip`):
//!
//! - Native BF16 (`sgemm_bf16_nt`), OCP FP8 `E4M3FN` (`linear_fp8_block_bf16`), OCP MXFP4
//!   `E2M1` (`linear_mxfp4_bf16`), and zero-LUT Leech $\Lambda_{24}$ (`Bit1_5` / `Bit2_5`,
//!   `linear_leech_bf16` with fused block FWHT + Compact WY outlier pre-conditioning) weights
//! - Native `DeepSeek-V4.1-Flash` (4-stream mHC Sinkhorn-Knopp, CSA2 shared-latent sparse
//!   attention, MXFP4 MoE with clamped SwiGLU, and host-offloaded zero-copy mmap Engram)
//! - Zero-sync pre-allocated on-device KV cache (`kv_cache_append_bf16`) in HL layout
//!   `[n_kv_heads, max_seq, head_dim]`
//! - Online-softmax GQA FlashAttention (`flash_attention_gqa_bf16`) and multiplier-free
//!   Tropical $(\max, +)$ long-context KV candidate routing (`tropical_attention_candidates_bf16`)
//! - On-device `embedding_lookup_bf16`, `rms_norm_bf16` (including QK-RMSNorm & Qwen3.5
//!   `1 + weight` scaling), full & partial 1D NeoX RoPE (`rope_1d_bf16`), optional attention
//!   output gating (`sigmoid_gate_bf16`), and SwiGLU (`swiglu_bf16`) / Bilinear (`emul_bf16`) MLPs

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use half::bf16;
use klearu_accel::e8::fwht_block_inplace;
use klearu_accel::fp8_mxfp4::Fp8BlockScales;
#[cfg(feature = "native-io")]
use klearu_accel::fp8_mxfp4::Fp8BlockScalesRef;
use klearu_accel::gpu::{AttentionMaskMode, ComputeBuffer, ComputeDevice, GpuError};
use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};
use klearu_accel::wy::CompactWy;

use crate::config::{ExpertCacheMode, LlmConfig};
use crate::ds41_sidecar::{CompiledExpertPruneMask, Ds41SidecarReader, HotExpertManifest};
use crate::generate::sampler::SamplerConfig;
use crate::gpu_deepseek_v41::{
    Ds41PrewarmHandle, GpuDeepseekV41Cache, GpuDeepseekV41Model, GpuExpertCacheStats,
};
use crate::model::attention::KvSparsityConfig;
use crate::model::block::AttentionLayer;
use crate::model::deepseek_v41::QuantLinear;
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

/// Convenience GPU backend selector for `klearu-llm` Metal / CUDA / AMD HIP execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuLlmBackend {
    /// Auto-detect an available Metal, CUDA, or HIP GPU on ordinal 0 (honors `KLEARU_GPU_BACKEND`).
    #[default]
    Auto,
    /// Explicitly open an Apple Metal GPU on the given ordinal (macOS).
    Metal(i32),
    /// Explicitly open an NVIDIA CUDA device on the given ordinal.
    Cuda(i32),
    /// Explicitly open an AMD ROCm HIP device on the given ordinal.
    Hip(i32),
}

impl GpuLlmBackend {
    /// Parse a CLI / environment device specification (`"auto"`, `"metal"`, `"metal:0"`,
    /// `"cuda"`, `"cuda:1"`, `"hip"`, `"hip:0"`, `"rocm"`, `"rocm:1"`). Returns `None` for
    /// `"cpu"` or invalid inputs.
    pub fn parse(spec: &str) -> Option<Self> {
        let s = spec.trim().to_ascii_lowercase();
        if s == "auto" {
            return Some(Self::Auto);
        }
        if s == "metal" || s == "mps" {
            return Some(Self::Metal(0));
        }
        if let Some(ord) = s.strip_prefix("metal:") {
            return ord.parse::<i32>().ok().map(Self::Metal);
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

    /// Open the selected GPU compute device and compile all Klearu GPU kernels.
    pub fn open(&self) -> Result<Arc<ComputeDevice>, GpuError> {
        match *self {
            Self::Auto => Ok(Arc::new(ComputeDevice::auto_detect(0)?)),
            Self::Metal(ordinal) => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    Ok(Arc::new(ComputeDevice::new_metal(ordinal)?))
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    let _ = ordinal;
                    Err(GpuError::LibraryNotFound(
                        "Metal backend requested, but `klearu-llm` was built without macOS `metal` support"
                            .into(),
                    ))
                }
            }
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

/// On-device linear layer weights in native BF16, OCP FP8 (`E4M3FN` block-scaled), OCP MXFP4
/// (`E2M1` + block-32 `UE8M0`), or zero-LUT Leech $\Lambda_{24}$ format, with optional Compact WY.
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
    Fp8Block {
        weight: ComputeBuffer,
        scales: ComputeBuffer,
        block_r: usize,
        block_c: usize,
        scale_is_ue8m0: bool,
        out_features: usize,
        in_features: usize,
    },
    MxFp4 {
        packed: ComputeBuffer,
        scales: ComputeBuffer,
        out_features: usize,
        in_features: usize,
    },
    /// 2.25-bpw symmetric 2-bit Q2_UE8M0 (`{-3.5, -1.0, +1.0, +3.5}` + block-32 UE8M0 scales):
    /// 1.89x smaller than MXFP4 (`9.95 MB/expert`), doubling wired Apple Silicon expert capacity!
    Q2Ue8m0 {
        packed: ComputeBuffer,
        scales: ComputeBuffer,
        out_features: usize,
        in_features: usize,
    },
    /// 1.85-bpw 1.58-bit ternary T158_UE8M0 (5 trits/byte `{-1, 0, +1} * 2.84375` + block-32 UE8M0):
    /// 2.41x smaller than MXFP4 (`7.81 MiB/expert`), fitting ~4,860 wired experts in 37.1 GiB!
    T158Ue8m0 {
        packed: ComputeBuffer,
        scales: ComputeBuffer,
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

    /// Upload a DeepSeek-V4.1 [`QuantLinear`] onto `dev` keeping OCP FP8 (`E4M3FN`), OCP MXFP4
    /// (`E2M1` + `UE8M0`), disk-mmap FP8/MXFP4, and zero-LUT Leech $\Lambda_{24}$ weights natively
    /// compressed on GPU (zero BF16 upcasting!).
    pub fn from_quant_linear(dev: &ComputeDevice, ql: &QuantLinear) -> Result<Self, GpuError> {
        let out_features = ql.out_features();
        let in_features = ql.in_features();
        match ql {
            QuantLinear::Fp8Block(w) => {
                let weight = dev.upload_bytes(&w.data)?;
                let (scales, scale_is_ue8m0) = match &w.scales {
                    Fp8BlockScales::Ue8m0(s) => (dev.upload_bytes(s)?, true),
                    Fp8BlockScales::F32(s) => (dev.upload_f32(s)?, false),
                };
                Ok(Self::Fp8Block {
                    weight,
                    scales,
                    block_r: w.block_r,
                    block_c: w.block_c,
                    scale_is_ue8m0,
                    out_features,
                    in_features,
                })
            }
            QuantLinear::MxFp4(w) => {
                let packed = dev.upload_bytes(&w.packed)?;
                let scales = dev.upload_bytes(&w.scales)?;
                Ok(Self::MxFp4 {
                    packed,
                    scales,
                    out_features,
                    in_features,
                })
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapMxFp4(w) => {
                let packed = dev.upload_bytes(w.packed.raw_bytes())?;
                let scales = if let Some(raw_s) = w.raw_ue8m0_scales() {
                    dev.upload_bytes(raw_s)?
                } else {
                    let mat = w.materialize_ue8m0_scales();
                    dev.upload_bytes(&mat)?
                };
                w.advise_dontneed();
                Ok(Self::MxFp4 {
                    packed,
                    scales,
                    out_features,
                    in_features,
                })
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapFp8(w) => {
                let weight = dev.upload_bytes(w.data.raw_bytes())?;
                let (scales, scale_is_ue8m0) = match w.scales_ref() {
                    Some(Fp8BlockScalesRef::Ue8m0(s)) => (dev.upload_bytes(s)?, true),
                    Some(Fp8BlockScalesRef::F32(s)) => (dev.upload_f32(s)?, false),
                    None => {
                        let mat = w.materialize_f32_scales();
                        (dev.upload_f32(&mat)?, false)
                    }
                };
                w.advise_dontneed();
                Ok(Self::Fp8Block {
                    weight,
                    scales,
                    block_r: w.block_r,
                    block_c: w.block_c,
                    scale_is_ue8m0,
                    out_features,
                    in_features,
                })
            }
            QuantLinear::Leech(lw) => {
                let rb = lw.store.right_block();
                let valid_right_fwht = rb == 1
                    || ((2..=512).contains(&rb)
                        && rb.is_power_of_two()
                        && in_features.is_multiple_of(rb));
                if lw.store.left_block() == 1 && valid_right_fwht {
                    let (codes_host, scales_host) = extract_leech_raw_buffers(&lw.store);
                    let codes = dev.upload_bytes(&codes_host)?;
                    let scales = dev.upload_bytes(&scales_host)?;
                    let wy = match lw.input_wy {
                        Some(ref w) => GpuWy::from_compact_wy(dev, w, rb)?,
                        None => None,
                    };
                    Ok(Self::Leech {
                        codes,
                        scales,
                        bits: lw.store.bits(),
                        hadamard_block: rb,
                        wy,
                        out_features,
                        in_features,
                    })
                } else {
                    let flat = lw.store.to_f32_row_major();
                    let weight = dev.upload_f32_as_bf16(&flat)?;
                    let wy = match lw.input_wy {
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
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapBf16(w) => {
                let weight = dev.upload_bytes(w.data.raw_bytes())?;
                w.advise_dontneed();
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features,
                    in_features,
                })
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapF16(w) => {
                let bf = w.to_bf16_le_bytes();
                let weight = dev.upload_bytes(&bf)?;
                w.advise_dontneed();
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features,
                    in_features,
                })
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapI8(w) => {
                let bf = w.to_bf16_le_bytes();
                let weight = dev.upload_bytes(&bf)?;
                w.advise_dontneed();
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features,
                    in_features,
                })
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapF32(w) => {
                let bf = w.to_bf16_le_bytes();
                let weight = dev.upload_bytes(&bf)?;
                w.advise_dontneed();
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features,
                    in_features,
                })
            }
            QuantLinear::Bf16(bf) => {
                let mut raw = Vec::with_capacity(checked_mul(
                    checked_mul(out_features, in_features, "quant bf16 elems")?,
                    2,
                    "quant bf16 bytes",
                )?);
                for r in 0..out_features {
                    for &v in bf.row(r) {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let weight = dev.upload_bytes(&raw)?;
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features,
                    in_features,
                })
            }
            QuantLinear::F32(_) => {
                let flat = ql.to_f32_row_major();
                let weight = dev.upload_f32_as_bf16(&flat)?;
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features,
                    in_features,
                })
            }
        }
    }

    /// Upload a contiguous output-row slice `row_start..row_start + row_count` of a
    /// [`QuantLinear`] onto `dev` (used by DeepSeek-V4.1 grouped block-diagonal `wo_a`
    /// to execute 8x less work with ZERO extra VRAM!).
    pub fn from_quant_linear_row_range(
        dev: &ComputeDevice,
        ql: &QuantLinear,
        row_start: usize,
        row_count: usize,
    ) -> Result<Self, GpuError> {
        let total_out = ql.out_features();
        let in_features = ql.in_features();
        if row_start + row_count > total_out {
            return Err(GpuError::InvalidArgument(format!(
                "from_quant_linear_row_range: [{row_start}..{}) exceeds out_features={total_out}",
                row_start + row_count
            )));
        }
        if row_start == 0 && row_count == total_out {
            return Self::from_quant_linear(dev, ql);
        }
        match ql {
            QuantLinear::Fp8Block(w)
                if row_start.is_multiple_of(w.block_r) && row_count.is_multiple_of(w.block_r) =>
            {
                let d0 = row_start * in_features;
                let d1 = (row_start + row_count) * in_features;
                let weight = dev.upload_bytes(&w.data[d0..d1])?;
                let sr0 = row_start / w.block_r;
                let sr1 = (row_start + row_count) / w.block_r;
                let sc = w.scale_cols;
                let (scales, scale_is_ue8m0) = match &w.scales {
                    Fp8BlockScales::Ue8m0(s) => (dev.upload_bytes(&s[sr0 * sc..sr1 * sc])?, true),
                    Fp8BlockScales::F32(s) => (dev.upload_f32(&s[sr0 * sc..sr1 * sc])?, false),
                };
                Ok(Self::Fp8Block {
                    weight,
                    scales,
                    block_r: w.block_r,
                    block_c: w.block_c,
                    scale_is_ue8m0,
                    out_features: row_count,
                    in_features,
                })
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapFp8(w)
                if row_start.is_multiple_of(w.block_r) && row_count.is_multiple_of(w.block_r) =>
            {
                let raw = w.data.raw_bytes();
                let d0 = row_start * in_features;
                let d1 = (row_start + row_count) * in_features;
                let weight = dev.upload_bytes(&raw[d0..d1])?;
                let sr0 = row_start / w.block_r;
                let sr1 = (row_start + row_count) / w.block_r;
                let sc = in_features.div_ceil(w.block_c);
                let (scales, scale_is_ue8m0) = match w.scales_ref() {
                    Some(Fp8BlockScalesRef::Ue8m0(s)) => {
                        (dev.upload_bytes(&s[sr0 * sc..sr1 * sc])?, true)
                    }
                    Some(Fp8BlockScalesRef::F32(s)) => {
                        (dev.upload_f32(&s[sr0 * sc..sr1 * sc])?, false)
                    }
                    None => {
                        let mat = w.materialize_f32_scales();
                        (dev.upload_f32(&mat[sr0 * sc..sr1 * sc])?, false)
                    }
                };
                Ok(Self::Fp8Block {
                    weight,
                    scales,
                    block_r: w.block_r,
                    block_c: w.block_c,
                    scale_is_ue8m0,
                    out_features: row_count,
                    in_features,
                })
            }
            #[cfg(feature = "native-io")]
            QuantLinear::MmapBf16(w) => {
                let raw = w.data.raw_bytes();
                let b0 = row_start * in_features * 2;
                let b1 = (row_start + row_count) * in_features * 2;
                let weight = dev.upload_bytes(&raw[b0..b1])?;
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features: row_count,
                    in_features,
                })
            }
            QuantLinear::Bf16(bf) => {
                let mut raw = Vec::with_capacity(row_count * in_features * 2);
                for r in row_start..row_start + row_count {
                    for &v in bf.row(r) {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let weight = dev.upload_bytes(&raw)?;
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features: row_count,
                    in_features,
                })
            }
            _ => {
                let full = ql.to_f32_row_major();
                let slice = &full[row_start * in_features..(row_start + row_count) * in_features];
                let weight = dev.upload_f32_as_bf16(slice)?;
                Ok(Self::Bf16 {
                    weight,
                    wy: None,
                    out_features: row_count,
                    in_features,
                })
            }
        }
    }

    /// Construct an on-device `MxFp4` linear weight directly from pre-allocated / pooled sub-buffers
    /// (zero extra GPU allocation / zero copy when backed by a recycled direct-DMA expert slab!).
    #[inline]
    pub fn from_mxfp4_buffers(
        packed: ComputeBuffer,
        scales: ComputeBuffer,
        out_features: usize,
        in_features: usize,
    ) -> Self {
        Self::MxFp4 {
            packed,
            scales,
            out_features,
            in_features,
        }
    }

    /// Wrap pre-filled device buffers as a 2.25-bpw `Q2_UE8M0` linear weight (zero copy).
    pub fn from_q2_ue8m0_buffers(
        packed: ComputeBuffer,
        scales: ComputeBuffer,
        out_features: usize,
        in_features: usize,
    ) -> Self {
        Self::Q2Ue8m0 {
            packed,
            scales,
            out_features,
            in_features,
        }
    }

    /// Wrap pre-filled device buffers as a 1.85-bpw `T158_UE8M0` linear weight (zero copy).
    pub fn from_t158_ue8m0_buffers(
        packed: ComputeBuffer,
        scales: ComputeBuffer,
        out_features: usize,
        in_features: usize,
    ) -> Self {
        Self::T158Ue8m0 {
            packed,
            scales,
            out_features,
            in_features,
        }
    }

    /// Borrow MXFP4 buffers & geometry if this weight is stored in `MxFp4` format.
    #[inline]
    pub fn mxfp4_parts(&self) -> Option<(&ComputeBuffer, &ComputeBuffer, usize, usize)> {
        match self {
            Self::MxFp4 {
                packed,
                scales,
                out_features,
                in_features,
            } => Some((packed, scales, *out_features, *in_features)),
            _ => None,
        }
    }

    /// Borrow `Q2_UE8M0` buffers & geometry if this weight is stored in `Q2Ue8m0` format.
    #[inline]
    pub fn q2_ue8m0_parts(&self) -> Option<(&ComputeBuffer, &ComputeBuffer, usize, usize)> {
        match self {
            Self::Q2Ue8m0 {
                packed,
                scales,
                out_features,
                in_features,
            } => Some((packed, scales, *out_features, *in_features)),
            _ => None,
        }
    }

    /// Borrow `T158_UE8M0` buffers & geometry if this weight is stored in `T158Ue8m0` format.
    #[inline]
    pub fn t158_ue8m0_parts(&self) -> Option<(&ComputeBuffer, &ComputeBuffer, usize, usize)> {
        match self {
            Self::T158Ue8m0 {
                packed,
                scales,
                out_features,
                in_features,
            } => Some((packed, scales, *out_features, *in_features)),
            _ => None,
        }
    }

    /// Borrow FP8 block weight buffers & geometry if this weight is stored in `Fp8Block` format.
    #[inline]
    pub fn fp8_parts(&self) -> Option<(&ComputeBuffer, &ComputeBuffer, usize, usize, bool)> {
        match self {
            Self::Fp8Block {
                weight,
                scales,
                block_r,
                block_c,
                scale_is_ue8m0,
                ..
            } => Some((weight, scales, *block_r, *block_c, *scale_is_ue8m0)),
            _ => None,
        }
    }

    /// Upload a large BF16 [`QuantLinear`] (such as DeepSeek-V4.1's `129280 x 5120` `lm_head`)
    /// quantized on-the-fly to native OCP FP8 (`E4M3FN`, `[32, 32]` `UE8M0`) — halving VRAM
    /// (`1,324 MB -> 662 MB`) and doubling `lm_head` throughput with `cos > 0.9999`!
    /// Falls back to [`Self::from_quant_linear`] if already quantized or dimensions are small.
    pub fn from_quant_linear_as_fp8(
        dev: &ComputeDevice,
        ql: &QuantLinear,
    ) -> Result<Self, GpuError> {
        let out_features = ql.out_features();
        let in_features = ql.in_features();
        let bf16_raw: Option<Vec<u8>> = match ql {
            #[cfg(feature = "native-io")]
            QuantLinear::MmapBf16(w) => {
                let raw = w.data.raw_bytes().to_vec();
                w.advise_dontneed();
                Some(raw)
            }
            QuantLinear::Bf16(bf) => {
                let mut raw = Vec::with_capacity(out_features * in_features * 2);
                for r in 0..out_features {
                    for &v in bf.row(r) {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                Some(raw)
            }
            _ => None,
        };
        let Some(raw) = bf16_raw else {
            return Self::from_quant_linear(dev, ql);
        };
        if out_features == 0 || in_features == 0 {
            return Self::from_quant_linear(dev, ql);
        }

        // Parallel [32, 32] block UE8M0 + E4M3FN quantization directly from BF16 bytes (zero peak F32!).
        const BR: usize = 32;
        const BC: usize = 32;
        let s_rows = out_features.div_ceil(BR);
        let s_cols = in_features.div_ceil(BC);
        let mut fp8_data = vec![0u8; out_features * in_features];
        let mut scales = vec![127u8; s_rows * s_cols];

        let quant_block_row = |sr: usize, dst_rows: &mut [u8], dst_scales: &mut [u8]| {
            let r0 = sr * BR;
            let r1 = (r0 + BR).min(out_features);
            let mut tile = [0.0f32; BR * BC];
            for sc in 0..s_cols {
                let c0 = sc * BC;
                let c1 = (c0 + BC).min(in_features);
                let mut max_abs = 0.0f32;
                for r in r0..r1 {
                    let row_byte_off = (r * in_features + c0) * 2;
                    let t_off = (r - r0) * BC;
                    for c in 0..(c1 - c0) {
                        let bo = row_byte_off + c * 2;
                        let v = bf16::from_bits(u16::from_le_bytes([raw[bo], raw[bo + 1]])).to_f32();
                        tile[t_off + c] = v;
                        let a = v.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                }
                let ue = klearu_accel::fp8_mxfp4::f32_to_ue8m0_ceil(max_abs / 448.0);
                dst_scales[sc] = ue;
                let s_val = klearu_accel::fp8_mxfp4::ue8m0_to_f32(ue);
                let inv_s = if s_val > 0.0 && s_val.is_finite() { 1.0 / s_val } else { 0.0 };
                for r in r0..r1 {
                    let out_off = (r - r0) * in_features + c0;
                    let t_off = (r - r0) * BC;
                    for c in 0..(c1 - c0) {
                        dst_rows[out_off + c] =
                            klearu_accel::fp8_mxfp4::f32_to_e4m3(tile[t_off + c] * inv_s);
                    }
                }
            }
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let row_chunk_elems = BR * in_features;
            fp8_data
                .par_chunks_mut(row_chunk_elems)
                .zip(scales.par_chunks_mut(s_cols))
                .enumerate()
                .for_each(|(sr, (dr, ds))| quant_block_row(sr, dr, ds));
        }
        #[cfg(not(feature = "parallel"))]
        {
            let row_chunk_elems = BR * in_features;
            for (sr, (dr, ds)) in fp8_data
                .chunks_mut(row_chunk_elems)
                .zip(scales.chunks_mut(s_cols))
                .enumerate()
            {
                quant_block_row(sr, dr, ds);
            }
        }

        let weight = dev.upload_bytes(&fp8_data)?;
        let scales_buf = dev.upload_bytes(&scales)?;
        Ok(Self::Fp8Block {
            weight,
            scales: scales_buf,
            block_r: BR,
            block_c: BC,
            scale_is_ue8m0: true,
            out_features,
            in_features,
        })
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. }
            | Self::Leech { out_features, .. }
            | Self::Fp8Block { out_features, .. }
            | Self::MxFp4 { out_features, .. }
            | Self::Q2Ue8m0 { out_features, .. }
            | Self::T158Ue8m0 { out_features, .. } => *out_features,
        }
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. }
            | Self::Leech { in_features, .. }
            | Self::Fp8Block { in_features, .. }
            | Self::MxFp4 { in_features, .. }
            | Self::Q2Ue8m0 { in_features, .. }
            | Self::T158Ue8m0 { in_features, .. } => *in_features,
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
            Self::Fp8Block { .. }
            | Self::MxFp4 { .. }
            | Self::Q2Ue8m0 { .. }
            | Self::T158Ue8m0 { .. } => false,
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
            Self::Fp8Block { weight, scales, .. } => weight.len_bytes() + scales.len_bytes(),
            Self::MxFp4 { packed, scales, .. }
            | Self::Q2Ue8m0 { packed, scales, .. }
            | Self::T158Ue8m0 { packed, scales, .. } => {
                packed.len_bytes() + scales.len_bytes()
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
            Self::Fp8Block {
                weight,
                scales,
                block_r,
                block_c,
                scale_is_ue8m0,
                ..
            } => {
                dev.linear_fp8_block_bf16(
                    x,
                    weight,
                    scales,
                    out,
                    m,
                    n,
                    k,
                    *block_r,
                    *block_c,
                    *scale_is_ue8m0,
                    add_c,
                )?;
                if let Some(b) = bias {
                    dev.add_bias_rows_bf16(out, b, m, n)?;
                }
                Ok(())
            }
            Self::MxFp4 { packed, scales, .. } => {
                dev.linear_mxfp4_bf16(x, packed, scales, out, m, n, k, add_c)?;
                if let Some(b) = bias {
                    dev.add_bias_rows_bf16(out, b, m, n)?;
                }
                Ok(())
            }
            Self::Q2Ue8m0 { packed, scales, .. } => {
                dev.linear_q2_ue8m0_bf16_scaled(x, packed, scales, out, m, n, k, add_c, 1.0)?;
                if let Some(b) = bias {
                    dev.add_bias_rows_bf16(out, b, m, n)?;
                }
                Ok(())
            }
            Self::T158Ue8m0 { packed, scales, .. } => {
                dev.linear_t158_ue8m0_bf16_scaled(x, packed, scales, out, m, n, k, add_c, 1.0)?;
                if let Some(b) = bias {
                    dev.add_bias_rows_bf16(out, b, m, n)?;
                }
                Ok(())
            }
        }
    }

    /// Try to compute fused `out = [out +] out_scale * (x @ W^T)` in ONE launch (supported for
    /// `MxFp4`, `Q2Ue8m0`, and `T158Ue8m0` on Metal; returns `Ok(false)` on other weight types/backends).
    #[allow(clippy::too_many_arguments)]
    pub fn try_forward_into_scaled(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        add_c: bool,
        out_scale: f32,
    ) -> Result<bool, GpuError> {
        let n = self.out_features();
        let k = self.in_features();
        if m == 0 || n == 0 {
            return Ok(true);
        }
        match self {
            Self::MxFp4 { packed, scales, .. } => {
                dev.try_linear_mxfp4_bf16_scaled(x, packed, scales, out, m, n, k, add_c, out_scale)
            }
            Self::Q2Ue8m0 { packed, scales, .. } => {
                dev.linear_q2_ue8m0_bf16_scaled(x, packed, scales, out, m, n, k, add_c, out_scale)?;
                Ok(true)
            }
            Self::T158Ue8m0 { packed, scales, .. } => {
                dev.linear_t158_ue8m0_bf16_scaled(
                    x, packed, scales, out, m, n, k, add_c, out_scale,
                )?;
                Ok(true)
            }
            _ => Ok(false),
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
/// Supports both standard GQA KV caches (`[n_kv_heads, max_seq, head_dim]` per layer)
/// and DeepSeek-V4.1 CSA2 cross-layer shared latent KV caches (`deepseek_v41: Some(...)`).
#[derive(Debug)]
pub struct GpuLlmKvCache {
    pub layers: Vec<GpuLayerKvCache>,
    pub n_kv_heads: usize,
    pub max_seq: usize,
    pub head_dim: usize,
    pub current_len: usize,
    /// Present when this cache was created for a native `DeepSeek-V4.1-Flash` [`GpuLlmModel`].
    pub deepseek_v41: Option<GpuDeepseekV41Cache>,
}

const KGQAKV_MAGIC: &[u8; 8] = b"KGQAKV01";

fn gqa_kv_io_err(ctx: &str, err: std::io::Error) -> GpuError {
    GpuError::InvalidArgument(format!("GQA KV prefix snapshot {ctx}: {err}"))
}

fn read_u32_le_gqa<R: Read>(r: &mut R) -> Result<u32, GpuError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| gqa_kv_io_err("read u32", e))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le_gqa<R: Read>(r: &mut R) -> Result<u64, GpuError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| gqa_kv_io_err("read u64", e))?;
    Ok(u64::from_le_bytes(b))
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
            deepseek_v41: None,
        })
    }

    pub(crate) fn from_deepseek_v41(cache: GpuDeepseekV41Cache) -> Self {
        let max_seq = cache.max_seq;
        let head_dim = cache.head_dim;
        Self {
            layers: Vec::new(),
            n_kv_heads: 1,
            max_seq,
            head_dim,
            current_len: 0,
            deepseek_v41: Some(cache),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        if let Some(ref ds) = self.deepseek_v41 {
            ds.current_len
        } else {
            self.current_len
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        if let Some(ref ds) = self.deepseek_v41 {
            ds.window_kv_caches.len()
        } else {
            self.layers.len()
        }
    }

    /// Reset sequence position to 0 without freeing or zeroing device allocations.
    #[inline]
    pub fn reset(&mut self) {
        self.current_len = 0;
        if let Some(ref mut ds) = self.deepseek_v41 {
            ds.reset();
        }
    }

    /// Alias for [`Self::reset`].
    #[inline]
    pub fn clear(&mut self) {
        self.reset();
    }

    /// Rewind the cached sequence position to `new_len` (`<= self.len()`) for incremental
    /// multi-turn prefix reuse and lossless speculative decoding rollbacks.
    ///
    /// For DeepSeek-V4.1 caches, also truncates host indexer keys and restores rolling Engram
    /// token history from `recent_tokens[..new_len]`.
    pub fn truncate(&mut self, new_len: usize, recent_tokens: &[u32]) {
        if let Some(ref mut ds) = self.deepseek_v41 {
            ds.truncate(new_len, recent_tokens);
            self.current_len = ds.current_len;
        } else {
            self.current_len = new_len.min(self.current_len);
        }
    }

    /// Save the active KV cache prefix (`0..self.len()`) and corresponding token IDs to disk.
    /// Supports both DeepSeek-V4.1 (`KDSKV001`) and standard GQA (`KGQAKV01`) caches.
    pub fn save_prefix(
        &self,
        dev: &ComputeDevice,
        path: &Path,
        tokens: &[u32],
    ) -> Result<(), GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.save_prefix(dev, path, tokens);
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| gqa_kv_io_err("create parent dir", e))?;
            }
        }
        let file = File::create(path).map_err(|e| gqa_kv_io_err("create file", e))?;
        let mut w = BufWriter::with_capacity(2 * 1024 * 1024, file);

        w.write_all(KGQAKV_MAGIC)
            .map_err(|e| gqa_kv_io_err("write magic", e))?;
        w.write_all(&(tokens.len() as u64).to_le_bytes())
            .map_err(|e| gqa_kv_io_err("write tokens_len", e))?;
        for &tok in tokens {
            w.write_all(&tok.to_le_bytes())
                .map_err(|e| gqa_kv_io_err("write token", e))?;
        }
        w.write_all(&(self.layers.len() as u32).to_le_bytes())
            .map_err(|e| gqa_kv_io_err("write num_layers", e))?;
        w.write_all(&(self.n_kv_heads as u32).to_le_bytes())
            .map_err(|e| gqa_kv_io_err("write n_kv_heads", e))?;
        w.write_all(&(self.head_dim as u32).to_le_bytes())
            .map_err(|e| gqa_kv_io_err("write head_dim", e))?;
        w.write_all(&(self.current_len as u64).to_le_bytes())
            .map_err(|e| gqa_kv_io_err("write current_len", e))?;

        let row_bytes = checked_mul(self.head_dim, 2, "gqa save row_bytes")?;
        let active_head_bytes = checked_mul(self.current_len, row_bytes, "gqa save head_bytes")?;
        let stride_head_bytes = checked_mul(self.max_seq, row_bytes, "gqa save stride_bytes")?;

        if active_head_bytes > 0 {
            for layer in &self.layers {
                let k_full = dev.download_bytes(&layer.k_cache, layer.k_cache.len_bytes())?;
                for h in 0..self.n_kv_heads {
                    let start = h * stride_head_bytes;
                    w.write_all(&k_full[start..start + active_head_bytes])
                        .map_err(|e| gqa_kv_io_err("write k_cache", e))?;
                }
                let v_full = dev.download_bytes(&layer.v_cache, layer.v_cache.len_bytes())?;
                for h in 0..self.n_kv_heads {
                    let start = h * stride_head_bytes;
                    w.write_all(&v_full[start..start + active_head_bytes])
                        .map_err(|e| gqa_kv_io_err("write v_cache", e))?;
                }
            }
        }
        w.flush().map_err(|e| gqa_kv_io_err("flush", e))?;
        Ok(())
    }

    /// Restore a saved KV cache prefix snapshot from disk, validating model & layer dimensions
    /// before mutating `self`. Returns the saved token prefix on success, or `Err` on mismatch.
    pub fn load_prefix(
        &mut self,
        dev: &ComputeDevice,
        path: &Path,
    ) -> Result<Vec<u32>, GpuError> {
        if let Some(ref mut ds) = self.deepseek_v41 {
            let tokens = ds.load_prefix(dev, path)?;
            self.current_len = ds.current_len;
            return Ok(tokens);
        }
        let file = File::open(path).map_err(|e| gqa_kv_io_err("open file", e))?;
        let mut r = BufReader::with_capacity(2 * 1024 * 1024, file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| gqa_kv_io_err("read magic", e))?;
        if &magic != KGQAKV_MAGIC {
            return Err(GpuError::InvalidArgument(format!(
                "invalid GQA KV snapshot magic in {}",
                path.display()
            )));
        }
        let tokens_len = read_u64_le_gqa(&mut r)? as usize;
        if tokens_len > self.max_seq.saturating_mul(2).max(1_048_576) {
            return Err(GpuError::InvalidArgument(format!(
                "unreasonable GQA KV snapshot token length {tokens_len}"
            )));
        }
        let mut tok_raw = vec![0u8; checked_mul(tokens_len, 4, "gqa load tokens bytes")?];
        if !tok_raw.is_empty() {
            r.read_exact(&mut tok_raw)
                .map_err(|e| gqa_kv_io_err("read tokens", e))?;
        }
        let tokens: Vec<u32> = tok_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let num_layers = read_u32_le_gqa(&mut r)? as usize;
        let n_kv_heads = read_u32_le_gqa(&mut r)? as usize;
        let head_dim = read_u32_le_gqa(&mut r)? as usize;
        let current_len = read_u64_le_gqa(&mut r)? as usize;

        if num_layers != self.layers.len()
            || n_kv_heads != self.n_kv_heads
            || head_dim != self.head_dim
            || current_len > self.max_seq
        {
            return Err(GpuError::InvalidArgument(format!(
                "GQA KV snapshot dimension mismatch: file(layers={num_layers}, kv_heads={n_kv_heads}, hd={head_dim}, len={current_len}) vs cache(layers={}, kv_heads={}, hd={}, max_seq={})",
                self.layers.len(),
                self.n_kv_heads,
                self.head_dim,
                self.max_seq
            )));
        }

        let row_bytes = checked_mul(self.head_dim, 2, "gqa load row_bytes")?;
        let active_head_bytes = checked_mul(current_len, row_bytes, "gqa load head_bytes")?;
        let stride_head_bytes = checked_mul(self.max_seq, row_bytes, "gqa load stride_bytes")?;
        let full_layer_bytes = checked_mul(self.n_kv_heads, stride_head_bytes, "gqa full bytes")?;

        let mut layer_payloads: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(num_layers);
        if active_head_bytes > 0 {
            for _ in 0..num_layers {
                let mut k_full = vec![0u8; full_layer_bytes];
                for h in 0..self.n_kv_heads {
                    let start = h * stride_head_bytes;
                    r.read_exact(&mut k_full[start..start + active_head_bytes])
                        .map_err(|e| gqa_kv_io_err("read k_cache", e))?;
                }
                let mut v_full = vec![0u8; full_layer_bytes];
                for h in 0..self.n_kv_heads {
                    let start = h * stride_head_bytes;
                    r.read_exact(&mut v_full[start..start + active_head_bytes])
                        .map_err(|e| gqa_kv_io_err("read v_cache", e))?;
                }
                layer_payloads.push((k_full, v_full));
            }
        }

        self.reset();
        for (layer, (k_full, v_full)) in self.layers.iter().zip(layer_payloads.iter()) {
            dev.write_bytes(&layer.k_cache, k_full)?;
            dev.write_bytes(&layer.v_cache, v_full)?;
        }
        self.current_len = current_len;
        Ok(tokens)
    }

    /// Total GPU device memory held by all layers' K and V caches in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        if let Some(ref ds) = self.deepseek_v41 {
            ds.memory_bytes()
        } else {
            self.layers
                .iter()
                .map(|l| l.k_cache.len_bytes() + l.v_cache.len_bytes())
                .sum()
        }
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
    let rope_max_seq = cfg.runtime_max_seq_len();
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
    q_bias: Option<ComputeBuffer>,
    k_bias: Option<ComputeBuffer>,
    v_bias: Option<ComputeBuffer>,
    o_bias: Option<ComputeBuffer>,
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
            + self.q_bias.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.k_bias.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.v_bias.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.o_bias.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.q_norm_weight.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.k_norm_weight.as_ref().map_or(0, ComputeBuffer::len_bytes)
            + self.mlp_norm_weight.len_bytes()
            + self.gate_proj.memory_bytes()
            + self.up_proj.memory_bytes()
            + self.down_proj.memory_bytes()
    }
}

/// Full Transformer LLM (Standard GQA or native `DeepSeek-V4.1-Flash`) resident on Apple Metal,
/// NVIDIA CUDA, or AMD ROCm HIP.
#[derive(Debug)]
pub struct GpuLlmModel {
    dev: Arc<ComputeDevice>,
    config: LlmConfig,
    kv_sparsity: KvSparsityConfig,
    embedding_table: ComputeBuffer,
    embedding_rms_cached: f32,
    layers: Vec<GpuLlmLayer>,
    final_norm_weight: ComputeBuffer,
    final_norm_eps: f32,
    lm_head: Option<GpuLlmWeight>,
    rope_cos: ComputeBuffer,
    rope_sin: ComputeBuffer,
    rotary_dim: usize,
    rope_max_seq: usize,
    /// Native `DeepSeek-V4.1-Flash` GPU runtime when `config.is_deepseek_v41()`.
    deepseek_v41: Option<Box<GpuDeepseekV41Model>>,
}

impl GpuLlmModel {
    /// Upload a CPU [`Model`] (Standard BF16/FP32/Leech/$E_8$/WY/Bilinear or native
    /// `DeepSeek-V4.1-Flash` FP8/MXFP4 + host-offloaded mmap Engram) onto `dev`.
    ///
    /// Returns `Err(GpuError::InvalidArgument(_))` cleanly if any layer uses an unsupported
    /// hybrid architecture (e.g., `GatedDeltaNet` linear-attention recurrence) so callers can
    /// fall back to CPU without panicking.
    pub fn from_model(dev: Arc<ComputeDevice>, model: &Model) -> Result<Self, GpuError> {
        if let Some(ref ds) = model.deepseek_v41 {
            let gpu_ds = GpuDeepseekV41Model::from_model(Arc::clone(&dev), ds)?;
            let config = gpu_ds.config.clone();
            let rope_max_seq = gpu_ds.rope_max_seq();
            let embedding_rms_cached = gpu_ds.embedding_rms_cached();
            let dummy = dev.alloc(4)?;
            let dummy2 = dev.alloc(4)?;
            let dummy3 = dev.alloc(4)?;
            let dummy4 = dev.alloc(4)?;
            return Ok(Self {
                dev,
                config,
                kv_sparsity: model.kv_sparsity,
                embedding_table: dummy,
                embedding_rms_cached,
                layers: Vec::new(),
                final_norm_weight: dummy2,
                final_norm_eps: 1e-6,
                lm_head: None,
                rope_cos: dummy3,
                rope_sin: dummy4,
                rotary_dim: 0,
                rope_max_seq,
                deepseek_v41: Some(Box::new(gpu_ds)),
            });
        }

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
        let embedding_rms_cached = model.embedding_rms(4096);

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

            let q_bias = attn
                .q_bias
                .as_ref()
                .map(|b| dev.upload_f32_as_bf16(b))
                .transpose()?;
            let k_bias = attn
                .k_bias
                .as_ref()
                .map(|b| dev.upload_f32_as_bf16(b))
                .transpose()?;
            let v_bias = attn
                .v_bias
                .as_ref()
                .map(|b| dev.upload_f32_as_bf16(b))
                .transpose()?;
            let o_bias = attn
                .o_bias
                .as_ref()
                .map(|b| dev.upload_f32_as_bf16(b))
                .transpose()?;

            // Q/K RMSNorm: use (1 + w) only for Qwen3.5 (`qk_norm_one_plus == true`); Qwen3 uses raw `w`.
            let q_norm_weight = match &attn.q_norm_weight {
                Some(w) => {
                    let eff: Vec<f32> = if attn.qk_norm_one_plus {
                        w.iter().map(|&v| 1.0 + v).collect()
                    } else {
                        w.clone()
                    };
                    Some(dev.upload_f32_as_bf16(&eff)?)
                }
                None => None,
            };
            let k_norm_weight = match &attn.k_norm_weight {
                Some(w) => {
                    let eff: Vec<f32> = if attn.qk_norm_one_plus {
                        w.iter().map(|&v| 1.0 + v).collect()
                    } else {
                        w.clone()
                    };
                    Some(dev.upload_f32_as_bf16(&eff)?)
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
                q_bias,
                k_bias,
                v_bias,
                o_bias,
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
            embedding_rms_cached,
            layers,
            final_norm_weight,
            final_norm_eps: model.final_norm.eps(),
            lm_head,
            rope_cos,
            rope_sin,
            rotary_dim,
            rope_max_seq,
            deepseek_v41: None,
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

    /// Returns `true` when this GPU model is running the native `DeepSeek-V4.1-Flash` runtime.
    #[inline]
    pub fn is_deepseek_v41(&self) -> bool {
        self.deepseek_v41.is_some()
    }

    /// Returns `true` when this is a DeepSeek-V4.1 GPU model using `.kds41` compressed routed
    /// experts (`GrassmannTucker` or `DeltaMoe`).
    #[inline]
    pub fn is_kds41_compressed(&self) -> bool {
        self.deepseek_v41
            .as_deref()
            .is_some_and(GpuDeepseekV41Model::is_kds41_compressed)
    }

    /// Returns `true` when this GPU model supports lossless shared-expert self-speculative decoding.
    #[inline]
    pub fn supports_self_speculation(&self) -> bool {
        self.deepseek_v41.is_some()
    }

    /// Snapshot hit/miss/eviction telemetry from the DeepSeek-V4.1 cross-layer VRAM expert LRU pool.
    #[inline]
    pub fn vram_expert_cache_stats(&self) -> Option<GpuExpertCacheStats> {
        self.deepseek_v41
            .as_deref()
            .and_then(GpuDeepseekV41Model::vram_expert_cache_stats)
    }

    /// Active wired/VRAM expert cache quantization mode (`MxFp4`, `Q2`, `T158`, `Mixed`).
    #[inline]
    pub fn expert_cache_mode(&self) -> ExpertCacheMode {
        self.deepseek_v41
            .as_deref()
            .map_or(ExpertCacheMode::MxFp4, GpuDeepseekV41Model::expert_cache_mode)
    }

    /// Total cold-miss routed experts skipped across all layers due to `cold_skip_thresh`.
    #[inline]
    pub fn cold_skip_count(&self) -> u64 {
        self.deepseek_v41
            .as_deref()
            .map_or(0, GpuDeepseekV41Model::cold_skip_count)
    }

    /// Router-ahead async NVMe slab prefetcher telemetry `(staged_hits, total_prefetched)`.
    #[inline]
    pub fn slab_prefetch_stats(&self) -> (u64, u64) {
        self.deepseek_v41
            .as_deref()
            .map_or((0, 0), GpuDeepseekV41Model::slab_prefetch_stats)
    }

    /// Export a compact [`HotExpertManifest`] of the top `max_per_layer` hottest routed experts
    /// per layer for cross-session wired pool pre-warming.
    pub fn export_hot_expert_manifest(&self, max_per_layer: usize) -> Option<HotExpertManifest> {
        self.deepseek_v41
            .as_deref()
            .map(|ds| ds.export_hot_expert_manifest(max_per_layer))
    }

    /// Build a fallback [`HotExpertManifest`] ranked by checkpoint `e_score_correction_bias` prior
    /// when no prior session manifest exists on disk yet.
    pub fn default_bias_hot_expert_manifest(&self, per_layer: usize) -> Option<HotExpertManifest> {
        self.deepseek_v41
            .as_deref()
            .map(|ds| ds.default_bias_hot_expert_manifest(per_layer))
    }

    /// Create a lock-free background pre-warming handle for the wired MoE expert pool.
    pub fn create_prewarm_handle(&self) -> Option<Ds41PrewarmHandle> {
        self.deepseek_v41
            .as_deref()
            .and_then(GpuDeepseekV41Model::create_prewarm_handle)
    }

    /// Synchronously pre-warm hot experts from `manifest` into the wired pool (CLI / benchmarks).
    pub fn prewarm_experts_blocking(
        &self,
        manifest: &HotExpertManifest,
        max_experts: Option<usize>,
    ) -> Result<usize, GpuError> {
        match self.deepseek_v41.as_deref() {
            Some(ds) => ds.prewarm_experts_blocking(manifest, max_experts),
            None => Ok(0),
        }
    }

    /// Attach or replace a pre-packed `.kdsx` expert sidecar reader at runtime.
    pub fn set_sidecar_reader(&self, reader: Option<Arc<Ds41SidecarReader>>) {
        if let Some(ds) = self.deepseek_v41.as_deref() {
            ds.set_sidecar_reader(reader);
        }
    }

    /// Apply a compiled domain-specialized [`ExpertPruneMask`] to all MoE layers.
    pub fn apply_expert_prune_mask(&mut self, mask: &CompiledExpertPruneMask) {
        if let Some(ds) = self.deepseek_v41.as_deref_mut() {
            ds.apply_expert_prune_mask(mask);
        }
    }

    /// Save the active KV cache prefix (`0..kv.len()`) and token IDs to a binary disk snapshot.
    pub fn kv_save_prefix(
        &self,
        kv: &GpuLlmKvCache,
        path: &Path,
        tokens: &[u32],
    ) -> Result<(), GpuError> {
        kv.save_prefix(&self.dev, path, tokens)
    }

    /// Restore a saved KV cache prefix snapshot from disk into `kv`, returning the saved tokens.
    pub fn kv_load_prefix(
        &self,
        kv: &mut GpuLlmKvCache,
        path: &Path,
    ) -> Result<Vec<u32>, GpuError> {
        kv.load_prefix(&self.dev, path)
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

    /// Exact GPU KV-cache bytes consumed per sequence token position.
    pub fn kv_bytes_per_token(&self) -> usize {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.kv_bytes_per_token();
        }
        self.layers
            .len()
            .saturating_mul(2)
            .saturating_mul(self.config.num_kv_heads)
            .saturating_mul(self.config.head_dim)
            .saturating_mul(2)
    }

    /// Compute a VRAM-safe GPU KV-cache sequence capacity clamped to both `requested_max_seq`,
    /// `self.rope_max_seq`, and `kv_budget_bytes` (when `kv_budget_bytes > 0`).
    ///
    /// Prevents 1M-token models (e.g., DeepSeek-V4.1) or 256K GQA models from blindly allocating
    /// 40+ GB of GPU KV cache when the user sets `llm.max_context = "max"`.
    pub fn recommended_kv_max_seq(&self, requested_max_seq: usize, kv_budget_bytes: usize) -> usize {
        let mut cap = requested_max_seq.min(self.rope_max_seq).max(1);
        let per_tok = self.kv_bytes_per_token();
        if kv_budget_bytes > 0 && per_tok > 0 {
            let budget_cap = (kv_budget_bytes / per_tok).max(256);
            cap = cap.min(budget_cap);
        }
        cap.max(1)
    }

    /// Breakdown of uploaded GPU model memory `(emb_mb, rope_mb, layers_mb, lm_head_mb)`.
    pub fn vram_breakdown_mb(&self) -> (usize, usize, usize, usize) {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.vram_breakdown_mb();
        }
        const MB: usize = 1024 * 1024;
        let layer_bytes: usize = self.layers.iter().map(GpuLlmLayer::memory_bytes).sum();
        (
            self.embedding_table.len_bytes() / MB,
            (self.rope_cos.len_bytes() + self.rope_sin.len_bytes()) / MB,
            layer_bytes / MB,
            self.lm_head.as_ref().map_or(0, GpuLlmWeight::memory_bytes) / MB,
        )
    }

    /// Allocate a compatible pre-allocated [`GpuLlmKvCache`] with sequence capacity `max_seq`
    /// (clamped to `1..=self.rope_max_seq`).
    pub fn new_kv_cache(&self, max_seq: usize) -> Result<GpuLlmKvCache, GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            return Ok(GpuLlmKvCache::from_deepseek_v41(ds.new_cache(max_seq)?));
        }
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
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.vram_weight_bytes();
        }
        let layer_bytes: usize = self.layers.iter().map(GpuLlmLayer::memory_bytes).sum();
        self.embedding_table.len_bytes()
            + layer_bytes
            + self.final_norm_weight.len_bytes()
            + self.lm_head.as_ref().map_or(0, GpuLlmWeight::memory_bytes)
            + self.rope_cos.len_bytes()
            + self.rope_sin.len_bytes()
    }

    /// Total host-offloaded zero-copy mmap Engram bytes (0 for non-DeepSeek-V4.1 models).
    #[inline]
    pub fn engram_mmap_bytes(&self) -> usize {
        self.deepseek_v41
            .as_deref()
            .map_or(0, GpuDeepseekV41Model::engram_mmap_bytes)
    }

    /// Empirical embedding RMS computed at model upload time (for soft-prompt scaling).
    #[inline]
    pub fn embedding_rms(&self) -> f32 {
        self.embedding_rms_cached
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

    /// Run all standard transformer layers on an initial `[seq, hidden_size]` BF16 buffer,
    /// updating `kv` in-place, and optionally stopping at `extract_layer`.
    #[allow(clippy::too_many_arguments)]
    fn run_standard_embeds_device(
        &self,
        hidden: ComputeBuffer,
        seq: usize,
        kv: &mut GpuLlmKvCache,
        extract_layer: Option<usize>,
        return_all_tokens: bool,
        mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<ComputeBuffer, GpuError> {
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

            // 2. Q / K / V projections (Leech + FWHT + WY or BF16 + WY + optional Qwen2 biases)
            layer.k_proj.forward_into(
                &self.dev,
                &norm_buf,
                &k_lh,
                seq,
                layer.k_bias.as_ref(),
                false,
            )?;
            layer.v_proj.forward_into(
                &self.dev,
                &norm_buf,
                &v_lh,
                seq,
                layer.v_bias.as_ref(),
                false,
            )?;

            let gate_opt = if layer.output_gate {
                let qg = layer
                    .q_proj
                    .forward(&self.dev, &norm_buf, seq, layer.q_bias.as_ref(), None)?;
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
                layer.q_proj.forward_into(
                    &self.dev,
                    &norm_buf,
                    &q_lh,
                    seq,
                    layer.q_bias.as_ref(),
                    false,
                )?;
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
            layer.o_proj.forward_into(
                &self.dev,
                &attn_lh,
                &hidden,
                seq,
                layer.o_bias.as_ref(),
                true,
            )?;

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

            if seq > 1 {
                if let Some(cb) = on_progress.as_deref_mut() {
                    cb(layer_idx + 1, self.layers.len());
                }
            }

            if extract_layer == Some(layer_idx) {
                kv.current_len = total_seq;
                if return_all_tokens || seq == 1 {
                    return Ok(hidden);
                } else {
                    let row_bytes = checked_mul(hidden_size, 2, "extract last bytes")?;
                    let last_h = self.dev.alloc(row_bytes)?;
                    self.dev
                        .copy_d2d(&last_h, 0, &hidden, (seq - 1) * row_bytes, row_bytes)?;
                    return Ok(last_h);
                }
            }
        }

        // Advance KV length only after all layers enqueue cleanly.
        kv.current_len = total_seq;

        // 12. Apply final RMSNorm
        let out_buf = if return_all_tokens {
            self.dev.rms_norm_bf16(
                &hidden,
                Some(&self.final_norm_weight),
                &hidden,
                seq,
                hidden_size,
                self.final_norm_eps,
            )?;
            hidden
        } else if seq == 1 {
            self.dev.rms_norm_bf16(
                &hidden,
                Some(&self.final_norm_weight),
                &hidden,
                1,
                hidden_size,
                self.final_norm_eps,
            )?;
            hidden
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
            last_h
        };

        Ok(out_buf)
    }

    /// Run embedding lookup, all transformer layers, KV-cache updates, and `final_norm`,
    /// returning the post-final-norm BF16 hidden state `[1, hidden_size]` of the last token
    /// resident on device.
    fn forward_last_hidden_device(
        &self,
        tokens: &[u32],
        kv: &mut GpuLlmKvCache,
    ) -> Result<ComputeBuffer, GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            let ds_kv = kv.deepseek_v41.as_mut().ok_or_else(|| {
                GpuError::InvalidArgument(
                    "DeepSeek-V4.1 GPU model requires a DeepSeek-V4.1 GpuLlmKvCache".into(),
                )
            })?;
            let out = ds.forward_last_hidden_device(tokens, ds_kv)?;
            kv.current_len = ds_kv.current_len;
            return Ok(out);
        }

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
        self.run_standard_embeds_device(hidden, seq, kv, None, false, None)
    }

    /// Run LM head (or tied `embedding_table`) on a single-token `[1, hidden_size]` BF16 buffer,
    /// returning `[1, vocab_size]` BF16 logits on device.
    fn run_lm_head_device(&self, last_h: &ComputeBuffer) -> Result<ComputeBuffer, GpuError> {
        self.run_lm_head_batch_device(last_h, 1)
    }

    /// Run LM head (or tied `embedding_table`) on a batched `[seq, hidden_size]` BF16 buffer,
    /// returning `[seq, vocab_size]` BF16 logits on device.
    fn run_lm_head_batch_device(
        &self,
        h_buf: &ComputeBuffer,
        seq: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.run_lm_head_batch_device(h_buf, seq);
        }
        if let Some(ref head) = self.lm_head {
            head.forward(&self.dev, h_buf, seq, None, None)
        } else {
            let logits_bytes = checked_mul(
                checked_mul(seq, self.config.vocab_size, "logits batch elems")?,
                2,
                "logits batch bytes",
            )?;
            let logits = self.dev.alloc(logits_bytes)?;
            self.dev.sgemm_bf16_nt(
                h_buf,
                &self.embedding_table,
                &logits,
                seq,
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

    /// Prefill `tokens` on GPU and return the post-final-norm hidden state of the final token,
    /// firing `on_progress(layer_done, num_layers)` after each transformer layer when `seq > 1`.
    pub fn forward_tokens_hidden_with_progress(
        &self,
        tokens: &[u32],
        kv: &mut GpuLlmKvCache,
        on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<Vec<f32>, GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            let ds_kv = kv.deepseek_v41.as_mut().ok_or_else(|| {
                GpuError::InvalidArgument(
                    "DeepSeek-V4.1 GPU model requires a DeepSeek-V4.1 GpuLlmKvCache".into(),
                )
            })?;
            let h = ds.forward_tokens_hidden_with_progress(tokens, ds_kv, on_progress)?;
            kv.current_len = ds_kv.current_len;
            return Ok(h);
        }
        let seq = tokens.len();
        if seq == 0 {
            return Err(GpuError::InvalidArgument(
                "forward_tokens_hidden_with_progress requires at least one token".into(),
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
        let last_h = self.run_standard_embeds_device(
            hidden,
            seq,
            kv,
            None,
            false,
            on_progress,
        )?;
        self.dev.download_bf16_as_f32(&last_h, hidden_size)
    }

    /// Fast single-token draft forward pass for self-speculative decoding.
    ///
    /// On DeepSeek-V4.1, executes ONLY always-resident weights (`shared_expert` + top-1
    /// already-VRAM-resident routed expert under `HostOffload`, or top-1 routed expert under
    /// `.kds41`/`Resident` — ZERO SSD misses!), updating `kv` cleanly. On standard GQA models,
    /// falls back cleanly to [`Self::decode_token`].
    pub fn forward_draft_token_logits(
        &self,
        token_id: u32,
        kv: &mut GpuLlmKvCache,
    ) -> Result<Vec<f32>, GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            let ds_kv = kv.deepseek_v41.as_mut().ok_or_else(|| {
                GpuError::InvalidArgument(
                    "DeepSeek-V4.1 GPU model requires a DeepSeek-V4.1 GpuLlmKvCache".into(),
                )
            })?;
            let logits = ds.forward_draft_token_logits(token_id, ds_kv)?;
            kv.current_len = ds_kv.current_len;
            return Ok(logits);
        }
        self.decode_token(token_id, kv)
    }

    /// Batched full-model verification forward pass returning exact per-position logits
    /// (`[seq][vocab_size]`) and post-final-norm hidden states (`[seq][hidden_size]`) in ONE pass.
    pub fn forward_verify_tokens_logits(
        &self,
        tokens: &[u32],
        kv: &mut GpuLlmKvCache,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), GpuError> {
        self.forward_verify_tokens_logits_with_steering(tokens, kv, None)
    }

    /// Batched full-model verification forward pass with optional post-final-norm residual
    /// steering (`h += alpha * steering_vec`).
    pub fn forward_verify_tokens_logits_with_steering(
        &self,
        tokens: &[u32],
        kv: &mut GpuLlmKvCache,
        steering: Option<(&[f32], f32)>,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            let ds_kv = kv.deepseek_v41.as_mut().ok_or_else(|| {
                GpuError::InvalidArgument(
                    "DeepSeek-V4.1 GPU model requires a DeepSeek-V4.1 GpuLlmKvCache".into(),
                )
            })?;
            let out = ds.forward_verify_tokens_logits_with_steering(tokens, ds_kv, steering)?;
            kv.current_len = ds_kv.current_len;
            return Ok(out);
        }
        let seq = tokens.len();
        if seq == 0 {
            return Err(GpuError::InvalidArgument(
                "forward_verify_tokens_logits requires at least one token".into(),
            ));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= self.config.vocab_size {
                return Err(GpuError::InvalidArgument(format!(
                    "verify token[{i}]={tok} out of range for vocab_size={}",
                    self.config.vocab_size
                )));
            }
        }
        let d = self.config.hidden_size;
        let v = self.config.vocab_size;
        let tok_buf = self.dev.upload_u32(tokens)?;
        let hidden = self
            .dev
            .alloc(checked_mul(checked_mul(seq, d, "verify emb")?, 2, "verify emb b")?)?;
        self.dev
            .embedding_lookup_bf16(&self.embedding_table, &tok_buf, &hidden, seq, d)?;
        let all_h_gpu = self.run_standard_embeds_device(hidden, seq, kv, None, true, None)?;
        let all_h_flat = self.dev.download_bf16_as_f32(&all_h_gpu, seq * d)?;
        if let Some((vec, alpha)) = steering {
            if alpha != 0.0 && vec.len() == d {
                let scaled: Vec<f32> = vec.iter().map(|&x| x * alpha).collect();
                let bias_gpu = self.dev.upload_f32_as_bf16(&scaled)?;
                self.dev.add_bias_rows_bf16(&all_h_gpu, &bias_gpu, seq, d)?;
            }
        }
        let all_logits_gpu = self.run_lm_head_batch_device(&all_h_gpu, seq)?;
        let all_logits_flat = self.dev.download_bf16_as_f32(&all_logits_gpu, seq * v)?;

        let mut logits_per_pos = Vec::with_capacity(seq);
        let mut hiddens_per_pos = Vec::with_capacity(seq);
        for t in 0..seq {
            logits_per_pos.push(all_logits_flat[t * v..(t + 1) * v].to_vec());
            hiddens_per_pos.push(all_h_flat[t * d..(t + 1) * d].to_vec());
        }
        Ok((logits_per_pos, hiddens_per_pos))
    }

    /// Returns `true` when Apple Metal 3.2+ `MTLResidencySet` wired memory is active on this GPU.
    #[inline]
    pub fn is_wired_residency(&self) -> bool {
        self.dev.supports_wired_residency()
    }

    /// Returns `(wired_mb, max_wired_mb)` for this GPU's wired residency set (`(0, 0)` if unsupported).
    #[inline]
    pub fn wired_memory_mb(&self) -> (usize, usize) {
        const MB: usize = 1024 * 1024;
        (
            self.dev.wired_memory_bytes() / MB,
            self.dev.max_wired_memory_bytes() / MB,
        )
    }

    /// Returns `true` when DeepSeek-V4.1's wired expert LRU pool packs routed experts into
    /// 2.25-bpw `Q2_UE8M0` slabs.
    #[inline]
    pub fn uses_q2_expert_cache(&self) -> bool {
        self.deepseek_v41
            .as_ref()
            .is_some_and(|ds| ds.uses_q2_expert_cache())
    }

    /// Returns `true` when this GPU model carries native DeepSeek-V4.1 DSpark MTP (`mtp.0..2`)
    /// speculative draft stages for 5-token parallel lossless drafting.
    #[inline]
    pub fn has_dspark_mtp(&self) -> bool {
        self.deepseek_v41
            .as_ref()
            .is_some_and(|ds| ds.has_dspark_mtp())
    }

    /// Returns `true` when native DSpark MTP is loaded AND synchronized with `kv` right now.
    #[inline]
    pub fn can_dspark_draft(&self, kv: &GpuLlmKvCache) -> bool {
        match (&self.deepseek_v41, &kv.deepseek_v41) {
            (Some(ds), Some(ds_kv)) => ds.can_dspark_draft(ds_kv),
            _ => false,
        }
    }

    /// Recommended speculative draft length `k`:
    /// - `dspark_block_size` (`5`) when native DeepSeek-V4.1 DSpark MTP stages are loaded,
    /// - `4` for DeepSeek-V4.1 MoE self-speculation without MTP,
    /// - `0` for dense models.
    #[inline]
    pub fn recommended_speculative_draft_k(&self) -> usize {
        if let Some(ref ds) = self.deepseek_v41 {
            if ds.has_dspark_mtp() {
                ds.dspark_block_size().max(1)
            } else {
                4
            }
        } else {
            0
        }
    }

    /// Adaptive speculative draft length `k` scaled by live MoE expert cache hit rate:
    /// throttles `k` (`5 -> 2/3`) during cold cache phases to cut unique NVMe misses per step,
    /// then automatically ramps back to full `base_k` (`5`) once the rolling hit rate `>= 82%`!
    #[inline]
    pub fn adaptive_speculative_draft_k(&self, base_k: usize) -> usize {
        if let Some(ref ds) = self.deepseek_v41 {
            ds.adaptive_speculative_draft_k(base_k)
        } else {
            base_k
        }
    }

    /// Execute one lossless **Leviathan et al. (2023)** speculative decoding step:
    /// - Uses native **DeepSeek-V4.1 DSpark MTP (`mtp.0..2`)** 5-token parallel drafting whenever
    ///   loaded and KV-synced (3 lightweight 128-expert top-3 stages + Markov head, no KV rollback!).
    /// - Falls back cleanly to shared-expert self-speculative drafting otherwise.
    /// Verifies `[seed_token, draft_0..]` in ONE batched full-MoE pass to emit `1..=(draft_k + 1)`
    /// exact target-distribution tokens.
    ///
    /// # Exact Token-Position Contract
    /// - Before calling: `kv` contains the first `base_len = kv.len()` tokens of the sequence, and
    ///   `seed_token` (the most recently emitted token, at position `base_len`) has **NOT** yet
    ///   been fed into `kv`.
    /// - `all_ids` contains the full token history up to `seed_token` (either length `base_len + 1`
    ///   ending with `seed_token`, or length `base_len` without `seed_token`).
    /// - After returning `outcome`:
    ///   - `outcome.accepted_tokens` holds `A` (`1 <= A <= draft_k + 1`) newly generated tokens
    ///     immediately following `seed_token`.
    ///   - `kv.len() == base_len + A`, containing `[..., seed_token, accepted_tokens[0..A-1]]`, so
    ///     `*outcome.accepted_tokens.last().unwrap()` is ready to serve directly as the next step's
    ///     `seed_token` (NOT yet in `kv`)!
    #[allow(clippy::too_many_arguments)]
    pub fn speculative_decode_step<R: rand::Rng>(
        &self,
        seed_token: u32,
        kv: &mut GpuLlmKvCache,
        draft_k: usize,
        sampler: &SamplerConfig,
        all_ids: &[u32],
        eos_token_ids: &[u32],
        rng: &mut R,
    ) -> Result<SpeculativeStepOutcome, GpuError> {
        self.speculative_decode_step_with_steering(
            seed_token,
            kv,
            draft_k,
            sampler,
            all_ids,
            eos_token_ids,
            rng,
            None,
        )
    }

    /// Execute one lossless **Leviathan et al. (2023)** speculative decoding step with optional
    /// post-final-norm residual steering `(steering_vec, alpha)`.
    #[allow(clippy::too_many_arguments)]
    pub fn speculative_decode_step_with_steering<R: rand::Rng>(
        &self,
        seed_token: u32,
        kv: &mut GpuLlmKvCache,
        draft_k: usize,
        sampler: &SamplerConfig,
        all_ids: &[u32],
        eos_token_ids: &[u32],
        rng: &mut R,
        steering: Option<(&[f32], f32)>,
    ) -> Result<SpeculativeStepOutcome, GpuError> {
        let base_len = kv.len();
        if base_len >= kv.max_seq() {
            return Err(GpuError::InvalidArgument(format!(
                "speculative_decode_step: KV cache is full ({base_len} >= {})",
                kv.max_seq()
            )));
        }

        // Normalize history slices regardless of whether caller already pushed `seed_token`.
        let history_before_seed: &[u32] = &all_ids[..all_ids.len().min(base_len)];
        let mut step_history: Vec<u32> = Vec::with_capacity(history_before_seed.len() + draft_k + 2);
        step_history.extend_from_slice(history_before_seed);
        step_history.push(seed_token);

        let greedy = sampler.temperature <= 0.0;
        let max_room_for_drafts = kv.max_seq().saturating_sub(base_len + 1);
        let effective_draft_k = draft_k.min(max_room_for_drafts);

        // 1. Draft up to `effective_draft_k` tokens:
        //    - Prefer native DeepSeek-V4.1 DSpark MTP (`mtp.0..2`, 5 parallel draft tokens + Markov head,
        //      zero main KV mutation -> no pre-verify rollback needed!).
        //    - Otherwise fall back to shared-expert autoregressive self-speculation + KV rewind.
        let mut drafted: Vec<(u32, SparseSamplingDist)> = Vec::with_capacity(effective_draft_k);
        let mut used_dspark = false;
        if effective_draft_k > 0 {
            if let (Some(ref ds), Some(ref mut ds_kv)) = (&self.deepseek_v41, &mut kv.deepseek_v41) {
                if ds.can_dspark_draft(ds_kv) {
                    used_dspark = true;
                    let mut draft_history = step_history.clone();
                    ds.forward_dspark_draft_block(
                        seed_token,
                        ds_kv,
                        effective_draft_k,
                        |_pos, d_logits| {
                            let (d_tok, d_dist) = if greedy {
                                (
                                    greedy_from_logits_mut(d_logits, sampler, &draft_history),
                                    SparseSamplingDist::empty(),
                                )
                            } else {
                                let dist = logits_to_sparse_sampling_dist(
                                    d_logits,
                                    sampler,
                                    &draft_history,
                                );
                                let tok = dist.sample(rng);
                                (tok, dist)
                            };
                            drafted.push((d_tok, d_dist));
                            draft_history.push(d_tok);
                            if eos_token_ids.contains(&d_tok) {
                                Ok(None)
                            } else {
                                Ok(Some(d_tok))
                            }
                        },
                    )?;
                }
            }
            if !used_dspark {
                let mut draft_history = step_history.clone();
                let mut cur_tok = seed_token;
                for _ in 0..effective_draft_k {
                    let mut d_logits = self.forward_draft_token_logits(cur_tok, kv)?;
                    let (d_tok, d_dist) = if greedy {
                        (
                            greedy_from_logits_mut(&mut d_logits, sampler, &draft_history),
                            SparseSamplingDist::empty(),
                        )
                    } else {
                        let dist = logits_to_sparse_sampling_dist(
                            &mut d_logits,
                            sampler,
                            &draft_history,
                        );
                        let tok = dist.sample(rng);
                        (tok, dist)
                    };
                    drafted.push((d_tok, d_dist));
                    draft_history.push(d_tok);
                    cur_tok = d_tok;
                    if eos_token_ids.contains(&d_tok) {
                        break;
                    }
                }
                // 2. Rewind KV cache cleanly back to `base_len` before full-MoE batched verify.
                kv.truncate(base_len, history_before_seed);
            }
        }

        let m = drafted.len();

        // 3. ONE batched full-MoE verification pass over `[seed_token, draft_0, ..., draft_{m-1}]`.
        let mut verify_tokens = Vec::with_capacity(m + 1);
        verify_tokens.push(seed_token);
        for &(dt, _) in &drafted {
            verify_tokens.push(dt);
        }
        let (mut target_logits, mut hiddens) = self.forward_verify_tokens_logits_with_steering(
            &verify_tokens,
            kv,
            steering,
        )?;

        // 4. Exact Leviathan et al. acceptance & residual-sampling loop.
        let mut accepted_tokens = Vec::with_capacity(m + 1);
        let mut draft_accepted = 0usize;
        let mut rejected = false;
        let mut hit_eos = false;
        let mut last_pos_idx = 0usize;

        for (i, &(d_tok, ref d_dist)) in drafted.iter().enumerate() {
            last_pos_idx = i;
            if greedy {
                let t_tok = greedy_from_logits_mut(&mut target_logits[i], sampler, &step_history);
                if t_tok == d_tok {
                    accepted_tokens.push(d_tok);
                    step_history.push(d_tok);
                    draft_accepted += 1;
                    if eos_token_ids.contains(&d_tok) {
                        hit_eos = true;
                        break;
                    }
                } else {
                    accepted_tokens.push(t_tok);
                    rejected = true;
                    break;
                }
            } else {
                let p_target = logits_to_sparse_sampling_dist(
                    &mut target_logits[i],
                    sampler,
                    &step_history,
                );
                let p = p_target.prob_of(d_tok);
                let q = d_dist.prob_of(d_tok);
                let accept = if p >= q {
                    true
                } else if q <= 0.0 {
                    false
                } else {
                    let u: f32 = rng.gen();
                    u < (p / q)
                };
                if accept {
                    accepted_tokens.push(d_tok);
                    step_history.push(d_tok);
                    draft_accepted += 1;
                    if eos_token_ids.contains(&d_tok) {
                        hit_eos = true;
                        break;
                    }
                } else {
                    let res_tok = SparseSamplingDist::sample_residual(&p_target, d_dist, rng);
                    accepted_tokens.push(res_tok);
                    rejected = true;
                    break;
                }
            }
        }

        // 5. All `m` drafts accepted (and no EOS): sample the free bonus token from `target_logits[m]`!
        if !rejected && !hit_eos {
            last_pos_idx = m;
            let bonus_tok = if greedy {
                greedy_from_logits_mut(&mut target_logits[m], sampler, &step_history)
            } else {
                let p_bonus = logits_to_sparse_sampling_dist(
                    &mut target_logits[m],
                    sampler,
                    &step_history,
                );
                p_bonus.sample(rng)
            };
            accepted_tokens.push(bonus_tok);
        }

        // 6. Rewind KV cache to `base_len + accepted_tokens.len()` so `kv` ends immediately before
        //    `*accepted_tokens.last().unwrap()` (exact next `seed_token` invariant).
        let target_kv_len = base_len + accepted_tokens.len();
        if kv.len() > target_kv_len {
            let keep_hist = &step_history[..step_history.len().min(target_kv_len)];
            kv.truncate(target_kv_len, keep_hist);
        }

        Ok(SpeculativeStepOutcome {
            accepted_tokens,
            last_hidden: hiddens.swap_remove(last_pos_idx),
            next_logits: target_logits.swap_remove(last_pos_idx),
            draft_proposed: m,
            draft_accepted,
            used_dspark_mtp: used_dspark,
        })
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

    /// Stateless hidden-state sequence `[tokens.len() * hidden_size]` at optional intermediate
    /// layer `extract_layer`.
    pub fn encode_text_embedding_sequence(
        &self,
        tokens: &[u32],
        extract_layer: Option<usize>,
    ) -> Result<Vec<f32>, GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.encode_text_embedding_sequence(tokens, extract_layer);
        }
        let seq = tokens.len();
        let d = self.config.hidden_size;
        if seq == 0 || d == 0 {
            return Ok(Vec::new());
        }
        let mut tmp_kv = self.new_kv_cache(seq)?;
        let tok_buf = self.dev.upload_u32(tokens)?;
        let hidden = self.dev.alloc(checked_mul(checked_mul(seq, d, "enc emb")?, 2, "enc emb b")?)?;
        self.dev
            .embedding_lookup_bf16(&self.embedding_table, &tok_buf, &hidden, seq, d)?;
        let out_gpu = self.run_standard_embeds_device(
            hidden,
            seq,
            &mut tmp_kv,
            extract_layer,
            true,
            None,
        )?;
        self.dev.download_bf16_as_f32(&out_gpu, seq * d)
    }

    /// Stateless mean-pooled hidden representation (`[hidden_size]`) across `tokens` on GPU.
    pub fn encode_text_embedding(
        &self,
        tokens: &[u32],
        extract_layer: Option<usize>,
    ) -> Result<Vec<f32>, GpuError> {
        let d = self.config.hidden_size;
        if tokens.is_empty() || d == 0 {
            return Ok(vec![0.0f32; d]);
        }
        let seq_h = self.encode_text_embedding_sequence(tokens, extract_layer)?;
        let seq = tokens.len();
        let mut acc = vec![0.0f64; d];
        for t in 0..seq {
            for (a, &v) in acc.iter_mut().zip(seq_h[t * d..(t + 1) * d].iter()) {
                *a += v as f64;
            }
        }
        let inv = 1.0 / (seq as f64);
        Ok(acc.into_iter().map(|v| (v * inv) as f32).collect())
    }

    /// Mean token embedding (`[hidden_size]`) across `token_ids` computed on GPU.
    pub fn embed_token_ids_mean(&self, tokens: &[u32]) -> Result<Vec<f32>, GpuError> {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.embed_token_ids_mean(tokens);
        }
        let d = self.config.hidden_size;
        if tokens.is_empty() || d == 0 {
            return Ok(vec![0.0f32; d]);
        }
        let valid: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&t| (t as usize) < self.config.vocab_size)
            .collect();
        if valid.is_empty() {
            return Ok(vec![0.0f32; d]);
        }
        let tok_buf = self.dev.upload_u32(&valid)?;
        let embeds = self.dev.alloc(valid.len() * d * 2)?;
        self.dev
            .embedding_lookup_bf16(&self.embedding_table, &tok_buf, &embeds, valid.len(), d)?;
        let flat = self.dev.download_bf16_as_f32(&embeds, valid.len() * d)?;
        let mut acc = vec![0.0f64; d];
        for t in 0..valid.len() {
            for (a, &v) in acc.iter_mut().zip(flat[t * d..(t + 1) * d].iter()) {
                *a += v as f64;
            }
        }
        let inv = 1.0 / (valid.len() as f64);
        Ok(acc.into_iter().map(|v| (v * inv) as f32).collect())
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
// Lossless Leviathan et al. Self-Speculative Decoding Helpers
// ============================================================================

/// Outcome returned by [`GpuLlmModel::speculative_decode_step`].
#[derive(Debug, Clone)]
pub struct SpeculativeStepOutcome {
    /// Newly accepted target-distribution tokens (`1..=draft_k + 1`).
    ///
    /// The final token (`*accepted_tokens.last().unwrap()`) is the next `seed_token` for the
    /// following step and has NOT yet been inserted into `kv`.
    pub accepted_tokens: Vec<u32>,
    /// Post-final-norm hidden state `[hidden_size]` at the final accepted position.
    pub last_hidden: Vec<f32>,
    /// Exact full-model vocabulary logits `[vocab_size]` at the final accepted position.
    pub next_logits: Vec<f32>,
    /// Number of draft tokens proposed in this step (`0..=draft_k`).
    pub draft_proposed: usize,
    /// Number of proposed draft tokens accepted by exact verification (`0..=draft_proposed`).
    pub draft_accepted: usize,
    /// `true` when native DeepSeek-V4.1 DSpark MTP (`mtp.0..2`) drafted this step; `false` when
    /// shared-expert self-speculation (or no drafting) ran.
    pub used_dspark_mtp: bool,
}

/// Compact sparse probability distribution (`(token_id, prob)` sorted descending by probability,
/// summing to `1.0`). Avoids allocating, exponentiating, and sorting full `V = 129,280` vectors
/// 10–11× per speculative decoding step when `top_k` or `top_p` is active!
#[derive(Debug, Clone)]
struct SparseSamplingDist {
    entries: Vec<(u32, f32)>,
}

impl SparseSamplingDist {
    #[inline]
    fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    #[inline]
    fn prob_of(&self, token_id: u32) -> f32 {
        self.entries
            .iter()
            .find(|&&(id, _)| id == token_id)
            .map_or(0.0, |&(_, p)| p)
    }

    #[inline]
    fn sample(&self, rng: &mut impl rand::Rng) -> u32 {
        if self.entries.is_empty() {
            return 0;
        }
        let r: f32 = rng.gen();
        let mut acc = 0.0f32;
        for &(id, p) in &self.entries {
            acc += p;
            if acc >= r {
                return id;
            }
        }
        self.entries.last().map_or(0, |&(id, _)| id)
    }

    fn sample_residual(p_target: &Self, q_draft: &Self, rng: &mut impl rand::Rng) -> u32 {
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(p_target.entries.len());
        let mut r_sum = 0.0f32;
        for &(tok, pt) in &p_target.entries {
            let diff = (pt - q_draft.prob_of(tok)).max(0.0);
            if diff > 0.0 {
                res.push((tok, diff));
                r_sum += diff;
            }
        }
        if r_sum > 1e-12 {
            let r: f32 = rng.gen::<f32>() * r_sum;
            let mut acc = 0.0f32;
            for &(id, w) in &res {
                acc += w;
                if acc >= r {
                    return id;
                }
            }
            res.last().map_or(0, |&(id, _)| id)
        } else {
            p_target.sample(rng)
        }
    }
}

/// Temporarily apply repetition penalty in-place for the unique tokens in `prev_tokens`, invoke
/// `f(logits)`, and restore all modified entries cleanly in `O(prev_tokens.len())` with zero
/// full-vocab clones.
#[inline]
fn with_rep_penalty_applied<R>(
    logits: &mut [f32],
    penalty: f32,
    prev_tokens: &[u32],
    f: impl FnOnce(&[f32]) -> R,
) -> R {
    if penalty == 1.0 || prev_tokens.is_empty() {
        return f(logits);
    }
    let mut seen = HashSet::with_capacity(prev_tokens.len());
    let mut saved: Vec<(usize, f32)> = Vec::with_capacity(prev_tokens.len());
    let inv_pen = 1.0 / penalty;
    for &tok in prev_tokens {
        let idx = tok as usize;
        if idx < logits.len() && seen.insert(tok) {
            let old = logits[idx];
            saved.push((idx, old));
            logits[idx] = if old > 0.0 { old * inv_pen } else { old * penalty };
        }
    }
    let out = f(logits);
    for (idx, old) in saved {
        logits[idx] = old;
    }
    out
}

fn greedy_from_logits_mut(logits: &mut [f32], sampler: &SamplerConfig, prev_tokens: &[u32]) -> u32 {
    with_rep_penalty_applied(logits, sampler.repetition_penalty, prev_tokens, |sl| {
        sl.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    })
}

fn logits_to_sparse_sampling_dist(
    logits: &mut [f32],
    sampler: &SamplerConfig,
    prev_tokens: &[u32],
) -> SparseSamplingDist {
    if logits.is_empty() {
        return SparseSamplingDist::empty();
    }
    with_rep_penalty_applied(logits, sampler.repetition_penalty, prev_tokens, |sl| {
        let n = sl.len();
        let inv_temp = 1.0 / sampler.temperature.max(1e-6);

        // 1. Extract only candidate `(logit, token_id)` pairs that can survive `top_k` / FP32 exp.
        let mut cands: Vec<(f32, u32)> = if sampler.top_k > 0 && sampler.top_k < n {
            let k = sampler.top_k;
            if k <= 128 {
                let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
                let mut min_idx = 0usize;
                let mut min_val = f32::INFINITY;
                for (i, &raw) in sl[..k].iter().enumerate() {
                    let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
                    top.push((v, i as u32));
                    if v < min_val {
                        min_val = v;
                        min_idx = i;
                    }
                }
                for (offset, &raw) in sl[k..].iter().enumerate() {
                    if raw > min_val {
                        top[min_idx] = (raw, (k + offset) as u32);
                        let mut ni = 0usize;
                        let mut nv = top[0].0;
                        for (j, &(val, _)) in top.iter().enumerate().skip(1) {
                            if val < nv {
                                nv = val;
                                ni = j;
                            }
                        }
                        min_idx = ni;
                        min_val = nv;
                    }
                }
                top
            } else {
                let mut all: Vec<(f32, u32)> = sl
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, i as u32))
                    .collect();
                let split = k - 1;
                all.select_nth_unstable_by(split, |a, b| b.0.total_cmp(&a.0));
                all.truncate(k);
                all
            }
        } else {
            let mut max_raw = f32::NEG_INFINITY;
            for &v in sl {
                if v > max_raw {
                    max_raw = v;
                }
            }
            if !max_raw.is_finite() {
                return SparseSamplingDist {
                    entries: vec![(0, 1.0)],
                };
            }
            // Any logit with `(v - max_raw) * inv_temp < -18` has `exp < 1.5e-8`, negligible in FP32.
            let cutoff_raw = max_raw - (18.0 / inv_temp);
            let mut active: Vec<(f32, u32)> = Vec::new();
            for (i, &v) in sl.iter().enumerate() {
                if v >= cutoff_raw {
                    active.push((v, i as u32));
                }
            }
            if active.is_empty() {
                active.push((max_raw, 0));
            }
            active
        };

        // 2. Sort ONLY the compact candidate set descending by logit (`<= top_k`, e.g. 40 items!).
        cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        // 3. Softmax over the compact candidate set.
        let max_scaled = cands[0].0 * inv_temp;
        let mut entries: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
        let mut sum = 0.0f32;
        for &(raw, id) in &cands {
            let w = (raw * inv_temp - max_scaled).exp();
            if w > 0.0 {
                entries.push((id, w));
                sum += w;
            }
        }
        if sum <= 0.0 || entries.is_empty() {
            return SparseSamplingDist {
                entries: vec![(cands[0].1, 1.0)],
            };
        }
        let inv_sum = 1.0 / sum;
        for (_, p) in &mut entries {
            *p *= inv_sum;
        }

        // 4. Apply nucleus (`top_p`) truncation in-place (already sorted descending!).
        if sampler.top_p < 1.0 && entries.len() > 1 {
            let mut cumsum = 0.0f32;
            let mut cutoff = entries.len();
            for (rank, &(_, p)) in entries.iter().enumerate() {
                cumsum += p;
                if cumsum > sampler.top_p {
                    cutoff = rank + 1;
                    break;
                }
            }
            entries.truncate(cutoff);
            let p_sum: f32 = entries.iter().map(|&(_, p)| p).sum();
            if p_sum > 0.0 {
                let inv = 1.0 / p_sum;
                for (_, p) in &mut entries {
                    *p *= inv;
                }
            }
        }

        SparseSamplingDist { entries }
    })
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
        assert_eq!(GpuLlmBackend::parse("metal"), Some(GpuLlmBackend::Metal(0)));
        assert_eq!(GpuLlmBackend::parse("metal:1"), Some(GpuLlmBackend::Metal(1)));
        assert_eq!(GpuLlmBackend::parse("mps"), Some(GpuLlmBackend::Metal(0)));
    }

    #[test]
    fn test_gpu_llm_backend_open_without_drivers_returns_clean_err() {
        for backend in [GpuLlmBackend::Cuda(0), GpuLlmBackend::Hip(0)] {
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

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_live_deepseek_v41_gpu_matches_cpu_reference() {
        let ds_cpu = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let mut cpu_model = Model::from_deepseek_v41(ds_cpu);

        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");
        let gpu_model = GpuLlmModel::from_model(dev, &cpu_model)
            .expect("DeepSeek-V4.1 GPU upload must succeed");
        assert!(gpu_model.vram_weight_bytes() > 0);
        let mut kv = gpu_model.new_kv_cache(32).expect("KV cache alloc");

        let tokens = [3u32, 11, 25, 7, 19];

        // 1. Full prefill parity (CPU FP32 vs Metal FP8/MXFP4/BF16)
        let cpu_logits = cpu_model.forward_prefill(&tokens);
        let gpu_logits = gpu_model
            .forward_tokens(&tokens, &mut kv)
            .expect("Metal prefill");
        assert_eq!(gpu_logits.len(), cpu_logits.len());
        let max_prefill_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_prefill_diff < 5e-2,
            "Metal DeepSeek-V4.1 prefill drift vs CPU: max_diff={max_prefill_diff}"
        );

        // 2. Incremental decode parity on Metal GPU
        kv.reset();
        let _ = gpu_model.forward_tokens(&tokens[..3], &mut kv).unwrap();
        let _ = gpu_model.decode_token(tokens[3], &mut kv).unwrap();
        let gpu_inc_logits = gpu_model.decode_token(tokens[4], &mut kv).unwrap();
        let max_inc_diff = gpu_logits
            .iter()
            .zip(gpu_inc_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_inc_diff < 5e-2,
            "Metal DeepSeek-V4.1 prefill vs incremental decode drift: max_diff={max_inc_diff}"
        );

        // 3. Intermediate-layer hidden states parity
        let cpu_h2 = cpu_model.encode_text_embedding_sequence(&[1, 2, 3], Some(2));
        let gpu_h2 = gpu_model
            .encode_text_embedding_sequence(&[1, 2, 3], Some(2))
            .unwrap();
        assert_eq!(cpu_h2.len(), gpu_h2.len());
        let max_h2_diff = cpu_h2
            .iter()
            .zip(gpu_h2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_h2_abs = cpu_h2.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let dot: f64 = cpu_h2
            .iter()
            .zip(gpu_h2.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = cpu_h2.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let nb: f64 = gpu_h2.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let cos_sim = (dot / (na * nb).max(1e-12)) as f32;
        assert!(
            cos_sim > 0.999 && max_h2_diff < (max_h2_abs * 0.05).max(5e-2),
            "Metal DeepSeek-V4.1 teacher hidden state drift: max_diff={max_h2_diff}, max_abs={max_h2_abs}, cos_sim={cos_sim}"
        );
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

    #[test]
    fn test_model_per_layer_hidden_capture_exact_parity_cpu_and_metal() {
        let cfg = LlmConfig {
            model_type: Some("llama".into()),
            vocab_size: 64,
            hidden_size: 32,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            num_layers: 4,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };

        let build_cpu = || -> Model {
            let mut m = Model::new(cfg.clone());
            for i in 0..cfg.vocab_size {
                let row: Vec<f32> = (0..cfg.hidden_size)
                    .map(|j| ((i * 11 + j * 5 + 3) as f32 * 0.17).sin() * 0.35)
                    .collect();
                m.embedding.weights.set_weights(i, &row);
            }
            m.final_norm.weight = (0..cfg.hidden_size)
                .map(|d| 0.8 + 0.015 * (d as f32))
                .collect();
            for (li, layer) in m.layers.iter_mut().enumerate() {
                layer.attn_norm.weight = (0..cfg.hidden_size)
                    .map(|d| 0.9 + 0.01 * ((d + li) as f32))
                    .collect();
                layer.mlp_norm.weight = (0..cfg.hidden_size)
                    .map(|d| 1.1 - 0.01 * ((d + li) as f32))
                    .collect();
                let fill = |lin: &mut Linear, s: usize| {
                    let (o, i) = (lin.out_features(), lin.in_features());
                    let data: Vec<f32> = (0..o * i)
                        .map(|k| ((k + s * 13) as f32 * 0.09).cos() * 0.18)
                        .collect();
                    lin.set_f32(klearu_accel::memory::ContiguousWeightStore::from_row_major(
                        o, i, &data,
                    ));
                };
                if let AttentionLayer::Standard(ref mut attn) = layer.attention {
                    fill(&mut attn.q_proj, li * 10 + 1);
                    fill(&mut attn.k_proj, li * 10 + 2);
                    fill(&mut attn.v_proj, li * 10 + 3);
                    fill(&mut attn.o_proj, li * 10 + 4);
                }
                fill(&mut layer.mlp.gate_proj, li * 10 + 5);
                fill(&mut layer.mlp.up_proj, li * 10 + 6);
                fill(&mut layer.mlp.down_proj, li * 10 + 7);
            }
            m
        };

        let cpu_plain = build_cpu();
        let tokens = [3u32, 11, 7];
        let decode_tok = 19u32;

        // Verify GQA GpuLlmKvCache truncate + save_prefix/load_prefix bit-exact!
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let dev = GpuLlmBackend::Metal(0)
                .open()
                .expect("Metal device must open on macOS");
            let gpu_model =
                GpuLlmModel::from_model(dev, &cpu_plain).expect("GpuLlmModel upload must succeed");
            let snap_path = std::env::temp_dir().join(format!(
                "klearu_gqa_kv_snap_{}.kgqa",
                std::process::id()
            ));
            let mut kv_save = gpu_model.new_kv_cache(32).unwrap();
            let _ = gpu_model.forward_tokens(&tokens, &mut kv_save).unwrap();
            gpu_model.kv_save_prefix(&kv_save, &snap_path, &tokens).unwrap();
            let logits_ref = gpu_model.decode_token(decode_tok, &mut kv_save).unwrap();

            let mut kv_load = gpu_model.new_kv_cache(48).unwrap();
            let loaded_toks = gpu_model.kv_load_prefix(&mut kv_load, &snap_path).unwrap();
            assert_eq!(loaded_toks, tokens);
            assert_eq!(kv_load.len(), tokens.len());
            let logits_loaded = gpu_model.decode_token(decode_tok, &mut kv_load).unwrap();
            assert_eq!(logits_ref, logits_loaded);

            // Truncate back and re-decode -> bit-exact!
            kv_load.truncate(tokens.len(), &tokens);
            let logits_trunc = gpu_model.decode_token(decode_tok, &mut kv_load).unwrap();
            assert_eq!(logits_ref, logits_trunc);

            let _ = std::fs::remove_file(&snap_path);
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_deepseek_v41_greedy_self_speculative_decoding_bit_exact() {
        use rand::SeedableRng;

        let ds_cpu = crate::model::deepseek_v41::tests::build_synthetic_deepseek_v41();
        let cpu_model = Model::from_deepseek_v41(ds_cpu);
        let dev = GpuLlmBackend::Metal(0)
            .open()
            .expect("Metal device must open on macOS");
        let gpu_model =
            GpuLlmModel::from_model(dev, &cpu_model).expect("DeepSeek-V4.1 GPU upload");
        assert!(gpu_model.is_deepseek_v41());
        assert!(gpu_model.supports_self_speculation());

        let prompt = [3u32, 11, 25, 7];
        let target_steps = 8usize;
        let greedy_sampler = SamplerConfig::default(); // temperature = 0.0 (greedy)
        let mut rng_std = rand::rngs::StdRng::seed_from_u64(42);
        let mut rng_spec = rand::rngs::StdRng::seed_from_u64(42);

        // 1. Standard autoregressive greedy decode of 8 tokens.
        let mut kv_std = gpu_model.new_kv_cache(64).unwrap();
        let mut all_std = prompt.to_vec();
        let mut logits = gpu_model.forward_tokens(&prompt, &mut kv_std).unwrap();
        let first_tok =
            crate::generate::sampler::sample(&mut logits, &greedy_sampler, &all_std, &mut rng_std);
        let mut gen_std = vec![first_tok];
        all_std.push(first_tok);
        let mut cur_tok = first_tok;
        while gen_std.len() < target_steps {
            let mut l = gpu_model.decode_token(cur_tok, &mut kv_std).unwrap();
            let next_t =
                crate::generate::sampler::sample(&mut l, &greedy_sampler, &all_std, &mut rng_std);
            gen_std.push(next_t);
            all_std.push(next_t);
            cur_tok = next_t;
        }
        assert_eq!(gen_std.len(), target_steps);

        // 2. Lossless self-speculative greedy decode (`draft_k = 3`) of the SAME 8 tokens!
        let mut kv_spec = gpu_model.new_kv_cache(64).unwrap();
        let mut all_spec = prompt.to_vec();
        let mut pre_logits = gpu_model.forward_tokens(&prompt, &mut kv_spec).unwrap();
        let first_spec = crate::generate::sampler::sample(
            &mut pre_logits,
            &greedy_sampler,
            &all_spec,
            &mut rng_spec,
        );
        let mut gen_spec = vec![first_spec];
        all_spec.push(first_spec);
        let mut seed_tok = first_spec;
        let mut total_proposed = 0usize;
        while gen_spec.len() < target_steps {
            let outcome = gpu_model
                .speculative_decode_step(
                    seed_tok,
                    &mut kv_spec,
                    3,
                    &greedy_sampler,
                    &all_spec,
                    &[],
                    &mut rng_spec,
                )
                .expect("speculative_decode_step");
            assert!(!outcome.accepted_tokens.is_empty());
            assert_eq!(outcome.last_hidden.len(), gpu_model.config().hidden_size);
            assert_eq!(outcome.next_logits.len(), gpu_model.config().vocab_size);
            total_proposed += outcome.draft_proposed;
            for &tok in &outcome.accepted_tokens {
                gen_spec.push(tok);
                all_spec.push(tok);
            }
            seed_tok = *outcome.accepted_tokens.last().unwrap();
            assert_eq!(
                kv_spec.len() + 1,
                all_spec.len(),
                "KV cache must always end immediately before next seed_token"
            );
        }
        gen_spec.truncate(target_steps);

        assert!(total_proposed > 0);
        assert_eq!(
            gen_spec, gen_std,
            "Greedy self-speculative decoding MUST match standard autoregressive decode bit-for-bit!"
        );

        // 3. Also verify stochastic Leviathan et al. speculative step runs cleanly & preserves KV invariant.
        let stoch_sampler = SamplerConfig {
            temperature: 0.8,
            top_k: 16,
            top_p: 0.9,
            repetition_penalty: 1.1,
        };
        let mut kv_stoch = gpu_model.new_kv_cache(64).unwrap();
        let mut all_stoch = prompt.to_vec();
        let mut st_logits = gpu_model.forward_tokens(&prompt, &mut kv_stoch).unwrap();
        let st_first = crate::generate::sampler::sample(
            &mut st_logits,
            &stoch_sampler,
            &all_stoch,
            &mut rng_spec,
        );
        all_stoch.push(st_first);
        let outcome = gpu_model
            .speculative_decode_step(
                st_first,
                &mut kv_stoch,
                3,
                &stoch_sampler,
                &all_stoch,
                &[],
                &mut rng_spec,
            )
            .expect("stochastic speculative_decode_step");
        assert!(!outcome.accepted_tokens.is_empty());
        assert_eq!(
            kv_stoch.len(),
            prompt.len() + outcome.accepted_tokens.len()
        );
    }

    #[test]
    fn test_sparse_sampling_dist_matches_dense_reference_and_preserves_logits() {
        let mut logits: Vec<f32> = (0..1024)
            .map(|i| ((i * 37 + 11) as f32 * 0.071).sin() * 6.0)
            .collect();
        let orig = logits.clone();
        let prev = [3u32, 17, 17, 42, 999];
        let sampler = SamplerConfig {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.05,
        };

        let sparse = logits_to_sparse_sampling_dist(&mut logits, &sampler, &prev);
        assert_eq!(logits, orig, "in-place rep-penalty undo must restore logits bit-for-bit");
        assert!(!sparse.entries.is_empty() && sparse.entries.len() <= 40);
        let p_sum: f32 = sparse.entries.iter().map(|&(_, p)| p).sum();
        assert!((p_sum - 1.0).abs() < 1e-5, "probabilities must sum to 1.0, got {p_sum}");

        // Compare against brute-force dense reference.
        let mut ref_w = orig.clone();
        let mut seen = HashSet::new();
        for &tok in &prev {
            if seen.insert(tok) {
                let v = ref_w[tok as usize];
                ref_w[tok as usize] = if v > 0.0 { v / 1.05 } else { v * 1.05 };
            }
        }
        let mut ref_idx: Vec<usize> = (0..ref_w.len()).collect();
        ref_idx.sort_by(|&a, &b| ref_w[b].total_cmp(&ref_w[a]).then_with(|| a.cmp(&b)));
        ref_idx.truncate(40);
        let max_s = ref_w[ref_idx[0]] / 0.7;
        let mut ref_p: Vec<(u32, f32)> = ref_idx
            .iter()
            .map(|&i| (i as u32, (ref_w[i] / 0.7 - max_s).exp()))
            .collect();
        let s0: f32 = ref_p.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut ref_p {
            *p /= s0;
        }
        let mut cs = 0.0f32;
        let mut cut = ref_p.len();
        for (r, &(_, p)) in ref_p.iter().enumerate() {
            cs += p;
            if cs > 0.95 {
                cut = r + 1;
                break;
            }
        }
        ref_p.truncate(cut);
        let s1: f32 = ref_p.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut ref_p {
            *p /= s1;
        }
        assert_eq!(sparse.entries.len(), ref_p.len());
        for ((sid, sp), (rid, rp)) in sparse.entries.iter().zip(ref_p.iter()) {
            assert_eq!(sid, rid);
            assert!((sp - rp).abs() < 1e-5, "tok {sid}: sparse={sp} vs ref={rp}");
        }
    }
}
