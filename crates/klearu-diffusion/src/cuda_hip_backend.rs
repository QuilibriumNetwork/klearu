//! Unified NVIDIA CUDA + AMD ROCm HIP GPU compute backend for `klearu-diffusion`.
//!
//! Mirrors the core quantized linear, convolutional, ResNet, FlashAttention / exotic
//! attention, DiT / MMDiT, and AMG V-Cycle building blocks of `metal_backend.rs` on top
//! of [`klearu_accel::gpu::ComputeDevice`] and [`klearu_accel::gpu::ComputeBuffer`].
//!
//! Zero external crates.io GPU bindings are required: `klearu-accel` dynamically loads
//! `libcuda`/`libnvrtc` (CUDA) or `libamdhip64`/`libhiprtc` (HIP) at runtime and
//! JIT-compiles all 56 unified BF16 / quantized / exotic kernels.

use std::sync::Arc;

use klearu_accel::gpu::{
    conv2d_output_hw, AttentionMaskMode, ComputeBuffer, ComputeDevice, GpuBackendKind, GpuError,
};
use klearu_accel::leech::LeechBits;
use klearu_accel::wy::CompactWy;
use rayon::prelude::*;

use crate::exotic_attn::{
    aca_discover_pivots, maxvol_refine, solve_core_matrix_f64, AmgDenoiseConfig, ExoticAttnMode,
    FmmConfig, FmmTreePlan, MaxVolAcaConfig,
};
use crate::weight::quant::{
    bf16_bytes_to_f32_par, fit_and_apply_wy_right, quantize_bf16_bytes_to_leech,
    quantize_bf16_bytes_to_q4_0, quantize_bf16_bytes_to_q8_0,
    quantize_bf16_bytes_to_svd_q4_0_with_wy, quantize_f32_to_leech, quantize_f32_to_q4_0,
    quantize_f32_to_q8_0, quantize_f32_to_svd_q4_0_with_wy, QuantizedLeech, WeightQuant,
};

// ============================================================================
// Unified CUDA / HIP Diffusion Backend Handle
// ============================================================================

/// Unified NVIDIA CUDA / AMD ROCm HIP diffusion compute backend handle.
#[derive(Debug, Clone)]
pub struct CudaHipDiffusionBackend {
    pub dev: Arc<ComputeDevice>,
}

impl CudaHipDiffusionBackend {
    /// Auto-detect and initialize an available CUDA or HIP GPU on `ordinal`.
    ///
    /// Respects `KLEARU_GPU_BACKEND` (`"cuda"` or `"hip"`/`"rocm"`); otherwise tries
    /// NVIDIA CUDA first (when enabled), then AMD ROCm HIP (when enabled).
    pub fn auto_detect(ordinal: i32) -> Result<Self, GpuError> {
        Ok(Self {
            dev: Arc::new(ComputeDevice::auto_detect(ordinal)?),
        })
    }

    /// Initialize an NVIDIA CUDA backend explicitly on `ordinal`.
    #[cfg(feature = "cuda")]
    pub fn new_cuda(ordinal: i32) -> Result<Self, GpuError> {
        Ok(Self {
            dev: Arc::new(ComputeDevice::new_cuda(ordinal)?),
        })
    }

    /// Initialize an AMD ROCm HIP backend explicitly on `ordinal`.
    #[cfg(feature = "hip")]
    pub fn new_hip(ordinal: i32) -> Result<Self, GpuError> {
        Ok(Self {
            dev: Arc::new(ComputeDevice::new_hip(ordinal)?),
        })
    }

    /// Wrap an existing shared [`ComputeDevice`].
    #[inline]
    pub fn from_device(dev: Arc<ComputeDevice>) -> Self {
        Self { dev }
    }

    /// Active backend kind (`GpuBackendKind::Cuda` or `GpuBackendKind::Hip`).
    #[inline]
    pub fn backend_kind(&self) -> GpuBackendKind {
        self.dev.backend_kind()
    }

    /// Human-readable GPU device name.
    #[inline]
    pub fn device_name(&self) -> &str {
        self.dev.device_name()
    }

    /// Device ordinal of the active GPU.
    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        self.dev.device_ordinal()
    }

    /// Block until all queued GPU work on this device completes.
    #[inline]
    pub fn synchronize(&self) -> Result<(), GpuError> {
        self.dev.synchronize()
    }

    /// Multi-level Algebraic Multigrid (AMG) 2D V-cycle latent denoiser on a device-resident
    /// BF16 latent buffer `[channels, height, width]`, delegating directly to
    /// [`ComputeDevice::amg_vcycle_denoise_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn amg_vcycle_denoise_device(
        &self,
        x: &ComputeBuffer,
        channels: usize,
        height: usize,
        width: usize,
        levels: usize,
        blend: f32,
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        self.dev.amg_vcycle_denoise_bf16(
            x,
            channels,
            height,
            width,
            levels,
            blend,
            pre_smooth,
            post_smooth,
        )
    }

    /// Convenience wrapper applying an [`AmgDenoiseConfig`] to a device-resident `[C, H, W]` latent.
    pub fn amg_vcycle_denoise_config_device(
        &self,
        x: &ComputeBuffer,
        channels: usize,
        height: usize,
        width: usize,
        cfg: &AmgDenoiseConfig,
    ) -> Result<ComputeBuffer, GpuError> {
        self.amg_vcycle_denoise_device(
            x,
            channels,
            height,
            width,
            cfg.levels,
            cfg.blend,
            cfg.pre_smooth,
            cfg.post_smooth,
        )
    }

    /// Nearest-neighbor 2× spatial upsample in NCHW `[N, C, H, W] -> [N, C, 2H, 2W]`.
    pub fn nearest_upsample_2x_nchw(
        &self,
        x: &ComputeBuffer,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        let out_elems = n
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h.saturating_mul(2)))
            .and_then(|v| v.checked_mul(w.saturating_mul(2)))
            .ok_or_else(|| GpuError::InvalidArgument("nearest_upsample_2x_nchw size overflow".into()))?;
        let out = self.dev.alloc(out_elems * 2)?;
        self.dev.nearest_upsample_2x_bf16(x, &out, n, c, h, w)?;
        Ok(out)
    }

    /// NCHW channel concatenation `a[N, C_a, H, W] | b[N, C_b, H, W] -> [N, C_a + C_b, H, W]`.
    pub fn cat_channels_nchw(
        &self,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        n: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        let c_tot = c_a
            .checked_add(c_b)
            .ok_or_else(|| GpuError::InvalidArgument("cat_channels_nchw channel sum overflow".into()))?;
        let out_elems = n
            .checked_mul(c_tot)
            .and_then(|v| v.checked_mul(hw))
            .ok_or_else(|| GpuError::InvalidArgument("cat_channels_nchw size overflow".into()))?;
        let out = self.dev.alloc(out_elems * 2)?;
        self.dev.cat_channels_nchw_bf16(a, b, &out, n, c_a, c_b, hw)?;
        Ok(out)
    }
}

// ============================================================================
// Compact WY Outlier-Alignment & Quantized Linear Weights on CUDA / HIP
// ============================================================================

/// Persistent Compact WY Householder outlier-alignment factors (`Y: [in_f, k]`, `T: [k, k]`)
/// uploaded as BF16 on CUDA or HIP.
#[derive(Debug)]
pub struct CudaHipWy {
    pub y: ComputeBuffer,
    pub t: ComputeBuffer,
    pub k: usize,
}

impl CudaHipWy {
    /// Upload a CPU [`CompactWy`] operator to device BF16 buffers (`None` if `wy.k == 0`).
    pub fn from_cpu(dev: &ComputeDevice, wy: &CompactWy) -> Result<Option<Self>, GpuError> {
        if wy.k == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            y: dev.upload_f32_as_bf16(&wy.y)?,
            t: dev.upload_f32_as_bf16(&wy.t)?,
            k: wy.k,
        }))
    }

    #[inline]
    pub fn as_tuple(&self) -> (&ComputeBuffer, &ComputeBuffer, usize) {
        (&self.y, &self.t, self.k)
    }
}

/// Persistent CUDA/HIP linear weight `[out_f, in_f]` in BF16, block-32 Q8_0 / Q4_0,
/// SVDQuant Q4_0 (low-rank BF16 outlier branch + Hadamard + Q4_0), or zero-LUT
/// Leech $\Lambda_{24}$ (1.667 / 2.667 bpw + optional SVD + optional Compact WY).
#[derive(Debug)]
pub enum CudaHipQuantWeight {
    Bf16 {
        weight: ComputeBuffer,
        wy: Option<CudaHipWy>,
        out_f: usize,
        in_f: usize,
    },
    Q8_0 {
        data: ComputeBuffer,
        scales: ComputeBuffer,
        wy: Option<CudaHipWy>,
        out_f: usize,
        in_f: usize,
    },
    Q4_0 {
        data: ComputeBuffer,
        scales: ComputeBuffer,
        wy: Option<CudaHipWy>,
        out_f: usize,
        in_f: usize,
    },
    SvdQ4_0 {
        data: ComputeBuffer,
        scales: ComputeBuffer,
        hadamard_block: usize,
        u: ComputeBuffer,
        v: ComputeBuffer,
        rank: usize,
        wy: Option<CudaHipWy>,
        out_f: usize,
        in_f: usize,
    },
    Leech {
        codes: ComputeBuffer,
        scales: ComputeBuffer,
        bits: LeechBits,
        hadamard_block: usize,
        u: Option<ComputeBuffer>,
        v: Option<ComputeBuffer>,
        rank: usize,
        wy: Option<CudaHipWy>,
        out_f: usize,
        in_f: usize,
    },
}

impl CudaHipQuantWeight {
    /// Upload an already-quantized [`QuantizedLeech`] weight directly to CUDA/HIP device buffers.
    pub fn from_quantized_leech(
        dev: &ComputeDevice,
        q: &QuantizedLeech,
    ) -> Result<Self, GpuError> {
        let hadamard_block = q.hadamard_block();
        let (u, v) = if q.rank > 0 {
            (
                Some(dev.upload_f32_as_bf16(&q.u)?),
                Some(dev.upload_f32_as_bf16(&q.v)?),
            )
        } else {
            (None, None)
        };
        let wy = match q.wy.as_ref() {
            Some(w) => CudaHipWy::from_cpu(dev, w)?,
            None => None,
        };
        Ok(Self::Leech {
            codes: dev.upload_bytes(&q.codes)?,
            scales: dev.upload_bytes(&q.scales_bf16_bytes)?,
            bits: q.bits,
            hadamard_block,
            u,
            v,
            rank: q.rank,
            wy,
            out_f: q.out_f,
            in_f: q.in_f,
        })
    }

    /// Quantize (if applicable) a row-major `f32` matrix `[out_f, in_f]` using [`crate::weight::quant`]
    /// and upload directly to CUDA/HIP device memory.
    ///
    /// Falls back automatically to `Bf16` when `!quant.applies_to(out_f, in_f)`.
    pub fn from_f32(
        dev: &ComputeDevice,
        w: &[f32],
        out_f: usize,
        in_f: usize,
        quant: WeightQuant,
        wy_rank: usize,
    ) -> Result<Self, GpuError> {
        let expected = out_f
            .checked_mul(in_f)
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipQuantWeight shape overflow".into()))?;
        if w.len() != expected {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipQuantWeight::from_f32: weight len {} != out_f*in_f ({out_f}*{in_f}={expected})",
                w.len()
            )));
        }

        if !quant.applies_to(out_f, in_f) {
            if matches!(quant, WeightQuant::Bf16) && wy_rank > 0 && out_f > 0 && in_f > 1 {
                let (rot, wy_cpu) = fit_and_apply_wy_right(w, out_f, in_f, wy_rank);
                let wy = match wy_cpu.as_ref() {
                    Some(op) => CudaHipWy::from_cpu(dev, op)?,
                    None => None,
                };
                return Ok(Self::Bf16 {
                    weight: dev.upload_f32_as_bf16(&rot)?,
                    wy,
                    out_f,
                    in_f,
                });
            }
            return Ok(Self::Bf16 {
                weight: dev.upload_f32_as_bf16(w)?,
                wy: None,
                out_f,
                in_f,
            });
        }

        match quant {
            WeightQuant::Bf16 => {
                if wy_rank > 0 && out_f > 0 && in_f > 1 {
                    let (rot, wy_cpu) = fit_and_apply_wy_right(w, out_f, in_f, wy_rank);
                    let wy = match wy_cpu.as_ref() {
                        Some(op) => CudaHipWy::from_cpu(dev, op)?,
                        None => None,
                    };
                    Ok(Self::Bf16 {
                        weight: dev.upload_f32_as_bf16(&rot)?,
                        wy,
                        out_f,
                        in_f,
                    })
                } else {
                    Ok(Self::Bf16 {
                        weight: dev.upload_f32_as_bf16(w)?,
                        wy: None,
                        out_f,
                        in_f,
                    })
                }
            }
            WeightQuant::Q8_0 => {
                if wy_rank > 0 {
                    let (rot, wy_cpu) = fit_and_apply_wy_right(w, out_f, in_f, wy_rank);
                    let q = quantize_f32_to_q8_0(&rot, out_f, in_f);
                    let wy = match wy_cpu.as_ref() {
                        Some(op) => CudaHipWy::from_cpu(dev, op)?,
                        None => None,
                    };
                    Ok(Self::Q8_0 {
                        data: dev.upload_bytes(&q.data)?,
                        scales: dev.upload_bytes(&q.scales_f16_bytes)?,
                        wy,
                        out_f,
                        in_f,
                    })
                } else {
                    let q = quantize_f32_to_q8_0(w, out_f, in_f);
                    Ok(Self::Q8_0 {
                        data: dev.upload_bytes(&q.data)?,
                        scales: dev.upload_bytes(&q.scales_f16_bytes)?,
                        wy: None,
                        out_f,
                        in_f,
                    })
                }
            }
            WeightQuant::Q4_0 | WeightQuant::E8Bit3 => {
                if wy_rank > 0 {
                    let (rot, wy_cpu) = fit_and_apply_wy_right(w, out_f, in_f, wy_rank);
                    let q = quantize_f32_to_q4_0(&rot, out_f, in_f);
                    let wy = match wy_cpu.as_ref() {
                        Some(op) => CudaHipWy::from_cpu(dev, op)?,
                        None => None,
                    };
                    Ok(Self::Q4_0 {
                        data: dev.upload_bytes(&q.data)?,
                        scales: dev.upload_bytes(&q.scales_f16_bytes)?,
                        wy,
                        out_f,
                        in_f,
                    })
                } else {
                    let q = quantize_f32_to_q4_0(w, out_f, in_f);
                    Ok(Self::Q4_0 {
                        data: dev.upload_bytes(&q.data)?,
                        scales: dev.upload_bytes(&q.scales_f16_bytes)?,
                        wy: None,
                        out_f,
                        in_f,
                    })
                }
            }
            WeightQuant::SvdQ4_0 { rank } | WeightQuant::SvdE8 { rank } => {
                let q = quantize_f32_to_svd_q4_0_with_wy(w, out_f, in_f, rank, None, wy_rank);
                let wy = match q.wy.as_ref() {
                    Some(op) => CudaHipWy::from_cpu(dev, op)?,
                    None => None,
                };
                Ok(Self::SvdQ4_0 {
                    data: dev.upload_bytes(&q.q4.data)?,
                    scales: dev.upload_bytes(&q.q4.scales_f16_bytes)?,
                    hadamard_block: q.hadamard_block,
                    u: dev.upload_f32_as_bf16(&q.u)?,
                    v: dev.upload_f32_as_bf16(&q.v)?,
                    rank: q.rank,
                    wy,
                    out_f,
                    in_f,
                })
            }
            WeightQuant::Leech1_5 => {
                let q = quantize_f32_to_leech(w, out_f, in_f, LeechBits::Bit1_5, 0, wy_rank);
                Self::from_quantized_leech(dev, &q)
            }
            WeightQuant::Leech2_5 => {
                let q = quantize_f32_to_leech(w, out_f, in_f, LeechBits::Bit2_5, 0, wy_rank);
                Self::from_quantized_leech(dev, &q)
            }
            WeightQuant::SvdLeech { rank, bits } => {
                let q = quantize_f32_to_leech(w, out_f, in_f, bits, rank, wy_rank);
                Self::from_quantized_leech(dev, &q)
            }
        }
    }

    /// Quantize (if applicable) raw little-endian BF16 bytes `[out_f, in_f]` and upload
    /// directly to CUDA/HIP device memory.
    pub fn from_bf16_bytes(
        dev: &ComputeDevice,
        bytes: &[u8],
        out_f: usize,
        in_f: usize,
        quant: WeightQuant,
        wy_rank: usize,
    ) -> Result<Self, GpuError> {
        let expected_bytes = out_f
            .checked_mul(in_f)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipQuantWeight byte size overflow".into()))?;
        if bytes.len() != expected_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipQuantWeight::from_bf16_bytes: len {} != {expected_bytes}",
                bytes.len()
            )));
        }

        if !quant.applies_to(out_f, in_f) {
            if matches!(quant, WeightQuant::Bf16) && wy_rank > 0 && out_f > 0 && in_f > 1 {
                let f32_w = bf16_bytes_to_f32_par(bytes, out_f, in_f);
                return Self::from_f32(dev, &f32_w, out_f, in_f, quant, wy_rank);
            }
            return Ok(Self::Bf16 {
                weight: dev.upload_bytes(bytes)?,
                wy: None,
                out_f,
                in_f,
            });
        }

        match quant {
            WeightQuant::Bf16 => {
                if wy_rank > 0 && out_f > 0 && in_f > 1 {
                    let f32_w = bf16_bytes_to_f32_par(bytes, out_f, in_f);
                    Self::from_f32(dev, &f32_w, out_f, in_f, quant, wy_rank)
                } else {
                    Ok(Self::Bf16 {
                        weight: dev.upload_bytes(bytes)?,
                        wy: None,
                        out_f,
                        in_f,
                    })
                }
            }
            WeightQuant::Q8_0 => {
                if wy_rank > 0 {
                    let f32_w = bf16_bytes_to_f32_par(bytes, out_f, in_f);
                    Self::from_f32(dev, &f32_w, out_f, in_f, quant, wy_rank)
                } else {
                    let q = quantize_bf16_bytes_to_q8_0(bytes, out_f, in_f);
                    Ok(Self::Q8_0 {
                        data: dev.upload_bytes(&q.data)?,
                        scales: dev.upload_bytes(&q.scales_f16_bytes)?,
                        wy: None,
                        out_f,
                        in_f,
                    })
                }
            }
            WeightQuant::Q4_0 | WeightQuant::E8Bit3 => {
                if wy_rank > 0 {
                    let f32_w = bf16_bytes_to_f32_par(bytes, out_f, in_f);
                    Self::from_f32(dev, &f32_w, out_f, in_f, quant, wy_rank)
                } else {
                    let q = quantize_bf16_bytes_to_q4_0(bytes, out_f, in_f);
                    Ok(Self::Q4_0 {
                        data: dev.upload_bytes(&q.data)?,
                        scales: dev.upload_bytes(&q.scales_f16_bytes)?,
                        wy: None,
                        out_f,
                        in_f,
                    })
                }
            }
            WeightQuant::SvdQ4_0 { rank } | WeightQuant::SvdE8 { rank } => {
                let q = quantize_bf16_bytes_to_svd_q4_0_with_wy(bytes, out_f, in_f, rank, wy_rank);
                let wy = match q.wy.as_ref() {
                    Some(op) => CudaHipWy::from_cpu(dev, op)?,
                    None => None,
                };
                Ok(Self::SvdQ4_0 {
                    data: dev.upload_bytes(&q.q4.data)?,
                    scales: dev.upload_bytes(&q.q4.scales_f16_bytes)?,
                    hadamard_block: q.hadamard_block,
                    u: dev.upload_f32_as_bf16(&q.u)?,
                    v: dev.upload_f32_as_bf16(&q.v)?,
                    rank: q.rank,
                    wy,
                    out_f,
                    in_f,
                })
            }
            WeightQuant::Leech1_5 => {
                let q = quantize_bf16_bytes_to_leech(
                    bytes,
                    out_f,
                    in_f,
                    LeechBits::Bit1_5,
                    0,
                    wy_rank,
                );
                Self::from_quantized_leech(dev, &q)
            }
            WeightQuant::Leech2_5 => {
                let q = quantize_bf16_bytes_to_leech(
                    bytes,
                    out_f,
                    in_f,
                    LeechBits::Bit2_5,
                    0,
                    wy_rank,
                );
                Self::from_quantized_leech(dev, &q)
            }
            WeightQuant::SvdLeech { rank, bits } => {
                let q = quantize_bf16_bytes_to_leech(bytes, out_f, in_f, bits, rank, wy_rank);
                Self::from_quantized_leech(dev, &q)
            }
        }
    }

    /// Output dimension (`out_f`).
    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_f, .. }
            | Self::Q8_0 { out_f, .. }
            | Self::Q4_0 { out_f, .. }
            | Self::SvdQ4_0 { out_f, .. }
            | Self::Leech { out_f, .. } => *out_f,
        }
    }

    /// Input dimension (`in_f`).
    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_f, .. }
            | Self::Q8_0 { in_f, .. }
            | Self::Q4_0 { in_f, .. }
            | Self::SvdQ4_0 { in_f, .. }
            | Self::Leech { in_f, .. } => *in_f,
        }
    }

    /// Returns `true` when stored in a compressed quantized format (`Q8_0`, `Q4_0`, `SvdQ4_0`, `Leech`).
    #[inline]
    pub fn is_quantized(&self) -> bool {
        !matches!(self, Self::Bf16 { .. })
    }

    /// Execute `out[m, out_f] = [out +] a[m, in_f] @ W[out_f, in_f]^T [+ bias[out_f]]`
    /// into a pre-allocated BF16 device buffer `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_into(
        &self,
        dev: &ComputeDevice,
        a: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || self.out_features() == 0 || self.in_features() == 0 {
            return Ok(());
        }
        match self {
            Self::Bf16 {
                weight,
                wy,
                out_f,
                in_f,
            } => {
                let a_rot = match wy.as_ref() {
                    Some(op) if op.k > 0 => Some(dev.compact_wy_apply_inverse_bf16(
                        a, &op.y, &op.t, m, *in_f, op.k,
                    )?),
                    _ => None,
                };
                let a_use = a_rot.as_ref().unwrap_or(a);
                dev.sgemm_bf16_nt(a_use, weight, out, m, *out_f, *in_f, bias, add_c)
            }
            Self::Q8_0 {
                data,
                scales,
                wy,
                out_f,
                in_f,
            } => dev.linear_q8_0_bf16(
                a,
                data,
                scales,
                out,
                m,
                *out_f,
                *in_f,
                1,
                wy.as_ref().map(CudaHipWy::as_tuple),
                None,
                bias,
                add_c,
            ),
            Self::Q4_0 {
                data,
                scales,
                wy,
                out_f,
                in_f,
            } => dev.linear_q4_0_bf16(
                a,
                data,
                scales,
                out,
                m,
                *out_f,
                *in_f,
                1,
                wy.as_ref().map(CudaHipWy::as_tuple),
                None,
                bias,
                add_c,
            ),
            Self::SvdQ4_0 {
                data,
                scales,
                hadamard_block,
                u,
                v,
                rank,
                wy,
                out_f,
                in_f,
            } => {
                let svd = if *rank > 0 { Some((u, v, *rank)) } else { None };
                dev.linear_q4_0_bf16(
                    a,
                    data,
                    scales,
                    out,
                    m,
                    *out_f,
                    *in_f,
                    *hadamard_block,
                    wy.as_ref().map(CudaHipWy::as_tuple),
                    svd,
                    bias,
                    add_c,
                )
            }
            Self::Leech {
                codes,
                scales,
                bits,
                hadamard_block,
                u,
                v,
                rank,
                wy,
                out_f,
                in_f,
            } => {
                let svd = match (u.as_ref(), v.as_ref()) {
                    (Some(ub), Some(vb)) if *rank > 0 => Some((ub, vb, *rank)),
                    _ => None,
                };
                dev.linear_leech_bf16(
                    a,
                    codes,
                    scales,
                    out,
                    m,
                    *out_f,
                    *in_f,
                    *bits,
                    *hadamard_block,
                    wy.as_ref().map(CudaHipWy::as_tuple),
                    svd,
                    bias,
                    add_c,
                )
            }
        }
    }

    /// Forward linear projection returning the BF16 output buffer `[m, out_f]`.
    ///
    /// When `add_c` is `Some(residual)`, accumulates in-place (`residual += a @ W^T [+ bias]`)
    /// and returns a device clone of the updated residual buffer.
    pub fn forward(
        &self,
        dev: &ComputeDevice,
        a: &ComputeBuffer,
        m: usize,
        bias: Option<&ComputeBuffer>,
        add_c: Option<&mut ComputeBuffer>,
    ) -> Result<ComputeBuffer, GpuError> {
        if let Some(c_buf) = add_c {
            self.forward_into(dev, a, c_buf, m, bias, true)?;
            return dev.clone_buffer(c_buf);
        }
        let out_bytes = m
            .checked_mul(self.out_features())
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipQuantWeight output size overflow".into()))?;
        let out = dev.alloc(out_bytes)?;
        self.forward_into(dev, a, &out, m, bias, false)?;
        Ok(out)
    }
}

// ============================================================================
// Device-Resident Exotic Attention (MaxVol/ACA & Multi-Level 2D/3D FMM)
// ============================================================================

/// Device-resident MaxVol / Adaptive Cross Approximation nonlinear softmax self-attention
/// on `ComputeDevice` (`q: [seq, nh*d]`, `k,v: [seq, nkv*d]` BF16 LH -> `[seq, nh*d]` BF16 LH).
#[allow(clippy::too_many_arguments)]
pub fn maxvol_aca_attention_device(
    dev: &ComputeDevice,
    q: &ComputeBuffer,
    k: &ComputeBuffer,
    v: &ComputeBuffer,
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: &MaxVolAcaConfig,
) -> Result<ComputeBuffer, GpuError> {
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || num_heads % num_kv_heads != 0 {
        return Err(GpuError::InvalidArgument(format!(
            "maxvol_aca_attention_device: invalid head geometry (nh={num_heads}, nkv={num_kv_heads}, d={head_dim})"
        )));
    }
    let d = head_dim;
    let q_dim = num_heads * d;
    let kv_dim = num_kv_heads * d;
    if seq_len == 0 {
        return dev.alloc(0);
    }

    let heads_per_kv = num_heads / num_kv_heads;
    let scale_f32 = 1.0f32 / (d as f32).sqrt();
    let r_target = config.rank.max(1).min(seq_len);

    let mut k_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_gpu_heads = Vec::with_capacity(num_kv_heads);
    for kvh in 0..num_kv_heads {
        k_gpu_heads.push(dev.slice_cols_bf16(k, seq_len, kv_dim, kvh * d, d)?);
        v_gpu_heads.push(dev.slice_cols_bf16(v, seq_len, kv_dim, kvh * d, d)?);
    }
    let mut q_gpu_heads = Vec::with_capacity(num_heads);
    for hi in 0..num_heads {
        q_gpu_heads.push(dev.slice_cols_bf16(q, seq_len, q_dim, hi * d, d)?);
    }

    let out_hl = dev.alloc(num_heads * seq_len * d * 2)?;

    if r_target >= seq_len {
        let scores = dev.alloc(seq_len * seq_len * 2)?;
        let probs = dev.alloc(seq_len * seq_len * 2)?;
        let oh = dev.alloc(seq_len * d * 2)?;
        let rmax = dev.alloc(seq_len * 4)?;
        let rsum = dev.alloc(seq_len * 4)?;
        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            dev.sgemm_bf16_nt(
                &q_gpu_heads[hi],
                &k_gpu_heads[kvh],
                &scores,
                seq_len,
                seq_len,
                d,
                None,
                false,
            )?;
            dev.row_exp_shift_bf16(
                &scores,
                None,
                &probs,
                &rmax,
                &rsum,
                seq_len,
                seq_len,
                scale_f32,
                true,
            )?;
            dev.sgemm_bf16_nn(
                &probs,
                &v_gpu_heads[kvh],
                &oh,
                seq_len,
                d,
                seq_len,
                None,
                false,
            )?;
            dev.copy_d2d(&out_hl, hi * seq_len * d * 2, &oh, 0, seq_len * d * 2)?;
        }
    } else {
        // Download Q/K heads once for parallel O(N r d) ACA pivot discovery on CPU.
        let mut k_cpu_heads = Vec::with_capacity(num_kv_heads);
        for kh in &k_gpu_heads {
            k_cpu_heads.push(dev.download_bf16_as_f32(kh, seq_len * d)?);
        }
        let mut q_cpu_heads = Vec::with_capacity(num_heads);
        for qh in &q_gpu_heads {
            q_cpu_heads.push(dev.download_bf16_as_f32(qh, seq_len * d)?);
        }

        let aca_pivots: Vec<(Vec<usize>, Vec<usize>)> = (0..num_heads)
            .into_par_iter()
            .map(|hi| {
                let kvh = hi / heads_per_kv;
                aca_discover_pivots(
                    &q_cpu_heads[hi],
                    &k_cpu_heads[kvh],
                    seq_len,
                    d,
                    scale_f32,
                    r_target,
                    config.aca_tol as f64,
                )
            })
            .collect();

        // Step 2: Gather K_J and compute shifted C_norm on GPU, then refine pivots via MaxVol.
        let mut step2_cpu = Vec::with_capacity(num_heads);
        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            let r = aca_pivots[hi].0.len();
            let col_piv_u32: Vec<u32> = aca_pivots[hi].1.iter().map(|&j| j as u32).collect();
            let col_piv_buf = dev.upload_u32(&col_piv_u32)?;
            let k_piv_gpu = dev.alloc(r * d * 2)?;
            dev.gather_rows_bf16(&k_gpu_heads[kvh], &col_piv_buf, &k_piv_gpu, r, d)?;

            let s_c_gpu = dev.alloc(seq_len * r * 2)?;
            dev.sgemm_bf16_nt(
                &q_gpu_heads[hi],
                &k_piv_gpu,
                &s_c_gpu,
                seq_len,
                r,
                d,
                None,
                false,
            )?;

            let c_norm_gpu = dev.alloc(seq_len * r * 2)?;
            let row_max_c_buf = dev.alloc(seq_len * 4)?;
            let row_sum_c_buf = dev.alloc(seq_len * 4)?;
            dev.row_exp_shift_bf16(
                &s_c_gpu,
                None,
                &c_norm_gpu,
                &row_max_c_buf,
                &row_sum_c_buf,
                seq_len,
                r,
                scale_f32,
                false,
            )?;

            let c_norm_f32 = dev.download_bf16_as_f32(&c_norm_gpu, seq_len * r)?;
            let row_max_c_f32 = dev.download_f32(&row_max_c_buf, seq_len)?;
            step2_cpu.push((c_norm_f32, row_max_c_f32));
        }

        let refined: Vec<(Vec<usize>, Vec<f64>, Vec<f32>)> = step2_cpu
            .into_par_iter()
            .zip(aca_pivots.into_par_iter())
            .map(|((c_norm_f32, row_max_c_f32), (mut row_pivots, _))| {
                let r = row_pivots.len();
                let c_f64: Vec<f64> = c_norm_f32.iter().map(|&val| val as f64).collect();
                let _ = maxvol_refine(
                    &c_f64,
                    seq_len,
                    r,
                    &mut row_pivots,
                    config.maxvol_iters,
                    config.maxvol_tol as f64,
                );
                (row_pivots, c_f64, row_max_c_f32)
            })
            .collect();

        // Step 3: Gather Q_I, compute S_R = Q_I K_h^T, R_mat, and RV = R_mat @ V_h on GPU.
        let mut step3_cpu = Vec::with_capacity(num_heads);
        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            let row_pivots = &refined[hi].0;
            let r = row_pivots.len();
            let row_piv_u32: Vec<u32> = row_pivots.iter().map(|&idx| idx as u32).collect();
            let row_piv_buf = dev.upload_u32(&row_piv_u32)?;
            let q_piv_gpu = dev.alloc(r * d * 2)?;
            dev.gather_rows_bf16(&q_gpu_heads[hi], &row_piv_buf, &q_piv_gpu, r, d)?;

            let s_r_gpu = dev.alloc(r * seq_len * 2)?;
            dev.sgemm_bf16_nt(
                &q_piv_gpu,
                &k_gpu_heads[kvh],
                &s_r_gpu,
                r,
                seq_len,
                d,
                None,
                false,
            )?;

            let r_mat_gpu = dev.alloc(r * seq_len * 2)?;
            let m_r_buf = dev.alloc(r * 4)?;
            let r_ones_buf = dev.alloc(r * 4)?;
            dev.row_exp_shift_bf16(
                &s_r_gpu,
                None,
                &r_mat_gpu,
                &m_r_buf,
                &r_ones_buf,
                r,
                seq_len,
                scale_f32,
                false,
            )?;

            let rv_gpu = dev.alloc(r * d * 2)?;
            dev.sgemm_bf16_nn(
                &r_mat_gpu,
                &v_gpu_heads[kvh],
                &rv_gpu,
                r,
                d,
                seq_len,
                None,
                false,
            )?;

            let rv_f32 = dev.download_bf16_as_f32(&rv_gpu, r * d)?;
            let m_r_f32 = dev.download_f32(&m_r_buf, r)?;
            let r_ones_f32 = dev.download_f32(&r_ones_buf, r)?;
            step3_cpu.push((rv_f32, m_r_f32, r_ones_f32));
        }

        // Step 4: Tiny r x r core LU solve on CPU + final O_h = Alpha [seq, r] @ P [r, d] on GPU.
        let ridge = config.ridge as f64;
        let step4_cpu: Vec<(usize, Vec<f32>, Vec<f32>)> = refined
            .into_par_iter()
            .zip(step3_cpu.into_par_iter())
            .map(|((row_pivots, c_f64, row_max_c_f32), (rv_f32, m_r_f32, r_ones_f32))| {
                let r = row_pivots.len();
                let mut p_f32 = vec![0.0f32; r * d];
                let mut w_mat = vec![0.0f64; r * r];
                let mut pivot_weight = vec![0.0f64; r];
                for b in 0..r {
                    let r_sum = r_ones_f32[b] as f64;
                    let inv_r = if r_sum > 1e-12 { (1.0 / r_sum) as f32 } else { 0.0 };
                    for di in 0..d {
                        p_f32[b * d + di] = rv_f32[b * d + di] * inv_r;
                    }
                    let piv_row = row_pivots[b];
                    let scale_rhs = ((m_r_f32[b] as f64) - (row_max_c_f32[piv_row] as f64))
                        .clamp(-20.0, 20.0)
                        .exp();
                    pivot_weight[b] = r_sum * scale_rhs;
                    w_mat[b * r..(b + 1) * r]
                        .copy_from_slice(&c_f64[piv_row * r..(piv_row + 1) * r]);
                }

                let mut wt_mat = vec![0.0f64; r * r];
                for a_i in 0..r {
                    for b_i in 0..r {
                        wt_mat[a_i * r + b_i] = w_mat[b_i * r + a_i];
                    }
                }
                let mut ct_f64 = vec![0.0f64; r * seq_len];
                for i in 0..seq_len {
                    for a_i in 0..r {
                        ct_f64[a_i * seq_len + i] = c_f64[i * r + a_i];
                    }
                }
                let bt_f64 = solve_core_matrix_f64(&wt_mat, r, &ct_f64, seq_len, ridge);

                let mut alpha_f32 = vec![0.0f32; seq_len * r];
                for i in 0..seq_len {
                    let mut sum_signed = 0.0f64;
                    let mut sum_abs = 0.0f64;
                    let mut sum_pos = 0.0f64;
                    let mut all_finite = true;
                    for b in 0..r {
                        let w_ib = bt_f64[b * seq_len + i] * pivot_weight[b];
                        if !w_ib.is_finite() {
                            all_finite = false;
                            break;
                        }
                        sum_signed += w_ib;
                        sum_abs += w_ib.abs();
                        if w_ib > 0.0 {
                            sum_pos += w_ib;
                        }
                    }
                    let dst = &mut alpha_f32[i * r..(i + 1) * r];
                    if all_finite && sum_signed > 0.02 * sum_abs && sum_signed > 1e-12 {
                        let inv = 1.0 / sum_signed;
                        for b in 0..r {
                            dst[b] = (bt_f64[b * seq_len + i] * pivot_weight[b] * inv) as f32;
                        }
                    } else if all_finite && sum_pos > 1e-12 {
                        let inv = 1.0 / sum_pos;
                        for b in 0..r {
                            let w_ib = bt_f64[b * seq_len + i] * pivot_weight[b];
                            dst[b] = if w_ib > 0.0 { (w_ib * inv) as f32 } else { 0.0 };
                        }
                    } else {
                        let c_row = &c_f64[i * r..(i + 1) * r];
                        let inv_c = 1.0 / c_row.iter().sum::<f64>().max(1e-12);
                        for b in 0..r {
                            dst[b] = (c_row[b] * inv_c) as f32;
                        }
                    }
                }
                (r, alpha_f32, p_f32)
            })
            .collect();

        let oh_gpu = dev.alloc(seq_len * d * 2)?;
        for (hi, (r, alpha_f32, p_f32)) in step4_cpu.into_iter().enumerate() {
            let alpha_gpu = dev.upload_f32_as_bf16(&alpha_f32)?;
            let p_gpu = dev.upload_f32_as_bf16(&p_f32)?;
            dev.sgemm_bf16_nn(&alpha_gpu, &p_gpu, &oh_gpu, seq_len, d, r, None, false)?;
            dev.copy_d2d(&out_hl, hi * seq_len * d * 2, &oh_gpu, 0, seq_len * d * 2)?;
        }
    }

    let out_lh = dev.alloc(num_heads * seq_len * d * 2)?;
    dev.permute_hl_to_lh_bf16(&out_hl, &out_lh, seq_len, num_heads, d)?;
    Ok(out_lh)
}

/// Device-resident multi-level 2D/3D Greengard-Rokhlin Fast Multipole Method (FMM)
/// self-attention on `ComputeDevice` (`q: [seq, nh*d]`, `k,v: [seq, nkv*d]` BF16 LH -> `[seq, nh*d]` BF16 LH).
#[allow(clippy::too_many_arguments)]
pub fn fmm_attention_device(
    dev: &ComputeDevice,
    q: &ComputeBuffer,
    k: &ComputeBuffer,
    v: &ComputeBuffer,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &FmmTreePlan,
) -> Result<ComputeBuffer, GpuError> {
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || num_heads % num_kv_heads != 0 {
        return Err(GpuError::InvalidArgument(format!(
            "fmm_attention_device: invalid head geometry (nh={num_heads}, nkv={num_kv_heads}, d={head_dim})"
        )));
    }
    let seq = plan.seq_len;
    let d = head_dim;
    let q_dim = num_heads * d;
    let kv_dim = num_kv_heads * d;
    if seq == 0 {
        return dev.alloc(0);
    }

    let heads_per_kv = num_heads / num_kv_heads;
    let scale_f32 = 1.0f32 / (d as f32).sqrt();
    let num_nodes = plan.num_nodes();

    let mut k_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut kv_cpu_heads = Vec::with_capacity(num_kv_heads);
    for kvh in 0..num_kv_heads {
        let kh_gpu = dev.slice_cols_bf16(k, seq, kv_dim, kvh * d, d)?;
        let vh_gpu = dev.slice_cols_bf16(v, seq, kv_dim, kvh * d, d)?;
        let kh_cpu = dev.download_bf16_as_f32(&kh_gpu, seq * d)?;
        let vh_cpu = dev.download_bf16_as_f32(&vh_gpu, seq * d)?;
        k_gpu_heads.push(kh_gpu);
        v_gpu_heads.push(vh_gpu);
        kv_cpu_heads.push((kh_cpu, vh_cpu));
    }

    // Bottom-up P2M + M2M hierarchical multipole pooling in parallel across KV heads.
    let node_tables: Vec<(Vec<f32>, Vec<f32>)> = kv_cpu_heads
        .into_par_iter()
        .map(|(kh, vh)| {
            let mut k_sum = vec![0.0f64; num_nodes * d];
            let mut v_sum = vec![0.0f64; num_nodes * d];
            let mut k_node = vec![0.0f32; num_nodes * d];
            let mut v_node = vec![0.0f32; num_nodes * d];

            if plan.num_levels > 0 {
                let leaf_level = plan.num_levels - 1;
                let leaf_start = plan.level_offsets[leaf_level];
                let leaf_end = plan.level_offsets[leaf_level + 1];
                for nid in leaf_start..leaf_end {
                    let node = &plan.nodes[nid];
                    let ks = &mut k_sum[nid * d..(nid + 1) * d];
                    let vs = &mut v_sum[nid * d..(nid + 1) * d];
                    for &tok in &node.members {
                        let kt = &kh[tok * d..(tok + 1) * d];
                        let vt = &vh[tok * d..(tok + 1) * d];
                        for di in 0..d {
                            ks[di] += kt[di] as f64;
                            vs[di] += vt[di] as f64;
                        }
                    }
                    let inv_m = 1.0f64 / (node.mass as f64);
                    for di in 0..d {
                        k_node[nid * d + di] = (ks[di] * inv_m) as f32;
                        v_node[nid * d + di] = (vs[di] * inv_m) as f32;
                    }
                }
                for level in (0..leaf_level).rev() {
                    let start = plan.level_offsets[level];
                    let end = plan.level_offsets[level + 1];
                    for nid in start..end {
                        let node = &plan.nodes[nid];
                        let inv_m = 1.0f64 / (node.mass as f64);
                        for di in 0..d {
                            let mut sk = 0.0f64;
                            let mut sv = 0.0f64;
                            for &cid in &node.children {
                                sk += k_sum[cid * d + di];
                                sv += v_sum[cid * d + di];
                            }
                            k_sum[nid * d + di] = sk;
                            v_sum[nid * d + di] = sv;
                            k_node[nid * d + di] = (sk * inv_m) as f32;
                            v_node[nid * d + di] = (sv * inv_m) as f32;
                        }
                    }
                }
            }
            (k_node, v_node)
        })
        .collect();

    let mut k_node_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_node_gpu_heads = Vec::with_capacity(num_kv_heads);
    for (k_node, v_node) in &node_tables {
        k_node_gpu_heads.push(dev.upload_f32_as_bf16(k_node)?);
        v_node_gpu_heads.push(dev.upload_f32_as_bf16(v_node)?);
    }

    let text_len = plan.config.text_len;
    let text_off = plan.text_offset;
    let neg_inf_init = vec![f32::NEG_INFINITY; seq];
    let zero_init = vec![0.0f32; seq];
    let out_hl = dev.alloc(num_heads * seq * d * 2)?;

    // Pre-upload head-invariant leaf index and log-mass tables once across all heads.
    struct UploadedLeaf {
        mq: usize,
        q_idx_buf: ComputeBuffer,
        near: Option<(usize, ComputeBuffer)>,
        far: Option<(usize, ComputeBuffer, ComputeBuffer)>,
    }
    let mut uploaded_leaves = Vec::with_capacity(plan.leaf_plans.len());
    for lp in &plan.leaf_plans {
        let leaf_node = &plan.nodes[lp.leaf_node_id];
        let mq = leaf_node.mass;
        if mq == 0 {
            continue;
        }
        let q_idx_u32: Vec<u32> = leaf_node.members.iter().map(|&t| t as u32).collect();
        let q_idx_buf = dev.upload_u32(&q_idx_u32)?;

        let mut near_idx: Vec<u32> = Vec::with_capacity(text_len + lp.near_tokens.len());
        for t in 0..text_len {
            near_idx.push((text_off + t) as u32);
        }
        for &tok in &lp.near_tokens {
            near_idx.push(tok as u32);
        }
        let near = if !near_idx.is_empty() {
            Some((near_idx.len(), dev.upload_u32(&near_idx)?))
        } else {
            None
        };

        let far = if !lp.far_m2l_nodes.is_empty() {
            let far_idx: Vec<u32> = lp.far_m2l_nodes.iter().map(|&nid| nid as u32).collect();
            let far_bias: Vec<f32> = lp
                .far_m2l_nodes
                .iter()
                .map(|&nid| plan.nodes[nid].log_mass)
                .collect();
            Some((
                far_idx.len(),
                dev.upload_u32(&far_idx)?,
                dev.upload_f32(&far_bias)?,
            ))
        } else {
            None
        };

        uploaded_leaves.push(UploadedLeaf {
            mq,
            q_idx_buf,
            near,
            far,
        });
    }

    let text_idx_buf = if text_len > 0 {
        let idx: Vec<u32> = (0..text_len).map(|t| (text_off + t) as u32).collect();
        Some(dev.upload_u32(&idx)?)
    } else {
        None
    };

    for hi in 0..num_heads {
        let kvh = hi / heads_per_kv;
        let qh_gpu = dev.slice_cols_bf16(q, seq, q_dim, hi * d, d)?;
        let kh_gpu = &k_gpu_heads[kvh];
        let vh_gpu = &v_gpu_heads[kvh];
        let kn_gpu = &k_node_gpu_heads[kvh];
        let vn_gpu = &v_node_gpu_heads[kvh];

        let oh_gpu = dev.alloc(seq * d * 2)?;
        dev.memset_zero(&oh_gpu, seq * d * 2)?;
        let m_acc = dev.upload_f32(&neg_inf_init)?;
        let l_acc = dev.upload_f32(&zero_init)?;

        for leaf in &uploaded_leaves {
            let mq = leaf.mq;
            let q_leaf = dev.alloc(mq * d * 2)?;
            dev.gather_rows_bf16(&qh_gpu, &leaf.q_idx_buf, &q_leaf, mq, d)?;

            if let Some((m_near, ref near_idx_buf)) = leaf.near {
                let k_near = dev.alloc(m_near * d * 2)?;
                let v_near = dev.alloc(m_near * d * 2)?;
                dev.gather_rows_bf16(kh_gpu, near_idx_buf, &k_near, m_near, d)?;
                dev.gather_rows_bf16(vh_gpu, near_idx_buf, &v_near, m_near, d)?;

                let s_near = dev.alloc(mq * m_near * 2)?;
                dev.sgemm_bf16_nt(&q_leaf, &k_near, &s_near, mq, m_near, d, None, false)?;
                let p_near = dev.alloc(mq * m_near * 2)?;
                let m_n = dev.alloc(mq * 4)?;
                let l_n = dev.alloc(mq * 4)?;
                dev.row_exp_shift_bf16(
                    &s_near,
                    None,
                    &p_near,
                    &m_n,
                    &l_n,
                    mq,
                    m_near,
                    scale_f32,
                    true,
                )?;
                let o_near = dev.alloc(mq * d * 2)?;
                dev.sgemm_bf16_nn(&p_near, &v_near, &o_near, mq, d, m_near, None, false)?;
                dev.fmm_far_accumulate_bf16(
                    &oh_gpu,
                    &m_acc,
                    &l_acc,
                    &o_near,
                    &m_n,
                    &l_n,
                    Some(&leaf.q_idx_buf),
                    mq,
                    d,
                )?;
            }

            if let Some((m_far, ref far_idx_buf, ref far_bias_buf)) = leaf.far {
                let k_far = dev.alloc(m_far * d * 2)?;
                let v_far = dev.alloc(m_far * d * 2)?;
                dev.gather_rows_bf16(kn_gpu, far_idx_buf, &k_far, m_far, d)?;
                dev.gather_rows_bf16(vn_gpu, far_idx_buf, &v_far, m_far, d)?;

                let s_far = dev.alloc(mq * m_far * 2)?;
                dev.sgemm_bf16_nt(&q_leaf, &k_far, &s_far, mq, m_far, d, None, false)?;
                let p_far = dev.alloc(mq * m_far * 2)?;
                let m_f = dev.alloc(mq * 4)?;
                let l_f = dev.alloc(mq * 4)?;
                dev.row_exp_shift_bf16(
                    &s_far,
                    Some(far_bias_buf),
                    &p_far,
                    &m_f,
                    &l_f,
                    mq,
                    m_far,
                    scale_f32,
                    true,
                )?;
                let o_far = dev.alloc(mq * d * 2)?;
                dev.sgemm_bf16_nn(&p_far, &v_far, &o_far, mq, d, m_far, None, false)?;
                dev.fmm_far_accumulate_bf16(
                    &oh_gpu,
                    &m_acc,
                    &l_acc,
                    &o_far,
                    &m_f,
                    &l_f,
                    Some(&leaf.q_idx_buf),
                    mq,
                    d,
                )?;
            }
        }

        if let Some(ref tidx_buf) = text_idx_buf {
            let q_text = dev.alloc(text_len * d * 2)?;
            dev.gather_rows_bf16(&qh_gpu, tidx_buf, &q_text, text_len, d)?;
            let s_txt = dev.alloc(text_len * seq * 2)?;
            dev.sgemm_bf16_nt(&q_text, kh_gpu, &s_txt, text_len, seq, d, None, false)?;
            let p_txt = dev.alloc(text_len * seq * 2)?;
            let m_t = dev.alloc(text_len * 4)?;
            let l_t = dev.alloc(text_len * 4)?;
            dev.row_exp_shift_bf16(
                &s_txt,
                None,
                &p_txt,
                &m_t,
                &l_t,
                text_len,
                seq,
                scale_f32,
                true,
            )?;
            let o_txt = dev.alloc(text_len * d * 2)?;
            dev.sgemm_bf16_nn(&p_txt, vh_gpu, &o_txt, text_len, d, seq, None, false)?;
            dev.fmm_far_accumulate_bf16(
                &oh_gpu,
                &m_acc,
                &l_acc,
                &o_txt,
                &m_t,
                &l_t,
                Some(tidx_buf),
                text_len,
                d,
            )?;
        }

        dev.copy_d2d(&out_hl, hi * seq * d * 2, &oh_gpu, 0, seq * d * 2)?;
    }

    let out_lh = dev.alloc(num_heads * seq * d * 2)?;
    dev.permute_hl_to_lh_bf16(&out_hl, &out_lh, seq, num_heads, d)?;
    Ok(out_lh)
}

// ============================================================================
// Reusable Diffusion / UNet / VAE / DiT / MMDiT GPU Layers on ComputeDevice
// ============================================================================

/// GPU-resident NCHW 2D convolution on CUDA/HIP using [`ComputeDevice::conv2d_nchw_bf16`].
#[derive(Debug)]
pub struct CudaHipConv2d {
    /// Weight in OIHW layout `[out_c, in_c, kh, kw]` stored as BF16.
    pub weight: ComputeBuffer,
    /// Optional per-output-channel bias `[out_c]` stored as BF16.
    pub bias: Option<ComputeBuffer>,
    pub in_c: usize,
    pub out_c: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
}

impl CudaHipConv2d {
    /// Upload OIHW `f32` weights (`[out_c, in_c, kh, kw]`) and optional bias (`[out_c]`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32(
        dev: &ComputeDevice,
        weight: &[f32],
        bias: Option<&[f32]>,
        in_c: usize,
        out_c: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<Self, GpuError> {
        let expected_w = out_c
            .checked_mul(in_c)
            .and_then(|v| v.checked_mul(kh))
            .and_then(|v| v.checked_mul(kw))
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipConv2d weight size overflow".into()))?;
        if weight.len() != expected_w {
            return Err(GpuError::InvalidArgument(format!(
                "CudaHipConv2d::from_f32: weight len {} != {out_c}*{in_c}*{kh}*{kw}={expected_w}",
                weight.len()
            )));
        }
        let bias_buf = match bias {
            Some(b) => {
                if b.len() != out_c {
                    return Err(GpuError::InvalidArgument(format!(
                        "CudaHipConv2d::from_f32: bias len {} != out_c ({out_c})",
                        b.len()
                    )));
                }
                Some(dev.upload_f32_as_bf16(b)?)
            }
            None => None,
        };
        Ok(Self {
            weight: dev.upload_f32_as_bf16(weight)?,
            bias: bias_buf,
            in_c,
            out_c,
            kh,
            kw,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
        })
    }

    /// Forward NCHW convolution `[n, in_c, h, w] -> ([n, out_c, out_h, out_w], out_h, out_w)`.
    pub fn forward_nchw(
        &self,
        dev: &ComputeDevice,
        x_nchw: &ComputeBuffer,
        n: usize,
        h: usize,
        w: usize,
    ) -> Result<(ComputeBuffer, usize, usize), GpuError> {
        let (out_h, out_w) = conv2d_output_hw(
            h,
            w,
            self.kh,
            self.kw,
            self.stride_h,
            self.stride_w,
            self.pad_h,
            self.pad_w,
        )?;
        let out = dev.conv2d_nchw_bf16(
            x_nchw,
            &self.weight,
            self.bias.as_ref(),
            n,
            self.in_c,
            h,
            w,
            self.out_c,
            self.kh,
            self.kw,
            self.stride_h,
            self.stride_w,
            self.pad_h,
            self.pad_w,
        )?;
        Ok((out, out_h, out_w))
    }
}

/// GPU-resident UNet / VAE ResNet block on CUDA/HIP:
/// `GroupNorm+SiLU -> conv1 -> optional time_emb add -> GroupNorm+SiLU -> conv2 + skip residual`.
#[derive(Debug)]
pub struct CudaHipResnetBlock {
    pub norm1_weight: ComputeBuffer,
    pub norm1_bias: ComputeBuffer,
    pub norm1_groups: usize,
    pub conv1: CudaHipConv2d,
    pub time_emb_proj: Option<CudaHipQuantWeight>,
    pub time_emb_bias: Option<ComputeBuffer>,
    pub norm2_weight: ComputeBuffer,
    pub norm2_bias: ComputeBuffer,
    pub norm2_groups: usize,
    pub conv2: CudaHipConv2d,
    pub skip_conv: Option<CudaHipConv2d>,
    pub eps: f32,
}

impl CudaHipResnetBlock {
    /// Forward NCHW ResNet block `[n, in_c, h, w]` with optional `time_emb [n, temb_dim]`.
    pub fn forward_nchw(
        &self,
        dev: &ComputeDevice,
        x_nchw: &ComputeBuffer,
        time_emb: Option<&ComputeBuffer>,
        n: usize,
        h: usize,
        w: usize,
    ) -> Result<(ComputeBuffer, usize, usize), GpuError> {
        let hw = h
            .checked_mul(w)
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipResnetBlock h*w overflow".into()))?;
        let in_elems = n
            .checked_mul(self.conv1.in_c)
            .and_then(|v| v.checked_mul(hw))
            .ok_or_else(|| GpuError::InvalidArgument("CudaHipResnetBlock in_elems overflow".into()))?;

        // 1. GroupNorm + SiLU -> Conv1
        let h_in = dev.alloc(in_elems * 2)?;
        dev.group_norm_silu_bf16(
            x_nchw,
            Some(&self.norm1_weight),
            Some(&self.norm1_bias),
            &h_in,
            n,
            self.conv1.in_c,
            hw,
            self.norm1_groups,
            self.eps,
            true,
        )?;
        let (hidden, h_mid, w_mid) = self.conv1.forward_nchw(dev, &h_in, n, h, w)?;
        let hw_mid = h_mid * w_mid;
        let out_c = self.conv1.out_c;

        // 2. Optional time-embedding projection + channel-broadcast add onto NCHW [n, out_c, h_mid, w_mid]
        if let (Some(ref proj), Some(temb)) = (&self.time_emb_proj, time_emb) {
            let temb_act = dev.clone_buffer(temb)?;
            dev.silu_bf16(&temb_act, n * proj.in_features())?;
            let t_out = proj.forward(dev, &temb_act, n, self.time_emb_bias.as_ref(), None)?;

            let mid_elems = n * out_c * hw_mid;
            let hidden_nhwc = dev.alloc(mid_elems * 2)?;
            dev.nchw_nhwc_convert_bf16(&hidden, &hidden_nhwc, n, out_c, h_mid, w_mid, true)?;
            if n == 1 {
                dev.add_bias_rows_bf16(&hidden_nhwc, &t_out, hw_mid, out_c)?;
            } else {
                let sample_bytes = hw_mid * out_c * 2;
                let sample_nhwc = dev.alloc(sample_bytes)?;
                let t_row = dev.alloc(out_c * 2)?;
                for bi in 0..n {
                    dev.copy_d2d(&t_row, 0, &t_out, bi * out_c * 2, out_c * 2)?;
                    dev.copy_d2d(&sample_nhwc, 0, &hidden_nhwc, bi * sample_bytes, sample_bytes)?;
                    dev.add_bias_rows_bf16(&sample_nhwc, &t_row, hw_mid, out_c)?;
                    dev.copy_d2d(&hidden_nhwc, bi * sample_bytes, &sample_nhwc, 0, sample_bytes)?;
                }
            }
            dev.nchw_nhwc_convert_bf16(&hidden_nhwc, &hidden, n, out_c, h_mid, w_mid, false)?;
        }

        // 3. GroupNorm + SiLU (in-place) -> Conv2
        dev.group_norm_silu_bf16(
            &hidden,
            Some(&self.norm2_weight),
            Some(&self.norm2_bias),
            &hidden,
            n,
            self.conv2.in_c,
            hw_mid,
            self.norm2_groups,
            self.eps,
            true,
        )?;
        let (out, out_h, out_w) = self.conv2.forward_nchw(dev, &hidden, n, h_mid, w_mid)?;
        let total_out = n * self.conv2.out_c * out_h * out_w;

        // 4. Residual skip connection
        if let Some(ref skip) = self.skip_conv {
            let (res, sh, sw) = skip.forward_nchw(dev, x_nchw, n, h, w)?;
            if sh != out_h || sw != out_w {
                return Err(GpuError::InvalidArgument(format!(
                    "CudaHipResnetBlock skip spatial mismatch: skip=({sh}x{sw}), conv2=({out_h}x{out_w})"
                )));
            }
            dev.eadd_bf16(&out, &res, total_out)?;
        } else {
            if self.conv1.in_c != self.conv2.out_c || h != out_h || w != out_w {
                return Err(GpuError::InvalidArgument(format!(
                    "CudaHipResnetBlock identity residual shape mismatch: in=({},{}x{}), out=({},{}x{})",
                    self.conv1.in_c, h, w, self.conv2.out_c, out_h, out_w
                )));
            }
            dev.eadd_bf16(&out, x_nchw, total_out)?;
        }

        Ok((out, out_h, out_w))
    }
}

/// Optional spatio-temporal grid specification for FMM self-attention:
/// `(grid_t, grid_h, grid_w, text_len, text_at_end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaHipFmmGrid {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub text_len: usize,
    pub text_at_end: bool,
}

impl CudaHipFmmGrid {
    pub fn image_2d(grid_h: usize, grid_w: usize, text_len: usize, text_at_end: bool) -> Self {
        Self {
            grid_t: 1,
            grid_h,
            grid_w,
            text_len,
            text_at_end,
        }
    }
}

/// Infer a balanced 2D grid `(h, w)` factoring `seq` when no explicit [`CudaHipFmmGrid`] is provided.
fn infer_2d_grid(seq: usize) -> Option<(usize, usize)> {
    if seq < 16 {
        return None;
    }
    let root = (seq as f64).sqrt().floor() as usize;
    for h in (2..=root).rev() {
        if seq % h == 0 {
            let w = seq / h;
            if w >= 2 {
                return Some((h, w));
            }
        }
    }
    None
}

/// GPU-resident Multi-Head / Grouped-Query Self- or Cross-Attention on CUDA/HIP.
///
/// Supports quantized Q/K/V/O weights ([`CudaHipQuantWeight`]), optional QK RMSNorm,
/// optional 2D interleaved RoPE, native FlashAttention GQA, and [`ExoticAttnMode`]
/// MaxVol/ACA & Multi-Level FMM dispatch.
#[derive(Debug)]
pub struct CudaHipSelfAttention {
    pub q_proj: CudaHipQuantWeight,
    pub q_bias: Option<ComputeBuffer>,
    pub k_proj: CudaHipQuantWeight,
    pub k_bias: Option<ComputeBuffer>,
    pub v_proj: CudaHipQuantWeight,
    pub v_bias: Option<ComputeBuffer>,
    pub o_proj: CudaHipQuantWeight,
    pub o_bias: Option<ComputeBuffer>,
    pub q_norm: Option<ComputeBuffer>,
    pub k_norm: Option<ComputeBuffer>,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
}

impl CudaHipSelfAttention {
    /// Forward attention for `x_q [seq_q, in_q]` and `x_kv` (`None` => self-attention).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &ComputeDevice,
        x_q: &ComputeBuffer,
        x_kv: Option<&ComputeBuffer>,
        seq_q: usize,
        seq_kv: usize,
        rope_2d_cos_sin: Option<&ComputeBuffer>,
        mask_mode: AttentionMaskMode,
        causal_offset: usize,
        exotic_mode: ExoticAttnMode,
        fmm_grid: Option<CudaHipFmmGrid>,
    ) -> Result<ComputeBuffer, GpuError> {
        if seq_q == 0 {
            return dev.alloc(0);
        }
        let kv_in = x_kv.unwrap_or(x_q);
        let q_dim = self.n_q_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;

        let q_lh = dev.alloc(seq_q * q_dim * 2)?;
        let k_lh = dev.alloc(seq_kv * kv_dim * 2)?;
        let v_lh = dev.alloc(seq_kv * kv_dim * 2)?;

        self.q_proj
            .forward_into(dev, x_q, &q_lh, seq_q, self.q_bias.as_ref(), false)?;
        self.k_proj
            .forward_into(dev, kv_in, &k_lh, seq_kv, self.k_bias.as_ref(), false)?;
        self.v_proj
            .forward_into(dev, kv_in, &v_lh, seq_kv, self.v_bias.as_ref(), false)?;

        // Optional per-head QK RMSNorm (Flux / HiDream / Krea 2 / Wan)
        if let Some(ref qn) = self.q_norm {
            dev.rms_norm_bf16(
                &q_lh,
                Some(qn),
                &q_lh,
                seq_q * self.n_q_heads,
                self.head_dim,
                self.norm_eps,
            )?;
        }
        if let Some(ref kn) = self.k_norm {
            dev.rms_norm_bf16(
                &k_lh,
                Some(kn),
                &k_lh,
                seq_kv * self.n_kv_heads,
                self.head_dim,
                self.norm_eps,
            )?;
        }

        // Optional 2D/ND interleaved-pair RoPE in LH layout (`layout = 0`)
        if let Some(cs) = rope_2d_cos_sin {
            dev.rope_2d_pairs_bf16(&q_lh, cs, seq_q, self.n_q_heads, self.head_dim, 0)?;
            if seq_kv == seq_q {
                dev.rope_2d_pairs_bf16(&k_lh, cs, seq_kv, self.n_kv_heads, self.head_dim, 0)?;
            }
        }

        let ctx_lh = self.dispatch_attention_core(
            dev,
            &q_lh,
            &k_lh,
            &v_lh,
            seq_q,
            seq_kv,
            mask_mode,
            causal_offset,
            exotic_mode,
            fmm_grid,
        )?;

        self.o_proj
            .forward(dev, &ctx_lh, seq_q, self.o_bias.as_ref(), None)
    }

    /// Convenience self-attention forward (`x_kv = x`, `seq_kv = seq`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_self(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        seq: usize,
        rope_2d_cos_sin: Option<&ComputeBuffer>,
        mask_mode: AttentionMaskMode,
        causal_offset: usize,
        exotic_mode: ExoticAttnMode,
        fmm_grid: Option<CudaHipFmmGrid>,
    ) -> Result<ComputeBuffer, GpuError> {
        self.forward(
            dev,
            x,
            None,
            seq,
            seq,
            rope_2d_cos_sin,
            mask_mode,
            causal_offset,
            exotic_mode,
            fmm_grid,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_attention_core(
        &self,
        dev: &ComputeDevice,
        q_lh: &ComputeBuffer,
        k_lh: &ComputeBuffer,
        v_lh: &ComputeBuffer,
        seq_q: usize,
        seq_kv: usize,
        mask_mode: AttentionMaskMode,
        causal_offset: usize,
        exotic_mode: ExoticAttnMode,
        fmm_grid: Option<CudaHipFmmGrid>,
    ) -> Result<ComputeBuffer, GpuError> {
        if seq_q == seq_kv && mask_mode == AttentionMaskMode::None {
            match exotic_mode {
                ExoticAttnMode::MaxVolAca(cfg) => {
                    return maxvol_aca_attention_device(
                        dev,
                        q_lh,
                        k_lh,
                        v_lh,
                        seq_q,
                        self.n_q_heads,
                        self.n_kv_heads,
                        self.head_dim,
                        &cfg,
                    );
                }
                ExoticAttnMode::Fmm(base_cfg) => {
                    let fmm_cfg_opt = if let Some(g) = fmm_grid {
                        if g.grid_t * g.grid_h * g.grid_w + g.text_len == seq_q
                            && g.grid_t > 0
                            && g.grid_h > 0
                            && g.grid_w > 0
                        {
                            Some(FmmConfig {
                                grid_t: g.grid_t,
                                grid_h: g.grid_h,
                                grid_w: g.grid_w,
                                leaf_t: base_cfg.leaf_t.clamp(1, g.grid_t),
                                leaf_h: base_cfg.leaf_h.clamp(1, g.grid_h),
                                leaf_w: base_cfg.leaf_w.clamp(1, g.grid_w),
                                text_len: g.text_len,
                                text_at_end: g.text_at_end,
                            })
                        } else {
                            None
                        }
                    } else {
                        infer_2d_grid(seq_q).map(|(gh, gw)| FmmConfig {
                            grid_t: 1,
                            grid_h: gh,
                            grid_w: gw,
                            leaf_t: 1,
                            leaf_h: base_cfg.leaf_h.clamp(1, gh),
                            leaf_w: base_cfg.leaf_w.clamp(1, gw),
                            text_len: 0,
                            text_at_end: false,
                        })
                    };
                    if let Some(fmm_cfg) = fmm_cfg_opt {
                        let plan = FmmTreePlan::build(fmm_cfg);
                        return fmm_attention_device(
                            dev,
                            q_lh,
                            k_lh,
                            v_lh,
                            self.n_q_heads,
                            self.n_kv_heads,
                            self.head_dim,
                            &plan,
                        );
                    }
                }
                ExoticAttnMode::None => {}
            }
        }

        // Standard online-softmax GQA FlashAttention on CUDA/HIP
        let q_dim = self.n_q_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let q_hl = dev.alloc(seq_q * q_dim * 2)?;
        let k_hl = dev.alloc(seq_kv * kv_dim * 2)?;
        let v_hl = dev.alloc(seq_kv * kv_dim * 2)?;
        let o_hl = dev.alloc(seq_q * q_dim * 2)?;
        let o_lh = dev.alloc(seq_q * q_dim * 2)?;

        dev.permute_lh_to_hl_bf16(q_lh, &q_hl, seq_q, self.n_q_heads, self.head_dim)?;
        dev.permute_lh_to_hl_bf16(k_lh, &k_hl, seq_kv, self.n_kv_heads, self.head_dim)?;
        dev.permute_lh_to_hl_bf16(v_lh, &v_hl, seq_kv, self.n_kv_heads, self.head_dim)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        dev.flash_attention_gqa_bf16(
            &q_hl,
            &k_hl,
            &v_hl,
            &o_hl,
            seq_q,
            seq_kv,
            self.n_q_heads,
            self.n_kv_heads,
            self.head_dim,
            scale,
            mask_mode as u32,
            causal_offset,
        )?;
        dev.permute_hl_to_lh_bf16(&o_hl, &o_lh, seq_q, self.n_q_heads, self.head_dim)?;
        Ok(o_lh)
    }
}

/// Gated MLP variants for [`CudaHipDiTBlock`] (Flux, HiDream, Krea 2, Wan, SDXL).
#[derive(Debug)]
pub enum CudaHipDiTMlp {
    /// Separate SwiGLU projections (`silu(gate(x)) * up(x)` -> `down`).
    SwiGlu {
        gate_proj: CudaHipQuantWeight,
        gate_bias: Option<ComputeBuffer>,
        up_proj: CudaHipQuantWeight,
        up_bias: Option<ComputeBuffer>,
        down_proj: CudaHipQuantWeight,
        down_bias: Option<ComputeBuffer>,
    },
    /// Fused SwiGLU (`gate_up_proj -> [seq, 2*inter]` -> `swiglu_split_bf16` -> `down`).
    SwiGluFused {
        gate_up_proj: CudaHipQuantWeight,
        gate_up_bias: Option<ComputeBuffer>,
        down_proj: CudaHipQuantWeight,
        down_bias: Option<ComputeBuffer>,
        inter_dim: usize,
    },
    /// Fused GeGLU (`proj_in -> [seq, 2*inter]` -> `geglu_split_bf16` -> `proj_out`).
    GeGlu {
        proj_in: CudaHipQuantWeight,
        proj_in_bias: Option<ComputeBuffer>,
        proj_out: CudaHipQuantWeight,
        proj_out_bias: Option<ComputeBuffer>,
        inter_dim: usize,
    },
}

impl CudaHipDiTMlp {
    pub fn forward(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        rows: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            Self::SwiGlu {
                gate_proj,
                gate_bias,
                up_proj,
                up_bias,
                down_proj,
                down_bias,
            } => {
                let inter = gate_proj.out_features();
                let gate = gate_proj.forward(dev, x, rows, gate_bias.as_ref(), None)?;
                let up = up_proj.forward(dev, x, rows, up_bias.as_ref(), None)?;
                let hidden = dev.alloc(rows * inter * 2)?;
                dev.swiglu_bf16(&gate, &up, &hidden, rows * inter)?;
                down_proj.forward(dev, &hidden, rows, down_bias.as_ref(), None)
            }
            Self::SwiGluFused {
                gate_up_proj,
                gate_up_bias,
                down_proj,
                down_bias,
                inter_dim,
            } => {
                let gate_up = gate_up_proj.forward(dev, x, rows, gate_up_bias.as_ref(), None)?;
                let hidden = dev.alloc(rows * *inter_dim * 2)?;
                dev.swiglu_split_bf16(&gate_up, &hidden, rows, *inter_dim)?;
                down_proj.forward(dev, &hidden, rows, down_bias.as_ref(), None)
            }
            Self::GeGlu {
                proj_in,
                proj_in_bias,
                proj_out,
                proj_out_bias,
                inter_dim,
            } => {
                let x_gate = proj_in.forward(dev, x, rows, proj_in_bias.as_ref(), None)?;
                let hidden = dev.alloc(rows * *inter_dim * 2)?;
                dev.geglu_split_bf16(&x_gate, &hidden, rows, *inter_dim)?;
                proj_out.forward(dev, &hidden, rows, proj_out_bias.as_ref(), None)
            }
        }
    }
}

/// AdaLN-Zero modulation parameters for [`CudaHipDiTBlock`].
pub struct CudaHipAdaLnMod<'a> {
    pub shift_msa: Option<&'a ComputeBuffer>,
    pub scale_msa: Option<&'a ComputeBuffer>,
    pub gate_msa: &'a ComputeBuffer,
    pub shift_mlp: Option<&'a ComputeBuffer>,
    pub scale_mlp: Option<&'a ComputeBuffer>,
    pub gate_mlp: &'a ComputeBuffer,
    /// `true`: `[1, dim]` broadcast across all rows; `false`: per-token `[seq, dim]`.
    pub broadcast_row: bool,
}

/// GPU-resident DiT / MMDiT Transformer Block on CUDA/HIP (Flux, HiDream, Krea 2, Wan):
/// `Norm -> AdaLN modulate -> SelfAttention (w/ optional 2D RoPE & exotic attn) -> gated residual
///  -> Norm -> AdaLN modulate -> SwiGLU/GeGLU MLP -> gated residual`.
#[derive(Debug)]
pub struct CudaHipDiTBlock {
    pub norm1_weight: Option<ComputeBuffer>,
    pub norm1_bias: Option<ComputeBuffer>,
    pub attn: CudaHipSelfAttention,
    pub norm2_weight: Option<ComputeBuffer>,
    pub norm2_bias: Option<ComputeBuffer>,
    pub mlp: CudaHipDiTMlp,
    pub hidden_dim: usize,
    pub eps: f32,
    /// `true` => RMSNorm (Krea 2 / HiDream); `false` => LayerNorm (Flux / Wan / DiT).
    pub use_rms_norm: bool,
}

impl CudaHipDiTBlock {
    fn apply_norm(
        &self,
        dev: &ComputeDevice,
        x: &ComputeBuffer,
        weight: Option<&ComputeBuffer>,
        bias: Option<&ComputeBuffer>,
        out: &ComputeBuffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        if self.use_rms_norm {
            dev.rms_norm_bf16(x, weight, out, rows, self.hidden_dim, self.eps)
        } else {
            dev.layer_norm_bf16(x, weight, bias, out, rows, self.hidden_dim, self.eps)
        }
    }

    /// Forward DiT block in-place on `x [seq, hidden_dim]` (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &ComputeDevice,
        x: &mut ComputeBuffer,
        seq: usize,
        adaln: &CudaHipAdaLnMod<'_>,
        rope_2d_cos_sin: Option<&ComputeBuffer>,
        mask_mode: AttentionMaskMode,
        causal_offset: usize,
        exotic_mode: ExoticAttnMode,
        fmm_grid: Option<CudaHipFmmGrid>,
    ) -> Result<(), GpuError> {
        if seq == 0 {
            return Ok(());
        }
        let h = dev.alloc(seq * self.hidden_dim * 2)?;

        // 1. Pre-attention norm + AdaLN modulate + Self-Attention + gated residual add
        self.apply_norm(
            dev,
            x,
            self.norm1_weight.as_ref(),
            self.norm1_bias.as_ref(),
            &h,
            seq,
        )?;
        dev.modulate_rows_bf16(
            &h,
            adaln.shift_msa,
            adaln.scale_msa,
            &h,
            seq,
            self.hidden_dim,
            adaln.broadcast_row,
        )?;
        let attn_out = self.attn.forward_self(
            dev,
            &h,
            seq,
            rope_2d_cos_sin,
            mask_mode,
            causal_offset,
            exotic_mode,
            fmm_grid,
        )?;
        dev.gate_rows_add_bf16(
            x,
            &attn_out,
            adaln.gate_msa,
            seq,
            self.hidden_dim,
            adaln.broadcast_row,
        )?;

        // 2. Pre-MLP norm + AdaLN modulate + SwiGLU/GeGLU MLP + gated residual add
        self.apply_norm(
            dev,
            x,
            self.norm2_weight.as_ref(),
            self.norm2_bias.as_ref(),
            &h,
            seq,
        )?;
        dev.modulate_rows_bf16(
            &h,
            adaln.shift_mlp,
            adaln.scale_mlp,
            &h,
            seq,
            self.hidden_dim,
            adaln.broadcast_row,
        )?;
        let mlp_out = self.mlp.forward(dev, &h, seq)?;
        dev.gate_rows_add_bf16(
            x,
            &mlp_out,
            adaln.gate_mlp,
            seq,
            self.hidden_dim,
            adaln.broadcast_row,
        )?;
        Ok(())
    }
}

// ============================================================================
// Pure-CPU Unit Tests (Zero GPU Execution Required)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_hip_diffusion_backend_missing_driver_returns_clean_err() {
        let res = CudaHipDiffusionBackend::auto_detect(0);
        #[cfg(target_os = "macos")]
        assert!(
            matches!(res, Err(GpuError::LibraryNotFound(_))),
            "expected Err(GpuError::LibraryNotFound(_)) on macOS, got {:?}",
            res.err()
        );
        #[cfg(not(target_os = "macos"))]
        if let Err(e) = res {
            assert!(
                matches!(e, GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }),
                "unexpected backend error: {e:?}"
            );
        }

        #[cfg(feature = "cuda")]
        {
            let cuda_res = CudaHipDiffusionBackend::new_cuda(0);
            #[cfg(target_os = "macos")]
            assert!(matches!(cuda_res, Err(GpuError::LibraryNotFound(_))));
            #[cfg(not(target_os = "macos"))]
            if let Err(e) = cuda_res {
                assert!(matches!(
                    e,
                    GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }
                ));
            }
        }

        #[cfg(feature = "hip")]
        {
            let hip_res = CudaHipDiffusionBackend::new_hip(0);
            #[cfg(target_os = "macos")]
            assert!(matches!(hip_res, Err(GpuError::LibraryNotFound(_))));
            #[cfg(not(target_os = "macos"))]
            if let Err(e) = hip_res {
                assert!(matches!(
                    e,
                    GpuError::LibraryNotFound(_) | GpuError::DriverError { .. }
                ));
            }
        }
    }

    #[test]
    fn test_infer_2d_grid_helper() {
        assert_eq!(infer_2d_grid(256), Some((16, 16)));
        assert_eq!(infer_2d_grid(4096), Some((64, 64)));
        assert_eq!(infer_2d_grid(24), Some((4, 6)));
        assert_eq!(infer_2d_grid(17), None);
        assert_eq!(infer_2d_grid(8), None);
    }
}
