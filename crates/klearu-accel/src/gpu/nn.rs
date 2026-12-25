//! Core Neural Network, LLM, Diffusion & Vision CUDA/HIP kernel suite (29 kernels)
//! plus the unified enum-dispatched [`ComputeDevice`] / [`ComputeBuffer`] GPU runtime.
//!
//! All 29 NN kernels share an exact 1-to-1 C ABI across NVIDIA CUDA (`nn_kernels.cu`)
//! and AMD ROCm HIP (`nn_kernels.hip`, supporting both CDNA Wave64 and RDNA Wave32).
//! Combined with the 27 exotic/quantized kernels in [`crate::gpu::cuda`] and
//! [`crate::gpu::hip`], [`ComputeDevice`] exposes all 56 GPU kernels through one
//! backend-agnostic API so downstream crates (`klearu-llm`, `klearu-image`,
//! `klearu-diffusion`, `klearu-vision`) write a single unified GPU forward pass.

use crate::gpu::{GpuError, CUDA_COMMON_CUH, HIP_COMMON_HPP};

#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::gpu::checked_u32;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use crate::gpu::GpuBackendKind;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use crate::ldr::LdrOperator;
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use crate::leech::LeechBits;

#[cfg(feature = "cuda")]
use crate::gpu::cuda::{CuFunction, CudaBuffer, CudaContext, CudaExoticKernels, CudaModule};
#[cfg(feature = "cuda")]
use crate::gpu::deepseek_v41::CudaDeepseekV41Kernels;

#[cfg(feature = "hip")]
use crate::gpu::deepseek_v41::HipDeepseekV41Kernels;
#[cfg(feature = "hip")]
use crate::gpu::hip::{HipBuffer, HipContext, HipExoticKernels, HipFunction, HipModuleHandle};

#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::gpu::metal::{MetalBuffer, MetalComputeDevice};

#[cfg(any(feature = "cuda", feature = "hip"))]
use std::ffi::c_void;
#[cfg(feature = "hip")]
use std::ptr;
#[cfg(any(feature = "cuda", feature = "hip"))]
use std::sync::Arc;

// ============================================================================
// Embedded CUDA & HIP Core NN Kernel Sources + Canonical 29-Kernel Manifest
// ============================================================================

/// Embedded 29 core NN/Transformer/FlashAttention/CNN CUDA kernels (`nn_kernels.cu`).
pub const CUDA_NN_KERNELS_CU: &str = include_str!("../../kernels/cuda/nn_kernels.cu");

/// Embedded 29 core NN/Transformer/FlashAttention/CNN AMD HIP kernels (`nn_kernels.hip`).
pub const HIP_NN_KERNELS_HIP: &str = include_str!("../../kernels/hip/nn_kernels.hip");

/// Canonical ordered list of all 29 core NN `extern "C" __global__` GPU kernels
/// shared identically across NVIDIA CUDA and AMD HIP.
pub const NN_KERNEL_NAMES: [&str; 29] = [
    "rms_norm_bf16",
    "rms_norm_wf32_bf16",
    "layer_norm_bf16",
    "group_norm_silu_bf16",
    "silu_bf16",
    "gelu_bf16",
    "quick_gelu_bf16",
    "swiglu_bf16",
    "swiglu_split_bf16",
    "geglu_split_bf16",
    "sigmoid_gate_bf16",
    "rope_1d_bf16",
    "rope_2d_pairs_bf16",
    "flash_attention_gqa_bf16",
    "softmax_rows_scaled_bf16",
    "modulate_rows_bf16",
    "gate_rows_add_bf16",
    "permute_lh_to_hl_bf16",
    "permute_hl_to_lh_bf16",
    "split_3_bf16",
    "add_bias_rows_bf16",
    "eadd_bf16",
    "emul_bf16",
    "embedding_lookup_bf16",
    "kv_cache_append_bf16",
    "im2col_nhwc_bf16",
    "nearest_upsample_2x_bf16",
    "nchw_nhwc_convert_bf16",
    "cat_channels_nchw_bf16",
];

/// Build the single-translation-unit NVRTC CUDA source for all 29 core NN kernels
/// by inlining [`CUDA_COMMON_CUH`] ahead of [`CUDA_NN_KERNELS_CU`] with
/// `KLEARU_EXOTIC_INLINE_COMMON` defined.
pub fn cuda_nn_full_source() -> String {
    let mut src = String::with_capacity(40 + CUDA_COMMON_CUH.len() + CUDA_NN_KERNELS_CU.len());
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(CUDA_COMMON_CUH);
    src.push('\n');
    src.push_str(CUDA_NN_KERNELS_CU);
    src
}

/// Build the single-translation-unit HIPRTC HIP source for all 29 core NN kernels
/// by inlining [`HIP_COMMON_HPP`] ahead of [`HIP_NN_KERNELS_HIP`] with
/// `KLEARU_EXOTIC_INLINE_COMMON` defined.
pub fn hip_nn_full_source() -> String {
    let mut src = String::with_capacity(40 + HIP_COMMON_HPP.len() + HIP_NN_KERNELS_HIP.len());
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(HIP_COMMON_HPP);
    src.push('\n');
    src.push_str(HIP_NN_KERNELS_HIP);
    src
}

/// Masking mode for `flash_attention_gqa_bf16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum AttentionMaskMode {
    /// Full bidirectional attention over `0..L_kv`.
    None = 0,
    /// Causal attention (`k <= causal_offset + q`).
    Causal = 1,
    /// Hybrid prefix-causal attention (`prefix_len = causal_offset`:
    /// queries `< prefix_len` are causal `k <= q`; queries `>= prefix_len`
    /// attend bidirectionally to all `0..L_kv`).
    HybridPrefixCausal = 2,
}

impl From<AttentionMaskMode> for u32 {
    #[inline]
    fn from(mode: AttentionMaskMode) -> Self {
        mode as u32
    }
}

/// Compute `(out_h, out_w)` for a 2D convolution with given input size, kernel size,
/// stride, and symmetric padding.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_output_hw(
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> Result<(usize, usize), GpuError> {
    if kh == 0 || kw == 0 || stride_h == 0 || stride_w == 0 {
        return Err(GpuError::InvalidArgument(format!(
            "conv2d kernel ({kh}x{kw}) and stride ({stride_h}x{stride_w}) must be >= 1"
        )));
    }
    let hp = h
        .checked_add(pad_h.saturating_mul(2))
        .ok_or_else(|| GpuError::InvalidArgument("conv2d padded height overflow".into()))?;
    let wp = w
        .checked_add(pad_w.saturating_mul(2))
        .ok_or_else(|| GpuError::InvalidArgument("conv2d padded width overflow".into()))?;
    if hp < kh || wp < kw {
        return Err(GpuError::InvalidArgument(format!(
            "conv2d padded input ({hp}x{wp}) smaller than kernel ({kh}x{kw})"
        )));
    }
    Ok(((hp - kh) / stride_h + 1, (wp - kw) / stride_w + 1))
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
#[inline]
fn checked_mul_usize(a: usize, b: usize, label: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .ok_or_else(|| GpuError::InvalidArgument(format!("{label} overflow ({a} * {b})")))
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[inline]
fn grid_x_256(total: usize) -> Result<u32, GpuError> {
    checked_u32(total.div_ceil(256), "grid_x")
}

// ============================================================================
// CudaNnKernels (All 29 NVRTC-Compiled Core NN Kernels)
// ============================================================================

/// NVRTC-compiled suite of all 29 core NN/Transformer/FlashAttention/CNN CUDA kernels.
#[cfg(feature = "cuda")]
pub struct CudaNnKernels {
    module: CudaModule,
    rms_norm_bf16_fn: CuFunction,
    rms_norm_wf32_bf16_fn: CuFunction,
    layer_norm_bf16_fn: CuFunction,
    group_norm_silu_bf16_fn: CuFunction,
    silu_bf16_fn: CuFunction,
    gelu_bf16_fn: CuFunction,
    quick_gelu_bf16_fn: CuFunction,
    swiglu_bf16_fn: CuFunction,
    swiglu_split_bf16_fn: CuFunction,
    geglu_split_bf16_fn: CuFunction,
    sigmoid_gate_bf16_fn: CuFunction,
    rope_1d_bf16_fn: CuFunction,
    rope_2d_pairs_bf16_fn: CuFunction,
    flash_attention_gqa_bf16_fn: CuFunction,
    softmax_rows_scaled_bf16_fn: CuFunction,
    modulate_rows_bf16_fn: CuFunction,
    gate_rows_add_bf16_fn: CuFunction,
    permute_lh_to_hl_bf16_fn: CuFunction,
    permute_hl_to_lh_bf16_fn: CuFunction,
    split_3_bf16_fn: CuFunction,
    add_bias_rows_bf16_fn: CuFunction,
    eadd_bf16_fn: CuFunction,
    emul_bf16_fn: CuFunction,
    embedding_lookup_bf16_fn: CuFunction,
    kv_cache_append_bf16_fn: CuFunction,
    im2col_nhwc_bf16_fn: CuFunction,
    nearest_upsample_2x_bf16_fn: CuFunction,
    nchw_nhwc_convert_bf16_fn: CuFunction,
    cat_channels_nchw_bf16_fn: CuFunction,
}

#[cfg(feature = "cuda")]
unsafe impl Send for CudaNnKernels {}

#[cfg(feature = "cuda")]
unsafe impl Sync for CudaNnKernels {}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for CudaNnKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaNnKernels")
            .field("ctx", self.module.ctx())
            .field("kernel_count", &NN_KERNEL_NAMES.len())
            .finish()
    }
}

#[cfg(feature = "cuda")]
impl CudaNnKernels {
    /// JIT-compile all 29 core NN CUDA kernels via NVRTC and resolve every handle.
    pub fn compile(ctx: Arc<CudaContext>) -> Result<Self, GpuError> {
        let full_src = cuda_nn_full_source();
        let module = CudaModule::compile_nvrtc(ctx, &full_src, "nn_kernels.cu")?;
        Ok(Self {
            rms_norm_bf16_fn: module.get_function("rms_norm_bf16")?,
            rms_norm_wf32_bf16_fn: module.get_function("rms_norm_wf32_bf16")?,
            layer_norm_bf16_fn: module.get_function("layer_norm_bf16")?,
            group_norm_silu_bf16_fn: module.get_function("group_norm_silu_bf16")?,
            silu_bf16_fn: module.get_function("silu_bf16")?,
            gelu_bf16_fn: module.get_function("gelu_bf16")?,
            quick_gelu_bf16_fn: module.get_function("quick_gelu_bf16")?,
            swiglu_bf16_fn: module.get_function("swiglu_bf16")?,
            swiglu_split_bf16_fn: module.get_function("swiglu_split_bf16")?,
            geglu_split_bf16_fn: module.get_function("geglu_split_bf16")?,
            sigmoid_gate_bf16_fn: module.get_function("sigmoid_gate_bf16")?,
            rope_1d_bf16_fn: module.get_function("rope_1d_bf16")?,
            rope_2d_pairs_bf16_fn: module.get_function("rope_2d_pairs_bf16")?,
            flash_attention_gqa_bf16_fn: module.get_function("flash_attention_gqa_bf16")?,
            softmax_rows_scaled_bf16_fn: module.get_function("softmax_rows_scaled_bf16")?,
            modulate_rows_bf16_fn: module.get_function("modulate_rows_bf16")?,
            gate_rows_add_bf16_fn: module.get_function("gate_rows_add_bf16")?,
            permute_lh_to_hl_bf16_fn: module.get_function("permute_lh_to_hl_bf16")?,
            permute_hl_to_lh_bf16_fn: module.get_function("permute_hl_to_lh_bf16")?,
            split_3_bf16_fn: module.get_function("split_3_bf16")?,
            add_bias_rows_bf16_fn: module.get_function("add_bias_rows_bf16")?,
            eadd_bf16_fn: module.get_function("eadd_bf16")?,
            emul_bf16_fn: module.get_function("emul_bf16")?,
            embedding_lookup_bf16_fn: module.get_function("embedding_lookup_bf16")?,
            kv_cache_append_bf16_fn: module.get_function("kv_cache_append_bf16")?,
            im2col_nhwc_bf16_fn: module.get_function("im2col_nhwc_bf16")?,
            nearest_upsample_2x_bf16_fn: module.get_function("nearest_upsample_2x_bf16")?,
            nchw_nhwc_convert_bf16_fn: module.get_function("nchw_nhwc_convert_bf16")?,
            cat_channels_nchw_bf16_fn: module.get_function("cat_channels_nchw_bf16")?,
            module,
        })
    }

    /// Borrow the owning [`CudaContext`].
    #[inline]
    pub fn ctx(&self) -> &Arc<CudaContext> {
        self.module.ctx()
    }

    /// 1. RMSNorm BF16 (`x == out` in-place allowed; `weight: None` for unit RMSNorm).
    pub fn rms_norm_bf16(
        &self,
        x: &CudaBuffer,
        weight: Option<&CudaBuffer>,
        out: &CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut w_p = weight.map_or(0u64, CudaBuffer::ptr);
        let mut out_p = out.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut eps_v = eps;
        let tpg = dim.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rms_norm_bf16_fn, (rows_u, 1, 1), (tpg, 1, 1), &mut params) }
    }

    /// 2. RMSNorm BF16 with FP32 weight (`x == out` in-place allowed; `weight_f32: None` for unit RMSNorm).
    pub fn rms_norm_wf32_bf16(
        &self,
        x: &CudaBuffer,
        weight_f32: Option<&CudaBuffer>,
        out: &CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut w_p = weight_f32.map_or(0u64, CudaBuffer::ptr);
        let mut out_p = out.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut eps_v = eps;
        let tpg = dim.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.rms_norm_wf32_bf16_fn, (rows_u, 1, 1), (tpg, 1, 1), &mut params)
        }
    }

    /// 3. LayerNorm BF16 with optional weight/bias (`x == out` in-place allowed).
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_bf16(
        &self,
        x: &CudaBuffer,
        weight: Option<&CudaBuffer>,
        bias: Option<&CudaBuffer>,
        out: &CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut w_p = weight.map_or(0u64, CudaBuffer::ptr);
        let mut b_p = bias.map_or(0u64, CudaBuffer::ptr);
        let mut out_p = out.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut eps_v = eps;
        let mut flags: u32 = (weight.is_some() as u32) | ((bias.is_some() as u32) << 1);
        let tpg = if dim <= 2048 {
            256u32
        } else {
            dim.next_power_of_two().clamp(32, 256) as u32
        };
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.layer_norm_bf16_fn, (rows_u, 1, 1), (tpg, 1, 1), &mut params)
        }
    }

    /// 4. Fused GroupNorm [+ SiLU] BF16 in NCHW `[N, C, HW]` layout (`x == out` allowed).
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_silu_bf16(
        &self,
        x: &CudaBuffer,
        weight: Option<&CudaBuffer>,
        bias: Option<&CudaBuffer>,
        out: &CudaBuffer,
        n: usize,
        c: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        apply_silu: bool,
    ) -> Result<(), GpuError> {
        if n == 0 || c == 0 || hw == 0 {
            return Ok(());
        }
        if num_groups == 0 || c % num_groups != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "group_norm_silu_bf16: c ({c}) must be divisible by num_groups ({num_groups})"
            )));
        }
        let total_groups = checked_mul_usize(n, num_groups, "total_groups")?;
        let gx = checked_u32(total_groups, "total_groups")?;
        let mut x_p = x.ptr();
        let mut w_p = weight.map_or(0u64, CudaBuffer::ptr);
        let mut b_p = bias.map_or(0u64, CudaBuffer::ptr);
        let mut out_p = out.ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut c_u = checked_u32(c, "C")?;
        let mut hw_u = checked_u32(hw, "HW")?;
        let mut ng_u = checked_u32(num_groups, "num_groups")?;
        let mut eps_v = eps;
        let mut silu_u: u32 = apply_silu as u32;
        let group_size = (c / num_groups) * hw;
        let tpg = group_size.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
            &mut hw_u as *mut u32 as *mut c_void,
            &mut ng_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
            &mut silu_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.group_norm_silu_bf16_fn, (gx, 1, 1), (tpg, 1, 1), &mut params)
        }
    }

    /// 5. In-place SiLU BF16.
    pub fn silu_bf16(&self, x: &CudaBuffer, total: usize) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.silu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 6. In-place tanh-approximation GELU BF16.
    pub fn gelu_bf16(&self, x: &CudaBuffer, total: usize) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.gelu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 7. In-place QuickGELU BF16 (`x * sigmoid(1.702 * x)`).
    pub fn quick_gelu_bf16(&self, x: &CudaBuffer, total: usize) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.quick_gelu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 8. Fused SwiGLU BF16: `out = silu(gate) * up`.
    pub fn swiglu_bf16(
        &self,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        out: &CudaBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut g_p = gate.ptr();
        let mut u_p = up.ptr();
        let mut o_p = out.ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut g_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.swiglu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 9. Split SwiGLU BF16: `gate_up[rows, 2*inter] -> out[rows, inter]`.
    pub fn swiglu_split_bf16(
        &self,
        gate_up: &CudaBuffer,
        out: &CudaBuffer,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, inter, "swiglu_split_bf16")?;
        let mut in_p = gate_up.ptr();
        let mut out_p = out.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut inter_u = checked_u32(inter, "inter")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut in_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.swiglu_split_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 10. Split GeGLU BF16: `x_gate[rows, 2*inter] -> out[rows, inter] = x * gelu(gate)`.
    pub fn geglu_split_bf16(
        &self,
        x_gate: &CudaBuffer,
        out: &CudaBuffer,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, inter, "geglu_split_bf16")?;
        let mut in_p = x_gate.ptr();
        let mut out_p = out.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut inter_u = checked_u32(inter, "inter")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut in_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.geglu_split_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 11. Sigmoid gate BF16: `out = x * sigmoid(gate)`.
    pub fn sigmoid_gate_bf16(
        &self,
        x: &CudaBuffer,
        gate: &CudaBuffer,
        out: &CudaBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut g_p = gate.ptr();
        let mut o_p = out.ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.sigmoid_gate_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 12. 1D RoPE BF16 (`interleaved`: bit0=0 NeoX / 1 interleaved pairs, bit1=0 LH / 1 HL).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_bf16(
        &self,
        x: &CudaBuffer,
        cos_tab: &CudaBuffer,
        sin_tab: &CudaBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        interleaved: u32,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 2 != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "rope_1d_bf16 requires even head_dim, got {head_dim}"
            )));
        }
        let pairs = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "rope_1d seq*heads")?,
            head_dim / 2,
            "rope_1d pairs",
        )?;
        let mut x_p = x.ptr();
        let mut c_p = cos_tab.ptr();
        let mut s_p = sin_tab.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut off_u = checked_u32(pos_offset, "pos_offset")?;
        let mut inter_u = interleaved;
        let gx = grid_x_256(pairs)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut c_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rope_1d_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 13. 2D/ND interleaved-pair RoPE BF16 (`cos_sin: [seq, head_dim]` packed `(cos, sin)`,
    /// `layout`: `0=LH`, `1=HL`).
    pub fn rope_2d_pairs_bf16(
        &self,
        x: &CudaBuffer,
        cos_sin: &CudaBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        layout: u32,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 2 != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "rope_2d_pairs_bf16 requires even head_dim, got {head_dim}"
            )));
        }
        let pairs = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "rope_2d seq*heads")?,
            head_dim / 2,
            "rope_2d pairs",
        )?;
        let mut x_p = x.ptr();
        let mut cs_p = cos_sin.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut lay_u = layout;
        let gx = grid_x_256(pairs)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut cs_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut lay_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.rope_2d_pairs_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 14. General online-softmax GQA FlashAttention BF16 (`head_dim <= 256`, HL layout).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa_bf16(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        o: &CudaBuffer,
        l_q: usize,
        l_kv: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mask_mode: u32,
        causal_offset: usize,
    ) -> Result<(), GpuError> {
        if l_q == 0 || n_q_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim > 256 {
            return Err(GpuError::InvalidArgument(format!(
                "flash_attention_gqa_bf16: head_dim ({head_dim}) exceeds max 256"
            )));
        }
        if n_kv_heads == 0 || n_q_heads % n_kv_heads != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "flash_attention_gqa_bf16: n_q_heads ({n_q_heads}) must be a multiple of n_kv_heads ({n_kv_heads})"
            )));
        }
        if mask_mode > 2 {
            return Err(GpuError::InvalidArgument(format!(
                "flash_attention_gqa_bf16: invalid mask_mode {mask_mode} (expected 0..=2)"
            )));
        }
        let mut q_p = q.ptr();
        let mut k_p = k.ptr();
        let mut v_p = v.ptr();
        let mut o_p = o.ptr();
        let mut lq_u = checked_u32(l_q, "L_q")?;
        let mut lkv_u = checked_u32(l_kv, "L_kv")?;
        let mut nqh_u = checked_u32(n_q_heads, "n_q_heads")?;
        let mut nkvh_u = checked_u32(n_kv_heads, "n_kv_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut scale_v = scale;
        let mut mask_u = mask_mode;
        let mut off_u = checked_u32(causal_offset, "causal_offset")?;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut k_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut lq_u as *mut u32 as *mut c_void,
            &mut lkv_u as *mut u32 as *mut c_void,
            &mut nqh_u as *mut u32 as *mut c_void,
            &mut nkvh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut scale_v as *mut f32 as *mut c_void,
            &mut mask_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.flash_attention_gqa_bf16_fn,
                (lq_u, nqh_u, 1),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// 15. Scaled in-place row-wise softmax BF16.
    pub fn softmax_rows_scaled_bf16(
        &self,
        x: &CudaBuffer,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut x_p = x.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut cols_u = checked_u32(cols, "cols")?;
        let mut scale_v = scale;
        let tpg = cols.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut cols_u as *mut u32 as *mut c_void,
            &mut scale_v as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.softmax_rows_scaled_bf16_fn,
                (rows_u, 1, 1),
                (tpg, 1, 1),
                &mut params,
            )
        }
    }

    /// 16. AdaLN modulate rows BF16: `out = x * (1 + scale) + shift`.
    #[allow(clippy::too_many_arguments)]
    pub fn modulate_rows_bf16(
        &self,
        x: &CudaBuffer,
        shift: Option<&CudaBuffer>,
        scale: Option<&CudaBuffer>,
        out: &CudaBuffer,
        rows: usize,
        dim: usize,
        broadcast_row: bool,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, dim, "modulate_rows_bf16")?;
        let mut x_p = x.ptr();
        let mut sh_p = shift.map_or(0u64, CudaBuffer::ptr);
        let mut sc_p = scale.map_or(0u64, CudaBuffer::ptr);
        let mut out_p = out.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut bc_u: u32 = broadcast_row as u32;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut sh_p as *mut u64 as *mut c_void,
            &mut sc_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.modulate_rows_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 17. Gated residual add rows BF16: `residual += x * gate`.
    pub fn gate_rows_add_bf16(
        &self,
        residual: &CudaBuffer,
        x: &CudaBuffer,
        gate: &CudaBuffer,
        rows: usize,
        dim: usize,
        broadcast_row: bool,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, dim, "gate_rows_add_bf16")?;
        let mut r_p = residual.ptr();
        let mut x_p = x.ptr();
        let mut g_p = gate.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut bc_u: u32 = broadcast_row as u32;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut r_p as *mut u64 as *mut c_void,
            &mut x_p as *mut u64 as *mut c_void,
            &mut g_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.gate_rows_add_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 18. Permute LH `[seq, n_heads, head_dim]` -> HL `[n_heads, seq, head_dim]`.
    pub fn permute_lh_to_hl_bf16(
        &self,
        src: &CudaBuffer,
        dst: &CudaBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "permute seq*heads")?,
            head_dim,
            "permute total",
        )?;
        let mut s_p = src.ptr();
        let mut d_p = dst.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.permute_lh_to_hl_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 19. Permute HL `[n_heads, seq, head_dim]` -> LH `[seq, n_heads, head_dim]`.
    pub fn permute_hl_to_lh_bf16(
        &self,
        src: &CudaBuffer,
        dst: &CudaBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "permute seq*heads")?,
            head_dim,
            "permute total",
        )?;
        let mut s_p = src.ptr();
        let mut d_p = dst.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.permute_hl_to_lh_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 20. Fused 3-way column split: `src[rows, da+db+dc]` -> `a`, `b`, `c`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_3_bf16(
        &self,
        src: &CudaBuffer,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &CudaBuffer,
        rows: usize,
        da: usize,
        db: usize,
        dc: usize,
    ) -> Result<(), GpuError> {
        let stride = da
            .checked_add(db)
            .and_then(|v| v.checked_add(dc))
            .ok_or_else(|| GpuError::InvalidArgument("split_3_bf16 column sum overflow".into()))?;
        if rows == 0 || stride == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, stride, "split_3_bf16 total")?;
        let mut s_p = src.ptr();
        let mut a_p = a.ptr();
        let mut b_p = b.ptr();
        let mut c_p = c.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut da_u = checked_u32(da, "da")?;
        let mut db_u = checked_u32(db, "db")?;
        let mut dc_u = checked_u32(dc, "dc")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut c_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut da_u as *mut u32 as *mut c_void,
            &mut db_u as *mut u32 as *mut c_void,
            &mut dc_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.split_3_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 21. Add per-column bias to every row: `x[r, c] += bias[c]`.
    pub fn add_bias_rows_bf16(
        &self,
        x: &CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, dim, "add_bias_rows_bf16")?;
        let mut x_p = x.ptr();
        let mut b_p = bias.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.add_bias_rows_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 22. In-place elementwise add: `dst[i] += src[i]`.
    pub fn eadd_bf16(
        &self,
        dst: &CudaBuffer,
        src: &CudaBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut d_p = dst.ptr();
        let mut s_p = src.ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut d_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.eadd_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 23. Elementwise multiply: `out[i] = a[i] * b[i]`.
    pub fn emul_bf16(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &CudaBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut a_p = a.ptr();
        let mut b_p = b.ptr();
        let mut o_p = out.ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.emul_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 24. Token embedding lookup: `out[t, d] = table[token_ids[t], d]`.
    pub fn embedding_lookup_bf16(
        &self,
        table: &CudaBuffer,
        token_ids: &CudaBuffer,
        out: &CudaBuffer,
        seq: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(seq, dim, "embedding_lookup_bf16")?;
        let mut tab_p = table.ptr();
        let mut ids_p = token_ids.ptr();
        let mut out_p = out.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut tab_p as *mut u64 as *mut c_void,
            &mut ids_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.embedding_lookup_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 25. Zero-sync KV-cache append in HL layout.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_bf16(
        &self,
        src_hl: &CudaBuffer,
        cache_hl: &CudaBuffer,
        n_kv_heads: usize,
        src_len: usize,
        cache_max_seq: usize,
        cache_offset: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if n_kv_heads == 0 || src_len == 0 || head_dim == 0 {
            return Ok(());
        }
        if cache_offset.saturating_add(src_len) > cache_max_seq {
            return Err(GpuError::InvalidArgument(format!(
                "kv_cache_append_bf16: offset({cache_offset}) + src_len({src_len}) > cache_max_seq({cache_max_seq})"
            )));
        }
        let total = checked_mul_usize(
            checked_mul_usize(n_kv_heads, src_len, "kv_cache heads*len")?,
            head_dim,
            "kv_cache total",
        )?;
        let mut s_p = src_hl.ptr();
        let mut c_p = cache_hl.ptr();
        let mut nh_u = checked_u32(n_kv_heads, "n_kv_heads")?;
        let mut sl_u = checked_u32(src_len, "src_len")?;
        let mut ms_u = checked_u32(cache_max_seq, "cache_max_seq")?;
        let mut off_u = checked_u32(cache_offset, "cache_offset")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut c_p as *mut u64 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut sl_u as *mut u32 as *mut c_void,
            &mut ms_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.kv_cache_append_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 26. NHWC im2col BF16 (`col: [N*out_h*out_w, C_in*kH*kW]` in `(ci, ky, kx)` order).
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_nhwc_bf16(
        &self,
        x_nhwc: &CudaBuffer,
        col: &CudaBuffer,
        n: usize,
        h: usize,
        w: usize,
        c_in: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        out_h: usize,
        out_w: usize,
    ) -> Result<(), GpuError> {
        if n == 0 || c_in == 0 || kh == 0 || kw == 0 || out_h == 0 || out_w == 0 {
            return Ok(());
        }
        let k_col = checked_mul_usize(
            checked_mul_usize(c_in, kh, "im2col c_in*kh")?,
            kw,
            "im2col k_col",
        )?;
        let m_rows = checked_mul_usize(
            checked_mul_usize(n, out_h, "im2col n*out_h")?,
            out_w,
            "im2col m_rows",
        )?;
        let total = checked_mul_usize(m_rows, k_col, "im2col total")?;
        let mut x_p = x_nhwc.ptr();
        let mut col_p = col.ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut h_u = checked_u32(h, "H")?;
        let mut w_u = checked_u32(w, "W")?;
        let mut cin_u = checked_u32(c_in, "C_in")?;
        let mut kh_u = checked_u32(kh, "kH")?;
        let mut kw_u = checked_u32(kw, "kW")?;
        let mut sh_u = checked_u32(stride_h, "stride_h")?;
        let mut sw_u = checked_u32(stride_w, "stride_w")?;
        let mut ph_u = checked_u32(pad_h, "pad_h")?;
        let mut pw_u = checked_u32(pad_w, "pad_w")?;
        let mut oh_u = checked_u32(out_h, "out_h")?;
        let mut ow_u = checked_u32(out_w, "out_w")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut col_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut w_u as *mut u32 as *mut c_void,
            &mut cin_u as *mut u32 as *mut c_void,
            &mut kh_u as *mut u32 as *mut c_void,
            &mut kw_u as *mut u32 as *mut c_void,
            &mut sh_u as *mut u32 as *mut c_void,
            &mut sw_u as *mut u32 as *mut c_void,
            &mut ph_u as *mut u32 as *mut c_void,
            &mut pw_u as *mut u32 as *mut c_void,
            &mut oh_u as *mut u32 as *mut c_void,
            &mut ow_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.im2col_nhwc_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 27. Nearest-neighbor 2x upsample in NCHW `[N, C, H, W] -> [N, C, 2H, 2W]`.
    pub fn nearest_upsample_2x_bf16(
        &self,
        src: &CudaBuffer,
        dst: &CudaBuffer,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(), GpuError> {
        if n == 0 || c == 0 || h == 0 || w == 0 {
            return Ok(());
        }
        let total_in = checked_mul_usize(
            checked_mul_usize(n, c, "upsample n*c")?,
            checked_mul_usize(h, w, "upsample h*w")?,
            "upsample total",
        )?;
        let mut s_p = src.ptr();
        let mut d_p = dst.ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut c_u = checked_u32(c, "C")?;
        let mut h_u = checked_u32(h, "H")?;
        let mut w_u = checked_u32(w, "W")?;
        let gx = grid_x_256(total_in)?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut w_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.nearest_upsample_2x_bf16_fn,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// 28. NCHW <-> NHWC conversion BF16 (`to_nhwc = true`: NCHW->NHWC, `false`: NHWC->NCHW).
    #[allow(clippy::too_many_arguments)]
    pub fn nchw_nhwc_convert_bf16(
        &self,
        src: &CudaBuffer,
        dst: &CudaBuffer,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
        to_nhwc: bool,
    ) -> Result<(), GpuError> {
        if n == 0 || c == 0 || h == 0 || w == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(n, c, "nchw_nhwc n*c")?,
            checked_mul_usize(h, w, "nchw_nhwc h*w")?,
            "nchw_nhwc total",
        )?;
        let mut s_p = src.ptr();
        let mut d_p = dst.ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut c_u = checked_u32(c, "C")?;
        let mut h_u = checked_u32(h, "H")?;
        let mut w_u = checked_u32(w, "W")?;
        let mut dir_u: u32 = to_nhwc as u32;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut w_u as *mut u32 as *mut c_void,
            &mut dir_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.nchw_nhwc_convert_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 29. NCHW channel concatenation: `a[N, C_a, HW] | b[N, C_b, HW] -> out[N, C_a+C_b, HW]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cat_channels_nchw_bf16(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &CudaBuffer,
        n: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
    ) -> Result<(), GpuError> {
        let c_tot = c_a
            .checked_add(c_b)
            .ok_or_else(|| GpuError::InvalidArgument("cat_channels_nchw_bf16 channel sum overflow".into()))?;
        if n == 0 || c_tot == 0 || hw == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(n, c_tot, "cat_channels n*c")?,
            hw,
            "cat_channels total",
        )?;
        let mut a_p = a.ptr();
        let mut b_p = b.ptr();
        let mut o_p = out.ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut ca_u = checked_u32(c_a, "C_a")?;
        let mut cb_u = checked_u32(c_b, "C_b")?;
        let mut hw_u = checked_u32(hw, "HW")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut ca_u as *mut u32 as *mut c_void,
            &mut cb_u as *mut u32 as *mut c_void,
            &mut hw_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.cat_channels_nchw_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }
}

// ============================================================================
// HipNnKernels (All 29 HIPRTC-Compiled Core NN Kernels — CDNA Wave64 + RDNA Wave32)
// ============================================================================

/// HIPRTC-compiled suite of all 29 core NN/Transformer/FlashAttention/CNN AMD HIP kernels
/// supporting both AMD CDNA (Wave64) and RDNA (Wave32) architectures (`__launch_bounds__(256)`).
#[cfg(feature = "hip")]
pub struct HipNnKernels {
    module: HipModuleHandle,
    rms_norm_bf16_fn: HipFunction,
    rms_norm_wf32_bf16_fn: HipFunction,
    layer_norm_bf16_fn: HipFunction,
    group_norm_silu_bf16_fn: HipFunction,
    silu_bf16_fn: HipFunction,
    gelu_bf16_fn: HipFunction,
    quick_gelu_bf16_fn: HipFunction,
    swiglu_bf16_fn: HipFunction,
    swiglu_split_bf16_fn: HipFunction,
    geglu_split_bf16_fn: HipFunction,
    sigmoid_gate_bf16_fn: HipFunction,
    rope_1d_bf16_fn: HipFunction,
    rope_2d_pairs_bf16_fn: HipFunction,
    flash_attention_gqa_bf16_fn: HipFunction,
    softmax_rows_scaled_bf16_fn: HipFunction,
    modulate_rows_bf16_fn: HipFunction,
    gate_rows_add_bf16_fn: HipFunction,
    permute_lh_to_hl_bf16_fn: HipFunction,
    permute_hl_to_lh_bf16_fn: HipFunction,
    split_3_bf16_fn: HipFunction,
    add_bias_rows_bf16_fn: HipFunction,
    eadd_bf16_fn: HipFunction,
    emul_bf16_fn: HipFunction,
    embedding_lookup_bf16_fn: HipFunction,
    kv_cache_append_bf16_fn: HipFunction,
    im2col_nhwc_bf16_fn: HipFunction,
    nearest_upsample_2x_bf16_fn: HipFunction,
    nchw_nhwc_convert_bf16_fn: HipFunction,
    cat_channels_nchw_bf16_fn: HipFunction,
}

#[cfg(feature = "hip")]
unsafe impl Send for HipNnKernels {}

#[cfg(feature = "hip")]
unsafe impl Sync for HipNnKernels {}

#[cfg(feature = "hip")]
impl std::fmt::Debug for HipNnKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipNnKernels")
            .field("ctx", self.module.ctx())
            .field("kernel_count", &NN_KERNEL_NAMES.len())
            .finish()
    }
}

#[cfg(feature = "hip")]
impl HipNnKernels {
    /// JIT-compile all 29 core NN AMD HIP kernels via HIPRTC and resolve every handle.
    pub fn compile(ctx: Arc<HipContext>) -> Result<Self, GpuError> {
        let full_src = hip_nn_full_source();
        let module = HipModuleHandle::compile_hiprtc(ctx, &full_src, "nn_kernels.hip")?;
        Ok(Self {
            rms_norm_bf16_fn: module.get_function("rms_norm_bf16")?,
            rms_norm_wf32_bf16_fn: module.get_function("rms_norm_wf32_bf16")?,
            layer_norm_bf16_fn: module.get_function("layer_norm_bf16")?,
            group_norm_silu_bf16_fn: module.get_function("group_norm_silu_bf16")?,
            silu_bf16_fn: module.get_function("silu_bf16")?,
            gelu_bf16_fn: module.get_function("gelu_bf16")?,
            quick_gelu_bf16_fn: module.get_function("quick_gelu_bf16")?,
            swiglu_bf16_fn: module.get_function("swiglu_bf16")?,
            swiglu_split_bf16_fn: module.get_function("swiglu_split_bf16")?,
            geglu_split_bf16_fn: module.get_function("geglu_split_bf16")?,
            sigmoid_gate_bf16_fn: module.get_function("sigmoid_gate_bf16")?,
            rope_1d_bf16_fn: module.get_function("rope_1d_bf16")?,
            rope_2d_pairs_bf16_fn: module.get_function("rope_2d_pairs_bf16")?,
            flash_attention_gqa_bf16_fn: module.get_function("flash_attention_gqa_bf16")?,
            softmax_rows_scaled_bf16_fn: module.get_function("softmax_rows_scaled_bf16")?,
            modulate_rows_bf16_fn: module.get_function("modulate_rows_bf16")?,
            gate_rows_add_bf16_fn: module.get_function("gate_rows_add_bf16")?,
            permute_lh_to_hl_bf16_fn: module.get_function("permute_lh_to_hl_bf16")?,
            permute_hl_to_lh_bf16_fn: module.get_function("permute_hl_to_lh_bf16")?,
            split_3_bf16_fn: module.get_function("split_3_bf16")?,
            add_bias_rows_bf16_fn: module.get_function("add_bias_rows_bf16")?,
            eadd_bf16_fn: module.get_function("eadd_bf16")?,
            emul_bf16_fn: module.get_function("emul_bf16")?,
            embedding_lookup_bf16_fn: module.get_function("embedding_lookup_bf16")?,
            kv_cache_append_bf16_fn: module.get_function("kv_cache_append_bf16")?,
            im2col_nhwc_bf16_fn: module.get_function("im2col_nhwc_bf16")?,
            nearest_upsample_2x_bf16_fn: module.get_function("nearest_upsample_2x_bf16")?,
            nchw_nhwc_convert_bf16_fn: module.get_function("nchw_nhwc_convert_bf16")?,
            cat_channels_nchw_bf16_fn: module.get_function("cat_channels_nchw_bf16")?,
            module,
        })
    }

    /// Borrow the owning [`HipContext`].
    #[inline]
    pub fn ctx(&self) -> &Arc<HipContext> {
        self.module.ctx()
    }

    /// 1. RMSNorm BF16 (`x == out` in-place allowed; `weight: None` for unit RMSNorm).
    pub fn rms_norm_bf16(
        &self,
        x: &HipBuffer,
        weight: Option<&HipBuffer>,
        out: &HipBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut w_p = weight.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut out_p = out.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut eps_v = eps;
        let tpg = dim.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rms_norm_bf16_fn, (rows_u, 1, 1), (tpg, 1, 1), &mut params) }
    }

    /// 2. RMSNorm BF16 with FP32 weight (`x == out` in-place allowed; `weight_f32: None` for unit RMSNorm).
    pub fn rms_norm_wf32_bf16(
        &self,
        x: &HipBuffer,
        weight_f32: Option<&HipBuffer>,
        out: &HipBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut w_p = weight_f32.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut out_p = out.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut eps_v = eps;
        let tpg = dim.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.rms_norm_wf32_bf16_fn, (rows_u, 1, 1), (tpg, 1, 1), &mut params)
        }
    }

    /// 3. LayerNorm BF16 with optional weight/bias (`x == out` in-place allowed).
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_bf16(
        &self,
        x: &HipBuffer,
        weight: Option<&HipBuffer>,
        bias: Option<&HipBuffer>,
        out: &HipBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut w_p = weight.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_p = bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut out_p = out.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut eps_v = eps;
        let mut flags: u32 = (weight.is_some() as u32) | ((bias.is_some() as u32) << 1);
        let tpg = if dim <= 2048 {
            256u32
        } else {
            dim.next_power_of_two().clamp(32, 256) as u32
        };
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.layer_norm_bf16_fn, (rows_u, 1, 1), (tpg, 1, 1), &mut params)
        }
    }

    /// 4. Fused GroupNorm [+ SiLU] BF16 in NCHW `[N, C, HW]` layout (`x == out` allowed).
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_silu_bf16(
        &self,
        x: &HipBuffer,
        weight: Option<&HipBuffer>,
        bias: Option<&HipBuffer>,
        out: &HipBuffer,
        n: usize,
        c: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        apply_silu: bool,
    ) -> Result<(), GpuError> {
        if n == 0 || c == 0 || hw == 0 {
            return Ok(());
        }
        if num_groups == 0 || c % num_groups != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "group_norm_silu_bf16: c ({c}) must be divisible by num_groups ({num_groups})"
            )));
        }
        let total_groups = checked_mul_usize(n, num_groups, "total_groups")?;
        let gx = checked_u32(total_groups, "total_groups")?;
        let mut x_p = x.as_raw_ptr();
        let mut w_p = weight.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_p = bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut out_p = out.as_raw_ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut c_u = checked_u32(c, "C")?;
        let mut hw_u = checked_u32(hw, "HW")?;
        let mut ng_u = checked_u32(num_groups, "num_groups")?;
        let mut eps_v = eps;
        let mut silu_u: u32 = apply_silu as u32;
        let group_size = (c / num_groups) * hw;
        let tpg = group_size.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
            &mut hw_u as *mut u32 as *mut c_void,
            &mut ng_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
            &mut silu_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.group_norm_silu_bf16_fn, (gx, 1, 1), (tpg, 1, 1), &mut params)
        }
    }

    /// 5. In-place SiLU BF16.
    pub fn silu_bf16(&self, x: &HipBuffer, total: usize) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.silu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 6. In-place tanh-approximation GELU BF16.
    pub fn gelu_bf16(&self, x: &HipBuffer, total: usize) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.gelu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 7. In-place QuickGELU BF16 (`x * sigmoid(1.702 * x)`).
    pub fn quick_gelu_bf16(&self, x: &HipBuffer, total: usize) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.quick_gelu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 8. Fused SwiGLU BF16: `out = silu(gate) * up`.
    pub fn swiglu_bf16(
        &self,
        gate: &HipBuffer,
        up: &HipBuffer,
        out: &HipBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut g_p = gate.as_raw_ptr();
        let mut u_p = up.as_raw_ptr();
        let mut o_p = out.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut u_p as *mut *mut c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.swiglu_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 9. Split SwiGLU BF16: `gate_up[rows, 2*inter] -> out[rows, inter]`.
    pub fn swiglu_split_bf16(
        &self,
        gate_up: &HipBuffer,
        out: &HipBuffer,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, inter, "swiglu_split_bf16")?;
        let mut in_p = gate_up.as_raw_ptr();
        let mut out_p = out.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut inter_u = checked_u32(inter, "inter")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut in_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.swiglu_split_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 10. Split GeGLU BF16: `x_gate[rows, 2*inter] -> out[rows, inter] = x * gelu(gate)`.
    pub fn geglu_split_bf16(
        &self,
        x_gate: &HipBuffer,
        out: &HipBuffer,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, inter, "geglu_split_bf16")?;
        let mut in_p = x_gate.as_raw_ptr();
        let mut out_p = out.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut inter_u = checked_u32(inter, "inter")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut in_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.geglu_split_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 11. Sigmoid gate BF16: `out = x * sigmoid(gate)`.
    pub fn sigmoid_gate_bf16(
        &self,
        x: &HipBuffer,
        gate: &HipBuffer,
        out: &HipBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut g_p = gate.as_raw_ptr();
        let mut o_p = out.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.sigmoid_gate_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 12. 1D RoPE BF16 (`interleaved`: bit0=0 NeoX / 1 interleaved pairs, bit1=0 LH / 1 HL).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_bf16(
        &self,
        x: &HipBuffer,
        cos_tab: &HipBuffer,
        sin_tab: &HipBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        interleaved: u32,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 2 != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "rope_1d_bf16 requires even head_dim, got {head_dim}"
            )));
        }
        let pairs = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "rope_1d seq*heads")?,
            head_dim / 2,
            "rope_1d pairs",
        )?;
        let mut x_p = x.as_raw_ptr();
        let mut c_p = cos_tab.as_raw_ptr();
        let mut s_p = sin_tab.as_raw_ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut off_u = checked_u32(pos_offset, "pos_offset")?;
        let mut inter_u = interleaved;
        let gx = grid_x_256(pairs)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rope_1d_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 13. 2D/ND interleaved-pair RoPE BF16 (`cos_sin: [seq, head_dim]` packed `(cos, sin)`,
    /// `layout`: `0=LH`, `1=HL`).
    pub fn rope_2d_pairs_bf16(
        &self,
        x: &HipBuffer,
        cos_sin: &HipBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        layout: u32,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim % 2 != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "rope_2d_pairs_bf16 requires even head_dim, got {head_dim}"
            )));
        }
        let pairs = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "rope_2d seq*heads")?,
            head_dim / 2,
            "rope_2d pairs",
        )?;
        let mut x_p = x.as_raw_ptr();
        let mut cs_p = cos_sin.as_raw_ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut lay_u = layout;
        let gx = grid_x_256(pairs)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut cs_p as *mut *mut c_void as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut lay_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.rope_2d_pairs_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 14. General online-softmax GQA FlashAttention BF16 (`head_dim <= 256`, HL layout).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa_bf16(
        &self,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        o: &HipBuffer,
        l_q: usize,
        l_kv: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mask_mode: u32,
        causal_offset: usize,
    ) -> Result<(), GpuError> {
        if l_q == 0 || n_q_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        if head_dim > 256 {
            return Err(GpuError::InvalidArgument(format!(
                "flash_attention_gqa_bf16: head_dim ({head_dim}) exceeds max 256"
            )));
        }
        if n_kv_heads == 0 || n_q_heads % n_kv_heads != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "flash_attention_gqa_bf16: n_q_heads ({n_q_heads}) must be a multiple of n_kv_heads ({n_kv_heads})"
            )));
        }
        if mask_mode > 2 {
            return Err(GpuError::InvalidArgument(format!(
                "flash_attention_gqa_bf16: invalid mask_mode {mask_mode} (expected 0..=2)"
            )));
        }
        let mut q_p = q.as_raw_ptr();
        let mut k_p = k.as_raw_ptr();
        let mut v_p = v.as_raw_ptr();
        let mut o_p = o.as_raw_ptr();
        let mut lq_u = checked_u32(l_q, "L_q")?;
        let mut lkv_u = checked_u32(l_kv, "L_kv")?;
        let mut nqh_u = checked_u32(n_q_heads, "n_q_heads")?;
        let mut nkvh_u = checked_u32(n_kv_heads, "n_kv_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut scale_v = scale;
        let mut mask_u = mask_mode;
        let mut off_u = checked_u32(causal_offset, "causal_offset")?;
        let mut params = [
            &mut q_p as *mut *mut c_void as *mut c_void,
            &mut k_p as *mut *mut c_void as *mut c_void,
            &mut v_p as *mut *mut c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut lq_u as *mut u32 as *mut c_void,
            &mut lkv_u as *mut u32 as *mut c_void,
            &mut nqh_u as *mut u32 as *mut c_void,
            &mut nkvh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut scale_v as *mut f32 as *mut c_void,
            &mut mask_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.flash_attention_gqa_bf16_fn,
                (lq_u, nqh_u, 1),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// 15. Scaled in-place row-wise softmax BF16.
    pub fn softmax_rows_scaled_bf16(
        &self,
        x: &HipBuffer,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut cols_u = checked_u32(cols, "cols")?;
        let mut scale_v = scale;
        let tpg = cols.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut cols_u as *mut u32 as *mut c_void,
            &mut scale_v as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.softmax_rows_scaled_bf16_fn,
                (rows_u, 1, 1),
                (tpg, 1, 1),
                &mut params,
            )
        }
    }

    /// 16. AdaLN modulate rows BF16: `out = x * (1 + scale) + shift`.
    #[allow(clippy::too_many_arguments)]
    pub fn modulate_rows_bf16(
        &self,
        x: &HipBuffer,
        shift: Option<&HipBuffer>,
        scale: Option<&HipBuffer>,
        out: &HipBuffer,
        rows: usize,
        dim: usize,
        broadcast_row: bool,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, dim, "modulate_rows_bf16")?;
        let mut x_p = x.as_raw_ptr();
        let mut sh_p = shift.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut sc_p = scale.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut out_p = out.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut bc_u: u32 = broadcast_row as u32;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut sh_p as *mut *mut c_void as *mut c_void,
            &mut sc_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.modulate_rows_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 17. Gated residual add rows BF16: `residual += x * gate`.
    pub fn gate_rows_add_bf16(
        &self,
        residual: &HipBuffer,
        x: &HipBuffer,
        gate: &HipBuffer,
        rows: usize,
        dim: usize,
        broadcast_row: bool,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, dim, "gate_rows_add_bf16")?;
        let mut r_p = residual.as_raw_ptr();
        let mut x_p = x.as_raw_ptr();
        let mut g_p = gate.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut bc_u: u32 = broadcast_row as u32;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut r_p as *mut *mut c_void as *mut c_void,
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.gate_rows_add_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 18. Permute LH `[seq, n_heads, head_dim]` -> HL `[n_heads, seq, head_dim]`.
    pub fn permute_lh_to_hl_bf16(
        &self,
        src: &HipBuffer,
        dst: &HipBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "permute seq*heads")?,
            head_dim,
            "permute total",
        )?;
        let mut s_p = src.as_raw_ptr();
        let mut d_p = dst.as_raw_ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut d_p as *mut *mut c_void as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.permute_lh_to_hl_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 19. Permute HL `[n_heads, seq, head_dim]` -> LH `[seq, n_heads, head_dim]`.
    pub fn permute_hl_to_lh_bf16(
        &self,
        src: &HipBuffer,
        dst: &HipBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(seq, n_heads, "permute seq*heads")?,
            head_dim,
            "permute total",
        )?;
        let mut s_p = src.as_raw_ptr();
        let mut d_p = dst.as_raw_ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut d_p as *mut *mut c_void as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.permute_hl_to_lh_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 20. Fused 3-way column split: `src[rows, da+db+dc]` -> `a`, `b`, `c`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_3_bf16(
        &self,
        src: &HipBuffer,
        a: &HipBuffer,
        b: &HipBuffer,
        c: &HipBuffer,
        rows: usize,
        da: usize,
        db: usize,
        dc: usize,
    ) -> Result<(), GpuError> {
        let stride = da
            .checked_add(db)
            .and_then(|v| v.checked_add(dc))
            .ok_or_else(|| GpuError::InvalidArgument("split_3_bf16 column sum overflow".into()))?;
        if rows == 0 || stride == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, stride, "split_3_bf16 total")?;
        let mut s_p = src.as_raw_ptr();
        let mut a_p = a.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut c_p = c.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut da_u = checked_u32(da, "da")?;
        let mut db_u = checked_u32(db, "db")?;
        let mut dc_u = checked_u32(dc, "dc")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut da_u as *mut u32 as *mut c_void,
            &mut db_u as *mut u32 as *mut c_void,
            &mut dc_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.split_3_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 21. Add per-column bias to every row: `x[r, c] += bias[c]`.
    pub fn add_bias_rows_bf16(
        &self,
        x: &HipBuffer,
        bias: &HipBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(rows, dim, "add_bias_rows_bf16")?;
        let mut x_p = x.as_raw_ptr();
        let mut b_p = bias.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.add_bias_rows_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 22. In-place elementwise add: `dst[i] += src[i]`.
    pub fn eadd_bf16(
        &self,
        dst: &HipBuffer,
        src: &HipBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut d_p = dst.as_raw_ptr();
        let mut s_p = src.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut d_p as *mut *mut c_void as *mut c_void,
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.eadd_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 23. Elementwise multiply: `out[i] = a[i] * b[i]`.
    pub fn emul_bf16(
        &self,
        a: &HipBuffer,
        b: &HipBuffer,
        out: &HipBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut a_p = a.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut o_p = out.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.emul_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 24. Token embedding lookup: `out[t, d] = table[token_ids[t], d]`.
    pub fn embedding_lookup_bf16(
        &self,
        table: &HipBuffer,
        token_ids: &HipBuffer,
        out: &HipBuffer,
        seq: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(seq, dim, "embedding_lookup_bf16")?;
        let mut tab_p = table.as_raw_ptr();
        let mut ids_p = token_ids.as_raw_ptr();
        let mut out_p = out.as_raw_ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut tab_p as *mut *mut c_void as *mut c_void,
            &mut ids_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.embedding_lookup_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 25. Zero-sync KV-cache append in HL layout.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_bf16(
        &self,
        src_hl: &HipBuffer,
        cache_hl: &HipBuffer,
        n_kv_heads: usize,
        src_len: usize,
        cache_max_seq: usize,
        cache_offset: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        if n_kv_heads == 0 || src_len == 0 || head_dim == 0 {
            return Ok(());
        }
        if cache_offset.saturating_add(src_len) > cache_max_seq {
            return Err(GpuError::InvalidArgument(format!(
                "kv_cache_append_bf16: offset({cache_offset}) + src_len({src_len}) > cache_max_seq({cache_max_seq})"
            )));
        }
        let total = checked_mul_usize(
            checked_mul_usize(n_kv_heads, src_len, "kv_cache heads*len")?,
            head_dim,
            "kv_cache total",
        )?;
        let mut s_p = src_hl.as_raw_ptr();
        let mut c_p = cache_hl.as_raw_ptr();
        let mut nh_u = checked_u32(n_kv_heads, "n_kv_heads")?;
        let mut sl_u = checked_u32(src_len, "src_len")?;
        let mut ms_u = checked_u32(cache_max_seq, "cache_max_seq")?;
        let mut off_u = checked_u32(cache_offset, "cache_offset")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut sl_u as *mut u32 as *mut c_void,
            &mut ms_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.kv_cache_append_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 26. NHWC im2col BF16 (`col: [N*out_h*out_w, C_in*kH*kW]` in `(ci, ky, kx)` order).
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_nhwc_bf16(
        &self,
        x_nhwc: &HipBuffer,
        col: &HipBuffer,
        n: usize,
        h: usize,
        w: usize,
        c_in: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        out_h: usize,
        out_w: usize,
    ) -> Result<(), GpuError> {
        if n == 0 || c_in == 0 || kh == 0 || kw == 0 || out_h == 0 || out_w == 0 {
            return Ok(());
        }
        let k_col = checked_mul_usize(
            checked_mul_usize(c_in, kh, "im2col c_in*kh")?,
            kw,
            "im2col k_col",
        )?;
        let m_rows = checked_mul_usize(
            checked_mul_usize(n, out_h, "im2col n*out_h")?,
            out_w,
            "im2col m_rows",
        )?;
        let total = checked_mul_usize(m_rows, k_col, "im2col total")?;
        let mut x_p = x_nhwc.as_raw_ptr();
        let mut col_p = col.as_raw_ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut h_u = checked_u32(h, "H")?;
        let mut w_u = checked_u32(w, "W")?;
        let mut cin_u = checked_u32(c_in, "C_in")?;
        let mut kh_u = checked_u32(kh, "kH")?;
        let mut kw_u = checked_u32(kw, "kW")?;
        let mut sh_u = checked_u32(stride_h, "stride_h")?;
        let mut sw_u = checked_u32(stride_w, "stride_w")?;
        let mut ph_u = checked_u32(pad_h, "pad_h")?;
        let mut pw_u = checked_u32(pad_w, "pad_w")?;
        let mut oh_u = checked_u32(out_h, "out_h")?;
        let mut ow_u = checked_u32(out_w, "out_w")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut col_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut w_u as *mut u32 as *mut c_void,
            &mut cin_u as *mut u32 as *mut c_void,
            &mut kh_u as *mut u32 as *mut c_void,
            &mut kw_u as *mut u32 as *mut c_void,
            &mut sh_u as *mut u32 as *mut c_void,
            &mut sw_u as *mut u32 as *mut c_void,
            &mut ph_u as *mut u32 as *mut c_void,
            &mut pw_u as *mut u32 as *mut c_void,
            &mut oh_u as *mut u32 as *mut c_void,
            &mut ow_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.im2col_nhwc_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 27. Nearest-neighbor 2x upsample in NCHW `[N, C, H, W] -> [N, C, 2H, 2W]`.
    pub fn nearest_upsample_2x_bf16(
        &self,
        src: &HipBuffer,
        dst: &HipBuffer,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(), GpuError> {
        if n == 0 || c == 0 || h == 0 || w == 0 {
            return Ok(());
        }
        let total_in = checked_mul_usize(
            checked_mul_usize(n, c, "upsample n*c")?,
            checked_mul_usize(h, w, "upsample h*w")?,
            "upsample total",
        )?;
        let mut s_p = src.as_raw_ptr();
        let mut d_p = dst.as_raw_ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut c_u = checked_u32(c, "C")?;
        let mut h_u = checked_u32(h, "H")?;
        let mut w_u = checked_u32(w, "W")?;
        let gx = grid_x_256(total_in)?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut d_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut w_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.nearest_upsample_2x_bf16_fn,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        }
    }

    /// 28. NCHW <-> NHWC conversion BF16 (`to_nhwc = true`: NCHW->NHWC, `false`: NHWC->NCHW).
    #[allow(clippy::too_many_arguments)]
    pub fn nchw_nhwc_convert_bf16(
        &self,
        src: &HipBuffer,
        dst: &HipBuffer,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
        to_nhwc: bool,
    ) -> Result<(), GpuError> {
        if n == 0 || c == 0 || h == 0 || w == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(n, c, "nchw_nhwc n*c")?,
            checked_mul_usize(h, w, "nchw_nhwc h*w")?,
            "nchw_nhwc total",
        )?;
        let mut s_p = src.as_raw_ptr();
        let mut d_p = dst.as_raw_ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut c_u = checked_u32(c, "C")?;
        let mut h_u = checked_u32(h, "H")?;
        let mut w_u = checked_u32(w, "W")?;
        let mut dir_u: u32 = to_nhwc as u32;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut d_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut w_u as *mut u32 as *mut c_void,
            &mut dir_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.nchw_nhwc_convert_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 29. NCHW channel concatenation: `a[N, C_a, HW] | b[N, C_b, HW] -> out[N, C_a+C_b, HW]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cat_channels_nchw_bf16(
        &self,
        a: &HipBuffer,
        b: &HipBuffer,
        out: &HipBuffer,
        n: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
    ) -> Result<(), GpuError> {
        let c_tot = c_a
            .checked_add(c_b)
            .ok_or_else(|| GpuError::InvalidArgument("cat_channels_nchw_bf16 channel sum overflow".into()))?;
        if n == 0 || c_tot == 0 || hw == 0 {
            return Ok(());
        }
        let total = checked_mul_usize(
            checked_mul_usize(n, c_tot, "cat_channels n*c")?,
            hw,
            "cat_channels total",
        )?;
        let mut a_p = a.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut o_p = out.as_raw_ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut ca_u = checked_u32(c_a, "C_a")?;
        let mut cb_u = checked_u32(c_b, "C_b")?;
        let mut hw_u = checked_u32(hw, "HW")?;
        let gx = grid_x_256(total)?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut ca_u as *mut u32 as *mut c_void,
            &mut cb_u as *mut u32 as *mut c_void,
            &mut hw_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.cat_channels_nchw_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }
}

// ============================================================================
// Unified Enum-Dispatched CUDA + AMD HIP + Apple Metal Runtime
// ============================================================================

/// Unified device buffer wrapping an NVIDIA [`CudaBuffer`], AMD [`HipBuffer`],
/// or Apple [`MetalBuffer`].
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
#[derive(Debug)]
pub enum ComputeBuffer {
    #[cfg(feature = "cuda")]
    Cuda(CudaBuffer),
    #[cfg(feature = "hip")]
    Hip(HipBuffer),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(MetalBuffer),
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
impl ComputeBuffer {
    /// Logical byte length of this device buffer.
    #[inline]
    pub fn len_bytes(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            ComputeBuffer::Cuda(b) => b.len_bytes(),
            #[cfg(feature = "hip")]
            ComputeBuffer::Hip(b) => b.len_bytes(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeBuffer::Metal(b) => b.len_bytes(),
        }
    }

    /// Returns `true` if `len_bytes() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len_bytes() == 0
    }

    /// Raw 64-bit device address.
    #[inline]
    pub fn ptr(&self) -> u64 {
        match self {
            #[cfg(feature = "cuda")]
            ComputeBuffer::Cuda(b) => b.ptr(),
            #[cfg(feature = "hip")]
            ComputeBuffer::Hip(b) => b.ptr(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeBuffer::Metal(b) => b.ptr(),
        }
    }

    /// Backend that owns this allocation.
    #[inline]
    pub fn backend_kind(&self) -> GpuBackendKind {
        match self {
            #[cfg(feature = "cuda")]
            ComputeBuffer::Cuda(_) => GpuBackendKind::Cuda,
            #[cfg(feature = "hip")]
            ComputeBuffer::Hip(_) => GpuBackendKind::Hip,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeBuffer::Metal(_) => GpuBackendKind::Metal,
        }
    }

    /// Raw unified-memory host pointer when backed by Apple Metal `StorageModeShared` (`None` on discrete GPUs).
    #[inline]
    pub fn unified_host_ptr(&self) -> Option<*mut u8> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeBuffer::Metal(b) => Some(b.host_ptr()),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => None,
        }
    }

    /// Zero-copy sub-buffer view on Apple Metal (`Err` on backends without sub-offset views).
    pub fn slice_view(&self, offset: usize, len: usize) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeBuffer::Metal(b) => Ok(ComputeBuffer::Metal(b.slice_view(offset, len)?)),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                let _ = (offset, len);
                Err(GpuError::InvalidArgument(
                    "slice_view is only supported on unified-memory Metal buffers".into(),
                ))
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[inline]
fn as_cuda<'a>(buf: &'a ComputeBuffer, _label: &str) -> Result<&'a CudaBuffer, GpuError> {
    match buf {
        ComputeBuffer::Cuda(b) => Ok(b),
        #[allow(unreachable_patterns)]
        _ => Err(GpuError::InvalidArgument(format!(
            "buffer `{_label}` belongs to {:?} backend, expected CUDA",
            buf.backend_kind()
        ))),
    }
}

#[cfg(feature = "hip")]
#[inline]
fn as_hip<'a>(buf: &'a ComputeBuffer, _label: &str) -> Result<&'a HipBuffer, GpuError> {
    match buf {
        ComputeBuffer::Hip(b) => Ok(b),
        #[allow(unreachable_patterns)]
        _ => Err(GpuError::InvalidArgument(format!(
            "buffer `{_label}` belongs to {:?} backend, expected HIP",
            buf.backend_kind()
        ))),
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[inline]
fn as_metal<'a>(buf: &'a ComputeBuffer, _label: &str) -> Result<&'a MetalBuffer, GpuError> {
    match buf {
        ComputeBuffer::Metal(b) => Ok(b),
        #[allow(unreachable_patterns)]
        _ => Err(GpuError::InvalidArgument(format!(
            "buffer `{_label}` belongs to {:?} backend, expected Metal",
            buf.backend_kind()
        ))),
    }
}

/// Unified enum-dispatched GPU compute device across NVIDIA CUDA, AMD ROCm HIP,
/// and Apple Metal.
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
pub enum ComputeDevice {
    #[cfg(feature = "cuda")]
    Cuda {
        exotic: CudaExoticKernels,
        nn: CudaNnKernels,
        ds41: CudaDeepseekV41Kernels,
    },
    #[cfg(feature = "hip")]
    Hip {
        exotic: HipExoticKernels,
        nn: HipNnKernels,
        ds41: HipDeepseekV41Kernels,
    },
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(MetalComputeDevice),
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
impl std::fmt::Debug for ComputeDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(feature = "cuda")]
            ComputeDevice::Cuda { exotic, .. } => f
                .debug_struct("ComputeDevice::Cuda")
                .field("ctx", exotic.ctx())
                .finish(),
            #[cfg(feature = "hip")]
            ComputeDevice::Hip { exotic, .. } => f
                .debug_struct("ComputeDevice::Hip")
                .field("ctx", exotic.ctx())
                .finish(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeDevice::Metal(dev) => f
                .debug_struct("ComputeDevice::Metal")
                .field("device", dev)
                .finish(),
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
#[allow(unused_variables)]
impl ComputeDevice {
    /// Auto-detect and initialize an available GPU compute backend on `device_ordinal`.
    ///
    /// Honors optional `KLEARU_GPU_BACKEND` (`"metal"`, `"cuda"`, `"hip"` / `"rocm"`).
    /// Otherwise tries Apple Metal first on macOS, then NVIDIA CUDA, then AMD ROCm HIP.
    pub fn auto_detect(device_ordinal: i32) -> Result<Self, GpuError> {
        if let Ok(pref) = std::env::var("KLEARU_GPU_BACKEND") {
            match pref.trim().to_ascii_lowercase().as_str() {
                "metal" => {
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    {
                        return Self::new_metal(device_ordinal);
                    }
                    #[cfg(not(all(feature = "metal", target_os = "macos")))]
                    {
                        return Err(GpuError::LibraryNotFound(
                            "KLEARU_GPU_BACKEND=metal requested but `metal` feature is unavailable on this target"
                                .into(),
                        ));
                    }
                }
                "cuda" => {
                    #[cfg(feature = "cuda")]
                    {
                        return Self::new_cuda(device_ordinal);
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        return Err(GpuError::LibraryNotFound(
                            "KLEARU_GPU_BACKEND=cuda requested but `cuda` feature is not enabled"
                                .into(),
                        ));
                    }
                }
                "hip" | "rocm" => {
                    #[cfg(feature = "hip")]
                    {
                        return Self::new_hip(device_ordinal);
                    }
                    #[cfg(not(feature = "hip"))]
                    {
                        return Err(GpuError::LibraryNotFound(
                            "KLEARU_GPU_BACKEND=hip requested but `hip` feature is not enabled"
                                .into(),
                        ));
                    }
                }
                _ => {}
            }
        }

        let mut last_err: Option<GpuError> = None;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            match Self::new_metal(device_ordinal) {
                Ok(dev) => return Ok(dev),
                Err(e) => {
                    let _ = last_err.replace(e);
                }
            }
        }
        #[cfg(feature = "cuda")]
        {
            match Self::new_cuda(device_ordinal) {
                Ok(dev) => return Ok(dev),
                Err(e) => {
                    let _ = last_err.replace(e);
                }
            }
        }
        #[cfg(feature = "hip")]
        {
            match Self::new_hip(device_ordinal) {
                Ok(dev) => return Ok(dev),
                Err(e) => {
                    let _ = last_err.replace(e);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| {
            GpuError::LibraryNotFound("no GPU compute backend available".into())
        }))
    }

    /// Initialize an Apple Metal GPU device on `device_ordinal` and compile all MSL kernels.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn new_metal(device_ordinal: i32) -> Result<Self, GpuError> {
        Ok(Self::Metal(MetalComputeDevice::new(device_ordinal)?))
    }

    /// Initialize an NVIDIA CUDA device on `device_ordinal` and JIT-compile all kernels.
    #[cfg(feature = "cuda")]
    pub fn new_cuda(device_ordinal: i32) -> Result<Self, GpuError> {
        let ctx = Arc::new(CudaContext::new(device_ordinal)?);
        let exotic = CudaExoticKernels::compile(Arc::clone(&ctx))?;
        let nn = CudaNnKernels::compile(Arc::clone(&ctx))?;
        let ds41 = CudaDeepseekV41Kernels::compile(ctx)?;
        Ok(Self::Cuda { exotic, nn, ds41 })
    }

    /// Initialize an AMD ROCm HIP device on `device_ordinal` and JIT-compile all kernels.
    #[cfg(feature = "hip")]
    pub fn new_hip(device_ordinal: i32) -> Result<Self, GpuError> {
        let ctx = Arc::new(HipContext::new(device_ordinal)?);
        let exotic = HipExoticKernels::compile(Arc::clone(&ctx))?;
        let nn = HipNnKernels::compile(Arc::clone(&ctx))?;
        let ds41 = HipDeepseekV41Kernels::compile(ctx)?;
        Ok(Self::Hip { exotic, nn, ds41 })
    }

    /// Active backend kind (`Metal`, `Cuda`, or `Hip`).
    #[inline]
    pub fn backend_kind(&self) -> GpuBackendKind {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => GpuBackendKind::Cuda,
            #[cfg(feature = "hip")]
            Self::Hip { .. } => GpuBackendKind::Hip,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => GpuBackendKind::Metal,
        }
    }

    /// Device ordinal of the active GPU.
    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().device_ordinal(),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().device_ordinal(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.device_ordinal(),
        }
    }

    /// Human-readable device name of the active GPU.
    #[inline]
    pub fn device_name(&self) -> &str {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().device_name(),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().device_name(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.device_name(),
        }
    }

    /// Recommended maximum GPU working-set size in bytes (`MTLDevice::recommendedMaxWorkingSetSize`
    /// on Apple Metal; `0` when unknown/unreported on other backends).
    #[inline]
    pub fn recommended_max_working_set_size(&self) -> u64 {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => 0,
            #[cfg(feature = "hip")]
            Self::Hip { .. } => 0,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.recommended_max_working_set_size(),
        }
    }

    /// Maximum single GPU buffer length in bytes (`MTLDevice::maxBufferLength` on Metal; `0` otherwise).
    #[inline]
    pub fn max_buffer_length(&self) -> u64 {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => 0,
            #[cfg(feature = "hip")]
            Self::Hip { .. } => 0,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.max_buffer_length(),
        }
    }

    /// Block until all queued GPU operations on this device complete.
    pub fn synchronize(&self) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().synchronize(),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().synchronize(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.synchronize(),
        }
    }

    /// Flush queued GPU commands asynchronously without blocking the CPU so GPU execution
    /// overlaps with parallel CPU / NVMe I/O work.
    #[inline]
    pub fn flush_async(&self) {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.flush_async(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {}
        }
    }

    /// Returns `true` when device buffers live in unified CPU/GPU shared memory (`StorageModeShared`).
    #[inline]
    pub fn has_unified_host_memory(&self) -> bool {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.has_unified_memory(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => false,
        }
    }

    /// Wrap one page-aligned read-only mmap window into multiple zero-copy sub-buffer views
    /// sharing a single `MTLBuffer` (zero `memcpy`, zero anonymous RAM, direct GPU access
    /// to OS Unified Buffer Cache pages at 400 GB/s on Apple Silicon!).
    ///
    /// # Safety
    /// `[aligned_ptr, aligned_ptr + aligned_len)` must remain mapped and valid while `owner` is alive.
    pub unsafe fn wrap_page_aligned_no_copy_multi(
        &self,
        aligned_ptr: *const u8,
        aligned_len: usize,
        slices: &[(usize, usize)],
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<Vec<ComputeBuffer>, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                let bufs = dev.wrap_page_aligned_no_copy_multi(
                    aligned_ptr,
                    aligned_len,
                    slices,
                    owner,
                )?;
                Ok(bufs.into_iter().map(ComputeBuffer::Metal).collect())
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                let _ = (aligned_ptr, aligned_len, slices, owner);
                Err(GpuError::InvalidArgument(
                    "wrap_page_aligned_no_copy_multi is only supported on unified-memory Metal".into(),
                ))
            }
        }
    }

    /// Synchronize ONLY if any buffer in `bufs` is still referenced by open or in-flight GPU work.
    pub fn ensure_buffers_idle(&self, bufs: &[&ComputeBuffer]) -> Result<(), GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                let mut mbufs = Vec::with_capacity(bufs.len());
                for b in bufs {
                    mbufs.push(as_metal(b, "idle_buf")?);
                }
                dev.ensure_buffers_idle(&mbufs)
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                if !bufs.is_empty() {
                    self.synchronize()?;
                }
                Ok(())
            }
        }
    }

    // ------------------------------------------------------------------------
    // Memory Allocation & Host <-> Device Transfers
    // ------------------------------------------------------------------------

    /// Allocate `bytes` of device memory.
    pub fn alloc(&self, bytes: usize) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().alloc(bytes)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().alloc(bytes)?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.alloc(bytes)?)),
        }
    }

    /// Allocate `bytes` of permanently wired device memory (via Apple Metal 3.2+ `MTLResidencySet`
    /// so macOS never compresses active weight/expert slabs).
    pub fn alloc_wired(&self, bytes: usize) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.alloc_wired(bytes)?)),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => self.alloc(bytes),
        }
    }

    /// Returns `true` when Apple Metal 3.2+ `MTLResidencySet` wired memory is supported & active.
    #[inline]
    pub fn supports_wired_residency(&self) -> bool {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.supports_wired_residency(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => false,
        }
    }

    /// Current bytes wired in the device's `MTLResidencySet` (`0` on non-Metal backends).
    #[inline]
    pub fn wired_memory_bytes(&self) -> usize {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.wired_memory_bytes(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => 0,
        }
    }

    /// Maximum wired memory budget configured for the device (`0` on non-Metal backends).
    #[inline]
    pub fn max_wired_memory_bytes(&self) -> usize {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.max_wired_memory_bytes(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => 0,
        }
    }

    /// Toggle automatic wiring of subsequent `alloc()` / `upload_*()` calls into the device's
    /// wired residency set (no-op on CUDA/HIP).
    #[inline]
    pub fn set_auto_wire(&self, enabled: bool) {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.set_auto_wire(enabled),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                let _ = enabled;
            }
        }
    }

    /// Commit any pending wired residency additions/removals and request physical residency.
    #[inline]
    pub fn commit_wired_residency(&self) {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.commit_wired_residency(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {}
        }
    }

    /// Allocate a device buffer and upload raw bytes.
    pub fn upload_bytes(&self, data: &[u8]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_bytes(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_bytes(data)?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.upload_bytes(data)?)),
        }
    }

    /// Convert host `f32` values to IEEE-754 BF16 and upload to device memory.
    pub fn upload_f32_as_bf16(&self, data: &[f32]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                Ok(ComputeBuffer::Cuda(exotic.ctx().upload_f32_as_bf16(data)?))
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                Ok(ComputeBuffer::Hip(exotic.ctx().upload_f32_as_bf16(data)?))
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.upload_f32_as_bf16(data)?)),
        }
    }

    /// Upload host `f32` slice to device memory.
    pub fn upload_f32(&self, data: &[f32]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_f32(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_f32(data)?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.upload_f32(data)?)),
        }
    }

    /// Upload host `u32` slice to device memory.
    pub fn upload_u32(&self, data: &[u32]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_u32(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_u32(data)?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.upload_u32(data)?)),
        }
    }

    /// Upload host `i8` slice to device memory.
    pub fn upload_i8(&self, data: &[i8]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_i8(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_i8(data)?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.upload_i8(data)?)),
        }
    }

    /// Copy `bytes` from device memory into a host `Vec<u8>`.
    pub fn download_bytes(&self, buf: &ComputeBuffer, bytes: usize) -> Result<Vec<u8>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().download_bytes(as_cuda(buf, "buf")?, bytes),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().download_bytes(as_hip(buf, "buf")?, bytes),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.download_bytes(as_metal(buf, "buf")?, bytes),
        }
    }

    /// Download `count` BF16 elements from device memory and convert to `Vec<f32>`.
    pub fn download_bf16_as_f32(
        &self,
        buf: &ComputeBuffer,
        count: usize,
    ) -> Result<Vec<f32>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                exotic.ctx().download_bf16_as_f32(as_cuda(buf, "buf")?, count)
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                exotic.ctx().download_bf16_as_f32(as_hip(buf, "buf")?, count)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.download_bf16_as_f32(as_metal(buf, "buf")?, count),
        }
    }

    /// Download `count` `f32` elements from device memory.
    pub fn download_f32(&self, buf: &ComputeBuffer, count: usize) -> Result<Vec<f32>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().download_f32(as_cuda(buf, "buf")?, count),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().download_f32(as_hip(buf, "buf")?, count),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.download_f32(as_metal(buf, "buf")?, count),
        }
    }

    /// Download `count` `i16` elements from device memory.
    pub fn download_i16(&self, buf: &ComputeBuffer, count: usize) -> Result<Vec<i16>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().download_i16(as_cuda(buf, "buf")?, count),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().download_i16(as_hip(buf, "buf")?, count),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.download_i16(as_metal(buf, "buf")?, count),
        }
    }

    /// Zero-fill the first `bytes` bytes of `buf`.
    pub fn memset_zero(&self, buf: &ComputeBuffer, bytes: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().memset_zero(as_cuda(buf, "buf")?, bytes),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().memset_zero(as_hip(buf, "buf")?, bytes),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.memset_zero(as_metal(buf, "buf")?, bytes),
        }
    }

    /// Device-to-device copy of `bytes` from `src[src_byte_off..]` to `dst[dst_byte_off..]`.
    pub fn copy_d2d(
        &self,
        dst: &ComputeBuffer,
        dst_byte_off: usize,
        src: &ComputeBuffer,
        src_byte_off: usize,
        bytes: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().copy_d2d(
                as_cuda(dst, "dst")?,
                dst_byte_off,
                as_cuda(src, "src")?,
                src_byte_off,
                bytes,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().copy_d2d(
                as_hip(dst, "dst")?,
                dst_byte_off,
                as_hip(src, "src")?,
                src_byte_off,
                bytes,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.copy_d2d(
                as_metal(dst, "dst")?,
                dst_byte_off,
                as_metal(src, "src")?,
                src_byte_off,
                bytes,
            ),
        }
    }

    /// Allocate a fresh device buffer with an exact device-to-device copy of `src`.
    pub fn clone_buffer(&self, src: &ComputeBuffer) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                Ok(ComputeBuffer::Cuda(exotic.ctx().clone_buffer(as_cuda(src, "src")?)?))
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                Ok(ComputeBuffer::Hip(exotic.ctx().clone_buffer(as_hip(src, "src")?)?))
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.clone_buffer(as_metal(src, "src")?)?)),
        }
    }

    // ------------------------------------------------------------------------
    // Exotic & Quantized Operations (All 27 Exotic Kernels)
    // ------------------------------------------------------------------------

    /// Orthonormal block Walsh-Hadamard transform along the last dimension (`k`) of BF16 `[m, k]`.
    pub fn fwht_block_bf16(
        &self,
        input: &ComputeBuffer,
        m: usize,
        k: usize,
        block_size: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.fwht_block_bf16(
                as_cuda(input, "input")?,
                m,
                k,
                block_size,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.fwht_block_bf16(
                as_hip(input, "input")?,
                m,
                k,
                block_size,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.fwht_block_bf16(
                as_metal(input, "input")?,
                m,
                k,
                block_size,
            )?)),
        }
    }

    /// Zero-LUT Leech $\Lambda_{24}$ GEMV (`m <= 8`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_leech_bf16(
        &self,
        a: &ComputeBuffer,
        b_codes: &ComputeBuffer,
        b_scales: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.gemv_leech_bf16(
                as_cuda(a, "a")?,
                as_cuda(b_codes, "b_codes")?,
                as_cuda(b_scales, "b_scales")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                bits,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.gemv_leech_bf16(
                as_hip(a, "a")?,
                as_hip(b_codes, "b_codes")?,
                as_hip(b_scales, "b_scales")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                bits,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.gemv_leech_bf16(
                as_metal(a, "a")?,
                as_metal(b_codes, "b_codes")?,
                as_metal(b_scales, "b_scales")?,
                as_metal(out, "out")?,
                m,
                n,
                k,
                bits,
                bias.map(|b| as_metal(b, "bias")).transpose()?,
                add_c,
            ),
        }
    }

    /// Zero-LUT Leech $\Lambda_{24}$ tiled SGEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_leech_bf16(
        &self,
        a: &ComputeBuffer,
        b_codes: &ComputeBuffer,
        b_scales: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.sgemm_leech_bf16(
                as_cuda(a, "a")?,
                as_cuda(b_codes, "b_codes")?,
                as_cuda(b_scales, "b_scales")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                bits,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.sgemm_leech_bf16(
                as_hip(a, "a")?,
                as_hip(b_codes, "b_codes")?,
                as_hip(b_scales, "b_scales")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                bits,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.gemv_leech_bf16(
                as_metal(a, "a")?,
                as_metal(b_codes, "b_codes")?,
                as_metal(b_scales, "b_scales")?,
                as_metal(out, "out")?,
                m,
                n,
                k,
                bits,
                bias.map(|b| as_metal(b, "bias")).transpose()?,
                add_c,
            ),
        }
    }

    /// Full zero-LUT Leech $\Lambda_{24}$ linear layer with auto GEMV/SGEMM, optional FWHT,
    /// optional Compact WY rotation, optional SVD BF16 residual, optional bias, and `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_leech_bf16(
        &self,
        a: &ComputeBuffer,
        b_codes: &ComputeBuffer,
        b_scales: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        fwht_block: usize,
        wy: Option<(&ComputeBuffer, &ComputeBuffer, usize)>,
        svd_uv: Option<(&ComputeBuffer, &ComputeBuffer, usize)>,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                let wy_c = match wy {
                    Some((y, t, wk)) => Some((as_cuda(y, "wy.y")?, as_cuda(t, "wy.t")?, wk)),
                    None => None,
                };
                let svd_c = match svd_uv {
                    Some((u, v, r)) => Some((as_cuda(u, "svd.u")?, as_cuda(v, "svd.v")?, r)),
                    None => None,
                };
                exotic.linear_leech_bf16(
                    as_cuda(a, "a")?,
                    as_cuda(b_codes, "b_codes")?,
                    as_cuda(b_scales, "b_scales")?,
                    as_cuda(out, "out")?,
                    m,
                    n,
                    k,
                    bits,
                    fwht_block,
                    wy_c,
                    svd_c,
                    bias.map(|b| as_cuda(b, "bias")).transpose()?,
                    add_c,
                )
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                let wy_h = match wy {
                    Some((y, t, wk)) => Some((as_hip(y, "wy.y")?, as_hip(t, "wy.t")?, wk)),
                    None => None,
                };
                let svd_h = match svd_uv {
                    Some((u, v, r)) => Some((as_hip(u, "svd.u")?, as_hip(v, "svd.v")?, r)),
                    None => None,
                };
                exotic.linear_leech_bf16(
                    as_hip(a, "a")?,
                    as_hip(b_codes, "b_codes")?,
                    as_hip(b_scales, "b_scales")?,
                    as_hip(out, "out")?,
                    m,
                    n,
                    k,
                    bits,
                    fwht_block,
                    wy_h,
                    svd_h,
                    bias.map(|b| as_hip(b, "bias")).transpose()?,
                    add_c,
                )
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                let wy_m = match wy {
                    Some((y, t, wk)) => Some((as_metal(y, "wy.y")?, as_metal(t, "wy.t")?, wk)),
                    None => None,
                };
                let svd_m = match svd_uv {
                    Some((u, v, r)) => Some((as_metal(u, "svd.u")?, as_metal(v, "svd.v")?, r)),
                    None => None,
                };
                dev.linear_leech_bf16(
                    as_metal(a, "a")?,
                    as_metal(b_codes, "b_codes")?,
                    as_metal(b_scales, "b_scales")?,
                    as_metal(out, "out")?,
                    m,
                    n,
                    k,
                    bits,
                    fwht_block,
                    wy_m,
                    svd_m,
                    bias.map(|b| as_metal(b, "bias")).transpose()?,
                    add_c,
                )
            }
        }
    }

    /// Block-32 Q8_0 GEMV (`m <= 8`, `k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_0_nt_bf16(
        &self,
        a: &ComputeBuffer,
        b_data: &ComputeBuffer,
        b_scales_fp16: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.gemv_q8_0_nt_bf16(
                as_cuda(a, "a")?,
                as_cuda(b_data, "b_data")?,
                as_cuda(b_scales_fp16, "b_scales_fp16")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.gemv_q8_0_nt_bf16(
                as_hip(a, "a")?,
                as_hip(b_data, "b_data")?,
                as_hip(b_scales_fp16, "b_scales_fp16")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("gemv_q8_0_nt_bf16 not implemented on Metal".into())),
        }
    }

    /// Block-32 Q8_0 tiled SGEMM (`k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_q8_0_nt_bf16(
        &self,
        a: &ComputeBuffer,
        b_data: &ComputeBuffer,
        b_scales_fp16: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.sgemm_q8_0_nt_bf16(
                as_cuda(a, "a")?,
                as_cuda(b_data, "b_data")?,
                as_cuda(b_scales_fp16, "b_scales_fp16")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.sgemm_q8_0_nt_bf16(
                as_hip(a, "a")?,
                as_hip(b_data, "b_data")?,
                as_hip(b_scales_fp16, "b_scales_fp16")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("sgemm_q8_0_nt_bf16 not implemented on Metal".into())),
        }
    }

    /// Full Q8_0 linear layer with auto GEMV/SGEMM, optional FWHT, Compact WY, SVD residual, bias, `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q8_0_bf16(
        &self,
        a: &ComputeBuffer,
        b_data: &ComputeBuffer,
        b_scales_fp16: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        fwht_block: usize,
        wy: Option<(&ComputeBuffer, &ComputeBuffer, usize)>,
        svd_uv: Option<(&ComputeBuffer, &ComputeBuffer, usize)>,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                let wy_c = match wy {
                    Some((y, t, wk)) => Some((as_cuda(y, "wy.y")?, as_cuda(t, "wy.t")?, wk)),
                    None => None,
                };
                let svd_c = match svd_uv {
                    Some((u, v, r)) => Some((as_cuda(u, "svd.u")?, as_cuda(v, "svd.v")?, r)),
                    None => None,
                };
                exotic.linear_q8_0_bf16(
                    as_cuda(a, "a")?,
                    as_cuda(b_data, "b_data")?,
                    as_cuda(b_scales_fp16, "b_scales_fp16")?,
                    as_cuda(out, "out")?,
                    m,
                    n,
                    k,
                    fwht_block,
                    wy_c,
                    svd_c,
                    bias.map(|b| as_cuda(b, "bias")).transpose()?,
                    add_c,
                )
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                let wy_h = match wy {
                    Some((y, t, wk)) => Some((as_hip(y, "wy.y")?, as_hip(t, "wy.t")?, wk)),
                    None => None,
                };
                let svd_h = match svd_uv {
                    Some((u, v, r)) => Some((as_hip(u, "svd.u")?, as_hip(v, "svd.v")?, r)),
                    None => None,
                };
                exotic.linear_q8_0_bf16(
                    as_hip(a, "a")?,
                    as_hip(b_data, "b_data")?,
                    as_hip(b_scales_fp16, "b_scales_fp16")?,
                    as_hip(out, "out")?,
                    m,
                    n,
                    k,
                    fwht_block,
                    wy_h,
                    svd_h,
                    bias.map(|b| as_hip(b, "bias")).transpose()?,
                    add_c,
                )
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("linear_q8_0_bf16 not implemented on Metal".into())),
        }
    }

    /// Block-32 Q4_0 GEMV (`m <= 8`, `k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_0_nt_bf16(
        &self,
        a: &ComputeBuffer,
        b_data: &ComputeBuffer,
        b_scales_fp16: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.gemv_q4_0_nt_bf16(
                as_cuda(a, "a")?,
                as_cuda(b_data, "b_data")?,
                as_cuda(b_scales_fp16, "b_scales_fp16")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.gemv_q4_0_nt_bf16(
                as_hip(a, "a")?,
                as_hip(b_data, "b_data")?,
                as_hip(b_scales_fp16, "b_scales_fp16")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("gemv_q4_0_nt_bf16 not implemented on Metal".into())),
        }
    }

    /// Block-32 Q4_0 tiled SGEMM (`k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_q4_0_nt_bf16(
        &self,
        a: &ComputeBuffer,
        b_data: &ComputeBuffer,
        b_scales_fp16: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.sgemm_q4_0_nt_bf16(
                as_cuda(a, "a")?,
                as_cuda(b_data, "b_data")?,
                as_cuda(b_scales_fp16, "b_scales_fp16")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.sgemm_q4_0_nt_bf16(
                as_hip(a, "a")?,
                as_hip(b_data, "b_data")?,
                as_hip(b_scales_fp16, "b_scales_fp16")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("sgemm_q4_0_nt_bf16 not implemented on Metal".into())),
        }
    }

    /// Full Q4_0 / SVDQuant linear layer with auto GEMV/SGEMM, optional FWHT, Compact WY, SVD residual, bias, `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q4_0_bf16(
        &self,
        a: &ComputeBuffer,
        b_data: &ComputeBuffer,
        b_scales_fp16: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        fwht_block: usize,
        wy: Option<(&ComputeBuffer, &ComputeBuffer, usize)>,
        svd_uv: Option<(&ComputeBuffer, &ComputeBuffer, usize)>,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                let wy_c = match wy {
                    Some((y, t, wk)) => Some((as_cuda(y, "wy.y")?, as_cuda(t, "wy.t")?, wk)),
                    None => None,
                };
                let svd_c = match svd_uv {
                    Some((u, v, r)) => Some((as_cuda(u, "svd.u")?, as_cuda(v, "svd.v")?, r)),
                    None => None,
                };
                exotic.linear_q4_0_bf16(
                    as_cuda(a, "a")?,
                    as_cuda(b_data, "b_data")?,
                    as_cuda(b_scales_fp16, "b_scales_fp16")?,
                    as_cuda(out, "out")?,
                    m,
                    n,
                    k,
                    fwht_block,
                    wy_c,
                    svd_c,
                    bias.map(|b| as_cuda(b, "bias")).transpose()?,
                    add_c,
                )
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                let wy_h = match wy {
                    Some((y, t, wk)) => Some((as_hip(y, "wy.y")?, as_hip(t, "wy.t")?, wk)),
                    None => None,
                };
                let svd_h = match svd_uv {
                    Some((u, v, r)) => Some((as_hip(u, "svd.u")?, as_hip(v, "svd.v")?, r)),
                    None => None,
                };
                exotic.linear_q4_0_bf16(
                    as_hip(a, "a")?,
                    as_hip(b_data, "b_data")?,
                    as_hip(b_scales_fp16, "b_scales_fp16")?,
                    as_hip(out, "out")?,
                    m,
                    n,
                    k,
                    fwht_block,
                    wy_h,
                    svd_h,
                    bias.map(|b| as_hip(b, "bias")).transpose()?,
                    add_c,
                )
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("linear_q4_0_bf16 not implemented on Metal".into())),
        }
    }

    /// `C[m, n] = [C +] A[m, k] @ B[n, k]^T [+ bias[n]]` in BF16 with FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_bf16_nt(
        &self,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        c: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.sgemm_bf16_nt(
                as_cuda(a, "a")?,
                as_cuda(b, "b")?,
                as_cuda(c, "c")?,
                m,
                n,
                k,
                bias.map(|x| as_cuda(x, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.sgemm_bf16_nt(
                as_hip(a, "a")?,
                as_hip(b, "b")?,
                as_hip(c, "c")?,
                m,
                n,
                k,
                bias.map(|x| as_hip(x, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.sgemm_bf16_nt(
                as_metal(a, "a")?,
                as_metal(b, "b")?,
                as_metal(c, "c")?,
                m,
                n,
                k,
                bias.map(|x| as_metal(x, "bias")).transpose()?,
                add_c,
            ),
        }
    }

    /// `C[m, n] = [C +] A[m, k] @ B[k, n] [+ bias[n]]` in BF16 with FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_bf16_nn(
        &self,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        c: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&ComputeBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.sgemm_bf16_nn(
                as_cuda(a, "a")?,
                as_cuda(b, "b")?,
                as_cuda(c, "c")?,
                m,
                n,
                k,
                bias.map(|x| as_cuda(x, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.sgemm_bf16_nn(
                as_hip(a, "a")?,
                as_hip(b, "b")?,
                as_hip(c, "c")?,
                m,
                n,
                k,
                bias.map(|x| as_hip(x, "bias")).transpose()?,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.sgemm_bf16_nn(
                as_metal(a, "a")?,
                as_metal(b, "b")?,
                as_metal(c, "c")?,
                m,
                n,
                k,
                bias.map(|x| as_metal(x, "bias")).transpose()?,
                add_c,
            ),
        }
    }

    /// In-place scaled accumulate: `dst[i] += scale * src[i]` (BF16).
    pub fn eadd_scaled_bf16(
        &self,
        dst: &ComputeBuffer,
        src: &ComputeBuffer,
        scale: f32,
        total: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                exotic.eadd_scaled_bf16(as_cuda(dst, "dst")?, as_cuda(src, "src")?, scale, total)
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                exotic.eadd_scaled_bf16(as_hip(dst, "dst")?, as_hip(src, "src")?, scale, total)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.eadd_scaled_bf16(as_metal(dst, "dst")?, as_metal(src, "src")?, scale, total)
            }
        }
    }

    /// Column slice: `dst[r, c] = src[r, col_off + c]` (BF16).
    pub fn slice_cols_bf16(
        &self,
        src: &ComputeBuffer,
        rows: usize,
        src_cols: usize,
        col_off: usize,
        dst_cols: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.slice_cols_bf16(
                as_cuda(src, "src")?,
                rows,
                src_cols,
                col_off,
                dst_cols,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.slice_cols_bf16(
                as_hip(src, "src")?,
                rows,
                src_cols,
                col_off,
                dst_cols,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.slice_cols_bf16(
                as_metal(src, "src")?,
                rows,
                src_cols,
                col_off,
                dst_cols,
            )?)),
        }
    }

    /// Column concat: `[a | b]` along columns (BF16).
    pub fn concat_cols_bf16(
        &self,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        rows: usize,
        cols_a: usize,
        cols_b: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.concat_cols_bf16(
                as_cuda(a, "a")?,
                as_cuda(b, "b")?,
                rows,
                cols_a,
                cols_b,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.concat_cols_bf16(
                as_hip(a, "a")?,
                as_hip(b, "b")?,
                rows,
                cols_a,
                cols_b,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                let dst = dev.alloc(rows * (cols_a + cols_b) * 2)?;
                let a_m = as_metal(a, "a")?;
                let b_m = as_metal(b, "b")?;
                let row_dst = (cols_a + cols_b) * 2;
                let row_a = cols_a * 2;
                let row_b = cols_b * 2;
                for r in 0..rows {
                    dev.copy_d2d(&dst, r * row_dst, a_m, r * row_a, row_a)?;
                    dev.copy_d2d(&dst, r * row_dst + row_a, b_m, r * row_b, row_b)?;
                }
                Ok(ComputeBuffer::Metal(dst))
            }
        }
    }

    /// Cast `total` elements from BF16 to FP32 on device.
    pub fn bf16_to_f32(
        &self,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                exotic.bf16_to_f32(as_cuda(src, "src")?, as_cuda(dst, "dst")?, total)
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                exotic.bf16_to_f32(as_hip(src, "src")?, as_hip(dst, "dst")?, total)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.bf16_to_f32(as_metal(src, "src")?, as_metal(dst, "dst")?, total)
            }
        }
    }

    /// Cast `total` elements from FP32 to BF16 (IEEE-754 RNE) on device.
    pub fn f32_to_bf16(
        &self,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                exotic.f32_to_bf16(as_cuda(src, "src")?, as_cuda(dst, "dst")?, total)
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                exotic.f32_to_bf16(as_hip(src, "src")?, as_hip(dst, "dst")?, total)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.f32_to_bf16(as_metal(src, "src")?, as_metal(dst, "dst")?, total)
            }
        }
    }

    /// Compact WY Householder forward rotation: `X Q^T = X - ((X Y) T^T) Y^T`.
    pub fn compact_wy_apply_bf16(
        &self,
        a: &ComputeBuffer,
        y: &ComputeBuffer,
        t: &ComputeBuffer,
        m: usize,
        d: usize,
        k: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.compact_wy_apply_bf16(
                as_cuda(a, "a")?,
                as_cuda(y, "y")?,
                as_cuda(t, "t")?,
                m,
                d,
                k,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.compact_wy_apply_bf16(
                as_hip(a, "a")?,
                as_hip(y, "y")?,
                as_hip(t, "t")?,
                m,
                d,
                k,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.compact_wy_apply_bf16(
                as_metal(a, "a")?,
                as_metal(y, "y")?,
                as_metal(t, "t")?,
                m,
                d,
                k,
            )?)),
        }
    }

    /// Compact WY Householder inverse rotation: `X Q = X - ((X Y) T) Y^T`.
    pub fn compact_wy_apply_inverse_bf16(
        &self,
        a: &ComputeBuffer,
        y: &ComputeBuffer,
        t: &ComputeBuffer,
        m: usize,
        d: usize,
        k: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                Ok(ComputeBuffer::Cuda(exotic.compact_wy_apply_inverse_bf16(
                    as_cuda(a, "a")?,
                    as_cuda(y, "y")?,
                    as_cuda(t, "t")?,
                    m,
                    d,
                    k,
                )?))
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                Ok(ComputeBuffer::Hip(exotic.compact_wy_apply_inverse_bf16(
                    as_hip(a, "a")?,
                    as_hip(y, "y")?,
                    as_hip(t, "t")?,
                    m,
                    d,
                    k,
                )?))
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => Ok(ComputeBuffer::Metal(dev.compact_wy_apply_inverse_bf16(
                as_metal(a, "a")?,
                as_metal(y, "y")?,
                as_metal(t, "t")?,
                m,
                d,
                k,
            )?)),
        }
    }

    /// Zero-weight-matrix Kerdock MUB ETF sparse-superposition MLP.
    #[allow(clippy::too_many_arguments)]
    pub fn etf_mlp_bf16(
        &self,
        x: &ComputeBuffer,
        sign_masks_u32: &ComputeBuffer,
        gate_scale: &ComputeBuffer,
        gate_bias: &ComputeBuffer,
        out_scale: &ComputeBuffer,
        batch: usize,
        dim: usize,
        num_bases: usize,
        top_k: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.etf_mlp_bf16(
                as_cuda(x, "x")?,
                as_cuda(sign_masks_u32, "sign_masks_u32")?,
                as_cuda(gate_scale, "gate_scale")?,
                as_cuda(gate_bias, "gate_bias")?,
                as_cuda(out_scale, "out_scale")?,
                batch,
                dim,
                num_bases,
                top_k,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.etf_mlp_bf16(
                as_hip(x, "x")?,
                as_hip(sign_masks_u32, "sign_masks_u32")?,
                as_hip(gate_scale, "gate_scale")?,
                as_hip(gate_bias, "gate_bias")?,
                as_hip(out_scale, "out_scale")?,
                batch,
                dim,
                num_bases,
                top_k,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("etf_mlp_bf16 not implemented on Metal".into())),
        }
    }

    /// Precompute and upload `(g_hat, h_hat, twist)` complex `float2` GPU buffers from [`LdrOperator`].
    pub fn upload_ldr_operator(
        &self,
        op: &LdrOperator,
    ) -> Result<(ComputeBuffer, ComputeBuffer, ComputeBuffer), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                let (g, h, t) = exotic.upload_ldr_operator(op)?;
                Ok((ComputeBuffer::Cuda(g), ComputeBuffer::Cuda(h), ComputeBuffer::Cuda(t)))
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                let (g, h, t) = exotic.upload_ldr_operator(op)?;
                Ok((ComputeBuffer::Hip(g), ComputeBuffer::Hip(h), ComputeBuffer::Hip(t)))
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("upload_ldr_operator not implemented on Metal".into())),
        }
    }

    /// Apply a Low-Displacement-Rank (`LDR`) operator in `O(alpha * n log n)`.
    #[allow(clippy::too_many_arguments)]
    pub fn ldr_apply_bf16(
        &self,
        x: &ComputeBuffer,
        g_hat: &ComputeBuffer,
        h_hat: &ComputeBuffer,
        twist: &ComputeBuffer,
        batch: usize,
        n: usize,
        alpha: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ldr_apply_bf16(
                as_cuda(x, "x")?,
                as_cuda(g_hat, "g_hat")?,
                as_cuda(h_hat, "h_hat")?,
                as_cuda(twist, "twist")?,
                batch,
                n,
                alpha,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ldr_apply_bf16(
                as_hip(x, "x")?,
                as_hip(g_hat, "g_hat")?,
                as_hip(h_hat, "h_hat")?,
                as_hip(twist, "twist")?,
                batch,
                n,
                alpha,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("ldr_apply_bf16 not implemented on Metal".into())),
        }
    }

    /// Non-Abelian `SO(d)` Cayley Rotor via Sherman-Morrison-Woodbury.
    pub fn cayley_rotor_apply_bf16(
        &self,
        x: &ComputeBuffer,
        w_uv: &ComputeBuffer,
        m_inv: &ComputeBuffer,
        batch: usize,
        d: usize,
        k2: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.cayley_rotor_apply_bf16(
                as_cuda(x, "x")?,
                as_cuda(w_uv, "w_uv")?,
                as_cuda(m_inv, "m_inv")?,
                batch,
                d,
                k2,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.cayley_rotor_apply_bf16(
                as_hip(x, "x")?,
                as_hip(w_uv, "w_uv")?,
                as_hip(m_inv, "m_inv")?,
                batch,
                d,
                k2,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("cayley_rotor_apply_bf16 not implemented on Metal".into())),
        }
    }

    /// Exact volume-preserving Symplectic `Sp(2n)` Strang-Verlet leapfrog forward step.
    #[allow(clippy::too_many_arguments)]
    pub fn symplectic_block_forward_bf16(
        &self,
        q: &ComputeBuffer,
        p: &ComputeBuffer,
        w_v: &ComputeBuffer,
        b_v: &ComputeBuffer,
        w_t: &ComputeBuffer,
        b_t: &ComputeBuffer,
        batch: usize,
        half_d: usize,
        hidden: usize,
        dt: f32,
        act_kind: u32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.symplectic_block_forward_bf16(
                as_cuda(q, "q")?,
                as_cuda(p, "p")?,
                as_cuda(w_v, "w_v")?,
                as_cuda(b_v, "b_v")?,
                as_cuda(w_t, "w_t")?,
                as_cuda(b_t, "b_t")?,
                batch,
                half_d,
                hidden,
                dt,
                act_kind,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.symplectic_block_forward_bf16(
                as_hip(q, "q")?,
                as_hip(p, "p")?,
                as_hip(w_v, "w_v")?,
                as_hip(b_v, "b_v")?,
                as_hip(w_t, "w_t")?,
                as_hip(b_t, "b_t")?,
                batch,
                half_d,
                hidden,
                dt,
                act_kind,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("symplectic_block_forward_bf16 not implemented on Metal".into())),
        }
    }

    /// Exact analytical inverse of [`Self::symplectic_block_forward_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn symplectic_block_inverse_bf16(
        &self,
        q: &ComputeBuffer,
        p: &ComputeBuffer,
        w_v: &ComputeBuffer,
        b_v: &ComputeBuffer,
        w_t: &ComputeBuffer,
        b_t: &ComputeBuffer,
        batch: usize,
        half_d: usize,
        hidden: usize,
        dt: f32,
        act_kind: u32,
    ) -> Result<(), GpuError> {
        self.symplectic_block_forward_bf16(
            q, p, w_v, b_v, w_t, b_t, batch, half_d, hidden, -dt, act_kind,
        )
    }

    /// FP32 Tropical `(max, +)` matmul.
    pub fn tropical_matmul_nt_f32(
        &self,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.tropical_matmul_nt_f32(
                as_cuda(a, "a")?,
                as_cuda(b, "b")?,
                m,
                n,
                k,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.tropical_matmul_nt_f32(
                as_hip(a, "a")?,
                as_hip(b, "b")?,
                m,
                n,
                k,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("tropical_matmul_nt_f32 not implemented on Metal".into())),
        }
    }

    /// Multiplier-free INT8 tropical `(max, +)` matmul producing `i16` `[m, n]`.
    pub fn tropical_matmul_nt_i8(
        &self,
        a_i8: &ComputeBuffer,
        b_i8: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.tropical_matmul_nt_i8(
                as_cuda(a_i8, "a_i8")?,
                as_cuda(b_i8, "b_i8")?,
                m,
                n,
                k,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.tropical_matmul_nt_i8(
                as_hip(a_i8, "a_i8")?,
                as_hip(b_i8, "b_i8")?,
                m,
                n,
                k,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("tropical_matmul_nt_i8 not implemented on Metal".into())),
        }
    }

    /// Multiplication-free tropical `(max, +)` attention top-`k` candidate routing.
    pub fn tropical_attention_candidates_bf16(
        &self,
        q: &ComputeBuffer,
        k: &ComputeBuffer,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        top_k: usize,
    ) -> Result<Vec<Vec<usize>>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.tropical_attention_candidates_bf16(
                as_cuda(q, "q")?,
                as_cuda(k, "k")?,
                seq_q,
                seq_k,
                head_dim,
                top_k,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.tropical_attention_candidates_bf16(
                as_hip(q, "q")?,
                as_hip(k, "k")?,
                seq_q,
                seq_k,
                head_dim,
                top_k,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.tropical_attention_candidates_bf16(
                as_metal(q, "q")?,
                as_metal(k, "k")?,
                seq_q,
                seq_k,
                head_dim,
                top_k,
            ),
        }
    }

    /// Multi-level Algebraic Multigrid (AMG) 2D V-cycle latent denoiser on `[C, H, W]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn amg_vcycle_denoise_bf16(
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
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.amg_vcycle_denoise_bf16(
                as_cuda(x, "x")?,
                channels,
                height,
                width,
                levels,
                blend,
                pre_smooth,
                post_smooth,
            )?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.amg_vcycle_denoise_bf16(
                as_hip(x, "x")?,
                channels,
                height,
                width,
                levels,
                blend,
                pre_smooth,
                post_smooth,
            )?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("amg_vcycle_denoise_bf16 not implemented on Metal".into())),
        }
    }

    /// Gather `n_rows` rows of width `d` from BF16 `src` by `indices_u32` into `dst`.
    pub fn gather_rows_bf16(
        &self,
        src: &ComputeBuffer,
        indices_u32: &ComputeBuffer,
        dst: &ComputeBuffer,
        n_rows: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.gather_rows_bf16(
                as_cuda(src, "src")?,
                as_cuda(indices_u32, "indices_u32")?,
                as_cuda(dst, "dst")?,
                n_rows,
                d,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.gather_rows_bf16(
                as_hip(src, "src")?,
                as_hip(indices_u32, "indices_u32")?,
                as_hip(dst, "dst")?,
                n_rows,
                d,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.embedding_lookup_bf16(
                as_metal(src, "src")?,
                as_metal(indices_u32, "indices_u32")?,
                as_metal(dst, "dst")?,
                n_rows,
                d,
            ),
        }
    }

    /// Per-row scaled logit shift-exp + row max & row sum.
    #[allow(clippy::too_many_arguments)]
    pub fn row_exp_shift_bf16(
        &self,
        logits: &ComputeBuffer,
        col_bias: Option<&ComputeBuffer>,
        out_exp: &ComputeBuffer,
        row_max: &ComputeBuffer,
        row_sum: &ComputeBuffer,
        rows: usize,
        cols: usize,
        scale: f32,
        normalize: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.row_exp_shift_bf16(
                as_cuda(logits, "logits")?,
                col_bias.map(|b| as_cuda(b, "col_bias")).transpose()?,
                as_cuda(out_exp, "out_exp")?,
                as_cuda(row_max, "row_max")?,
                as_cuda(row_sum, "row_sum")?,
                rows,
                cols,
                scale,
                normalize,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.row_exp_shift_bf16(
                as_hip(logits, "logits")?,
                col_bias.map(|b| as_hip(b, "col_bias")).transpose()?,
                as_hip(out_exp, "out_exp")?,
                as_hip(row_max, "row_max")?,
                as_hip(row_sum, "row_sum")?,
                rows,
                cols,
                scale,
                normalize,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("row_exp_shift_bf16 not implemented on Metal".into())),
        }
    }

    /// Online log-sum-exp merge of `(o_add, m_add, l_add)` into `(o_acc, m_acc, l_acc)`.
    #[allow(clippy::too_many_arguments)]
    pub fn fmm_far_accumulate_bf16(
        &self,
        o_acc: &ComputeBuffer,
        m_acc: &ComputeBuffer,
        l_acc: &ComputeBuffer,
        o_add: &ComputeBuffer,
        m_add: &ComputeBuffer,
        l_add: &ComputeBuffer,
        dst_rows: Option<&ComputeBuffer>,
        n_rows: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.fmm_far_accumulate_bf16(
                as_cuda(o_acc, "o_acc")?,
                as_cuda(m_acc, "m_acc")?,
                as_cuda(l_acc, "l_acc")?,
                as_cuda(o_add, "o_add")?,
                as_cuda(m_add, "m_add")?,
                as_cuda(l_add, "l_add")?,
                dst_rows.map(|b| as_cuda(b, "dst_rows")).transpose()?,
                n_rows,
                d,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.fmm_far_accumulate_bf16(
                as_hip(o_acc, "o_acc")?,
                as_hip(m_acc, "m_acc")?,
                as_hip(l_acc, "l_acc")?,
                as_hip(o_add, "o_add")?,
                as_hip(m_add, "m_add")?,
                as_hip(l_add, "l_add")?,
                dst_rows.map(|b| as_hip(b, "dst_rows")).transpose()?,
                n_rows,
                d,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("fmm_far_accumulate_bf16 not implemented on Metal".into())),
        }
    }

    // ------------------------------------------------------------------------
    // Core NN / Transformer / FlashAttention / CNN Operations (All 29 NN Kernels)
    // ------------------------------------------------------------------------

    /// RMSNorm BF16 (`x == out` in-place allowed; `weight: None` for unit RMSNorm).
    pub fn rms_norm_bf16(
        &self,
        x: &ComputeBuffer,
        weight: Option<&ComputeBuffer>,
        out: &ComputeBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.rms_norm_bf16(
                as_cuda(x, "x")?,
                weight.map(|b| as_cuda(b, "weight")).transpose()?,
                as_cuda(out, "out")?,
                rows,
                dim,
                eps,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.rms_norm_bf16(
                as_hip(x, "x")?,
                weight.map(|b| as_hip(b, "weight")).transpose()?,
                as_hip(out, "out")?,
                rows,
                dim,
                eps,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.rms_norm_bf16(
                as_metal(x, "x")?,
                weight.map(|b| as_metal(b, "weight")).transpose()?,
                as_metal(out, "out")?,
                rows,
                dim,
                eps,
            ),
        }
    }

    /// RMSNorm BF16 with FP32 weight (`x == out` in-place allowed; `weight_f32: None` for unit RMSNorm).
    pub fn rms_norm_wf32_bf16(
        &self,
        x: &ComputeBuffer,
        weight_f32: Option<&ComputeBuffer>,
        out: &ComputeBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.rms_norm_wf32_bf16(
                as_cuda(x, "x")?,
                weight_f32.map(|b| as_cuda(b, "weight_f32")).transpose()?,
                as_cuda(out, "out")?,
                rows,
                dim,
                eps,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.rms_norm_wf32_bf16(
                as_hip(x, "x")?,
                weight_f32.map(|b| as_hip(b, "weight_f32")).transpose()?,
                as_hip(out, "out")?,
                rows,
                dim,
                eps,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.rms_norm_wf32_bf16(
                as_metal(x, "x")?,
                weight_f32.map(|b| as_metal(b, "weight_f32")).transpose()?,
                as_metal(out, "out")?,
                rows,
                dim,
                eps,
            ),
        }
    }

    /// LayerNorm BF16 with optional weight & bias (`x == out` in-place allowed).
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_bf16(
        &self,
        x: &ComputeBuffer,
        weight: Option<&ComputeBuffer>,
        bias: Option<&ComputeBuffer>,
        out: &ComputeBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.layer_norm_bf16(
                as_cuda(x, "x")?,
                weight.map(|b| as_cuda(b, "weight")).transpose()?,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                as_cuda(out, "out")?,
                rows,
                dim,
                eps,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.layer_norm_bf16(
                as_hip(x, "x")?,
                weight.map(|b| as_hip(b, "weight")).transpose()?,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                as_hip(out, "out")?,
                rows,
                dim,
                eps,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.layer_norm_bf16(
                as_metal(x, "x")?,
                weight.map(|b| as_metal(b, "weight")).transpose()?,
                bias.map(|b| as_metal(b, "bias")).transpose()?,
                as_metal(out, "out")?,
                rows,
                dim,
                eps,
            ),
        }
    }

    /// Fused GroupNorm [+ SiLU] BF16 in NCHW `[N, C, HW]` layout (`x == out` allowed).
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_silu_bf16(
        &self,
        x: &ComputeBuffer,
        weight: Option<&ComputeBuffer>,
        bias: Option<&ComputeBuffer>,
        out: &ComputeBuffer,
        n: usize,
        c: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        apply_silu: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.group_norm_silu_bf16(
                as_cuda(x, "x")?,
                weight.map(|b| as_cuda(b, "weight")).transpose()?,
                bias.map(|b| as_cuda(b, "bias")).transpose()?,
                as_cuda(out, "out")?,
                n,
                c,
                hw,
                num_groups,
                eps,
                apply_silu,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.group_norm_silu_bf16(
                as_hip(x, "x")?,
                weight.map(|b| as_hip(b, "weight")).transpose()?,
                bias.map(|b| as_hip(b, "bias")).transpose()?,
                as_hip(out, "out")?,
                n,
                c,
                hw,
                num_groups,
                eps,
                apply_silu,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("group_norm_silu_bf16 not implemented on Metal".into())),
        }
    }

    /// In-place SiLU BF16.
    pub fn silu_bf16(&self, x: &ComputeBuffer, total: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.silu_bf16(as_cuda(x, "x")?, total),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.silu_bf16(as_hip(x, "x")?, total),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.silu_bf16(as_metal(x, "x")?, total),
        }
    }

    /// In-place tanh-approximation GELU BF16.
    pub fn gelu_bf16(&self, x: &ComputeBuffer, total: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.gelu_bf16(as_cuda(x, "x")?, total),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.gelu_bf16(as_hip(x, "x")?, total),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.gelu_bf16(as_metal(x, "x")?, total),
        }
    }

    /// In-place QuickGELU BF16 (`x * sigmoid(1.702 * x)`).
    pub fn quick_gelu_bf16(&self, x: &ComputeBuffer, total: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.quick_gelu_bf16(as_cuda(x, "x")?, total),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.quick_gelu_bf16(as_hip(x, "x")?, total),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.quick_gelu_bf16(as_metal(x, "x")?, total),
        }
    }

    /// Fused SwiGLU BF16: `out = silu(gate) * up`.
    pub fn swiglu_bf16(
        &self,
        gate: &ComputeBuffer,
        up: &ComputeBuffer,
        out: &ComputeBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.swiglu_bf16(
                as_cuda(gate, "gate")?,
                as_cuda(up, "up")?,
                as_cuda(out, "out")?,
                total,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.swiglu_bf16(
                as_hip(gate, "gate")?,
                as_hip(up, "up")?,
                as_hip(out, "out")?,
                total,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.swiglu_bf16(
                as_metal(gate, "gate")?,
                as_metal(up, "up")?,
                as_metal(out, "out")?,
                total,
            ),
        }
    }

    /// Split SwiGLU BF16: `gate_up[rows, 2*inter] -> out[rows, inter]`.
    pub fn swiglu_split_bf16(
        &self,
        gate_up: &ComputeBuffer,
        out: &ComputeBuffer,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => {
                nn.swiglu_split_bf16(as_cuda(gate_up, "gate_up")?, as_cuda(out, "out")?, rows, inter)
            }
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => {
                nn.swiglu_split_bf16(as_hip(gate_up, "gate_up")?, as_hip(out, "out")?, rows, inter)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                let g = dev.slice_cols_bf16(as_metal(gate_up, "gate_up")?, rows, inter * 2, 0, inter)?;
                let u = dev.slice_cols_bf16(as_metal(gate_up, "gate_up")?, rows, inter * 2, inter, inter)?;
                dev.swiglu_bf16(&g, &u, as_metal(out, "out")?, rows * inter)
            }
        }
    }

    /// Split GeGLU BF16: `x_gate[rows, 2*inter] -> out[rows, inter] = x * gelu(gate)`.
    pub fn geglu_split_bf16(
        &self,
        x_gate: &ComputeBuffer,
        out: &ComputeBuffer,
        rows: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => {
                nn.geglu_split_bf16(as_cuda(x_gate, "x_gate")?, as_cuda(out, "out")?, rows, inter)
            }
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => {
                nn.geglu_split_bf16(as_hip(x_gate, "x_gate")?, as_hip(out, "out")?, rows, inter)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                let x = dev.slice_cols_bf16(as_metal(x_gate, "x_gate")?, rows, inter * 2, 0, inter)?;
                let g = dev.slice_cols_bf16(as_metal(x_gate, "x_gate")?, rows, inter * 2, inter, inter)?;
                dev.gelu_bf16(&g, rows * inter)?;
                dev.emul_bf16(&x, &g, as_metal(out, "out")?, rows * inter)
            }
        }
    }

    /// Sigmoid gate BF16: `out = x * sigmoid(gate)`.
    pub fn sigmoid_gate_bf16(
        &self,
        x: &ComputeBuffer,
        gate: &ComputeBuffer,
        out: &ComputeBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.sigmoid_gate_bf16(
                as_cuda(x, "x")?,
                as_cuda(gate, "gate")?,
                as_cuda(out, "out")?,
                total,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.sigmoid_gate_bf16(
                as_hip(x, "x")?,
                as_hip(gate, "gate")?,
                as_hip(out, "out")?,
                total,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.sigmoid_gate_bf16(
                as_metal(x, "x")?,
                as_metal(gate, "gate")?,
                as_metal(out, "out")?,
                total,
            ),
        }
    }

    /// 1D RoPE BF16 (`interleaved`: bit0=0 NeoX / 1 interleaved pairs, bit1=0 LH / 1 HL).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_bf16(
        &self,
        x: &ComputeBuffer,
        cos_tab: &ComputeBuffer,
        sin_tab: &ComputeBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        interleaved: u32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.rope_1d_bf16(
                as_cuda(x, "x")?,
                as_cuda(cos_tab, "cos_tab")?,
                as_cuda(sin_tab, "sin_tab")?,
                seq,
                n_heads,
                head_dim,
                pos_offset,
                interleaved,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.rope_1d_bf16(
                as_hip(x, "x")?,
                as_hip(cos_tab, "cos_tab")?,
                as_hip(sin_tab, "sin_tab")?,
                seq,
                n_heads,
                head_dim,
                pos_offset,
                interleaved,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.rope_1d_bf16(
                as_metal(x, "x")?,
                as_metal(cos_tab, "cos_tab")?,
                as_metal(sin_tab, "sin_tab")?,
                seq,
                n_heads,
                head_dim,
                pos_offset,
                interleaved,
            ),
        }
    }

    /// 2D/ND interleaved-pair RoPE BF16 (`cos_sin: [seq, head_dim]` packed `(cos, sin)`,
    /// `layout`: `0=LH`, `1=HL`).
    pub fn rope_2d_pairs_bf16(
        &self,
        x: &ComputeBuffer,
        cos_sin: &ComputeBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        layout: u32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.rope_2d_pairs_bf16(
                as_cuda(x, "x")?,
                as_cuda(cos_sin, "cos_sin")?,
                seq,
                n_heads,
                head_dim,
                layout,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.rope_2d_pairs_bf16(
                as_hip(x, "x")?,
                as_hip(cos_sin, "cos_sin")?,
                seq,
                n_heads,
                head_dim,
                layout,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("rope_2d_pairs_bf16 not implemented on Metal".into())),
        }
    }

    /// General online-softmax GQA FlashAttention BF16 (`head_dim <= 256`, HL layout).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa_bf16(
        &self,
        q: &ComputeBuffer,
        k: &ComputeBuffer,
        v: &ComputeBuffer,
        o: &ComputeBuffer,
        l_q: usize,
        l_kv: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mask_mode: u32,
        causal_offset: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.flash_attention_gqa_bf16(
                as_cuda(q, "q")?,
                as_cuda(k, "k")?,
                as_cuda(v, "v")?,
                as_cuda(o, "o")?,
                l_q,
                l_kv,
                n_q_heads,
                n_kv_heads,
                head_dim,
                scale,
                mask_mode,
                causal_offset,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.flash_attention_gqa_bf16(
                as_hip(q, "q")?,
                as_hip(k, "k")?,
                as_hip(v, "v")?,
                as_hip(o, "o")?,
                l_q,
                l_kv,
                n_q_heads,
                n_kv_heads,
                head_dim,
                scale,
                mask_mode,
                causal_offset,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.flash_attention_gqa_bf16(
                as_metal(q, "q")?,
                as_metal(k, "k")?,
                as_metal(v, "v")?,
                as_metal(o, "o")?,
                l_q,
                l_kv,
                n_q_heads,
                n_kv_heads,
                head_dim,
                scale,
                mask_mode,
                causal_offset,
            ),
        }
    }

    /// Scaled in-place row-wise softmax BF16.
    pub fn softmax_rows_scaled_bf16(
        &self,
        x: &ComputeBuffer,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => {
                nn.softmax_rows_scaled_bf16(as_cuda(x, "x")?, rows, cols, scale)
            }
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => {
                nn.softmax_rows_scaled_bf16(as_hip(x, "x")?, rows, cols, scale)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.softmax_rows_scaled_bf16(as_metal(x, "x")?, rows, cols, scale)
            }
        }
    }

    /// AdaLN modulate rows BF16: `out = x * (1 + scale) + shift`.
    #[allow(clippy::too_many_arguments)]
    pub fn modulate_rows_bf16(
        &self,
        x: &ComputeBuffer,
        shift: Option<&ComputeBuffer>,
        scale: Option<&ComputeBuffer>,
        out: &ComputeBuffer,
        rows: usize,
        dim: usize,
        broadcast_row: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.modulate_rows_bf16(
                as_cuda(x, "x")?,
                shift.map(|b| as_cuda(b, "shift")).transpose()?,
                scale.map(|b| as_cuda(b, "scale")).transpose()?,
                as_cuda(out, "out")?,
                rows,
                dim,
                broadcast_row,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.modulate_rows_bf16(
                as_hip(x, "x")?,
                shift.map(|b| as_hip(b, "shift")).transpose()?,
                scale.map(|b| as_hip(b, "scale")).transpose()?,
                as_hip(out, "out")?,
                rows,
                dim,
                broadcast_row,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("modulate_rows_bf16 not implemented on Metal".into())),
        }
    }

    /// Gated residual add rows BF16: `residual += x * gate`.
    pub fn gate_rows_add_bf16(
        &self,
        residual: &ComputeBuffer,
        x: &ComputeBuffer,
        gate: &ComputeBuffer,
        rows: usize,
        dim: usize,
        broadcast_row: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.gate_rows_add_bf16(
                as_cuda(residual, "residual")?,
                as_cuda(x, "x")?,
                as_cuda(gate, "gate")?,
                rows,
                dim,
                broadcast_row,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.gate_rows_add_bf16(
                as_hip(residual, "residual")?,
                as_hip(x, "x")?,
                as_hip(gate, "gate")?,
                rows,
                dim,
                broadcast_row,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("gate_rows_add_bf16 not implemented on Metal".into())),
        }
    }

    /// Permute LH `[seq, n_heads, head_dim]` -> HL `[n_heads, seq, head_dim]`.
    pub fn permute_lh_to_hl_bf16(
        &self,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.permute_lh_to_hl_bf16(
                as_cuda(src, "src")?,
                as_cuda(dst, "dst")?,
                seq,
                n_heads,
                head_dim,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.permute_lh_to_hl_bf16(
                as_hip(src, "src")?,
                as_hip(dst, "dst")?,
                seq,
                n_heads,
                head_dim,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.permute_lh_to_hl_bf16(
                as_metal(src, "src")?,
                as_metal(dst, "dst")?,
                seq,
                n_heads,
                head_dim,
            ),
        }
    }

    /// Permute HL `[n_heads, seq, head_dim]` -> LH `[seq, n_heads, head_dim]`.
    pub fn permute_hl_to_lh_bf16(
        &self,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.permute_hl_to_lh_bf16(
                as_cuda(src, "src")?,
                as_cuda(dst, "dst")?,
                seq,
                n_heads,
                head_dim,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.permute_hl_to_lh_bf16(
                as_hip(src, "src")?,
                as_hip(dst, "dst")?,
                seq,
                n_heads,
                head_dim,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.permute_hl_to_lh_bf16(
                as_metal(src, "src")?,
                as_metal(dst, "dst")?,
                seq,
                n_heads,
                head_dim,
            ),
        }
    }

    /// Fused 3-way column split: `src[rows, da+db+dc]` -> `a`, `b`, `c`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_3_bf16(
        &self,
        src: &ComputeBuffer,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        c: &ComputeBuffer,
        rows: usize,
        da: usize,
        db: usize,
        dc: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.split_3_bf16(
                as_cuda(src, "src")?,
                as_cuda(a, "a")?,
                as_cuda(b, "b")?,
                as_cuda(c, "c")?,
                rows,
                da,
                db,
                dc,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.split_3_bf16(
                as_hip(src, "src")?,
                as_hip(a, "a")?,
                as_hip(b, "b")?,
                as_hip(c, "c")?,
                rows,
                da,
                db,
                dc,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                let total_cols = da + db + dc;
                let sa = dev.slice_cols_bf16(as_metal(src, "src")?, rows, total_cols, 0, da)?;
                let sb = dev.slice_cols_bf16(as_metal(src, "src")?, rows, total_cols, da, db)?;
                let sc = dev.slice_cols_bf16(as_metal(src, "src")?, rows, total_cols, da + db, dc)?;
                dev.copy_d2d(as_metal(a, "a")?, 0, &sa, 0, rows * da * 2)?;
                dev.copy_d2d(as_metal(b, "b")?, 0, &sb, 0, rows * db * 2)?;
                dev.copy_d2d(as_metal(c, "c")?, 0, &sc, 0, rows * dc * 2)
            }
        }
    }

    /// Add per-column bias to every row: `x[r, c] += bias[c]`.
    pub fn add_bias_rows_bf16(
        &self,
        x: &ComputeBuffer,
        bias: &ComputeBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => {
                nn.add_bias_rows_bf16(as_cuda(x, "x")?, as_cuda(bias, "bias")?, rows, dim)
            }
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => {
                nn.add_bias_rows_bf16(as_hip(x, "x")?, as_hip(bias, "bias")?, rows, dim)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.add_bias_rows_bf16(as_metal(x, "x")?, as_metal(bias, "bias")?, rows, dim)
            }
        }
    }

    /// In-place elementwise add: `dst[i] += src[i]`.
    pub fn eadd_bf16(
        &self,
        dst: &ComputeBuffer,
        src: &ComputeBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.eadd_bf16(as_cuda(dst, "dst")?, as_cuda(src, "src")?, total),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.eadd_bf16(as_hip(dst, "dst")?, as_hip(src, "src")?, total),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.eadd_bf16(as_metal(dst, "dst")?, as_metal(src, "src")?, total),
        }
    }

    /// Elementwise multiply: `out[i] = a[i] * b[i]`.
    pub fn emul_bf16(
        &self,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        out: &ComputeBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => {
                nn.emul_bf16(as_cuda(a, "a")?, as_cuda(b, "b")?, as_cuda(out, "out")?, total)
            }
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => {
                nn.emul_bf16(as_hip(a, "a")?, as_hip(b, "b")?, as_hip(out, "out")?, total)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.emul_bf16(as_metal(a, "a")?, as_metal(b, "b")?, as_metal(out, "out")?, total)
            }
        }
    }

    /// Token embedding table lookup: `out[t, d] = table[token_ids[t], d]`.
    pub fn embedding_lookup_bf16(
        &self,
        table: &ComputeBuffer,
        token_ids: &ComputeBuffer,
        out: &ComputeBuffer,
        seq: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.embedding_lookup_bf16(
                as_cuda(table, "table")?,
                as_cuda(token_ids, "token_ids")?,
                as_cuda(out, "out")?,
                seq,
                dim,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.embedding_lookup_bf16(
                as_hip(table, "table")?,
                as_hip(token_ids, "token_ids")?,
                as_hip(out, "out")?,
                seq,
                dim,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.embedding_lookup_bf16(
                as_metal(table, "table")?,
                as_metal(token_ids, "token_ids")?,
                as_metal(out, "out")?,
                seq,
                dim,
            ),
        }
    }

    /// Zero-sync KV-cache append in HL layout.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_bf16(
        &self,
        src_hl: &ComputeBuffer,
        cache_hl: &ComputeBuffer,
        n_kv_heads: usize,
        src_len: usize,
        cache_max_seq: usize,
        cache_offset: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.kv_cache_append_bf16(
                as_cuda(src_hl, "src_hl")?,
                as_cuda(cache_hl, "cache_hl")?,
                n_kv_heads,
                src_len,
                cache_max_seq,
                cache_offset,
                head_dim,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.kv_cache_append_bf16(
                as_hip(src_hl, "src_hl")?,
                as_hip(cache_hl, "cache_hl")?,
                n_kv_heads,
                src_len,
                cache_max_seq,
                cache_offset,
                head_dim,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.kv_cache_append_bf16(
                as_metal(src_hl, "src_hl")?,
                as_metal(cache_hl, "cache_hl")?,
                n_kv_heads,
                src_len,
                cache_max_seq,
                cache_offset,
                head_dim,
            ),
        }
    }

    /// NHWC im2col BF16 (`col: [N*out_h*out_w, C_in*kH*kW]` in `(ci, ky, kx)` order).
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_nhwc_bf16(
        &self,
        x_nhwc: &ComputeBuffer,
        col: &ComputeBuffer,
        n: usize,
        h: usize,
        w: usize,
        c_in: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        out_h: usize,
        out_w: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.im2col_nhwc_bf16(
                as_cuda(x_nhwc, "x_nhwc")?,
                as_cuda(col, "col")?,
                n,
                h,
                w,
                c_in,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                out_h,
                out_w,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.im2col_nhwc_bf16(
                as_hip(x_nhwc, "x_nhwc")?,
                as_hip(col, "col")?,
                n,
                h,
                w,
                c_in,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                out_h,
                out_w,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("im2col_nhwc_bf16 not implemented on Metal".into())),
        }
    }

    /// Full NCHW 2D convolution BF16 (`x_nchw: [N, C_in, H, W]`, `weight_oihw: [C_out, C_in, kH, kW]`,
    /// optional `bias: [C_out]`) returning `[N, C_out, out_h, out_w]`.
    ///
    /// Composes `nchw_nhwc_convert_bf16` + `im2col_nhwc_bf16` (bypassed automatically for
    /// 1×1 stride-1 pad-0 pointwise convolutions) + `sgemm_bf16_nt` + `nchw_nhwc_convert_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw_bf16(
        &self,
        x_nchw: &ComputeBuffer,
        weight_oihw: &ComputeBuffer,
        bias: Option<&ComputeBuffer>,
        n: usize,
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<ComputeBuffer, GpuError> {
        let (out_h, out_w) = conv2d_output_hw(h, w, kh, kw, stride_h, stride_w, pad_h, pad_w)?;
        if n == 0 || c_out == 0 {
            return self.alloc(0);
        }
        if c_in == 0 {
            return Err(GpuError::InvalidArgument(
                "conv2d_nchw_bf16: c_in must be >= 1".into(),
            ));
        }

        let in_elems = checked_mul_usize(
            checked_mul_usize(n, c_in, "conv2d in n*c")?,
            checked_mul_usize(h, w, "conv2d in h*w")?,
            "conv2d in_elems",
        )?;
        let x_nhwc = self.alloc(checked_mul_usize(in_elems, 2, "conv2d x_nhwc bytes")?)?;
        self.nchw_nhwc_convert_bf16(x_nchw, &x_nhwc, n, c_in, h, w, true)?;

        let m_rows = checked_mul_usize(
            checked_mul_usize(n, out_h, "conv2d n*out_h")?,
            out_w,
            "conv2d m_rows",
        )?;
        let k_col = checked_mul_usize(
            checked_mul_usize(c_in, kh, "conv2d c_in*kh")?,
            kw,
            "conv2d k_col",
        )?;

        let is_pointwise_1x1 =
            kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && pad_h == 0 && pad_w == 0;
        let col_owned = if is_pointwise_1x1 {
            None
        } else {
            let col_elems = checked_mul_usize(m_rows, k_col, "conv2d col_elems")?;
            let col = self.alloc(checked_mul_usize(col_elems, 2, "conv2d col bytes")?)?;
            self.im2col_nhwc_bf16(
                &x_nhwc, &col, n, h, w, c_in, kh, kw, stride_h, stride_w, pad_h, pad_w, out_h,
                out_w,
            )?;
            Some(col)
        };
        let col_ref = col_owned.as_ref().unwrap_or(&x_nhwc);

        let out_elems = checked_mul_usize(m_rows, c_out, "conv2d out_elems")?;
        let out_bytes = checked_mul_usize(out_elems, 2, "conv2d out bytes")?;
        let out_nhwc = self.alloc(out_bytes)?;
        self.sgemm_bf16_nt(col_ref, weight_oihw, &out_nhwc, m_rows, c_out, k_col, bias, false)?;

        let out_nchw = self.alloc(out_bytes)?;
        self.nchw_nhwc_convert_bf16(&out_nhwc, &out_nchw, n, c_out, out_h, out_w, false)?;
        Ok(out_nchw)
    }

    /// Nearest-neighbor 2x upsample in NCHW `[N, C, H, W] -> [N, C, 2H, 2W]`.
    pub fn nearest_upsample_2x_bf16(
        &self,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => {
                nn.nearest_upsample_2x_bf16(as_cuda(src, "src")?, as_cuda(dst, "dst")?, n, c, h, w)
            }
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => {
                nn.nearest_upsample_2x_bf16(as_hip(src, "src")?, as_hip(dst, "dst")?, n, c, h, w)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("nearest_upsample_2x_bf16 not implemented on Metal".into())),
        }
    }

    /// NCHW <-> NHWC conversion BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn nchw_nhwc_convert_bf16(
        &self,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        n: usize,
        c: usize,
        h: usize,
        w: usize,
        to_nhwc: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.nchw_nhwc_convert_bf16(
                as_cuda(src, "src")?,
                as_cuda(dst, "dst")?,
                n,
                c,
                h,
                w,
                to_nhwc,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.nchw_nhwc_convert_bf16(
                as_hip(src, "src")?,
                as_hip(dst, "dst")?,
                n,
                c,
                h,
                w,
                to_nhwc,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("nchw_nhwc_convert_bf16 not implemented on Metal".into())),
        }
    }

    /// NCHW channel concatenation: `a[N, C_a, HW] | b[N, C_b, HW] -> out[N, C_a+C_b, HW]`.
    #[allow(clippy::too_many_arguments)]
    pub fn cat_channels_nchw_bf16(
        &self,
        a: &ComputeBuffer,
        b: &ComputeBuffer,
        out: &ComputeBuffer,
        n: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.cat_channels_nchw_bf16(
                as_cuda(a, "a")?,
                as_cuda(b, "b")?,
                as_cuda(out, "out")?,
                n,
                c_a,
                c_b,
                hw,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.cat_channels_nchw_bf16(
                as_hip(a, "a")?,
                as_hip(b, "b")?,
                as_hip(out, "out")?,
                n,
                c_a,
                c_b,
                hw,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => Err(GpuError::InvalidArgument("cat_channels_nchw_bf16 not implemented on Metal".into())),
        }
    }

    // ------------------------------------------------------------------------
    // DeepSeek-V4.1-Flash Operations (Exact Parity Across Metal, CUDA, HIP)
    // ------------------------------------------------------------------------

    /// Block-scaled OCP FP8 (`E4M3FN`, `[block_r, block_c]` with `UE8M0` or `F32` scales)
    /// linear projection (`Y[m, n] = [Y +] A[m, k] @ W_fp8[n, k]^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_block_bf16(
        &self,
        a: &ComputeBuffer,
        w_fp8: &ComputeBuffer,
        scales: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        block_r: usize,
        block_c: usize,
        scale_is_ue8m0: bool,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.linear_fp8_block_bf16(
                as_cuda(a, "a")?,
                as_cuda(w_fp8, "w_fp8")?,
                as_cuda(scales, "scales")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                block_r,
                block_c,
                scale_is_ue8m0,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.linear_fp8_block_bf16(
                as_hip(a, "a")?,
                as_hip(w_fp8, "w_fp8")?,
                as_hip(scales, "scales")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                block_r,
                block_c,
                scale_is_ue8m0,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.linear_fp8_block_bf16(
                as_metal(a, "a")?,
                as_metal(w_fp8, "w_fp8")?,
                as_metal(scales, "scales")?,
                as_metal(out, "out")?,
                m,
                n,
                k,
                block_r,
                block_c,
                scale_is_ue8m0,
                add_c,
            ),
        }
    }

    /// OCP MXFP4 (`E2M1` packed 2/byte + block-32 `UE8M0` scales) linear projection
    /// (`Y[m, n] = [Y +] A[m, k] @ W_mxfp4[n, k]^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp4_bf16(
        &self,
        a: &ComputeBuffer,
        w_packed: &ComputeBuffer,
        scales_ue8m0: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.linear_mxfp4_bf16(
                as_cuda(a, "a")?,
                as_cuda(w_packed, "w_packed")?,
                as_cuda(scales_ue8m0, "scales_ue8m0")?,
                as_cuda(out, "out")?,
                m,
                n,
                k,
                add_c,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.linear_mxfp4_bf16(
                as_hip(a, "a")?,
                as_hip(w_packed, "w_packed")?,
                as_hip(scales_ue8m0, "scales_ue8m0")?,
                as_hip(out, "out")?,
                m,
                n,
                k,
                add_c,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.linear_mxfp4_bf16(
                as_metal(a, "a")?,
                as_metal(w_packed, "w_packed")?,
                as_metal(scales_ue8m0, "scales_ue8m0")?,
                as_metal(out, "out")?,
                m,
                n,
                k,
                add_c,
            ),
        }
    }

    /// OCP MXFP4 linear projection with optional fused output scale + residual accumulation
    /// (`out += out_scale * (a @ W^T)` on Metal; returns `Ok(false)` if fused scale unsupported).
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_mxfp4_bf16_scaled(
        &self,
        a: &ComputeBuffer,
        w_packed: &ComputeBuffer,
        scales_ue8m0: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
        out_scale: f32,
    ) -> Result<bool, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.linear_mxfp4_bf16_scaled(
                    as_metal(a, "a")?,
                    as_metal(w_packed, "w_packed")?,
                    as_metal(scales_ue8m0, "scales_ue8m0")?,
                    as_metal(out, "out")?,
                    m,
                    n,
                    k,
                    add_c,
                    out_scale,
                )?;
                Ok(true)
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                let _ = (a, w_packed, scales_ue8m0, out, m, n, k, add_c, out_scale);
                Ok(false)
            }
        }
    }

    /// 1-launch fused MXFP4 `gate + up + clamped SwiGLU` on Metal (`1 <= m <= 8`); returns `Ok(false)`
    /// on backends without the fused kernel so callers fall back to separate launches.
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_mxfp4_gate_up_swiglu_bf16(
        &self,
        a: &ComputeBuffer,
        wg_packed: &ComputeBuffer,
        sg_ue8m0: &ComputeBuffer,
        wu_packed: &ComputeBuffer,
        su_ue8m0: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        limit: f32,
    ) -> Result<bool, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) if m <= 8 => {
                dev.linear_mxfp4_gate_up_swiglu_bf16(
                    as_metal(a, "a")?,
                    as_metal(wg_packed, "wg_packed")?,
                    as_metal(sg_ue8m0, "sg_ue8m0")?,
                    as_metal(wu_packed, "wu_packed")?,
                    as_metal(su_ue8m0, "su_ue8m0")?,
                    as_metal(out, "out")?,
                    m,
                    n,
                    k,
                    limit,
                )?;
                Ok(true)
            }
            _ => {
                let _ = (a, wg_packed, sg_ue8m0, wu_packed, su_ue8m0, out, m, n, k, limit);
                Ok(false)
            }
        }
    }

    /// Peak-bandwidth 2.25-bpw `Q2_UE8M0` linear projection with fused `out_scale` + `add_c` (Metal).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q2_ue8m0_bf16_scaled(
        &self,
        a: &ComputeBuffer,
        w_q2: &ComputeBuffer,
        scales_ue8m0: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
        out_scale: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.linear_q2_ue8m0_bf16_scaled(
                as_metal(a, "a")?,
                as_metal(w_q2, "w_q2")?,
                as_metal(scales_ue8m0, "scales_ue8m0")?,
                as_metal(out, "out")?,
                m,
                n,
                k,
                add_c,
                out_scale,
            ),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                let _ = (a, w_q2, scales_ue8m0, out, m, n, k, add_c, out_scale);
                Err(GpuError::InvalidArgument(
                    "linear_q2_ue8m0_bf16_scaled is only supported on Metal".into(),
                ))
            }
        }
    }

    /// 1-launch fused 2.25-bpw `Q2_UE8M0` `gate + up + clamped SwiGLU` for `1 <= m <= 8` (Metal).
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_q2_ue8m0_gate_up_swiglu_bf16(
        &self,
        a: &ComputeBuffer,
        wg_q2: &ComputeBuffer,
        sg_ue8m0: &ComputeBuffer,
        wu_q2: &ComputeBuffer,
        su_ue8m0: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        limit: f32,
    ) -> Result<bool, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) if m <= 8 => {
                dev.linear_q2_ue8m0_gate_up_swiglu_bf16(
                    as_metal(a, "a")?,
                    as_metal(wg_q2, "wg_q2")?,
                    as_metal(sg_ue8m0, "sg_ue8m0")?,
                    as_metal(wu_q2, "wu_q2")?,
                    as_metal(su_ue8m0, "su_ue8m0")?,
                    as_metal(out, "out")?,
                    m,
                    n,
                    k,
                    limit,
                )?;
                Ok(true)
            }
            _ => {
                let _ = (a, wg_q2, sg_ue8m0, wu_q2, su_ue8m0, out, m, n, k, limit);
                Ok(false)
            }
        }
    }

    /// Peak-bandwidth 1.85-bpw 1.58-bit ternary `T158_UE8M0` linear projection with fused `out_scale` + `add_c` (Metal).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_t158_ue8m0_bf16_scaled(
        &self,
        a: &ComputeBuffer,
        w_t158: &ComputeBuffer,
        scales_ue8m0: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
        out_scale: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.linear_t158_ue8m0_bf16_scaled(
                as_metal(a, "a")?,
                as_metal(w_t158, "w_t158")?,
                as_metal(scales_ue8m0, "scales_ue8m0")?,
                as_metal(out, "out")?,
                m,
                n,
                k,
                add_c,
                out_scale,
            ),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                let _ = (a, w_t158, scales_ue8m0, out, m, n, k, add_c, out_scale);
                Err(GpuError::InvalidArgument(
                    "linear_t158_ue8m0_bf16_scaled is only supported on Metal".into(),
                ))
            }
        }
    }

    /// 1-launch fused 1.85-bpw `T158_UE8M0` `gate + up + clamped SwiGLU` for `1 <= m <= 8` (Metal).
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_t158_ue8m0_gate_up_swiglu_bf16(
        &self,
        a: &ComputeBuffer,
        wg_t158: &ComputeBuffer,
        sg_ue8m0: &ComputeBuffer,
        wu_t158: &ComputeBuffer,
        su_ue8m0: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        n: usize,
        k: usize,
        limit: f32,
    ) -> Result<bool, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) if m <= 8 => {
                dev.linear_t158_ue8m0_gate_up_swiglu_bf16(
                    as_metal(a, "a")?,
                    as_metal(wg_t158, "wg_t158")?,
                    as_metal(sg_ue8m0, "sg_ue8m0")?,
                    as_metal(wu_t158, "wu_t158")?,
                    as_metal(su_ue8m0, "su_ue8m0")?,
                    as_metal(out, "out")?,
                    m,
                    n,
                    k,
                    limit,
                )?;
                Ok(true)
            }
            _ => {
                let _ = (a, wg_t158, sg_ue8m0, wu_t158, su_ue8m0, out, m, n, k, limit);
                Ok(false)
            }
        }
    }

    /// Clamped SwiGLU (`out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit, limit)`).
    pub fn swiglu_clamped_bf16(
        &self,
        gate: &ComputeBuffer,
        up: &ComputeBuffer,
        out: &ComputeBuffer,
        total: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.swiglu_clamped_bf16(
                as_cuda(gate, "gate")?,
                as_cuda(up, "up")?,
                as_cuda(out, "out")?,
                total,
                limit,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.swiglu_clamped_bf16(
                as_hip(gate, "gate")?,
                as_hip(up, "up")?,
                as_hip(out, "out")?,
                total,
                limit,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.swiglu_clamped_bf16(
                as_metal(gate, "gate")?,
                as_metal(up, "up")?,
                as_metal(out, "out")?,
                total,
                limit,
            ),
        }
    }

    /// mHC Sinkhorn-Knopp Birkhoff projection + multi-stream pre-read (`h_in = H_pre @ streams`).
    ///
    /// When `h_pre_in` is `Some`, collapses `streams` with `h_pre_in` (DeepSeek-V4.1 shifted
    /// `pre_mix` pipeline) while writing the newly computed `pre` into `h_pre_out` (if `Some`).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_sinkhorn_read_bf16(
        &self,
        streams: &ComputeBuffer,
        raw_mix: &ComputeBuffer,
        h_pre_in: Option<&ComputeBuffer>,
        h_in_out: &ComputeBuffer,
        h_pre_out: Option<&ComputeBuffer>,
        h_post_out: &ComputeBuffer,
        h_res_out: &ComputeBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.mhc_sinkhorn_read_bf16(
                as_cuda(streams, "streams")?,
                as_cuda(raw_mix, "raw_mix")?,
                h_pre_in.map(|b| as_cuda(b, "h_pre_in")).transpose()?,
                as_cuda(h_in_out, "h_in_out")?,
                h_pre_out.map(|b| as_cuda(b, "h_pre_out")).transpose()?,
                as_cuda(h_post_out, "h_post_out")?,
                as_cuda(h_res_out, "h_res_out")?,
                seq,
                hc_mult,
                dim,
                sinkhorn_iters,
                eps,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.mhc_sinkhorn_read_bf16(
                as_hip(streams, "streams")?,
                as_hip(raw_mix, "raw_mix")?,
                h_pre_in.map(|b| as_hip(b, "h_pre_in")).transpose()?,
                as_hip(h_in_out, "h_in_out")?,
                h_pre_out.map(|b| as_hip(b, "h_pre_out")).transpose()?,
                as_hip(h_post_out, "h_post_out")?,
                as_hip(h_res_out, "h_res_out")?,
                seq,
                hc_mult,
                dim,
                sinkhorn_iters,
                eps,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.mhc_sinkhorn_read_bf16(
                as_metal(streams, "streams")?,
                as_metal(raw_mix, "raw_mix")?,
                h_pre_in.map(|b| as_metal(b, "h_pre_in")).transpose()?,
                as_metal(h_in_out, "h_in_out")?,
                h_pre_out.map(|b| as_metal(b, "h_pre_out")).transpose()?,
                as_metal(h_post_out, "h_post_out")?,
                as_metal(h_res_out, "h_res_out")?,
                seq,
                hc_mult,
                dim,
                sinkhorn_iters,
                eps,
            ),
        }
    }

    /// mHC Birkhoff residual stream mixing & sublayer write-back:
    /// `streams_out[s_out] = h_post[s_out] * sublayer_y + sum_{s_in} h_res[s_in, s_out] * streams_in[s_in]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_write_back_bf16(
        &self,
        streams_in: &ComputeBuffer,
        sublayer_y: &ComputeBuffer,
        h_post: &ComputeBuffer,
        h_res: &ComputeBuffer,
        streams_out: &ComputeBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.mhc_write_back_bf16(
                as_cuda(streams_in, "streams_in")?,
                as_cuda(sublayer_y, "sublayer_y")?,
                as_cuda(h_post, "h_post")?,
                as_cuda(h_res, "h_res")?,
                as_cuda(streams_out, "streams_out")?,
                seq,
                hc_mult,
                dim,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.mhc_write_back_bf16(
                as_hip(streams_in, "streams_in")?,
                as_hip(sublayer_y, "sublayer_y")?,
                as_hip(h_post, "h_post")?,
                as_hip(h_res, "h_res")?,
                as_hip(streams_out, "streams_out")?,
                seq,
                hc_mult,
                dim,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.mhc_write_back_bf16(
                as_metal(streams_in, "streams_in")?,
                as_metal(sublayer_y, "sublayer_y")?,
                as_metal(h_post, "h_post")?,
                as_metal(h_res, "h_res")?,
                as_metal(streams_out, "streams_out")?,
                seq,
                hc_mult,
                dim,
            ),
        }
    }

    /// CSA2 dual-source sliding-window + compressed sparse shared-latent attention with `attn_sink`.
    #[allow(clippy::too_many_arguments)]
    pub fn csa2_sparse_attention_bf16(
        &self,
        q: &ComputeBuffer,
        kv_cache: &ComputeBuffer,
        compress_kv: Option<&ComputeBuffer>,
        sparse_indices: Option<&ComputeBuffer>,
        attn_sink: Option<&ComputeBuffer>,
        out: &ComputeBuffer,
        l_q: usize,
        l_kv: usize,
        l_compress: usize,
        num_heads: usize,
        head_dim: usize,
        v_dim: usize,
        causal_offset: usize,
        window_size: usize,
        topk_len: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.csa2_sparse_attention_bf16(
                as_cuda(q, "q")?,
                as_cuda(kv_cache, "kv_cache")?,
                compress_kv.map(|b| as_cuda(b, "compress_kv")).transpose()?,
                sparse_indices.map(|b| as_cuda(b, "sparse_indices")).transpose()?,
                attn_sink.map(|b| as_cuda(b, "attn_sink")).transpose()?,
                as_cuda(out, "out")?,
                l_q,
                l_kv,
                l_compress,
                num_heads,
                head_dim,
                v_dim,
                causal_offset,
                window_size,
                topk_len,
                scale,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.csa2_sparse_attention_bf16(
                as_hip(q, "q")?,
                as_hip(kv_cache, "kv_cache")?,
                compress_kv.map(|b| as_hip(b, "compress_kv")).transpose()?,
                sparse_indices.map(|b| as_hip(b, "sparse_indices")).transpose()?,
                attn_sink.map(|b| as_hip(b, "attn_sink")).transpose()?,
                as_hip(out, "out")?,
                l_q,
                l_kv,
                l_compress,
                num_heads,
                head_dim,
                v_dim,
                causal_offset,
                window_size,
                topk_len,
                scale,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.csa2_sparse_attention_bf16(
                as_metal(q, "q")?,
                as_metal(kv_cache, "kv_cache")?,
                compress_kv.map(|b| as_metal(b, "compress_kv")).transpose()?,
                sparse_indices.map(|b| as_metal(b, "sparse_indices")).transpose()?,
                attn_sink.map(|b| as_metal(b, "attn_sink")).transpose()?,
                as_metal(out, "out")?,
                l_q,
                l_kv,
                l_compress,
                num_heads,
                head_dim,
                v_dim,
                causal_offset,
                window_size,
                topk_len,
                scale,
            ),
        }
    }

    /// Zero-sync fused mHC control projection scale + FP32 static bias conversion (`BF16 -> F32`).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_scale_bias_bf16_to_f32(
        &self,
        raw_bf16: Option<&ComputeBuffer>,
        scale: Option<&ComputeBuffer>,
        base: Option<&ComputeBuffer>,
        out_f32: &ComputeBuffer,
        seq: usize,
        hc_mult: usize,
        scale_mode: u32,
        base_len: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.mhc_scale_bias_bf16_to_f32(
                raw_bf16.map(|b| as_cuda(b, "raw_bf16")).transpose()?,
                scale.map(|b| as_cuda(b, "scale")).transpose()?,
                base.map(|b| as_cuda(b, "base")).transpose()?,
                as_cuda(out_f32, "out_f32")?,
                seq,
                hc_mult,
                scale_mode,
                base_len,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.mhc_scale_bias_bf16_to_f32(
                raw_bf16.map(|b| as_hip(b, "raw_bf16")).transpose()?,
                scale.map(|b| as_hip(b, "scale")).transpose()?,
                base.map(|b| as_hip(b, "base")).transpose()?,
                as_hip(out_f32, "out_f32")?,
                seq,
                hc_mult,
                scale_mode,
                base_len,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.mhc_scale_bias_bf16_to_f32(
                raw_bf16.map(|b| as_metal(b, "raw_bf16")).transpose()?,
                scale.map(|b| as_metal(b, "scale")).transpose()?,
                base.map(|b| as_metal(b, "base")).transpose()?,
                as_metal(out_f32, "out_f32")?,
                seq,
                hc_mult,
                scale_mode,
                base_len,
            ),
        }
    }

    /// 1-launch mHC stream ops BF16:
    /// `mode`: `0=expand(vec->streams)`, `1=collapse_mean(streams->vec)`,
    /// `2=bcast_add_per_tok(streams+=scale*vec[t,d])`, `3=bcast_add_shared(streams+=scale*vec[d])`,
    /// `4=collapse_weighted(vec[t,d]=sum_s weights[t,s]*streams[t,s,d])`,
    /// `5=gated_add_per_stream(streams[t,s,d]+=weights[t,s]*vec[t,d])`.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_stream_ops_bf16(
        &self,
        streams: &ComputeBuffer,
        vec: &ComputeBuffer,
        weights: Option<&ComputeBuffer>,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        mode: u32,
        scale: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.mhc_stream_ops_bf16(
                as_cuda(streams, "streams")?,
                as_cuda(vec, "vec")?,
                weights.map(|b| as_cuda(b, "weights")).transpose()?,
                seq,
                hc_mult,
                dim,
                mode,
                scale,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.mhc_stream_ops_bf16(
                as_hip(streams, "streams")?,
                as_hip(vec, "vec")?,
                weights.map(|b| as_hip(b, "weights")).transpose()?,
                seq,
                hc_mult,
                dim,
                mode,
                scale,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.mhc_stream_ops_bf16(
                as_metal(streams, "streams")?,
                as_metal(vec, "vec")?,
                weights.map(|b| as_metal(b, "weights")).transpose()?,
                seq,
                hc_mult,
                dim,
                mode,
                scale,
            ),
        }
    }

    /// Zero-alloc in-place trailing 1D RoPE on `x[seq, n_heads, head_dim]`.
    /// `flags`: bit 0 = interleaved adjacent pairs (DeepSeek-V4.1), bit 1 = inverse (`-sin`).
    /// `pos_step`: position stride per token (`0` treated as `1`).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_tail_bf16(
        &self,
        x: &ComputeBuffer,
        cos_tab: &ComputeBuffer,
        sin_tab: &ComputeBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        flags: u32,
        pos_step: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.rope_1d_tail_bf16(
                as_cuda(x, "x")?,
                as_cuda(cos_tab, "cos_tab")?,
                as_cuda(sin_tab, "sin_tab")?,
                seq,
                n_heads,
                head_dim,
                rotary_dim,
                pos_offset,
                flags,
                pos_step,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.rope_1d_tail_bf16(
                as_hip(x, "x")?,
                as_hip(cos_tab, "cos_tab")?,
                as_hip(sin_tab, "sin_tab")?,
                seq,
                n_heads,
                head_dim,
                rotary_dim,
                pos_offset,
                flags,
                pos_step,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.rope_1d_tail_bf16(
                as_metal(x, "x")?,
                as_metal(cos_tab, "cos_tab")?,
                as_metal(sin_tab, "sin_tab")?,
                seq,
                n_heads,
                head_dim,
                rotary_dim,
                pos_offset,
                flags,
                pos_step,
            ),
        }
    }

    /// Fused split + clamped SwiGLU: `gate_up[rows, 2*inter] -> out[rows, inter]`.
    pub fn swiglu_clamped_split_bf16(
        &self,
        gate_up: &ComputeBuffer,
        out: &ComputeBuffer,
        rows: usize,
        inter: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.swiglu_clamped_split_bf16(
                as_cuda(gate_up, "gate_up")?,
                as_cuda(out, "out")?,
                rows,
                inter,
                limit,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.swiglu_clamped_split_bf16(
                as_hip(gate_up, "gate_up")?,
                as_hip(out, "out")?,
                rows,
                inter,
                limit,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.swiglu_clamped_split_bf16(
                as_metal(gate_up, "gate_up")?,
                as_metal(out, "out")?,
                rows,
                inter,
                limit,
            ),
        }
    }

    /// 1-launch grouped block-diagonal FP8 `E4M3FN` linear projection (`wo_a` on Apple Metal;
    /// falls back cleanly to per-group slice + FP8 linear on CUDA/HIP).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_block_grouped_bf16(
        &self,
        a: &ComputeBuffer,
        w_fp8: &ComputeBuffer,
        scales: &ComputeBuffer,
        out: &ComputeBuffer,
        m: usize,
        o_groups: usize,
        g_out: usize,
        g_in: usize,
        block_r: usize,
        block_c: usize,
        scale_is_ue8m0: bool,
        add_c: bool,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.linear_fp8_block_grouped_bf16(
                as_metal(a, "a")?,
                as_metal(w_fp8, "w_fp8")?,
                as_metal(scales, "scales")?,
                as_metal(out, "out")?,
                m,
                o_groups,
                g_out,
                g_in,
                block_r,
                block_c,
                scale_is_ue8m0,
                add_c,
            ),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                // Fallback for CUDA/HIP: run each group sequentially via slice + FP8 linear.
                let total_in = o_groups * g_in;
                let total_out = o_groups * g_out;
                let br = block_r.max(1);
                let bc = block_c.max(1);
                let scale_cols = g_in.div_ceil(bc);
                let scale_elem_b = if scale_is_ue8m0 { 1usize } else { 4usize };
                let full_w_row_b = g_in;
                let mut acc_opt: Option<ComputeBuffer> = None;
                for g in 0..o_groups {
                    let gx = self.slice_cols_bf16(a, m, total_in, g * g_in, g_in)?;
                    let w_g = self.alloc(g_out * full_w_row_b)?;
                    self.copy_d2d(&w_g, 0, w_fp8, g * g_out * full_w_row_b, g_out * full_w_row_b)?;
                    let s_rows = g_out.div_ceil(br);
                    let s_g = self.alloc(s_rows * scale_cols * scale_elem_b)?;
                    self.copy_d2d(
                        &s_g,
                        0,
                        scales,
                        (g * g_out / br) * scale_cols * scale_elem_b,
                        s_rows * scale_cols * scale_elem_b,
                    )?;
                    let gy = self.alloc(m * g_out * 2)?;
                    self.linear_fp8_block_bf16(
                        &gx,
                        &w_g,
                        &s_g,
                        &gy,
                        m,
                        g_out,
                        g_in,
                        br,
                        bc,
                        scale_is_ue8m0,
                        false,
                    )?;
                    acc_opt = Some(match acc_opt {
                        None => gy,
                        Some(prev) => self.concat_cols_bf16(&prev, &gy, m, g * g_out, g_out)?,
                    });
                }
                if let Some(acc) = acc_opt {
                    if add_c {
                        self.eadd_bf16(out, &acc, m * total_out)?;
                    } else {
                        self.copy_d2d(out, 0, &acc, 0, m * total_out * 2)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// 1-launch compute-encoder CSA2 KV cache append (`src[seq, src_dim] -> dst[dst_offset.., dst_dim]`).
    pub fn csa2_kv_append_bf16(
        &self,
        src: &ComputeBuffer,
        dst: &ComputeBuffer,
        seq: usize,
        src_dim: usize,
        dst_dim: usize,
        dst_offset: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.csa2_kv_append_bf16(
                as_metal(src, "src")?,
                as_metal(dst, "dst")?,
                seq,
                src_dim,
                dst_dim,
                dst_offset,
            ),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                if src_dim == dst_dim {
                    self.copy_d2d(dst, dst_offset * dst_dim * 2, src, 0, seq * dst_dim * 2)
                } else {
                    let copy_n = src_dim.min(dst_dim);
                    let zeros = self.alloc(dst_dim * 2)?;
                    self.memset_zero(&zeros, dst_dim * 2)?;
                    for t in 0..seq {
                        let off = (dst_offset + t) * dst_dim * 2;
                        self.copy_d2d(dst, off, &zeros, 0, dst_dim * 2)?;
                        self.copy_d2d(dst, off, src, t * src_dim * 2, copy_n * 2)?;
                    }
                    Ok(())
                }
            }
        }
    }

    /// 1-launch zero-sync GPU Engram signed-sqrt RMSNorm gating & residual add on Metal
    /// (returns `Ok(true)` if executed on device, `Ok(false)` if backend requires host fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn try_engram_gate_apply_bf16(
        &self,
        streams: &ComputeBuffer,
        kv: &ComputeBuffer,
        qk_weight: &ComputeBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        clamp_val: f32,
        eps: f32,
    ) -> Result<bool, GpuError> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => {
                dev.engram_gate_apply_bf16(
                    as_metal(streams, "streams")?,
                    as_metal(kv, "kv")?,
                    as_metal(qk_weight, "qk_weight")?,
                    seq,
                    hc_mult,
                    dim,
                    clamp_val,
                    eps,
                )?;
                Ok(true)
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => Ok(false),
        }
    }

    /// Zero-copy page-aligned mmap sub-buffer wrapper on Apple Metal (`None` on discrete GPU backends).
    ///
    /// # Safety
    /// `[aligned_ptr, aligned_ptr + aligned_len)` must remain mapped and valid while `owner` is alive.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn try_wrap_page_aligned_no_copy_multi(
        &self,
        aligned_ptr: *const u8,
        aligned_len: usize,
        slices: &[(usize, usize)],
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<Vec<ComputeBuffer>> {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev
                .wrap_page_aligned_no_copy_multi(aligned_ptr, aligned_len, slices, owner)
                .ok()
                .map(|v| v.into_iter().map(ComputeBuffer::Metal).collect()),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => {
                let _ = (aligned_ptr, aligned_len, slices, owner);
                None
            }
        }
    }
}

// ============================================================================
// Pure-CPU Unit Tests (Zero GPU Execution Required)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn extract_kernel_decl(src: &str, name: &str) -> Option<(String, String)> {
        let needle = format!("void {name}(");
        let pos = src.find(&needle)?;
        let line_start = src[..pos].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let prefix = src[line_start..pos].trim().to_string();
        if !prefix.contains("extern \"C\"") || !prefix.contains("__global__") {
            return None;
        }
        let open_paren = pos + needle.len() - 1;
        let rest = &src[open_paren + 1..];
        let close_rel = rest.find(')')?;
        let raw_params = &rest[..close_rel];
        let normalized = raw_params.split_whitespace().collect::<Vec<_>>().join(" ");
        Some((prefix, normalized))
    }

    #[test]
    fn test_all_29_nn_cuda_and_hip_kernels_match_c_abi_exact() {
        assert_eq!(NN_KERNEL_NAMES.len(), 29);
        let unique: std::collections::HashSet<&str> = NN_KERNEL_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 29, "duplicate entry in NN_KERNEL_NAMES");

        for &name in &NN_KERNEL_NAMES {
            let (cuda_prefix, cuda_params) = extract_kernel_decl(CUDA_NN_KERNELS_CU, name)
                .unwrap_or_else(|| {
                    panic!("CUDA NN kernel `{name}` missing `extern \"C\" __global__ void {name}(`")
                });
            let (hip_prefix, hip_params) = extract_kernel_decl(HIP_NN_KERNELS_HIP, name)
                .unwrap_or_else(|| {
                    panic!(
                        "HIP NN kernel `{name}` missing `extern \"C\" __global__ __launch_bounds__(256) void {name}(`"
                    )
                });
            assert!(
                cuda_prefix.contains("extern \"C\"") && cuda_prefix.contains("__global__"),
                "unexpected CUDA prefix for `{name}`: {cuda_prefix}"
            );
            assert!(
                hip_prefix.contains("__launch_bounds__(256)"),
                "HIP NN kernel `{name}` must declare `__launch_bounds__(256)`, got `{hip_prefix}`"
            );
            assert_eq!(
                cuda_params, hip_params,
                "CUDA vs HIP C-ABI parameter mismatch for NN kernel `{name}`"
            );
        }
    }

    #[test]
    fn test_nn_full_source_inlining() {
        let cuda_src = cuda_nn_full_source();
        assert!(cuda_src.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(cuda_src.contains("klearu_bf16_to_f32"));
        assert!(cuda_src.contains("block_reduce_sum"));
        assert!(cuda_src.contains("flash_attention_gqa_bf16"));
        assert!(cuda_src.contains("cat_channels_nchw_bf16"));

        let hip_src = hip_nn_full_source();
        assert!(hip_src.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(hip_src.contains("KLEARU_WAVE_SIZE"));
        assert!(hip_src.contains("subwave32_reduce_sum"));
        assert!(hip_src.contains("flash_attention_gqa_bf16"));
        assert!(hip_src.contains("cat_channels_nchw_bf16"));
    }

    #[test]
    fn test_conv2d_output_hw_geometry() {
        assert_eq!(conv2d_output_hw(32, 32, 3, 3, 1, 1, 1, 1).unwrap(), (32, 32));
        assert_eq!(conv2d_output_hw(32, 32, 3, 3, 2, 2, 1, 1).unwrap(), (16, 16));
        assert_eq!(conv2d_output_hw(224, 224, 16, 16, 16, 16, 0, 0).unwrap(), (14, 14));
        assert_eq!(conv2d_output_hw(64, 48, 1, 1, 1, 1, 0, 0).unwrap(), (64, 48));
        assert!(conv2d_output_hw(4, 4, 0, 3, 1, 1, 0, 0).is_err());
        assert!(conv2d_output_hw(4, 4, 3, 3, 0, 1, 0, 0).is_err());
        assert!(conv2d_output_hw(2, 2, 5, 5, 1, 1, 0, 0).is_err());
    }

    #[test]
    fn test_all_12_deepseek_v41_cuda_and_hip_kernels_match_c_abi_exact() {
        use crate::gpu::{
            cuda_deepseek_v41_full_source, hip_deepseek_v41_full_source,
            CUDA_DEEPSEEK_V41_KERNELS_CU, DEEPSEEK_V41_KERNEL_NAMES, HIP_DEEPSEEK_V41_KERNELS_HIP,
        };
        assert_eq!(DEEPSEEK_V41_KERNEL_NAMES.len(), 12);
        for &name in &DEEPSEEK_V41_KERNEL_NAMES {
            let (cuda_prefix, cuda_params) = extract_kernel_decl(CUDA_DEEPSEEK_V41_KERNELS_CU, name)
                .unwrap_or_else(|| panic!("CUDA DeepSeek-V4.1 kernel `{name}` missing"));
            let (hip_prefix, hip_params) = extract_kernel_decl(HIP_DEEPSEEK_V41_KERNELS_HIP, name)
                .unwrap_or_else(|| panic!("HIP DeepSeek-V4.1 kernel `{name}` missing"));
            assert!(cuda_prefix.contains("extern \"C\"") && cuda_prefix.contains("__global__"));
            assert!(
                hip_prefix.contains("__launch_bounds__(256)"),
                "HIP DeepSeek-V4.1 kernel `{name}` must declare __launch_bounds__(256)"
            );
            assert_eq!(
                cuda_params, hip_params,
                "CUDA vs HIP ABI mismatch for DeepSeek-V4.1 kernel `{name}`"
            );
        }
        assert!(cuda_deepseek_v41_full_source().contains("mhc_scale_bias_bf16_to_f32"));
        assert!(hip_deepseek_v41_full_source().contains("subwave32_reduce_sum"));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_compute_device_deepseek_v41_kernels_live_parity() {
        use crate::fp8_mxfp4::{
            mhc_constrain_coefficients, swiglu_clamped_slice, Fp8BlockWeightStore,
            MxFp4WeightStore,
        };

        let dev = ComputeDevice::new_metal(0).expect("Metal device must initialize on macOS");
        assert_eq!(dev.backend_kind(), GpuBackendKind::Metal);

        // 1. FP8 [32, 32] UE8M0 GEMV (m=1) and tiled GEMM (m=20, non-multiple of 16) parity vs CPU
        let (out_f, in_f) = (50, 96);
        let w_f32: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32 * 0.13).sin()) * 1.4)
            .collect();
        let fp8 = Fp8BlockWeightStore::quantize_from_f32(&w_f32, out_f, in_f, 32, 32, true);
        let w_buf = dev.upload_bytes(&fp8.data).unwrap();
        let s_buf = dev.upload_bytes(&fp8.scales.as_le_bytes()).unwrap();

        for m in [1usize, 20usize] {
            let x: Vec<f32> = (0..m * in_f)
                .map(|i| half::bf16::from_f32((i as f32 * 0.17).cos()).to_f32())
                .collect();
            let mut y_cpu = vec![0.0f32; m * out_f];
            fp8.matmul(&x, m, &mut y_cpu, false);

            let x_buf = dev.upload_f32_as_bf16(&x).unwrap();
            let o_buf = dev.alloc(m * out_f * 2).unwrap();
            dev.linear_fp8_block_bf16(&x_buf, &w_buf, &s_buf, &o_buf, m, out_f, in_f, 32, 32, true, false)
                .unwrap();
            let y_gpu = dev.download_bf16_as_f32(&o_buf, m * out_f).unwrap();
            let max_rel = y_cpu
                .iter()
                .zip(y_gpu.iter())
                .map(|(a, b)| (half::bf16::from_f32(*a).to_f32() - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(max_rel < 0.006, "Metal FP8 m={m} max_rel={max_rel}");
        }

        // 2. MXFP4 E2M1 + UE8M0 GEMV (m=1) and tiled GEMM (m=20, non-multiple of 16) parity vs CPU
        let mxfp4 = MxFp4WeightStore::quantize_from_f32(&w_f32, out_f, in_f);
        let p_buf = dev.upload_bytes(&mxfp4.packed).unwrap();
        let ms_buf = dev.upload_bytes(&mxfp4.scales).unwrap();
        for m in [1usize, 20usize] {
            let x: Vec<f32> = (0..m * in_f)
                .map(|i| half::bf16::from_f32((i as f32 * 0.19).sin()).to_f32())
                .collect();
            let mut y_cpu = vec![0.0f32; m * out_f];
            mxfp4.matmul(&x, m, &mut y_cpu, false);

            let x_buf = dev.upload_f32_as_bf16(&x).unwrap();
            let o_buf = dev.alloc(m * out_f * 2).unwrap();
            dev.linear_mxfp4_bf16(&x_buf, &p_buf, &ms_buf, &o_buf, m, out_f, in_f, false)
                .unwrap();
            let y_gpu = dev.download_bf16_as_f32(&o_buf, m * out_f).unwrap();
            let max_rel = y_cpu
                .iter()
                .zip(y_gpu.iter())
                .map(|(a, b)| (half::bf16::from_f32(*a).to_f32() - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(max_rel < 0.006, "Metal MXFP4 m={m} max_rel={max_rel}");
        }

        // 3. Clamped SwiGLU (limit = 10.0)
        let gate = vec![20.0f32, -1.5, 5.0, 12.0];
        let up = vec![30.0f32, -25.0, 2.0, -3.0];
        let mut sw_cpu = vec![0.0f32; 4];
        swiglu_clamped_slice(&gate, &up, &mut sw_cpu, 10.0);
        let g_buf = dev.upload_f32_as_bf16(&gate).unwrap();
        let u_buf = dev.upload_f32_as_bf16(&up).unwrap();
        let o_buf = dev.alloc(8).unwrap();
        dev.swiglu_clamped_bf16(&g_buf, &u_buf, &o_buf, 4, 10.0).unwrap();
        let sw_gpu = dev.download_bf16_as_f32(&o_buf, 4).unwrap();
        for (a, b) in sw_cpu.iter().zip(sw_gpu.iter()) {
            assert!((a - b).abs() < 0.6, "Metal clamped SwiGLU cpu={a} gpu={b}");
        }

        // 4. mHC 4-stream Sinkhorn-Knopp read (with shifted pre_in/pre_out & hc_eps) + Birkhoff write-back
        let (seq, hc_mult, dim) = (2usize, 4usize, 16usize);
        let streams: Vec<f32> = (0..seq * hc_mult * dim).map(|i| (i as f32 * 0.11).sin()).collect();
        let raw_mix: Vec<f32> = (0..seq * 24).map(|i| (i as f32 * 0.23).cos() * 0.8).collect();
        let sub_y: Vec<f32> = (0..seq * dim).map(|i| (i as f32 * 0.31).sin() * 0.5).collect();
        let pre_in_host: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.4, 0.1];

        let s_in = dev.upload_f32_as_bf16(&streams).unwrap();
        let rm_b = dev.upload_f32(&raw_mix).unwrap();
        let pre_in_b = dev.upload_f32(&pre_in_host).unwrap();
        let pre_out_b = dev.alloc(seq * hc_mult * 4).unwrap();
        let h_in_b = dev.alloc(seq * dim * 2).unwrap();
        let hp_b = dev.alloc(seq * hc_mult * 4).unwrap();
        let hr_b = dev.alloc(seq * hc_mult * hc_mult * 4).unwrap();
        dev.mhc_sinkhorn_read_bf16(
            &s_in,
            &rm_b,
            Some(&pre_in_b),
            &h_in_b,
            Some(&pre_out_b),
            &hp_b,
            &hr_b,
            seq,
            hc_mult,
            dim,
            20,
            1e-6,
        )
        .unwrap();
        let h_in_gpu = dev.download_bf16_as_f32(&h_in_b, seq * dim).unwrap();
        let h_pre_gpu = dev.download_f32(&pre_out_b, seq * hc_mult).unwrap();
        let hr_gpu = dev.download_f32(&hr_b, seq * 16).unwrap();

        let y_b = dev.upload_f32_as_bf16(&sub_y).unwrap();
        let s_out = dev.alloc(seq * hc_mult * dim * 2).unwrap();
        dev.mhc_write_back_bf16(&s_in, &y_b, &hp_b, &hr_b, &s_out, seq, hc_mult, dim)
            .unwrap();
        let s_out_gpu = dev.download_bf16_as_f32(&s_out, seq * hc_mult * dim).unwrap();

        for t in 0..seq {
            let mut h_pre = [0.0f32; 4];
            let mut h_post = [0.0f32; 4];
            let mut h_res = [0.0f32; 16];
            mhc_constrain_coefficients(&raw_mix[t * 24..(t + 1) * 24], 4, 20, &mut h_pre, &mut h_post, &mut h_res);
            for s in 0..4 {
                assert!((h_pre[s] - h_pre_gpu[t * 4 + s]).abs() < 1e-5);
            }
            for i in 0..16 {
                assert!((h_res[i] - hr_gpu[t * 16 + i]).abs() < 1e-4);
            }
            for d in 0..dim {
                let mut ref_in = 0.0f32;
                for s in 0..4 {
                    ref_in += pre_in_host[t * 4 + s] * streams[(t * 4 + s) * dim + d];
                }
                assert!((ref_in - h_in_gpu[t * dim + d]).abs() < 0.03);
                for s_out_i in 0..4 {
                    let mut ref_o = h_post[s_out_i] * sub_y[t * dim + d];
                    for s_in_i in 0..4 {
                        // Official hc_post: sum_{s_in} comb[s_in, s_out] * residual[s_in]
                        ref_o += h_res[s_in_i * 4 + s_out_i] * streams[(t * 4 + s_in_i) * dim + d];
                    }
                    assert!((ref_o - s_out_gpu[(t * 4 + s_out_i) * dim + d]).abs() < 0.04);
                }
            }
        }

        // 5. CSA2 dual-source sliding-window + compressed sparse + attn_sink live parity
        let (l_q, l_kv, l_comp, n_heads, hd, vd) = (3usize, 6usize, 3usize, 4usize, 32usize, 32usize);
        let q: Vec<f32> = (0..l_q * n_heads * hd).map(|i| (i as f32 * 0.13).sin() * 0.5).collect();
        let kv: Vec<f32> = (0..l_kv * hd).map(|i| (i as f32 * 0.17).cos() * 0.5).collect();
        let ckv: Vec<f32> = (0..l_comp * hd).map(|i| (i as f32 * 0.29).sin() * 0.4).collect();
        let sp_idx: Vec<i32> = vec![0, 1, 0, 1, 0, 2]; // topk_len = 2 per query
        let sink_h: Vec<f32> = vec![0.5, -0.3, 1.2, 0.0];
        let q_b = dev.upload_f32_as_bf16(&q).unwrap();
        let kv_b = dev.upload_f32_as_bf16(&kv).unwrap();
        let ckv_b = dev.upload_f32_as_bf16(&ckv).unwrap();
        let sp_b = dev.upload_bytes(bytemuck::cast_slice(&sp_idx)).unwrap();
        let sink_b = dev.upload_f32(&sink_h).unwrap();
        let out_b = dev.alloc(l_q * n_heads * vd * 2).unwrap();
        let scale = (hd as f32).sqrt().recip();
        dev.csa2_sparse_attention_bf16(
            &q_b,
            &kv_b,
            Some(&ckv_b),
            Some(&sp_b),
            Some(&sink_b),
            &out_b,
            l_q,
            l_kv,
            l_comp,
            n_heads,
            hd,
            vd,
            3,
            3,
            2,
            scale,
        )
        .unwrap();
        let o_gpu = dev.download_bf16_as_f32(&out_b, l_q * n_heads * vd).unwrap();
        for qi in 0..l_q {
            let max_k = (3 + qi + 1).min(l_kv);
            let start_k = max_k.saturating_sub(3);
            for h in 0..n_heads {
                let qv = &q[(qi * n_heads + h) * hd..(qi * n_heads + h + 1) * hd];
                let mut scores: Vec<(bool, usize, f32)> = Vec::new();
                for ki in start_k..max_k {
                    let kvv = &kv[ki * hd..(ki + 1) * hd];
                    let dot: f32 = qv.iter().zip(kvv.iter()).map(|(a, b)| a * b).sum();
                    scores.push((false, ki, dot * scale));
                }
                for step in 0..2 {
                    let ci = sp_idx[qi * 2 + step] as usize;
                    let kvv = &ckv[ci * hd..(ci + 1) * hd];
                    let dot: f32 = qv.iter().zip(kvv.iter()).map(|(a, b)| a * b).sum();
                    scores.push((true, ci, dot * scale));
                }
                let mx = scores
                    .iter()
                    .map(|s| s.2)
                    .fold(sink_h[h], f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s.2 - mx).exp()).collect();
                let denom: f32 = exps.iter().sum::<f32>() + (sink_h[h] - mx).exp();
                for d in 0..vd {
                    let mut acc = 0.0f32;
                    for (idx, &(is_c, ki, _)) in scores.iter().enumerate() {
                        let v = if is_c { ckv[ki * hd + d] } else { kv[ki * hd + d] };
                        acc += (exps[idx] / denom) * v;
                    }
                    let got = o_gpu[(qi * n_heads + h) * vd + d];
                    assert!((acc - got).abs() < 0.02, "CSA2 dual+sink mismatch cpu={acc} gpu={got}");
                }
            }
        }

        // 6. New fused kernels: mhc_scale_bias, mhc_stream_ops (modes 0..=5), rope_1d_tail (interleaved + inverse), swiglu_clamped_split
        let raw_in: Vec<f32> = (0..seq * 24).map(|i| (i as f32 * 0.27).sin()).collect();
        let sc3 = vec![0.2f32, 0.5, 0.8];
        let base24: Vec<f32> = (0..24).map(|i| (i as f32) * 0.05 - 0.5).collect();
        let raw_b = dev.upload_f32_as_bf16(&raw_in).unwrap();
        let sc_b = dev.upload_f32(&sc3).unwrap();
        let base_b = dev.upload_f32(&base24).unwrap();
        let out_sb = dev.alloc(seq * 24 * 4).unwrap();
        dev.mhc_scale_bias_bf16_to_f32(Some(&raw_b), Some(&sc_b), Some(&base_b), &out_sb, seq, 4, 2, 24)
            .unwrap();
        let got_sb = dev.download_f32(&out_sb, seq * 24).unwrap();
        for t in 0..seq {
            for c in 0..24 {
                let s = if c < 4 { sc3[0] } else if c < 8 { sc3[1] } else { sc3[2] };
                let r = half::bf16::from_f32(raw_in[t * 24 + c]).to_f32();
                let exp = r * s + base24[c];
                assert!((exp - got_sb[t * 24 + c]).abs() < 1e-4);
            }
        }

        // mhc_stream_ops: expand -> bcast_add_per_tok -> bcast_add_shared -> gated_add_per_stream -> collapse_weighted
        let v_in: Vec<f32> = (0..seq * dim).map(|i| (i as f32 * 0.15).cos()).collect();
        let add_tok: Vec<f32> = (0..seq * dim).map(|i| (i as f32 * 0.21).sin() * 0.3).collect();
        let add_sh: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.33).cos() * 0.2).collect();
        let gates_h: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1];
        let v_b = dev.upload_f32_as_bf16(&v_in).unwrap();
        let at_b = dev.upload_f32_as_bf16(&add_tok).unwrap();
        let as_b = dev.upload_f32_as_bf16(&add_sh).unwrap();
        let gates_b = dev.upload_f32(&gates_h).unwrap();
        let st_b = dev.alloc(seq * 4 * dim * 2).unwrap();
        let col_b = dev.alloc(seq * dim * 2).unwrap();
        dev.mhc_stream_ops_bf16(&st_b, &v_b, None, seq, 4, dim, 0, 1.0).unwrap();
        dev.mhc_stream_ops_bf16(&st_b, &at_b, None, seq, 4, dim, 2, 0.5).unwrap();
        dev.mhc_stream_ops_bf16(&st_b, &as_b, None, seq, 4, dim, 3, 2.0).unwrap();
        dev.mhc_stream_ops_bf16(&st_b, &at_b, Some(&gates_b), seq, 4, dim, 5, 1.0).unwrap();
        dev.mhc_stream_ops_bf16(&st_b, &col_b, Some(&pre_in_b), seq, 4, dim, 4, 1.0).unwrap();
        let got_col = dev.download_bf16_as_f32(&col_b, seq * dim).unwrap();
        for t in 0..seq {
            for d in 0..dim {
                let mut exp = 0.0f32;
                for s in 0..4 {
                    let st = v_in[t * dim + d]
                        + (0.5 + gates_h[t * 4 + s]) * add_tok[t * dim + d]
                        + 2.0 * add_sh[d];
                    exp += pre_in_host[t * 4 + s] * st;
                }
                assert!((exp - got_col[t * dim + d]).abs() < 0.03);
            }
        }

        // rope_1d_tail_bf16 in-place interleaved forward + inverse roundtrip (with pos_step = 2)
        let (r_seq, r_heads, r_hd, r_rot, r_off, r_step) = (2usize, 3usize, 16usize, 8usize, 4usize, 2usize);
        let half_r = r_rot / 2;
        let mut cos_t = Vec::new();
        let mut sin_t = Vec::new();
        for pos in 0..(r_off + r_seq * r_step) {
            for i in 0..half_r {
                let ang = (pos as f32) * (10000.0f32).powf(-((2 * i) as f32) / (r_rot as f32));
                cos_t.push(ang.cos());
                sin_t.push(ang.sin());
            }
        }
        let orig_rope: Vec<f32> = (0..r_seq * r_heads * r_hd).map(|i| (i as f32 * 0.19).sin()).collect();
        let mut x_rope = orig_rope.clone();
        let x_rope_b = dev.upload_f32_as_bf16(&x_rope).unwrap();
        let cos_b = dev.upload_f32(&cos_t).unwrap();
        let sin_b = dev.upload_f32(&sin_t).unwrap();
        dev.rope_1d_tail_bf16(&x_rope_b, &cos_b, &sin_b, r_seq, r_heads, r_hd, r_rot, r_off, 1, r_step).unwrap();
        let got_rope = dev.download_bf16_as_f32(&x_rope_b, x_rope.len()).unwrap();
        for t in 0..r_seq {
            for h in 0..r_heads {
                let base = (t * r_heads + h) * r_hd;
                let start = base + (r_hd - r_rot);
                for i in 0..half_r {
                    let c = cos_t[(r_off + t * r_step) * half_r + i];
                    let s = sin_t[(r_off + t * r_step) * half_r + i];
                    let x0 = x_rope[start + 2 * i];
                    let x1 = x_rope[start + 2 * i + 1];
                    x_rope[start + 2 * i] = x0 * c - x1 * s;
                    x_rope[start + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
        for (a, b) in x_rope.iter().zip(got_rope.iter()) {
            assert!((a - b).abs() < 0.02, "rope_1d_tail interleaved mismatch cpu={a} gpu={b}");
        }
        // Inverse interleaved RoPE recovers original vector!
        dev.rope_1d_tail_bf16(&x_rope_b, &cos_b, &sin_b, r_seq, r_heads, r_hd, r_rot, r_off, 3, r_step).unwrap();
        let got_inv = dev.download_bf16_as_f32(&x_rope_b, orig_rope.len()).unwrap();
        for (a, b) in orig_rope.iter().zip(got_inv.iter()) {
            assert!((a - b).abs() < 0.03, "rope_1d_tail inverse mismatch orig={a} inv={b}");
        }

        // swiglu_clamped_split_bf16
        let gu_host = vec![20.0f32, -1.5, 30.0, -25.0, 5.0, 12.0, 2.0, -3.0];
        let gu_b = dev.upload_f32_as_bf16(&gu_host).unwrap();
        let sw_sp_b = dev.alloc(4 * 2).unwrap();
        dev.swiglu_clamped_split_bf16(&gu_b, &sw_sp_b, 2, 2, 10.0).unwrap();
        let got_sp = dev.download_bf16_as_f32(&sw_sp_b, 4).unwrap();
        let mut exp_sp = vec![0.0f32; 4];
        swiglu_clamped_slice(&[20.0, -1.5, 5.0, 12.0], &[30.0, -25.0, 2.0, -3.0], &mut exp_sp, 10.0);
        for (a, b) in exp_sp.iter().zip(got_sp.iter()) {
            assert!((a - b).abs() < 0.6, "swiglu_clamped_split mismatch cpu={a} gpu={b}");
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_wired_residency_mxfp4_fused_and_q2_ue8m0_parity() {
        use crate::fp8_mxfp4::{
            swiglu_clamped_slice, ue8m0_to_f32, Fp8BlockWeightStore, MxFp4WeightStore,
        };

        let dev = ComputeDevice::new_metal(0).expect("open Metal device");

        // 1. Verify Apple Metal 3.2+ wired `MTLResidencySet` lifecycle (alloc_wired -> commit -> drop).
        if dev.supports_wired_residency() {
            let base_wired = dev.wired_memory_bytes();
            assert!(dev.max_wired_memory_bytes() > 0);
            {
                let wb = dev.alloc_wired(256 * 1024).unwrap();
                dev.commit_wired_residency();
                assert!(
                    dev.wired_memory_bytes() >= base_wired + 256 * 1024,
                    "alloc_wired must track wired bytes"
                );
                drop(wb);
            }
            dev.commit_wired_residency();
            assert_eq!(
                dev.wired_memory_bytes(),
                base_wired,
                "dropping wired buffer must release residency accounting cleanly"
            );
        }

        // 2. Fused MXFP4 `gate + up + clamped SwiGLU` & scaled `down_proj` across m = 1, 2, 3, 6, 10!
        let (n, k) = (96usize, 128usize);
        let wg_f32: Vec<f32> = (0..n * k).map(|i| ((i * 7) as f32 * 0.031).sin() * 0.6).collect();
        let wu_f32: Vec<f32> = (0..n * k).map(|i| ((i * 11) as f32 * 0.029).cos() * 0.6).collect();
        let wg_mx = MxFp4WeightStore::quantize_from_f32(&wg_f32, n, k);
        let wu_mx = MxFp4WeightStore::quantize_from_f32(&wu_f32, n, k);
        let wg_p = dev.upload_bytes(&wg_mx.packed).unwrap();
        let wg_s = dev.upload_bytes(&wg_mx.scales).unwrap();
        let wu_p = dev.upload_bytes(&wu_mx.packed).unwrap();
        let wu_s = dev.upload_bytes(&wu_mx.scales).unwrap();

        for m in [1usize, 2, 3, 6, 10] {
            let a_f32: Vec<f32> = (0..m * k).map(|i| ((i * 5 + 3) as f32 * 0.07).sin() * 0.5).collect();
            let a_gpu = dev.upload_f32_as_bf16(&a_f32).unwrap();

            // 2a. Scaled MXFP4 matmul (`add_c = false` and `add_c = true`, `out_scale = 0.75`).
            let mut ref_g = vec![0.0f32; m * n];
            let mut ref_u = vec![0.0f32; m * n];
            for r in 0..m {
                wg_mx.matvec(&a_f32[r * k..(r + 1) * k], &mut ref_g[r * n..(r + 1) * n]);
                wu_mx.matvec(&a_f32[r * k..(r + 1) * k], &mut ref_u[r * n..(r + 1) * n]);
            }
            let out_gpu = dev.alloc(m * n * 2).unwrap();
            assert!(dev
                .try_linear_mxfp4_bf16_scaled(&a_gpu, &wg_p, &wg_s, &out_gpu, m, n, k, false, 0.75)
                .unwrap());
            let got = dev.download_bf16_as_f32(&out_gpu, m * n).unwrap();
            for i in 0..m * n {
                let exp = ref_g[i] * 0.75;
                assert!(
                    (got[i] - exp).abs() < 0.08,
                    "MXFP4 scaled(add=false) m={m} idx={i}: got={} exp={}",
                    got[i],
                    exp
                );
            }
            assert!(dev
                .try_linear_mxfp4_bf16_scaled(&a_gpu, &wu_p, &wu_s, &out_gpu, m, n, k, true, 0.5)
                .unwrap());
            let got_add = dev.download_bf16_as_f32(&out_gpu, m * n).unwrap();
            for i in 0..m * n {
                let exp = ref_g[i] * 0.75 + ref_u[i] * 0.5;
                assert!(
                    (got_add[i] - exp).abs() < 0.12,
                    "MXFP4 scaled(add=true) m={m} idx={i}: got={} exp={}",
                    got_add[i],
                    exp
                );
            }

            // 2b. Fused 1-launch MXFP4 `gate + up + clamped SwiGLU` for m <= 8!
            if m <= 8 {
                let act_gpu = dev.alloc(m * n * 2).unwrap();
                assert!(dev
                    .try_linear_mxfp4_gate_up_swiglu_bf16(
                        &a_gpu, &wg_p, &wg_s, &wu_p, &wu_s, &act_gpu, m, n, k, 10.0,
                    )
                    .unwrap());
                let got_act = dev.download_bf16_as_f32(&act_gpu, m * n).unwrap();
                let mut ref_act = vec![0.0f32; m * n];
                swiglu_clamped_slice(&ref_g, &ref_u, &mut ref_act, 10.0);
                for i in 0..m * n {
                    assert!(
                        (got_act[i] - ref_act[i]).abs() < 0.12,
                        "MXFP4 fused gate+up+swiglu m={m} idx={i}: got={} exp={}",
                        got_act[i],
                        ref_act[i]
                    );
                }
            }
        }

        // 3. All 4 Q2_UE8M0 kernels (`m=1`, `m=2,3,6`, `m=10`, plus fused `gate+up+SwiGLU` `m=1..6`) vs CPU!
        const Q2_LUT: [f32; 4] = [-3.5, -1.0, 1.0, 3.5];
        let packed_cols = k / 4;
        let scale_cols = k / 32;
        let q2g_codes: Vec<u8> = (0..n * packed_cols).map(|i| ((i * 53 + 17) & 0xFF) as u8).collect();
        let q2u_codes: Vec<u8> = (0..n * packed_cols).map(|i| ((i * 97 + 31) & 0xFF) as u8).collect();
        let q2g_scales: Vec<u8> = (0..n * scale_cols).map(|i| 121u8 + (i % 5) as u8).collect();
        let q2u_scales: Vec<u8> = (0..n * scale_cols).map(|i| 120u8 + (i % 5) as u8).collect();

        let q2_matvec_cpu = |codes: &[u8], scales: &[u8], x: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    let s = ue8m0_to_f32(scales[r * scale_cols + (c / 32)]);
                    let byte = codes[r * packed_cols + (c / 4)];
                    let code = ((byte >> ((c & 3) * 2)) & 3) as usize;
                    acc += x[c] * Q2_LUT[code] * s;
                }
                out[r] = acc;
            }
            out
        };

        let q2g_p = dev.upload_bytes(&q2g_codes).unwrap();
        let q2g_s = dev.upload_bytes(&q2g_scales).unwrap();
        let q2u_p = dev.upload_bytes(&q2u_codes).unwrap();
        let q2u_s = dev.upload_bytes(&q2u_scales).unwrap();

        for m in [1usize, 2, 3, 6, 10] {
            let a_f32: Vec<f32> = (0..m * k).map(|i| ((i * 13 + 1) as f32 * 0.05).cos() * 0.4).collect();
            let a_gpu = dev.upload_f32_as_bf16(&a_f32).unwrap();
            let mut ref_g = vec![0.0f32; m * n];
            let mut ref_u = vec![0.0f32; m * n];
            for r in 0..m {
                let row_g = q2_matvec_cpu(&q2g_codes, &q2g_scales, &a_f32[r * k..(r + 1) * k]);
                let row_u = q2_matvec_cpu(&q2u_codes, &q2u_scales, &a_f32[r * k..(r + 1) * k]);
                ref_g[r * n..(r + 1) * n].copy_from_slice(&row_g);
                ref_u[r * n..(r + 1) * n].copy_from_slice(&row_u);
            }

            let out_gpu = dev.alloc(m * n * 2).unwrap();
            dev.linear_q2_ue8m0_bf16_scaled(&a_gpu, &q2g_p, &q2g_s, &out_gpu, m, n, k, false, 1.25)
                .unwrap();
            let got = dev.download_bf16_as_f32(&out_gpu, m * n).unwrap();
            for i in 0..m * n {
                let exp = ref_g[i] * 1.25;
                assert!(
                    (got[i] - exp).abs() < 0.08,
                    "Q2_UE8M0 scaled(add=false) m={m} idx={i}: got={} exp={}",
                    got[i],
                    exp
                );
            }
            dev.linear_q2_ue8m0_bf16_scaled(&a_gpu, &q2u_p, &q2u_s, &out_gpu, m, n, k, true, 0.5)
                .unwrap();
            let got_add = dev.download_bf16_as_f32(&out_gpu, m * n).unwrap();
            for i in 0..m * n {
                let exp = ref_g[i] * 1.25 + ref_u[i] * 0.5;
                assert!(
                    (got_add[i] - exp).abs() < 0.12,
                    "Q2_UE8M0 scaled(add=true) m={m} idx={i}: got={} exp={}",
                    got_add[i],
                    exp
                );
            }
            if m <= 8 {
                let act_gpu = dev.alloc(m * n * 2).unwrap();
                assert!(dev
                    .try_linear_q2_ue8m0_gate_up_swiglu_bf16(
                        &a_gpu, &q2g_p, &q2g_s, &q2u_p, &q2u_s, &act_gpu, m, n, k, 10.0,
                    )
                    .unwrap());
                let got_act = dev.download_bf16_as_f32(&act_gpu, m * n).unwrap();
                let mut ref_act = vec![0.0f32; m * n];
                swiglu_clamped_slice(&ref_g, &ref_u, &mut ref_act, 10.0);
                for i in 0..m * n {
                    assert!(
                        (got_act[i] - ref_act[i]).abs() < 0.12,
                        "Q2_UE8M0 fused gate+up+swiglu m={m} idx={i}: got={} exp={}",
                        got_act[i],
                        ref_act[i]
                    );
                }
            }
        }

        // 4. High-occupancy 8x32x32 FP8 `m = 2..8` kernel parity vs CPU across m = 1, 2, 3, 6, 10!
        let fp8 = Fp8BlockWeightStore::quantize_from_f32(&wg_f32, n, k, 32, 32, true);
        let fp8_w = dev.upload_bytes(&fp8.data).unwrap();
        let fp8_s = dev.upload_bytes(&fp8.scales.as_le_bytes()).unwrap();
        for m in [1usize, 2, 3, 6, 10] {
            let a_f32: Vec<f32> = (0..m * k).map(|i| ((i * 9 + 2) as f32 * 0.06).sin() * 0.5).collect();
            let a_gpu = dev.upload_f32_as_bf16(&a_f32).unwrap();
            let out_gpu = dev.alloc(m * n * 2).unwrap();
            dev.linear_fp8_block_bf16(&a_gpu, &fp8_w, &fp8_s, &out_gpu, m, n, k, 32, 32, true, false)
                .unwrap();
            let got = dev.download_bf16_as_f32(&out_gpu, m * n).unwrap();
            for r in 0..m {
                let mut ref_row = vec![0.0f32; n];
                fp8.matvec(&a_f32[r * k..(r + 1) * k], &mut ref_row);
                for j in 0..n {
                    assert!(
                        (got[r * n + j] - ref_row[j]).abs() < 0.08,
                        "FP8 8x32x32 parity m={m} r={r} j={j}: got={} exp={}",
                        got[r * n + j],
                        ref_row[j]
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "Metal kernel bandwidth microbenchmark for DeepSeek-V4.1 expert/backbone ops"]
    fn bench_metal_ds41_expert_kernels() {
        use std::time::Instant;
        let dev = ComputeDevice::new_metal(0).expect("open Metal");
        dev.set_auto_wire(true);
        let (h, inter) = (5120usize, 2304usize);
        let x6 = dev.alloc_wired(6 * h * 2).unwrap();
        let act6 = dev.alloc_wired(6 * inter * 2).unwrap();
        let out6 = dev.alloc_wired(6 * h * 2).unwrap();
        let out_disjoint: Vec<ComputeBuffer> = (0..6).map(|_| dev.alloc_wired(h * 2).unwrap()).collect();
        let act_disjoint: Vec<ComputeBuffer> = (0..6).map(|_| dev.alloc_wired(inter * 2).unwrap()).collect();

        // Allocate 6 wired MXFP4 experts (6 * 18.8MB = 113MB, exceeds 48MB SLC!)
        let mut mx_exps = Vec::new();
        for _ in 0..6 {
            mx_exps.push((
                dev.alloc_wired(inter * (h / 2)).unwrap(),
                dev.alloc_wired(inter * (h / 32)).unwrap(),
                dev.alloc_wired(inter * (h / 2)).unwrap(),
                dev.alloc_wired(inter * (h / 32)).unwrap(),
                dev.alloc_wired(h * (inter / 2)).unwrap(),
                dev.alloc_wired(h * (inter / 32)).unwrap(),
            ));
        }
        // Allocate 6 wired Q2_UE8M0 experts (6 * 9.95MB = 60MB, exceeds 48MB SLC!)
        let mut q2_exps = Vec::new();
        for _ in 0..6 {
            q2_exps.push((
                dev.alloc_wired(inter * (h / 4)).unwrap(),
                dev.alloc_wired(inter * (h / 32)).unwrap(),
                dev.alloc_wired(inter * (h / 4)).unwrap(),
                dev.alloc_wired(inter * (h / 32)).unwrap(),
                dev.alloc_wired(h * (inter / 4)).unwrap(),
                dev.alloc_wired(h * (inter / 32)).unwrap(),
            ));
        }
        // FP8 5120x5120 (26.2MB)
        let fp8_w = dev.alloc_wired(h * h).unwrap();
        let fp8_s = dev.alloc_wired((h / 32) * (h / 32)).unwrap();
        dev.set_auto_wire(false);
        dev.commit_wired_residency();

        let mx_bytes = (2 * inter * (h / 2 + h / 32) + h * (inter / 2 + inter / 32)) as f64;
        let q2_bytes = (2 * inter * (h / 4 + h / 32) + h * (inter / 4 + inter / 32)) as f64;
        let iters = 40usize;

        // 1. 6 MXFP4 experts m=1, SHARED act+out (current path)
        for _ in 0..5 {
            for e in &mx_exps {
                dev.try_linear_mxfp4_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, 1, inter, h, 10.0).unwrap();
                dev.try_linear_mxfp4_bf16_scaled(&act6, &e.4, &e.5, &out6, 1, h, inter, true, 0.25).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            for e in &mx_exps {
                dev.try_linear_mxfp4_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, 1, inter, h, 10.0).unwrap();
                dev.try_linear_mxfp4_bf16_scaled(&act6, &e.4, &e.5, &out6, 1, h, inter, true, 0.25).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let ms_mx_shared = t0.elapsed().as_secs_f64() * 1e3 / (iters * 6) as f64;
        eprintln!("[bench] MXFP4 m=1 shared(act+out):   {ms_mx_shared:.4} ms/exp ({:.1} GB/s)", mx_bytes / (ms_mx_shared * 1e6));

        // 2. 6 MXFP4 experts m=1, DISJOINT act+out (no inter-expert RAW/WAW!)
        let t0 = Instant::now();
        for _ in 0..iters {
            for (i, e) in mx_exps.iter().enumerate() {
                dev.try_linear_mxfp4_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act_disjoint[i], 1, inter, h, 10.0).unwrap();
            }
            for (i, e) in mx_exps.iter().enumerate() {
                dev.try_linear_mxfp4_bf16_scaled(&act_disjoint[i], &e.4, &e.5, &out_disjoint[i], 1, h, inter, false, 0.25).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let ms_mx_disj = t0.elapsed().as_secs_f64() * 1e3 / (iters * 6) as f64;
        eprintln!("[bench] MXFP4 m=1 disjoint(act+out): {ms_mx_disj:.4} ms/exp ({:.1} GB/s)", mx_bytes / (ms_mx_disj * 1e6));

        // 3. 6 Q2 experts m=1, SHARED act+out
        for _ in 0..5 {
            for e in &q2_exps {
                dev.try_linear_q2_ue8m0_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, 1, inter, h, 10.0).unwrap();
                dev.linear_q2_ue8m0_bf16_scaled(&act6, &e.4, &e.5, &out6, 1, h, inter, true, 0.25).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            for e in &q2_exps {
                dev.try_linear_q2_ue8m0_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, 1, inter, h, 10.0).unwrap();
                dev.linear_q2_ue8m0_bf16_scaled(&act6, &e.4, &e.5, &out6, 1, h, inter, true, 0.25).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let ms_q2_shared = t0.elapsed().as_secs_f64() * 1e3 / (iters * 6) as f64;
        eprintln!("[bench] Q2    m=1 shared(act+out):   {ms_q2_shared:.4} ms/exp ({:.1} GB/s)", q2_bytes / (ms_q2_shared * 1e6));

        // 4. 6 Q2 experts m=1, DISJOINT act+out
        let t0 = Instant::now();
        for _ in 0..iters {
            for (i, e) in q2_exps.iter().enumerate() {
                dev.try_linear_q2_ue8m0_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act_disjoint[i], 1, inter, h, 10.0).unwrap();
            }
            for (i, e) in q2_exps.iter().enumerate() {
                dev.linear_q2_ue8m0_bf16_scaled(&act_disjoint[i], &e.4, &e.5, &out_disjoint[i], 1, h, inter, false, 0.25).unwrap();
            }
        }
        dev.synchronize().unwrap();
        let ms_q2_disj = t0.elapsed().as_secs_f64() * 1e3 / (iters * 6) as f64;
        eprintln!("[bench] Q2    m=1 disjoint(act+out): {ms_q2_disj:.4} ms/exp ({:.1} GB/s)", q2_bytes / (ms_q2_disj * 1e6));

        // 5. Q2 m=2, m=3, m=6 (fused 2-launch!)
        for m in [2usize, 3, 6] {
            for _ in 0..3 {
                for e in &q2_exps {
                    assert!(dev.try_linear_q2_ue8m0_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, m, inter, h, 10.0).unwrap());
                    dev.linear_q2_ue8m0_bf16_scaled(&act6, &e.4, &e.5, &out6, m, h, inter, false, 1.0).unwrap();
                }
            }
            dev.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                for e in &q2_exps {
                    assert!(dev.try_linear_q2_ue8m0_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, m, inter, h, 10.0).unwrap());
                    dev.linear_q2_ue8m0_bf16_scaled(&act6, &e.4, &e.5, &out6, m, h, inter, false, 1.0).unwrap();
                }
            }
            dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters * 6) as f64;
            eprintln!("[bench] Q2    m={m} (2-launch):       {ms:.4} ms/exp ({:.1} GB/s)", q2_bytes / (ms * 1e6));
        }

        // 6. MXFP4 m=2, m=3, m=6 (fused 2-launch!)
        for m in [2usize, 3, 6] {
            for _ in 0..3 {
                for e in &mx_exps {
                    assert!(dev.try_linear_mxfp4_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, m, inter, h, 10.0).unwrap());
                    assert!(dev.try_linear_mxfp4_bf16_scaled(&act6, &e.4, &e.5, &out6, m, h, inter, false, 1.0).unwrap());
                }
            }
            dev.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                for e in &mx_exps {
                    assert!(dev.try_linear_mxfp4_gate_up_swiglu_bf16(&x6, &e.0, &e.1, &e.2, &e.3, &act6, m, inter, h, 10.0).unwrap());
                    assert!(dev.try_linear_mxfp4_bf16_scaled(&act6, &e.4, &e.5, &out6, m, h, inter, false, 1.0).unwrap());
                }
            }
            dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters * 6) as f64;
            eprintln!("[bench] MXFP4 m={m} (2-launch):       {ms:.4} ms/exp ({:.1} GB/s)", mx_bytes / (ms * 1e6));
        }

        // 7. FP8 5120x5120 m=1, m=3, m=6
        for m in [1usize, 3, 6] {
            for _ in 0..3 {
                dev.linear_fp8_block_bf16(&x6, &fp8_w, &fp8_s, &out6, m, h, h, 32, 32, true, false).unwrap();
            }
            dev.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                dev.linear_fp8_block_bf16(&x6, &fp8_w, &fp8_s, &out6, m, h, h, 32, 32, true, false).unwrap();
            }
            dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!("[bench] FP8 5120x5120 m={m}:          {ms:.4} ms ({:.1} GB/s)", (h * h) as f64 / (ms * 1e6));
        }
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    #[test]
    fn test_compute_device_missing_driver_returns_clean_err() {
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            let res = ComputeDevice::auto_detect(0);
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
                    "unexpected ComputeDevice error variant: {e:?}"
                );
            }
        }

        #[cfg(feature = "cuda")]
        {
            let cuda_res = ComputeDevice::new_cuda(0);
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
            let hip_res = ComputeDevice::new_hip(0);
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

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_t158_ue8m0_parity_all_batch_sizes() {
        let Ok(dev) = ComputeDevice::new_metal(0) else {
            return;
        };
        const T158_MAG: f32 = 2.84375;
        let n = 48usize;
        let k = 160usize; // exercises exact 32-lane x 5-trit bursts + block-32 boundary crossings
        let packed_cols = k.div_ceil(5);
        let scale_cols = k.div_ceil(32);

        let mut wg_trits = vec![0i8; n * k];
        let mut wu_trits = vec![0i8; n * k];
        for r in 0..n {
            for c in 0..k {
                wg_trits[r * k + c] = (((r * 17 + c * 31) % 3) as i8) - 1;
                wu_trits[r * k + c] = (((r * 13 + c * 29 + 1) % 3) as i8) - 1;
            }
        }
        let pack_t158 = |trits: &[i8]| -> Vec<u8> {
            let mut out = vec![0u8; n * packed_cols];
            for r in 0..n {
                for bi in 0..packed_cols {
                    let c0 = bi * 5;
                    let mut code = 0u8;
                    let mut pow3 = 1u8;
                    for j in 0..5 {
                        let t = if c0 + j < k { (trits[r * k + c0 + j] + 1) as u8 } else { 1 };
                        code += t * pow3;
                        pow3 *= 3;
                    }
                    out[r * packed_cols + bi] = code;
                }
            }
            out
        };
        let wg_bytes = pack_t158(&wg_trits);
        let wu_bytes = pack_t158(&wu_trits);
        let sg_bytes: Vec<u8> = (0..n * scale_cols).map(|i| 125u8 + (i % 5) as u8).collect();
        let su_bytes: Vec<u8> = (0..n * scale_cols).map(|i| 124u8 + (i % 5) as u8).collect();

        let wg_gpu = dev.upload_bytes(&wg_bytes).unwrap();
        let wu_gpu = dev.upload_bytes(&wu_bytes).unwrap();
        let sg_gpu = dev.upload_bytes(&sg_bytes).unwrap();
        let su_gpu = dev.upload_bytes(&su_bytes).unwrap();

        let ue8m0 = |b: u8| f32::from_bits((b as u32) << 23);

        for &m in &[1usize, 3, 6, 12] {
            let a_f32: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32 * 0.13).sin()) * 0.25)
                .collect();
            let a_gpu = dev.upload_f32_as_bf16(&a_f32).unwrap();
            let out_gpu = dev.alloc(m * n * 2).unwrap();
            let init_out = vec![0.125f32; m * n];
            let init_bf16 = dev.upload_f32_as_bf16(&init_out).unwrap();
            dev.copy_d2d(&out_gpu, 0, &init_bf16, 0, m * n * 2).unwrap();

            let out_scale = 0.75f32;
            dev.linear_t158_ue8m0_bf16_scaled(
                &a_gpu, &wg_gpu, &sg_gpu, &out_gpu, m, n, k, true, out_scale,
            )
            .unwrap();
            let got = dev.download_bf16_as_f32(&out_gpu, m * n).unwrap();

            let mut max_err = 0.0f32;
            for r_m in 0..m {
                for r_n in 0..n {
                    let mut acc = 0.0f32;
                    for c in 0..k {
                        let s = ue8m0(sg_bytes[r_n * scale_cols + (c >> 5)]);
                        acc += a_f32[r_m * k + c] * (wg_trits[r_n * k + c] as f32) * T158_MAG * s;
                    }
                    let exp = init_out[r_m * n + r_n] + acc * out_scale;
                    max_err = max_err.max((got[r_m * n + r_n] - exp).abs());
                }
            }
            assert!(
                max_err < 0.15,
                "T158 linear parity failed for m={m}: max_err={max_err}"
            );

            if m <= 8 {
                let act_gpu = dev.alloc(m * n * 2).unwrap();
                let limit = 10.0f32;
                assert!(
                    dev.try_linear_t158_ue8m0_gate_up_swiglu_bf16(
                        &a_gpu, &wg_gpu, &sg_gpu, &wu_gpu, &su_gpu, &act_gpu, m, n, k, limit,
                    )
                    .unwrap()
                );
                let got_act = dev.download_bf16_as_f32(&act_gpu, m * n).unwrap();
                let mut max_act_err = 0.0f32;
                for r_m in 0..m {
                    for r_n in 0..n {
                        let mut g = 0.0f32;
                        let mut u = 0.0f32;
                        for c in 0..k {
                            let sg = ue8m0(sg_bytes[r_n * scale_cols + (c >> 5)]);
                            let su = ue8m0(su_bytes[r_n * scale_cols + (c >> 5)]);
                            let av = a_f32[r_m * k + c];
                            g += av * (wg_trits[r_n * k + c] as f32) * T158_MAG * sg;
                            u += av * (wu_trits[r_n * k + c] as f32) * T158_MAG * su;
                        }
                        let gc = g.min(limit);
                        let uc = u.clamp(-limit, limit);
                        let exp = (gc / (1.0 + (-gc).exp())) * uc;
                        max_act_err = max_act_err.max((got_act[r_m * n + r_n] - exp).abs());
                    }
                }
                assert!(
                    max_act_err < 0.35,
                    "T158 fused gate+up+swiglu parity failed for m={m}: max_act_err={max_act_err}"
                );
            }
        }
    }
}
