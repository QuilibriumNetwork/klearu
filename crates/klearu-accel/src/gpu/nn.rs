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
use crate::gpu::{checked_u32, GpuBackendKind};
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::ldr::LdrOperator;
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::leech::LeechBits;

#[cfg(feature = "cuda")]
use crate::gpu::cuda::{CuFunction, CudaBuffer, CudaContext, CudaExoticKernels, CudaModule};

#[cfg(feature = "hip")]
use crate::gpu::hip::{HipBuffer, HipContext, HipExoticKernels, HipFunction, HipModuleHandle};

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

#[cfg(any(feature = "cuda", feature = "hip"))]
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
// Unified Enum-Dispatched CUDA + AMD HIP Runtime (`ComputeDevice`, `ComputeBuffer`)
// ============================================================================

/// Unified device buffer wrapping either an NVIDIA [`CudaBuffer`] or an AMD [`HipBuffer`].
#[cfg(any(feature = "cuda", feature = "hip"))]
#[derive(Debug)]
pub enum ComputeBuffer {
    #[cfg(feature = "cuda")]
    Cuda(CudaBuffer),
    #[cfg(feature = "hip")]
    Hip(HipBuffer),
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl ComputeBuffer {
    /// Logical byte length of this device buffer.
    #[inline]
    pub fn len_bytes(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            ComputeBuffer::Cuda(b) => b.len_bytes(),
            #[cfg(feature = "hip")]
            ComputeBuffer::Hip(b) => b.len_bytes(),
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
        }
    }
}

#[cfg(feature = "cuda")]
#[inline]
fn as_cuda<'a>(buf: &'a ComputeBuffer, _label: &str) -> Result<&'a CudaBuffer, GpuError> {
    match buf {
        ComputeBuffer::Cuda(b) => Ok(b),
        #[cfg(feature = "hip")]
        ComputeBuffer::Hip(_) => Err(GpuError::InvalidArgument(format!(
            "buffer `{_label}` belongs to HIP backend, expected CUDA"
        ))),
    }
}

#[cfg(feature = "hip")]
#[inline]
fn as_hip<'a>(buf: &'a ComputeBuffer, _label: &str) -> Result<&'a HipBuffer, GpuError> {
    match buf {
        ComputeBuffer::Hip(b) => Ok(b),
        #[cfg(feature = "cuda")]
        ComputeBuffer::Cuda(_) => Err(GpuError::InvalidArgument(format!(
            "buffer `{_label}` belongs to CUDA backend, expected HIP"
        ))),
    }
}

/// Unified enum-dispatched GPU compute device combining all 27 exotic/quantized kernels
/// and all 29 core NN/Transformer/FlashAttention/CNN kernels across NVIDIA CUDA and AMD HIP.
#[cfg(any(feature = "cuda", feature = "hip"))]
pub enum ComputeDevice {
    #[cfg(feature = "cuda")]
    Cuda {
        exotic: CudaExoticKernels,
        nn: CudaNnKernels,
    },
    #[cfg(feature = "hip")]
    Hip {
        exotic: HipExoticKernels,
        nn: HipNnKernels,
    },
}

#[cfg(any(feature = "cuda", feature = "hip"))]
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
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl ComputeDevice {
    /// Auto-detect and initialize an available GPU compute backend on `device_ordinal`.
    ///
    /// Honors optional `KLEARU_GPU_BACKEND` (`"cuda"` or `"hip"`). Otherwise tries
    /// NVIDIA CUDA first (when enabled), then AMD ROCm HIP (when enabled).
    pub fn auto_detect(device_ordinal: i32) -> Result<Self, GpuError> {
        if let Ok(pref) = std::env::var("KLEARU_GPU_BACKEND") {
            match pref.trim().to_ascii_lowercase().as_str() {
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

    /// Initialize an NVIDIA CUDA device on `device_ordinal` and JIT-compile all 56 kernels.
    #[cfg(feature = "cuda")]
    pub fn new_cuda(device_ordinal: i32) -> Result<Self, GpuError> {
        let ctx = Arc::new(CudaContext::new(device_ordinal)?);
        let exotic = CudaExoticKernels::compile(Arc::clone(&ctx))?;
        let nn = CudaNnKernels::compile(ctx)?;
        Ok(Self::Cuda { exotic, nn })
    }

    /// Initialize an AMD ROCm HIP device on `device_ordinal` and JIT-compile all 56 kernels.
    #[cfg(feature = "hip")]
    pub fn new_hip(device_ordinal: i32) -> Result<Self, GpuError> {
        let ctx = Arc::new(HipContext::new(device_ordinal)?);
        let exotic = HipExoticKernels::compile(Arc::clone(&ctx))?;
        let nn = HipNnKernels::compile(ctx)?;
        Ok(Self::Hip { exotic, nn })
    }

    /// Active backend kind (`GpuBackendKind::Cuda` or `GpuBackendKind::Hip`).
    #[inline]
    pub fn backend_kind(&self) -> GpuBackendKind {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => GpuBackendKind::Cuda,
            #[cfg(feature = "hip")]
            Self::Hip { .. } => GpuBackendKind::Hip,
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
        }
    }

    /// Block until all queued GPU operations on this device complete.
    pub fn synchronize(&self) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().synchronize(),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().synchronize(),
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
        }
    }

    /// Allocate a device buffer and upload raw bytes.
    pub fn upload_bytes(&self, data: &[u8]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_bytes(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_bytes(data)?)),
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
        }
    }

    /// Upload host `f32` slice to device memory.
    pub fn upload_f32(&self, data: &[f32]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_f32(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_f32(data)?)),
        }
    }

    /// Upload host `u32` slice to device memory.
    pub fn upload_u32(&self, data: &[u32]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_u32(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_u32(data)?)),
        }
    }

    /// Upload host `i8` slice to device memory.
    pub fn upload_i8(&self, data: &[i8]) -> Result<ComputeBuffer, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => Ok(ComputeBuffer::Cuda(exotic.ctx().upload_i8(data)?)),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => Ok(ComputeBuffer::Hip(exotic.ctx().upload_i8(data)?)),
        }
    }

    /// Copy `bytes` from device memory into a host `Vec<u8>`.
    pub fn download_bytes(&self, buf: &ComputeBuffer, bytes: usize) -> Result<Vec<u8>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().download_bytes(as_cuda(buf, "buf")?, bytes),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().download_bytes(as_hip(buf, "buf")?, bytes),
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
        }
    }

    /// Download `count` `f32` elements from device memory.
    pub fn download_f32(&self, buf: &ComputeBuffer, count: usize) -> Result<Vec<f32>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().download_f32(as_cuda(buf, "buf")?, count),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().download_f32(as_hip(buf, "buf")?, count),
        }
    }

    /// Download `count` `i16` elements from device memory.
    pub fn download_i16(&self, buf: &ComputeBuffer, count: usize) -> Result<Vec<i16>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().download_i16(as_cuda(buf, "buf")?, count),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().download_i16(as_hip(buf, "buf")?, count),
        }
    }

    /// Zero-fill the first `bytes` bytes of `buf`.
    pub fn memset_zero(&self, buf: &ComputeBuffer, bytes: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => exotic.ctx().memset_zero(as_cuda(buf, "buf")?, bytes),
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => exotic.ctx().memset_zero(as_hip(buf, "buf")?, bytes),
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
        }
    }

    /// In-place SiLU BF16.
    pub fn silu_bf16(&self, x: &ComputeBuffer, total: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.silu_bf16(as_cuda(x, "x")?, total),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.silu_bf16(as_hip(x, "x")?, total),
        }
    }

    /// In-place tanh-approximation GELU BF16.
    pub fn gelu_bf16(&self, x: &ComputeBuffer, total: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.gelu_bf16(as_cuda(x, "x")?, total),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.gelu_bf16(as_hip(x, "x")?, total),
        }
    }

    /// In-place QuickGELU BF16 (`x * sigmoid(1.702 * x)`).
    pub fn quick_gelu_bf16(&self, x: &ComputeBuffer, total: usize) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { nn, .. } => nn.quick_gelu_bf16(as_cuda(x, "x")?, total),
            #[cfg(feature = "hip")]
            Self::Hip { nn, .. } => nn.quick_gelu_bf16(as_hip(x, "x")?, total),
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

    #[cfg(any(feature = "cuda", feature = "hip"))]
    #[test]
    fn test_compute_device_missing_driver_returns_clean_err() {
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
}
