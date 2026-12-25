//! DeepSeek-V4.1-Flash GPU kernels (14 kernels with 1-to-1 ABI parity across CUDA,
//! AMD ROCm HIP, and Apple Metal):
//! - Block-scaled OCP FP8 (`E4M3FN`, `[block_r, block_c]` with `UE8M0` or `F32` scales) GEMV & tiled GEMM
//! - OCP MXFP4 (`E2M1` packed 2/byte + block-32 `UE8M0` scales) GEMV & tiled GEMM
//! - Clamped SwiGLU (`swiglu_clamped_bf16`) & fused split+clamped SwiGLU (`swiglu_clamped_split_bf16`)
//! - Manifold-Constrained Hyper-Connections (mHC) zero-sync control scale/bias, Sinkhorn-Knopp read,
//!   Birkhoff write-back, and 1-launch stream expand/collapse/broadcast-add
//! - Zero-alloc in-place trailing 1D NeoX RoPE (`rope_1d_tail_bf16`)
//! - Compressed Sparse Attention 2 (CSA2) sparse / sliding-window shared-latent attention
//! - 1-launch MoE row gather (`moe_gather_rows_bf16`) & weighted scatter-add (`moe_scatter_add_rows_bf16`)

use crate::gpu::{CUDA_COMMON_CUH, HIP_COMMON_HPP};

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
use crate::gpu::{ComputeBuffer, ComputeDevice, GpuError};

#[cfg(feature = "cuda")]
use crate::gpu::checked_u32;
#[cfg(feature = "cuda")]
use crate::gpu::cuda::{CuFunction, CudaBuffer, CudaContext, CudaModule};

#[cfg(feature = "hip")]
use crate::gpu::checked_u32 as hip_checked_u32;
#[cfg(feature = "hip")]
use crate::gpu::hip::{HipBuffer, HipContext, HipFunction, HipModuleHandle};

#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::gpu::metal::MetalBuffer;

#[cfg(any(feature = "cuda", feature = "hip"))]
use std::ffi::c_void;
#[cfg(any(feature = "cuda", feature = "hip"))]
use std::sync::Arc;

/// Embedded 14 DeepSeek-V4.1 CUDA kernels (`deepseek_v41_kernels.cu`).
pub const CUDA_DEEPSEEK_V41_KERNELS_CU: &str =
    include_str!("../../kernels/cuda/deepseek_v41_kernels.cu");

/// Embedded 14 DeepSeek-V4.1 AMD HIP kernels (`deepseek_v41_kernels.hip`).
pub const HIP_DEEPSEEK_V41_KERNELS_HIP: &str =
    include_str!("../../kernels/hip/deepseek_v41_kernels.hip");

/// Canonical ordered list of the 12 core DeepSeek-V4.1 GPU kernels shared identically across
/// CUDA, AMD ROCm HIP, and Apple Metal.
pub const DEEPSEEK_V41_KERNEL_NAMES: [&str; 12] = [
    "gemv_fp8_block_nt_bf16",
    "gemm_fp8_block_nt_bf16",
    "gemv_mxfp4_nt_bf16",
    "gemm_mxfp4_nt_bf16",
    "swiglu_clamped_bf16",
    "mhc_sinkhorn_read_bf16",
    "mhc_write_back_bf16",
    "csa2_sparse_attention_bf16",
    "mhc_scale_bias_bf16_to_f32",
    "mhc_stream_ops_bf16",
    "rope_1d_tail_bf16",
    "swiglu_clamped_split_bf16",
];

/// Canonical ordered list of the 2 Phase 1A 1-launch MoE gather/scatter-add kernels shared
/// identically across CUDA, AMD ROCm HIP, and Apple Metal.
pub const DEEPSEEK_V41_MOE_KERNEL_NAMES: [&str; 2] = [
    "moe_gather_rows_bf16",
    "moe_scatter_add_rows_bf16",
];

/// Build single-translation-unit NVRTC CUDA source for all 8 DeepSeek-V4.1 kernels.
pub fn cuda_deepseek_v41_full_source() -> String {
    let mut src = String::with_capacity(
        40 + CUDA_COMMON_CUH.len() + CUDA_DEEPSEEK_V41_KERNELS_CU.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(CUDA_COMMON_CUH);
    src.push('\n');
    src.push_str(CUDA_DEEPSEEK_V41_KERNELS_CU);
    src
}

/// Build single-translation-unit HIPRTC HIP source for all 8 DeepSeek-V4.1 kernels.
pub fn hip_deepseek_v41_full_source() -> String {
    let mut src = String::with_capacity(
        40 + HIP_COMMON_HPP.len() + HIP_DEEPSEEK_V41_KERNELS_HIP.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(HIP_COMMON_HPP);
    src.push('\n');
    src.push_str(HIP_DEEPSEEK_V41_KERNELS_HIP);
    src
}

// ============================================================================
// CUDA DeepSeek-V4.1 Kernel Launcher
// ============================================================================

#[cfg(feature = "cuda")]
pub struct CudaDeepseekV41Kernels {
    module: CudaModule,
    gemv_fp8_fn: CuFunction,
    gemm_fp8_fn: CuFunction,
    gemv_mxfp4_fn: CuFunction,
    gemm_mxfp4_fn: CuFunction,
    swiglu_clamped_fn: CuFunction,
    mhc_sinkhorn_read_fn: CuFunction,
    mhc_write_back_fn: CuFunction,
    csa2_sparse_attn_fn: CuFunction,
    mhc_scale_bias_fn: CuFunction,
    mhc_stream_ops_fn: CuFunction,
    rope_1d_tail_fn: CuFunction,
    swiglu_clamped_split_fn: CuFunction,
    moe_gather_rows_fn: CuFunction,
    moe_scatter_add_rows_fn: CuFunction,
}

#[cfg(feature = "cuda")]
unsafe impl Send for CudaDeepseekV41Kernels {}

#[cfg(feature = "cuda")]
unsafe impl Sync for CudaDeepseekV41Kernels {}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for CudaDeepseekV41Kernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDeepseekV41Kernels")
            .field("ctx", self.module.ctx())
            .field(
                "kernel_count",
                &(DEEPSEEK_V41_KERNEL_NAMES.len() + DEEPSEEK_V41_MOE_KERNEL_NAMES.len()),
            )
            .finish()
    }
}

#[cfg(feature = "cuda")]
impl CudaDeepseekV41Kernels {
    pub fn compile(ctx: Arc<CudaContext>) -> Result<Self, GpuError> {
        let src = cuda_deepseek_v41_full_source();
        let module = CudaModule::compile_nvrtc(ctx, &src, "deepseek_v41_kernels.cu")?;
        Ok(Self {
            gemv_fp8_fn: module.get_function("gemv_fp8_block_nt_bf16")?,
            gemm_fp8_fn: module.get_function("gemm_fp8_block_nt_bf16")?,
            gemv_mxfp4_fn: module.get_function("gemv_mxfp4_nt_bf16")?,
            gemm_mxfp4_fn: module.get_function("gemm_mxfp4_nt_bf16")?,
            swiglu_clamped_fn: module.get_function("swiglu_clamped_bf16")?,
            mhc_sinkhorn_read_fn: module.get_function("mhc_sinkhorn_read_bf16")?,
            mhc_write_back_fn: module.get_function("mhc_write_back_bf16")?,
            csa2_sparse_attn_fn: module.get_function("csa2_sparse_attention_bf16")?,
            mhc_scale_bias_fn: module.get_function("mhc_scale_bias_bf16_to_f32")?,
            mhc_stream_ops_fn: module.get_function("mhc_stream_ops_bf16")?,
            rope_1d_tail_fn: module.get_function("rope_1d_tail_bf16")?,
            swiglu_clamped_split_fn: module.get_function("swiglu_clamped_split_bf16")?,
            moe_gather_rows_fn: module.get_function("moe_gather_rows_bf16")?,
            moe_scatter_add_rows_fn: module.get_function("moe_scatter_add_rows_bf16")?,
            module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_block_bf16(
        &self,
        a: &CudaBuffer,
        w_fp8: &CudaBuffer,
        scales: &CudaBuffer,
        out: &CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
        block_r: usize,
        block_c: usize,
        scale_is_ue8m0: bool,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut a_p = a.ptr();
        let mut w_p = w_fp8.ptr();
        let mut s_p = scales.ptr();
        let mut o_p = out.ptr();
        let mut m_u = checked_u32(m, "m")?;
        let mut n_u = checked_u32(n, "n")?;
        let mut k_u = checked_u32(k, "k")?;
        let mut br_u = checked_u32(block_r.max(1), "block_r")?;
        let mut bc_u = checked_u32(block_c.max(1), "block_c")?;
        let mut ue_u: u32 = u32::from(scale_is_ue8m0);
        let mut add_u: u32 = u32::from(add_c);
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut br_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
            &mut ue_u as *mut u32 as *mut c_void,
            &mut add_u as *mut u32 as *mut c_void,
        ];
        if m <= 4 {
            let gx = checked_u32(n.div_ceil(8), "grid_x")?;
            unsafe { self.module.launch(self.gemv_fp8_fn, (gx, m_u, 1), (256, 1, 1), &mut params) }
        } else {
            let gx = checked_u32(n.div_ceil(16), "grid_x")?;
            let gy = checked_u32(m.div_ceil(16), "grid_y")?;
            unsafe { self.module.launch(self.gemm_fp8_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp4_bf16(
        &self,
        a: &CudaBuffer,
        w_packed: &CudaBuffer,
        scales_ue8m0: &CudaBuffer,
        out: &CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut a_p = a.ptr();
        let mut w_p = w_packed.ptr();
        let mut s_p = scales_ue8m0.ptr();
        let mut o_p = out.ptr();
        let mut m_u = checked_u32(m, "m")?;
        let mut n_u = checked_u32(n, "n")?;
        let mut k_u = checked_u32(k, "k")?;
        let mut add_u: u32 = u32::from(add_c);
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut add_u as *mut u32 as *mut c_void,
        ];
        if m <= 4 {
            let gx = checked_u32(n.div_ceil(8), "grid_x")?;
            unsafe { self.module.launch(self.gemv_mxfp4_fn, (gx, m_u, 1), (256, 1, 1), &mut params) }
        } else {
            let gx = checked_u32(n.div_ceil(16), "grid_x")?;
            let gy = checked_u32(m.div_ceil(16), "grid_y")?;
            unsafe { self.module.launch(self.gemm_mxfp4_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
        }
    }

    pub fn swiglu_clamped_bf16(
        &self,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        out: &CudaBuffer,
        total: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut g_p = gate.ptr();
        let mut u_p = up.ptr();
        let mut o_p = out.ptr();
        let mut tot_u = checked_u32(total, "total")?;
        let mut lim_v = limit;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut g_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut tot_u as *mut u32 as *mut c_void,
            &mut lim_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.swiglu_clamped_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_sinkhorn_read_bf16(
        &self,
        streams: &CudaBuffer,
        raw_mix: &CudaBuffer,
        h_pre_in: Option<&CudaBuffer>,
        h_in_out: &CudaBuffer,
        h_pre_out: Option<&CudaBuffer>,
        h_post_out: &CudaBuffer,
        h_res_out: &CudaBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let mut s_p = streams.ptr();
        let mut rm_p = raw_mix.ptr();
        let mut hpi_p = h_pre_in.map_or(0u64, CudaBuffer::ptr);
        let mut hi_p = h_in_out.ptr();
        let mut hpo_p = h_pre_out.map_or(0u64, CudaBuffer::ptr);
        let mut hp_p = h_post_out.ptr();
        let mut hr_p = h_res_out.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut hc_u = checked_u32(hc_mult, "hc_mult")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut it_u = checked_u32(sinkhorn_iters, "sinkhorn_iters")?;
        let mut eps_v = eps;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut rm_p as *mut u64 as *mut c_void,
            &mut hpi_p as *mut u64 as *mut c_void,
            &mut hi_p as *mut u64 as *mut c_void,
            &mut hpo_p as *mut u64 as *mut c_void,
            &mut hp_p as *mut u64 as *mut c_void,
            &mut hr_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut it_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_sinkhorn_read_fn, (seq_u, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_write_back_bf16(
        &self,
        streams_in: &CudaBuffer,
        sublayer_y: &CudaBuffer,
        h_post: &CudaBuffer,
        h_res: &CudaBuffer,
        streams_out: &CudaBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let mut si_p = streams_in.ptr();
        let mut y_p = sublayer_y.ptr();
        let mut hp_p = h_post.ptr();
        let mut hr_p = h_res.ptr();
        let mut so_p = streams_out.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut hc_u = checked_u32(hc_mult, "hc_mult")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut params = [
            &mut si_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut hp_p as *mut u64 as *mut c_void,
            &mut hr_p as *mut u64 as *mut c_void,
            &mut so_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_write_back_fn, (seq_u, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn csa2_sparse_attention_bf16(
        &self,
        q: &CudaBuffer,
        kv_cache: &CudaBuffer,
        compress_kv: Option<&CudaBuffer>,
        sparse_indices: Option<&CudaBuffer>,
        attn_sink: Option<&CudaBuffer>,
        out: &CudaBuffer,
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
        if l_q == 0 || num_heads == 0 {
            return Ok(());
        }
        let mut q_p = q.ptr();
        let mut kv_p = kv_cache.ptr();
        let mut ckv_p = compress_kv.map_or(0u64, CudaBuffer::ptr);
        let mut idx_p = sparse_indices.map_or(0u64, CudaBuffer::ptr);
        let mut sink_p = attn_sink.map_or(0u64, CudaBuffer::ptr);
        let mut o_p = out.ptr();
        let mut lq_u = checked_u32(l_q, "l_q")?;
        let mut lkv_u = checked_u32(l_kv, "l_kv")?;
        let mut lc_u = checked_u32(l_compress, "l_compress")?;
        let mut nh_u = checked_u32(num_heads, "num_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut vd_u = checked_u32(v_dim, "v_dim")?;
        let mut off_u = checked_u32(causal_offset, "causal_offset")?;
        let mut win_u = checked_u32(window_size, "window_size")?;
        let mut tk_u = checked_u32(topk_len, "topk_len")?;
        let mut sc_v = scale;
        let tpg = head_dim.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kv_p as *mut u64 as *mut c_void,
            &mut ckv_p as *mut u64 as *mut c_void,
            &mut idx_p as *mut u64 as *mut c_void,
            &mut sink_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut lq_u as *mut u32 as *mut c_void,
            &mut lkv_u as *mut u32 as *mut c_void,
            &mut lc_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut vd_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut win_u as *mut u32 as *mut c_void,
            &mut tk_u as *mut u32 as *mut c_void,
            &mut sc_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.csa2_sparse_attn_fn, (nh_u, lq_u, 1), (tpg, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_scale_bias_bf16_to_f32(
        &self,
        raw_bf16: Option<&CudaBuffer>,
        scale: Option<&CudaBuffer>,
        base: Option<&CudaBuffer>,
        out_f32: &CudaBuffer,
        seq: usize,
        hc_mult: usize,
        scale_mode: u32,
        base_len: usize,
    ) -> Result<(), GpuError> {
        let mix_dim = 2 * hc_mult + hc_mult * hc_mult;
        let total = seq * mix_dim;
        if total == 0 {
            return Ok(());
        }
        let mut r_p = raw_bf16.map_or(0u64, CudaBuffer::ptr);
        let mut s_p = scale.map_or(0u64, CudaBuffer::ptr);
        let mut b_p = base.map_or(0u64, CudaBuffer::ptr);
        let mut o_p = out_f32.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut hc_u = checked_u32(hc_mult, "hc_mult")?;
        let mut sm_u = scale_mode;
        let mut bl_u = checked_u32(base_len, "base_len")?;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut r_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut sm_u as *mut u32 as *mut c_void,
            &mut bl_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_scale_bias_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_stream_ops_bf16(
        &self,
        streams: &CudaBuffer,
        vec: &CudaBuffer,
        weights: Option<&CudaBuffer>,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        mode: u32,
        scale: f32,
    ) -> Result<(), GpuError> {
        if seq == 0 || hc_mult == 0 || dim == 0 {
            return Ok(());
        }
        let total = if mode == 1 || mode == 4 {
            seq * dim
        } else {
            seq * hc_mult * dim
        };
        let mut st_p = streams.ptr();
        let mut v_p = vec.ptr();
        let mut w_p = weights.map_or(0u64, CudaBuffer::ptr);
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut hc_u = checked_u32(hc_mult, "hc_mult")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let mut mode_u = mode;
        let mut sc_v = scale;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut mode_u as *mut u32 as *mut c_void,
            &mut sc_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_stream_ops_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_tail_bf16(
        &self,
        x: &CudaBuffer,
        cos_tab: &CudaBuffer,
        sin_tab: &CudaBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        flags: u32,
        pos_step: usize,
    ) -> Result<(), GpuError> {
        let half_rot = rotary_dim / 2;
        if seq == 0 || n_heads == 0 || half_rot == 0 || rotary_dim > head_dim {
            return Ok(());
        }
        let total_pairs = seq * n_heads * half_rot;
        let mut x_p = x.ptr();
        let mut c_p = cos_tab.ptr();
        let mut s_p = sin_tab.ptr();
        let mut seq_u = checked_u32(seq, "seq")?;
        let mut nh_u = checked_u32(n_heads, "n_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut rd_u = checked_u32(rotary_dim, "rotary_dim")?;
        let mut off_u = checked_u32(pos_offset, "pos_offset")?;
        let mut flags_u = flags;
        let mut step_u = checked_u32(pos_step, "pos_step")?;
        let gx = checked_u32(total_pairs.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut c_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut rd_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut flags_u as *mut u32 as *mut c_void,
            &mut step_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rope_1d_tail_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    pub fn swiglu_clamped_split_bf16(
        &self,
        gate_up: &CudaBuffer,
        out: &CudaBuffer,
        rows: usize,
        inter: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        let total = rows * inter;
        if total == 0 {
            return Ok(());
        }
        let mut gu_p = gate_up.ptr();
        let mut o_p = out.ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut inter_u = checked_u32(inter, "inter")?;
        let mut lim_v = limit;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut gu_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
            &mut lim_v as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.swiglu_clamped_split_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 1-launch MoE row gather: copies `dst[j, d] = src[row_indices[j], d]` for
    /// `j in 0..count, d in 0..dim` (`src`, `dst`: BF16; `row_indices`: `u32[count]`).
    pub fn moe_gather_rows_bf16(
        &self,
        src: &CudaBuffer,
        row_indices: &CudaBuffer,
        dst: &CudaBuffer,
        count: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if count == 0 || dim == 0 {
            return Ok(());
        }
        let idx_bytes = count.checked_mul(4).ok_or_else(|| {
            GpuError::InvalidArgument("moe_gather_rows_bf16 row_indices byte overflow".into())
        })?;
        let dst_bytes = count
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                GpuError::InvalidArgument("moe_gather_rows_bf16 dst byte overflow".into())
            })?;
        if row_indices.len_bytes() < idx_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_gather_rows_bf16: row_indices len {} < {idx_bytes}",
                row_indices.len_bytes()
            )));
        }
        if dst.len_bytes() < dst_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_gather_rows_bf16: dst len {} < {dst_bytes}",
                dst.len_bytes()
            )));
        }
        let mut s_p = src.ptr();
        let mut idx_p = row_indices.ptr();
        let mut d_p = dst.ptr();
        let mut count_u = checked_u32(count, "count")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let gy = checked_u32(dim.div_ceil(256), "grid_y")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut idx_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut count_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.moe_gather_rows_fn, (count_u, gy, 1), (128, 1, 1), &mut params)
        }
    }

    /// 1-launch MoE weighted row scatter-add: accumulates
    /// `dst[row_indices[j], d] += weights[j] * src[j, d]` for `j in 0..count, d in 0..dim`
    /// (`src`, `dst`: BF16; `row_indices`: `u32[count]`; `weights`: `f32[count]`).
    ///
    /// # Invariant
    /// All entries in `row_indices[0..count]` MUST be unique (within a single MoE expert
    /// group `groups[exp_id]`, each token appears at most once). Every GPU thread `(j, d)`
    /// writes to a distinct `(row_indices[j], d)` element, so no atomics are required.
    pub fn moe_scatter_add_rows_bf16(
        &self,
        src: &CudaBuffer,
        row_indices: &CudaBuffer,
        weights: &CudaBuffer,
        dst: &CudaBuffer,
        count: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if count == 0 || dim == 0 {
            return Ok(());
        }
        let idx_bytes = count.checked_mul(4).ok_or_else(|| {
            GpuError::InvalidArgument("moe_scatter_add_rows_bf16 row_indices byte overflow".into())
        })?;
        let src_bytes = count
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                GpuError::InvalidArgument("moe_scatter_add_rows_bf16 src byte overflow".into())
            })?;
        if src.len_bytes() < src_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_scatter_add_rows_bf16: src len {} < {src_bytes}",
                src.len_bytes()
            )));
        }
        if row_indices.len_bytes() < idx_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_scatter_add_rows_bf16: row_indices len {} < {idx_bytes}",
                row_indices.len_bytes()
            )));
        }
        if weights.len_bytes() < idx_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_scatter_add_rows_bf16: weights len {} < {idx_bytes}",
                weights.len_bytes()
            )));
        }
        let mut s_p = src.ptr();
        let mut idx_p = row_indices.ptr();
        let mut w_p = weights.ptr();
        let mut d_p = dst.ptr();
        let mut count_u = checked_u32(count, "count")?;
        let mut dim_u = checked_u32(dim, "dim")?;
        let gy = checked_u32(dim.div_ceil(256), "grid_y")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut idx_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut count_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.moe_scatter_add_rows_fn,
                (count_u, gy, 1),
                (128, 1, 1),
                &mut params,
            )
        }
    }
}

// ============================================================================
// AMD ROCm HIP DeepSeek-V4.1 Kernel Launcher
// ============================================================================

#[cfg(feature = "hip")]
pub struct HipDeepseekV41Kernels {
    module: HipModuleHandle,
    gemv_fp8_fn: HipFunction,
    gemm_fp8_fn: HipFunction,
    gemv_mxfp4_fn: HipFunction,
    gemm_mxfp4_fn: HipFunction,
    swiglu_clamped_fn: HipFunction,
    mhc_sinkhorn_read_fn: HipFunction,
    mhc_write_back_fn: HipFunction,
    csa2_sparse_attn_fn: HipFunction,
    mhc_scale_bias_fn: HipFunction,
    mhc_stream_ops_fn: HipFunction,
    rope_1d_tail_fn: HipFunction,
    swiglu_clamped_split_fn: HipFunction,
    moe_gather_rows_fn: HipFunction,
    moe_scatter_add_rows_fn: HipFunction,
}

#[cfg(feature = "hip")]
unsafe impl Send for HipDeepseekV41Kernels {}

#[cfg(feature = "hip")]
unsafe impl Sync for HipDeepseekV41Kernels {}

#[cfg(feature = "hip")]
impl std::fmt::Debug for HipDeepseekV41Kernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipDeepseekV41Kernels")
            .field("ctx", self.module.ctx())
            .field(
                "kernel_count",
                &(DEEPSEEK_V41_KERNEL_NAMES.len() + DEEPSEEK_V41_MOE_KERNEL_NAMES.len()),
            )
            .finish()
    }
}

#[cfg(feature = "hip")]
impl HipDeepseekV41Kernels {
    pub fn compile(ctx: Arc<HipContext>) -> Result<Self, GpuError> {
        let src = hip_deepseek_v41_full_source();
        let module = HipModuleHandle::compile_hiprtc(ctx, &src, "deepseek_v41_kernels.hip")?;
        Ok(Self {
            gemv_fp8_fn: module.get_function("gemv_fp8_block_nt_bf16")?,
            gemm_fp8_fn: module.get_function("gemm_fp8_block_nt_bf16")?,
            gemv_mxfp4_fn: module.get_function("gemv_mxfp4_nt_bf16")?,
            gemm_mxfp4_fn: module.get_function("gemm_mxfp4_nt_bf16")?,
            swiglu_clamped_fn: module.get_function("swiglu_clamped_bf16")?,
            mhc_sinkhorn_read_fn: module.get_function("mhc_sinkhorn_read_bf16")?,
            mhc_write_back_fn: module.get_function("mhc_write_back_bf16")?,
            csa2_sparse_attn_fn: module.get_function("csa2_sparse_attention_bf16")?,
            mhc_scale_bias_fn: module.get_function("mhc_scale_bias_bf16_to_f32")?,
            mhc_stream_ops_fn: module.get_function("mhc_stream_ops_bf16")?,
            rope_1d_tail_fn: module.get_function("rope_1d_tail_bf16")?,
            swiglu_clamped_split_fn: module.get_function("swiglu_clamped_split_bf16")?,
            moe_gather_rows_fn: module.get_function("moe_gather_rows_bf16")?,
            moe_scatter_add_rows_fn: module.get_function("moe_scatter_add_rows_bf16")?,
            module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_block_bf16(
        &self,
        a: &HipBuffer,
        w_fp8: &HipBuffer,
        scales: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        block_r: usize,
        block_c: usize,
        scale_is_ue8m0: bool,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut a_p = a.ptr();
        let mut w_p = w_fp8.ptr();
        let mut s_p = scales.ptr();
        let mut o_p = out.ptr();
        let mut m_u = hip_checked_u32(m, "m")?;
        let mut n_u = hip_checked_u32(n, "n")?;
        let mut k_u = hip_checked_u32(k, "k")?;
        let mut br_u = hip_checked_u32(block_r.max(1), "block_r")?;
        let mut bc_u = hip_checked_u32(block_c.max(1), "block_c")?;
        let mut ue_u: u32 = u32::from(scale_is_ue8m0);
        let mut add_u: u32 = u32::from(add_c);
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut br_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
            &mut ue_u as *mut u32 as *mut c_void,
            &mut add_u as *mut u32 as *mut c_void,
        ];
        if m <= 4 {
            let gx = hip_checked_u32(n.div_ceil(8), "grid_x")?;
            unsafe { self.module.launch(self.gemv_fp8_fn, (gx, m_u, 1), (256, 1, 1), &mut params) }
        } else {
            let gx = hip_checked_u32(n.div_ceil(16), "grid_x")?;
            let gy = hip_checked_u32(m.div_ceil(16), "grid_y")?;
            unsafe { self.module.launch(self.gemm_fp8_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp4_bf16(
        &self,
        a: &HipBuffer,
        w_packed: &HipBuffer,
        scales_ue8m0: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut a_p = a.ptr();
        let mut w_p = w_packed.ptr();
        let mut s_p = scales_ue8m0.ptr();
        let mut o_p = out.ptr();
        let mut m_u = hip_checked_u32(m, "m")?;
        let mut n_u = hip_checked_u32(n, "n")?;
        let mut k_u = hip_checked_u32(k, "k")?;
        let mut add_u: u32 = u32::from(add_c);
        let mut params = [
            &mut a_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut add_u as *mut u32 as *mut c_void,
        ];
        if m <= 4 {
            let gx = hip_checked_u32(n.div_ceil(8), "grid_x")?;
            unsafe { self.module.launch(self.gemv_mxfp4_fn, (gx, m_u, 1), (256, 1, 1), &mut params) }
        } else {
            let gx = hip_checked_u32(n.div_ceil(16), "grid_x")?;
            let gy = hip_checked_u32(m.div_ceil(16), "grid_y")?;
            unsafe { self.module.launch(self.gemm_mxfp4_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
        }
    }

    pub fn swiglu_clamped_bf16(
        &self,
        gate: &HipBuffer,
        up: &HipBuffer,
        out: &HipBuffer,
        total: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut g_p = gate.ptr();
        let mut u_p = up.ptr();
        let mut o_p = out.ptr();
        let mut tot_u = hip_checked_u32(total, "total")?;
        let mut lim_v = limit;
        let gx = hip_checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut g_p as *mut u64 as *mut c_void,
            &mut u_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut tot_u as *mut u32 as *mut c_void,
            &mut lim_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.swiglu_clamped_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_sinkhorn_read_bf16(
        &self,
        streams: &HipBuffer,
        raw_mix: &HipBuffer,
        h_pre_in: Option<&HipBuffer>,
        h_in_out: &HipBuffer,
        h_pre_out: Option<&HipBuffer>,
        h_post_out: &HipBuffer,
        h_res_out: &HipBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let mut s_p = streams.ptr();
        let mut rm_p = raw_mix.ptr();
        let mut hpi_p = h_pre_in.map_or(0u64, HipBuffer::ptr);
        let mut hi_p = h_in_out.ptr();
        let mut hpo_p = h_pre_out.map_or(0u64, HipBuffer::ptr);
        let mut hp_p = h_post_out.ptr();
        let mut hr_p = h_res_out.ptr();
        let mut seq_u = hip_checked_u32(seq, "seq")?;
        let mut hc_u = hip_checked_u32(hc_mult, "hc_mult")?;
        let mut dim_u = hip_checked_u32(dim, "dim")?;
        let mut it_u = hip_checked_u32(sinkhorn_iters, "sinkhorn_iters")?;
        let mut eps_v = eps;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut rm_p as *mut u64 as *mut c_void,
            &mut hpi_p as *mut u64 as *mut c_void,
            &mut hi_p as *mut u64 as *mut c_void,
            &mut hpo_p as *mut u64 as *mut c_void,
            &mut hp_p as *mut u64 as *mut c_void,
            &mut hr_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut it_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_sinkhorn_read_fn, (seq_u, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_write_back_bf16(
        &self,
        streams_in: &HipBuffer,
        sublayer_y: &HipBuffer,
        h_post: &HipBuffer,
        h_res: &HipBuffer,
        streams_out: &HipBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let mut si_p = streams_in.ptr();
        let mut y_p = sublayer_y.ptr();
        let mut hp_p = h_post.ptr();
        let mut hr_p = h_res.ptr();
        let mut so_p = streams_out.ptr();
        let mut seq_u = hip_checked_u32(seq, "seq")?;
        let mut hc_u = hip_checked_u32(hc_mult, "hc_mult")?;
        let mut dim_u = hip_checked_u32(dim, "dim")?;
        let mut params = [
            &mut si_p as *mut u64 as *mut c_void,
            &mut y_p as *mut u64 as *mut c_void,
            &mut hp_p as *mut u64 as *mut c_void,
            &mut hr_p as *mut u64 as *mut c_void,
            &mut so_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_write_back_fn, (seq_u, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn csa2_sparse_attention_bf16(
        &self,
        q: &HipBuffer,
        kv_cache: &HipBuffer,
        compress_kv: Option<&HipBuffer>,
        sparse_indices: Option<&HipBuffer>,
        attn_sink: Option<&HipBuffer>,
        out: &HipBuffer,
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
        if l_q == 0 || num_heads == 0 {
            return Ok(());
        }
        let mut q_p = q.ptr();
        let mut kv_p = kv_cache.ptr();
        let mut ckv_p = compress_kv.map_or(0u64, HipBuffer::ptr);
        let mut idx_p = sparse_indices.map_or(0u64, HipBuffer::ptr);
        let mut sink_p = attn_sink.map_or(0u64, HipBuffer::ptr);
        let mut o_p = out.ptr();
        let mut lq_u = hip_checked_u32(l_q, "l_q")?;
        let mut lkv_u = hip_checked_u32(l_kv, "l_kv")?;
        let mut lc_u = hip_checked_u32(l_compress, "l_compress")?;
        let mut nh_u = hip_checked_u32(num_heads, "num_heads")?;
        let mut hd_u = hip_checked_u32(head_dim, "head_dim")?;
        let mut vd_u = hip_checked_u32(v_dim, "v_dim")?;
        let mut off_u = hip_checked_u32(causal_offset, "causal_offset")?;
        let mut win_u = hip_checked_u32(window_size, "window_size")?;
        let mut tk_u = hip_checked_u32(topk_len, "topk_len")?;
        let mut sc_v = scale;
        let tpg = head_dim.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut q_p as *mut u64 as *mut c_void,
            &mut kv_p as *mut u64 as *mut c_void,
            &mut ckv_p as *mut u64 as *mut c_void,
            &mut idx_p as *mut u64 as *mut c_void,
            &mut sink_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut lq_u as *mut u32 as *mut c_void,
            &mut lkv_u as *mut u32 as *mut c_void,
            &mut lc_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut vd_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut win_u as *mut u32 as *mut c_void,
            &mut tk_u as *mut u32 as *mut c_void,
            &mut sc_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.csa2_sparse_attn_fn, (nh_u, lq_u, 1), (tpg, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_scale_bias_bf16_to_f32(
        &self,
        raw_bf16: Option<&HipBuffer>,
        scale: Option<&HipBuffer>,
        base: Option<&HipBuffer>,
        out_f32: &HipBuffer,
        seq: usize,
        hc_mult: usize,
        scale_mode: u32,
        base_len: usize,
    ) -> Result<(), GpuError> {
        let mix_dim = 2 * hc_mult + hc_mult * hc_mult;
        let total = seq * mix_dim;
        if total == 0 {
            return Ok(());
        }
        let mut r_p = raw_bf16.map_or(0u64, HipBuffer::ptr);
        let mut s_p = scale.map_or(0u64, HipBuffer::ptr);
        let mut b_p = base.map_or(0u64, HipBuffer::ptr);
        let mut o_p = out_f32.ptr();
        let mut seq_u = hip_checked_u32(seq, "seq")?;
        let mut hc_u = hip_checked_u32(hc_mult, "hc_mult")?;
        let mut sm_u = scale_mode;
        let mut bl_u = hip_checked_u32(base_len, "base_len")?;
        let gx = hip_checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut r_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut b_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut sm_u as *mut u32 as *mut c_void,
            &mut bl_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_scale_bias_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_stream_ops_bf16(
        &self,
        streams: &HipBuffer,
        vec: &HipBuffer,
        weights: Option<&HipBuffer>,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        mode: u32,
        scale: f32,
    ) -> Result<(), GpuError> {
        if seq == 0 || hc_mult == 0 || dim == 0 {
            return Ok(());
        }
        let total = if mode == 1 || mode == 4 {
            seq * dim
        } else {
            seq * hc_mult * dim
        };
        let mut st_p = streams.ptr();
        let mut v_p = vec.ptr();
        let mut w_p = weights.map_or(0u64, HipBuffer::ptr);
        let mut seq_u = hip_checked_u32(seq, "seq")?;
        let mut hc_u = hip_checked_u32(hc_mult, "hc_mult")?;
        let mut dim_u = hip_checked_u32(dim, "dim")?;
        let mut mode_u = mode;
        let mut sc_v = scale;
        let gx = hip_checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut st_p as *mut u64 as *mut c_void,
            &mut v_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut hc_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
            &mut mode_u as *mut u32 as *mut c_void,
            &mut sc_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mhc_stream_ops_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_tail_bf16(
        &self,
        x: &HipBuffer,
        cos_tab: &HipBuffer,
        sin_tab: &HipBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        flags: u32,
        pos_step: usize,
    ) -> Result<(), GpuError> {
        let half_rot = rotary_dim / 2;
        if seq == 0 || n_heads == 0 || half_rot == 0 || rotary_dim > head_dim {
            return Ok(());
        }
        let total_pairs = seq * n_heads * half_rot;
        let mut x_p = x.ptr();
        let mut c_p = cos_tab.ptr();
        let mut s_p = sin_tab.ptr();
        let mut seq_u = hip_checked_u32(seq, "seq")?;
        let mut nh_u = hip_checked_u32(n_heads, "n_heads")?;
        let mut hd_u = hip_checked_u32(head_dim, "head_dim")?;
        let mut rd_u = hip_checked_u32(rotary_dim, "rotary_dim")?;
        let mut off_u = hip_checked_u32(pos_offset, "pos_offset")?;
        let mut flags_u = flags;
        let mut step_u = hip_checked_u32(pos_step, "pos_step")?;
        let gx = hip_checked_u32(total_pairs.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut x_p as *mut u64 as *mut c_void,
            &mut c_p as *mut u64 as *mut c_void,
            &mut s_p as *mut u64 as *mut c_void,
            &mut seq_u as *mut u32 as *mut c_void,
            &mut nh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut rd_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut flags_u as *mut u32 as *mut c_void,
            &mut step_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rope_1d_tail_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    pub fn swiglu_clamped_split_bf16(
        &self,
        gate_up: &HipBuffer,
        out: &HipBuffer,
        rows: usize,
        inter: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        let total = rows * inter;
        if total == 0 {
            return Ok(());
        }
        let mut gu_p = gate_up.ptr();
        let mut o_p = out.ptr();
        let mut rows_u = hip_checked_u32(rows, "rows")?;
        let mut inter_u = hip_checked_u32(inter, "inter")?;
        let mut lim_v = limit;
        let gx = hip_checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut gu_p as *mut u64 as *mut c_void,
            &mut o_p as *mut u64 as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut inter_u as *mut u32 as *mut c_void,
            &mut lim_v as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.swiglu_clamped_split_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// 1-launch MoE row gather: copies `dst[j, d] = src[row_indices[j], d]` for
    /// `j in 0..count, d in 0..dim` (`src`, `dst`: BF16; `row_indices`: `u32[count]`).
    pub fn moe_gather_rows_bf16(
        &self,
        src: &HipBuffer,
        row_indices: &HipBuffer,
        dst: &HipBuffer,
        count: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if count == 0 || dim == 0 {
            return Ok(());
        }
        let idx_bytes = count.checked_mul(4).ok_or_else(|| {
            GpuError::InvalidArgument("moe_gather_rows_bf16 row_indices byte overflow".into())
        })?;
        let dst_bytes = count
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                GpuError::InvalidArgument("moe_gather_rows_bf16 dst byte overflow".into())
            })?;
        if row_indices.len_bytes() < idx_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_gather_rows_bf16: row_indices len {} < {idx_bytes}",
                row_indices.len_bytes()
            )));
        }
        if dst.len_bytes() < dst_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_gather_rows_bf16: dst len {} < {dst_bytes}",
                dst.len_bytes()
            )));
        }
        let mut s_p = src.ptr();
        let mut idx_p = row_indices.ptr();
        let mut d_p = dst.ptr();
        let mut count_u = hip_checked_u32(count, "count")?;
        let mut dim_u = hip_checked_u32(dim, "dim")?;
        let gy = hip_checked_u32(dim.div_ceil(256), "grid_y")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut idx_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut count_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module
                .launch(self.moe_gather_rows_fn, (count_u, gy, 1), (128, 1, 1), &mut params)
        }
    }

    /// 1-launch MoE weighted row scatter-add: accumulates
    /// `dst[row_indices[j], d] += weights[j] * src[j, d]` for `j in 0..count, d in 0..dim`
    /// (`src`, `dst`: BF16; `row_indices`: `u32[count]`; `weights`: `f32[count]`).
    ///
    /// # Invariant
    /// All entries in `row_indices[0..count]` MUST be unique (within a single MoE expert
    /// group `groups[exp_id]`, each token appears at most once). Every GPU thread `(j, d)`
    /// writes to a distinct `(row_indices[j], d)` element, so no atomics are required.
    pub fn moe_scatter_add_rows_bf16(
        &self,
        src: &HipBuffer,
        row_indices: &HipBuffer,
        weights: &HipBuffer,
        dst: &HipBuffer,
        count: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if count == 0 || dim == 0 {
            return Ok(());
        }
        let idx_bytes = count.checked_mul(4).ok_or_else(|| {
            GpuError::InvalidArgument("moe_scatter_add_rows_bf16 row_indices byte overflow".into())
        })?;
        let src_bytes = count
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                GpuError::InvalidArgument("moe_scatter_add_rows_bf16 src byte overflow".into())
            })?;
        if src.len_bytes() < src_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_scatter_add_rows_bf16: src len {} < {src_bytes}",
                src.len_bytes()
            )));
        }
        if row_indices.len_bytes() < idx_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_scatter_add_rows_bf16: row_indices len {} < {idx_bytes}",
                row_indices.len_bytes()
            )));
        }
        if weights.len_bytes() < idx_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "moe_scatter_add_rows_bf16: weights len {} < {idx_bytes}",
                weights.len_bytes()
            )));
        }
        let mut s_p = src.ptr();
        let mut idx_p = row_indices.ptr();
        let mut w_p = weights.ptr();
        let mut d_p = dst.ptr();
        let mut count_u = hip_checked_u32(count, "count")?;
        let mut dim_u = hip_checked_u32(dim, "dim")?;
        let gy = hip_checked_u32(dim.div_ceil(256), "grid_y")?;
        let mut params = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut idx_p as *mut u64 as *mut c_void,
            &mut w_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut count_u as *mut u32 as *mut c_void,
            &mut dim_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.module.launch(
                self.moe_scatter_add_rows_fn,
                (count_u, gy, 1),
                (128, 1, 1),
                &mut params,
            )
        }
    }
}

// ============================================================================
// Unified ComputeDevice Extensions (MoE Row Ops, Reusable Buffer Write, RAM Query)
// ============================================================================

#[cfg(feature = "cuda")]
#[inline]
fn ds41_as_cuda<'a>(buf: &'a ComputeBuffer, label: &str) -> Result<&'a CudaBuffer, GpuError> {
    match buf {
        ComputeBuffer::Cuda(b) => Ok(b),
        #[allow(unreachable_patterns)]
        _ => Err(GpuError::InvalidArgument(format!(
            "buffer `{label}` belongs to {:?} backend, expected CUDA",
            buf.backend_kind()
        ))),
    }
}

#[cfg(feature = "hip")]
#[inline]
fn ds41_as_hip<'a>(buf: &'a ComputeBuffer, label: &str) -> Result<&'a HipBuffer, GpuError> {
    match buf {
        ComputeBuffer::Hip(b) => Ok(b),
        #[allow(unreachable_patterns)]
        _ => Err(GpuError::InvalidArgument(format!(
            "buffer `{label}` belongs to {:?} backend, expected HIP",
            buf.backend_kind()
        ))),
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[inline]
fn ds41_as_metal<'a>(buf: &'a ComputeBuffer, label: &str) -> Result<&'a MetalBuffer, GpuError> {
    match buf {
        ComputeBuffer::Metal(b) => Ok(b),
        #[allow(unreachable_patterns)]
        _ => Err(GpuError::InvalidArgument(format!(
            "buffer `{label}` belongs to {:?} backend, expected Metal",
            buf.backend_kind()
        ))),
    }
}

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
impl ComputeDevice {
    /// Total physical host RAM in bytes (via `sysctlbyname("hw.memsize")` on macOS,
    /// `/proc/meminfo` on Linux, or `0` on unsupported platforms).
    #[inline]
    pub fn physical_memory_bytes() -> u64 {
        crate::gpu::physical_memory_bytes()
    }

    /// Overwrite the first `data.len()` bytes of an existing [`ComputeBuffer`] without
    /// allocating a fresh buffer on Metal.
    ///
    /// On Apple Metal, writes directly into `MTLBuffer::contents()` and only synchronizes
    /// if `dst` is currently referenced by a pending or in-flight command buffer, making
    /// ring-buffer slot reuse zero-allocation and zero-sync.
    pub fn write_bytes(&self, dst: &ComputeBuffer, data: &[u8]) -> Result<(), GpuError> {
        if data.len() > dst.len_bytes() {
            return Err(GpuError::InvalidArgument(format!(
                "write_bytes: data len ({}) exceeds destination buffer len ({})",
                data.len(),
                dst.len_bytes()
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { exotic, .. } => {
                let dst_cu = ds41_as_cuda(dst, "dst")?;
                let staging = exotic.ctx().upload_bytes(data)?;
                exotic.ctx().copy_d2d(dst_cu, 0, &staging, 0, data.len())
            }
            #[cfg(feature = "hip")]
            Self::Hip { exotic, .. } => {
                let dst_hip = ds41_as_hip(dst, "dst")?;
                let staging = exotic.ctx().upload_bytes(data)?;
                exotic.ctx().copy_d2d(dst_hip, 0, &staging, 0, data.len())
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.write_bytes(ds41_as_metal(dst, "dst")?, data),
        }
    }

    /// 1-launch MoE row gather: copies `dst[j, d] = src[row_indices[j], d]` for
    /// `j in 0..count, d in 0..dim` (`src`, `dst`: BF16; `row_indices`: `u32[count]`).
    pub fn moe_gather_rows_bf16(
        &self,
        src: &ComputeBuffer,
        row_indices: &ComputeBuffer,
        dst: &ComputeBuffer,
        count: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.moe_gather_rows_bf16(
                ds41_as_cuda(src, "src")?,
                ds41_as_cuda(row_indices, "row_indices")?,
                ds41_as_cuda(dst, "dst")?,
                count,
                dim,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.moe_gather_rows_bf16(
                ds41_as_hip(src, "src")?,
                ds41_as_hip(row_indices, "row_indices")?,
                ds41_as_hip(dst, "dst")?,
                count,
                dim,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.moe_gather_rows_bf16(
                ds41_as_metal(src, "src")?,
                ds41_as_metal(row_indices, "row_indices")?,
                ds41_as_metal(dst, "dst")?,
                count,
                dim,
            ),
        }
    }

    /// 1-launch MoE weighted row scatter-add: accumulates
    /// `dst[row_indices[j], d] += weights[j] * src[j, d]` for `j in 0..count, d in 0..dim`
    /// (`src`, `dst`: BF16; `row_indices`: `u32[count]`; `weights`: `f32[count]`).
    ///
    /// # Invariant
    /// All entries in `row_indices[0..count]` MUST be unique (within a single MoE expert
    /// group `groups[exp_id]`, each token appears at most once). Every GPU thread `(j, d)`
    /// writes to a distinct `(row_indices[j], d)` element, so no atomics are required.
    pub fn moe_scatter_add_rows_bf16(
        &self,
        src: &ComputeBuffer,
        row_indices: &ComputeBuffer,
        weights: &ComputeBuffer,
        dst: &ComputeBuffer,
        count: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { ds41, .. } => ds41.moe_scatter_add_rows_bf16(
                ds41_as_cuda(src, "src")?,
                ds41_as_cuda(row_indices, "row_indices")?,
                ds41_as_cuda(weights, "weights")?,
                ds41_as_cuda(dst, "dst")?,
                count,
                dim,
            ),
            #[cfg(feature = "hip")]
            Self::Hip { ds41, .. } => ds41.moe_scatter_add_rows_bf16(
                ds41_as_hip(src, "src")?,
                ds41_as_hip(row_indices, "row_indices")?,
                ds41_as_hip(weights, "weights")?,
                ds41_as_hip(dst, "dst")?,
                count,
                dim,
            ),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(dev) => dev.moe_scatter_add_rows_bf16(
                ds41_as_metal(src, "src")?,
                ds41_as_metal(row_indices, "row_indices")?,
                ds41_as_metal(weights, "weights")?,
                ds41_as_metal(dst, "dst")?,
                count,
                dim,
            ),
        }
    }
}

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
    fn test_moe_gather_scatter_cuda_and_hip_abi_parity() {
        assert_eq!(DEEPSEEK_V41_MOE_KERNEL_NAMES.len(), 2);
        for &name in DEEPSEEK_V41_KERNEL_NAMES
            .iter()
            .chain(DEEPSEEK_V41_MOE_KERNEL_NAMES.iter())
        {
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
    }

    #[test]
    fn test_physical_memory_bytes_nonzero_on_macos_and_linux() {
        let ram = crate::gpu::physical_memory_bytes();
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        assert!(
            ram >= 64 * 1024 * 1024,
            "expected physical_memory_bytes() >= 64 MiB, got {ram}"
        );
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let _ = ram;
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_moe_gather_and_scatter_add_exact_parity() {
        use half::bf16;

        let dev = ComputeDevice::new_metal(0).expect("Metal device must initialize on macOS");
        assert!(ComputeDevice::physical_memory_bytes() > 0);

        for &(num_tokens, dim, ref indices, ref weights) in &[
            (16usize, 5120usize, vec![13u32, 0, 7, 15, 2, 9], vec![0.45f32, 0.25, -0.3, 0.8, 0.125, 0.6]),
            (9usize, 37usize, vec![8u32, 3, 1, 5], vec![0.75f32, 0.5, 0.25, 1.0]),
            (4usize, 257usize, vec![2u32], vec![0.333f32]),
            (4usize, 1usize, vec![3u32, 0], vec![0.5f32, 2.0]),
        ] {
            let count = indices.len();
            let src_host: Vec<f32> = (0..num_tokens * dim)
                .map(|i| bf16::from_f32(((i as f32) * 0.031).sin() * 2.5).to_f32())
                .collect();
            let src_buf = dev.upload_f32_as_bf16(&src_host).unwrap();
            let idx_buf = dev.upload_u32(indices).unwrap();
            let dst_gather = dev.alloc(count * dim * 2).unwrap();

            dev.moe_gather_rows_bf16(&src_buf, &idx_buf, &dst_gather, count, dim)
                .unwrap();
            let got_gather = dev.download_bf16_as_f32(&dst_gather, count * dim).unwrap();
            for (j, &row_idx) in indices.iter().enumerate() {
                for d in 0..dim {
                    let expected = src_host[row_idx as usize * dim + d];
                    let actual = got_gather[j * dim + d];
                    assert_eq!(
                        expected.to_bits(),
                        actual.to_bits(),
                        "moe_gather_rows_bf16 mismatch at dim={dim} j={j} d={d}: expected {expected} got {actual}"
                    );
                }
            }

            // Scatter-add into a non-zero initial dst buffer
            let init_dst: Vec<f32> = (0..num_tokens * dim)
                .map(|i| bf16::from_f32(((i as f32) * 0.019).cos() * 1.2).to_f32())
                .collect();
            let expert_out: Vec<f32> = (0..count * dim)
                .map(|i| bf16::from_f32(((i as f32) * 0.043).sin() * 1.8).to_f32())
                .collect();
            let dst_scatter = dev.upload_f32_as_bf16(&init_dst).unwrap();
            let exp_buf = dev.upload_f32_as_bf16(&expert_out).unwrap();
            let w_buf = dev.upload_f32(weights).unwrap();

            dev.moe_scatter_add_rows_bf16(&exp_buf, &idx_buf, &w_buf, &dst_scatter, count, dim)
                .unwrap();
            let got_scatter = dev.download_bf16_as_f32(&dst_scatter, num_tokens * dim).unwrap();

            let mut expected_dst = init_dst.clone();
            for (j, &row_idx) in indices.iter().enumerate() {
                let w = weights[j];
                for d in 0..dim {
                    let acc = w.mul_add(expert_out[j * dim + d], expected_dst[row_idx as usize * dim + d]);
                    expected_dst[row_idx as usize * dim + d] = bf16::from_f32(acc).to_f32();
                }
            }
            for i in 0..num_tokens * dim {
                assert!(
                    (expected_dst[i] - got_scatter[i]).abs() <= 1e-5,
                    "moe_scatter_add_rows_bf16 mismatch at dim={dim} i={i}: expected {} got {}",
                    expected_dst[i],
                    got_scatter[i]
                );
            }
        }

        // Zero-count / zero-dim no-op safety
        let empty = dev.alloc(16).unwrap();
        dev.moe_gather_rows_bf16(&empty, &empty, &empty, 0, 5120).unwrap();
        dev.moe_scatter_add_rows_bf16(&empty, &empty, &empty, &empty, 0, 5120).unwrap();
        dev.moe_gather_rows_bf16(&empty, &empty, &empty, 4, 0).unwrap();
        dev.moe_scatter_add_rows_bf16(&empty, &empty, &empty, &empty, 4, 0).unwrap();
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_vectorized_mxfp4_and_fp8_gemv_exact_parity() {
        use crate::fp8_mxfp4::{e4m3_to_f32_const, Fp8BlockScales, Fp8BlockWeightStore, MxFp4WeightStore};
        use half::bf16;

        let dev = ComputeDevice::new_metal(0).expect("Metal device must initialize on macOS");

        // 1. Exhaustive 256-code FP8 E4M3FN decode parity via 1x256 dot against one-hot probes
        let mut all_codes = vec![0u8; 256];
        for i in 0..256 {
            // Skip NaN codes 0x7F and 0xFF when checking numeric equality
            all_codes[i] = if (i & 0x7F) == 0x7F { 0u8 } else { i as u8 };
        }
        let scales_one = Fp8BlockScales::Ue8m0(vec![127u8; 256]);
        let fp8_lut_store = Fp8BlockWeightStore::from_raw(all_codes.clone(), scales_one, 256, 1, 1, 1).unwrap();
        let w_lut_buf = dev.upload_bytes(&fp8_lut_store.data).unwrap();
        let s_lut_buf = dev.upload_bytes(&fp8_lut_store.scales.as_le_bytes()).unwrap();
        let x_one = dev.upload_f32_as_bf16(&[1.0f32]).unwrap();
        let out_lut = dev.alloc(256 * 2).unwrap();
        dev.linear_fp8_block_bf16(&x_one, &w_lut_buf, &s_lut_buf, &out_lut, 1, 256, 1, 1, 1, true, false)
            .unwrap();
        let got_lut = dev.download_bf16_as_f32(&out_lut, 256).unwrap();
        for i in 0..256 {
            let expected = bf16::from_f32(e4m3_to_f32_const(all_codes[i])).to_f32();
            if expected == 0.0 {
                // `simd_sum` adds +0.0 from inactive lanes, turning -0.0 (0x80) into +0.0.
                assert_eq!(got_lut[i], 0.0, "expected zero at code {i:#04x}, got {}", got_lut[i]);
            } else {
                assert_eq!(
                    expected.to_bits(),
                    got_lut[i].to_bits(),
                    "branchless FP8 E4M3FN decode mismatch at code {i:#04x}: expected {expected} got {}",
                    got_lut[i]
                );
            }
        }

        // 2. Production-scale DeepSeek-V4.1 shape (k = 5120, n = 2304) + non-32-aligned tails
        for &(n, k, m) in &[
            (2304usize, 5120usize, 1usize),
            (64usize, 5120usize, 3usize),
            (48usize, 264usize, 2usize), // 8-aligned non-32-multiple tail
            (37usize, 102usize, 2usize), // even non-4/8/32-multiple tail (MXFP4 + FP8)
            (37usize, 101usize, 2usize), // odd tail (FP8)
        ] {
            // Deterministic lightweight weights & activations
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| {
                    let v = ((i.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32;
                    v * (1.0 / 96.0)
                })
                .collect();
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| {
                    let v = (((i.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32) * (1.0 / 128.0);
                    bf16::from_f32(v).to_f32()
                })
                .collect();
            let x_buf = dev.upload_f32_as_bf16(&x_f32).unwrap();
            let o_buf = dev.alloc(m * n * 2).unwrap();

            // MXFP4 GEMV parity (MXFP4 packs 2 nibbles per byte so requires even `k`)
            if k.is_multiple_of(2) {
                let mxfp4 = MxFp4WeightStore::quantize_from_f32(&w_f32, n, k);
                let mut y_cpu = vec![0.0f32; m * n];
                mxfp4.matmul(&x_f32, m, &mut y_cpu, false);
                let p_buf = dev.upload_bytes(&mxfp4.packed).unwrap();
                let s_buf = dev.upload_bytes(&mxfp4.scales).unwrap();
                dev.linear_mxfp4_bf16(&x_buf, &p_buf, &s_buf, &o_buf, m, n, k, false)
                    .unwrap();
                let y_gpu = dev.download_bf16_as_f32(&o_buf, m * n).unwrap();
                let max_rel = y_cpu
                    .iter()
                    .zip(y_gpu.iter())
                    .map(|(a, b)| (bf16::from_f32(*a).to_f32() - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_rel < 0.008,
                    "Metal vectorized MXFP4 GEMV mismatch (m={m}, n={n}, k={k}): max_rel={max_rel}"
                );
            }

            // FP8 [32, 32] UE8M0 GEMV parity
            let fp8_32 = Fp8BlockWeightStore::quantize_from_f32(&w_f32, n, k, 32, 32, true);
            let mut y_fp8_cpu = vec![0.0f32; m * n];
            fp8_32.matmul(&x_f32, m, &mut y_fp8_cpu, false);
            let fw_buf = dev.upload_bytes(&fp8_32.data).unwrap();
            let fs_buf = dev.upload_bytes(&fp8_32.scales.as_le_bytes()).unwrap();
            dev.linear_fp8_block_bf16(&x_buf, &fw_buf, &fs_buf, &o_buf, m, n, k, 32, 32, true, false)
                .unwrap();
            let y_fp8_gpu = dev.download_bf16_as_f32(&o_buf, m * n).unwrap();
            let max_rel_fp8 = y_fp8_cpu
                .iter()
                .zip(y_fp8_gpu.iter())
                .map(|(a, b)| (bf16::from_f32(*a).to_f32() - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                max_rel_fp8 < 0.008,
                "Metal vectorized FP8 [32,32] GEMV mismatch (m={m}, n={n}, k={k}): max_rel={max_rel_fp8}"
            );

            // FP8 [128, 128] F32 GEMV parity (also tests non-32 block_c fast & fallback paths)
            if n <= 64 || k == 5120 {
                let fp8_128 = Fp8BlockWeightStore::quantize_from_f32(&w_f32, n, k, 128, 128, false);
                let mut y_128_cpu = vec![0.0f32; m * n];
                fp8_128.matmul(&x_f32, m, &mut y_128_cpu, false);
                let fw128 = dev.upload_bytes(&fp8_128.data).unwrap();
                let fs128 = dev.upload_bytes(&fp8_128.scales.as_le_bytes()).unwrap();
                dev.linear_fp8_block_bf16(&x_buf, &fw128, &fs128, &o_buf, m, n, k, 128, 128, false, false)
                    .unwrap();
                let y_128_gpu = dev.download_bf16_as_f32(&o_buf, m * n).unwrap();
                let max_rel_128 = y_128_cpu
                    .iter()
                    .zip(y_128_gpu.iter())
                    .map(|(a, b)| (bf16::from_f32(*a).to_f32() - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_rel_128 < 0.008,
                    "Metal vectorized FP8 [128,128] GEMV mismatch (m={m}, n={n}, k={k}): max_rel={max_rel_128}"
                );
            }
        }

        // 3. Vectorized BF16 GEMV parity (k = 5120 & odd tail k = 101)
        for &(m, n, k) in &[(1usize, 64usize, 5120usize), (2usize, 33usize, 101usize)] {
            let a_h: Vec<f32> = (0..m * k)
                .map(|i| bf16::from_f32(((i as f32) * 0.017).sin()).to_f32())
                .collect();
            let b_h: Vec<f32> = (0..n * k)
                .map(|i| bf16::from_f32(((i as f32) * 0.023).cos() * 0.25).to_f32())
                .collect();
            let bias_h: Vec<f32> = (0..n)
                .map(|i| bf16::from_f32((i as f32) * 0.01 - 0.2).to_f32())
                .collect();
            let a_b = dev.upload_f32_as_bf16(&a_h).unwrap();
            let b_b = dev.upload_f32_as_bf16(&b_h).unwrap();
            let bias_b = dev.upload_f32_as_bf16(&bias_h).unwrap();
            let c_b = dev.alloc(m * n * 2).unwrap();
            dev.sgemm_bf16_nt(&a_b, &b_b, &c_b, m, n, k, Some(&bias_b), false)
                .unwrap();
            let c_gpu = dev.download_bf16_as_f32(&c_b, m * n).unwrap();
            for row_m in 0..m {
                for row_n in 0..n {
                    let mut acc = bias_h[row_n];
                    for col in 0..k {
                        acc += a_h[row_m * k + col] * b_h[row_n * k + col];
                    }
                    let exp = bf16::from_f32(acc).to_f32();
                    let got = c_gpu[row_m * n + row_n];
                    let rel = (exp - got).abs() / exp.abs().max(1.0);
                    assert!(rel < 0.01, "gemv_bf16_nt mismatch (m={m}, n={n}, k={k}): exp={exp} got={got}");
                }
            }
        }

        // 4. Simdgroup Leech Lambda_24 GEMV (m = 1, 3) & SGEMM (m = 6) parity
        for &bits in &[crate::leech::LeechBits::Bit1_5, crate::leech::LeechBits::Bit2_5] {
            let (n, k) = (24usize, 264usize);
            let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).sin() * 0.8).collect();
            let store = crate::leech::ContiguousLeechWeightStore::from_f32_row_major(
                n,
                k,
                &w,
                bits,
                crate::e8::HadamardMode::None,
            );
            let mut all_codes = Vec::new();
            let mut all_scales_f32 = Vec::new();
            for r in 0..n {
                let (rc, rs) = store.row_slices(r);
                all_codes.extend_from_slice(rc);
                all_scales_f32.extend(rs.iter().map(|s| s.to_f32()));
            }
            let codes_b = dev.upload_bytes(&all_codes).unwrap();
            let scales_b = dev.upload_f32_as_bf16(&all_scales_f32).unwrap();
            for m in [1usize, 3usize, 6usize] {
                let x: Vec<f32> = (0..m * k)
                    .map(|i| bf16::from_f32(((i as f32) * 0.05).cos()).to_f32())
                    .collect();
                let mut y_cpu = vec![0.0f32; m * n];
                for row_m in 0..m {
                    let x_row = &x[row_m * k..(row_m + 1) * k];
                    for row_n in 0..n {
                        y_cpu[row_m * n + row_n] = store.dot_rotated_row(row_n, x_row);
                    }
                }
                let x_b = dev.upload_f32_as_bf16(&x).unwrap();
                let o_b = dev.alloc(m * n * 2).unwrap();
                dev.gemv_leech_bf16(&x_b, &codes_b, &scales_b, &o_b, m, n, k, bits, None, false)
                    .unwrap();
                let y_gpu = dev.download_bf16_as_f32(&o_b, m * n).unwrap();
                let max_rel = y_cpu
                    .iter()
                    .zip(y_gpu.iter())
                    .map(|(a, b)| (bf16::from_f32(*a).to_f32() - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_rel < 0.015,
                    "Metal Leech GEMV/SGEMM mismatch (bits={bits:?}, m={m}): max_rel={max_rel}"
                );
            }
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn test_metal_write_bytes_roundtrip_and_hazard_sync() {
        let dev = ComputeDevice::new_metal(0).expect("Metal device must initialize on macOS");

        // 1. Direct roundtrip & bounds check
        let buf = dev.alloc(64).unwrap();
        let payload1: Vec<u8> = (0u8..64u8).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
        dev.write_bytes(&buf, &payload1).unwrap();
        assert_eq!(dev.download_bytes(&buf, 64).unwrap(), payload1);

        let payload2: Vec<u8> = (0u8..32u8).map(|i| 255u8 - i).collect();
        dev.write_bytes(&buf, &payload2).unwrap();
        let got = dev.download_bytes(&buf, 64).unwrap();
        assert_eq!(&got[..32], payload2.as_slice());
        assert_eq!(&got[32..], &payload1[32..]);

        // Overflow returns clean InvalidArgument error
        assert!(dev.write_bytes(&buf, &[0u8; 65]).is_err());

        // 2. Same-buffer hazard safety: overwrite a buffer immediately after GPU read
        let dim = 256usize;
        let ones: Vec<u16> = vec![half::bf16::from_f32(1.0).to_bits(); dim];
        let twos: Vec<u16> = vec![half::bf16::from_f32(2.0).to_bits(); dim];
        let threes: Vec<u16> = vec![half::bf16::from_f32(3.0).to_bits(); dim];

        let slot = dev.alloc(dim * 2).unwrap();
        let out1 = dev.alloc(dim * 2).unwrap();
        let out2 = dev.alloc(dim * 2).unwrap();
        let out3 = dev.alloc(dim * 2).unwrap();
        let idx0 = dev.upload_u32(&[0u32]).unwrap();

        dev.write_bytes(&slot, bytemuck::cast_slice(&ones)).unwrap();
        dev.moe_gather_rows_bf16(&slot, &idx0, &out1, 1, dim).unwrap();
        // Immediately overwrite `slot` before syncing — hazard tracker must sync so `out1` gets 1.0!
        dev.write_bytes(&slot, bytemuck::cast_slice(&twos)).unwrap();
        dev.moe_gather_rows_bf16(&slot, &idx0, &out2, 1, dim).unwrap();
        dev.write_bytes(&slot, bytemuck::cast_slice(&threes)).unwrap();
        dev.moe_gather_rows_bf16(&slot, &idx0, &out3, 1, dim).unwrap();

        let r1 = dev.download_bf16_as_f32(&out1, dim).unwrap();
        let r2 = dev.download_bf16_as_f32(&out2, dim).unwrap();
        let r3 = dev.download_bf16_as_f32(&out3, dim).unwrap();
        assert!(r1.iter().all(|&v| v == 1.0), "out1 corrupted by slot overwrite");
        assert!(r2.iter().all(|&v| v == 2.0), "out2 corrupted by slot overwrite");
        assert!(r3.iter().all(|&v| v == 3.0), "out3 corrupted by slot overwrite");
    }
}
