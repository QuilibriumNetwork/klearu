//! Cross-platform GPU acceleration support for Klearu exotic mathematical operators
//! (NVIDIA CUDA via Driver API + NVRTC, AMD ROCm HIP via HIP Runtime + HIPRTC, plus
//! shared host precompute tables usable across Metal, CUDA, and HIP).
//!
//! Zero external crates.io dependencies are required for CUDA or HIP FFI: dynamic libraries
//! are loaded at runtime via POSIX `dlopen`/`dlsym`/`dlclose` on Unix and
//! `LoadLibraryA`/`GetProcAddress`/`FreeLibrary` on Windows, returning a clean
//! [`GpuError::LibraryNotFound`] on hosts without GPU drivers.

#[cfg(feature = "cuda")]
pub mod cuda;

pub mod deepseek_v41;

#[cfg(feature = "hip")]
pub mod hip;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;

pub mod nn;
pub mod train;

pub use deepseek_v41::{
    cuda_deepseek_v41_full_source, hip_deepseek_v41_full_source, CUDA_DEEPSEEK_V41_KERNELS_CU,
    DEEPSEEK_V41_KERNEL_NAMES, DEEPSEEK_V41_MOE_KERNEL_NAMES, HIP_DEEPSEEK_V41_KERNELS_HIP,
};

pub use nn::{
    conv2d_output_hw, cuda_nn_full_source, hip_nn_full_source, AttentionMaskMode,
    CUDA_NN_KERNELS_CU, HIP_NN_KERNELS_HIP, NN_KERNEL_NAMES,
};

pub use train::{
    GpuTrainConfig, NullSpaceContinualConfig, SketchyGaLoreConfig, ZolotarevMuonGpuConfig,
    ZolotarevMuonGpuPlan,
};

#[cfg(feature = "cuda")]
pub use cuda::{CudaAlKernels, CudaMvKernels, CudaTrainKernels, CudaWafKernels};

#[cfg(feature = "cuda")]
pub use deepseek_v41::CudaDeepseekV41Kernels;

#[cfg(feature = "cuda")]
pub use nn::CudaNnKernels;

#[cfg(feature = "hip")]
pub use hip::{HipAlKernels, HipMvKernels, HipTrainKernels, HipWafKernels};

#[cfg(feature = "hip")]
pub use deepseek_v41::HipDeepseekV41Kernels;

#[cfg(feature = "hip")]
pub use nn::HipNnKernels;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use metal::{MetalBuffer, MetalComputeDevice, METAL_KERNELS_MSL};

#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
pub use nn::{ComputeBuffer, ComputeDevice};

use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
use thiserror::Error;

/// Optional runtime override (in MiB) for Apple Metal 3.2+ `MTLResidencySet` wired memory cap
/// (`0` = unset, falls back to `KLEARU_METAL_MAX_WIRED_MB` env var or 88% of recommended working set).
static METAL_MAX_WIRED_MB_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Configure a runtime cap (in MiB) on Apple Metal wired residency memory for newly opened
/// devices (e.g., `Some(24_576)` for co-residency mode, `None` to restore full solo cap).
pub fn set_metal_max_wired_mb_override(mb: Option<usize>) {
    METAL_MAX_WIRED_MB_OVERRIDE.store(mb.unwrap_or(0), Ordering::SeqCst);
}

/// Return the active runtime Metal wired memory cap override in MiB, if set.
pub fn metal_max_wired_mb_override() -> Option<usize> {
    match METAL_MAX_WIRED_MB_OVERRIDE.load(Ordering::SeqCst) {
        0 => None,
        v => Some(v),
    }
}

/// GPU execution backend identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackendKind {
    Metal,
    Cuda,
    Hip,
}

/// Return total physical host RAM in bytes, or `0` if unavailable on this platform.
///
/// - On macOS (`target_os = "macos"`): queries `sysctlbyname("hw.memsize")` via `libSystem`.
/// - On Linux (`target_os = "linux"`): parses `MemTotal:` (KiB * 1024) from `/proc/meminfo`.
/// - On other targets: returns `0`.
pub fn physical_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_char, c_int, c_void};
        extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                oldp: *mut c_void,
                oldlenp: *mut usize,
                newp: *mut c_void,
                newlen: usize,
            ) -> c_int;
        }
        let mut memsize: u64 = 0;
        let mut len: usize = std::mem::size_of::<u64>();
        let rc = unsafe {
            sysctlbyname(
                b"hw.memsize\0".as_ptr() as *const c_char,
                &mut memsize as *mut u64 as *mut c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == std::mem::size_of::<u64>() {
            memsize
        } else {
            0
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return kb.saturating_mul(1024);
                        }
                    }
                }
            }
        }
        0
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0
    }
}

/// Errors produced by runtime GPU library loading, JIT kernel compilation,
/// memory operations, or kernel dispatch.
#[derive(Debug, Error)]
pub enum GpuError {
    #[error("GPU runtime library not found: {0}")]
    LibraryNotFound(String),
    #[error("GPU runtime symbol not found: {0}")]
    SymbolNotFound(String),
    #[error("GPU driver error in {op} (code {code})")]
    DriverError { op: &'static str, code: i32 },
    #[error("GPU kernel compilation failed: {0}")]
    CompileError(String),
    #[error("invalid GPU argument: {0}")]
    InvalidArgument(String),
}

// ============================================================================
// Embedded CUDA & HIP Kernel Sources + Canonical 97-Kernel Manifest
// ============================================================================

/// Total number of `extern "C" __global__` GPU kernels with 1-to-1 CUDA & HIP C ABI parity:
/// 27 exotic + 29 NN + 6 Systems A–L + 6 Systems M–V + 6 Systems W–AF + 23 training/autograd/optimizer.
pub const TOTAL_GPU_KERNEL_COUNT: usize = 97;

/// Alias for [`TOTAL_GPU_KERNEL_COUNT`] (`27 + 29 + 6 + 6 + 6 + 23 = 97`).
pub const ALL_GPU_KERNEL_COUNT: usize = TOTAL_GPU_KERNEL_COUNT;

/// Embedded self-contained CUDA common helpers (`exotic_common.cuh`).
pub const CUDA_COMMON_CUH: &str = include_str!("../../kernels/cuda/exotic_common.cuh");

/// Embedded 27 exotic CUDA kernels (`exotic_kernels.cu`).
pub const CUDA_KERNELS_CU: &str = include_str!("../../kernels/cuda/exotic_kernels.cu");

/// Embedded self-contained AMD HIP common helpers (`exotic_common.hpp`).
pub const HIP_COMMON_HPP: &str = include_str!("../../kernels/hip/exotic_common.hpp");

/// Embedded 27 exotic AMD HIP kernels (`exotic_kernels.hip`).
pub const HIP_KERNELS_HIP: &str = include_str!("../../kernels/hip/exotic_kernels.hip");

/// Embedded 6 Systems A–L CUDA kernels (`al_kernels.cu`).
pub const CUDA_AL_KERNELS_CU: &str = include_str!("../../kernels/cuda/al_kernels.cu");

/// Embedded 6 Systems A–L AMD HIP kernels (`al_kernels.hip`).
pub const HIP_AL_KERNELS_HIP: &str = include_str!("../../kernels/hip/al_kernels.hip");

/// Embedded 6 Systems M–V CUDA kernels (`mv_kernels.cu`).
pub const CUDA_MV_KERNELS_CU: &str = include_str!("../../kernels/cuda/mv_kernels.cu");

/// Embedded 6 Systems M–V AMD HIP kernels (`mv_kernels.hip`).
pub const HIP_MV_KERNELS_HIP: &str = include_str!("../../kernels/hip/mv_kernels.hip");

/// Embedded 6 Systems W–AF CUDA kernels (`waf_kernels.cu`).
pub const CUDA_WAF_KERNELS_CU: &str = include_str!("../../kernels/cuda/waf_kernels.cu");

/// Embedded 6 Systems W–AF AMD HIP kernels (`waf_kernels.hip`).
pub const HIP_WAF_KERNELS_HIP: &str = include_str!("../../kernels/hip/waf_kernels.hip");

/// Embedded 24 GPU training, autograd & optimizer CUDA kernels (`train_kernels.cu`).
pub const CUDA_TRAIN_KERNELS_CU: &str = include_str!("../../kernels/cuda/train_kernels.cu");

/// Embedded 24 GPU training, autograd & optimizer AMD HIP kernels (`train_kernels.hip`).
pub const HIP_TRAIN_KERNELS_HIP: &str = include_str!("../../kernels/hip/train_kernels.hip");

/// Canonical ordered list of all 6 Systems A–L `extern "C" __global__` GPU kernels
/// shared identically across CUDA and HIP.
pub const AL_KERNEL_NAMES: [&str; 6] = [
    "sigreg_epps_pulley_f32",
    "log_sinkhorn_row_f32",
    "pga_sandwich_f32",
    "schur_ssm_scan_f32",
    "zolotarev_axpy_combine_f32",
    "aaa_barycentric_combine_bf16",
];

/// Canonical ordered list of all 24 GPU training, autograd & optimizer
/// `extern "C" __global__` GPU kernels shared identically across CUDA and HIP.
pub const TRAIN_KERNEL_NAMES: [&str; 23] = [
    "sgemm_tn_accum_f32",
    "sgemm_nn_grad_x_f32",
    "sgemm_nt_bf16_accum_f32",
    "rmsnorm_bwd_f32",
    "silu_swiglu_bwd_f32",
    "rope_2d_3d_bwd_f32",
    "adaln_modulate_bwd_f32",
    "flash_attn_bwd_f32",
    "cross_entropy_bregman_bwd_f32",
    "mse_adaptive_meanflow_bwd_f32",
    "birkhoff_sinkhorn_ift_bwd_f32",
    "port_hamiltonian_rk2_bwd_f32",
    "contractive_deq_anderson_step_f32",
    "contractive_deq_ift_bwd_step_f32",
    "fractional_soe_scan_fwd_f32",
    "fractional_soe_scan_bwd_f32",
    "icnn_brenier_grad_hess_f32",
    "sigreg_etf_fwht_bwd_f32",
    "adamw_fused_bf16_master_f32",
    "zolotarev_muon_poly_step_f32",
    "sketchy_galore_proj_f32",
    "wy_nullspace_grad_proj_f32",
    "grad_clip_scale_f32",
];

/// Canonical ordered list of all 6 Systems M–V `extern "C" __global__` GPU kernels
/// shared identically across CUDA and HIP.
pub const MV_KERNEL_NAMES: [&str; 6] = [
    "lorentz_distance_attn_f32",
    "chebyshev_wavelet_step_2d_f32",
    "tt_core_contract_f32",
    "signature_chen_combine_f32",
    "port_hamiltonian_step_f32",
    "kalman_rank1_update_f32",
];

/// Canonical ordered list of all 6 Systems W–AF `extern "C" __global__` GPU kernels
/// shared identically across CUDA and HIP.
pub const WAF_KERNEL_NAMES: [&str; 6] = [
    "birkhoff_sinkhorn_log_f32",
    "hodge_laplacian_1form_2d_f32",
    "rpcholesky_residual_update_f32",
    "fractional_soe_step_f32",
    "bregman_mirror_geodesic_f32",
    "mmd_imq_grad_flow_f32",
];

/// Canonical ordered list of all 27 exotic `extern "C" __global__` GPU kernels
/// shared identically across CUDA and HIP.
pub const EXOTIC_KERNEL_NAMES: [&str; 27] = [
    "fwht_block_bf16",
    "gemv_leech_bf16",
    "sgemm_leech_bf16",
    "gemv_q8_0_nt_bf16",
    "gemv_q4_0_nt_bf16",
    "sgemm_q8_0_nt_bf16",
    "sgemm_q4_0_nt_bf16",
    "etf_apply_signs_bf16",
    "etf_topk_silu_affine_bf16",
    "ldr_fft_apply_bf16",
    "symplectic_bias_act_bf16",
    "tropical_matmul_nt_f32",
    "tropical_matmul_nt_i8",
    "tropical_lift_bf16_to_f32",
    "amg_restrict_2d_f32",
    "amg_prolong_add_2d_f32",
    "amg_jacobi_smooth_2d_f32",
    "gather_rows_bf16",
    "row_exp_shift_bf16",
    "fmm_far_accumulate_bf16",
    "sgemm_bf16_nt",
    "sgemm_bf16_nn",
    "eadd_scaled_bf16",
    "slice_cols_bf16",
    "concat_cols_bf16",
    "bf16_to_f32",
    "f32_to_bf16",
];

/// Build the single-translation-unit NVRTC CUDA source by inlining [`CUDA_COMMON_CUH`]
/// ahead of [`CUDA_KERNELS_CU`] with `KLEARU_EXOTIC_INLINE_COMMON` defined.
pub fn cuda_full_source() -> String {
    let mut src = String::with_capacity(
        40 + CUDA_COMMON_CUH.len() + CUDA_KERNELS_CU.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(CUDA_COMMON_CUH);
    src.push('\n');
    src.push_str(CUDA_KERNELS_CU);
    src
}

/// Build the single-translation-unit NVRTC CUDA source for the 6 Systems A–L kernels.
pub fn cuda_al_full_source() -> String {
    let mut src = String::with_capacity(
        40 + CUDA_COMMON_CUH.len() + CUDA_AL_KERNELS_CU.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(CUDA_COMMON_CUH);
    src.push('\n');
    src.push_str(CUDA_AL_KERNELS_CU);
    src
}

/// Build the single-translation-unit HIPRTC HIP source for the 6 Systems A–L kernels.
pub fn hip_al_full_source() -> String {
    let mut src = String::with_capacity(
        40 + HIP_COMMON_HPP.len() + HIP_AL_KERNELS_HIP.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(HIP_COMMON_HPP);
    src.push('\n');
    src.push_str(HIP_AL_KERNELS_HIP);
    src
}

/// Build the single-translation-unit NVRTC CUDA source for the 6 Systems M–V kernels.
pub fn cuda_mv_full_source() -> String {
    let mut src = String::with_capacity(
        40 + CUDA_COMMON_CUH.len() + CUDA_MV_KERNELS_CU.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(CUDA_COMMON_CUH);
    src.push('\n');
    src.push_str(CUDA_MV_KERNELS_CU);
    src
}

/// Build the single-translation-unit HIPRTC HIP source for the 6 Systems M–V kernels.
pub fn hip_mv_full_source() -> String {
    let mut src = String::with_capacity(
        40 + HIP_COMMON_HPP.len() + HIP_MV_KERNELS_HIP.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(HIP_COMMON_HPP);
    src.push('\n');
    src.push_str(HIP_MV_KERNELS_HIP);
    src
}

/// Build the single-translation-unit NVRTC CUDA source for the 6 Systems W–AF kernels.
pub fn cuda_waf_full_source() -> String {
    let mut src = String::with_capacity(
        40 + CUDA_COMMON_CUH.len() + CUDA_WAF_KERNELS_CU.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(CUDA_COMMON_CUH);
    src.push('\n');
    src.push_str(CUDA_WAF_KERNELS_CU);
    src
}

/// Build the single-translation-unit HIPRTC HIP source for the 6 Systems W–AF kernels.
pub fn hip_waf_full_source() -> String {
    let mut src = String::with_capacity(
        40 + HIP_COMMON_HPP.len() + HIP_WAF_KERNELS_HIP.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(HIP_COMMON_HPP);
    src.push('\n');
    src.push_str(HIP_WAF_KERNELS_HIP);
    src
}

/// Build the single-translation-unit NVRTC CUDA source for all 24 GPU training/backward/optimizer kernels.
pub fn cuda_train_full_source() -> String {
    let mut src = String::with_capacity(
        40 + CUDA_COMMON_CUH.len() + CUDA_TRAIN_KERNELS_CU.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(CUDA_COMMON_CUH);
    src.push('\n');
    src.push_str(CUDA_TRAIN_KERNELS_CU);
    src
}

/// Build the single-translation-unit HIPRTC HIP source for all 24 GPU training/backward/optimizer kernels.
pub fn hip_train_full_source() -> String {
    let mut src = String::with_capacity(
        40 + HIP_COMMON_HPP.len() + HIP_TRAIN_KERNELS_HIP.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(HIP_COMMON_HPP);
    src.push('\n');
    src.push_str(HIP_TRAIN_KERNELS_HIP);
    src
}

/// Build the single-translation-unit HIPRTC HIP source by inlining [`HIP_COMMON_HPP`]
/// ahead of [`HIP_KERNELS_HIP`] with `KLEARU_EXOTIC_INLINE_COMMON` defined.
pub fn hip_full_source() -> String {
    let mut src = String::with_capacity(
        40 + HIP_COMMON_HPP.len() + HIP_KERNELS_HIP.len(),
    );
    src.push_str("#define KLEARU_EXOTIC_INLINE_COMMON 1\n");
    src.push_str(HIP_COMMON_HPP);
    src.push('\n');
    src.push_str(HIP_KERNELS_HIP);
    src
}

// ============================================================================
// Raw Cross-Platform Dynamic Library Loader (Zero External Dependencies)
// ============================================================================

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) struct DynLib {
    handle: *mut std::ffi::c_void,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
unsafe impl Send for DynLib {}

#[cfg(any(feature = "cuda", feature = "hip"))]
unsafe impl Sync for DynLib {}

#[cfg(all(any(feature = "cuda", feature = "hip"), unix))]
mod dynlib_os {
    use std::ffi::{c_char, c_int, c_void};

    #[cfg(target_os = "macos")]
    pub const DLOPEN_FLAGS: c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL

    #[cfg(not(target_os = "macos"))]
    pub const DLOPEN_FLAGS: c_int = 0x2; // RTLD_NOW | RTLD_LOCAL (0 on Linux)

    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
    }
}

#[cfg(all(any(feature = "cuda", feature = "hip"), windows))]
mod dynlib_os {
    use std::ffi::{c_char, c_void};

    extern "system" {
        pub fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        pub fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        pub fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl DynLib {
    /// Attempt to open the first available shared library from `names`.
    pub(crate) fn open_any(names: &[&str]) -> Result<Self, GpuError> {
        use std::ffi::CString;

        for &name in names {
            let Ok(c_name) = CString::new(name) else {
                continue;
            };
            #[cfg(unix)]
            let handle = unsafe { dynlib_os::dlopen(c_name.as_ptr(), dynlib_os::DLOPEN_FLAGS) };
            #[cfg(windows)]
            let handle = unsafe { dynlib_os::LoadLibraryA(c_name.as_ptr()) };
            #[cfg(not(any(unix, windows)))]
            let handle: *mut std::ffi::c_void = std::ptr::null_mut();

            if !handle.is_null() {
                return Ok(Self { handle });
            }
        }
        Err(GpuError::LibraryNotFound(format!(
            "none of [{}] could be loaded",
            names.join(", ")
        )))
    }

    /// Resolve a symbol pointer from the dynamic library and transmute it to `T`.
    ///
    /// # Safety
    /// `T` must be a function pointer (or raw pointer) with the exact C/system ABI of `name`,
    /// and must have the same size as `*mut c_void`.
    pub(crate) unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, GpuError> {
        use std::ffi::{c_void, CString};

        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
        let c_name = CString::new(name)
            .map_err(|_| GpuError::SymbolNotFound(format!("invalid NUL in symbol name: {name}")))?;

        #[cfg(unix)]
        let ptr = dynlib_os::dlsym(self.handle, c_name.as_ptr());
        #[cfg(windows)]
        let ptr = dynlib_os::GetProcAddress(self.handle, c_name.as_ptr());
        #[cfg(not(any(unix, windows)))]
        let ptr: *mut c_void = std::ptr::null_mut();

        if ptr.is_null() {
            return Err(GpuError::SymbolNotFound(name.to_string()));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
    }

    /// Resolve the first matching symbol from `names` (e.g., CUDA `_v2` with legacy fallback).
    ///
    /// # Safety
    /// Same requirements as [`DynLib::symbol`].
    #[cfg(feature = "cuda")]
    pub(crate) unsafe fn symbol_any<T: Copy>(&self, names: &[&str]) -> Result<T, GpuError> {
        for &name in names {
            if let Ok(sym) = self.symbol::<T>(name) {
                return Ok(sym);
            }
        }
        Err(GpuError::SymbolNotFound(format!(
            "none of [{}] found",
            names.join(", ")
        )))
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            #[cfg(unix)]
            unsafe {
                let _ = dynlib_os::dlclose(self.handle);
            }
            #[cfg(windows)]
            unsafe {
                let _ = dynlib_os::FreeLibrary(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

// ============================================================================
// Pure-CPU Precompute & Conversion Helpers (Shared by Metal, CUDA, and HIP)
// ============================================================================

/// Build bit-packed `u32` Kerdock / Gold MUB diagonal sign masks bit-exact with
/// [`crate::etf::AnalyticEtf::new`], ready for direct GPU upload into `etf_apply_signs_bf16`.
///
/// Layout: `[num_bases * dim.div_ceil(32)]` `u32` words; bit `(i & 31)` of word `(i >> 5)`
/// in base `m` is `1` for `-1.0` and `0` for `+1.0`.
pub fn etf_sign_masks_u32(dim: usize, num_bases: usize) -> Vec<u32> {
    assert!(
        dim >= 4 && dim.is_power_of_two(),
        "etf_sign_masks_u32: dim must be a power of 2 >= 4, got {dim}"
    );
    assert!(num_bases >= 1, "etf_sign_masks_u32: num_bases must be >= 1");

    let gf2_poly = |deg: u32| -> u32 {
        match deg {
            1 => 0x3,
            2 => 0x7,
            3 => 0xB,
            4 => 0x13,
            5 => 0x25,
            6 => 0x43,
            7 => 0x83,
            8 => 0x11D,
            9 => 0x211,
            10 => 0x409,
            11 => 0x805,
            12 => 0x1053,
            13 => 0x201B,
            14 => 0x402B,
            15 => 0x8003,
            16 => 0x1002D,
            _ => panic!("unsupported GF(2^r) degree {deg}; supported range is 1..=16"),
        }
    };
    let gf2_mul = |mut a: u32, mut b: u32, r: u32, poly: u32| -> u32 {
        let hi = 1u32 << r;
        let mut res = 0u32;
        for _ in 0..r {
            if (b & 1) != 0 {
                res ^= a;
            }
            a <<= 1;
            if (a & hi) != 0 {
                a ^= poly;
            }
            b >>= 1;
        }
        res
    };

    let n = dim.trailing_zeros();
    let wpb = dim.div_ceil(32);
    let mut masks = vec![0u32; num_bases * wpb];

    if n % 2 == 0 {
        let r = n / 2;
        let field_size = 1usize << r;
        let poly_r = gf2_poly(r);
        let mut mul_b = vec![0u32; field_size];
        for m in 1..num_bases {
            let base_off = m * wpb;
            if m < field_size {
                let alpha = m as u32;
                for b in 0..field_size {
                    mul_b[b] = gf2_mul(alpha, b as u32, r, poly_r);
                }
                for a in 0..field_size {
                    let a_u32 = a as u32;
                    let a_shift = a << r;
                    for b in 0..field_size {
                        if ((a_u32 & mul_b[b]).count_ones() & 1) != 0 {
                            let idx = a_shift | b;
                            masks[base_off + (idx >> 5)] |= 1u32 << (idx & 31);
                        }
                    }
                }
            } else {
                let alpha = ((m % (field_size - 1)) + 1) as u32;
                let quad_a = ((m / (field_size - 1)) as u32).wrapping_mul(0x9E37_79B9)
                    & ((field_size as u32) - 1);
                let quad_b = (((m as u32) ^ (m as u32 >> 2)).wrapping_mul(0x517C_C1B7))
                    & ((field_size as u32) - 1);
                for b in 0..field_size {
                    mul_b[b] = gf2_mul(alpha, b as u32, r, poly_r);
                }
                for a in 0..field_size {
                    let a_u32 = a as u32;
                    let a_shift = a << r;
                    let qa = if quad_a != 0 {
                        let a2 = gf2_mul(a_u32, a_u32, r, poly_r);
                        (a_u32 & gf2_mul(quad_a, a2, r, poly_r)).count_ones() & 1
                    } else {
                        0
                    };
                    for b in 0..field_size {
                        let b_u32 = b as u32;
                        let qb = if quad_b != 0 {
                            let b2 = gf2_mul(b_u32, b_u32, r, poly_r);
                            (b_u32 & gf2_mul(quad_b, b2, r, poly_r)).count_ones() & 1
                        } else {
                            0
                        };
                        let bil = (a_u32 & mul_b[b]).count_ones() & 1;
                        if (bil ^ qa ^ qb) != 0 {
                            let idx = a_shift | b;
                            masks[base_off + (idx >> 5)] |= 1u32 << (idx & 31);
                        }
                    }
                }
            }
        }
    } else {
        let poly_n = gf2_poly(n);
        let mut x_cubed = vec![0u32; dim];
        for x in 0..dim {
            let xu = x as u32;
            let x2 = gf2_mul(xu, xu, n, poly_n);
            x_cubed[x] = gf2_mul(x2, xu, n, poly_n);
        }
        for m in 1..num_bases {
            let base_off = m * wpb;
            if m < dim {
                let alpha = m as u32;
                for x in 0..dim {
                    if (gf2_mul(alpha, x_cubed[x], n, poly_n) & 1) != 0 {
                        masks[base_off + (x >> 5)] |= 1u32 << (x & 31);
                    }
                }
            } else {
                let alpha = ((m % (dim - 1)) + 1) as u32;
                let beta = (((m / (dim - 1)) % (dim - 1)) + 1) as u32;
                for x in 0..dim {
                    let xu = x as u32;
                    let x2 = gf2_mul(xu, xu, n, poly_n);
                    let x4 = gf2_mul(x2, x2, n, poly_n);
                    let x5 = gf2_mul(x4, xu, n, poly_n);
                    let bit = (gf2_mul(alpha, x_cubed[x], n, poly_n)
                        ^ gf2_mul(beta, x5, n, poly_n))
                        & 1;
                    if bit != 0 {
                        masks[base_off + (x >> 5)] |= 1u32 << (x & 31);
                    }
                }
            }
        }
    }

    masks
}

/// Precompute interleaved `float2` (`[re0, im0, re1, im1, ...]`) GPU lookup tables
/// `(g_hat, h_hat, twist)` from a [`crate::ldr::LdrOperator`] for repeated `O(alpha * n log n)`
/// calls to `ldr_fft_apply_bf16`.
///
/// - `g_hat`: `[max(alpha * n, 1) * 2]` floats (`DFT(g_j)` for `j in 0..alpha`)
/// - `h_hat`: `[max(alpha * n, 1) * 2]` floats (`DFT(D_w h_j)` for `j in 0..alpha`)
/// - `twist`: `[n * 2]` floats (`exp(i * pi * k / n)` for `k in 0..n`)
pub fn precompute_ldr_gpu_tables(op: &crate::ldr::LdrOperator) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    use crate::ldr::{fft_f32_real, fft_inplace, Complex};

    let n = op.n;
    let alpha = op.alpha;
    let step = std::f64::consts::PI / (n as f64);
    let twist_c: Vec<Complex> = (0..n)
        .map(|k| Complex::from_polar(1.0, step * (k as f64)))
        .collect();

    let mut twist_f32 = Vec::with_capacity(n * 2);
    for z in &twist_c {
        twist_f32.push(z.re as f32);
        twist_f32.push(z.im as f32);
    }

    let mut g_hat_f32 = Vec::with_capacity(alpha * n * 2);
    let mut h_hat_f32 = Vec::with_capacity(alpha * n * 2);
    for j in 0..alpha {
        let fg = fft_f32_real(&op.g[j * n..(j + 1) * n]);
        for z in &fg {
            g_hat_f32.push(z.re as f32);
            g_hat_f32.push(z.im as f32);
        }
        let mut fh: Vec<Complex> = op.h[j * n..(j + 1) * n]
            .iter()
            .zip(twist_c.iter())
            .map(|(&v, &w)| w.scale(v as f64))
            .collect();
        fft_inplace(&mut fh);
        for z in &fh {
            h_hat_f32.push(z.re as f32);
            h_hat_f32.push(z.im as f32);
        }
    }

    if g_hat_f32.is_empty() {
        g_hat_f32.extend_from_slice(&[0.0f32; 2]);
        h_hat_f32.extend_from_slice(&[0.0f32; 2]);
    }
    (g_hat_f32, h_hat_f32, twist_f32)
}

/// Convert a host `f32` slice into IEEE-754 BF16 raw `u16` bits using `half::bf16`.
#[inline]
pub fn f32_slice_to_bf16_u16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect()
}

/// Convert raw IEEE-754 BF16 `u16` bits into a host `Vec<f32>` using `half::bf16`.
#[inline]
pub fn bf16_u16_to_f32_vec(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&bits| bf16::from_bits(bits).to_f32()).collect()
}

/// Shared CPU top-k candidate selection from positive/negative tropical `(max, +)` scores.
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
pub(crate) fn tropical_select_candidates_from_scores(
    s_pos: &[f32],
    s_neg: &[f32],
    seq_q: usize,
    seq_k: usize,
    top_k: usize,
) -> Vec<Vec<usize>> {
    let k_sel = top_k.min(seq_k);
    if seq_q == 0 {
        return Vec::new();
    }
    if k_sel == 0 {
        return vec![Vec::new(); seq_q];
    }

    let mut out = Vec::with_capacity(seq_q);
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(seq_k);
    for i in 0..seq_q {
        scored.clear();
        let row_off = i * seq_k;
        for j in 0..seq_k {
            let sp = s_pos[row_off + j];
            let sn = s_neg[row_off + j];
            let has_pos = sp > -500.0;
            let has_neg = sn > -500.0;
            let score = match (has_pos, has_neg) {
                (true, false) => 100.0 + sp,
                (false, true) => -100.0 - sn,
                (false, false) => 0.0,
                (true, true) => {
                    if sp > sn {
                        let margin = (1.0 - (sn - sp).exp()).max(1e-7).ln();
                        100.0 + sp + margin
                    } else if sn > sp {
                        let margin = (1.0 - (sp - sn).exp()).max(1e-7).ln();
                        -100.0 - (sn + margin)
                    } else {
                        0.0
                    }
                }
            };
            scored.push((j, score));
        }
        if k_sel < seq_k {
            scored.select_nth_unstable_by(k_sel - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(k_sel);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.push(scored.iter().map(|&(idx, _)| idx).collect());
    }
    out
}

/// Checked conversion of a `usize` kernel dimension/argument to `u32`.
#[cfg(any(feature = "cuda", feature = "hip", all(feature = "metal", target_os = "macos")))]
#[inline]
pub(crate) fn checked_u32(v: usize, label: &str) -> Result<u32, GpuError> {
    u32::try_from(v).map_err(|_| {
        GpuError::InvalidArgument(format!("{label} ({v}) exceeds u32::MAX"))
    })
}

/// Checked conversion of a `usize` kernel dimension/argument to `i32`.
#[cfg(any(feature = "cuda", feature = "hip"))]
#[inline]
pub(crate) fn checked_i32(v: usize, label: &str) -> Result<i32, GpuError> {
    i32::try_from(v).map_err(|_| {
        GpuError::InvalidArgument(format!("{label} ({v}) exceeds i32::MAX"))
    })
}

// ============================================================================
// Pure-CPU Unit Tests (Zero GPU Execution)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Extract normalized C parameter list `( ... )` for an `extern "C" __global__ ... void <name>(`
    /// kernel declaration in CUDA or HIP source.
    fn extract_kernel_params(src: &str, name: &str) -> Option<String> {
        let needle = format!("void {name}(");
        let pos = src.find(&needle)?;
        // Check that `extern "C" __global__` precedes `void <name>(` on the same declaration line.
        let line_start = src[..pos].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let prefix = &src[line_start..pos];
        if !prefix.contains("extern \"C\"") || !prefix.contains("__global__") {
            return None;
        }
        let open_paren = pos + needle.len() - 1;
        let rest = &src[open_paren + 1..];
        let close_rel = rest.find(')')?;
        let raw_params = &rest[..close_rel];
        // Normalize all whitespace runs to single spaces for exact ABI comparison.
        let normalized = raw_params.split_whitespace().collect::<Vec<_>>().join(" ");
        Some(normalized)
    }

    /// Parse the 12 hex constants in `GOLAY_G_ROWS[12] = { ... };` from a C++/CUDA/HIP header.
    fn parse_golay_g_rows(header: &str) -> Vec<u32> {
        let start = header
            .find("GOLAY_G_ROWS[12]")
            .expect("GOLAY_G_ROWS[12] declaration not found");
        let after = &header[start..];
        let brace_open = after.find('{').expect("missing '{' for GOLAY_G_ROWS");
        let brace_close = after[brace_open..]
            .find('}')
            .expect("missing '}' for GOLAY_G_ROWS");
        let body = &after[brace_open + 1..brace_open + brace_close];
        body.split(',')
            .map(|tok| tok.trim())
            .filter(|tok| !tok.is_empty())
            .map(|tok| {
                let hex = tok
                    .strip_prefix("0x")
                    .or_else(|| tok.strip_prefix("0X"))
                    .expect("expected 0x hex literal");
                let hex = hex.trim_end_matches(['u', 'U', 'l', 'L']);
                u32::from_str_radix(hex, 16).expect("invalid hex literal in GOLAY_G_ROWS")
            })
            .collect()
    }

    #[test]
    fn test_all_27_cuda_and_hip_kernels_declared_with_matching_abi() {
        assert_eq!(EXOTIC_KERNEL_NAMES.len(), 27);
        let unique: std::collections::HashSet<&str> = EXOTIC_KERNEL_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 27, "duplicate entry in EXOTIC_KERNEL_NAMES");

        for &name in &EXOTIC_KERNEL_NAMES {
            let cuda_params = extract_kernel_params(CUDA_KERNELS_CU, name)
                .unwrap_or_else(|| panic!("CUDA kernel `{name}` missing `extern \"C\" __global__ void {name}(`"));
            let hip_params = extract_kernel_params(HIP_KERNELS_HIP, name)
                .unwrap_or_else(|| panic!("HIP kernel `{name}` missing `extern \"C\" __global__ ... void {name}(`"));
            assert_eq!(
                cuda_params, hip_params,
                "CUDA vs HIP ABI parameter mismatch for kernel `{name}`"
            );
        }
    }

    #[test]
    fn test_all_6_al_cuda_and_hip_kernels_declared_with_matching_abi() {
        assert_eq!(AL_KERNEL_NAMES.len(), 6);
        let unique: std::collections::HashSet<&str> = AL_KERNEL_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 6, "duplicate entry in AL_KERNEL_NAMES");

        for &name in &AL_KERNEL_NAMES {
            let cuda_params = extract_kernel_params(CUDA_AL_KERNELS_CU, name)
                .unwrap_or_else(|| panic!("CUDA A-L kernel `{name}` missing declaration"));
            let hip_params = extract_kernel_params(HIP_AL_KERNELS_HIP, name)
                .unwrap_or_else(|| panic!("HIP A-L kernel `{name}` missing declaration"));
            assert_eq!(
                cuda_params, hip_params,
                "CUDA vs HIP A-L ABI parameter mismatch for kernel `{name}`"
            );
            let hip_needle = format!("__launch_bounds__(256) void {name}(");
            assert!(
                HIP_AL_KERNELS_HIP.contains(&hip_needle),
                "HIP A-L kernel `{name}` must declare `__launch_bounds__(256)`"
            );
        }

        let cuda_al = cuda_al_full_source();
        assert!(cuda_al.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(cuda_al.contains("sigreg_epps_pulley_f32"));
        assert!(cuda_al.contains("aaa_barycentric_combine_bf16"));

        let hip_al = hip_al_full_source();
        assert!(hip_al.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(hip_al.contains("KLEARU_WAVE_SIZE"));
        assert!(hip_al.contains("sigreg_epps_pulley_f32"));
        assert!(hip_al.contains("aaa_barycentric_combine_bf16"));
    }

    #[test]
    fn test_all_24_train_cuda_and_hip_kernels_declared_with_matching_abi() {
        assert_eq!(TRAIN_KERNEL_NAMES.len(), 23);
        let unique: std::collections::HashSet<&str> = TRAIN_KERNEL_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 23, "duplicate entry in TRAIN_KERNEL_NAMES");

        for &name in &TRAIN_KERNEL_NAMES {
            let cuda_params = extract_kernel_params(CUDA_TRAIN_KERNELS_CU, name)
                .unwrap_or_else(|| panic!("CUDA train kernel `{name}` missing declaration"));
            let hip_params = extract_kernel_params(HIP_TRAIN_KERNELS_HIP, name)
                .unwrap_or_else(|| panic!("HIP train kernel `{name}` missing declaration"));
            assert_eq!(
                cuda_params, hip_params,
                "CUDA vs HIP train ABI parameter mismatch for kernel `{name}`"
            );
            let hip_needle = format!("__launch_bounds__(256) void {name}(");
            assert!(
                HIP_TRAIN_KERNELS_HIP.contains(&hip_needle),
                "HIP train kernel `{name}` must declare `__launch_bounds__(256)`"
            );
        }

        let cuda_train = cuda_train_full_source();
        assert!(cuda_train.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(cuda_train.contains("sgemm_tn_accum_f32"));
        assert!(cuda_train.contains("flash_attn_bwd_f32"));
        assert!(cuda_train.contains("grad_clip_scale_f32"));

        let hip_train = hip_train_full_source();
        assert!(hip_train.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(hip_train.contains("KLEARU_WAVE_SIZE"));
        assert!(hip_train.contains("subwave32_reduce_sum"));
        assert!(hip_train.contains("sgemm_tn_accum_f32"));
        assert!(hip_train.contains("grad_clip_scale_f32"));
    }

    #[test]
    fn test_all_97_gpu_kernels_unique_and_accounted_for() {
        let total = EXOTIC_KERNEL_NAMES.len()
            + NN_KERNEL_NAMES.len()
            + AL_KERNEL_NAMES.len()
            + MV_KERNEL_NAMES.len()
            + WAF_KERNEL_NAMES.len()
            + TRAIN_KERNEL_NAMES.len();
        assert_eq!(total, 97);
        assert_eq!(TOTAL_GPU_KERNEL_COUNT, 97);
        assert_eq!(ALL_GPU_KERNEL_COUNT, 97);

        let mut all_unique = std::collections::HashSet::with_capacity(TOTAL_GPU_KERNEL_COUNT);
        for &name in EXOTIC_KERNEL_NAMES
            .iter()
            .chain(NN_KERNEL_NAMES.iter())
            .chain(AL_KERNEL_NAMES.iter())
            .chain(MV_KERNEL_NAMES.iter())
            .chain(WAF_KERNEL_NAMES.iter())
            .chain(TRAIN_KERNEL_NAMES.iter())
        {
            assert!(
                all_unique.insert(name),
                "duplicate GPU kernel symbol across modules: `{name}`"
            );
        }
        assert_eq!(all_unique.len(), TOTAL_GPU_KERNEL_COUNT);
    }

    #[test]
    fn test_all_6_mv_cuda_and_hip_kernels_declared_with_matching_abi() {
        assert_eq!(MV_KERNEL_NAMES.len(), 6);
        let unique: std::collections::HashSet<&str> = MV_KERNEL_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 6, "duplicate entry in MV_KERNEL_NAMES");

        for &name in &MV_KERNEL_NAMES {
            let cuda_params = extract_kernel_params(CUDA_MV_KERNELS_CU, name)
                .unwrap_or_else(|| panic!("CUDA M-V kernel `{name}` missing declaration"));
            let hip_params = extract_kernel_params(HIP_MV_KERNELS_HIP, name)
                .unwrap_or_else(|| panic!("HIP M-V kernel `{name}` missing declaration"));
            assert_eq!(
                cuda_params, hip_params,
                "CUDA vs HIP M-V ABI parameter mismatch for kernel `{name}`"
            );
        }

        let cuda_mv = cuda_mv_full_source();
        assert!(cuda_mv.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(cuda_mv.contains("lorentz_distance_attn_f32"));
        assert!(cuda_mv.contains("kalman_rank1_update_f32"));

        let hip_mv = hip_mv_full_source();
        assert!(hip_mv.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(hip_mv.contains("KLEARU_WAVE_SIZE"));
        assert!(hip_mv.contains("lorentz_distance_attn_f32"));
        assert!(hip_mv.contains("kalman_rank1_update_f32"));
    }

    #[test]
    fn test_all_6_waf_cuda_and_hip_kernels_declared_with_matching_abi() {
        assert_eq!(WAF_KERNEL_NAMES.len(), 6);
        let unique: std::collections::HashSet<&str> = WAF_KERNEL_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 6, "duplicate entry in WAF_KERNEL_NAMES");

        for &name in &WAF_KERNEL_NAMES {
            let cuda_params = extract_kernel_params(CUDA_WAF_KERNELS_CU, name)
                .unwrap_or_else(|| panic!("CUDA W-AF kernel `{name}` missing declaration"));
            let hip_params = extract_kernel_params(HIP_WAF_KERNELS_HIP, name)
                .unwrap_or_else(|| panic!("HIP W-AF kernel `{name}` missing declaration"));
            assert_eq!(
                cuda_params, hip_params,
                "CUDA vs HIP W-AF ABI parameter mismatch for kernel `{name}`"
            );
        }

        let cuda_waf = cuda_waf_full_source();
        assert!(cuda_waf.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(cuda_waf.contains("birkhoff_sinkhorn_log_f32"));
        assert!(cuda_waf.contains("mmd_imq_grad_flow_f32"));

        let hip_waf = hip_waf_full_source();
        assert!(hip_waf.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(hip_waf.contains("KLEARU_WAVE_SIZE"));
        assert!(hip_waf.contains("birkhoff_sinkhorn_log_f32"));
        assert!(hip_waf.contains("mmd_imq_grad_flow_f32"));
    }

    #[test]
    fn test_cuda_and_hip_golay_constants_match_rust_exact() {
        let cuda_rows = parse_golay_g_rows(CUDA_COMMON_CUH);
        let hip_rows = parse_golay_g_rows(HIP_COMMON_HPP);
        assert_eq!(cuda_rows.len(), 12);
        assert_eq!(hip_rows.len(), 12);
        assert_eq!(
            cuda_rows.as_slice(),
            &crate::leech::GOLAY_G_ROWS[..],
            "CUDA GOLAY_G_ROWS mismatch vs crate::leech::GOLAY_G_ROWS"
        );
        assert_eq!(
            hip_rows.as_slice(),
            &crate::leech::GOLAY_G_ROWS[..],
            "HIP GOLAY_G_ROWS mismatch vs crate::leech::GOLAY_G_ROWS"
        );
    }

    #[test]
    fn test_full_source_inlining_and_precompute_helpers() {
        // 1. Source inlining
        let cuda_src = cuda_full_source();
        assert!(cuda_src.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(cuda_src.contains("GOLAY_G_ROWS"));
        assert!(cuda_src.contains("fwht_block_bf16"));
        assert!(cuda_src.contains("f32_to_bf16"));

        let hip_src = hip_full_source();
        assert!(hip_src.starts_with("#define KLEARU_EXOTIC_INLINE_COMMON 1\n"));
        assert!(hip_src.contains("KLEARU_WAVE_SIZE"));
        assert!(hip_src.contains("fwht_block_bf16"));
        assert!(hip_src.contains("f32_to_bf16"));

        // 2. ETF sign masks bit-exact vs AnalyticEtf (both even and odd dims, standard & extended bases)
        for &(dim, num_bases) in &[(16usize, 4usize), (16, 6), (64, 8), (8, 4), (8, 10), (32, 6)] {
            let etf = crate::etf::AnalyticEtf::new(dim, num_bases);
            let masks = etf_sign_masks_u32(dim, num_bases);
            let wpb = dim.div_ceil(32);
            assert_eq!(masks.len(), num_bases * wpb);

            let ones = vec![1.0f32; dim];
            let mut y_ref = vec![0.0f32; num_bases * dim];
            etf.analysis(&ones, &mut y_ref);

            let scale = 1.0f32 / (num_bases as f32).sqrt();
            for m in 0..num_bases {
                // FWHT is self-inverse, so FWHT(y_ref[m]) == scale * sigma_m
                let mut recovered = y_ref[m * dim..(m + 1) * dim].to_vec();
                crate::e8::fwht_block_inplace(&mut recovered, dim);
                for i in 0..dim {
                    let bit = (masks[m * wpb + (i >> 5)] >> (i & 31)) & 1;
                    let expected = if bit != 0 { -scale } else { scale };
                    assert!(
                        (recovered[i] - expected).abs() < 1e-5,
                        "ETF sign bit mismatch at dim={dim} bases={num_bases} m={m} i={i}: got {} expected {}",
                        recovered[i],
                        expected
                    );
                }
            }
        }

        // 3. LDR GPU table precomputation matches LdrOperator::forward
        let n = 16usize;
        let alpha = 3usize;
        let g: Vec<f32> = (0..alpha * n).map(|i| ((i as f32 * 0.37).sin()) * 0.5).collect();
        let h: Vec<f32> = (0..alpha * n).map(|i| ((i as f32 * 0.53).cos()) * 0.5).collect();
        let op = crate::ldr::LdrOperator::new(n, alpha, g, h);
        let (g_hat, h_hat, twist) = precompute_ldr_gpu_tables(&op);
        assert_eq!(g_hat.len(), alpha * n * 2);
        assert_eq!(h_hat.len(), alpha * n * 2);
        assert_eq!(twist.len(), n * 2);

        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 7.5) * 0.25).collect();
        let mut y_ref = vec![0.0f32; n];
        op.forward(&x, &mut y_ref);

        // Execute the exact `ldr_fft_apply_bf16` algorithm in f64/f32 using the precomputed GPU tables
        use crate::ldr::{fft_inplace, ifft_inplace, Complex};
        let tw: Vec<Complex> = (0..n)
            .map(|k| Complex::new(twist[2 * k] as f64, twist[2 * k + 1] as f64))
            .collect();
        let mut fx_tw: Vec<Complex> = (0..n)
            .map(|k| tw[k].scale(x[k] as f64))
            .collect();
        fft_inplace(&mut fx_tw);

        let mut acc = vec![Complex::zero(); n];
        for j in 0..alpha {
            let mut work: Vec<Complex> = (0..n)
                .map(|k| {
                    let off = (j * n + k) * 2;
                    let hh = Complex::new(h_hat[off] as f64, h_hat[off + 1] as f64);
                    hh * fx_tw[k]
                })
                .collect();
            ifft_inplace(&mut work);
            let mut u: Vec<Complex> = (0..n)
                .map(|k| {
                    let re = work[k].re * tw[k].re + work[k].im * tw[k].im;
                    Complex::new(re, 0.0)
                })
                .collect();
            fft_inplace(&mut u);
            for k in 0..n {
                let off = (j * n + k) * 2;
                let gg = Complex::new(g_hat[off] as f64, g_hat[off + 1] as f64);
                acc[k] += gg * u[k];
            }
        }
        ifft_inplace(&mut acc);
        for i in 0..n {
            assert!(
                ((acc[i].re as f32) - y_ref[i]).abs() < 1e-5,
                "LDR GPU table mismatch at i={i}: got {} expected {}",
                acc[i].re,
                y_ref[i]
            );
        }

        // Alpha == 0 sentinel table length
        let op0 = crate::ldr::LdrOperator::new(8, 0, Vec::new(), Vec::new());
        let (g0, h0, t0) = precompute_ldr_gpu_tables(&op0);
        assert_eq!(g0, vec![0.0, 0.0]);
        assert_eq!(h0, vec![0.0, 0.0]);
        assert_eq!(t0.len(), 16);

        // 4. BF16 <-> FP32 conversion helpers
        let vals = [0.0f32, -0.0, 1.0, -3.5, 42.25, f32::INFINITY, f32::NEG_INFINITY];
        let bits = f32_slice_to_bf16_u16(&vals);
        let back = bf16_u16_to_f32_vec(&bits);
        for (a, b) in vals.iter().zip(back.iter()) {
            assert_eq!(a.to_bits() >> 16, b.to_bits() >> 16);
        }
        let nan_bits = f32_slice_to_bf16_u16(&[f32::NAN]);
        assert!(bf16_u16_to_f32_vec(&nan_bits)[0].is_nan());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cuda_missing_driver_returns_clean_err() {
        let res = cuda::CudaContext::new(0);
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
                "unexpected CUDA error variant: {e:?}"
            );
        }
    }

    #[cfg(feature = "hip")]
    #[test]
    fn test_hip_missing_driver_returns_clean_err() {
        let res = hip::HipContext::new(0);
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
                "unexpected HIP error variant: {e:?}"
            );
        }
    }
}
