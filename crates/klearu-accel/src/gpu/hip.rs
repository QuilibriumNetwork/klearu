//! AMD ROCm HIP Runtime API & HIPRTC runtime FFI + full 27-kernel exotic GPU launcher.
//!
//! Dynamically loads `libamdhip64` (`amdhip64.dll` on Windows) and `libhiprtc` (`hiprtc.dll`
//! on Windows) at runtime with zero crates.io dependencies and zero ABI-fragile
//! `hipDeviceProp_t` struct assumptions (portable across ROCm 5.x / 6.x / 7.x and both
//! CDNA Wave64 and RDNA Wave32 GPUs). On machines without an AMD ROCm runtime,
//! [`HipContext::new`] cleanly returns `Err(GpuError::LibraryNotFound(_))`.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::Arc;

use crate::gpu::{
    bf16_u16_to_f32_vec, checked_i32, checked_u32, f32_slice_to_bf16_u16, hip_al_full_source,
    hip_full_source, hip_mv_full_source, hip_train_full_source, hip_waf_full_source,
    precompute_ldr_gpu_tables, tropical_select_candidates_from_scores, DynLib, GpuError,
};
use crate::ldr::LdrOperator;
use crate::leech::LeechBits;

// ============================================================================
// Raw AMD HIP Runtime & HIPRTC C Types
// ============================================================================

type HipError = c_int;
type HipModule = *mut c_void;
pub(crate) type HipFunction = *mut c_void;
type HipStream = *mut c_void;
type HiprtcResult = c_int;
type HiprtcProgram = *mut c_void;

const HIP_SUCCESS: HipError = 0;
const HIPRTC_SUCCESS: HiprtcResult = 0;

// hipMemcpyKind enum values (stable across ROCm 4/5/6/7)
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

// hipDeviceAttributeWarpSize on ROCm
const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 87;

const HIP_RUNTIME_LIBS: &[&str] = &[
    "libamdhip64.so",
    "libamdhip64.so.6",
    "libamdhip64.so.5",
    "/opt/rocm/lib/libamdhip64.so",
    "/opt/rocm/lib/libamdhip64.so.6",
    "amdhip64.dll",
    "amdhip64_6.dll",
];

const HIPRTC_LIBS: &[&str] = &[
    "libhiprtc.so",
    "libhiprtc.so.6",
    "libhiprtc.so.5",
    "/opt/rocm/lib/libhiprtc.so",
    "/opt/rocm/lib/libhiprtc.so.6",
    "hiprtc.dll",
    "hiprtc0600.dll",
    "libamdhip64.so",
    "amdhip64.dll",
];

#[inline]
fn check_hip(code: HipError, op: &'static str) -> Result<(), GpuError> {
    if code == HIP_SUCCESS {
        Ok(())
    } else {
        Err(GpuError::DriverError { op, code })
    }
}

struct HipApi {
    _lib: DynLib,
    hip_get_device_count: unsafe extern "C" fn(*mut c_int) -> HipError,
    hip_set_device: unsafe extern "C" fn(c_int) -> HipError,
    hip_device_get_attribute: Option<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> HipError>,
    hip_device_get_name: Option<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError>,
    hip_device_synchronize: unsafe extern "C" fn() -> HipError,
    hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    hip_free: unsafe extern "C" fn(*mut c_void) -> HipError,
    hip_memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    hip_memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> HipError,
    hip_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipError,
    hip_module_unload: unsafe extern "C" fn(HipModule) -> HipError,
    hip_module_get_function:
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError,
    hip_module_launch_kernel: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

impl HipApi {
    fn load() -> Result<Self, GpuError> {
        let lib = DynLib::open_any(HIP_RUNTIME_LIBS)?;
        unsafe {
            Ok(Self {
                hip_get_device_count: lib.symbol("hipGetDeviceCount")?,
                hip_set_device: lib.symbol("hipSetDevice")?,
                hip_device_get_attribute: lib.symbol("hipDeviceGetAttribute").ok(),
                hip_device_get_name: lib.symbol("hipDeviceGetName").ok(),
                hip_device_synchronize: lib.symbol("hipDeviceSynchronize")?,
                hip_malloc: lib.symbol("hipMalloc")?,
                hip_free: lib.symbol("hipFree")?,
                hip_memcpy: lib.symbol("hipMemcpy")?,
                hip_memset: lib.symbol("hipMemset")?,
                hip_module_load_data: lib.symbol("hipModuleLoadData")?,
                hip_module_unload: lib.symbol("hipModuleUnload")?,
                hip_module_get_function: lib.symbol("hipModuleGetFunction")?,
                hip_module_launch_kernel: lib.symbol("hipModuleLaunchKernel")?,
                _lib: lib,
            })
        }
    }
}

struct HiprtcApi {
    _lib: DynLib,
    create_program: unsafe extern "C" fn(
        *mut HiprtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> HiprtcResult,
    destroy_program: unsafe extern "C" fn(*mut HiprtcProgram) -> HiprtcResult,
    compile_program: unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> HiprtcResult,
    get_program_log_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> HiprtcResult,
    get_program_log: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> HiprtcResult,
    get_code_size: unsafe extern "C" fn(HiprtcProgram, *mut usize) -> HiprtcResult,
    get_code: unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> HiprtcResult,
}

impl HiprtcApi {
    fn load() -> Result<Self, GpuError> {
        let lib = DynLib::open_any(HIPRTC_LIBS)?;
        unsafe {
            Ok(Self {
                create_program: lib.symbol("hiprtcCreateProgram")?,
                destroy_program: lib.symbol("hiprtcDestroyProgram")?,
                compile_program: lib.symbol("hiprtcCompileProgram")?,
                get_program_log_size: lib.symbol("hiprtcGetProgramLogSize")?,
                get_program_log: lib.symbol("hiprtcGetProgramLog")?,
                get_code_size: lib.symbol("hiprtcGetCodeSize")?,
                get_code: lib.symbol("hiprtcGetCode")?,
                _lib: lib,
            })
        }
    }
}

struct HiprtcProgramGuard<'a> {
    api: &'a HiprtcApi,
    prog: HiprtcProgram,
}

impl Drop for HiprtcProgramGuard<'_> {
    fn drop(&mut self) {
        if !self.prog.is_null() {
            unsafe {
                let _ = (self.api.destroy_program)(&mut self.prog);
            }
        }
    }
}

// ============================================================================
// HipContext & RAII HipBuffer
// ============================================================================

struct HipContextInner {
    api: Arc<HipApi>,
    device_ordinal: i32,
    device_name: String,
    warp_size: i32,
}

unsafe impl Send for HipContextInner {}
unsafe impl Sync for HipContextInner {}

impl HipContextInner {
    #[inline]
    fn ensure_current(&self) -> Result<(), GpuError> {
        check_hip(
            unsafe { (self.api.hip_set_device)(self.device_ordinal) },
            "hipSetDevice",
        )
    }
}

/// Active AMD ROCm HIP device context.
pub struct HipContext {
    inner: Arc<HipContextInner>,
}

impl std::fmt::Debug for HipContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipContext")
            .field("device_ordinal", &self.inner.device_ordinal)
            .field("device_name", &self.inner.device_name)
            .field("warp_size", &self.inner.warp_size)
            .finish()
    }
}

/// RAII AMD HIP device memory allocation (`Drop` frees device pointer via `hipFree`).
pub struct HipBuffer {
    inner: Arc<HipContextInner>,
    ptr: *mut c_void,
    len_bytes: usize,
}

unsafe impl Send for HipBuffer {}
unsafe impl Sync for HipBuffer {}

impl std::fmt::Debug for HipBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBuffer")
            .field("ptr", &self.ptr)
            .field("len_bytes", &self.len_bytes)
            .finish()
    }
}

impl HipBuffer {
    /// Logical byte length requested when this buffer was allocated.
    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Returns `true` if `len_bytes() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    /// Raw device pointer as a 64-bit integer address.
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.ptr as usize as u64
    }

    /// Raw device pointer (`void*`).
    #[inline]
    pub fn as_raw_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for HipBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.inner.api.hip_set_device)(self.inner.device_ordinal);
                let _ = (self.inner.api.hip_free)(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

impl HipContext {
    /// Initialize AMD HIP runtime and bind `device_ordinal`.
    pub fn new(device_ordinal: i32) -> Result<Self, GpuError> {
        if device_ordinal < 0 {
            return Err(GpuError::InvalidArgument(format!(
                "device_ordinal must be >= 0, got {device_ordinal}"
            )));
        }
        let api = Arc::new(HipApi::load()?);

        let mut count: c_int = 0;
        check_hip(
            unsafe { (api.hip_get_device_count)(&mut count) },
            "hipGetDeviceCount",
        )?;
        if device_ordinal >= count {
            return Err(GpuError::InvalidArgument(format!(
                "HIP device ordinal {device_ordinal} out of range (found {count} devices)"
            )));
        }
        check_hip(
            unsafe { (api.hip_set_device)(device_ordinal) },
            "hipSetDevice",
        )?;

        let device_name = if let Some(get_name) = api.hip_device_get_name {
            let mut buf = [0u8; 256];
            let rc = unsafe {
                get_name(
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len() as c_int,
                    device_ordinal,
                )
            };
            if rc == HIP_SUCCESS {
                unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("AMD HIP device {device_ordinal}")
            }
        } else {
            format!("AMD HIP device {device_ordinal}")
        };

        let warp_size = if let Some(get_attr) = api.hip_device_get_attribute {
            let mut ws: c_int = 64;
            let rc = unsafe { get_attr(&mut ws, HIP_DEVICE_ATTRIBUTE_WARP_SIZE, device_ordinal) };
            if rc == HIP_SUCCESS && (ws == 32 || ws == 64) {
                ws
            } else {
                64
            }
        } else {
            64
        };

        Ok(Self {
            inner: Arc::new(HipContextInner {
                api,
                device_ordinal,
                device_name,
                warp_size,
            }),
        })
    }

    /// HIP device ordinal.
    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        self.inner.device_ordinal
    }

    /// Human-readable AMD GPU device name.
    #[inline]
    pub fn device_name(&self) -> &str {
        &self.inner.device_name
    }

    /// Hardware wavefront width (`32` on RDNA, `64` on CDNA).
    #[inline]
    pub fn warp_size(&self) -> i32 {
        self.inner.warp_size
    }

    /// Block until all queued HIP operations on this device complete.
    pub fn synchronize(&self) -> Result<(), GpuError> {
        self.inner.ensure_current()?;
        check_hip(
            unsafe { (self.inner.api.hip_device_synchronize)() },
            "hipDeviceSynchronize",
        )
    }

    /// Allocate `bytes` of HIP device memory (always allocates at least 4 physical bytes).
    pub fn alloc(&self, bytes: usize) -> Result<HipBuffer, GpuError> {
        self.inner.ensure_current()?;
        let phys_bytes = bytes.max(4);
        let mut ptr: *mut c_void = ptr::null_mut();
        check_hip(
            unsafe { (self.inner.api.hip_malloc)(&mut ptr, phys_bytes) },
            "hipMalloc",
        )?;
        Ok(HipBuffer {
            inner: Arc::clone(&self.inner),
            ptr,
            len_bytes: bytes,
        })
    }

    /// Allocate a device buffer and copy raw host bytes into it.
    pub fn upload_bytes(&self, data: &[u8]) -> Result<HipBuffer, GpuError> {
        let buf = self.alloc(data.len())?;
        if !data.is_empty() {
            self.inner.ensure_current()?;
            check_hip(
                unsafe {
                    (self.inner.api.hip_memcpy)(
                        buf.ptr,
                        data.as_ptr() as *const c_void,
                        data.len(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy(H2D)",
            )?;
        }
        Ok(buf)
    }

    /// Convert host `f32` values to IEEE-754 BF16 (`u16`) and upload to device memory.
    pub fn upload_f32_as_bf16(&self, data: &[f32]) -> Result<HipBuffer, GpuError> {
        let bf16_u16 = f32_slice_to_bf16_u16(data);
        self.upload_bytes(bytemuck::cast_slice(&bf16_u16))
    }

    /// Upload host `f32` slice to device memory.
    pub fn upload_f32(&self, data: &[f32]) -> Result<HipBuffer, GpuError> {
        self.upload_bytes(bytemuck::cast_slice(data))
    }

    /// Upload host `u32` slice to device memory.
    pub fn upload_u32(&self, data: &[u32]) -> Result<HipBuffer, GpuError> {
        self.upload_bytes(bytemuck::cast_slice(data))
    }

    /// Upload host `i32` slice to device memory.
    pub fn upload_i32(&self, data: &[i32]) -> Result<HipBuffer, GpuError> {
        self.upload_bytes(bytemuck::cast_slice(data))
    }

    /// Upload host `i8` slice to device memory.
    pub fn upload_i8(&self, data: &[i8]) -> Result<HipBuffer, GpuError> {
        self.upload_bytes(bytemuck::cast_slice(data))
    }

    /// Copy `bytes` from device memory into a new host `Vec<u8>`.
    pub fn download_bytes(&self, buf: &HipBuffer, bytes: usize) -> Result<Vec<u8>, GpuError> {
        if bytes > buf.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "download_bytes requested {bytes} bytes from buffer of {} bytes",
                buf.len_bytes
            )));
        }
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            self.inner.ensure_current()?;
            check_hip(
                unsafe {
                    (self.inner.api.hip_memcpy)(
                        out.as_mut_ptr() as *mut c_void,
                        buf.ptr as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "hipMemcpy(D2H)",
            )?;
        }
        Ok(out)
    }

    /// Download `count` BF16 elements (`u16`) from device memory and convert to `Vec<f32>`.
    pub fn download_bf16_as_f32(
        &self,
        buf: &HipBuffer,
        count: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let bytes = count.checked_mul(2).ok_or_else(|| {
            GpuError::InvalidArgument("download_bf16_as_f32 byte size overflow".into())
        })?;
        let raw = self.download_bytes(buf, bytes)?;
        let u16s: &[u16] = bytemuck::cast_slice(&raw);
        Ok(bf16_u16_to_f32_vec(u16s))
    }

    /// Download `count` `f32` elements from device memory.
    pub fn download_f32(&self, buf: &HipBuffer, count: usize) -> Result<Vec<f32>, GpuError> {
        let bytes = count.checked_mul(4).ok_or_else(|| {
            GpuError::InvalidArgument("download_f32 byte size overflow".into())
        })?;
        let raw = self.download_bytes(buf, bytes)?;
        Ok(bytemuck::cast_slice::<u8, f32>(&raw).to_vec())
    }

    /// Download `count` `i16` elements from device memory.
    pub fn download_i16(&self, buf: &HipBuffer, count: usize) -> Result<Vec<i16>, GpuError> {
        let bytes = count.checked_mul(2).ok_or_else(|| {
            GpuError::InvalidArgument("download_i16 byte size overflow".into())
        })?;
        let raw = self.download_bytes(buf, bytes)?;
        Ok(bytemuck::cast_slice::<u8, i16>(&raw).to_vec())
    }

    /// Zero-fill the first `bytes` bytes of `buf`.
    pub fn memset_zero(&self, buf: &HipBuffer, bytes: usize) -> Result<(), GpuError> {
        if bytes > buf.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "memset_zero requested {bytes} bytes on buffer of {} bytes",
                buf.len_bytes
            )));
        }
        if bytes > 0 {
            self.inner.ensure_current()?;
            check_hip(
                unsafe { (self.inner.api.hip_memset)(buf.ptr, 0, bytes) },
                "hipMemset",
            )?;
        }
        Ok(())
    }

    /// Device-to-device copy of `bytes` from `src[src_byte_off..]` to `dst[dst_byte_off..]`.
    pub fn copy_d2d(
        &self,
        dst: &HipBuffer,
        dst_byte_off: usize,
        src: &HipBuffer,
        src_byte_off: usize,
        bytes: usize,
    ) -> Result<(), GpuError> {
        if dst_byte_off.saturating_add(bytes) > dst.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_d2d destination range [{dst_byte_off}..+{bytes}] exceeds buffer ({} bytes)",
                dst.len_bytes
            )));
        }
        if src_byte_off.saturating_add(bytes) > src.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "copy_d2d source range [{src_byte_off}..+{bytes}] exceeds buffer ({} bytes)",
                src.len_bytes
            )));
        }
        if bytes > 0 {
            self.inner.ensure_current()?;
            let dst_ptr = unsafe { (dst.ptr as *mut u8).add(dst_byte_off) as *mut c_void };
            let src_ptr = unsafe { (src.ptr as *const u8).add(src_byte_off) as *const c_void };
            check_hip(
                unsafe {
                    (self.inner.api.hip_memcpy)(
                        dst_ptr,
                        src_ptr,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                    )
                },
                "hipMemcpy(D2D)",
            )?;
        }
        Ok(())
    }

    /// Allocate a fresh device buffer with an exact device-to-device copy of `src`.
    pub fn clone_buffer(&self, src: &HipBuffer) -> Result<HipBuffer, GpuError> {
        let dst = self.alloc(src.len_bytes)?;
        self.copy_d2d(&dst, 0, src, 0, src.len_bytes)?;
        Ok(dst)
    }

    /// JIT-compile and load the 6 Systems A–L AMD HIP kernels (`al_kernels.hip`).
    pub fn load_al_module(self: &Arc<Self>) -> Result<HipAlKernels, GpuError> {
        HipAlKernels::compile(Arc::clone(self))
    }

    /// JIT-compile and load the 6 Systems M–V AMD HIP kernels (`mv_kernels.hip`).
    pub fn load_mv_module(self: &Arc<Self>) -> Result<HipMvKernels, GpuError> {
        HipMvKernels::compile(Arc::clone(self))
    }

    /// JIT-compile and load the 6 Systems W–AF AMD HIP kernels (`waf_kernels.hip`).
    pub fn load_waf_module(self: &Arc<Self>) -> Result<HipWafKernels, GpuError> {
        HipWafKernels::compile(Arc::clone(self))
    }

    /// JIT-compile and load all 24 GPU training, autograd & optimizer AMD HIP kernels (`train_kernels.hip`).
    pub fn load_train_module(self: &Arc<Self>) -> Result<HipTrainKernels, GpuError> {
        HipTrainKernels::compile(Arc::clone(self))
    }
}

// ============================================================================
// Reusable RAII HIPRTC-Compiled Module (`HipModuleHandle`)
// ============================================================================

/// RAII handle to a HIPRTC-compiled HSACO module (`hipModule_t`) shared by exotic and NN launchers.
pub(crate) struct HipModuleHandle {
    ctx: Arc<HipContext>,
    module: HipModule,
}

unsafe impl Send for HipModuleHandle {}
unsafe impl Sync for HipModuleHandle {}

impl Drop for HipModuleHandle {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.ctx.inner.api.hip_set_device)(self.ctx.inner.device_ordinal);
                let _ = (self.ctx.inner.api.hip_module_unload)(self.module);
            }
            self.module = ptr::null_mut();
        }
    }
}

impl HipModuleHandle {
    /// JIT-compile a single-translation-unit HIP source string via HIPRTC and load its HSACO.
    pub(crate) fn compile_hiprtc(
        ctx: Arc<HipContext>,
        full_src: &str,
        unit_name: &str,
    ) -> Result<Self, GpuError> {
        let hiprtc = HiprtcApi::load()?;
        let c_src = CString::new(full_src).map_err(|_| {
            GpuError::CompileError("HIP source unexpectedly contained NUL byte".into())
        })?;
        let c_name = CString::new(unit_name).map_err(|_| {
            GpuError::InvalidArgument("HIP unit name contained NUL byte".into())
        })?;

        ctx.inner.ensure_current()?;

        let mut prog: HiprtcProgram = ptr::null_mut();
        let res = unsafe {
            (hiprtc.create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if res != HIPRTC_SUCCESS {
            return Err(GpuError::DriverError {
                op: "hiprtcCreateProgram",
                code: res,
            });
        }
        let guard = HiprtcProgramGuard { api: &hiprtc, prog };

        let opt_std = CString::new("-std=c++17").unwrap();
        let mut owned_opts: Vec<CString> = vec![opt_std];
        if let Ok(arch) = std::env::var("KLEARU_HIP_ARCH") {
            let trimmed = arch.trim();
            if !trimmed.is_empty() {
                let opt = CString::new(format!("--offload-arch={trimmed}")).map_err(|_| {
                    GpuError::InvalidArgument("KLEARU_HIP_ARCH contained NUL byte".into())
                })?;
                owned_opts.push(opt);
            }
        }
        let opt_ptrs: Vec<*const c_char> = owned_opts.iter().map(|s| s.as_ptr()).collect();

        let compile_res = unsafe {
            (hiprtc.compile_program)(
                guard.prog,
                opt_ptrs.len() as c_int,
                opt_ptrs.as_ptr(),
            )
        };
        if compile_res != HIPRTC_SUCCESS {
            let mut log_size: usize = 0;
            let _ = unsafe { (hiprtc.get_program_log_size)(guard.prog, &mut log_size) };
            let mut log_buf = vec![0u8; log_size.max(1)];
            if log_size > 0 {
                let _ = unsafe {
                    (hiprtc.get_program_log)(guard.prog, log_buf.as_mut_ptr() as *mut c_char)
                };
            }
            let log_str = String::from_utf8_lossy(&log_buf)
                .trim_end_matches('\0')
                .to_string();
            return Err(GpuError::CompileError(format!(
                "hiprtcCompileProgram({unit_name}) failed (code {compile_res}): {log_str}"
            )));
        }

        let mut code_size: usize = 0;
        let code_sz_res = unsafe { (hiprtc.get_code_size)(guard.prog, &mut code_size) };
        if code_sz_res != HIPRTC_SUCCESS {
            return Err(GpuError::DriverError {
                op: "hiprtcGetCodeSize",
                code: code_sz_res,
            });
        }
        let mut hsaco = vec![0u8; code_size];
        let code_res =
            unsafe { (hiprtc.get_code)(guard.prog, hsaco.as_mut_ptr() as *mut c_char) };
        if code_res != HIPRTC_SUCCESS {
            return Err(GpuError::DriverError {
                op: "hiprtcGetCode",
                code: code_res,
            });
        }

        ctx.inner.ensure_current()?;
        let mut module: HipModule = ptr::null_mut();
        check_hip(
            unsafe {
                (ctx.inner.api.hip_module_load_data)(
                    &mut module,
                    hsaco.as_ptr() as *const c_void,
                )
            },
            "hipModuleLoadData",
        )?;

        Ok(Self { ctx, module })
    }

    #[inline]
    pub(crate) fn ctx(&self) -> &Arc<HipContext> {
        &self.ctx
    }

    pub(crate) fn get_function(&self, name: &str) -> Result<HipFunction, GpuError> {
        let cname = CString::new(name).map_err(|_| {
            GpuError::SymbolNotFound(format!("invalid NUL in HIP kernel name: {name}"))
        })?;
        self.ctx.inner.ensure_current()?;
        let mut func: HipFunction = ptr::null_mut();
        check_hip(
            unsafe {
                (self.ctx.inner.api.hip_module_get_function)(
                    &mut func,
                    self.module,
                    cname.as_ptr(),
                )
            },
            "hipModuleGetFunction",
        )?;
        Ok(func)
    }

    #[inline]
    pub(crate) unsafe fn launch(
        &self,
        func: HipFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        self.ctx.inner.ensure_current()?;
        check_hip(
            (self.ctx.inner.api.hip_module_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "hipModuleLaunchKernel",
        )
    }
}

// ============================================================================
// HipExoticKernels (All 27 HIPRTC-Compiled Kernels + High-Level Operators)
// ============================================================================

/// HIPRTC-compiled suite of all 27 Klearu exotic AMD HIP kernels with 1-to-1 CUDA & Metal parity.
///
/// Every launch strictly honors the kernel `__launch_bounds__(256)` and `__launch_bounds__(512)`
/// limits and supports both AMD CDNA (Wave64) and AMD RDNA (Wave32) architectures.
pub struct HipExoticKernels {
    ctx: Arc<HipContext>,
    module: HipModule,
    fwht_block_bf16_fn: HipFunction,
    gemv_leech_bf16_fn: HipFunction,
    sgemm_leech_bf16_fn: HipFunction,
    gemv_q8_0_nt_bf16_fn: HipFunction,
    gemv_q4_0_nt_bf16_fn: HipFunction,
    sgemm_q8_0_nt_bf16_fn: HipFunction,
    sgemm_q4_0_nt_bf16_fn: HipFunction,
    etf_apply_signs_bf16_fn: HipFunction,
    etf_topk_silu_affine_bf16_fn: HipFunction,
    ldr_fft_apply_bf16_fn: HipFunction,
    symplectic_bias_act_bf16_fn: HipFunction,
    tropical_matmul_nt_f32_fn: HipFunction,
    tropical_matmul_nt_i8_fn: HipFunction,
    tropical_lift_bf16_to_f32_fn: HipFunction,
    amg_restrict_2d_f32_fn: HipFunction,
    amg_prolong_add_2d_f32_fn: HipFunction,
    amg_jacobi_smooth_2d_f32_fn: HipFunction,
    gather_rows_bf16_fn: HipFunction,
    row_exp_shift_bf16_fn: HipFunction,
    fmm_far_accumulate_bf16_fn: HipFunction,
    sgemm_bf16_nt_fn: HipFunction,
    sgemm_bf16_nn_fn: HipFunction,
    eadd_scaled_bf16_fn: HipFunction,
    slice_cols_bf16_fn: HipFunction,
    concat_cols_bf16_fn: HipFunction,
    bf16_to_f32_fn: HipFunction,
    f32_to_bf16_fn: HipFunction,
}

unsafe impl Send for HipExoticKernels {}
unsafe impl Sync for HipExoticKernels {}

impl Drop for HipExoticKernels {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.ctx.inner.api.hip_set_device)(self.ctx.inner.device_ordinal);
                let _ = (self.ctx.inner.api.hip_module_unload)(self.module);
            }
            self.module = ptr::null_mut();
        }
    }
}

impl HipExoticKernels {
    /// JIT-compile all 27 exotic HIP kernels via HIPRTC into HSACO and resolve all
    /// `hipFunction_t` handles. Honors optional `KLEARU_HIP_ARCH` (e.g. `gfx942`, `gfx1100`).
    pub fn compile(ctx: Arc<HipContext>) -> Result<Self, GpuError> {
        let hiprtc = HiprtcApi::load()?;
        let full_src = hip_full_source();
        let c_src = CString::new(full_src).map_err(|_| {
            GpuError::CompileError("HIP source unexpectedly contained NUL byte".into())
        })?;
        let c_name = CString::new("exotic_kernels.hip").unwrap();

        ctx.inner.ensure_current()?;

        let mut prog: HiprtcProgram = ptr::null_mut();
        let res = unsafe {
            (hiprtc.create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if res != HIPRTC_SUCCESS {
            return Err(GpuError::DriverError {
                op: "hiprtcCreateProgram",
                code: res,
            });
        }
        let guard = HiprtcProgramGuard { api: &hiprtc, prog };

        let opt_std = CString::new("-std=c++17").unwrap();
        let mut owned_opts: Vec<CString> = vec![opt_std];
        if let Ok(arch) = std::env::var("KLEARU_HIP_ARCH") {
            let trimmed = arch.trim();
            if !trimmed.is_empty() {
                let opt = CString::new(format!("--offload-arch={trimmed}")).map_err(|_| {
                    GpuError::InvalidArgument("KLEARU_HIP_ARCH contained NUL byte".into())
                })?;
                owned_opts.push(opt);
            }
        }
        let opt_ptrs: Vec<*const c_char> = owned_opts.iter().map(|s| s.as_ptr()).collect();

        let compile_res = unsafe {
            (hiprtc.compile_program)(
                guard.prog,
                opt_ptrs.len() as c_int,
                opt_ptrs.as_ptr(),
            )
        };
        if compile_res != HIPRTC_SUCCESS {
            let mut log_size: usize = 0;
            let _ = unsafe { (hiprtc.get_program_log_size)(guard.prog, &mut log_size) };
            let mut log_buf = vec![0u8; log_size.max(1)];
            if log_size > 0 {
                let _ = unsafe {
                    (hiprtc.get_program_log)(guard.prog, log_buf.as_mut_ptr() as *mut c_char)
                };
            }
            let log_str = String::from_utf8_lossy(&log_buf)
                .trim_end_matches('\0')
                .to_string();
            return Err(GpuError::CompileError(format!(
                "hiprtcCompileProgram failed (code {compile_res}): {log_str}"
            )));
        }

        let mut code_size: usize = 0;
        let code_sz_res = unsafe { (hiprtc.get_code_size)(guard.prog, &mut code_size) };
        if code_sz_res != HIPRTC_SUCCESS {
            return Err(GpuError::DriverError {
                op: "hiprtcGetCodeSize",
                code: code_sz_res,
            });
        }
        let mut hsaco = vec![0u8; code_size];
        let code_res =
            unsafe { (hiprtc.get_code)(guard.prog, hsaco.as_mut_ptr() as *mut c_char) };
        if code_res != HIPRTC_SUCCESS {
            return Err(GpuError::DriverError {
                op: "hiprtcGetCode",
                code: code_res,
            });
        }

        ctx.inner.ensure_current()?;
        let mut module: HipModule = ptr::null_mut();
        check_hip(
            unsafe {
                (ctx.inner.api.hip_module_load_data)(
                    &mut module,
                    hsaco.as_ptr() as *const c_void,
                )
            },
            "hipModuleLoadData",
        )?;

        let load_fn = |name: &str| -> Result<HipFunction, GpuError> {
            let cname = CString::new(name).unwrap();
            let mut func: HipFunction = ptr::null_mut();
            let rc = unsafe {
                (ctx.inner.api.hip_module_get_function)(&mut func, module, cname.as_ptr())
            };
            if rc != HIP_SUCCESS {
                unsafe {
                    let _ = (ctx.inner.api.hip_module_unload)(module);
                }
                return Err(GpuError::DriverError {
                    op: "hipModuleGetFunction",
                    code: rc,
                });
            }
            Ok(func)
        };

        Ok(Self {
            fwht_block_bf16_fn: load_fn("fwht_block_bf16")?,
            gemv_leech_bf16_fn: load_fn("gemv_leech_bf16")?,
            sgemm_leech_bf16_fn: load_fn("sgemm_leech_bf16")?,
            gemv_q8_0_nt_bf16_fn: load_fn("gemv_q8_0_nt_bf16")?,
            gemv_q4_0_nt_bf16_fn: load_fn("gemv_q4_0_nt_bf16")?,
            sgemm_q8_0_nt_bf16_fn: load_fn("sgemm_q8_0_nt_bf16")?,
            sgemm_q4_0_nt_bf16_fn: load_fn("sgemm_q4_0_nt_bf16")?,
            etf_apply_signs_bf16_fn: load_fn("etf_apply_signs_bf16")?,
            etf_topk_silu_affine_bf16_fn: load_fn("etf_topk_silu_affine_bf16")?,
            ldr_fft_apply_bf16_fn: load_fn("ldr_fft_apply_bf16")?,
            symplectic_bias_act_bf16_fn: load_fn("symplectic_bias_act_bf16")?,
            tropical_matmul_nt_f32_fn: load_fn("tropical_matmul_nt_f32")?,
            tropical_matmul_nt_i8_fn: load_fn("tropical_matmul_nt_i8")?,
            tropical_lift_bf16_to_f32_fn: load_fn("tropical_lift_bf16_to_f32")?,
            amg_restrict_2d_f32_fn: load_fn("amg_restrict_2d_f32")?,
            amg_prolong_add_2d_f32_fn: load_fn("amg_prolong_add_2d_f32")?,
            amg_jacobi_smooth_2d_f32_fn: load_fn("amg_jacobi_smooth_2d_f32")?,
            gather_rows_bf16_fn: load_fn("gather_rows_bf16")?,
            row_exp_shift_bf16_fn: load_fn("row_exp_shift_bf16")?,
            fmm_far_accumulate_bf16_fn: load_fn("fmm_far_accumulate_bf16")?,
            sgemm_bf16_nt_fn: load_fn("sgemm_bf16_nt")?,
            sgemm_bf16_nn_fn: load_fn("sgemm_bf16_nn")?,
            eadd_scaled_bf16_fn: load_fn("eadd_scaled_bf16")?,
            slice_cols_bf16_fn: load_fn("slice_cols_bf16")?,
            concat_cols_bf16_fn: load_fn("concat_cols_bf16")?,
            bf16_to_f32_fn: load_fn("bf16_to_f32")?,
            f32_to_bf16_fn: load_fn("f32_to_bf16")?,
            ctx,
            module,
        })
    }

    /// Borrow the owning [`HipContext`].
    #[inline]
    pub fn ctx(&self) -> &Arc<HipContext> {
        &self.ctx
    }

    #[inline]
    unsafe fn launch(
        &self,
        func: HipFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        self.ctx.inner.ensure_current()?;
        check_hip(
            (self.ctx.inner.api.hip_module_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "hipModuleLaunchKernel",
        )
    }

    // ------------------------------------------------------------------------
    // 1. Orthonormal Block FWHT (`__launch_bounds__(512)`)
    // ------------------------------------------------------------------------

    /// Orthonormal block Walsh–Hadamard transform along the last dimension (`k`) of a
    /// BF16 `[m, k]` device buffer (`block_size` power of 2 in `2..=512`, `k % block_size == 0`).
    pub fn fwht_block_bf16(
        &self,
        input: &HipBuffer,
        m: usize,
        k: usize,
        block_size: usize,
    ) -> Result<HipBuffer, GpuError> {
        if !(2..=512).contains(&block_size) || !block_size.is_power_of_two() {
            return Err(GpuError::InvalidArgument(format!(
                "fwht_block_bf16: block_size must be power of 2 in 2..=512, got {block_size}"
            )));
        }
        if k % block_size != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "fwht_block_bf16: k={k} must be divisible by block_size={block_size}"
            )));
        }
        let out = self.ctx.alloc(m * k * 2)?;
        if m == 0 || k == 0 {
            return Ok(out);
        }
        let mut in_p = input.as_raw_ptr();
        let mut out_p = out.as_raw_ptr();
        let mut ku = checked_u32(k, "k")?;
        let mut bsu = checked_u32(block_size, "block_size")?;
        let mut num_blocks = checked_u32(k / block_size, "num_blocks")?;
        let mu = checked_u32(m, "m")?;
        let mut params = [
            &mut in_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut ku as *mut u32 as *mut c_void,
            &mut bsu as *mut u32 as *mut c_void,
            &mut num_blocks as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.launch(self.fwht_block_bf16_fn, (num_blocks, mu, 1), (bsu, 1, 1), &mut params)?;
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // 2 & 3. Zero-LUT Leech Lambda_24 GEMV / SGEMM / Full Linear
    // ------------------------------------------------------------------------

    /// Zero-LUT Leech $\Lambda_{24}$ GEMV (`m <= 8`, `__launch_bounds__(256)`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_leech_bf16(
        &self,
        a: &HipBuffer,
        b_codes: &HipBuffer,
        b_scales: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 {
            return Err(GpuError::InvalidArgument(format!(
                "gemv_leech_bf16 supports m <= 8, got m={m}"
            )));
        }
        let is_2_5 = matches!(bits, LeechBits::Bit2_5) as u32;
        let mut flags: u32 =
            is_2_5 | ((bias.is_some() as u32) << 1) | ((add_c as u32) << 2);
        let mut a_p = a.as_raw_ptr();
        let mut codes_p = b_codes.as_raw_ptr();
        let mut scales_p = b_scales.as_raw_ptr();
        let mut c_p = out.as_raw_ptr();
        let mut mu = checked_u32(m, "m")?;
        let mut nu = checked_u32(n, "n")?;
        let mut ku = checked_u32(k, "k")?;
        let mut bias_p = bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let gx = checked_u32(n.div_ceil(8), "grid_x")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut codes_p as *mut *mut c_void as *mut c_void,
            &mut scales_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut mu as *mut u32 as *mut c_void,
            &mut nu as *mut u32 as *mut c_void,
            &mut ku as *mut u32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
            &mut bias_p as *mut *mut c_void as *mut c_void,
        ];
        unsafe {
            self.launch(self.gemv_leech_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)
        }
    }

    /// Zero-LUT Leech $\Lambda_{24}$ tiled SGEMM (`BM=32, BN=32, BK=24`, `__launch_bounds__(256)`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_leech_bf16(
        &self,
        a: &HipBuffer,
        b_codes: &HipBuffer,
        b_scales: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let is_2_5 = matches!(bits, LeechBits::Bit2_5) as u32;
        let mut flags: u32 =
            is_2_5 | ((bias.is_some() as u32) << 1) | ((add_c as u32) << 2);
        let mut a_p = a.as_raw_ptr();
        let mut codes_p = b_codes.as_raw_ptr();
        let mut scales_p = b_scales.as_raw_ptr();
        let mut c_p = out.as_raw_ptr();
        let mut mu = checked_u32(m, "m")?;
        let mut nu = checked_u32(n, "n")?;
        let mut ku = checked_u32(k, "k")?;
        let mut bias_p = bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let gx = checked_u32(n.div_ceil(32), "grid_x")?;
        let gy = checked_u32(m.div_ceil(32), "grid_y")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut codes_p as *mut *mut c_void as *mut c_void,
            &mut scales_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut mu as *mut u32 as *mut c_void,
            &mut nu as *mut u32 as *mut c_void,
            &mut ku as *mut u32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
            &mut bias_p as *mut *mut c_void as *mut c_void,
        ];
        unsafe {
            self.launch(self.sgemm_leech_bf16_fn, (gx, gy, 1), (16, 16, 1), &mut params)
        }
    }

    fn apply_quant_input_rotations(
        &self,
        a: &HipBuffer,
        m: usize,
        k: usize,
        fwht_block: usize,
        wy: Option<(&HipBuffer, &HipBuffer, usize)>,
    ) -> Result<Option<HipBuffer>, GpuError> {
        let mut cur: Option<HipBuffer> = None;
        if fwht_block > 1 {
            cur = Some(self.fwht_block_bf16(a, m, k, fwht_block)?);
        }
        if let Some((y, t, wy_k)) = wy {
            if wy_k > 0 {
                let src = cur.as_ref().unwrap_or(a);
                cur = Some(self.compact_wy_apply_inverse_bf16(src, y, t, m, k, wy_k)?);
            }
        }
        Ok(cur)
    }

    /// Full zero-LUT Leech $\Lambda_{24}$ linear layer with auto GEMV (`m <= 8`) / SGEMM (`m > 8`),
    /// optional block FWHT, optional Compact WY `(y, t, wy_k)`, optional SVD BF16 outlier residual
    /// `(u_bf16: [n, rank], v_bf16: [rank, k], rank)`, optional bias, and optional `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_leech_bf16(
        &self,
        a: &HipBuffer,
        b_codes: &HipBuffer,
        b_scales: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        fwht_block: usize,
        wy: Option<(&HipBuffer, &HipBuffer, usize)>,
        svd_uv: Option<(&HipBuffer, &HipBuffer, usize)>,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let rot = self.apply_quant_input_rotations(a, m, k, fwht_block, wy)?;
        let a_q = rot.as_ref().unwrap_or(a);
        if m <= 8 {
            self.gemv_leech_bf16(a_q, b_codes, b_scales, out, m, n, k, bits, bias, add_c)?;
        } else {
            self.sgemm_leech_bf16(a_q, b_codes, b_scales, out, m, n, k, bits, bias, add_c)?;
        }
        if let Some((u_bf16, v_bf16, rank)) = svd_uv {
            if rank > 0 {
                let tmp = self.ctx.alloc(m * rank * 2)?;
                self.sgemm_bf16_nt(a, v_bf16, &tmp, m, rank, k, None, false)?;
                self.sgemm_bf16_nt(&tmp, u_bf16, out, m, n, rank, None, true)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 4, 5, 6, 7. Block-32 Q8_0 and Q4_0 Dequant-GEMV, SGEMM & Full Linear
    // ------------------------------------------------------------------------

    /// Block-32 Q8_0 GEMV (`m <= 8`, `k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_0_nt_bf16(
        &self,
        a: &HipBuffer,
        b_data: &HipBuffer,
        b_scales_fp16: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        self.dispatch_quant_gemv_or_sgemm(
            self.gemv_q8_0_nt_bf16_fn,
            true,
            a,
            b_data,
            b_scales_fp16,
            out,
            m,
            n,
            k,
            bias,
            add_c,
        )
    }

    /// Block-32 Q8_0 tiled SGEMM (`k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_q8_0_nt_bf16(
        &self,
        a: &HipBuffer,
        b_data: &HipBuffer,
        b_scales_fp16: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        self.dispatch_quant_gemv_or_sgemm(
            self.sgemm_q8_0_nt_bf16_fn,
            false,
            a,
            b_data,
            b_scales_fp16,
            out,
            m,
            n,
            k,
            bias,
            add_c,
        )
    }

    /// Block-32 Q4_0 GEMV (`m <= 8`, `k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_0_nt_bf16(
        &self,
        a: &HipBuffer,
        b_data: &HipBuffer,
        b_scales_fp16: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        self.dispatch_quant_gemv_or_sgemm(
            self.gemv_q4_0_nt_bf16_fn,
            true,
            a,
            b_data,
            b_scales_fp16,
            out,
            m,
            n,
            k,
            bias,
            add_c,
        )
    }

    /// Block-32 Q4_0 tiled SGEMM (`k % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_q4_0_nt_bf16(
        &self,
        a: &HipBuffer,
        b_data: &HipBuffer,
        b_scales_fp16: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        self.dispatch_quant_gemv_or_sgemm(
            self.sgemm_q4_0_nt_bf16_fn,
            false,
            a,
            b_data,
            b_scales_fp16,
            out,
            m,
            n,
            k,
            bias,
            add_c,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_quant_gemv_or_sgemm(
        &self,
        func: HipFunction,
        is_gemv: bool,
        a: &HipBuffer,
        b_data: &HipBuffer,
        b_scales_fp16: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k % 32 != 0 {
            return Err(GpuError::InvalidArgument(format!(
                "block-32 quantized GEMM requires k % 32 == 0, got k={k}"
            )));
        }
        if is_gemv && m > 8 {
            return Err(GpuError::InvalidArgument(format!(
                "quantized GEMV supports m <= 8, got m={m}"
            )));
        }
        let mut flags: u32 = (bias.is_some() as u32) | ((add_c as u32) << 1);
        let mut a_p = a.as_raw_ptr();
        let mut data_p = b_data.as_raw_ptr();
        let mut scales_p = b_scales_fp16.as_raw_ptr();
        let mut c_p = out.as_raw_ptr();
        let mut mu = checked_u32(m, "m")?;
        let mut nu = checked_u32(n, "n")?;
        let mut ku = checked_u32(k, "k")?;
        let mut bias_p = bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut data_p as *mut *mut c_void as *mut c_void,
            &mut scales_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut mu as *mut u32 as *mut c_void,
            &mut nu as *mut u32 as *mut c_void,
            &mut ku as *mut u32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
            &mut bias_p as *mut *mut c_void as *mut c_void,
        ];
        if is_gemv {
            let gx = checked_u32(n.div_ceil(8), "grid_x")?;
            unsafe { self.launch(func, (gx, 1, 1), (256, 1, 1), &mut params) }
        } else {
            let gx = checked_u32(n.div_ceil(32), "grid_x")?;
            let gy = checked_u32(m.div_ceil(32), "grid_y")?;
            unsafe { self.launch(func, (gx, gy, 1), (16, 16, 1), &mut params) }
        }
    }

    /// Full Q8_0 linear layer with auto GEMV (`m <= 8`) / SGEMM (`m > 8`), optional FWHT,
    /// optional Compact WY `(y, t, wy_k)`, optional SVD BF16 residual `(u, v, rank)`,
    /// optional bias, and optional `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q8_0_bf16(
        &self,
        a: &HipBuffer,
        b_data: &HipBuffer,
        b_scales_fp16: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        fwht_block: usize,
        wy: Option<(&HipBuffer, &HipBuffer, usize)>,
        svd_uv: Option<(&HipBuffer, &HipBuffer, usize)>,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let rot = self.apply_quant_input_rotations(a, m, k, fwht_block, wy)?;
        let a_q = rot.as_ref().unwrap_or(a);
        if m <= 8 {
            self.gemv_q8_0_nt_bf16(a_q, b_data, b_scales_fp16, out, m, n, k, bias, add_c)?;
        } else {
            self.sgemm_q8_0_nt_bf16(a_q, b_data, b_scales_fp16, out, m, n, k, bias, add_c)?;
        }
        if let Some((u_bf16, v_bf16, rank)) = svd_uv {
            if rank > 0 {
                let tmp = self.ctx.alloc(m * rank * 2)?;
                self.sgemm_bf16_nt(a, v_bf16, &tmp, m, rank, k, None, false)?;
                self.sgemm_bf16_nt(&tmp, u_bf16, out, m, n, rank, None, true)?;
            }
        }
        Ok(())
    }

    /// Full Q4_0 / SVDQuant linear layer with auto GEMV (`m <= 8`) / SGEMM (`m > 8`),
    /// optional FWHT, optional Compact WY `(y, t, wy_k)`, optional SVD BF16 residual
    /// `(u, v, rank)`, optional bias, and optional `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q4_0_bf16(
        &self,
        a: &HipBuffer,
        b_data: &HipBuffer,
        b_scales_fp16: &HipBuffer,
        out: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        fwht_block: usize,
        wy: Option<(&HipBuffer, &HipBuffer, usize)>,
        svd_uv: Option<(&HipBuffer, &HipBuffer, usize)>,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let rot = self.apply_quant_input_rotations(a, m, k, fwht_block, wy)?;
        let a_q = rot.as_ref().unwrap_or(a);
        if m <= 8 {
            self.gemv_q4_0_nt_bf16(a_q, b_data, b_scales_fp16, out, m, n, k, bias, add_c)?;
        } else {
            self.sgemm_q4_0_nt_bf16(a_q, b_data, b_scales_fp16, out, m, n, k, bias, add_c)?;
        }
        if let Some((u_bf16, v_bf16, rank)) = svd_uv {
            if rank > 0 {
                let tmp = self.ctx.alloc(m * rank * 2)?;
                self.sgemm_bf16_nt(a, v_bf16, &tmp, m, rank, k, None, false)?;
                self.sgemm_bf16_nt(&tmp, u_bf16, out, m, n, rank, None, true)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 21 & 22. Tiled BF16 GEMMs (`sgemm_bf16_nt`, `sgemm_bf16_nn`)
    // ------------------------------------------------------------------------

    /// `C[m, n] = [C +] A[m, k] @ B[n, k]^T [+ bias[n]]` in BF16 with FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_bf16_nt(
        &self,
        a: &HipBuffer,
        b: &HipBuffer,
        c: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        self.dispatch_sgemm_bf16(self.sgemm_bf16_nt_fn, a, b, c, m, n, k, bias, add_c)
    }

    /// `C[m, n] = [C +] A[m, k] @ B[k, n] [+ bias[n]]` in BF16 with FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_bf16_nn(
        &self,
        a: &HipBuffer,
        b: &HipBuffer,
        c: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        self.dispatch_sgemm_bf16(self.sgemm_bf16_nn_fn, a, b, c, m, n, k, bias, add_c)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_sgemm_bf16(
        &self,
        func: HipFunction,
        a: &HipBuffer,
        b: &HipBuffer,
        c: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&HipBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let mut flags: u32 = (bias.is_some() as u32) | ((add_c as u32) << 1);
        let mut a_p = a.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut c_p = c.as_raw_ptr();
        let mut mu = checked_u32(m, "m")?;
        let mut nu = checked_u32(n, "n")?;
        let mut ku = checked_u32(k, "k")?;
        let mut bias_p = bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let gx = checked_u32(n.div_ceil(32), "grid_x")?;
        let gy = checked_u32(m.div_ceil(32), "grid_y")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut mu as *mut u32 as *mut c_void,
            &mut nu as *mut u32 as *mut c_void,
            &mut ku as *mut u32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
            &mut bias_p as *mut *mut c_void as *mut c_void,
        ];
        unsafe { self.launch(func, (gx, gy, 1), (16, 16, 1), &mut params) }
    }

    // ------------------------------------------------------------------------
    // 23, 24, 25, 26, 27. Elementwise, Layout & Cast Support Kernels
    // ------------------------------------------------------------------------

    /// In-place scaled accumulate: `dst[i] += scale * src[i]` (`bf16`).
    pub fn eadd_scaled_bf16(
        &self,
        dst: &HipBuffer,
        src: &HipBuffer,
        scale: f32,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut dst_p = dst.as_raw_ptr();
        let mut src_p = src.as_raw_ptr();
        let mut scale_v = scale;
        let mut total_u = checked_u32(total, "total")?;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut src_p as *mut *mut c_void as *mut c_void,
            &mut scale_v as *mut f32 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.launch(self.eadd_scaled_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// Column slice: `dst[r, c] = src[r, col_off + c]` (`bf16`).
    pub fn slice_cols_bf16(
        &self,
        src: &HipBuffer,
        rows: usize,
        src_cols: usize,
        col_off: usize,
        dst_cols: usize,
    ) -> Result<HipBuffer, GpuError> {
        if col_off.saturating_add(dst_cols) > src_cols {
            return Err(GpuError::InvalidArgument(format!(
                "slice_cols_bf16: col_off({col_off}) + dst_cols({dst_cols}) > src_cols({src_cols})"
            )));
        }
        let dst = self.ctx.alloc(rows * dst_cols * 2)?;
        if rows == 0 || dst_cols == 0 {
            return Ok(dst);
        }
        let mut src_p = src.as_raw_ptr();
        let mut dst_p = dst.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut sc_u = checked_u32(src_cols, "src_cols")?;
        let mut off_u = checked_u32(col_off, "col_off")?;
        let mut dc_u = checked_u32(dst_cols, "dst_cols")?;
        let gx = checked_u32((rows * dst_cols).div_ceil(256), "grid_x")?;
        let mut params = [
            &mut src_p as *mut *mut c_void as *mut c_void,
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut sc_u as *mut u32 as *mut c_void,
            &mut off_u as *mut u32 as *mut c_void,
            &mut dc_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.launch(self.slice_cols_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)? };
        Ok(dst)
    }

    /// Column concat: `dst[r, 0..cols_a) = a[r, :]`, `dst[r, cols_a..cols_a+cols_b) = b[r, :]` (`bf16`).
    pub fn concat_cols_bf16(
        &self,
        a: &HipBuffer,
        b: &HipBuffer,
        rows: usize,
        cols_a: usize,
        cols_b: usize,
    ) -> Result<HipBuffer, GpuError> {
        let cols_tot = cols_a + cols_b;
        let dst = self.ctx.alloc(rows * cols_tot * 2)?;
        if rows == 0 || cols_tot == 0 {
            return Ok(dst);
        }
        let mut a_p = a.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut dst_p = dst.as_raw_ptr();
        let mut rows_u = checked_u32(rows, "rows")?;
        let mut ca_u = checked_u32(cols_a, "cols_a")?;
        let mut cb_u = checked_u32(cols_b, "cols_b")?;
        let gx = checked_u32((rows * cols_tot).div_ceil(256), "grid_x")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut rows_u as *mut u32 as *mut c_void,
            &mut ca_u as *mut u32 as *mut c_void,
            &mut cb_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.launch(self.concat_cols_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)? };
        Ok(dst)
    }

    /// Cast `total` elements from BF16 (`u16`) to FP32 (`f32`) on device.
    pub fn bf16_to_f32(
        &self,
        src: &HipBuffer,
        dst: &HipBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut src_p = src.as_raw_ptr();
        let mut dst_p = dst.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut src_p as *mut *mut c_void as *mut c_void,
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.launch(self.bf16_to_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// Cast `total` elements from FP32 (`f32`) to BF16 (`u16`, IEEE-754 RNE) on device.
    pub fn f32_to_bf16(
        &self,
        src: &HipBuffer,
        dst: &HipBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let mut src_p = src.as_raw_ptr();
        let mut dst_p = dst.as_raw_ptr();
        let mut total_u = checked_u32(total, "total")?;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut src_p as *mut *mut c_void as *mut c_void,
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.launch(self.f32_to_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    // ------------------------------------------------------------------------
    // Compact WY Householder Forward & Inverse Rotations
    // ------------------------------------------------------------------------

    /// Compact WY Householder forward rotation: `Out[m, d] = X Q^T = X - ((X Y) T^T) Y^T`.
    pub fn compact_wy_apply_bf16(
        &self,
        a: &HipBuffer,
        y: &HipBuffer,
        t: &HipBuffer,
        m: usize,
        d: usize,
        k: usize,
    ) -> Result<HipBuffer, GpuError> {
        if m == 0 || d == 0 || k == 0 {
            return self.ctx.clone_buffer(a);
        }
        let w1 = self.ctx.alloc(m * k * 2)?;
        self.sgemm_bf16_nn(a, y, &w1, m, k, d, None, false)?;
        let w2 = self.ctx.alloc(m * k * 2)?;
        self.sgemm_bf16_nt(&w1, t, &w2, m, k, k, None, false)?;
        let delta = self.ctx.alloc(m * d * 2)?;
        self.sgemm_bf16_nt(&w2, y, &delta, m, d, k, None, false)?;
        let out = self.ctx.clone_buffer(a)?;
        self.eadd_scaled_bf16(&out, &delta, -1.0, m * d)?;
        Ok(out)
    }

    /// Compact WY Householder inverse rotation: `Out[m, d] = X Q = X - ((X Y) T) Y^T`.
    pub fn compact_wy_apply_inverse_bf16(
        &self,
        a: &HipBuffer,
        y: &HipBuffer,
        t: &HipBuffer,
        m: usize,
        d: usize,
        k: usize,
    ) -> Result<HipBuffer, GpuError> {
        if m == 0 || d == 0 || k == 0 {
            return self.ctx.clone_buffer(a);
        }
        let w1 = self.ctx.alloc(m * k * 2)?;
        self.sgemm_bf16_nn(a, y, &w1, m, k, d, None, false)?;
        let w2 = self.ctx.alloc(m * k * 2)?;
        self.sgemm_bf16_nn(&w1, t, &w2, m, k, k, None, false)?;
        let delta = self.ctx.alloc(m * d * 2)?;
        self.sgemm_bf16_nt(&w2, y, &delta, m, d, k, None, false)?;
        let out = self.ctx.clone_buffer(a)?;
        self.eadd_scaled_bf16(&out, &delta, -1.0, m * d)?;
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // 8 & 9. Zero-Weight-Matrix Kerdock MUB ETF Sparse-Superposition MLP
    // ------------------------------------------------------------------------

    /// Zero-weight-matrix Kerdock MUB ETF sparse-superposition MLP (`dim <= 512`, power of 2):
    /// `y = F^T (top_k_silu(gate_scale * (F x) + gate_bias) * out_scale)`.
    #[allow(clippy::too_many_arguments)]
    pub fn etf_mlp_bf16(
        &self,
        x: &HipBuffer,
        sign_masks_u32: &HipBuffer,
        gate_scale: &HipBuffer,
        gate_bias: &HipBuffer,
        out_scale: &HipBuffer,
        batch: usize,
        dim: usize,
        num_bases: usize,
        top_k: usize,
    ) -> Result<HipBuffer, GpuError> {
        if !(4..=512).contains(&dim) || !dim.is_power_of_two() {
            return Err(GpuError::InvalidArgument(format!(
                "etf_mlp_bf16: dim must be power of 2 in 4..=512, got {dim}"
            )));
        }
        if num_bases == 0 {
            return Err(GpuError::InvalidArgument(
                "etf_mlp_bf16: num_bases must be >= 1".into(),
            ));
        }
        let out = self.ctx.alloc(batch * dim * 2)?;
        if batch == 0 {
            return Ok(out);
        }

        let atoms = num_bases * dim;
        let mut bu = checked_u32(batch, "batch")?;
        let mut du = checked_u32(dim, "dim")?;
        let mut mu = checked_u32(num_bases, "num_bases")?;
        let mut wpb = checked_u32(dim.div_ceil(32), "words_per_base")?;
        let mut scale = 1.0f32 / (num_bases as f32).sqrt();

        // 1. Analysis sign expansion: x[batch, dim] -> z_signed[batch * num_bases, dim]
        let z_signed = self.ctx.alloc(batch * atoms * 2)?;
        {
            let mut in_p = x.as_raw_ptr();
            let mut mask_p = sign_masks_u32.as_raw_ptr();
            let mut out_p = z_signed.as_raw_ptr();
            let mut mode: u32 = 0;
            let gx = checked_u32((batch * atoms).div_ceil(256), "grid_x")?;
            let mut params = [
                &mut in_p as *mut *mut c_void as *mut c_void,
                &mut mask_p as *mut *mut c_void as *mut c_void,
                &mut out_p as *mut *mut c_void as *mut c_void,
                &mut bu as *mut u32 as *mut c_void,
                &mut du as *mut u32 as *mut c_void,
                &mut mu as *mut u32 as *mut c_void,
                &mut wpb as *mut u32 as *mut c_void,
                &mut mode as *mut u32 as *mut c_void,
                &mut scale as *mut f32 as *mut c_void,
            ];
            unsafe {
                self.launch(self.etf_apply_signs_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)?;
            }
        }

        // 2. Orthonormal FWHT per base: [batch * num_bases, dim]
        let z = self.fwht_block_bf16(&z_signed, batch * num_bases, dim, dim)?;

        // 3. Per-row affine + SiLU + top-k sparse keep + out_scale (`__launch_bounds__(256)`)
        let h = self.ctx.alloc(batch * atoms * 2)?;
        {
            let mut in_p = z.as_raw_ptr();
            let mut gs_p = gate_scale.as_raw_ptr();
            let mut gb_p = gate_bias.as_raw_ptr();
            let mut os_p = out_scale.as_raw_ptr();
            let mut out_p = h.as_raw_ptr();
            let mut atoms_u = checked_u32(atoms, "atoms")?;
            let mut topk_u = checked_u32(top_k, "top_k")?;
            let mut params = [
                &mut in_p as *mut *mut c_void as *mut c_void,
                &mut gs_p as *mut *mut c_void as *mut c_void,
                &mut gb_p as *mut *mut c_void as *mut c_void,
                &mut os_p as *mut *mut c_void as *mut c_void,
                &mut out_p as *mut *mut c_void as *mut c_void,
                &mut atoms_u as *mut u32 as *mut c_void,
                &mut topk_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.launch(
                    self.etf_topk_silu_affine_bf16_fn,
                    (bu, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
        }

        // 4. Synthesis FWHT per base: [batch * num_bases, dim]
        let h_fwht = self.fwht_block_bf16(&h, batch * num_bases, dim, dim)?;

        // 5. Synthesis sign reduction across bases: [batch, dim]
        {
            let mut in_p = h_fwht.as_raw_ptr();
            let mut mask_p = sign_masks_u32.as_raw_ptr();
            let mut out_p = out.as_raw_ptr();
            let mut mode: u32 = 1;
            let gx = checked_u32((batch * dim).div_ceil(256), "grid_x")?;
            let mut params = [
                &mut in_p as *mut *mut c_void as *mut c_void,
                &mut mask_p as *mut *mut c_void as *mut c_void,
                &mut out_p as *mut *mut c_void as *mut c_void,
                &mut bu as *mut u32 as *mut c_void,
                &mut du as *mut u32 as *mut c_void,
                &mut mu as *mut u32 as *mut c_void,
                &mut wpb as *mut u32 as *mut c_void,
                &mut mode as *mut u32 as *mut c_void,
                &mut scale as *mut f32 as *mut c_void,
            ];
            unsafe {
                self.launch(self.etf_apply_signs_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params)?;
            }
        }

        Ok(out)
    }

    // ------------------------------------------------------------------------
    // 10. Low-Displacement-Rank (LDR) FFT GPU Operator (`__launch_bounds__(512)`)
    // ------------------------------------------------------------------------

    /// Precompute and upload `(g_hat, h_hat, twist)` complex `float2` GPU buffers from a
    /// [`LdrOperator`] for repeated `O(alpha * n log n)` calls to [`Self::ldr_apply_bf16`].
    pub fn upload_ldr_operator(
        &self,
        op: &LdrOperator,
    ) -> Result<(HipBuffer, HipBuffer, HipBuffer), GpuError> {
        let (g_hat, h_hat, twist) = precompute_ldr_gpu_tables(op);
        Ok((
            self.ctx.upload_f32(&g_hat)?,
            self.ctx.upload_f32(&h_hat)?,
            self.ctx.upload_f32(&twist)?,
        ))
    }

    /// Apply a Low-Displacement-Rank (`LDR`) operator `M = sum_j Z_1(g_j) Z_{-1}(h_j)` to
    /// `x[batch, n]` (`bf16`, power-of-2 `n <= 1024`) in `O(alpha * n log n)` on AMD HIP GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn ldr_apply_bf16(
        &self,
        x: &HipBuffer,
        g_hat: &HipBuffer,
        h_hat: &HipBuffer,
        twist: &HipBuffer,
        batch: usize,
        n: usize,
        alpha: usize,
    ) -> Result<HipBuffer, GpuError> {
        if !(1..=1024).contains(&n) || !n.is_power_of_two() {
            return Err(GpuError::InvalidArgument(format!(
                "ldr_apply_bf16: n must be power of 2 in 1..=1024, got {n}"
            )));
        }
        let out = self.ctx.alloc(batch * n * 2)?;
        if batch == 0 {
            return Ok(out);
        }
        if alpha == 0 {
            self.ctx.memset_zero(&out, batch * n * 2)?;
            return Ok(out);
        }
        let mut x_p = x.as_raw_ptr();
        let mut gh_p = g_hat.as_raw_ptr();
        let mut hh_p = h_hat.as_raw_ptr();
        let mut tw_p = twist.as_raw_ptr();
        let mut out_p = out.as_raw_ptr();
        let mut nu = checked_u32(n, "n")?;
        let mut au = checked_u32(alpha, "alpha")?;
        let mut log2_n = n.trailing_zeros();
        let bu = checked_u32(batch, "batch")?;
        let tpg = (n.min(512)) as u32;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut gh_p as *mut *mut c_void as *mut c_void,
            &mut hh_p as *mut *mut c_void as *mut c_void,
            &mut tw_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut nu as *mut u32 as *mut c_void,
            &mut au as *mut u32 as *mut c_void,
            &mut log2_n as *mut u32 as *mut c_void,
        ];
        unsafe { self.launch(self.ldr_fft_apply_bf16_fn, (bu, 1, 1), (tpg, 1, 1), &mut params)? };
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // Non-Abelian SO(d) Cayley Rotor Operator
    // ------------------------------------------------------------------------

    /// Non-Abelian `SO(d)` Cayley Rotor via Sherman–Morrison–Woodbury:
    /// `P = X W`, `T = P M_inv^T`, `Out = X - 2 T W^T`.
    pub fn cayley_rotor_apply_bf16(
        &self,
        x: &HipBuffer,
        w_uv: &HipBuffer,
        m_inv: &HipBuffer,
        batch: usize,
        d: usize,
        k2: usize,
    ) -> Result<HipBuffer, GpuError> {
        if batch == 0 || d == 0 || k2 == 0 {
            return self.ctx.clone_buffer(x);
        }
        let p = self.ctx.alloc(batch * k2 * 2)?;
        self.sgemm_bf16_nn(x, w_uv, &p, batch, k2, d, None, false)?;
        let t = self.ctx.alloc(batch * k2 * 2)?;
        self.sgemm_bf16_nt(&p, m_inv, &t, batch, k2, k2, None, false)?;
        let delta = self.ctx.alloc(batch * d * 2)?;
        self.sgemm_bf16_nt(&t, w_uv, &delta, batch, d, k2, None, false)?;
        let out = self.ctx.clone_buffer(x)?;
        self.eadd_scaled_bf16(&out, &delta, -2.0, batch * d)?;
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // 11. Symplectic Sp(2n) Strang–Verlet Forward & Exact Inverse Steps
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn symplectic_energy_grad_bf16(
        &self,
        x: &HipBuffer,
        w: &HipBuffer,
        b: &HipBuffer,
        batch: usize,
        half_d: usize,
        hidden: usize,
        act_kind: u32,
    ) -> Result<HipBuffer, GpuError> {
        let act = self.ctx.alloc(batch * hidden * 2)?;
        self.sgemm_bf16_nt(x, w, &act, batch, hidden, half_d, None, false)?;

        let total = batch * hidden;
        let mut act_p = act.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut hidden_u = checked_u32(hidden, "hidden")?;
        let mut act_u = act_kind;
        let mut total_u = checked_u32(total, "total")?;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut act_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut hidden_u as *mut u32 as *mut c_void,
            &mut act_u as *mut u32 as *mut c_void,
            &mut total_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.launch(
                self.symplectic_bias_act_bf16_fn,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
            )?;
        }

        let g = self.ctx.alloc(batch * half_d * 2)?;
        self.sgemm_bf16_nn(&act, w, &g, batch, half_d, hidden, None, false)?;
        Ok(g)
    }

    /// Exact volume-preserving Symplectic `Sp(2n)` Strang–Verlet leapfrog forward step (`bf16`):
    /// 1. `p <- p - (dt/2) grad V(q)`
    /// 2. `q <- q + dt     grad T(p)`
    /// 3. `p <- p - (dt/2) grad V(q)`
    ///
    /// `act_kind`: `0 = Tanh`, `1 = SiLU`, `2 = Sigmoid`.
    #[allow(clippy::too_many_arguments)]
    pub fn symplectic_block_forward_bf16(
        &self,
        q: &HipBuffer,
        p: &HipBuffer,
        w_v: &HipBuffer,
        b_v: &HipBuffer,
        w_t: &HipBuffer,
        b_t: &HipBuffer,
        batch: usize,
        half_d: usize,
        hidden: usize,
        dt: f32,
        act_kind: u32,
    ) -> Result<(), GpuError> {
        if batch == 0 || half_d == 0 || hidden == 0 {
            return Ok(());
        }
        let total = batch * half_d;
        let half_dt = 0.5 * dt;
        let gv0 = self.symplectic_energy_grad_bf16(q, w_v, b_v, batch, half_d, hidden, act_kind)?;
        self.eadd_scaled_bf16(p, &gv0, -half_dt, total)?;
        let gt = self.symplectic_energy_grad_bf16(p, w_t, b_t, batch, half_d, hidden, act_kind)?;
        self.eadd_scaled_bf16(q, &gt, dt, total)?;
        let gv1 = self.symplectic_energy_grad_bf16(q, w_v, b_v, batch, half_d, hidden, act_kind)?;
        self.eadd_scaled_bf16(p, &gv1, -half_dt, total)
    }

    /// Exact analytical inverse of [`Self::symplectic_block_forward_bf16`] (time-reversed Strang–Verlet).
    #[allow(clippy::too_many_arguments)]
    pub fn symplectic_block_inverse_bf16(
        &self,
        q: &HipBuffer,
        p: &HipBuffer,
        w_v: &HipBuffer,
        b_v: &HipBuffer,
        w_t: &HipBuffer,
        b_t: &HipBuffer,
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

    // ------------------------------------------------------------------------
    // 12, 13, 14. Tropical (max, +) Semiring Operators (Zero Multiplications!)
    // ------------------------------------------------------------------------

    /// FP32 Tropical `(max, +)` matmul: `C[i, j] = max_p (A[i, p] + B[j, p])`.
    pub fn tropical_matmul_nt_f32(
        &self,
        a: &HipBuffer,
        b: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<HipBuffer, GpuError> {
        let out = self.ctx.alloc(m * n * 4)?;
        if m == 0 || n == 0 {
            return Ok(out);
        }
        let mut a_p = a.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut c_p = out.as_raw_ptr();
        let mut mu = checked_u32(m, "m")?;
        let mut nu = checked_u32(n, "n")?;
        let mut ku = checked_u32(k, "k")?;
        let gx = checked_u32(n.div_ceil(16), "grid_x")?;
        let gy = checked_u32(m.div_ceil(16), "grid_y")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut mu as *mut u32 as *mut c_void,
            &mut nu as *mut u32 as *mut c_void,
            &mut ku as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.launch(
                self.tropical_matmul_nt_f32_fn,
                (gx, gy, 1),
                (16, 16, 1),
                &mut params,
            )?;
        }
        Ok(out)
    }

    /// 100% multiplier-free INT8 tropical `(max, +)` matmul producing `i16` `[m, n]`.
    pub fn tropical_matmul_nt_i8(
        &self,
        a_i8: &HipBuffer,
        b_i8: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<HipBuffer, GpuError> {
        let out = self.ctx.alloc(m * n * 2)?;
        if m == 0 || n == 0 {
            return Ok(out);
        }
        let mut a_p = a_i8.as_raw_ptr();
        let mut b_p = b_i8.as_raw_ptr();
        let mut c_p = out.as_raw_ptr();
        let mut mu = checked_u32(m, "m")?;
        let mut nu = checked_u32(n, "n")?;
        let mut ku = checked_u32(k, "k")?;
        let gx = checked_u32(n.div_ceil(16), "grid_x")?;
        let gy = checked_u32(m.div_ceil(16), "grid_y")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut mu as *mut u32 as *mut c_void,
            &mut nu as *mut u32 as *mut c_void,
            &mut ku as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.launch(
                self.tropical_matmul_nt_i8_fn,
                (gx, gy, 1),
                (16, 16, 1),
                &mut params,
            )?;
        }
        Ok(out)
    }

    /// Multiplication-free tropical `(max, +)` attention top-`k` candidate routing on AMD HIP GPU.
    pub fn tropical_attention_candidates_bf16(
        &self,
        q: &HipBuffer,
        k: &HipBuffer,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        top_k: usize,
    ) -> Result<Vec<Vec<usize>>, GpuError> {
        let k_sel = top_k.min(seq_k);
        if seq_q == 0 {
            return Ok(Vec::new());
        }
        if k_sel == 0 {
            return Ok(vec![Vec::new(); seq_q]);
        }
        if head_dim == 0 {
            return Ok(vec![(0..k_sel).collect(); seq_q]);
        }

        let dim2 = head_dim * 2;
        let q_lift = self.ctx.alloc(seq_q * dim2 * 4)?;
        let k_same = self.ctx.alloc(seq_k * dim2 * 4)?;
        let k_opp = self.ctx.alloc(seq_k * dim2 * 4)?;

        let mut d_u = checked_u32(head_dim, "head_dim")?;
        {
            let mut src_p = q.as_raw_ptr();
            let mut same_p = q_lift.as_raw_ptr();
            let mut opp_p: *mut c_void = ptr::null_mut();
            let mut sq_u = checked_u32(seq_q, "seq_q")?;
            let mut write_opp: u32 = 0;
            let gx = checked_u32((seq_q * head_dim).div_ceil(256), "grid_x")?;
            let mut params = [
                &mut src_p as *mut *mut c_void as *mut c_void,
                &mut same_p as *mut *mut c_void as *mut c_void,
                &mut opp_p as *mut *mut c_void as *mut c_void,
                &mut sq_u as *mut u32 as *mut c_void,
                &mut d_u as *mut u32 as *mut c_void,
                &mut write_opp as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.launch(
                    self.tropical_lift_bf16_to_f32_fn,
                    (gx, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
        }
        {
            let mut src_p = k.as_raw_ptr();
            let mut same_p = k_same.as_raw_ptr();
            let mut opp_p = k_opp.as_raw_ptr();
            let mut sk_u = checked_u32(seq_k, "seq_k")?;
            let mut write_opp: u32 = 1;
            let gx = checked_u32((seq_k * head_dim).div_ceil(256), "grid_x")?;
            let mut params = [
                &mut src_p as *mut *mut c_void as *mut c_void,
                &mut same_p as *mut *mut c_void as *mut c_void,
                &mut opp_p as *mut *mut c_void as *mut c_void,
                &mut sk_u as *mut u32 as *mut c_void,
                &mut d_u as *mut u32 as *mut c_void,
                &mut write_opp as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.launch(
                    self.tropical_lift_bf16_to_f32_fn,
                    (gx, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )?;
            }
        }

        let s_pos_gpu = self.tropical_matmul_nt_f32(&q_lift, &k_same, seq_q, seq_k, dim2)?;
        let s_neg_gpu = self.tropical_matmul_nt_f32(&q_lift, &k_opp, seq_q, seq_k, dim2)?;
        let s_pos = self.ctx.download_f32(&s_pos_gpu, seq_q * seq_k)?;
        let s_neg = self.ctx.download_f32(&s_neg_gpu, seq_q * seq_k)?;

        Ok(tropical_select_candidates_from_scores(
            &s_pos, &s_neg, seq_q, seq_k, top_k,
        ))
    }

    // ------------------------------------------------------------------------
    // 15, 16, 17. Algebraic Multigrid (AMG) 2D V-Cycle Latent Denoiser
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn dispatch_amg_jacobi_2d_f32(
        &self,
        u_in: &HipBuffer,
        rhs: &HipBuffer,
        out: &HipBuffer,
        c: usize,
        h: usize,
        w: usize,
        lambda: f32,
        omega: f32,
        mode: u32,
    ) -> Result<(), GpuError> {
        let mut u_p = u_in.as_raw_ptr();
        let mut rhs_p = rhs.as_raw_ptr();
        let mut out_p = out.as_raw_ptr();
        let mut cu = checked_u32(c, "c")?;
        let mut hu = checked_u32(h, "h")?;
        let mut wu = checked_u32(w, "w")?;
        let mut lam_v = lambda;
        let mut om_v = omega;
        let mut mode_u = mode;
        let gx = checked_u32(w.div_ceil(16), "grid_x")?;
        let gy = checked_u32(h.div_ceil(16), "grid_y")?;
        let mut params = [
            &mut u_p as *mut *mut c_void as *mut c_void,
            &mut rhs_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut cu as *mut u32 as *mut c_void,
            &mut hu as *mut u32 as *mut c_void,
            &mut wu as *mut u32 as *mut c_void,
            &mut lam_v as *mut f32 as *mut c_void,
            &mut om_v as *mut f32 as *mut c_void,
            &mut mode_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.launch(
                self.amg_jacobi_smooth_2d_f32_fn,
                (gx, gy, cu),
                (16, 16, 1),
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn amg_vcycle_level_f32(
        &self,
        u: &mut HipBuffer,
        rhs: &HipBuffer,
        c: usize,
        h: usize,
        w: usize,
        level: usize,
        lambda: f32,
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<(), GpuError> {
        const OMEGA: f32 = 2.0 / 3.0;
        let mut tmp = self.ctx.alloc(c * h * w * 4)?;

        for _ in 0..pre_smooth {
            self.dispatch_amg_jacobi_2d_f32(u, rhs, &tmp, c, h, w, lambda, OMEGA, 0)?;
            std::mem::swap(u, &mut tmp);
        }

        if level > 1 && (h > 2 || w > 2) {
            let hc = (h / 2).max(1);
            let wc = (w / 2).max(1);

            // Residual r_f = rhs - A u into tmp
            self.dispatch_amg_jacobi_2d_f32(u, rhs, &tmp, c, h, w, lambda, OMEGA, 1)?;

            // Restrict r_c = R r_f
            let r_c = self.ctx.alloc(c * hc * wc * 4)?;
            let mut cu = checked_u32(c, "c")?;
            let mut hfu = checked_u32(h, "h_f")?;
            let mut wfu = checked_u32(w, "w_f")?;
            let mut hcu = checked_u32(hc, "h_c")?;
            let mut wcu = checked_u32(wc, "w_c")?;
            {
                let mut fine_p = tmp.as_raw_ptr();
                let mut coarse_p = r_c.as_raw_ptr();
                let gx = checked_u32(wc.div_ceil(16), "grid_x")?;
                let gy = checked_u32(hc.div_ceil(16), "grid_y")?;
                let mut params = [
                    &mut fine_p as *mut *mut c_void as *mut c_void,
                    &mut coarse_p as *mut *mut c_void as *mut c_void,
                    &mut cu as *mut u32 as *mut c_void,
                    &mut hfu as *mut u32 as *mut c_void,
                    &mut wfu as *mut u32 as *mut c_void,
                    &mut hcu as *mut u32 as *mut c_void,
                    &mut wcu as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.launch(
                        self.amg_restrict_2d_f32_fn,
                        (gx, gy, cu),
                        (16, 16, 1),
                        &mut params,
                    )?;
                }
            }

            // Coarse-grid error solve A_c e_c = r_c starting from e_c = 0
            let mut e_c = self.ctx.alloc(c * hc * wc * 4)?;
            self.ctx.memset_zero(&e_c, c * hc * wc * 4)?;
            self.amg_vcycle_level_f32(
                &mut e_c,
                &r_c,
                c,
                hc,
                wc,
                level - 1,
                lambda * 0.25,
                pre_smooth,
                post_smooth,
            )?;

            // Prolongate & add correction: u += 1.0 * P e_c
            {
                let mut coarse_p = e_c.as_raw_ptr();
                let mut fine_p = u.as_raw_ptr();
                let mut alpha = 1.0f32;
                let gx = checked_u32(w.div_ceil(16), "grid_x")?;
                let gy = checked_u32(h.div_ceil(16), "grid_y")?;
                let mut params = [
                    &mut coarse_p as *mut *mut c_void as *mut c_void,
                    &mut fine_p as *mut *mut c_void as *mut c_void,
                    &mut cu as *mut u32 as *mut c_void,
                    &mut hfu as *mut u32 as *mut c_void,
                    &mut wfu as *mut u32 as *mut c_void,
                    &mut hcu as *mut u32 as *mut c_void,
                    &mut wcu as *mut u32 as *mut c_void,
                    &mut alpha as *mut f32 as *mut c_void,
                ];
                unsafe {
                    self.launch(
                        self.amg_prolong_add_2d_f32_fn,
                        (gx, gy, cu),
                        (16, 16, 1),
                        &mut params,
                    )?;
                }
            }
        }

        for _ in 0..post_smooth {
            self.dispatch_amg_jacobi_2d_f32(u, rhs, &tmp, c, h, w, lambda, OMEGA, 0)?;
            std::mem::swap(u, &mut tmp);
        }

        Ok(())
    }

    /// Multi-level Algebraic Multigrid (AMG) 2D V-cycle latent denoiser on `[C, H, W]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn amg_vcycle_denoise_bf16(
        &self,
        x: &HipBuffer,
        channels: usize,
        height: usize,
        width: usize,
        levels: usize,
        blend: f32,
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<HipBuffer, GpuError> {
        let total = channels * height * width;
        if total == 0 || levels == 0 || blend <= 0.0 {
            return self.ctx.clone_buffer(x);
        }
        let rhs_f32 = self.ctx.alloc(total * 4)?;
        self.bf16_to_f32(x, &rhs_f32, total)?;
        let mut u_f32 = self.ctx.clone_buffer(&rhs_f32)?;

        self.amg_vcycle_level_f32(
            &mut u_f32,
            &rhs_f32,
            channels,
            height,
            width,
            levels,
            0.5,
            pre_smooth.max(1),
            post_smooth.max(1),
        )?;

        let out = self.ctx.alloc(total * 2)?;
        if blend < 1.0 {
            let blended = self.ctx.alloc(total * 4)?;
            self.dispatch_amg_jacobi_2d_f32(
                &u_f32,
                &rhs_f32,
                &blended,
                channels,
                height,
                width,
                0.0,
                blend.clamp(0.0, 1.0),
                2,
            )?;
            self.f32_to_bf16(&blended, &out, total)?;
        } else {
            self.f32_to_bf16(&u_f32, &out, total)?;
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // 18, 19, 20. MaxVol/ACA & Multi-Level FMM GPU Attention Support Stages
    // ------------------------------------------------------------------------

    /// Gather `n_rows` rows of width `d` from BF16 `src` by `indices_u32[0..n_rows]` into `dst`.
    pub fn gather_rows_bf16(
        &self,
        src: &HipBuffer,
        indices_u32: &HipBuffer,
        dst: &HipBuffer,
        n_rows: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        if n_rows == 0 || d == 0 {
            return Ok(());
        }
        let mut src_p = src.as_raw_ptr();
        let mut idx_p = indices_u32.as_raw_ptr();
        let mut dst_p = dst.as_raw_ptr();
        let mut nr_u = checked_u32(n_rows, "n_rows")?;
        let mut d_u = checked_u32(d, "d")?;
        let gx = checked_u32((n_rows * d).div_ceil(256), "grid_x")?;
        let mut params = [
            &mut src_p as *mut *mut c_void as *mut c_void,
            &mut idx_p as *mut *mut c_void as *mut c_void,
            &mut dst_p as *mut *mut c_void as *mut c_void,
            &mut nr_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.launch(self.gather_rows_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// Per-row scaled logit shift-exp + row max & row sum (`__launch_bounds__(256)`).
    #[allow(clippy::too_many_arguments)]
    pub fn row_exp_shift_bf16(
        &self,
        logits: &HipBuffer,
        col_bias: Option<&HipBuffer>,
        out_exp: &HipBuffer,
        row_max: &HipBuffer,
        row_sum: &HipBuffer,
        rows: usize,
        cols: usize,
        scale: f32,
        normalize: bool,
    ) -> Result<(), GpuError> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut logits_p = logits.as_raw_ptr();
        let mut bias_p = col_bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut out_p = out_exp.as_raw_ptr();
        let mut rmax_p = row_max.as_raw_ptr();
        let mut rsum_p = row_sum.as_raw_ptr();
        let mut cols_u = checked_u32(cols, "cols")?;
        let mut scale_v = scale;
        let mut flags: u32 = (col_bias.is_some() as u32) | ((normalize as u32) << 1);
        let rows_u = checked_u32(rows, "rows")?;
        let tpg = cols.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut logits_p as *mut *mut c_void as *mut c_void,
            &mut bias_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut rmax_p as *mut *mut c_void as *mut c_void,
            &mut rsum_p as *mut *mut c_void as *mut c_void,
            &mut cols_u as *mut u32 as *mut c_void,
            &mut scale_v as *mut f32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.launch(
                self.row_exp_shift_bf16_fn,
                (rows_u, 1, 1),
                (tpg, 1, 1),
                &mut params,
            )
        }
    }

    /// Online log-sum-exp merge of `(o_add, m_add, l_add)` into `(o_acc, m_acc, l_acc)`,
    /// optionally scattering leaf row `r` into `dst_rows[r]` (`__launch_bounds__(256)`).
    #[allow(clippy::too_many_arguments)]
    pub fn fmm_far_accumulate_bf16(
        &self,
        o_acc: &HipBuffer,
        m_acc: &HipBuffer,
        l_acc: &HipBuffer,
        o_add: &HipBuffer,
        m_add: &HipBuffer,
        l_add: &HipBuffer,
        dst_rows: Option<&HipBuffer>,
        n_rows: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        if n_rows == 0 || d == 0 {
            return Ok(());
        }
        let mut o_acc_p = o_acc.as_raw_ptr();
        let mut m_acc_p = m_acc.as_raw_ptr();
        let mut l_acc_p = l_acc.as_raw_ptr();
        let mut o_add_p = o_add.as_raw_ptr();
        let mut m_add_p = m_add.as_raw_ptr();
        let mut l_add_p = l_add.as_raw_ptr();
        let mut dst_rows_p = dst_rows.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut d_u = checked_u32(d, "d")?;
        let mut use_idx: u32 = dst_rows.is_some() as u32;
        let rows_u = checked_u32(n_rows, "n_rows")?;
        let tpg = d.next_power_of_two().clamp(32, 256) as u32;
        let mut params = [
            &mut o_acc_p as *mut *mut c_void as *mut c_void,
            &mut m_acc_p as *mut *mut c_void as *mut c_void,
            &mut l_acc_p as *mut *mut c_void as *mut c_void,
            &mut o_add_p as *mut *mut c_void as *mut c_void,
            &mut m_add_p as *mut *mut c_void as *mut c_void,
            &mut l_add_p as *mut *mut c_void as *mut c_void,
            &mut dst_rows_p as *mut *mut c_void as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut use_idx as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.launch(
                self.fmm_far_accumulate_bf16_fn,
                (rows_u, 1, 1),
                (tpg, 1, 1),
                &mut params,
            )
        }
    }
}

// ============================================================================
// HipAlKernels (All 6 Systems A–L Exotic Math AMD HIP Kernels)
// ============================================================================

/// HIPRTC-compiled suite of all 6 Systems A–L AMD HIP kernels (`al_kernels.hip`).
pub struct HipAlKernels {
    module: HipModuleHandle,
    sigreg_epps_pulley_f32_fn: HipFunction,
    log_sinkhorn_row_f32_fn: HipFunction,
    pga_sandwich_f32_fn: HipFunction,
    schur_ssm_scan_f32_fn: HipFunction,
    zolotarev_axpy_combine_f32_fn: HipFunction,
    aaa_barycentric_combine_bf16_fn: HipFunction,
}

unsafe impl Send for HipAlKernels {}
unsafe impl Sync for HipAlKernels {}

impl std::fmt::Debug for HipAlKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipAlKernels")
            .field("ctx", self.module.ctx())
            .field("kernel_count", &6usize)
            .finish()
    }
}

impl HipAlKernels {
    /// JIT-compile all 6 Systems A–L AMD HIP kernels via HIPRTC and resolve every handle.
    pub fn compile(ctx: Arc<HipContext>) -> Result<Self, GpuError> {
        let full_src = hip_al_full_source();
        let module = HipModuleHandle::compile_hiprtc(ctx, &full_src, "al_kernels.hip")?;
        Ok(Self {
            sigreg_epps_pulley_f32_fn: module.get_function("sigreg_epps_pulley_f32")?,
            log_sinkhorn_row_f32_fn: module.get_function("log_sinkhorn_row_f32")?,
            pga_sandwich_f32_fn: module.get_function("pga_sandwich_f32")?,
            schur_ssm_scan_f32_fn: module.get_function("schur_ssm_scan_f32")?,
            zolotarev_axpy_combine_f32_fn: module.get_function("zolotarev_axpy_combine_f32")?,
            aaa_barycentric_combine_bf16_fn: module.get_function("aaa_barycentric_combine_bf16")?,
            module,
        })
    }

    /// Underlying AMD HIP context.
    #[inline]
    pub fn ctx(&self) -> &Arc<HipContext> {
        self.module.ctx()
    }

    /// 1. SIGReg Epps-Pulley empirical characteristic function loss & projection gradient.
    #[allow(clippy::too_many_arguments)]
    pub fn sigreg_epps_pulley_f32(
        &self,
        proj: &HipBuffer,
        t_nodes: &HipBuffer,
        w_nodes: &HipBuffer,
        slice_losses: &HipBuffer,
        grad_proj: Option<&HipBuffer>,
        b: usize,
        m: usize,
        q: usize,
        grad_scale: f32,
    ) -> Result<(), GpuError> {
        if m == 0 {
            return Ok(());
        }
        let mut proj_p = proj.as_raw_ptr();
        let mut t_p = t_nodes.as_raw_ptr();
        let mut w_p = w_nodes.as_raw_ptr();
        let mut loss_p = slice_losses.as_raw_ptr();
        let mut grad_p = grad_proj.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_u = checked_u32(b, "B")?;
        let mut m_u = checked_u32(m, "M")?;
        let mut q_u = checked_u32(q, "Q")?;
        let mut gs = grad_scale;
        let mut params = [
            &mut proj_p as *mut *mut c_void as *mut c_void,
            &mut t_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut loss_p as *mut *mut c_void as *mut c_void,
            &mut grad_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut q_u as *mut u32 as *mut c_void,
            &mut gs as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.sigreg_epps_pulley_f32_fn, (m_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 2. Stabilized log-domain Sinkhorn-Knopp row (`transpose = false`) or column (`transpose = true`) dual update.
    #[allow(clippy::too_many_arguments)]
    pub fn log_sinkhorn_row_f32(
        &self,
        cost: &HipBuffer,
        dual_in: &HipBuffer,
        log_marginal: Option<&HipBuffer>,
        dual_out: &HipBuffer,
        n: usize,
        m: usize,
        eps: f32,
        transpose: bool,
    ) -> Result<(), GpuError> {
        let outer = if transpose { m } else { n };
        if outer == 0 {
            return Ok(());
        }
        let mut c_p = cost.as_raw_ptr();
        let mut din_p = dual_in.as_raw_ptr();
        let mut marg_p = log_marginal.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dout_p = dual_out.as_raw_ptr();
        let mut n_u = checked_u32(n, "N")?;
        let mut m_u = checked_u32(m, "M")?;
        let mut eps_v = eps;
        let mut flags: u32 = (transpose as u32) | ((log_marginal.is_some() as u32) << 1);
        let gx = checked_u32(outer, "grid_x")?;
        let mut params = [
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut din_p as *mut *mut c_void as *mut c_void,
            &mut marg_p as *mut *mut c_void as *mut c_void,
            &mut dout_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
            &mut flags as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.log_sinkhorn_row_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 3. Exact 16-component Cl(3, 0, 1) PGA motor sandwich product `y = M x ~M`.
    pub fn pga_sandwich_f32(
        &self,
        motors: &HipBuffer,
        x: &HipBuffer,
        out: &HipBuffer,
        batch: usize,
        broadcast_motor: bool,
    ) -> Result<(), GpuError> {
        if batch == 0 {
            return Ok(());
        }
        let mut m_p = motors.as_raw_ptr();
        let mut x_p = x.as_raw_ptr();
        let mut out_p = out.as_raw_ptr();
        let mut b_u = checked_u32(batch, "batch")?;
        let mut bc_u = broadcast_motor as u32;
        let gx = checked_u32(batch.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut m_p as *mut *mut c_void as *mut c_void,
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.pga_sandwich_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 4. Banded non-normal Real-Schur 2x2 oscillatory + upper-triangular SSM scan.
    #[allow(clippy::too_many_arguments)]
    pub fn schur_ssm_scan_f32(
        &self,
        x: &HipBuffer,
        diag_a: &HipBuffer,
        diag_b: &HipBuffer,
        upper: Option<&HipBuffer>,
        h_init: Option<&HipBuffer>,
        out: &HipBuffer,
        batch: usize,
        seq: usize,
        dim: usize,
        bandwidth: usize,
    ) -> Result<(), GpuError> {
        if batch == 0 || seq == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut da_p = diag_a.as_raw_ptr();
        let mut db_p = diag_b.as_raw_ptr();
        let mut up_p = upper.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut hi_p = h_init.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut out_p = out.as_raw_ptr();
        let mut b_u = checked_u32(batch, "batch")?;
        let mut s_u = checked_u32(seq, "seq")?;
        let mut d_u = checked_u32(dim, "dim")?;
        let mut bw_u = checked_u32(bandwidth, "bandwidth")?;
        let mut has_init = h_init.is_some() as u32;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut da_p as *mut *mut c_void as *mut c_void,
            &mut db_p as *mut *mut c_void as *mut c_void,
            &mut up_p as *mut *mut c_void as *mut c_void,
            &mut hi_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut s_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut bw_u as *mut u32 as *mut c_void,
            &mut has_init as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.schur_ssm_scan_f32_fn, (b_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 5. Fused multi-term Zolotarev partial-fraction accumulation.
    pub fn zolotarev_axpy_combine_f32(
        &self,
        z_stack: &HipBuffer,
        coeffs: &HipBuffer,
        y: &HipBuffer,
        scale_m: f32,
        num_terms: usize,
        num_elems: usize,
    ) -> Result<(), GpuError> {
        if num_elems == 0 {
            return Ok(());
        }
        let mut z_p = z_stack.as_raw_ptr();
        let mut c_p = coeffs.as_raw_ptr();
        let mut y_p = y.as_raw_ptr();
        let mut sm = scale_m;
        let mut nt_u = checked_u32(num_terms, "num_terms")?;
        let mut ne_u = checked_u32(num_elems, "num_elems")?;
        let gx = checked_u32(num_elems.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut z_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut y_p as *mut *mut c_void as *mut c_void,
            &mut sm as *mut f32 as *mut c_void,
            &mut nt_u as *mut u32 as *mut c_void,
            &mut ne_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.zolotarev_axpy_combine_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 6. Fused multi-snapshot AAA / Loewner / TaylorSeer barycentric combine (BF16).
    pub fn aaa_barycentric_combine_bf16(
        &self,
        h_stack: &HipBuffer,
        weights: &HipBuffer,
        y: &HipBuffer,
        num_snaps: usize,
        num_elems: usize,
    ) -> Result<(), GpuError> {
        if num_elems == 0 {
            return Ok(());
        }
        let mut h_p = h_stack.as_raw_ptr();
        let mut w_p = weights.as_raw_ptr();
        let mut y_p = y.as_raw_ptr();
        let mut ns_u = checked_u32(num_snaps, "num_snaps")?;
        let mut ne_u = checked_u32(num_elems, "num_elems")?;
        let gx = checked_u32(num_elems.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut h_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut y_p as *mut *mut c_void as *mut c_void,
            &mut ns_u as *mut u32 as *mut c_void,
            &mut ne_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.aaa_barycentric_combine_bf16_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }
}

// ============================================================================
// HipMvKernels (All 6 Systems M–V Exotic Math AMD HIP Kernels)
// ============================================================================

/// HIPRTC-compiled suite of all 6 Systems M–V AMD HIP kernels (`mv_kernels.hip`).
pub struct HipMvKernels {
    module: HipModuleHandle,
    lorentz_distance_attn_f32_fn: HipFunction,
    chebyshev_wavelet_step_2d_f32_fn: HipFunction,
    tt_core_contract_f32_fn: HipFunction,
    signature_chen_combine_f32_fn: HipFunction,
    port_hamiltonian_step_f32_fn: HipFunction,
    kalman_rank1_update_f32_fn: HipFunction,
}

unsafe impl Send for HipMvKernels {}
unsafe impl Sync for HipMvKernels {}

impl std::fmt::Debug for HipMvKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipMvKernels")
            .field("ctx", self.module.ctx())
            .field("kernel_count", &6usize)
            .finish()
    }
}

impl HipMvKernels {
    /// JIT-compile all 6 Systems M–V AMD HIP kernels via HIPRTC and resolve every handle.
    pub fn compile(ctx: Arc<HipContext>) -> Result<Self, GpuError> {
        let full_src = hip_mv_full_source();
        let module = HipModuleHandle::compile_hiprtc(ctx, &full_src, "mv_kernels.hip")?;
        Ok(Self {
            lorentz_distance_attn_f32_fn: module.get_function("lorentz_distance_attn_f32")?,
            chebyshev_wavelet_step_2d_f32_fn: module.get_function("chebyshev_wavelet_step_2d_f32")?,
            tt_core_contract_f32_fn: module.get_function("tt_core_contract_f32")?,
            signature_chen_combine_f32_fn: module.get_function("signature_chen_combine_f32")?,
            port_hamiltonian_step_f32_fn: module.get_function("port_hamiltonian_step_f32")?,
            kalman_rank1_update_f32_fn: module.get_function("kalman_rank1_update_f32")?,
            module,
        })
    }

    /// Underlying AMD HIP context.
    #[inline]
    pub fn ctx(&self) -> &Arc<HipContext> {
        self.module.ctx()
    }

    /// 1. Hyperbolic Lorentz distance attention & Einstein midpoint aggregation.
    #[allow(clippy::too_many_arguments)]
    pub fn lorentz_distance_attn_f32(
        &self,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        out: &HipBuffer,
        n: usize,
        m: usize,
        d_plus_1: usize,
        curvature: f32,
        beta: f32,
    ) -> Result<(), GpuError> {
        if n == 0 || m == 0 || d_plus_1 <= 1 {
            return Ok(());
        }
        let mut q_p = q.as_raw_ptr();
        let mut k_p = k.as_raw_ptr();
        let mut v_p = v.as_raw_ptr();
        let mut o_p = out.as_raw_ptr();
        let mut n_i = checked_i32(n, "N")?;
        let mut m_i = checked_i32(m, "M")?;
        let mut d_i = checked_i32(d_plus_1, "D_plus_1")?;
        let mut curv = curvature;
        let mut b_v = beta;
        let gx = checked_u32(n, "grid_x")?;
        let mut params = [
            &mut q_p as *mut *mut c_void as *mut c_void,
            &mut k_p as *mut *mut c_void as *mut c_void,
            &mut v_p as *mut *mut c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut curv as *mut f32 as *mut c_void,
            &mut b_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.lorentz_distance_attn_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 2. Matrix-free 2D normalized grid Laplacian Chebyshev wavelet recurrence step.
    #[allow(clippy::too_many_arguments)]
    pub fn chebyshev_wavelet_step_2d_f32(
        &self,
        t_prev: Option<&HipBuffer>,
        t_curr: &HipBuffer,
        t_next: &HipBuffer,
        accum: Option<&HipBuffer>,
        coeff_next: f32,
        c: usize,
        h: usize,
        w: usize,
        is_first_step: bool,
    ) -> Result<(), GpuError> {
        let total = c.saturating_mul(h).saturating_mul(w);
        if total == 0 {
            return Ok(());
        }
        let mut prev_p = t_prev.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut curr_p = t_curr.as_raw_ptr();
        let mut next_p = t_next.as_raw_ptr();
        let mut acc_p = accum.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut coeff = coeff_next;
        let mut c_i = checked_i32(c, "C")?;
        let mut h_i = checked_i32(h, "H")?;
        let mut w_i = checked_i32(w, "W")?;
        let mut first_i = is_first_step as i32;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut prev_p as *mut *mut c_void as *mut c_void,
            &mut curr_p as *mut *mut c_void as *mut c_void,
            &mut next_p as *mut *mut c_void as *mut c_void,
            &mut acc_p as *mut *mut c_void as *mut c_void,
            &mut coeff as *mut f32 as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut w_i as *mut i32 as *mut c_void,
            &mut first_i as *mut i32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.chebyshev_wavelet_step_2d_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 3. Batched Tensor-Train core contraction `Y[B, n_out, r_right]`.
    #[allow(clippy::too_many_arguments)]
    pub fn tt_core_contract_f32(
        &self,
        x: &HipBuffer,
        core: &HipBuffer,
        y: &HipBuffer,
        b: usize,
        r_left: usize,
        n_out: usize,
        n_in: usize,
        r_right: usize,
    ) -> Result<(), GpuError> {
        let total = b.saturating_mul(n_out).saturating_mul(r_right);
        if total == 0 || r_left == 0 || n_in == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut c_p = core.as_raw_ptr();
        let mut y_p = y.as_raw_ptr();
        let mut b_i = checked_i32(b, "B")?;
        let mut rl_i = checked_i32(r_left, "r_left")?;
        let mut no_i = checked_i32(n_out, "n_out")?;
        let mut ni_i = checked_i32(n_in, "n_in")?;
        let mut rr_i = checked_i32(r_right, "r_right")?;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut y_p as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut rl_i as *mut i32 as *mut c_void,
            &mut no_i as *mut i32 as *mut c_void,
            &mut ni_i as *mut i32 as *mut c_void,
            &mut rr_i as *mut i32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.tt_core_contract_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 4. Parallel associative depth-2 Chen path signature multiplication.
    #[allow(clippy::too_many_arguments)]
    pub fn signature_chen_combine_f32(
        &self,
        a1: &HipBuffer,
        a2: &HipBuffer,
        b1: &HipBuffer,
        b2: &HipBuffer,
        c1: &HipBuffer,
        c2: &HipBuffer,
        count: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        if count == 0 || d == 0 {
            return Ok(());
        }
        let mut a1_p = a1.as_raw_ptr();
        let mut a2_p = a2.as_raw_ptr();
        let mut b1_p = b1.as_raw_ptr();
        let mut b2_p = b2.as_raw_ptr();
        let mut c1_p = c1.as_raw_ptr();
        let mut c2_p = c2.as_raw_ptr();
        let mut cnt_i = checked_i32(count, "count")?;
        let mut d_i = checked_i32(d, "D")?;
        let gx = checked_u32(count, "grid_x")?;
        let mut params = [
            &mut a1_p as *mut *mut c_void as *mut c_void,
            &mut a2_p as *mut *mut c_void as *mut c_void,
            &mut b1_p as *mut *mut c_void as *mut c_void,
            &mut b2_p as *mut *mut c_void as *mut c_void,
            &mut c1_p as *mut *mut c_void as *mut c_void,
            &mut c2_p as *mut *mut c_void as *mut c_void,
            &mut cnt_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.signature_chen_combine_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 5. Fused low-rank Port-Hamiltonian midpoint RK2 forward step.
    #[allow(clippy::too_many_arguments)]
    pub fn port_hamiltonian_step_f32(
        &self,
        x: &HipBuffer,
        u_j: Option<&HipBuffer>,
        v_j: Option<&HipBuffer>,
        l_r: Option<&HipBuffer>,
        h_diag: &HipBuffer,
        b_port: Option<&HipBuffer>,
        u_ctrl: Option<&HipBuffer>,
        x_out: &HipBuffer,
        b: usize,
        d: usize,
        r_skew: usize,
        r_diss: usize,
        port_dim: usize,
        dt: f32,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut uj_p = u_j.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut vj_p = v_j.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut lr_p = l_r.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut h_p = h_diag.as_raw_ptr();
        let mut bp_p = b_port.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut uc_p = u_ctrl.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut xo_p = x_out.as_raw_ptr();
        let mut b_i = checked_i32(b, "B")?;
        let mut d_i = checked_i32(d, "D")?;
        let mut rs_i = checked_i32(r_skew, "r_skew")?;
        let mut rd_i = checked_i32(r_diss, "r_diss")?;
        let mut pd_i = checked_i32(port_dim, "port_dim")?;
        let mut dt_v = dt;
        let gx = checked_u32(b, "grid_x")?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut uj_p as *mut *mut c_void as *mut c_void,
            &mut vj_p as *mut *mut c_void as *mut c_void,
            &mut lr_p as *mut *mut c_void as *mut c_void,
            &mut h_p as *mut *mut c_void as *mut c_void,
            &mut bp_p as *mut *mut c_void as *mut c_void,
            &mut uc_p as *mut *mut c_void as *mut c_void,
            &mut xo_p as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut rd_i as *mut i32 as *mut c_void,
            &mut pd_i as *mut i32 as *mut c_void,
            &mut dt_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.port_hamiltonian_step_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 6. Batched Potter square-root Cholesky scalar-observation Kalman update.
    #[allow(clippy::too_many_arguments)]
    pub fn kalman_rank1_update_f32(
        &self,
        s_factor: &HipBuffer,
        mean: &HipBuffer,
        h_row: &HipBuffer,
        y_obs: f32,
        r_var: f32,
        b: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut s_p = s_factor.as_raw_ptr();
        let mut mu_p = mean.as_raw_ptr();
        let mut h_p = h_row.as_raw_ptr();
        let mut y_v = y_obs;
        let mut r_v = r_var;
        let mut b_i = checked_i32(b, "B")?;
        let mut d_i = checked_i32(d, "D")?;
        let gx = checked_u32(b, "grid_x")?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut mu_p as *mut *mut c_void as *mut c_void,
            &mut h_p as *mut *mut c_void as *mut c_void,
            &mut y_v as *mut f32 as *mut c_void,
            &mut r_v as *mut f32 as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.kalman_rank1_update_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }
}

// ============================================================================
// HipWafKernels (All 6 Systems W–AF Exotic Math AMD HIP Kernels)
// ============================================================================

/// HIPRTC-compiled suite of all 6 Systems W–AF AMD HIP kernels (`waf_kernels.hip`).
pub struct HipWafKernels {
    module: HipModuleHandle,
    birkhoff_sinkhorn_log_f32_fn: HipFunction,
    hodge_laplacian_1form_2d_f32_fn: HipFunction,
    rpcholesky_residual_update_f32_fn: HipFunction,
    fractional_soe_step_f32_fn: HipFunction,
    bregman_mirror_geodesic_f32_fn: HipFunction,
    mmd_imq_grad_flow_f32_fn: HipFunction,
}

unsafe impl Send for HipWafKernels {}
unsafe impl Sync for HipWafKernels {}

impl std::fmt::Debug for HipWafKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipWafKernels")
            .field("ctx", self.module.ctx())
            .field("kernel_count", &6usize)
            .finish()
    }
}

impl HipWafKernels {
    /// JIT-compile all 6 Systems W–AF AMD HIP kernels via HIPRTC and resolve every handle.
    pub fn compile(ctx: Arc<HipContext>) -> Result<Self, GpuError> {
        let full_src = hip_waf_full_source();
        let module = HipModuleHandle::compile_hiprtc(ctx, &full_src, "waf_kernels.hip")?;
        Ok(Self {
            birkhoff_sinkhorn_log_f32_fn: module.get_function("birkhoff_sinkhorn_log_f32")?,
            hodge_laplacian_1form_2d_f32_fn: module.get_function("hodge_laplacian_1form_2d_f32")?,
            rpcholesky_residual_update_f32_fn: module.get_function("rpcholesky_residual_update_f32")?,
            fractional_soe_step_f32_fn: module.get_function("fractional_soe_step_f32")?,
            bregman_mirror_geodesic_f32_fn: module.get_function("bregman_mirror_geodesic_f32")?,
            mmd_imq_grad_flow_f32_fn: module.get_function("mmd_imq_grad_flow_f32")?,
            module,
        })
    }

    /// Underlying AMD HIP context.
    #[inline]
    pub fn ctx(&self) -> &Arc<HipContext> {
        self.module.ctx()
    }

    /// 1. Log-domain Birkhoff Sinkhorn-Knopp doubly stochastic projection.
    #[allow(clippy::too_many_arguments)]
    pub fn birkhoff_sinkhorn_log_f32(
        &self,
        s: &HipBuffer,
        p: &HipBuffer,
        log_u: &HipBuffer,
        log_v: &HipBuffer,
        b: usize,
        n: usize,
        tau: f32,
        max_iters: usize,
    ) -> Result<(), GpuError> {
        if b == 0 || n == 0 {
            return Ok(());
        }
        let mut s_p = s.as_raw_ptr();
        let mut p_p = p.as_raw_ptr();
        let mut lu_p = log_u.as_raw_ptr();
        let mut lv_p = log_v.as_raw_ptr();
        let mut b_i = checked_i32(b, "B")?;
        let mut n_i = checked_i32(n, "N")?;
        let mut tau_v = tau;
        let mut it_i = checked_i32(max_iters, "max_iters")?;
        let gx = checked_u32(b, "grid_x")?;
        let mut params = [
            &mut s_p as *mut *mut c_void as *mut c_void,
            &mut p_p as *mut *mut c_void as *mut c_void,
            &mut lu_p as *mut *mut c_void as *mut c_void,
            &mut lv_p as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut tau_v as *mut f32 as *mut c_void,
            &mut it_i as *mut i32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.birkhoff_sinkhorn_log_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 2. Discrete Exterior Calculus 2D 1-form Hodge Laplacian `d0*d0^T + d1^T*d1`.
    #[allow(clippy::too_many_arguments)]
    pub fn hodge_laplacian_1form_2d_f32(
        &self,
        in_h: &HipBuffer,
        in_v: &HipBuffer,
        out_h: &HipBuffer,
        out_v: &HipBuffer,
        c: usize,
        h: usize,
        w: usize,
        periodic: bool,
    ) -> Result<(), GpuError> {
        let total = c.saturating_mul(h).saturating_mul(w);
        if total == 0 {
            return Ok(());
        }
        let mut ih_p = in_h.as_raw_ptr();
        let mut iv_p = in_v.as_raw_ptr();
        let mut oh_p = out_h.as_raw_ptr();
        let mut ov_p = out_v.as_raw_ptr();
        let mut c_i = checked_i32(c, "C")?;
        let mut h_i = checked_i32(h, "H")?;
        let mut w_i = checked_i32(w, "W")?;
        let mut per_i = periodic as i32;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut ih_p as *mut *mut c_void as *mut c_void,
            &mut iv_p as *mut *mut c_void as *mut c_void,
            &mut oh_p as *mut *mut c_void as *mut c_void,
            &mut ov_p as *mut *mut c_void as *mut c_void,
            &mut c_i as *mut i32 as *mut c_void,
            &mut h_i as *mut i32 as *mut c_void,
            &mut w_i as *mut i32 as *mut c_void,
            &mut per_i as *mut i32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.hodge_laplacian_1form_2d_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 3. Randomly Pivoted Cholesky Schur column & diagonal residual update.
    #[allow(clippy::too_many_arguments)]
    pub fn rpcholesky_residual_update_f32(
        &self,
        col_a: &HipBuffer,
        f_cols: &HipBuffer,
        f_new_col: &HipBuffer,
        diag_res: &HipBuffer,
        n: usize,
        r_curr: usize,
        pivot: usize,
        inv_sqrt_pivot: f32,
    ) -> Result<(), GpuError> {
        if n == 0 {
            return Ok(());
        }
        let mut ca_p = col_a.as_raw_ptr();
        let mut f_p = f_cols.as_raw_ptr();
        let mut fn_p = f_new_col.as_raw_ptr();
        let mut dr_p = diag_res.as_raw_ptr();
        let mut n_i = checked_i32(n, "N")?;
        let mut r_i = checked_i32(r_curr, "r_curr")?;
        let mut piv_i = checked_i32(pivot, "pivot")?;
        let mut isp = inv_sqrt_pivot;
        let gx = checked_u32(n.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut ca_p as *mut *mut c_void as *mut c_void,
            &mut f_p as *mut *mut c_void as *mut c_void,
            &mut fn_p as *mut *mut c_void as *mut c_void,
            &mut dr_p as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut r_i as *mut i32 as *mut c_void,
            &mut piv_i as *mut i32 as *mut c_void,
            &mut isp as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rpcholesky_residual_update_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 4. Fractional Caputo Sum-of-Exponentials (SOE) SSM pole step & readout.
    #[allow(clippy::too_many_arguments)]
    pub fn fractional_soe_step_f32(
        &self,
        h_poles: &HipBuffer,
        x_drive: &HipBuffer,
        exp_s_dt: &HipBuffer,
        weights: &HipBuffer,
        history_out: &HipBuffer,
        b: usize,
        d: usize,
        m: usize,
    ) -> Result<(), GpuError> {
        let total = b.saturating_mul(d);
        if total == 0 || m == 0 {
            return Ok(());
        }
        let mut hp_p = h_poles.as_raw_ptr();
        let mut xd_p = x_drive.as_raw_ptr();
        let mut ed_p = exp_s_dt.as_raw_ptr();
        let mut w_p = weights.as_raw_ptr();
        let mut ho_p = history_out.as_raw_ptr();
        let mut b_i = checked_i32(b, "B")?;
        let mut d_i = checked_i32(d, "D")?;
        let mut m_i = checked_i32(m, "M")?;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut hp_p as *mut *mut c_void as *mut c_void,
            &mut xd_p as *mut *mut c_void as *mut c_void,
            &mut ed_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut ho_p as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.fractional_soe_step_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 5. Dual-flat Bregman mirror geodesic interpolation across 5 Legendre generators.
    #[allow(clippy::too_many_arguments)]
    pub fn bregman_mirror_geodesic_f32(
        &self,
        x0: &HipBuffer,
        x1: &HipBuffer,
        xt: &HipBuffer,
        b: usize,
        d: usize,
        t: f32,
        gen_kind: i32,
        p_or_eps: f32,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut x0_p = x0.as_raw_ptr();
        let mut x1_p = x1.as_raw_ptr();
        let mut xt_p = xt.as_raw_ptr();
        let mut b_i = checked_i32(b, "B")?;
        let mut d_i = checked_i32(d, "D")?;
        let mut t_v = t;
        let mut gk_i = gen_kind;
        let mut pe_v = p_or_eps;
        let gx = checked_u32(b, "grid_x")?;
        let mut params = [
            &mut x0_p as *mut *mut c_void as *mut c_void,
            &mut x1_p as *mut *mut c_void as *mut c_void,
            &mut xt_p as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut t_v as *mut f32 as *mut c_void,
            &mut gk_i as *mut i32 as *mut c_void,
            &mut pe_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.bregman_mirror_geodesic_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 6. Tiled heavy-tailed Inverse-Multiquadric MMD particle gradient flow.
    #[allow(clippy::too_many_arguments)]
    pub fn mmd_imq_grad_flow_f32(
        &self,
        x: &HipBuffer,
        y: &HipBuffer,
        grad_x: &HipBuffer,
        n_x: usize,
        n_y: usize,
        d: usize,
        scale_sq: f32,
    ) -> Result<(), GpuError> {
        if n_x == 0 || n_y == 0 || d == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut y_p = y.as_raw_ptr();
        let mut gx_p = grad_x.as_raw_ptr();
        let mut nx_i = checked_i32(n_x, "N_x")?;
        let mut ny_i = checked_i32(n_y, "N_y")?;
        let mut d_i = checked_i32(d, "D")?;
        let mut ss_v = scale_sq;
        let gx = checked_u32(n_x, "grid_x")?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut y_p as *mut *mut c_void as *mut c_void,
            &mut gx_p as *mut *mut c_void as *mut c_void,
            &mut nx_i as *mut i32 as *mut c_void,
            &mut ny_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut ss_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mmd_imq_grad_flow_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }
}

// ============================================================================
// HipTrainKernels (All 24 GPU Training, Autograd & Optimizer AMD HIP Kernels)
// ============================================================================

/// HIPRTC-compiled suite of all 24 GPU training, backward & optimizer AMD HIP kernels (`train_kernels.hip`).
pub struct HipTrainKernels {
    module: HipModuleHandle,
    sgemm_tn_accum_f32_fn: HipFunction,
    sgemm_nn_grad_x_f32_fn: HipFunction,
    sgemm_nt_bf16_accum_f32_fn: HipFunction,
    rmsnorm_bwd_f32_fn: HipFunction,
    silu_swiglu_bwd_f32_fn: HipFunction,
    rope_2d_3d_bwd_f32_fn: HipFunction,
    adaln_modulate_bwd_f32_fn: HipFunction,
    flash_attn_bwd_f32_fn: HipFunction,
    cross_entropy_bregman_bwd_f32_fn: HipFunction,
    mse_adaptive_meanflow_bwd_f32_fn: HipFunction,
    birkhoff_sinkhorn_ift_bwd_f32_fn: HipFunction,
    port_hamiltonian_rk2_bwd_f32_fn: HipFunction,
    contractive_deq_anderson_step_f32_fn: HipFunction,
    contractive_deq_ift_bwd_step_f32_fn: HipFunction,
    fractional_soe_scan_fwd_f32_fn: HipFunction,
    fractional_soe_scan_bwd_f32_fn: HipFunction,
    icnn_brenier_grad_hess_f32_fn: HipFunction,
    sigreg_etf_fwht_bwd_f32_fn: HipFunction,
    adamw_fused_bf16_master_f32_fn: HipFunction,
    zolotarev_muon_poly_step_f32_fn: HipFunction,
    sketchy_galore_proj_f32_fn: HipFunction,
    wy_nullspace_grad_proj_f32_fn: HipFunction,
    grad_clip_scale_f32_fn: HipFunction,
}

unsafe impl Send for HipTrainKernels {}
unsafe impl Sync for HipTrainKernels {}

impl std::fmt::Debug for HipTrainKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipTrainKernels")
            .field("ctx", self.module.ctx())
            .field("kernel_count", &24usize)
            .finish()
    }
}

impl HipTrainKernels {
    /// JIT-compile all 24 GPU training/autograd/optimizer AMD HIP kernels via HIPRTC.
    pub fn compile(ctx: Arc<HipContext>) -> Result<Self, GpuError> {
        let full_src = hip_train_full_source();
        let module = HipModuleHandle::compile_hiprtc(ctx, &full_src, "train_kernels.hip")?;
        Ok(Self {
            sgemm_tn_accum_f32_fn: module.get_function("sgemm_tn_accum_f32")?,
            sgemm_nn_grad_x_f32_fn: module.get_function("sgemm_nn_grad_x_f32")?,
            sgemm_nt_bf16_accum_f32_fn: module.get_function("sgemm_nt_bf16_accum_f32")?,
            rmsnorm_bwd_f32_fn: module.get_function("rmsnorm_bwd_f32")?,
            silu_swiglu_bwd_f32_fn: module.get_function("silu_swiglu_bwd_f32")?,
            rope_2d_3d_bwd_f32_fn: module.get_function("rope_2d_3d_bwd_f32")?,
            adaln_modulate_bwd_f32_fn: module.get_function("adaln_modulate_bwd_f32")?,
            flash_attn_bwd_f32_fn: module.get_function("flash_attn_bwd_f32")?,
            cross_entropy_bregman_bwd_f32_fn: module.get_function("cross_entropy_bregman_bwd_f32")?,
            mse_adaptive_meanflow_bwd_f32_fn: module.get_function("mse_adaptive_meanflow_bwd_f32")?,
            birkhoff_sinkhorn_ift_bwd_f32_fn: module.get_function("birkhoff_sinkhorn_ift_bwd_f32")?,
            port_hamiltonian_rk2_bwd_f32_fn: module.get_function("port_hamiltonian_rk2_bwd_f32")?,
            contractive_deq_anderson_step_f32_fn: module.get_function("contractive_deq_anderson_step_f32")?,
            contractive_deq_ift_bwd_step_f32_fn: module.get_function("contractive_deq_ift_bwd_step_f32")?,
            fractional_soe_scan_fwd_f32_fn: module.get_function("fractional_soe_scan_fwd_f32")?,
            fractional_soe_scan_bwd_f32_fn: module.get_function("fractional_soe_scan_bwd_f32")?,
            icnn_brenier_grad_hess_f32_fn: module.get_function("icnn_brenier_grad_hess_f32")?,
            sigreg_etf_fwht_bwd_f32_fn: module.get_function("sigreg_etf_fwht_bwd_f32")?,
            adamw_fused_bf16_master_f32_fn: module.get_function("adamw_fused_bf16_master_f32")?,
            zolotarev_muon_poly_step_f32_fn: module.get_function("zolotarev_muon_poly_step_f32")?,
            sketchy_galore_proj_f32_fn: module.get_function("sketchy_galore_proj_f32")?,
            wy_nullspace_grad_proj_f32_fn: module.get_function("wy_nullspace_grad_proj_f32")?,
            grad_clip_scale_f32_fn: module.get_function("grad_clip_scale_f32")?,
            module,
        })
    }

    /// Underlying AMD HIP context.
    #[inline]
    pub fn ctx(&self) -> &Arc<HipContext> {
        self.module.ctx()
    }

    /// 1. `dW[M, N] = beta * dW + alpha * A^T[M, K] * B[K, N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_tn_accum_f32(
        &self,
        a: &HipBuffer,
        b: &HipBuffer,
        dw: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let mut a_p = a.as_raw_ptr();
        let mut b_p = b.as_raw_ptr();
        let mut dw_p = dw.as_raw_ptr();
        let mut m_u = checked_u32(m, "M")?;
        let mut n_u = checked_u32(n, "N")?;
        let mut k_u = checked_u32(k, "K")?;
        let mut al = alpha;
        let mut bt = beta;
        let gx = checked_u32(n.div_ceil(16), "grid_x")?;
        let gy = checked_u32(m.div_ceil(16), "grid_y")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut dw_p as *mut *mut c_void as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut al as *mut f32 as *mut c_void,
            &mut bt as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.sgemm_tn_accum_f32_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
    }

    /// 2. `dX[M, N] = beta * dX + alpha * dY[M, K] * W[K, N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_nn_grad_x_f32(
        &self,
        dy: &HipBuffer,
        w: &HipBuffer,
        dx: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let mut dy_p = dy.as_raw_ptr();
        let mut w_p = w.as_raw_ptr();
        let mut dx_p = dx.as_raw_ptr();
        let mut m_u = checked_u32(m, "M")?;
        let mut n_u = checked_u32(n, "N")?;
        let mut k_u = checked_u32(k, "K")?;
        let mut al = alpha;
        let mut bt = beta;
        let gx = checked_u32(n.div_ceil(16), "grid_x")?;
        let gy = checked_u32(m.div_ceil(16), "grid_y")?;
        let mut params = [
            &mut dy_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut dx_p as *mut *mut c_void as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut al as *mut f32 as *mut c_void,
            &mut bt as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.sgemm_nn_grad_x_f32_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
    }

    /// 3. Mixed-precision BF16 NT matmul accumulating into FP32 `C_f32[M, N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_nt_bf16_accum_f32(
        &self,
        a_bf16: &HipBuffer,
        b_bf16: &HipBuffer,
        c_f32: &HipBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let mut a_p = a_bf16.as_raw_ptr();
        let mut b_p = b_bf16.as_raw_ptr();
        let mut c_p = c_f32.as_raw_ptr();
        let mut m_u = checked_u32(m, "M")?;
        let mut n_u = checked_u32(n, "N")?;
        let mut k_u = checked_u32(k, "K")?;
        let mut al = alpha;
        let mut bt = beta;
        let gx = checked_u32(n.div_ceil(16), "grid_x")?;
        let gy = checked_u32(m.div_ceil(16), "grid_y")?;
        let mut params = [
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut c_p as *mut *mut c_void as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut k_u as *mut u32 as *mut c_void,
            &mut al as *mut f32 as *mut c_void,
            &mut bt as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.sgemm_nt_bf16_accum_f32_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
    }

    /// 4. Exact RMSNorm backward computing `dX` and atomic-accumulating `dGamma`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_f32(
        &self,
        x: &HipBuffer,
        gamma: Option<&HipBuffer>,
        dy: &HipBuffer,
        dx: &HipBuffer,
        dgamma: Option<&HipBuffer>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut g_p = gamma.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dy_p = dy.as_raw_ptr();
        let mut dx_p = dx.as_raw_ptr();
        let mut dg_p = dgamma.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut r_u = checked_u32(rows, "rows")?;
        let mut d_u = checked_u32(dim, "dim")?;
        let mut eps_v = eps;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut dy_p as *mut *mut c_void as *mut c_void,
            &mut dx_p as *mut *mut c_void as *mut c_void,
            &mut dg_p as *mut *mut c_void as *mut c_void,
            &mut r_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rmsnorm_bwd_f32_fn, (r_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 5. Exact fused SwiGLU backward computing `dGate` and `dUp`.
    pub fn silu_swiglu_bwd_f32(
        &self,
        gate: &HipBuffer,
        up: &HipBuffer,
        dy: &HipBuffer,
        dgate: &HipBuffer,
        dup: &HipBuffer,
        n: usize,
    ) -> Result<(), GpuError> {
        if n == 0 {
            return Ok(());
        }
        let mut g_p = gate.as_raw_ptr();
        let mut u_p = up.as_raw_ptr();
        let mut dy_p = dy.as_raw_ptr();
        let mut dg_p = dgate.as_raw_ptr();
        let mut du_p = dup.as_raw_ptr();
        let mut n_u = checked_u32(n, "n")?;
        let gx = checked_u32(n.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut u_p as *mut *mut c_void as *mut c_void,
            &mut dy_p as *mut *mut c_void as *mut c_void,
            &mut dg_p as *mut *mut c_void as *mut c_void,
            &mut du_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.silu_swiglu_bwd_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 6. Exact inverse 2D/3D RoPE rotation backward (`flags`: bit0 = HL layout, bit1 = split_half).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_2d_3d_bwd_f32(
        &self,
        dy: &HipBuffer,
        cos_sin: &HipBuffer,
        dx: &HipBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        flags: u32,
    ) -> Result<(), GpuError> {
        let pairs = seq.saturating_mul(n_heads).saturating_mul(head_dim / 2);
        if pairs == 0 {
            return Ok(());
        }
        let mut dy_p = dy.as_raw_ptr();
        let mut cs_p = cos_sin.as_raw_ptr();
        let mut dx_p = dx.as_raw_ptr();
        let mut s_u = checked_u32(seq, "seq")?;
        let mut h_u = checked_u32(n_heads, "n_heads")?;
        let mut d_u = checked_u32(head_dim, "head_dim")?;
        let mut fl_u = flags;
        let gx = checked_u32(pairs.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut dy_p as *mut *mut c_void as *mut c_void,
            &mut cs_p as *mut *mut c_void as *mut c_void,
            &mut dx_p as *mut *mut c_void as *mut c_void,
            &mut s_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut fl_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.rope_2d_3d_bwd_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 7. Exact AdaLN shift/scale/gate backward (`dX`, `dShift`, `dScale`, `dGate`).
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_bwd_f32(
        &self,
        x: &HipBuffer,
        shift: Option<&HipBuffer>,
        scale: Option<&HipBuffer>,
        gate: Option<&HipBuffer>,
        dy: &HipBuffer,
        dx: &HipBuffer,
        dshift: Option<&HipBuffer>,
        dscale: Option<&HipBuffer>,
        dgate: Option<&HipBuffer>,
        rows: usize,
        dim: usize,
        broadcast_row: bool,
    ) -> Result<(), GpuError> {
        let total = rows.saturating_mul(dim);
        if total == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut sh_p = shift.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut sc_p = scale.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut gt_p = gate.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dy_p = dy.as_raw_ptr();
        let mut dx_p = dx.as_raw_ptr();
        let mut dsh_p = dshift.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dsc_p = dscale.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dgt_p = dgate.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut r_u = checked_u32(rows, "rows")?;
        let mut d_u = checked_u32(dim, "dim")?;
        let mut bc_u = broadcast_row as u32;
        let gx = checked_u32(total.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut sh_p as *mut *mut c_void as *mut c_void,
            &mut sc_p as *mut *mut c_void as *mut c_void,
            &mut gt_p as *mut *mut c_void as *mut c_void,
            &mut dy_p as *mut *mut c_void as *mut c_void,
            &mut dx_p as *mut *mut c_void as *mut c_void,
            &mut dsh_p as *mut *mut c_void as *mut c_void,
            &mut dsc_p as *mut *mut c_void as *mut c_void,
            &mut dgt_p as *mut *mut c_void as *mut c_void,
            &mut r_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut bc_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.adaln_modulate_bwd_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 8. IO-aware tiled FlashAttention-2 backward computing `dQ, dK, dV` from saved LSE `L`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_bwd_f32(
        &self,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        o: &HipBuffer,
        do_in: &HipBuffer,
        lse: Option<&HipBuffer>,
        dq: &HipBuffer,
        dk: &HipBuffer,
        dv: &HipBuffer,
        l_q: usize,
        l_kv: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mask_mode: u32,
        causal_offset: usize,
    ) -> Result<(), GpuError> {
        if l_q == 0 || l_kv == 0 || n_q_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let mut q_p = q.as_raw_ptr();
        let mut k_p = k.as_raw_ptr();
        let mut v_p = v.as_raw_ptr();
        let mut o_p = o.as_raw_ptr();
        let mut do_p = do_in.as_raw_ptr();
        let mut l_p = lse.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dq_p = dq.as_raw_ptr();
        let mut dk_p = dk.as_raw_ptr();
        let mut dv_p = dv.as_raw_ptr();
        let mut lq_u = checked_u32(l_q, "L_q")?;
        let mut lkv_u = checked_u32(l_kv, "L_kv")?;
        let mut nqh_u = checked_u32(n_q_heads, "n_q_heads")?;
        let mut nkvh_u = checked_u32(n_kv_heads, "n_kv_heads")?;
        let mut hd_u = checked_u32(head_dim, "head_dim")?;
        let mut sc_v = scale;
        let mut mm_u = mask_mode;
        let mut co_u = checked_u32(causal_offset, "causal_offset")?;
        let mut params = [
            &mut q_p as *mut *mut c_void as *mut c_void,
            &mut k_p as *mut *mut c_void as *mut c_void,
            &mut v_p as *mut *mut c_void as *mut c_void,
            &mut o_p as *mut *mut c_void as *mut c_void,
            &mut do_p as *mut *mut c_void as *mut c_void,
            &mut l_p as *mut *mut c_void as *mut c_void,
            &mut dq_p as *mut *mut c_void as *mut c_void,
            &mut dk_p as *mut *mut c_void as *mut c_void,
            &mut dv_p as *mut *mut c_void as *mut c_void,
            &mut lq_u as *mut u32 as *mut c_void,
            &mut lkv_u as *mut u32 as *mut c_void,
            &mut nqh_u as *mut u32 as *mut c_void,
            &mut nkvh_u as *mut u32 as *mut c_void,
            &mut hd_u as *mut u32 as *mut c_void,
            &mut sc_v as *mut f32 as *mut c_void,
            &mut mm_u as *mut u32 as *mut c_void,
            &mut co_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.flash_attn_bwd_f32_fn, (lq_u, nqh_u, 1), (256, 1, 1), &mut params) }
    }

    /// 9. Fused cross-entropy / NegEntropy KL Bregman loss & logit gradient.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_bregman_bwd_f32(
        &self,
        logits: &HipBuffer,
        targets: Option<&HipBuffer>,
        target_probs: Option<&HipBuffer>,
        losses: Option<&HipBuffer>,
        dlogits: &HipBuffer,
        rows: usize,
        vocab: usize,
        label_smoothing: f32,
        grad_scale: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || vocab == 0 {
            return Ok(());
        }
        let mut l_p = logits.as_raw_ptr();
        let mut t_p = targets.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut tp_p = target_probs.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut loss_p = losses.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dl_p = dlogits.as_raw_ptr();
        let mut r_u = checked_u32(rows, "rows")?;
        let mut v_u = checked_u32(vocab, "vocab")?;
        let mut ls_v = label_smoothing;
        let mut gs_v = grad_scale;
        let mut params = [
            &mut l_p as *mut *mut c_void as *mut c_void,
            &mut t_p as *mut *mut c_void as *mut c_void,
            &mut tp_p as *mut *mut c_void as *mut c_void,
            &mut loss_p as *mut *mut c_void as *mut c_void,
            &mut dl_p as *mut *mut c_void as *mut c_void,
            &mut r_u as *mut u32 as *mut c_void,
            &mut v_u as *mut u32 as *mut c_void,
            &mut ls_v as *mut f32 as *mut c_void,
            &mut gs_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.cross_entropy_bregman_bwd_f32_fn, (r_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 10. Fused MeanFlow adaptive p-norm loss & gradient.
    #[allow(clippy::too_many_arguments)]
    pub fn mse_adaptive_meanflow_bwd_f32(
        &self,
        u_pred: &HipBuffer,
        u_tgt: &HipBuffer,
        losses: Option<&HipBuffer>,
        du: &HipBuffer,
        b: usize,
        d: usize,
        p_exp: f32,
        c_eps: f32,
        grad_scale: f32,
        stop_grad_weight: bool,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut up_p = u_pred.as_raw_ptr();
        let mut ut_p = u_tgt.as_raw_ptr();
        let mut l_p = losses.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut du_p = du.as_raw_ptr();
        let mut b_u = checked_u32(b, "B")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut p_v = p_exp;
        let mut c_v = c_eps;
        let mut gs_v = grad_scale;
        let mut sg_u = stop_grad_weight as u32;
        let mut params = [
            &mut up_p as *mut *mut c_void as *mut c_void,
            &mut ut_p as *mut *mut c_void as *mut c_void,
            &mut l_p as *mut *mut c_void as *mut c_void,
            &mut du_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut p_v as *mut f32 as *mut c_void,
            &mut c_v as *mut f32 as *mut c_void,
            &mut gs_v as *mut f32 as *mut c_void,
            &mut sg_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.mse_adaptive_meanflow_bwd_f32_fn, (b_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 11. O(1)-memory Schur-complement / CG implicit fixed-point backward for Birkhoff-Sinkhorn.
    #[allow(clippy::too_many_arguments)]
    pub fn birkhoff_sinkhorn_ift_bwd_f32(
        &self,
        p: &HipBuffer,
        dp: &HipBuffer,
        ds: &HipBuffer,
        b: usize,
        n: usize,
        tau: f32,
        cg_max_iters: usize,
        cg_tol: f32,
    ) -> Result<(), GpuError> {
        if b == 0 || n == 0 {
            return Ok(());
        }
        let mut p_p = p.as_raw_ptr();
        let mut dp_p = dp.as_raw_ptr();
        let mut ds_p = ds.as_raw_ptr();
        let mut b_i = checked_i32(b, "B")?;
        let mut n_i = checked_i32(n, "N")?;
        let mut tau_v = tau;
        let mut it_i = checked_i32(cg_max_iters, "cg_max_iters")?;
        let mut tol_v = cg_tol;
        let gx = checked_u32(b, "grid_x")?;
        let mut params = [
            &mut p_p as *mut *mut c_void as *mut c_void,
            &mut dp_p as *mut *mut c_void as *mut c_void,
            &mut ds_p as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut tau_v as *mut f32 as *mut c_void,
            &mut it_i as *mut i32 as *mut c_void,
            &mut tol_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.birkhoff_sinkhorn_ift_bwd_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 12. Fused RK2 midpoint backward for low-rank skew J & PSD R Port-Hamiltonian blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn port_hamiltonian_rk2_bwd_f32(
        &self,
        x: &HipBuffer,
        dx_out: &HipBuffer,
        u_j: Option<&HipBuffer>,
        v_j: Option<&HipBuffer>,
        l_r: Option<&HipBuffer>,
        h_diag: &HipBuffer,
        b_port: Option<&HipBuffer>,
        u_ctrl: Option<&HipBuffer>,
        dx: &HipBuffer,
        du_j: Option<&HipBuffer>,
        dv_j: Option<&HipBuffer>,
        dl_r: Option<&HipBuffer>,
        dh_diag: Option<&HipBuffer>,
        db_port: Option<&HipBuffer>,
        du_ctrl: Option<&HipBuffer>,
        b: usize,
        d: usize,
        r_skew: usize,
        r_diss: usize,
        port_dim: usize,
        dt: f32,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut dxo_p = dx_out.as_raw_ptr();
        let mut uj_p = u_j.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut vj_p = v_j.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut lr_p = l_r.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut h_p = h_diag.as_raw_ptr();
        let mut bp_p = b_port.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut uc_p = u_ctrl.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dx_p = dx.as_raw_ptr();
        let mut duj_p = du_j.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dvj_p = dv_j.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dlr_p = dl_r.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dh_p = dh_diag.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dbp_p = db_port.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut duc_p = du_ctrl.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_i = checked_i32(b, "B")?;
        let mut d_i = checked_i32(d, "D")?;
        let mut rs_i = checked_i32(r_skew, "r_skew")?;
        let mut rd_i = checked_i32(r_diss, "r_diss")?;
        let mut pd_i = checked_i32(port_dim, "port_dim")?;
        let mut dt_v = dt;
        let gx = checked_u32(b, "grid_x")?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut dxo_p as *mut *mut c_void as *mut c_void,
            &mut uj_p as *mut *mut c_void as *mut c_void,
            &mut vj_p as *mut *mut c_void as *mut c_void,
            &mut lr_p as *mut *mut c_void as *mut c_void,
            &mut h_p as *mut *mut c_void as *mut c_void,
            &mut bp_p as *mut *mut c_void as *mut c_void,
            &mut uc_p as *mut *mut c_void as *mut c_void,
            &mut dx_p as *mut *mut c_void as *mut c_void,
            &mut duj_p as *mut *mut c_void as *mut c_void,
            &mut dvj_p as *mut *mut c_void as *mut c_void,
            &mut dlr_p as *mut *mut c_void as *mut c_void,
            &mut dh_p as *mut *mut c_void as *mut c_void,
            &mut dbp_p as *mut *mut c_void as *mut c_void,
            &mut duc_p as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut rs_i as *mut i32 as *mut c_void,
            &mut rd_i as *mut i32 as *mut c_void,
            &mut pd_i as *mut i32 as *mut c_void,
            &mut dt_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.port_hamiltonian_rk2_bwd_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 13. Batched DEQ fixed-point residual + Anderson damped update step.
    #[allow(clippy::too_many_arguments)]
    pub fn contractive_deq_anderson_step_f32(
        &self,
        z_curr: &HipBuffer,
        f_curr: &HipBuffer,
        z_hist: Option<&HipBuffer>,
        g_hist: Option<&HipBuffer>,
        z_next: &HipBuffer,
        res_out: Option<&HipBuffer>,
        res_norm_sq: Option<&HipBuffer>,
        b: usize,
        d: usize,
        m_hist: usize,
        beta: f32,
        reg_lambda: f32,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut zc_p = z_curr.as_raw_ptr();
        let mut fc_p = f_curr.as_raw_ptr();
        let mut zh_p = z_hist.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut gh_p = g_hist.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut zn_p = z_next.as_raw_ptr();
        let mut ro_p = res_out.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut rn_p = res_norm_sq.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_u = checked_u32(b, "B")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut m_u = checked_u32(m_hist, "m_hist")?;
        let mut beta_v = beta;
        let mut lam_v = reg_lambda;
        let mut params = [
            &mut zc_p as *mut *mut c_void as *mut c_void,
            &mut fc_p as *mut *mut c_void as *mut c_void,
            &mut zh_p as *mut *mut c_void as *mut c_void,
            &mut gh_p as *mut *mut c_void as *mut c_void,
            &mut zn_p as *mut *mut c_void as *mut c_void,
            &mut ro_p as *mut *mut c_void as *mut c_void,
            &mut rn_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut beta_v as *mut f32 as *mut c_void,
            &mut lam_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.contractive_deq_anderson_step_f32_fn, (b_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 14. Batched transpose-Jacobian linear fixed-point iteration for O(1)-memory DEQ backward.
    #[allow(clippy::too_many_arguments)]
    pub fn contractive_deq_ift_bwd_step_f32(
        &self,
        v_curr: &HipBuffer,
        d_z_star: &HipBuffer,
        j_f: Option<&HipBuffer>,
        jtv_in: Option<&HipBuffer>,
        v_next: &HipBuffer,
        res_norm_sq: Option<&HipBuffer>,
        b: usize,
        d: usize,
        damping: f32,
        shared_jac: bool,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut vc_p = v_curr.as_raw_ptr();
        let mut dz_p = d_z_star.as_raw_ptr();
        let mut jf_p = j_f.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut jtv_p = jtv_in.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut vn_p = v_next.as_raw_ptr();
        let mut rn_p = res_norm_sq.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_u = checked_u32(b, "B")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut damp_v = damping;
        let mut sj_u = shared_jac as u32;
        let mut params = [
            &mut vc_p as *mut *mut c_void as *mut c_void,
            &mut dz_p as *mut *mut c_void as *mut c_void,
            &mut jf_p as *mut *mut c_void as *mut c_void,
            &mut jtv_p as *mut *mut c_void as *mut c_void,
            &mut vn_p as *mut *mut c_void as *mut c_void,
            &mut rn_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut damp_v as *mut f32 as *mut c_void,
            &mut sj_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.contractive_deq_ift_bwd_step_f32_fn, (b_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 15. Parallel multi-pole fractional SOE recurrence scan forward across time & channels.
    #[allow(clippy::too_many_arguments)]
    pub fn fractional_soe_scan_fwd_f32(
        &self,
        x_drive: &HipBuffer,
        exp_s_dt: &HipBuffer,
        weights: &HipBuffer,
        h_init: Option<&HipBuffer>,
        y_out: &HipBuffer,
        h_final: Option<&HipBuffer>,
        b: usize,
        t: usize,
        d: usize,
        m: usize,
    ) -> Result<(), GpuError> {
        let total_bd = b.saturating_mul(d);
        if total_bd == 0 || t == 0 || m == 0 {
            return Ok(());
        }
        let mut x_p = x_drive.as_raw_ptr();
        let mut e_p = exp_s_dt.as_raw_ptr();
        let mut w_p = weights.as_raw_ptr();
        let mut hi_p = h_init.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut y_p = y_out.as_raw_ptr();
        let mut hf_p = h_final.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_u = checked_u32(b, "B")?;
        let mut t_u = checked_u32(t, "T")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut m_u = checked_u32(m, "M")?;
        let gx = checked_u32(total_bd.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut e_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut hi_p as *mut *mut c_void as *mut c_void,
            &mut y_p as *mut *mut c_void as *mut c_void,
            &mut hf_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut t_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.fractional_soe_scan_fwd_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 16. Exact reverse-time adjoint multi-pole fractional SOE backward.
    #[allow(clippy::too_many_arguments)]
    pub fn fractional_soe_scan_bwd_f32(
        &self,
        dy: &HipBuffer,
        dh_final: Option<&HipBuffer>,
        x_drive: Option<&HipBuffer>,
        h_init: Option<&HipBuffer>,
        exp_s_dt: &HipBuffer,
        weights: &HipBuffer,
        dx: &HipBuffer,
        dh_init: Option<&HipBuffer>,
        dweights: Option<&HipBuffer>,
        b: usize,
        t: usize,
        d: usize,
        m: usize,
    ) -> Result<(), GpuError> {
        let total_bd = b.saturating_mul(d);
        if total_bd == 0 || t == 0 || m == 0 {
            return Ok(());
        }
        let mut dy_p = dy.as_raw_ptr();
        let mut dhf_p = dh_final.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut x_p = x_drive.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut hi_p = h_init.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut e_p = exp_s_dt.as_raw_ptr();
        let mut w_p = weights.as_raw_ptr();
        let mut dx_p = dx.as_raw_ptr();
        let mut dhi_p = dh_init.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dw_p = dweights.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_u = checked_u32(b, "B")?;
        let mut t_u = checked_u32(t, "T")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut m_u = checked_u32(m, "M")?;
        let gx = checked_u32(total_bd.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut dy_p as *mut *mut c_void as *mut c_void,
            &mut dhf_p as *mut *mut c_void as *mut c_void,
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut hi_p as *mut *mut c_void as *mut c_void,
            &mut e_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut dx_p as *mut *mut c_void as *mut c_void,
            &mut dhi_p as *mut *mut c_void as *mut c_void,
            &mut dw_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut t_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.fractional_soe_scan_bwd_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 17. Batched ICNN Brenier map gradient & diagonal/full PSD Hessian evaluation.
    #[allow(clippy::too_many_arguments)]
    pub fn icnn_brenier_grad_hess_f32(
        &self,
        x: &HipBuffer,
        a: &HipBuffer,
        b_bias: Option<&HipBuffer>,
        w_out: Option<&HipBuffer>,
        psi_out: Option<&HipBuffer>,
        grad_out: &HipBuffer,
        hess_out: Option<&HipBuffer>,
        b: usize,
        d: usize,
        h: usize,
        beta: f32,
        alpha_quad: f32,
        full_hess: bool,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut a_p = a.as_raw_ptr();
        let mut bb_p = b_bias.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut w_p = w_out.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut psi_p = psi_out.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut g_p = grad_out.as_raw_ptr();
        let mut hs_p = hess_out.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_u = checked_u32(b, "B")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut h_u = checked_u32(h, "H")?;
        let mut beta_v = beta;
        let mut aq_v = alpha_quad;
        let mut fh_u = full_hess as u32;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut bb_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut psi_p as *mut *mut c_void as *mut c_void,
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut hs_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut h_u as *mut u32 as *mut c_void,
            &mut beta_v as *mut f32 as *mut c_void,
            &mut aq_v as *mut f32 as *mut c_void,
            &mut fh_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.icnn_brenier_grad_hess_f32_fn, (b_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 18. Fused Epps-Pulley SIGReg characteristic-function gradient in Kerdock ETF FWHT space.
    #[allow(clippy::too_many_arguments)]
    pub fn sigreg_etf_fwht_bwd_f32(
        &self,
        x: &HipBuffer,
        sign_masks: Option<&HipBuffer>,
        t_nodes: &HipBuffer,
        w_nodes: &HipBuffer,
        slice_losses: Option<&HipBuffer>,
        dx: Option<&HipBuffer>,
        b: usize,
        d: usize,
        num_bases: usize,
        q: usize,
        grad_scale: f32,
    ) -> Result<(), GpuError> {
        if num_bases == 0 || d == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut sm_p = sign_masks.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut t_p = t_nodes.as_raw_ptr();
        let mut w_p = w_nodes.as_raw_ptr();
        let mut sl_p = slice_losses.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut dx_p = dx.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut b_u = checked_u32(b, "B")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut nb_u = checked_u32(num_bases, "num_bases")?;
        let mut q_u = checked_u32(q, "Q")?;
        let mut gs_v = grad_scale;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut sm_p as *mut *mut c_void as *mut c_void,
            &mut t_p as *mut *mut c_void as *mut c_void,
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut sl_p as *mut *mut c_void as *mut c_void,
            &mut dx_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut nb_u as *mut u32 as *mut c_void,
            &mut q_u as *mut u32 as *mut c_void,
            &mut gs_v as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.sigreg_etf_fwht_bwd_f32_fn, (nb_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 19. Fused decoupled AdamW updating FP32 master, `m`, `v`, and stochastic-rounded BF16 copy.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_fused_bf16_master_f32(
        &self,
        master_f32: &HipBuffer,
        m_f32: &HipBuffer,
        v_f32: &HipBuffer,
        grad_f32: &HipBuffer,
        weights_bf16: Option<&HipBuffer>,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        grad_scale: f32,
        step: u32,
        rng_seed: u32,
        use_stochastic_round: bool,
    ) -> Result<(), GpuError> {
        if n == 0 {
            return Ok(());
        }
        let mut w_p = master_f32.as_raw_ptr();
        let mut m_p = m_f32.as_raw_ptr();
        let mut v_p = v_f32.as_raw_ptr();
        let mut g_p = grad_f32.as_raw_ptr();
        let mut bf_p = weights_bf16.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut n_u = checked_u32(n, "n")?;
        let mut lr_v = lr;
        let mut b1_v = beta1;
        let mut b2_v = beta2;
        let mut eps_v = eps;
        let mut wd_v = weight_decay;
        let mut gs_v = grad_scale;
        let mut st_u = step;
        let mut seed_u = rng_seed;
        let mut sr_u = use_stochastic_round as u32;
        let gx = checked_u32(n.div_ceil(256), "grid_x")?;
        let mut params = [
            &mut w_p as *mut *mut c_void as *mut c_void,
            &mut m_p as *mut *mut c_void as *mut c_void,
            &mut v_p as *mut *mut c_void as *mut c_void,
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut bf_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut lr_v as *mut f32 as *mut c_void,
            &mut b1_v as *mut f32 as *mut c_void,
            &mut b2_v as *mut f32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
            &mut wd_v as *mut f32 as *mut c_void,
            &mut gs_v as *mut f32 as *mut c_void,
            &mut st_u as *mut u32 as *mut c_void,
            &mut seed_u as *mut u32 as *mut c_void,
            &mut sr_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.adamw_fused_bf16_master_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 20. Batched matrix polynomial step `a*X + b*(X*G) + c*(X*G^2)` for Zolotarev-Muon.
    #[allow(clippy::too_many_arguments)]
    pub fn zolotarev_muon_poly_step_f32(
        &self,
        x: &HipBuffer,
        g: &HipBuffer,
        g_sq: Option<&HipBuffer>,
        x_out: &HipBuffer,
        b: usize,
        m: usize,
        n: usize,
        coeff_a: f32,
        coeff_b: f32,
        coeff_c: f32,
    ) -> Result<(), GpuError> {
        if b == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let mut x_p = x.as_raw_ptr();
        let mut g_p = g.as_raw_ptr();
        let mut g2_p = g_sq.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut xo_p = x_out.as_raw_ptr();
        let mut b_u = checked_u32(b, "B")?;
        let mut m_u = checked_u32(m, "M")?;
        let mut n_u = checked_u32(n, "N")?;
        let mut ca = coeff_a;
        let mut cb = coeff_b;
        let mut cc = coeff_c;
        let mut params = [
            &mut x_p as *mut *mut c_void as *mut c_void,
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut g2_p as *mut *mut c_void as *mut c_void,
            &mut xo_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut ca as *mut f32 as *mut c_void,
            &mut cb as *mut f32 as *mut c_void,
            &mut cc as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.zolotarev_muon_poly_step_f32_fn, (m_u, b_u, 1), (256, 1, 1), &mut params) }
    }

    /// 21. SketchyGaLore low-rank gradient projection (`unproject = false`: `P^T G`) / unprojection (`P G_low`).
    #[allow(clippy::too_many_arguments)]
    pub fn sketchy_galore_proj_f32(
        &self,
        p: &HipBuffer,
        g_in: &HipBuffer,
        g_out: &HipBuffer,
        m: usize,
        n: usize,
        r: usize,
        alpha: f32,
        beta: f32,
        unproject: bool,
    ) -> Result<(), GpuError> {
        let out_rows = if unproject { m } else { r };
        if out_rows == 0 || n == 0 {
            return Ok(());
        }
        let mut p_p = p.as_raw_ptr();
        let mut gi_p = g_in.as_raw_ptr();
        let mut go_p = g_out.as_raw_ptr();
        let mut m_u = checked_u32(m, "M")?;
        let mut n_u = checked_u32(n, "N")?;
        let mut r_u = checked_u32(r, "R")?;
        let mut al = alpha;
        let mut bt = beta;
        let mut dir_u = unproject as u32;
        let gx = checked_u32(n.div_ceil(16), "grid_x")?;
        let gy = checked_u32(out_rows.div_ceil(16), "grid_y")?;
        let mut params = [
            &mut p_p as *mut *mut c_void as *mut c_void,
            &mut gi_p as *mut *mut c_void as *mut c_void,
            &mut go_p as *mut *mut c_void as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut r_u as *mut u32 as *mut c_void,
            &mut al as *mut f32 as *mut c_void,
            &mut bt as *mut f32 as *mut c_void,
            &mut dir_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.sketchy_galore_proj_f32_fn, (gx, gy, 1), (16, 16, 1), &mut params) }
    }

    /// 23. Compact WY / orthogonal null-space continual-learning gradient projection.
    #[allow(clippy::too_many_arguments)]
    pub fn wy_nullspace_grad_proj_f32(
        &self,
        g_in: &HipBuffer,
        u: Option<&HipBuffer>,
        t_wy: Option<&HipBuffer>,
        g_safe: &HipBuffer,
        b: usize,
        d: usize,
        r: usize,
        alpha: f32,
    ) -> Result<(), GpuError> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut gi_p = g_in.as_raw_ptr();
        let mut u_p = u.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut tw_p = t_wy.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut gs_p = g_safe.as_raw_ptr();
        let mut b_u = checked_u32(b, "B")?;
        let mut d_u = checked_u32(d, "D")?;
        let mut r_u = checked_u32(r, "R")?;
        let mut al = alpha;
        let mut params = [
            &mut gi_p as *mut *mut c_void as *mut c_void,
            &mut u_p as *mut *mut c_void as *mut c_void,
            &mut tw_p as *mut *mut c_void as *mut c_void,
            &mut gs_p as *mut *mut c_void as *mut c_void,
            &mut b_u as *mut u32 as *mut c_void,
            &mut d_u as *mut u32 as *mut c_void,
            &mut r_u as *mut u32 as *mut c_void,
            &mut al as *mut f32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.wy_nullspace_grad_proj_f32_fn, (b_u, 1, 1), (256, 1, 1), &mut params) }
    }

    /// 24. Fused global L2 norm reduction & conditional gradient scaling (`mode`: 0=fused, 1=norm^2, 2=scale).
    pub fn grad_clip_scale_f32(
        &self,
        grad: &HipBuffer,
        global_norm_sq: Option<&HipBuffer>,
        n: usize,
        max_norm: f32,
        eps: f32,
        mode: u32,
    ) -> Result<(), GpuError> {
        if n == 0 {
            return Ok(());
        }
        let mut g_p = grad.as_raw_ptr();
        let mut ns_p = global_norm_sq.map_or(ptr::null_mut(), HipBuffer::as_raw_ptr);
        let mut n_u = checked_u32(n, "n")?;
        let mut mn_v = max_norm;
        let mut eps_v = eps;
        let mut m_u = mode;
        let gx = if mode == 0 {
            1u32
        } else {
            checked_u32(n.div_ceil(256), "grid_x")?
        };
        let mut params = [
            &mut g_p as *mut *mut c_void as *mut c_void,
            &mut ns_p as *mut *mut c_void as *mut c_void,
            &mut n_u as *mut u32 as *mut c_void,
            &mut mn_v as *mut f32 as *mut c_void,
            &mut eps_v as *mut f32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
        ];
        unsafe { self.module.launch(self.grad_clip_scale_f32_fn, (gx, 1, 1), (256, 1, 1), &mut params) }
    }
}
