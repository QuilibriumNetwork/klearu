//! Apple Metal GPU compute runtime & kernel suite for `klearu-accel` (`--features metal`, macOS).
//!
//! Compiles `kernels/metal/klearu_kernels.metal` once at device initialization via
//! `MTLDevice::newLibraryWithSource:options:error:` and exposes zero-copy unified-memory
//! [`MetalBuffer`] allocations (`MTLResourceOptions::StorageModeShared`) plus full LLM,
//! Leech $\Lambda_{24}$, and DeepSeek-V4.1-Flash (FP8 block, MXFP4, clamped SwiGLU,
//! mHC Sinkhorn-Knopp, CSA2 sparse/SWA attention) compute pipelines.

use std::any::Any;
use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use metal::foreign_types::ForeignType;
use metal::{
    Buffer, CommandBuffer, CommandQueue, CompileOptions, ComputeCommandEncoder,
    ComputePipelineState, Device, MTLCommandBufferStatus, MTLResourceOptions, MTLSize, NSRange,
};

use crate::gpu::{
    bf16_u16_to_f32_vec, checked_u32, f32_slice_to_bf16_u16,
    tropical_select_candidates_from_scores, GpuError,
};
use crate::leech::LeechBits;

/// Embedded Apple Metal Shading Language kernel source (`klearu_kernels.metal`).
pub const METAL_KERNELS_MSL: &str = include_str!("../../kernels/metal/klearu_kernels.metal");

// ----------------------------------------------------------------------------
// Parameter Structs Matching `klearu_kernels.metal` Layout Bit-for-Bit
// ----------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    add_c: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GemmParams {
    m: u32,
    n: u32,
    k: u32,
    block_r: u32,
    block_c: u32,
    scale_is_ue8m0: u32,
    add_c: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MxFp4GemmParams {
    m: u32,
    n: u32,
    k: u32,
    add_c: u32,
    out_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MxFp4GateUpParams {
    m: u32,
    n: u32,
    k: u32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LeechGemmParams {
    m: u32,
    n: u32,
    k: u32,
    is_2_5: u32,
    has_bias: u32,
    add_c: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    rows: u32,
    dim: u32,
    eps: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElemParams {
    total: u32,
    scalar: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rope1dParams {
    seq: u32,
    n_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    interleaved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FlashAttnParams {
    l_q: u32,
    l_kv: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    mask_mode: u32,
    causal_offset: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PermuteParams {
    seq: u32,
    num_heads: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvAppendParams {
    n_kv_heads: u32,
    src_len: u32,
    cache_max_seq: u32,
    cache_offset: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcParams {
    seq: u32,
    hc_mult: u32,
    dim: u32,
    sinkhorn_iters: u32,
    eps: f32,
    has_pre_in: u32,
    has_pre_out: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Csa2Params {
    l_q: u32,
    l_kv: u32,
    l_compress: u32,
    num_heads: u32,
    head_dim: u32,
    v_dim: u32,
    causal_offset: u32,
    window_size: u32,
    topk_len: u32,
    has_compress: u32,
    has_sparse: u32,
    has_attn_sink: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SliceParams {
    rows: u32,
    src_cols: u32,
    dst_cols: u32,
    col_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcScaleBiasParams {
    seq: u32,
    hc_mult: u32,
    scale_mode: u32,
    base_len: u32,
    has_raw: u32,
    has_scale: u32,
    has_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcStreamOpParams {
    seq: u32,
    hc_mult: u32,
    dim: u32,
    mode: u32,
    scale: f32,
    has_weights: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeTailParams {
    seq: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    flags: u32,
    pos_step: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluSplitParams {
    rows: u32,
    inter: u32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeRowOpParams {
    count: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GroupedGemmParams {
    m: u32,
    o_groups: u32,
    g_out: u32,
    g_in: u32,
    block_r: u32,
    block_c: u32,
    scale_is_ue8m0: u32,
    add_c: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Csa2KvAppendParams {
    seq: u32,
    src_dim: u32,
    dst_dim: u32,
    dst_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EngramGateParams {
    seq: u32,
    hc_mult: u32,
    dim: u32,
    clamp_val: f32,
    eps: f32,
    inv_sqrt_d: f32,
}

// ----------------------------------------------------------------------------
// MetalBuffer (Unified Shared Memory + Zero-Copy Sub-Buffer Offset Support)
// ----------------------------------------------------------------------------

/// RAII Apple Metal device buffer (`StorageModeShared` unified memory).
/// Supports optional sub-buffer `byte_offset` and backing `owner` so read-only
/// mmap shards can be bound zero-copy via `MTLDevice::newBufferWithBytesNoCopy`.
pub struct MetalBuffer {
    buf: Buffer,
    byte_offset: usize,
    len_bytes: usize,
    _owner: Option<Arc<dyn Any + Send + Sync>>,
}

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl std::fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("len_bytes", &self.len_bytes)
            .field("byte_offset", &self.byte_offset)
            .field("gpu_address", &self.ptr())
            .finish()
    }
}

impl MetalBuffer {
    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    #[inline]
    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    #[inline]
    pub fn ptr(&self) -> u64 {
        self.buf.gpu_address().wrapping_add(self.byte_offset as u64)
    }

    #[inline]
    pub(crate) fn raw(&self) -> &Buffer {
        &self.buf
    }

    #[inline]
    pub(crate) unsafe fn contents_ptr(&self) -> *mut u8 {
        (self.buf.contents() as *mut u8).add(self.byte_offset)
    }

    /// Raw unified-memory host pointer (`StorageModeShared`) for direct lock-free DMA/pread fills.
    #[inline]
    pub fn host_ptr(&self) -> *mut u8 {
        unsafe { self.contents_ptr() }
    }

    /// Create a zero-copy sub-buffer view (`byte_offset + offset .. + len`) retaining the same
    /// underlying `MTLBuffer` (0 allocation, 0 memcpy).
    pub fn slice_view(&self, offset: usize, len: usize) -> Result<MetalBuffer, GpuError> {
        if (offset & 3) != 0 || offset.saturating_add(len) > self.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "MetalBuffer::slice_view out of bounds or unaligned (offset={offset}, len={len}, parent={})",
                self.len_bytes
            )));
        }
        Ok(MetalBuffer {
            buf: self.buf.clone(),
            byte_offset: self.byte_offset + offset,
            len_bytes: len,
            _owner: self._owner.as_ref().map(Arc::clone),
        })
    }
}

// ----------------------------------------------------------------------------
// Pipelined Zero-Sync Metal Command Batching State
// ----------------------------------------------------------------------------

/// Maximum compute/blit operations encoded into one `MTLCommandBuffer` before
/// an asynchronous non-blocking `commit()` flushes it to the GPU pipeline.
const METAL_BATCH_MAX_OPS: usize = 256;

struct MetalCommandBatch {
    cmd: Option<CommandBuffer>,
    compute_enc: Option<ComputeCommandEncoder>,
    last_committed: Option<CommandBuffer>,
    ops: usize,
    /// GPU addresses of buffers bound in the open (uncommitted) `cmd`.
    current_bufs: HashSet<u64>,
    /// GPU addresses of buffers bound in committed command buffers not yet observed completed.
    inflight_bufs: HashSet<u64>,
}

// Objective-C retained Metal command buffers/encoders are accessed exclusively
// under `Mutex<MetalCommandBatch>`.
unsafe impl Send for MetalCommandBatch {}

impl MetalCommandBatch {
    fn new() -> Self {
        Self {
            cmd: None,
            compute_enc: None,
            last_committed: None,
            ops: 0,
            current_bufs: HashSet::new(),
            inflight_bufs: HashSet::new(),
        }
    }

    #[inline]
    fn ensure_cmd(&mut self, queue: &CommandQueue) {
        if self.cmd.is_none() {
            self.cmd = Some(queue.new_command_buffer().to_owned());
            self.ops = 0;
        }
    }

    #[inline]
    fn record_buf(&mut self, addr: u64) {
        self.current_bufs.insert(addr);
    }

    #[inline]
    fn reclaim_completed(&mut self) {
        if let Some(ref prev) = self.last_committed {
            if matches!(
                prev.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ) {
                self.last_committed = None;
                self.inflight_bufs.clear();
            }
        }
    }

    #[inline]
    fn end_compute_enc(&mut self) {
        if let Some(enc) = self.compute_enc.take() {
            enc.end_encoding();
        }
    }

    #[inline]
    fn commit_async(&mut self) {
        self.end_compute_enc();
        if let Some(cmd) = self.cmd.take() {
            self.reclaim_completed();
            self.inflight_bufs.extend(self.current_bufs.drain());
            cmd.commit();
            self.last_committed = Some(cmd);
            self.ops = 0;
        }
    }
}

// ----------------------------------------------------------------------------
// MetalComputeDevice (Runtime-Compiled MSL Pipeline Suite)
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// Apple Metal 3.2+ Wired Residency Set (`MTLResidencySet`)
// ----------------------------------------------------------------------------
//
// Keeps backbone weights, KV caches, and pooled MoE expert slabs permanently wired
// in Apple Silicon unified physical RAM (`requestResidency` + `queue.addResidencySet:`),
// forcing XNU to cleanly evict stale File-backed page cache instead of compressing
// active `MTLBuffer`s and eliminating per-command-buffer wire/unwire kernel overhead.

extern "C" {
    fn objc_getClass(name: *const i8) -> *mut c_void;
    fn sel_registerName(name: *const i8) -> *mut c_void;
    fn objc_msgSend();
}

struct ResidencyInner {
    rs: *mut c_void,
    wired_bytes: usize,
    max_wired_bytes: usize,
    dirty: bool,
    resident: bool,
}

unsafe impl Send for ResidencyInner {}

struct MetalResidencySet {
    inner: Mutex<ResidencyInner>,
    sel_add: *mut c_void,
    sel_remove: *mut c_void,
    sel_remove_all: *mut c_void,
    sel_commit: *mut c_void,
    sel_request: *mut c_void,
    sel_end: *mut c_void,
    sel_release: *mut c_void,
    sel_queue_add_rs: *mut c_void,
    sel_queue_rem_rs: *mut c_void,
}

unsafe impl Send for MetalResidencySet {}
unsafe impl Sync for MetalResidencySet {}

impl MetalResidencySet {
    fn new(device: &Device, queue: &CommandQueue, max_wired_bytes: usize) -> Option<Arc<Self>> {
        let disabled = std::env::var("KLEARU_METAL_WIRED")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"));
        if disabled || max_wired_bytes == 0 {
            return None;
        }
        unsafe {
            let cls_desc = objc_getClass(c"MTLResidencySetDescriptor".as_ptr());
            if cls_desc.is_null() {
                return None;
            }
            let sel_new = sel_registerName(c"new".as_ptr());
            let sel_set_cap = sel_registerName(c"setInitialCapacity:".as_ptr());
            let sel_new_rs = sel_registerName(c"newResidencySetWithDescriptor:error:".as_ptr());
            let sel_add = sel_registerName(c"addAllocation:".as_ptr());
            let sel_remove = sel_registerName(c"removeAllocation:".as_ptr());
            let sel_remove_all = sel_registerName(c"removeAllAllocations".as_ptr());
            let sel_commit = sel_registerName(c"commit".as_ptr());
            let sel_request = sel_registerName(c"requestResidency".as_ptr());
            let sel_end = sel_registerName(c"endResidency".as_ptr());
            let sel_release = sel_registerName(c"release".as_ptr());
            let sel_queue_add_rs = sel_registerName(c"addResidencySet:".as_ptr());
            let sel_queue_rem_rs = sel_registerName(c"removeResidencySet:".as_ptr());

            let msg_id0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const c_void);
            let msg_void_usize: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) =
                std::mem::transmute(objc_msgSend as *const c_void);
            let msg_new_rs: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const c_void);
            let msg_void0: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const c_void);
            let msg_void_id: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const c_void);

            let desc = msg_id0(cls_desc, sel_new);
            if desc.is_null() {
                return None;
            }
            msg_void_usize(desc, sel_set_cap, 4096);
            let mut err: *mut c_void = ptr::null_mut();
            let rs = msg_new_rs(device.as_ptr() as *mut c_void, sel_new_rs, desc, &mut err);
            msg_void0(desc, sel_release);
            if rs.is_null() || !err.is_null() {
                if !rs.is_null() {
                    msg_void0(rs, sel_release);
                }
                return None;
            }
            msg_void0(rs, sel_commit);
            msg_void_id(queue.as_ptr() as *mut c_void, sel_queue_add_rs, rs);

            Some(Arc::new(Self {
                inner: Mutex::new(ResidencyInner {
                    rs,
                    wired_bytes: 0,
                    max_wired_bytes,
                    dirty: false,
                    resident: false,
                }),
                sel_add,
                sel_remove,
                sel_remove_all,
                sel_commit,
                sel_request,
                sel_end,
                sel_release,
                sel_queue_add_rs,
                sel_queue_rem_rs,
            }))
        }
    }

    fn try_add(self: &Arc<Self>, buf: &Buffer, bytes: usize) -> Option<Arc<WiredBufferGuard>> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.rs.is_null() || g.wired_bytes.saturating_add(bytes) > g.max_wired_bytes {
            return None;
        }
        unsafe {
            let msg_void_id: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const c_void);
            msg_void_id(g.rs, self.sel_add, buf.as_ptr() as *mut c_void);
        }
        g.wired_bytes = g.wired_bytes.saturating_add(bytes);
        g.dirty = true;
        Some(Arc::new(WiredBufferGuard {
            rs: Arc::clone(self),
            buf: buf.clone(),
            bytes,
        }))
    }

    fn commit(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.rs.is_null() || !g.dirty {
            return;
        }
        unsafe {
            let msg_void0: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const c_void);
            msg_void0(g.rs, self.sel_commit);
            if g.wired_bytes > 0 {
                msg_void0(g.rs, self.sel_request);
                g.resident = true;
            } else if g.resident {
                msg_void0(g.rs, self.sel_end);
                g.resident = false;
            }
        }
        g.dirty = false;
    }

    fn detach_from_queue(&self, queue: &CommandQueue) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.rs.is_null() {
            return;
        }
        unsafe {
            let msg_void_id: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const c_void);
            let msg_void0: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const c_void);
            let _ = self.sel_queue_add_rs;
            msg_void_id(queue.as_ptr() as *mut c_void, self.sel_queue_rem_rs, g.rs);
            if g.resident {
                msg_void0(g.rs, self.sel_end);
                g.resident = false;
            }
            msg_void0(g.rs, self.sel_remove_all);
            msg_void0(g.rs, self.sel_commit);
            msg_void0(g.rs, self.sel_release);
        }
        g.rs = ptr::null_mut();
        g.wired_bytes = 0;
        g.dirty = false;
    }

    fn wired_bytes(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).wired_bytes
    }

    fn max_wired_bytes(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).max_wired_bytes
    }
}

impl Drop for MetalResidencySet {
    fn drop(&mut self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !g.rs.is_null() {
            unsafe {
                let msg_void0: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const c_void);
                if g.resident {
                    msg_void0(g.rs, self.sel_end);
                }
                msg_void0(g.rs, self.sel_remove_all);
                msg_void0(g.rs, self.sel_commit);
                msg_void0(g.rs, self.sel_release);
            }
            g.rs = ptr::null_mut();
        }
    }
}

struct WiredBufferGuard {
    rs: Arc<MetalResidencySet>,
    buf: Buffer,
    bytes: usize,
}

unsafe impl Send for WiredBufferGuard {}
unsafe impl Sync for WiredBufferGuard {}

impl Drop for WiredBufferGuard {
    fn drop(&mut self) {
        let mut g = self.rs.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !g.rs.is_null() {
            unsafe {
                let msg_void_id: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const c_void);
                msg_void_id(g.rs, self.rs.sel_remove, self.buf.as_ptr() as *mut c_void);
            }
            g.wired_bytes = g.wired_bytes.saturating_sub(self.bytes);
            g.dirty = true;
        }
    }
}

/// Compiled Apple Metal GPU compute device backing `ComputeDevice::Metal`.
pub struct MetalComputeDevice {
    device: Device,
    queue: CommandQueue,
    batch: Mutex<MetalCommandBatch>,
    residency_set: Option<Arc<MetalResidencySet>>,
    auto_wire: AtomicBool,
    device_ordinal: i32,
    device_name: String,
    dummy_buf: MetalBuffer,
    // Core & Exotic pipelines
    gemv_bf16_nt_pso: ComputePipelineState,
    sgemm_bf16_nt_m8_pso: ComputePipelineState,
    sgemm_bf16_nt_pso: ComputePipelineState,
    sgemm_bf16_nn_pso: ComputePipelineState,
    fwht_block_bf16_pso: ComputePipelineState,
    gemv_leech_bf16_pso: ComputePipelineState,
    sgemm_leech_bf16_pso: ComputePipelineState,
    // NN pipelines
    rms_norm_bf16_pso: ComputePipelineState,
    rms_norm_wf32_bf16_pso: ComputePipelineState,
    layer_norm_bf16_pso: ComputePipelineState,
    silu_bf16_pso: ComputePipelineState,
    gelu_bf16_pso: ComputePipelineState,
    quick_gelu_bf16_pso: ComputePipelineState,
    swiglu_bf16_pso: ComputePipelineState,
    sigmoid_gate_bf16_pso: ComputePipelineState,
    eadd_bf16_pso: ComputePipelineState,
    emul_bf16_pso: ComputePipelineState,
    eadd_scaled_bf16_pso: ComputePipelineState,
    add_bias_rows_bf16_pso: ComputePipelineState,
    bf16_to_f32_pso: ComputePipelineState,
    f32_to_bf16_pso: ComputePipelineState,
    slice_cols_bf16_pso: ComputePipelineState,
    embedding_lookup_bf16_pso: ComputePipelineState,
    rope_1d_bf16_pso: ComputePipelineState,
    permute_lh_to_hl_bf16_pso: ComputePipelineState,
    permute_hl_to_lh_bf16_pso: ComputePipelineState,
    kv_cache_append_bf16_pso: ComputePipelineState,
    flash_attention_gqa_bf16_pso: ComputePipelineState,
    softmax_rows_scaled_bf16_pso: ComputePipelineState,
    // DeepSeek-V4.1 pipelines (all 14)
    gemv_fp8_block_nt_bf16_pso: ComputePipelineState,
    gemm_fp8_block_nt_bf16_m8_pso: ComputePipelineState,
    gemm_fp8_block_nt_bf16_pso: ComputePipelineState,
    gemv_mxfp4_nt_bf16_pso: ComputePipelineState,
    gemm_mxfp4_nt_bf16_m8_pso: ComputePipelineState,
    gemm_mxfp4_nt_bf16_pso: ComputePipelineState,
    swiglu_clamped_bf16_pso: ComputePipelineState,
    mhc_sinkhorn_read_bf16_pso: ComputePipelineState,
    mhc_write_back_bf16_pso: ComputePipelineState,
    csa2_sparse_attention_bf16_pso: ComputePipelineState,
    mhc_scale_bias_bf16_to_f32_pso: ComputePipelineState,
    mhc_stream_ops_bf16_pso: ComputePipelineState,
    rope_1d_tail_bf16_pso: ComputePipelineState,
    swiglu_clamped_split_bf16_pso: ComputePipelineState,
    moe_gather_rows_bf16_pso: ComputePipelineState,
    moe_scatter_add_rows_bf16_pso: ComputePipelineState,
    gemv_fp8_block_grouped_nt_bf16_pso: ComputePipelineState,
    gemm_fp8_block_grouped_nt_bf16_pso: ComputePipelineState,
    csa2_kv_append_bf16_pso: ComputePipelineState,
    engram_gate_apply_bf16_pso: ComputePipelineState,
    gemv_mxfp4_gate_up_swiglu_nt_bf16_pso: ComputePipelineState,
    gemv_q2_ue8m0_nt_bf16_pso: ComputePipelineState,
    gemv_q2_ue8m0_gate_up_swiglu_nt_bf16_pso: ComputePipelineState,
    gemm_q2_ue8m0_nt_bf16_m8_pso: ComputePipelineState,
    gemm_q2_ue8m0_nt_bf16_pso: ComputePipelineState,
    gemv_t158_ue8m0_nt_bf16_pso: ComputePipelineState,
    gemv_t158_ue8m0_gate_up_swiglu_nt_bf16_pso: ComputePipelineState,
    gemm_t158_ue8m0_nt_bf16_m8_pso: ComputePipelineState,
    gemm_t158_ue8m0_nt_bf16_pso: ComputePipelineState,
}

impl Drop for MetalComputeDevice {
    fn drop(&mut self) {
        if let Ok(mut batch) = self.batch.lock() {
            batch.commit_async();
            if let Some(cmd) = batch.last_committed.take() {
                cmd.wait_until_completed();
            }
        }
        if let Some(ref rs) = self.residency_set {
            rs.detach_from_queue(&self.queue);
        }
    }
}

unsafe impl Send for MetalComputeDevice {}
unsafe impl Sync for MetalComputeDevice {}

impl std::fmt::Debug for MetalComputeDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalComputeDevice")
            .field("device_ordinal", &self.device_ordinal)
            .field("device_name", &self.device_name)
            .finish()
    }
}

fn compile_pso(
    device: &Device,
    library: &metal::Library,
    name: &str,
) -> Result<ComputePipelineState, GpuError> {
    let func = library
        .get_function(name, None)
        .map_err(|e| GpuError::SymbolNotFound(format!("Metal kernel `{name}`: {e}")))?;
    device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| GpuError::CompileError(format!("Metal PSO `{name}`: {e}")))
}

impl MetalComputeDevice {
    /// Open the Metal GPU at `device_ordinal` (0 = system default) and compile all MSL kernels.
    pub fn new(device_ordinal: i32) -> Result<Self, GpuError> {
        let devices = Device::all();
        let device = if device_ordinal <= 0 {
            Device::system_default()
                .or_else(|| devices.into_iter().next())
                .ok_or_else(|| GpuError::LibraryNotFound("No Metal GPU device available".into()))?
        } else {
            let idx = device_ordinal as usize;
            devices.into_iter().nth(idx).ok_or_else(|| {
                GpuError::InvalidArgument(format!(
                    "Metal device ordinal {device_ordinal} out of range"
                ))
            })?
        };

        let device_name = device.name().to_string();
        let queue = device.new_command_queue();
        let opts = CompileOptions::new();
        let library = device
            .new_library_with_source(METAL_KERNELS_MSL, &opts)
            .map_err(|e| GpuError::CompileError(format!("Metal MSL compile failed: {e}")))?;

        let dummy_raw = device.new_buffer(16, MTLResourceOptions::StorageModeShared);
        let dummy_buf = MetalBuffer {
            buf: dummy_raw,
            byte_offset: 0,
            len_bytes: 16,
            _owner: None,
        };

        // Reserve up to 88% of Apple Metal's `recommendedMaxWorkingSetSize` (`~45.6 GiB` on
        // 64 GiB M1 Max) for permanently wired `MTLResidencySet` allocations (zero VM compression!),
        // honoring explicit `KLEARU_METAL_MAX_WIRED_MB` env or runtime co-residency override first.
        let max_wired_bytes = std::env::var("KLEARU_METAL_MAX_WIRED_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .or_else(super::metal_max_wired_mb_override)
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or_else(|| {
                let wm = device.recommended_max_working_set_size() as usize;
                (wm.saturating_mul(88)) / 100
            });
        let residency_set = MetalResidencySet::new(&device, &queue, max_wired_bytes);

        Ok(Self {
            gemv_bf16_nt_pso: compile_pso(&device, &library, "gemv_bf16_nt")?,
            sgemm_bf16_nt_m8_pso: compile_pso(&device, &library, "sgemm_bf16_nt_m8")?,
            sgemm_bf16_nt_pso: compile_pso(&device, &library, "sgemm_bf16_nt")?,
            sgemm_bf16_nn_pso: compile_pso(&device, &library, "sgemm_bf16_nn")?,
            fwht_block_bf16_pso: compile_pso(&device, &library, "fwht_block_bf16")?,
            gemv_leech_bf16_pso: compile_pso(&device, &library, "gemv_leech_bf16")?,
            sgemm_leech_bf16_pso: compile_pso(&device, &library, "sgemm_leech_bf16")?,
            rms_norm_bf16_pso: compile_pso(&device, &library, "rms_norm_bf16")?,
            rms_norm_wf32_bf16_pso: compile_pso(&device, &library, "rms_norm_wf32_bf16")?,
            layer_norm_bf16_pso: compile_pso(&device, &library, "layer_norm_bf16")?,
            silu_bf16_pso: compile_pso(&device, &library, "silu_bf16")?,
            gelu_bf16_pso: compile_pso(&device, &library, "gelu_bf16")?,
            quick_gelu_bf16_pso: compile_pso(&device, &library, "quick_gelu_bf16")?,
            swiglu_bf16_pso: compile_pso(&device, &library, "swiglu_bf16")?,
            sigmoid_gate_bf16_pso: compile_pso(&device, &library, "sigmoid_gate_bf16")?,
            eadd_bf16_pso: compile_pso(&device, &library, "eadd_bf16")?,
            emul_bf16_pso: compile_pso(&device, &library, "emul_bf16")?,
            eadd_scaled_bf16_pso: compile_pso(&device, &library, "eadd_scaled_bf16")?,
            add_bias_rows_bf16_pso: compile_pso(&device, &library, "add_bias_rows_bf16")?,
            bf16_to_f32_pso: compile_pso(&device, &library, "bf16_to_f32_kernel")?,
            f32_to_bf16_pso: compile_pso(&device, &library, "f32_to_bf16_kernel")?,
            slice_cols_bf16_pso: compile_pso(&device, &library, "slice_cols_bf16")?,
            embedding_lookup_bf16_pso: compile_pso(&device, &library, "embedding_lookup_bf16")?,
            rope_1d_bf16_pso: compile_pso(&device, &library, "rope_1d_bf16")?,
            permute_lh_to_hl_bf16_pso: compile_pso(&device, &library, "permute_lh_to_hl_bf16")?,
            permute_hl_to_lh_bf16_pso: compile_pso(&device, &library, "permute_hl_to_lh_bf16")?,
            kv_cache_append_bf16_pso: compile_pso(&device, &library, "kv_cache_append_bf16")?,
            flash_attention_gqa_bf16_pso: compile_pso(
                &device,
                &library,
                "flash_attention_gqa_bf16",
            )?,
            softmax_rows_scaled_bf16_pso: compile_pso(
                &device,
                &library,
                "softmax_rows_scaled_bf16",
            )?,
            gemv_fp8_block_nt_bf16_pso: compile_pso(&device, &library, "gemv_fp8_block_nt_bf16")?,
            gemm_fp8_block_nt_bf16_m8_pso: compile_pso(
                &device,
                &library,
                "gemm_fp8_block_nt_bf16_m8",
            )?,
            gemm_fp8_block_nt_bf16_pso: compile_pso(&device, &library, "gemm_fp8_block_nt_bf16")?,
            gemv_mxfp4_nt_bf16_pso: compile_pso(&device, &library, "gemv_mxfp4_nt_bf16")?,
            gemm_mxfp4_nt_bf16_m8_pso: compile_pso(&device, &library, "gemm_mxfp4_nt_bf16_m8")?,
            gemm_mxfp4_nt_bf16_pso: compile_pso(&device, &library, "gemm_mxfp4_nt_bf16")?,
            swiglu_clamped_bf16_pso: compile_pso(&device, &library, "swiglu_clamped_bf16")?,
            mhc_sinkhorn_read_bf16_pso: compile_pso(&device, &library, "mhc_sinkhorn_read_bf16")?,
            mhc_write_back_bf16_pso: compile_pso(&device, &library, "mhc_write_back_bf16")?,
            csa2_sparse_attention_bf16_pso: compile_pso(
                &device,
                &library,
                "csa2_sparse_attention_bf16",
            )?,
            mhc_scale_bias_bf16_to_f32_pso: compile_pso(
                &device,
                &library,
                "mhc_scale_bias_bf16_to_f32",
            )?,
            mhc_stream_ops_bf16_pso: compile_pso(&device, &library, "mhc_stream_ops_bf16")?,
            rope_1d_tail_bf16_pso: compile_pso(&device, &library, "rope_1d_tail_bf16")?,
            swiglu_clamped_split_bf16_pso: compile_pso(
                &device,
                &library,
                "swiglu_clamped_split_bf16",
            )?,
            moe_gather_rows_bf16_pso: compile_pso(&device, &library, "moe_gather_rows_bf16")?,
            moe_scatter_add_rows_bf16_pso: compile_pso(
                &device,
                &library,
                "moe_scatter_add_rows_bf16",
            )?,
            gemv_fp8_block_grouped_nt_bf16_pso: compile_pso(
                &device,
                &library,
                "gemv_fp8_block_grouped_nt_bf16",
            )?,
            gemm_fp8_block_grouped_nt_bf16_pso: compile_pso(
                &device,
                &library,
                "gemm_fp8_block_grouped_nt_bf16",
            )?,
            csa2_kv_append_bf16_pso: compile_pso(&device, &library, "csa2_kv_append_bf16")?,
            engram_gate_apply_bf16_pso: compile_pso(&device, &library, "engram_gate_apply_bf16")?,
            gemv_mxfp4_gate_up_swiglu_nt_bf16_pso: compile_pso(
                &device,
                &library,
                "gemv_mxfp4_gate_up_swiglu_nt_bf16",
            )?,
            gemv_q2_ue8m0_nt_bf16_pso: compile_pso(&device, &library, "gemv_q2_ue8m0_nt_bf16")?,
            gemv_q2_ue8m0_gate_up_swiglu_nt_bf16_pso: compile_pso(
                &device,
                &library,
                "gemv_q2_ue8m0_gate_up_swiglu_nt_bf16",
            )?,
            gemm_q2_ue8m0_nt_bf16_m8_pso: compile_pso(
                &device,
                &library,
                "gemm_q2_ue8m0_nt_bf16_m8",
            )?,
            gemm_q2_ue8m0_nt_bf16_pso: compile_pso(&device, &library, "gemm_q2_ue8m0_nt_bf16")?,
            gemv_t158_ue8m0_nt_bf16_pso: compile_pso(&device, &library, "gemv_t158_ue8m0_nt_bf16")?,
            gemv_t158_ue8m0_gate_up_swiglu_nt_bf16_pso: compile_pso(
                &device,
                &library,
                "gemv_t158_ue8m0_gate_up_swiglu_nt_bf16",
            )?,
            gemm_t158_ue8m0_nt_bf16_m8_pso: compile_pso(
                &device,
                &library,
                "gemm_t158_ue8m0_nt_bf16_m8",
            )?,
            gemm_t158_ue8m0_nt_bf16_pso: compile_pso(
                &device,
                &library,
                "gemm_t158_ue8m0_nt_bf16",
            )?,
            device,
            queue,
            batch: Mutex::new(MetalCommandBatch::new()),
            residency_set,
            auto_wire: AtomicBool::new(false),
            device_ordinal,
            device_name,
            dummy_buf,
        })
    }

    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Apple Metal `recommendedMaxWorkingSetSize` in bytes (maximum GPU working set
    /// before macOS unified memory starts compressing/swapping wired pages).
    #[inline]
    pub fn recommended_max_working_set_size(&self) -> u64 {
        self.device.recommended_max_working_set_size()
    }

    /// Maximum single `MTLBuffer` allocation size in bytes.
    #[inline]
    pub fn max_buffer_length(&self) -> u64 {
        self.device.max_buffer_length()
    }

    /// Returns `true` when the Metal device shares unified memory with the CPU.
    #[inline]
    pub fn has_unified_memory(&self) -> bool {
        self.device.has_unified_memory()
    }

    /// Wrap an existing page-aligned host allocation (`ptr` aligned to 16 KiB on Apple Silicon,
    /// `len_bytes` rounded up to a multiple of page size) as a zero-copy `StorageModeShared`
    /// [`MetalBuffer`] backed by the caller's memory without `memcpy`.
    ///
    /// # Safety
    /// The memory region `[ptr, ptr + aligned_len)` MUST remain valid, mapped, and immutable
    /// (for read-only weight buffers) for the entire lifetime of the returned [`MetalBuffer`].
    pub unsafe fn wrap_page_aligned_no_copy(
        &self,
        ptr: *const u8,
        aligned_len: usize,
    ) -> Result<MetalBuffer, GpuError> {
        if ptr.is_null() || aligned_len == 0 {
            return Err(GpuError::InvalidArgument(
                "wrap_page_aligned_no_copy requires non-null ptr and len > 0".into(),
            ));
        }
        let buf = self.device.new_buffer_with_bytes_no_copy(
            ptr as *const c_void,
            aligned_len as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );
        // Check if Objective-C returned nil (e.g. unaligned pointer or rejected read-only mapping).
        if buf.length() == 0 {
            return Err(GpuError::InvalidArgument(
                "MTLDevice::newBufferWithBytesNoCopy returned nil".into(),
            ));
        }
        Ok(MetalBuffer {
            buf,
            byte_offset: 0,
            len_bytes: aligned_len,
            _owner: None,
        })
    }

    /// Wrap a page-aligned read-only mmap window (`aligned_ptr`, `aligned_len`) zero-copy via
    /// `MTLDevice::newBufferWithBytesNoCopy`, attaching `owner` (e.g. `Arc<SafeTensorsFile>`)
    /// so the mapping stays alive, and returning a slice view at `sub_offset..sub_offset+logical_len`.
    ///
    /// # Safety
    /// `[aligned_ptr, aligned_ptr + aligned_len)` must remain mapped and valid while `owner` is alive.
    pub unsafe fn wrap_page_aligned_no_copy_slice(
        &self,
        aligned_ptr: *const u8,
        aligned_len: usize,
        sub_offset: usize,
        logical_len: usize,
        owner: Arc<dyn Any + Send + Sync>,
    ) -> Result<MetalBuffer, GpuError> {
        if aligned_ptr.is_null()
            || aligned_len == 0
            || (sub_offset & 3) != 0
            || sub_offset.saturating_add(logical_len) > aligned_len
        {
            return Err(GpuError::InvalidArgument(format!(
                "invalid wrap_page_aligned_no_copy_slice(aligned_len={aligned_len}, sub_offset={sub_offset}, logical_len={logical_len})"
            )));
        }
        let buf = self.device.new_buffer_with_bytes_no_copy(
            aligned_ptr as *const c_void,
            aligned_len as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );
        if buf.length() == 0 {
            return Err(GpuError::InvalidArgument(
                "MTLDevice::newBufferWithBytesNoCopy returned nil".into(),
            ));
        }
        Ok(MetalBuffer {
            buf,
            byte_offset: sub_offset,
            len_bytes: logical_len,
            _owner: Some(owner),
        })
    }

    /// Wrap one page-aligned read-only mmap window into multiple zero-copy sub-buffer views
    /// sharing a SINGLE `MTLBuffer` (zero `memcpy`, minimal Metal page-table entries!).
    ///
    /// # Safety
    /// `[aligned_ptr, aligned_ptr + aligned_len)` must remain mapped and valid while `owner` is alive.
    pub unsafe fn wrap_page_aligned_no_copy_multi(
        &self,
        aligned_ptr: *const u8,
        aligned_len: usize,
        slices: &[(usize, usize)],
        owner: Arc<dyn Any + Send + Sync>,
    ) -> Result<Vec<MetalBuffer>, GpuError> {
        if aligned_ptr.is_null() || aligned_len == 0 {
            return Err(GpuError::InvalidArgument(
                "wrap_page_aligned_no_copy_multi requires non-null ptr and len > 0".into(),
            ));
        }
        for &(sub_offset, logical_len) in slices {
            if (sub_offset & 3) != 0 || sub_offset.saturating_add(logical_len) > aligned_len {
                return Err(GpuError::InvalidArgument(format!(
                    "invalid no-copy sub-slice (off={sub_offset}, len={logical_len}, aligned_len={aligned_len})"
                )));
            }
        }
        let base_buf = self.device.new_buffer_with_bytes_no_copy(
            aligned_ptr as *const c_void,
            aligned_len as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );
        if base_buf.length() == 0 {
            return Err(GpuError::InvalidArgument(
                "MTLDevice::newBufferWithBytesNoCopy returned nil".into(),
            ));
        }
        let mut out = Vec::with_capacity(slices.len());
        for &(sub_offset, logical_len) in slices {
            out.push(MetalBuffer {
                buf: base_buf.clone(),
                byte_offset: sub_offset,
                len_bytes: logical_len,
                _owner: Some(Arc::clone(&owner)),
            });
        }
        Ok(out)
    }

    /// Flush any open command buffer asynchronously to start GPU execution immediately
    /// without blocking the CPU (useful to overlap `shared_expert` GPU work with parallel NVMe reads).
    #[inline]
    pub fn flush_async(&self) {
        let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        batch.commit_async();
    }

    /// Synchronize ONLY if any buffer in `bufs` (by base `MTLBuffer` GPU address) is currently
    /// referenced by an open or in-flight Metal command buffer.
    pub fn ensure_buffers_idle(&self, bufs: &[&MetalBuffer]) -> Result<(), GpuError> {
        if bufs.is_empty() {
            return Ok(());
        }
        let needs_sync = {
            let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
            batch.reclaim_completed();
            bufs.iter().any(|b| {
                let base = b.buf.gpu_address();
                let addr = b.ptr();
                batch.current_bufs.contains(&base)
                    || batch.inflight_bufs.contains(&base)
                    || batch.current_bufs.contains(&addr)
                    || batch.inflight_bufs.contains(&addr)
            })
        };
        if needs_sync {
            self.synchronize()?;
        }
        Ok(())
    }

    /// Commit any batched compute/blit commands and wait once for FIFO completion.
    /// Zero-cost no-op when no GPU work has been enqueued since the last sync.
    #[inline]
    pub fn synchronize(&self) -> Result<(), GpuError> {
        let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        batch.commit_async();
        if let Some(cmd) = batch.last_committed.take() {
            cmd.wait_until_completed();
        }
        batch.inflight_bufs.clear();
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Memory Allocation & Host <-> Device Transfers
    // ------------------------------------------------------------------------

    /// Returns `true` when Apple Metal 3.2+ `MTLResidencySet` wired memory is active.
    #[inline]
    pub fn supports_wired_residency(&self) -> bool {
        self.residency_set.is_some()
    }

    /// Current bytes wired inside the device's `MTLResidencySet`.
    #[inline]
    pub fn wired_memory_bytes(&self) -> usize {
        self.residency_set
            .as_ref()
            .map_or(0, |rs| rs.wired_bytes())
    }

    /// Maximum wired memory cap configured for the device's `MTLResidencySet`.
    #[inline]
    pub fn max_wired_memory_bytes(&self) -> usize {
        self.residency_set
            .as_ref()
            .map_or(0, |rs| rs.max_wired_bytes())
    }

    /// Toggle automatic wiring of subsequent `alloc()` / `upload_bytes()` calls into the
    /// `MTLResidencySet` (used around model weight & KV cache upload, then finalized once via
    /// [`Self::commit_wired_residency`]).
    #[inline]
    pub fn set_auto_wire(&self, enabled: bool) {
        self.auto_wire.store(enabled, Ordering::SeqCst);
    }

    /// Commit any pending `MTLResidencySet` additions/removals and request physical residency.
    #[inline]
    pub fn commit_wired_residency(&self) {
        if let Some(ref rs) = self.residency_set {
            rs.commit();
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<MetalBuffer, GpuError> {
        let alloc_len = bytes.max(4) as u64;
        let buf = self
            .device
            .new_buffer(alloc_len, MTLResourceOptions::StorageModeShared);
        let owner: Option<Arc<dyn Any + Send + Sync>> = if self.auto_wire.load(Ordering::Relaxed) {
            self.residency_set
                .as_ref()
                .and_then(|rs| rs.try_add(&buf, alloc_len as usize))
                .map(|g| g as Arc<dyn Any + Send + Sync>)
        } else {
            None
        };
        Ok(MetalBuffer {
            buf,
            byte_offset: 0,
            len_bytes: bytes,
            _owner: owner,
        })
    }

    /// Allocate a permanently wired `StorageModeShared` Metal buffer inside the device's
    /// `MTLResidencySet` (falling back cleanly to standard `StorageModeShared` if wired capacity
    /// is full or macOS < 15). Caller should batch [`Self::commit_wired_residency`] after allocating
    /// a group of slabs.
    pub fn alloc_wired(&self, bytes: usize) -> Result<MetalBuffer, GpuError> {
        let alloc_len = bytes.max(4) as u64;
        let buf = self
            .device
            .new_buffer(alloc_len, MTLResourceOptions::StorageModeShared);
        let owner: Option<Arc<dyn Any + Send + Sync>> = self
            .residency_set
            .as_ref()
            .and_then(|rs| rs.try_add(&buf, alloc_len as usize))
            .map(|g| g as Arc<dyn Any + Send + Sync>);
        Ok(MetalBuffer {
            buf,
            byte_offset: 0,
            len_bytes: bytes,
            _owner: owner,
        })
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<MetalBuffer, GpuError> {
        let buf = self.alloc(data.len())?;
        if !data.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), buf.contents_ptr(), data.len());
            }
        }
        Ok(buf)
    }

    /// Overwrite the first `data.len()` bytes of a pre-allocated [`MetalBuffer`] in place
    /// without calling `MTLDevice::newBuffer`.
    ///
    /// Automatically calls [`Self::synchronize`] ONLY when `dst` is still referenced by a
    /// pending or in-flight Metal command buffer, allowing zero-sync writes into idle ring
    /// buffer slots during transient expert streaming.
    pub fn write_bytes(&self, dst: &MetalBuffer, data: &[u8]) -> Result<(), GpuError> {
        if data.len() > dst.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "Metal write_bytes {} > buffer len {}",
                data.len(),
                dst.len_bytes
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        let addr = dst.ptr();
        let needs_sync = {
            let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
            batch.reclaim_completed();
            batch.current_bufs.contains(&addr) || batch.inflight_bufs.contains(&addr)
        };
        if needs_sync {
            self.synchronize()?;
        }
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), dst.contents_ptr(), data.len());
        }
        Ok(())
    }

    pub fn upload_f32_as_bf16(&self, data: &[f32]) -> Result<MetalBuffer, GpuError> {
        let bf = f32_slice_to_bf16_u16(data);
        let bytes = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
        self.upload_bytes(bytes)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<MetalBuffer, GpuError> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.upload_bytes(bytes)
    }

    pub fn upload_u32(&self, data: &[u32]) -> Result<MetalBuffer, GpuError> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.upload_bytes(bytes)
    }

    pub fn upload_i8(&self, data: &[i8]) -> Result<MetalBuffer, GpuError> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
        self.upload_bytes(bytes)
    }

    pub fn download_bytes(&self, buf: &MetalBuffer, bytes: usize) -> Result<Vec<u8>, GpuError> {
        if bytes > buf.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "Metal download_bytes {bytes} > buffer len {}",
                buf.len_bytes
            )));
        }
        self.synchronize()?;
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(buf.contents_ptr(), out.as_mut_ptr(), bytes);
            }
        }
        Ok(out)
    }

    pub fn download_bf16_as_f32(
        &self,
        buf: &MetalBuffer,
        count: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let bytes = self.download_bytes(buf, count * 2)?;
        let mut u16s = vec![0u16; count];
        for (i, ch) in bytes.chunks_exact(2).enumerate() {
            u16s[i] = u16::from_le_bytes([ch[0], ch[1]]);
        }
        Ok(bf16_u16_to_f32_vec(&u16s))
    }

    pub fn download_f32(&self, buf: &MetalBuffer, count: usize) -> Result<Vec<f32>, GpuError> {
        let bytes = self.download_bytes(buf, count * 4)?;
        let mut out = vec![0.0f32; count];
        for (i, ch) in bytes.chunks_exact(4).enumerate() {
            out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        Ok(out)
    }

    pub fn download_i16(&self, buf: &MetalBuffer, count: usize) -> Result<Vec<i16>, GpuError> {
        let bytes = self.download_bytes(buf, count * 2)?;
        let mut out = vec![0i16; count];
        for (i, ch) in bytes.chunks_exact(2).enumerate() {
            out[i] = i16::from_le_bytes([ch[0], ch[1]]);
        }
        Ok(out)
    }

    pub fn memset_zero(&self, buf: &MetalBuffer, bytes: usize) -> Result<(), GpuError> {
        if bytes > buf.len_bytes {
            return Err(GpuError::InvalidArgument(format!(
                "Metal memset_zero {bytes} > buffer len {}",
                buf.len_bytes
            )));
        }
        if bytes > 0 {
            let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
            batch.end_compute_enc();
            batch.ensure_cmd(&self.queue);
            let blit = batch.cmd.as_ref().unwrap().new_blit_command_encoder();
            blit.fill_buffer(buf.raw(), NSRange::new(buf.byte_offset as u64, bytes as u64), 0);
            blit.end_encoding();
            batch.record_buf(buf.ptr());
            batch.ops += 1;
            if batch.ops >= METAL_BATCH_MAX_OPS {
                batch.commit_async();
            }
        }
        Ok(())
    }

    pub fn copy_d2d(
        &self,
        dst: &MetalBuffer,
        dst_byte_off: usize,
        src: &MetalBuffer,
        src_byte_off: usize,
        bytes: usize,
    ) -> Result<(), GpuError> {
        if dst_byte_off + bytes > dst.len_bytes || src_byte_off + bytes > src.len_bytes {
            return Err(GpuError::InvalidArgument("Metal copy_d2d out of bounds".into()));
        }
        if bytes == 0 {
            return Ok(());
        }
        let abs_src = src.byte_offset + src_byte_off;
        let abs_dst = dst.byte_offset + dst_byte_off;
        let same_buf = dst.buf.gpu_address() == src.buf.gpu_address();
        let overlaps = same_buf && abs_dst < abs_src + bytes && abs_src < abs_dst + bytes;
        if overlaps {
            self.synchronize()?;
            unsafe {
                let s = src.contents_ptr().add(src_byte_off) as *const u8;
                let d = dst.contents_ptr().add(dst_byte_off);
                ptr::copy(s, d, bytes);
            }
            return Ok(());
        }
        let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        batch.end_compute_enc();
        batch.ensure_cmd(&self.queue);
        let blit = batch.cmd.as_ref().unwrap().new_blit_command_encoder();
        blit.copy_from_buffer(
            src.raw(),
            abs_src as u64,
            dst.raw(),
            abs_dst as u64,
            bytes as u64,
        );
        blit.end_encoding();
        batch.record_buf(src.ptr());
        batch.record_buf(dst.ptr());
        batch.ops += 1;
        if batch.ops >= METAL_BATCH_MAX_OPS {
            batch.commit_async();
        }
        Ok(())
    }

    pub fn clone_buffer(&self, src: &MetalBuffer) -> Result<MetalBuffer, GpuError> {
        let dst = self.alloc(src.len_bytes)?;
        self.copy_d2d(&dst, 0, src, 0, src.len_bytes)?;
        Ok(dst)
    }

    // ------------------------------------------------------------------------
    // Internal Zero-Sync Pipelined Compute Dispatch Helper
    // ------------------------------------------------------------------------

    fn dispatch<T: Copy>(
        &self,
        pso: &ComputePipelineState,
        buffers: &[&MetalBuffer],
        params: &T,
        grid_tgs: (u64, u64, u64),
        threads_per_tg: (u64, u64, u64),
    ) -> Result<(), GpuError> {
        if grid_tgs.0 == 0 || grid_tgs.1 == 0 || grid_tgs.2 == 0 {
            return Ok(());
        }
        let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        batch.ensure_cmd(&self.queue);
        if batch.compute_enc.is_none() {
            let enc = batch
                .cmd
                .as_ref()
                .unwrap()
                .new_compute_command_encoder()
                .to_owned();
            batch.compute_enc = Some(enc);
        }
        let enc = batch.compute_enc.as_ref().unwrap();
        enc.set_compute_pipeline_state(pso);
        for (idx, b) in buffers.iter().enumerate() {
            enc.set_buffer(idx as u64, Some(b.raw()), b.byte_offset as u64);
        }
        enc.set_bytes(
            buffers.len() as u64,
            std::mem::size_of::<T>() as u64,
            params as *const T as *const c_void,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(grid_tgs.0, grid_tgs.1, grid_tgs.2),
            MTLSize::new(threads_per_tg.0, threads_per_tg.1, threads_per_tg.2),
        );
        for b in buffers {
            batch.record_buf(b.buf.gpu_address());
            batch.record_buf(b.ptr());
        }
        batch.ops += 1;
        if batch.ops >= METAL_BATCH_MAX_OPS {
            batch.commit_async();
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Core BF16 / Exotic / Leech Kernels
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_bf16_nt(
        &self,
        a: &MetalBuffer,
        b: &MetalBuffer,
        c: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&MetalBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let p = GemmParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            has_bias: u32::from(bias.is_some()),
            add_c: u32::from(add_c),
        };
        let bias_b = bias.unwrap_or(&self.dummy_buf);
        if m == 1 || (m <= 32 && n < 256) {
            let gx = n.div_ceil(8) as u64;
            self.dispatch(
                &self.gemv_bf16_nt_pso,
                &[a, b, c, bias_b],
                &p,
                (gx, m as u64, 1),
                (256, 1, 1),
            )
        } else if m <= 8 {
            let gx = n.div_ceil(64) as u64;
            self.dispatch(&self.sgemm_bf16_nt_m8_pso, &[a, b, c, bias_b], &p, (gx, 1, 1), (128, 1, 1))
        } else {
            let gx = n.div_ceil(32) as u64;
            let gy = m.div_ceil(32) as u64;
            self.dispatch(&self.sgemm_bf16_nt_pso, &[a, b, c, bias_b], &p, (gx, gy, 1), (128, 1, 1))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_bf16_nn(
        &self,
        a: &MetalBuffer,
        b: &MetalBuffer,
        c: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&MetalBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let p = GemmParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            has_bias: u32::from(bias.is_some()),
            add_c: u32::from(add_c),
        };
        let gx = n.div_ceil(16) as u64;
        let gy = m.div_ceil(16) as u64;
        self.dispatch(
            &self.sgemm_bf16_nn_pso,
            &[a, b, c, bias.unwrap_or(&self.dummy_buf)],
            &p,
            (gx, gy, 1),
            (16, 16, 1),
        )
    }

    pub fn fwht_block_bf16(
        &self,
        input: &MetalBuffer,
        m: usize,
        k: usize,
        block_size: usize,
    ) -> Result<MetalBuffer, GpuError> {
        if block_size <= 1 {
            return self.clone_buffer(input);
        }
        if !block_size.is_power_of_two() || block_size > 512 || !k.is_multiple_of(block_size) {
            return Err(GpuError::InvalidArgument(format!(
                "Metal fwht_block_bf16 invalid block_size={block_size} for k={k}"
            )));
        }
        let out = self.alloc(m * k * 2)?;
        let dims = [
            checked_u32(m, "m")?,
            checked_u32(k, "k")?,
            checked_u32(block_size, "block_size")?,
            0u32,
        ];
        self.dispatch(
            &self.fwht_block_bf16_pso,
            &[input, &out],
            &dims,
            ((k / block_size) as u64, m as u64, 1),
            (block_size as u64, 1, 1),
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_leech_bf16(
        &self,
        a: &MetalBuffer,
        b_codes: &MetalBuffer,
        b_scales: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        bias: Option<&MetalBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let p = LeechGemmParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            is_2_5: u32::from(matches!(bits, LeechBits::Bit2_5)),
            has_bias: u32::from(bias.is_some()),
            add_c: u32::from(add_c),
        };
        let bias_b = bias.unwrap_or(&self.dummy_buf);
        if m <= 4 {
            let gx = n.div_ceil(8) as u64;
            self.dispatch(
                &self.gemv_leech_bf16_pso,
                &[a, b_codes, b_scales, out, bias_b],
                &p,
                (gx, m as u64, 1),
                (256, 1, 1),
            )
        } else {
            let gx = n.div_ceil(16) as u64;
            let gy = m.div_ceil(16) as u64;
            self.dispatch(
                &self.sgemm_leech_bf16_pso,
                &[a, b_codes, b_scales, out, bias_b],
                &p,
                (gx, gy, 1),
                (16, 16, 1),
            )
        }
    }

    pub fn compact_wy_apply_inverse_bf16(
        &self,
        a: &MetalBuffer,
        y: &MetalBuffer,
        t: &MetalBuffer,
        m: usize,
        d: usize,
        k: usize,
    ) -> Result<MetalBuffer, GpuError> {
        if k == 0 {
            return self.clone_buffer(a);
        }
        // X Q = X - ((X Y) T) Y^T where X:[m, d], Y:[d, k], T:[k, k]
        let xy = self.alloc(m * k * 2)?;
        self.sgemm_bf16_nn(a, y, &xy, m, k, d, None, false)?;
        let xyt = self.alloc(m * k * 2)?;
        self.sgemm_bf16_nn(&xy, t, &xyt, m, k, k, None, false)?;
        let corr = self.alloc(m * d * 2)?;
        self.sgemm_bf16_nt(&xyt, y, &corr, m, d, k, None, false)?;
        let out = self.clone_buffer(a)?;
        self.eadd_scaled_bf16(&out, &corr, -1.0, m * d)?;
        Ok(out)
    }

    pub fn compact_wy_apply_bf16(
        &self,
        a: &MetalBuffer,
        y: &MetalBuffer,
        t: &MetalBuffer,
        m: usize,
        d: usize,
        k: usize,
    ) -> Result<MetalBuffer, GpuError> {
        if k == 0 {
            return self.clone_buffer(a);
        }
        // X Q^T = X - ((X Y) T^T) Y^T
        let xy = self.alloc(m * k * 2)?;
        self.sgemm_bf16_nn(a, y, &xy, m, k, d, None, false)?;
        let xyt = self.alloc(m * k * 2)?;
        self.sgemm_bf16_nt(&xy, t, &xyt, m, k, k, None, false)?;
        let corr = self.alloc(m * d * 2)?;
        self.sgemm_bf16_nt(&xyt, y, &corr, m, d, k, None, false)?;
        let out = self.clone_buffer(a)?;
        self.eadd_scaled_bf16(&out, &corr, -1.0, m * d)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_leech_bf16(
        &self,
        a: &MetalBuffer,
        b_codes: &MetalBuffer,
        b_scales: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        bits: LeechBits,
        fwht_block: usize,
        wy: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        svd_uv: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        bias: Option<&MetalBuffer>,
        add_c: bool,
    ) -> Result<(), GpuError> {
        let mut owned: Option<MetalBuffer> = None;
        if fwht_block > 1 {
            owned = Some(self.fwht_block_bf16(a, m, k, fwht_block)?);
        }
        if let Some((y, t, wk)) = wy {
            let cur = owned.as_ref().unwrap_or(a);
            owned = Some(self.compact_wy_apply_inverse_bf16(cur, y, t, m, k, wk)?);
        }
        let x_ref = owned.as_ref().unwrap_or(a);
        self.gemv_leech_bf16(x_ref, b_codes, b_scales, out, m, n, k, bits, bias, add_c)?;
        if let Some((u, v, r)) = svd_uv {
            if r > 0 {
                let xv = self.alloc(m * r * 2)?;
                self.sgemm_bf16_nt(a, v, &xv, m, r, k, None, false)?;
                self.sgemm_bf16_nt(&xv, u, out, m, n, r, None, true)?;
            }
        }
        Ok(())
    }

    pub fn tropical_attention_candidates_bf16(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        top_k: usize,
    ) -> Result<Vec<Vec<usize>>, GpuError> {
        let q_host = self.download_bf16_as_f32(q, seq_q * head_dim)?;
        let k_host = self.download_bf16_as_f32(k, seq_k * head_dim)?;
        let mut s_pos = vec![f32::NEG_INFINITY; seq_q * seq_k];
        let mut s_neg = vec![f32::NEG_INFINITY; seq_q * seq_k];
        for i in 0..seq_q {
            let qv = &q_host[i * head_dim..(i + 1) * head_dim];
            for j in 0..seq_k {
                let kv = &k_host[j * head_dim..(j + 1) * head_dim];
                let mut bp = f32::NEG_INFINITY;
                let mut bn = f32::NEG_INFINITY;
                for (&qa, &ka) in qv.iter().zip(kv.iter()) {
                    let qp = if qa > 0.0 { qa.ln() } else { f32::NEG_INFINITY };
                    let qn = if qa < 0.0 { (-qa).ln() } else { f32::NEG_INFINITY };
                    let kp = if ka > 0.0 { ka.ln() } else { f32::NEG_INFINITY };
                    let kn = if ka < 0.0 { (-ka).ln() } else { f32::NEG_INFINITY };
                    bp = bp.max(qp + kp).max(qn + kn);
                    bn = bn.max(qp + kn).max(qn + kp);
                }
                s_pos[i * seq_k + j] = bp;
                s_neg[i * seq_k + j] = bn;
            }
        }
        Ok(tropical_select_candidates_from_scores(&s_pos, &s_neg, seq_q, seq_k, top_k))
    }

    // ------------------------------------------------------------------------
    // Core NN Operations
    // ------------------------------------------------------------------------

    pub fn rms_norm_bf16(
        &self,
        x: &MetalBuffer,
        weight: Option<&MetalBuffer>,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let p = NormParams {
            rows: checked_u32(rows, "rows")?,
            dim: checked_u32(dim, "dim")?,
            eps,
            flags: u32::from(weight.is_some()),
        };
        let tpg = dim.next_power_of_two().clamp(32, 256) as u64;
        self.dispatch(
            &self.rms_norm_bf16_pso,
            &[x, weight.unwrap_or(&self.dummy_buf), out],
            &p,
            (rows as u64, 1, 1),
            (tpg, 1, 1),
        )
    }

    pub fn rms_norm_wf32_bf16(
        &self,
        x: &MetalBuffer,
        weight_f32: Option<&MetalBuffer>,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let p = NormParams {
            rows: checked_u32(rows, "rows")?,
            dim: checked_u32(dim, "dim")?,
            eps,
            flags: u32::from(weight_f32.is_some()),
        };
        let tpg = dim.next_power_of_two().clamp(32, 256) as u64;
        self.dispatch(
            &self.rms_norm_wf32_bf16_pso,
            &[x, weight_f32.unwrap_or(&self.dummy_buf), out],
            &p,
            (rows as u64, 1, 1),
            (tpg, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_bf16(
        &self,
        x: &MetalBuffer,
        weight: Option<&MetalBuffer>,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let flags = u32::from(weight.is_some()) | (u32::from(bias.is_some()) << 1);
        let p = NormParams {
            rows: checked_u32(rows, "rows")?,
            dim: checked_u32(dim, "dim")?,
            eps,
            flags,
        };
        let tpg = dim.next_power_of_two().clamp(32, 256) as u64;
        self.dispatch(
            &self.layer_norm_bf16_pso,
            &[
                x,
                weight.unwrap_or(&self.dummy_buf),
                bias.unwrap_or(&self.dummy_buf),
                out,
            ],
            &p,
            (rows as u64, 1, 1),
            (tpg, 1, 1),
        )
    }

    pub fn silu_bf16(&self, x: &MetalBuffer, total: usize) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.silu_bf16_pso, &[x], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn gelu_bf16(&self, x: &MetalBuffer, total: usize) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.gelu_bf16_pso, &[x], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn quick_gelu_bf16(&self, x: &MetalBuffer, total: usize) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.quick_gelu_bf16_pso, &[x], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn swiglu_bf16(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.swiglu_bf16_pso, &[gate, up, out], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn sigmoid_gate_bf16(
        &self,
        x: &MetalBuffer,
        gate: &MetalBuffer,
        out: &MetalBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.sigmoid_gate_bf16_pso, &[x, gate, out], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn eadd_bf16(
        &self,
        dst: &MetalBuffer,
        src: &MetalBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.eadd_bf16_pso, &[dst, src], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn emul_bf16(
        &self,
        a: &MetalBuffer,
        b: &MetalBuffer,
        out: &MetalBuffer,
        total: usize,
    ) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.emul_bf16_pso, &[a, b, out], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn eadd_scaled_bf16(
        &self,
        y: &MetalBuffer,
        x: &MetalBuffer,
        alpha: f32,
        total: usize,
    ) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: alpha };
        self.dispatch(&self.eadd_scaled_bf16_pso, &[y, x], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn add_bias_rows_bf16(
        &self,
        x: &MetalBuffer,
        bias: &MetalBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), GpuError> {
        let dims = [checked_u32(rows, "rows")?, checked_u32(cols, "cols")?];
        let total = rows * cols;
        self.dispatch(&self.add_bias_rows_bf16_pso, &[x, bias], &dims, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn bf16_to_f32(&self, src: &MetalBuffer, dst: &MetalBuffer, total: usize) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.bf16_to_f32_pso, &[src, dst], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn f32_to_bf16(&self, src: &MetalBuffer, dst: &MetalBuffer, total: usize) -> Result<(), GpuError> {
        let p = ElemParams { total: checked_u32(total, "total")?, scalar: 0.0 };
        self.dispatch(&self.f32_to_bf16_pso, &[src, dst], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn slice_cols_bf16(
        &self,
        src: &MetalBuffer,
        rows: usize,
        src_cols: usize,
        col_off: usize,
        dst_cols: usize,
    ) -> Result<MetalBuffer, GpuError> {
        let dst = self.alloc(rows * dst_cols * 2)?;
        let p = SliceParams {
            rows: checked_u32(rows, "rows")?,
            src_cols: checked_u32(src_cols, "src_cols")?,
            dst_cols: checked_u32(dst_cols, "dst_cols")?,
            col_off: checked_u32(col_off, "col_off")?,
        };
        let total = rows * dst_cols;
        self.dispatch(&self.slice_cols_bf16_pso, &[src, &dst], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))?;
        Ok(dst)
    }

    pub fn embedding_lookup_bf16(
        &self,
        table: &MetalBuffer,
        token_ids: &MetalBuffer,
        out: &MetalBuffer,
        seq: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        let dims = [checked_u32(seq, "seq")?, checked_u32(dim, "dim")?];
        let total = seq * dim;
        self.dispatch(&self.embedding_lookup_bf16_pso, &[table, token_ids, out], &dims, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_bf16(
        &self,
        x: &MetalBuffer,
        cos_tab: &MetalBuffer,
        sin_tab: &MetalBuffer,
        seq: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        interleaved: u32,
    ) -> Result<(), GpuError> {
        let hd2 = head_dim / 2;
        if seq == 0 || n_heads == 0 || hd2 == 0 {
            return Ok(());
        }
        let p = Rope1dParams {
            seq: checked_u32(seq, "seq")?,
            n_heads: checked_u32(n_heads, "n_heads")?,
            head_dim: checked_u32(head_dim, "head_dim")?,
            pos_offset: checked_u32(pos_offset, "pos_offset")?,
            interleaved,
        };
        let total_pairs = seq * n_heads * hd2;
        self.dispatch(
            &self.rope_1d_bf16_pso,
            &[x, cos_tab, sin_tab],
            &p,
            (total_pairs.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    pub fn permute_lh_to_hl_bf16(
        &self,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        seq: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let p = PermuteParams {
            seq: checked_u32(seq, "seq")?,
            num_heads: checked_u32(num_heads, "num_heads")?,
            head_dim: checked_u32(head_dim, "head_dim")?,
        };
        let total = seq * num_heads * head_dim;
        self.dispatch(&self.permute_lh_to_hl_bf16_pso, &[src, dst], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    pub fn permute_hl_to_lh_bf16(
        &self,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        seq: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let p = PermuteParams {
            seq: checked_u32(seq, "seq")?,
            num_heads: checked_u32(num_heads, "num_heads")?,
            head_dim: checked_u32(head_dim, "head_dim")?,
        };
        let total = seq * num_heads * head_dim;
        self.dispatch(&self.permute_hl_to_lh_bf16_pso, &[src, dst], &p, (total.div_ceil(256) as u64, 1, 1), (256, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_bf16(
        &self,
        src_hl: &MetalBuffer,
        cache_hl: &MetalBuffer,
        n_kv_heads: usize,
        src_len: usize,
        cache_max_seq: usize,
        cache_offset: usize,
        head_dim: usize,
    ) -> Result<(), GpuError> {
        let p = KvAppendParams {
            n_kv_heads: checked_u32(n_kv_heads, "n_kv_heads")?,
            src_len: checked_u32(src_len, "src_len")?,
            cache_max_seq: checked_u32(cache_max_seq, "cache_max_seq")?,
            cache_offset: checked_u32(cache_offset, "cache_offset")?,
            head_dim: checked_u32(head_dim, "head_dim")?,
        };
        let total = n_kv_heads * src_len * head_dim;
        self.dispatch(
            &self.kv_cache_append_bf16_pso,
            &[src_hl, cache_hl],
            &p,
            (total.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa_bf16(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        out: &MetalBuffer,
        l_q: usize,
        l_kv: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        mask_mode: u32,
        causal_offset: usize,
    ) -> Result<(), GpuError> {
        if l_q == 0 || n_heads == 0 {
            return Ok(());
        }
        let p = FlashAttnParams {
            l_q: checked_u32(l_q, "l_q")?,
            l_kv: checked_u32(l_kv, "l_kv")?,
            n_heads: checked_u32(n_heads, "n_heads")?,
            n_kv_heads: checked_u32(n_kv_heads, "n_kv_heads")?,
            head_dim: checked_u32(head_dim, "head_dim")?,
            mask_mode,
            causal_offset: checked_u32(causal_offset, "causal_offset")?,
            scale,
        };
        let tpg = head_dim.next_power_of_two().clamp(32, 256) as u64;
        self.dispatch(
            &self.flash_attention_gqa_bf16_pso,
            &[q, k, v, out],
            &p,
            (n_heads as u64, l_q as u64, 1),
            (tpg, 1, 1),
        )
    }

    pub fn softmax_rows_scaled_bf16(
        &self,
        x: &MetalBuffer,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let p = NormParams {
            rows: checked_u32(rows, "rows")?,
            dim: checked_u32(cols, "cols")?,
            eps: scale,
            flags: 0,
        };
        let tpg = cols.next_power_of_two().clamp(32, 256) as u64;
        self.dispatch(&self.softmax_rows_scaled_bf16_pso, &[x], &p, (rows as u64, 1, 1), (tpg, 1, 1))
    }

    // ------------------------------------------------------------------------
    // DeepSeek-V4.1-Flash Metal Kernels (All 8 Ops)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_block_bf16(
        &self,
        a: &MetalBuffer,
        w_fp8: &MetalBuffer,
        scales: &MetalBuffer,
        out: &MetalBuffer,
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
        let p = Fp8GemmParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            block_r: checked_u32(block_r.max(1), "block_r")?,
            block_c: checked_u32(block_c.max(1), "block_c")?,
            scale_is_ue8m0: u32::from(scale_is_ue8m0),
            add_c: u32::from(add_c),
        };
        if m == 1 {
            let gx = n.div_ceil(16) as u64;
            self.dispatch(
                &self.gemv_fp8_block_nt_bf16_pso,
                &[a, w_fp8, scales, out],
                &p,
                (gx, 1, 1),
                (256, 1, 1),
            )
        } else if m <= 8 {
            let gx = n.div_ceil(32) as u64;
            self.dispatch(
                &self.gemm_fp8_block_nt_bf16_m8_pso,
                &[a, w_fp8, scales, out],
                &p,
                (gx, 1, 1),
                (128, 1, 1),
            )
        } else {
            let gx = n.div_ceil(32) as u64;
            let gy = m.div_ceil(32) as u64;
            self.dispatch(
                &self.gemm_fp8_block_nt_bf16_pso,
                &[a, w_fp8, scales, out],
                &p,
                (gx, gy, 1),
                (128, 1, 1),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp4_bf16(
        &self,
        a: &MetalBuffer,
        w_packed: &MetalBuffer,
        scales_ue8m0: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
    ) -> Result<(), GpuError> {
        self.linear_mxfp4_bf16_scaled(a, w_packed, scales_ue8m0, out, m, n, k, add_c, 1.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp4_bf16_scaled(
        &self,
        a: &MetalBuffer,
        w_packed: &MetalBuffer,
        scales_ue8m0: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
        out_scale: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let p = MxFp4GemmParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            add_c: u32::from(add_c),
            out_scale,
        };
        if m == 1 {
            let gx = n.div_ceil(16) as u64;
            self.dispatch(
                &self.gemv_mxfp4_nt_bf16_pso,
                &[a, w_packed, scales_ue8m0, out],
                &p,
                (gx, 1, 1),
                (256, 1, 1),
            )
        } else if m <= 8 {
            let gx = n.div_ceil(8) as u64;
            let gy = m.div_ceil(4) as u64;
            self.dispatch(
                &self.gemm_mxfp4_nt_bf16_m8_pso,
                &[a, w_packed, scales_ue8m0, out],
                &p,
                (gx, gy, 1),
                (256, 1, 1),
            )
        } else {
            let gx = n.div_ceil(32) as u64;
            let gy = m.div_ceil(32) as u64;
            self.dispatch(
                &self.gemm_mxfp4_nt_bf16_pso,
                &[a, w_packed, scales_ue8m0, out],
                &p,
                (gx, gy, 1),
                (128, 1, 1),
            )
        }
    }

    /// 1-launch fused MXFP4 `gate + up + clamped SwiGLU` for `1 <= m <= 8` (reads weights ONCE per 4-row tile!).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mxfp4_gate_up_swiglu_bf16(
        &self,
        a: &MetalBuffer,
        wg_packed: &MetalBuffer,
        sg_ue8m0: &MetalBuffer,
        wu_packed: &MetalBuffer,
        su_ue8m0: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 {
            return Err(GpuError::InvalidArgument(format!(
                "linear_mxfp4_gate_up_swiglu_bf16 expects m <= 8, got {m}"
            )));
        }
        let p = MxFp4GateUpParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            limit,
        };
        let gx = n.div_ceil(8) as u64;
        let gy = m.div_ceil(4) as u64;
        self.dispatch(
            &self.gemv_mxfp4_gate_up_swiglu_nt_bf16_pso,
            &[a, wg_packed, sg_ue8m0, wu_packed, su_ue8m0, out],
            &p,
            (gx, gy, 1),
            (256, 1, 1),
        )
    }

    /// Peak-bandwidth 2.25-bpw `Q2_UE8M0` linear projection with fused `out_scale` + `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q2_ue8m0_bf16_scaled(
        &self,
        a: &MetalBuffer,
        w_q2: &MetalBuffer,
        scales_ue8m0: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
        out_scale: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let p = MxFp4GemmParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            add_c: u32::from(add_c),
            out_scale,
        };
        if m == 1 {
            let gx = n.div_ceil(16) as u64;
            self.dispatch(
                &self.gemv_q2_ue8m0_nt_bf16_pso,
                &[a, w_q2, scales_ue8m0, out],
                &p,
                (gx, 1, 1),
                (256, 1, 1),
            )
        } else if m <= 8 {
            let gx = n.div_ceil(8) as u64;
            let gy = m.div_ceil(4) as u64;
            self.dispatch(
                &self.gemm_q2_ue8m0_nt_bf16_m8_pso,
                &[a, w_q2, scales_ue8m0, out],
                &p,
                (gx, gy, 1),
                (256, 1, 1),
            )
        } else {
            let gx = n.div_ceil(32) as u64;
            let gy = m.div_ceil(32) as u64;
            self.dispatch(
                &self.gemm_q2_ue8m0_nt_bf16_pso,
                &[a, w_q2, scales_ue8m0, out],
                &p,
                (gx, gy, 1),
                (128, 1, 1),
            )
        }
    }

    /// 1-launch fused 2.25-bpw `Q2_UE8M0` `gate + up + clamped SwiGLU` for `1 <= m <= 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_q2_ue8m0_gate_up_swiglu_bf16(
        &self,
        a: &MetalBuffer,
        wg_q2: &MetalBuffer,
        sg_ue8m0: &MetalBuffer,
        wu_q2: &MetalBuffer,
        su_ue8m0: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 {
            return Err(GpuError::InvalidArgument(format!(
                "linear_q2_ue8m0_gate_up_swiglu_bf16 expects m <= 8, got {m}"
            )));
        }
        let p = MxFp4GateUpParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            limit,
        };
        let gx = n.div_ceil(8) as u64;
        let gy = m.div_ceil(4) as u64;
        self.dispatch(
            &self.gemv_q2_ue8m0_gate_up_swiglu_nt_bf16_pso,
            &[a, wg_q2, sg_ue8m0, wu_q2, su_ue8m0, out],
            &p,
            (gx, gy, 1),
            (256, 1, 1),
        )
    }

    /// Peak-bandwidth 1.85-bpw 1.58-bit ternary `T158_UE8M0` linear projection with fused `out_scale` + `add_c`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_t158_ue8m0_bf16_scaled(
        &self,
        a: &MetalBuffer,
        w_t158: &MetalBuffer,
        scales_ue8m0: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        add_c: bool,
        out_scale: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let p = MxFp4GemmParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            add_c: u32::from(add_c),
            out_scale,
        };
        if m == 1 {
            let gx = n.div_ceil(16) as u64;
            self.dispatch(
                &self.gemv_t158_ue8m0_nt_bf16_pso,
                &[a, w_t158, scales_ue8m0, out],
                &p,
                (gx, 1, 1),
                (256, 1, 1),
            )
        } else if m <= 8 {
            let gx = n.div_ceil(8) as u64;
            let gy = m.div_ceil(4) as u64;
            self.dispatch(
                &self.gemm_t158_ue8m0_nt_bf16_m8_pso,
                &[a, w_t158, scales_ue8m0, out],
                &p,
                (gx, gy, 1),
                (256, 1, 1),
            )
        } else {
            let gx = n.div_ceil(32) as u64;
            let gy = m.div_ceil(32) as u64;
            self.dispatch(
                &self.gemm_t158_ue8m0_nt_bf16_pso,
                &[a, w_t158, scales_ue8m0, out],
                &p,
                (gx, gy, 1),
                (128, 1, 1),
            )
        }
    }

    /// 1-launch fused 1.85-bpw `T158_UE8M0` `gate + up + clamped SwiGLU` for `1 <= m <= 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_t158_ue8m0_gate_up_swiglu_bf16(
        &self,
        a: &MetalBuffer,
        wg_t158: &MetalBuffer,
        sg_ue8m0: &MetalBuffer,
        wu_t158: &MetalBuffer,
        su_ue8m0: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if m > 8 {
            return Err(GpuError::InvalidArgument(format!(
                "linear_t158_ue8m0_gate_up_swiglu_bf16 expects m <= 8, got {m}"
            )));
        }
        let p = MxFp4GateUpParams {
            m: checked_u32(m, "m")?,
            n: checked_u32(n, "n")?,
            k: checked_u32(k, "k")?,
            limit,
        };
        let gx = n.div_ceil(8) as u64;
        let gy = m.div_ceil(4) as u64;
        self.dispatch(
            &self.gemv_t158_ue8m0_gate_up_swiglu_nt_bf16_pso,
            &[a, wg_t158, sg_ue8m0, wu_t158, su_ue8m0, out],
            &p,
            (gx, gy, 1),
            (256, 1, 1),
        )
    }

    pub fn swiglu_clamped_bf16(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        total: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        if total == 0 {
            return Ok(());
        }
        let p = ElemParams {
            total: checked_u32(total, "total")?,
            scalar: limit,
        };
        self.dispatch(
            &self.swiglu_clamped_bf16_pso,
            &[gate, up, out],
            &p,
            (total.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_sinkhorn_read_bf16(
        &self,
        streams: &MetalBuffer,
        raw_mix: &MetalBuffer,
        h_pre_in: Option<&MetalBuffer>,
        h_in_out: &MetalBuffer,
        h_pre_out: Option<&MetalBuffer>,
        h_post_out: &MetalBuffer,
        h_res_out: &MetalBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let p = MhcParams {
            seq: checked_u32(seq, "seq")?,
            hc_mult: checked_u32(hc_mult, "hc_mult")?,
            dim: checked_u32(dim, "dim")?,
            sinkhorn_iters: checked_u32(sinkhorn_iters, "sinkhorn_iters")?,
            eps,
            has_pre_in: u32::from(h_pre_in.is_some()),
            has_pre_out: u32::from(h_pre_out.is_some()),
        };
        self.dispatch(
            &self.mhc_sinkhorn_read_bf16_pso,
            &[
                streams,
                raw_mix,
                h_pre_in.unwrap_or(&self.dummy_buf),
                h_in_out,
                h_pre_out.unwrap_or(&self.dummy_buf),
                h_post_out,
                h_res_out,
            ],
            &p,
            (seq as u64, 1, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_write_back_bf16(
        &self,
        streams_in: &MetalBuffer,
        sublayer_y: &MetalBuffer,
        h_post: &MetalBuffer,
        h_res: &MetalBuffer,
        streams_out: &MetalBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<(), GpuError> {
        if seq == 0 || dim == 0 {
            return Ok(());
        }
        let p = MhcParams {
            seq: checked_u32(seq, "seq")?,
            hc_mult: checked_u32(hc_mult, "hc_mult")?,
            dim: checked_u32(dim, "dim")?,
            sinkhorn_iters: 0,
            eps: 0.0,
            has_pre_in: 0,
            has_pre_out: 0,
        };
        self.dispatch(
            &self.mhc_write_back_bf16_pso,
            &[streams_in, sublayer_y, h_post, h_res, streams_out],
            &p,
            (seq as u64, 1, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn csa2_sparse_attention_bf16(
        &self,
        q: &MetalBuffer,
        kv_cache: &MetalBuffer,
        compress_kv: Option<&MetalBuffer>,
        sparse_indices: Option<&MetalBuffer>,
        attn_sink: Option<&MetalBuffer>,
        out: &MetalBuffer,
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
        let p = Csa2Params {
            l_q: checked_u32(l_q, "l_q")?,
            l_kv: checked_u32(l_kv, "l_kv")?,
            l_compress: checked_u32(l_compress, "l_compress")?,
            num_heads: checked_u32(num_heads, "num_heads")?,
            head_dim: checked_u32(head_dim, "head_dim")?,
            v_dim: checked_u32(v_dim, "v_dim")?,
            causal_offset: checked_u32(causal_offset, "causal_offset")?,
            window_size: checked_u32(window_size, "window_size")?,
            topk_len: checked_u32(topk_len, "topk_len")?,
            has_compress: u32::from(compress_kv.is_some()),
            has_sparse: u32::from(sparse_indices.is_some()),
            has_attn_sink: u32::from(attn_sink.is_some()),
            scale,
        };
        let tpg = head_dim.next_power_of_two().clamp(32, 256) as u64;
        self.dispatch(
            &self.csa2_sparse_attention_bf16_pso,
            &[
                q,
                kv_cache,
                compress_kv.unwrap_or(&self.dummy_buf),
                sparse_indices.unwrap_or(&self.dummy_buf),
                attn_sink.unwrap_or(&self.dummy_buf),
                out,
            ],
            &p,
            (num_heads as u64, l_q as u64, 1),
            (tpg, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_scale_bias_bf16_to_f32(
        &self,
        raw_bf16: Option<&MetalBuffer>,
        scale: Option<&MetalBuffer>,
        base: Option<&MetalBuffer>,
        out_f32: &MetalBuffer,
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
        let p = MhcScaleBiasParams {
            seq: checked_u32(seq, "seq")?,
            hc_mult: checked_u32(hc_mult, "hc_mult")?,
            scale_mode,
            base_len: checked_u32(base_len, "base_len")?,
            has_raw: u32::from(raw_bf16.is_some()),
            has_scale: u32::from(scale.is_some()),
            has_base: u32::from(base.is_some()),
        };
        self.dispatch(
            &self.mhc_scale_bias_bf16_to_f32_pso,
            &[
                raw_bf16.unwrap_or(&self.dummy_buf),
                scale.unwrap_or(&self.dummy_buf),
                base.unwrap_or(&self.dummy_buf),
                out_f32,
            ],
            &p,
            (total.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_stream_ops_bf16(
        &self,
        streams: &MetalBuffer,
        vec: &MetalBuffer,
        weights: Option<&MetalBuffer>,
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
        let p = MhcStreamOpParams {
            seq: checked_u32(seq, "seq")?,
            hc_mult: checked_u32(hc_mult, "hc_mult")?,
            dim: checked_u32(dim, "dim")?,
            mode,
            scale,
            has_weights: u32::from(weights.is_some()),
        };
        self.dispatch(
            &self.mhc_stream_ops_bf16_pso,
            &[streams, vec, weights.unwrap_or(&self.dummy_buf)],
            &p,
            (total.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_1d_tail_bf16(
        &self,
        x: &MetalBuffer,
        cos_tab: &MetalBuffer,
        sin_tab: &MetalBuffer,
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
        let p = RopeTailParams {
            seq: checked_u32(seq, "seq")?,
            n_heads: checked_u32(n_heads, "n_heads")?,
            head_dim: checked_u32(head_dim, "head_dim")?,
            rotary_dim: checked_u32(rotary_dim, "rotary_dim")?,
            pos_offset: checked_u32(pos_offset, "pos_offset")?,
            flags,
            pos_step: checked_u32(pos_step, "pos_step")?,
        };
        self.dispatch(
            &self.rope_1d_tail_bf16_pso,
            &[x, cos_tab, sin_tab],
            &p,
            (total_pairs.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    pub fn swiglu_clamped_split_bf16(
        &self,
        gate_up: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        inter: usize,
        limit: f32,
    ) -> Result<(), GpuError> {
        let total = rows * inter;
        if total == 0 {
            return Ok(());
        }
        let p = SwigluSplitParams {
            rows: checked_u32(rows, "rows")?,
            inter: checked_u32(inter, "inter")?,
            limit,
        };
        self.dispatch(
            &self.swiglu_clamped_split_bf16_pso,
            &[gate_up, out],
            &p,
            (total.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    /// 1-launch MoE row gather: copies `dst[j, d] = src[row_indices[j], d]` for
    /// `j in 0..count, d in 0..dim` (`src`, `dst`: BF16; `row_indices`: `u32[count]`).
    pub fn moe_gather_rows_bf16(
        &self,
        src: &MetalBuffer,
        row_indices: &MetalBuffer,
        dst: &MetalBuffer,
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
        let p = MoeRowOpParams {
            count: checked_u32(count, "count")?,
            dim: checked_u32(dim, "dim")?,
        };
        let gy = dim.div_ceil(256) as u64;
        self.dispatch(
            &self.moe_gather_rows_bf16_pso,
            &[src, row_indices, dst],
            &p,
            (count as u64, gy, 1),
            (128, 1, 1),
        )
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
        src: &MetalBuffer,
        row_indices: &MetalBuffer,
        weights: &MetalBuffer,
        dst: &MetalBuffer,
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
        let p = MoeRowOpParams {
            count: checked_u32(count, "count")?,
            dim: checked_u32(dim, "dim")?,
        };
        let gy = dim.div_ceil(256) as u64;
        self.dispatch(
            &self.moe_scatter_add_rows_bf16_pso,
            &[src, row_indices, weights, dst],
            &p,
            (count as u64, gy, 1),
            (128, 1, 1),
        )
    }

    /// 1-launch grouped block-diagonal FP8 `E4M3FN` linear projection (`wo_a`):
    /// computes `out[t, g*g_out .. (g+1)*g_out] = a[t, g*g_in .. (g+1)*g_in] @ w_fp8[g*g_out .., :]^T`
    /// with ZERO blit encoder switches and ZERO slice/concat allocations!
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_block_grouped_bf16(
        &self,
        a: &MetalBuffer,
        w_fp8: &MetalBuffer,
        scales: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        o_groups: usize,
        g_out: usize,
        g_in: usize,
        block_r: usize,
        block_c: usize,
        scale_is_ue8m0: bool,
        add_c: bool,
    ) -> Result<(), GpuError> {
        if m == 0 || o_groups == 0 || g_out == 0 || g_in == 0 {
            return Ok(());
        }
        let total_out = o_groups.checked_mul(g_out).ok_or_else(|| {
            GpuError::InvalidArgument("linear_fp8_block_grouped_bf16 total_out overflow".into())
        })?;
        let p = Fp8GroupedGemmParams {
            m: checked_u32(m, "m")?,
            o_groups: checked_u32(o_groups, "o_groups")?,
            g_out: checked_u32(g_out, "g_out")?,
            g_in: checked_u32(g_in, "g_in")?,
            block_r: checked_u32(block_r.max(1), "block_r")?,
            block_c: checked_u32(block_c.max(1), "block_c")?,
            scale_is_ue8m0: u32::from(scale_is_ue8m0),
            add_c: u32::from(add_c),
        };
        if m == 1 {
            let gx = total_out.div_ceil(16) as u64;
            self.dispatch(
                &self.gemv_fp8_block_grouped_nt_bf16_pso,
                &[a, w_fp8, scales, out],
                &p,
                (gx, 1, 1),
                (256, 1, 1),
            )
        } else {
            let gx = g_out.div_ceil(64) as u64;
            let gy = m.div_ceil(8) as u64;
            self.dispatch(
                &self.gemm_fp8_block_grouped_nt_bf16_pso,
                &[a, w_fp8, scales, out],
                &p,
                (gx, gy, o_groups as u64),
                (128, 1, 1),
            )
        }
    }

    /// 1-launch compute-encoder CSA2 KV cache append (`src[seq, src_dim] -> dst[dst_offset.., dst_dim]`),
    /// eliminating compute->blit encoder switches on every layer.
    pub fn csa2_kv_append_bf16(
        &self,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        seq: usize,
        src_dim: usize,
        dst_dim: usize,
        dst_offset: usize,
    ) -> Result<(), GpuError> {
        let total = seq.checked_mul(dst_dim).ok_or_else(|| {
            GpuError::InvalidArgument("csa2_kv_append_bf16 overflow".into())
        })?;
        if total == 0 {
            return Ok(());
        }
        let p = Csa2KvAppendParams {
            seq: checked_u32(seq, "seq")?,
            src_dim: checked_u32(src_dim, "src_dim")?,
            dst_dim: checked_u32(dst_dim, "dst_dim")?,
            dst_offset: checked_u32(dst_offset, "dst_offset")?,
        };
        self.dispatch(
            &self.csa2_kv_append_bf16_pso,
            &[src, dst],
            &p,
            (total.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        )
    }

    /// 1-launch zero-sync GPU Engram per-HC-stream signed-sqrt RMSNorm gating & residual add.
    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate_apply_bf16(
        &self,
        streams: &MetalBuffer,
        kv: &MetalBuffer,
        qk_weight: &MetalBuffer,
        seq: usize,
        hc_mult: usize,
        dim: usize,
        clamp_val: f32,
        eps: f32,
    ) -> Result<(), GpuError> {
        if seq == 0 || hc_mult == 0 || dim == 0 {
            return Ok(());
        }
        let p = EngramGateParams {
            seq: checked_u32(seq, "seq")?,
            hc_mult: checked_u32(hc_mult, "hc_mult")?,
            dim: checked_u32(dim, "dim")?,
            clamp_val,
            eps,
            inv_sqrt_d: (dim as f32).sqrt().recip(),
        };
        self.dispatch(
            &self.engram_gate_apply_bf16_pso,
            &[streams, kv, qk_weight],
            &p,
            (hc_mult as u64, seq as u64, 1),
            (256, 1, 1),
        )
    }
}
