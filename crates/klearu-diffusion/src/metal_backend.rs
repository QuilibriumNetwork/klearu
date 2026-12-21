//! Metal GPU compute backend (macOS, gated by `metal` feature).
//!
//! Routes sgemm through Apple's Metal Performance Shaders (MPS) framework
//! via `MPSMatrixMultiplication`. Includes a thread-local sized-buffer
//! pool to amortise allocation across thousands of per-step sgemm calls.
//! Also exposes a set of small Metal compute kernels for dominant
//! non-matmul ops (GroupNorm, SiLU, GELU, quick_gelu).
//!
//! ## Capabilities
//!
//! - `sgemm_metal` — Apple-tuned matmul via MPS. For SDXL-sized matrices
//!   this is typically 5-15× faster than a naive Metal kernel and
//!   competitive with Accelerate.framework's AMX path on M-series GPUs.
//! - Buffer pooling: per-thread `HashMap<bytes, Vec<MTLBuffer>>` so the
//!   thousands of sgemm calls per generation amortise to near-zero
//!   allocation.
//! - `groupnorm_metal`, `silu_metal`, `gelu_metal`, `quick_gelu_metal` —
//!   GPU kernels for the most common non-matmul ops in SD.
//! - `GpuTensor` plus a set of primitive Metal ops support partially
//!   GPU-resident execution paths.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;

use metal::{Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, Library};
use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject};

// ---------------------------------------------------------------------------
// MPSGraph: Apple's high-level graph compute path. We use it for Conv2d
// because Apple's optimised conv kernels are dramatically faster than our
// im2col → MPSMatrixMultiplication path (no 47MB-per-call im2col scratch
// buffer, fused conv kernel uses Apple's Winograd / direct conv as
// appropriate).
//
// Graphs are cached per (weight pointer, input shape, conv params) so the
// JIT compile cost (~tens-hundreds ms) is paid once per layer per shape,
// not per call. The Rust side caches *MPSGraph instance + placeholder
// tensor pointers; per-call work is just `MPSGraphTensorData` wrapping
// the input/output buffers, then `encodeToCommandBuffer:`.
// ---------------------------------------------------------------------------

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct ConvGraphKey {
    n: usize, in_c: usize, h_in: usize, w_in: usize,
    out_c: usize, kh: usize, kw: usize,
    stride: usize, pad: usize,
    /// f16 or f32 compute. Part of the key because the two produce different
    /// graphs and must not share a cache entry.
    f32_compute: bool,
}

struct CachedConvGraph {
    graph: *mut AnyObject,           // MPSGraph
    input_tensor: *mut AnyObject,    // MPSGraphTensor (placeholder)
    weight_tensor: *mut AnyObject,   // MPSGraphTensor (placeholder)
    output_tensor: *mut AnyObject,   // MPSGraphTensor
    h_out: usize, w_out: usize,
    /// Generation this entry was last used in, for `conv_graph_end_generation`.
    gen: u64,
}

// Send/Sync: the cached objc objects are never sent across threads — the
// thread_local enforces single-thread access. We mark them Sync via raw
// pointer wrapper so the thread_local with! works.
unsafe impl Send for CachedConvGraph {}
unsafe impl Sync for CachedConvGraph {}

thread_local! {
    static CONV_GRAPH_CACHE: std::cell::RefCell<HashMap<ConvGraphKey, CachedConvGraph>>
        = std::cell::RefCell::new(HashMap::new());
    static CONV_GRAPH_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Close the current conv-graph generation and release graphs that were not
/// used in it.
///
/// Each cached MPSGraph holds its own intermediate storage, which at decoder
/// resolutions is large. The video decoder walks frames whose causal cache
/// makes the conv batch dimension differ for frame 0, frame 1, and the steady
/// state, so a plain cache keeps three full sets of graphs alive: 294 of them
/// at 98 per regime, and at 704x1280 that measured +7.4, +15.4 and +15.3 GB
/// over the first three frames — enough to be killed just before the cache
/// would have converged.
///
/// Calling this per frame bounds the cache to one frame's working set. The
/// steady state re-uses its own graphs, so nothing is rebuilt after the
/// transient frames.
pub fn conv_graph_end_generation() {
    let g = CONV_GRAPH_GEN.with(|c| {
        let next = c.get() + 1;
        c.set(next);
        next
    });
    CONV_GRAPH_CACHE.with_borrow_mut(|cache| {
        cache.retain(|_, v| {
            // Keep anything used in the generation that just ended.
            if v.gen + 1 >= g {
                return true;
            }
            unsafe {
                let _: () = msg_send![v.input_tensor, release];
                let _: () = msg_send![v.weight_tensor, release];
                let _: () = msg_send![v.output_tensor, release];
                let _: () = msg_send![v.graph, release];
            }
            false
        });
    });
}

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct SdpaGraphKey {
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize,
    // Scale is encoded as bits because f32 isn't Eq/Hash. Different scales
    // would build distinct graphs; in practice scale = 1/sqrt(d) is fixed
    // per (head_dim) — so this is just paranoia.
    scale_bits: u32,
}

struct CachedSdpaGraph {
    graph: *mut AnyObject,           // MPSGraph
    q_tensor: *mut AnyObject,        // placeholder [N,H,L_q,D]
    k_tensor: *mut AnyObject,        // placeholder [N,H,L_kv,D]
    v_tensor: *mut AnyObject,        // placeholder [N,H,L_kv,D]
    o_tensor: *mut AnyObject,        // SDPA output [N,H,L_q,D]
}
unsafe impl Send for CachedSdpaGraph {}
unsafe impl Sync for CachedSdpaGraph {}

thread_local! {
    static SDPA_GRAPH_CACHE: std::cell::RefCell<HashMap<SdpaGraphKey, CachedSdpaGraph>>
        = std::cell::RefCell::new(HashMap::new());
}

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct GegluGraphKey {
    n_rows: usize, in_dim: usize, hidden: usize, out_dim: usize,
    // Weight pointers identify the specific block (each block has its
    // own weights). Without these, two blocks of the same shape would
    // share a graph and produce wrong results.
    proj_in_ptr: usize, proj_out_ptr: usize,
    has_in_bias: bool, has_out_bias: bool,
}

struct CachedGegluGraph {
    graph: *mut AnyObject,
    x_tensor: *mut AnyObject,
    proj_in_w_tensor: *mut AnyObject,
    proj_in_b_tensor: *mut AnyObject, // null when has_in_bias=false
    proj_out_w_tensor: *mut AnyObject,
    proj_out_b_tensor: *mut AnyObject, // null when has_out_bias=false
    o_tensor: *mut AnyObject,
}
unsafe impl Send for CachedGegluGraph {}
unsafe impl Sync for CachedGegluGraph {}

thread_local! {
    static GEGLU_GRAPH_CACHE: std::cell::RefCell<HashMap<GegluGraphKey, CachedGegluGraph>>
        = std::cell::RefCell::new(HashMap::new());
}

// MPSGraph layout enum values. From <MetalPerformanceShadersGraph/MPSGraphConvolutionOps.h>:
//   MPSGraphTensorNamedDataLayoutNCHW    = 0
//   MPSGraphTensorNamedDataLayoutNHWC    = 1
//   MPSGraphTensorNamedDataLayoutOIHW    = 2  (output-input-height-width — weights)
//   MPSGraphTensorNamedDataLayoutHWIO    = 3
//   MPSGraphTensorNamedDataLayoutCHW     = 4  (NOT a weight layout — input only)
//   MPSGraphPaddingStyleExplicit         = 0
// NSUInteger in the ObjC signatures (type code 'Q'). Declaring these as i64
// passes the right bits but the wrong type, which objc2's debug-build
// signature check rejects — and that panic cannot unwind out of the
// surrounding exception-catch, so it aborts the process. Release builds were
// unaffected, which is why this survived.
const MPSGRAPH_LAYOUT_NCHW: u64 = 0;
const MPSGRAPH_LAYOUT_OIHW: u64 = 2;
const MPSGRAPH_PADDING_EXPLICIT: u64 = 0;

// MPS data type constants. From <MetalPerformanceShaders/MPSCore.h>:
//   MPSDataTypeFloatBit  = 0x10000000
//   MPSDataTypeFloat32   = 0x10000000 | 32 = 0x10000020
//   MPSDataTypeFloat16   = 0x10000000 | 16 = 0x10000010
//
// Storage uses f16 (8-bit exponent, fp32 dynamic range) to avoid the
// ±65504 ceiling of fp16, which SD's deep activations regularly exceed.
// MPSMatrixMultiplication does NOT support f16 inputs — the matmul path
// casts f16 → fp32 → MPS-fp32 sgemm → fp32 → f16. This costs ~2× per
// sgemm but is the only clean way to combine f16's range with MPS's
// hand-tuned matmul. (`sgemm_metal_f16` / `_a_btrans` keep their `_f16`
// names but the underlying storage is f16; see kernel definitions.)
const MPS_DATA_TYPE_FLOAT32: u32 = 0x1000_0020;
#[allow(dead_code)]
const MPS_DATA_TYPE_FLOAT16: u32 = 0x1000_0010;
// BFloat16 = MPSAlternateEncodingBit (0x02000000) | FloatBit (0x10000000) | 16
// Supported by MPSGraph since macOS 14 / iOS 17.
const MPS_DATA_TYPE_BFLOAT16: u32 = 0x1200_0010;

const KERNELS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float  bf16_to_f32(ushort v)    { return as_type<float>(uint(v) << 16u); }
inline float4 bf16x4_to_f32x4(ushort4 v) { return as_type<float4>(uint4(v) << 16u); }
inline half4  bf16x4_to_f16x4(ushort4 v) { return half4(as_type<float4>(uint4(v) << 16u)); }
inline half4  load_as_half4(const device bfloat* p) { return bf16x4_to_f16x4(*(const device ushort4*)p); }
inline half4  load_as_half4(const device half*   p) { return *(const device half4*)p; }

inline float tg_reduce_sum(float v, threadgroup float* partial, uint lane, uint sg, uint tpg) {
    v = simd_sum(v);
    if (lane == 0u) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = (tpg + 31u) >> 5u;
        float t = (lane < nsg) ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

inline float tg_reduce_max(float v, threadgroup float* partial, uint lane, uint sg, uint tpg) {
    v = simd_max(v);
    if (lane == 0u) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = (tpg + 31u) >> 5u;
        float t = (lane < nsg) ? partial[lane] : -INFINITY;
        t = simd_max(t);
        if (lane == 0u) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

// SiLU(x) = x * sigmoid(x)
kernel void silu(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = x[gid];
    x[gid] = v / (1.0 + exp(-v));
}

// quick_gelu(x) = x * sigmoid(1.702 * x)
kernel void quick_gelu(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = x[gid];
    x[gid] = v / (1.0 + exp(-1.702 * v));
}

// In-place a += b. Used for residual connections.
kernel void elementwise_add(
    device float*       a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    a[gid] += b[gid];
}

// In-place a += bias[c] per channel; n × c × hw layout.
kernel void broadcast_add_channel(
    device float*       x        [[buffer(0)]],
    device const float* bias     [[buffer(1)]],
    constant uint&      c        [[buffer(2)]],
    constant uint&      hw       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx_in_chw = gid % (c * hw);
    uint ci = idx_in_chw / hw;
    x[gid] += bias[ci];
}

// LayerNorm per row. Each threadgroup processes one row of `dim` elements.
// gid.x = position within row, gid.y = row index.
kernel void layer_norm(
    device float*       x       [[buffer(0)]],
    constant float*     gamma   [[buffer(1)]],
    constant float*     beta    [[buffer(2)]],
    constant uint&      dim     [[buffer(3)]],
    constant float&     eps     [[buffer(4)]],
    threadgroup float*  scratch [[threadgroup(0)]],
    uint                tid     [[thread_position_in_threadgroup]],
    uint                tpg     [[threads_per_threadgroup]],
    uint                gid     [[threadgroup_position_in_grid]]
) {
    uint row = gid;
    uint row_off = row * dim;

    // Strided sum + sum-of-squares.
    float ls = 0.0;
    float lss = 0.0;
    for (uint i = tid; i < dim; i += tpg) {
        float v = x[row_off + i];
        ls += v;
        lss += v * v;
    }
    scratch[tid] = ls;
    scratch[tpg + tid] = lss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tpg / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
            scratch[tpg + tid] += scratch[tpg + tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = scratch[0] / float(dim);
    float var  = scratch[tpg] / float(dim) - mean * mean;
    if (var < 0.0) var = 0.0;
    float inv_std = 1.0 / sqrt(var + eps);

    for (uint i = tid; i < dim; i += tpg) {
        float v = x[row_off + i];
        x[row_off + i] = (v - mean) * inv_std * gamma[i] + beta[i];
    }
}

// Row-wise softmax with optional causal mask. One threadgroup per row.
// Each row has `width` elements. With `causal=1`, position i in the row
// is set to -inf when i > row_index (used for causal self-attention).
//
// gid.x = row index
kernel void softmax_rowwise(
    device float*       x       [[buffer(0)]],
    constant uint&      width   [[buffer(1)]],
    constant uint&      causal  [[buffer(2)]],
    threadgroup float*  scratch [[threadgroup(0)]],
    uint                tid     [[thread_position_in_threadgroup]],
    uint                tpg     [[threads_per_threadgroup]],
    uint                gid     [[threadgroup_position_in_grid]]
) {
    uint row = gid;
    uint row_off = row * width;

    // Apply causal mask first (it changes the max).
    if (causal != 0u) {
        for (uint i = tid; i < width; i += tpg) {
            if (i > row) {
                x[row_off + i] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 1: find row max for numerical stability.
    float local_max = -INFINITY;
    for (uint i = tid; i < width; i += tpg) {
        local_max = max(local_max, x[row_off + i]);
    }
    scratch[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            scratch[tid] = max(scratch[tid], scratch[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = scratch[0];

    // Pass 2: compute exp(x - max) and accumulate sum.
    float local_sum = 0.0;
    for (uint i = tid; i < width; i += tpg) {
        float v = x[row_off + i];
        float e = (isfinite(v - row_max)) ? exp(v - row_max) : 0.0;
        x[row_off + i] = e;
        local_sum += e;
    }
    scratch[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_sum = scratch[0];

    // Pass 3: normalise.
    float inv_sum = (row_sum > 0.0) ? (1.0 / row_sum) : 0.0;
    for (uint i = tid; i < width; i += tpg) {
        x[row_off + i] *= inv_sum;
    }
}

// gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//
// Metal's `tanh` is implemented as (exp(2x)-1)/(exp(2x)+1); for arguments
// outside ~|x|>44 both exponentials overflow to +Inf and the result is NaN.
// The cubic blowup means a perfectly finite v≈16 produces tanh-arg ≈161 →
// NaN. Clamp the argument before calling tanh: it's already saturated at ±1
// for |arg|≥10, so the clamp is mathematically lossless and removes the
// overflow path.
kernel void gelu(
    device float* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = x[gid];
    float c = 0.7978845608028654; // sqrt(2/pi)
    float arg = clamp(c * (v + 0.044715 * v * v * v), -10.0f, 10.0f);
    x[gid] = 0.5 * v * (1.0 + tanh(arg));
}

// GroupNorm: x has [N, C, H, W], we operate on (N × num_groups) groups.
// Each threadgroup processes one (batch, group) — group_size threads each.
// Two-pass: stage 1 computes mean/variance via threadgroup reduction;
// stage 2 normalises and applies scale/shift. Combined here as a single
// kernel using simdgroup reductions.
//
// gid.x = position within the group (0..group_size)
// gid.y = group index (0..N*num_groups)
//
// This kernel takes the per-group reduction strategy. For our case (group
// sizes typically 1024-65536), we launch one threadgroup per group, with
// 256 threads doing strided read + reduction.
kernel void groupnorm(
    device float*       x       [[buffer(0)]],
    constant float*     gamma   [[buffer(1)]],
    constant float*     beta    [[buffer(2)]],
    constant uint&      group_size  [[buffer(3)]], // = (C/G) * H * W
    constant uint&      cg          [[buffer(4)]], // C / num_groups
    constant uint&      hw          [[buffer(5)]], // H * W
    constant uint&      num_groups  [[buffer(6)]],
    constant float&     eps         [[buffer(7)]],
    threadgroup float*  scratch [[threadgroup(0)]],
    uint                tid     [[thread_position_in_threadgroup]],
    uint                tpg     [[threads_per_threadgroup]],
    uint                gid     [[threadgroup_position_in_grid]]
) {
    uint group_idx = gid; // (n*num_groups + g)
    uint group_offset = group_idx * group_size;

    // Stage 1: compute sum and sum-of-squares across the group, strided.
    float local_sum = 0.0;
    float local_sum_sq = 0.0;
    for (uint i = tid; i < group_size; i += tpg) {
        float v = x[group_offset + i];
        local_sum += v;
        local_sum_sq += v * v;
    }
    scratch[tid]     = local_sum;
    scratch[tpg + tid] = local_sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduction.
    for (uint stride = tpg / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
            scratch[tpg + tid] += scratch[tpg + tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = scratch[0] / float(group_size);
    float var  = scratch[tpg] / float(group_size) - mean * mean;
    if (var < 0.0) var = 0.0;
    float inv_std = 1.0 / sqrt(var + eps);

    // Stage 2: normalise + per-channel scale/shift.
    uint g = group_idx % num_groups;
    for (uint i = tid; i < group_size; i += tpg) {
        uint ci_in_group = i / hw;
        uint channel_idx = g * cg + ci_in_group;
        float v = x[group_offset + i];
        x[group_offset + i] = (v - mean) * inv_std * gamma[channel_idx] + beta[channel_idx];
    }
}

// ============================================================================
// fp16 variants of the kernels above. Used by the GPU-resident pipeline where
// activations live on the GPU as fp16 and never round-trip to CPU between
// layers. Each kernel is a direct float→bfloat translation of its f32 sibling.
// Reductions and accumulators are kept in `float` for numerical stability
// (standard mixed-precision practice).
// ============================================================================

kernel void silu_f16(
    device bfloat* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]);
    x[gid] = bfloat(v / (1.0 + exp(-v)));
}

kernel void gelu_f16(
    device bfloat* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]);
    float c = 0.7978845608028654;
    // Clamp tanh-arg to avoid Metal's tanh overflow → NaN at large |v|.
    // See the f32 `gelu` kernel for the rationale.
    float arg = clamp(c * (v + 0.044715 * v * v * v), -10.0f, 10.0f);
    x[gid] = bfloat(0.5 * v * (1.0 + tanh(arg)));
}

kernel void quick_gelu_f16(
    device bfloat* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]);
    x[gid] = bfloat(v / (1.0 + exp(-1.702 * v)));
}

kernel void elementwise_add_f16(
    device bfloat*       a [[buffer(0)]],
    device bfloat*     b [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    a[gid] = bfloat(float(a[gid]) + float(b[gid]));
}

// In-place element-wise multiply: a[i] *= b[i] (used for SwiGLU silu(g)*up).
kernel void elementwise_mul_f16(
    device bfloat*       a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    a[gid] = bfloat(float(a[gid]) * float(b[gid]));
}

// Gated attention output: a[i] *= sigmoid(g[i]). Krea 2 multiplies every
// attention output by a learned per-channel sigmoid gate before `to_out`.
kernel void sigmoid_gate_f16(
    device bfloat*       a [[buffer(0)]],
    device const bfloat* g [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float gv = float(g[gid]);
    a[gid] = bfloat(float(a[gid]) / (1.0f + exp(-gv)));
}

// RMSNorm over the last `dim` of each row, scaled by `weight[dim]`. One
// threadgroup per row with coalesced reads and simd_sum reduction.
kernel void rms_norm_f16(
    device bfloat*       x      [[buffer(0)]],   // [n_rows, dim]
    device const bfloat* weight [[buffer(1)]],   // [dim]
    constant uint&       dim    [[buffer(2)]],
    constant float&      eps    [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    ulong base = ulong(row) * dim;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(x[base + i]);
        ss += v * v;
    }
    float total = tg_reduce_sum(ss, partial, lane, sg, tpg);
    float inv = rsqrt(total / float(dim) + eps);
    for (uint i = tid; i < dim; i += tpg) {
        x[base + i] = bfloat(float(x[base + i]) * inv * float(weight[i]));
    }
}


// RMSNorm with an **f32** weight, one threadgroup per row. Krea 2 stores its
// norm scales zero-centred in f32 (multiplier `1 + w`); rounding `1 + w` to
// bfloat would bias every channel by up to 0.4%, systematically, so the
// weight stays f32 while the activations keep their storage type.
kernel void rms_norm_wf32_f16(
    device bfloat*      x      [[buffer(0)]],   // [n_rows, dim]
    device const float* weight [[buffer(1)]],   // [dim]
    constant uint&      dim    [[buffer(2)]],
    constant float&     eps    [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    uint base = row * dim;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += tpg) { float v = float(x[base + i]); ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(dim) + eps);
    for (uint i = tid; i < dim; i += tpg) {
        x[base + i] = bfloat(float(x[base + i]) * inv * weight[i]);
    }
}

// Apply rotary position embedding to x[n, num_heads, head_dim] using cos/sin
// tables [n, head_dim] (rotate_half convention). One thread per (token, head, pair)
// for coalesced memory accesses across the head dimension.
kernel void rope_apply_f16(
    device bfloat*       x   [[buffer(0)]],   // [n, num_heads, head_dim]
    device const bfloat* cosb [[buffer(1)]],  // [n, head_dim]
    device const bfloat* sinb [[buffer(2)]],  // [n, head_dim]
    constant uint&       num_heads [[buffer(3)]],
    constant uint&       head_dim  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]      // in [0, n*num_heads*(head_dim/2))
) {
    uint hd2 = head_dim >> 1u;
    uint i = gid % hd2;
    uint nh_idx = gid / hd2;
    uint t = nh_idx / num_heads;
    ulong base = ulong(nh_idx) * head_dim;
    ulong cbase = ulong(t) * head_dim;
    float a = float(x[base + i]);
    float b = float(x[base + hd2 + i]);
    float ci = float(cosb[cbase + i]);
    float si = float(sinb[cbase + i]);
    float ch = float(cosb[cbase + hd2 + i]);
    float sh = float(sinb[cbase + hd2 + i]);
    x[base + i]       = bfloat(a * ci - b * si);
    x[base + hd2 + i] = bfloat(b * ch + a * sh);
}

// Grouped-query repeat: in[nkv, block] -> out[nh, block], out[h] = in[h/nrep].
// `block` = n*head_dim. One thread per output element.
kernel void gqa_repeat_f16(
    device const bfloat* inp [[buffer(0)]],   // [nkv, block]
    device bfloat*       out [[buffer(1)]],   // [nh,  block]
    constant uint&       nrep  [[buffer(2)]],
    constant uint&       block [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h = gid / block;
    uint rest = gid % block;
    uint kv_h = h / nrep;
    out[gid] = inp[kv_h * block + rest];
}

// Scaled element-wise add: a[i] += scale * b[i]. Used by the ControlNet
// residual injection so a non-1.0 controlnet_weight applies on the Metal
// residence path. With scale=1.0 it's equivalent to elementwise_add_f16
// at the cost of one extra fp32 multiply per thread.
kernel void elementwise_add_scaled_f16(
    device bfloat*       a     [[buffer(0)]],
    device bfloat*     b     [[buffer(1)]],
    constant float&    scale [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    a[gid] = bfloat(float(a[gid]) + scale * float(b[gid]));
}

kernel void layer_norm_f16(
    device bfloat*     x       [[buffer(0)]],
    device bfloat*     gamma   [[buffer(1)]],
    device bfloat*     beta    [[buffer(2)]],
    constant uint&     dim     [[buffer(3)]],
    constant float&    eps     [[buffer(4)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint   tid  [[thread_position_in_threadgroup]],
    uint   tpg  [[threads_per_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   gid  [[threadgroup_position_in_grid]]
) {
    ulong row_off = ulong(gid) * dim;
    if (dim <= 2048u && tpg == 256u) {
        float vals[8];
        float ls = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            float v = (i < dim) ? float(x[row_off + i]) : 0.0f;
            vals[k] = v;
            ls += v;
        }
        float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
        float lvar = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                float d = vals[k] - mean;
                lvar += d * d;
            }
        }
        float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
        float inv_std = rsqrt(var + eps);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                x[row_off + i] = bfloat((vals[k] - mean) * inv_std * float(gamma[i]) + float(beta[i]));
            }
        }
        return;
    }
    float ls = 0.0f;
    for (uint i = tid; i < dim; i += tpg) ls += float(x[row_off + i]);
    float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
    float lvar = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float d = float(x[row_off + i]) - mean;
        lvar += d * d;
    }
    float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
    float inv_std = rsqrt(var + eps);
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(x[row_off + i]);
        x[row_off + i] = bfloat((v - mean) * inv_std * float(gamma[i]) + float(beta[i]));
    }
}

// Out-of-place LayerNorm. Reads from `src`, writes to `dst`. Saves the
// `clone_data + in-place LN` two-step pattern in transformer blocks where
// the input is needed both for LN and as a residual.
// Register-caches up to 8 elements/thread when dim <= 2048 so `src` is read
// once from global memory instead of three times.
kernel void layer_norm_f16_out(
    device bfloat*     src     [[buffer(0)]],
    device bfloat*     dst     [[buffer(1)]],
    device bfloat*     gamma   [[buffer(2)]],
    device bfloat*     beta    [[buffer(3)]],
    constant uint&     dim     [[buffer(4)]],
    constant float&    eps     [[buffer(5)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint   tid  [[thread_position_in_threadgroup]],
    uint   tpg  [[threads_per_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   gid  [[threadgroup_position_in_grid]]
) {
    ulong row_off = ulong(gid) * dim;
    if (dim <= 2048u && tpg == 256u) {
        float vals[8];
        float ls = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            float v = (i < dim) ? float(src[row_off + i]) : 0.0f;
            vals[k] = v;
            ls += v;
        }
        float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
        float lvar = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                float d = vals[k] - mean;
                lvar += d * d;
            }
        }
        float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
        float inv_std = rsqrt(var + eps);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                dst[row_off + i] = bfloat((vals[k] - mean) * inv_std * float(gamma[i]) + float(beta[i]));
            }
        }
        return;
    }
    float ls = 0.0f;
    for (uint i = tid; i < dim; i += tpg) ls += float(src[row_off + i]);
    float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
    float lvar = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float d = float(src[row_off + i]) - mean;
        lvar += d * d;
    }
    float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
    float inv_std = rsqrt(var + eps);
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(src[row_off + i]);
        dst[row_off + i] = bfloat((v - mean) * inv_std * float(gamma[i]) + float(beta[i]));
    }
}

kernel void layer_norm_h16_out(
    device half*       src     [[buffer(0)]],
    device half*       dst     [[buffer(1)]],
    device half*       gamma   [[buffer(2)]],
    device half*       beta    [[buffer(3)]],
    constant uint&     dim     [[buffer(4)]],
    constant float&    eps     [[buffer(5)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint   tid  [[thread_position_in_threadgroup]],
    uint   tpg  [[threads_per_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   gid  [[threadgroup_position_in_grid]]
) {
    ulong row_off = ulong(gid) * dim;
    if (dim <= 2048u && tpg == 256u) {
        float vals[8];
        float ls = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            float v = (i < dim) ? float(src[row_off + i]) : 0.0f;
            vals[k] = v;
            ls += v;
        }
        float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
        float lvar = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                float d = vals[k] - mean;
                lvar += d * d;
            }
        }
        float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
        float inv_std = rsqrt(var + eps);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                dst[row_off + i] = half((vals[k] - mean) * inv_std * float(gamma[i]) + float(beta[i]));
            }
        }
        return;
    }
    float ls = 0.0f;
    for (uint i = tid; i < dim; i += tpg) ls += float(src[row_off + i]);
    float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
    float lvar = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float d = float(src[row_off + i]) - mean;
        lvar += d * d;
    }
    float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
    float inv_std = rsqrt(var + eps);
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(src[row_off + i]);
        dst[row_off + i] = half((v - mean) * inv_std * float(gamma[i]) + float(beta[i]));
    }
}

kernel void groupnorm_f16(
    device bfloat*     x          [[buffer(0)]],
    device bfloat*     gamma      [[buffer(1)]],
    device bfloat*     beta       [[buffer(2)]],
    constant uint&     group_size [[buffer(3)]],
    constant uint&     cg         [[buffer(4)]],
    constant uint&     hw         [[buffer(5)]],
    constant uint&     num_groups [[buffer(6)]],
    constant float&    eps        [[buffer(7)]],
    threadgroup float* scratch    [[threadgroup(0)]],
    uint   tid  [[thread_position_in_threadgroup]],
    uint   tpg  [[threads_per_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   gid  [[threadgroup_position_in_grid]]
) {
    uint group_idx = gid;
    ulong group_offset = ulong(group_idx) * group_size;
    uint g = group_idx % num_groups;
    if ((hw & 3u) == 0u) {
        const device ushort* x_u16 = (const device ushort*)x;
        uint hw4 = hw >> 2u;
        float local_sum = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(x_u16 + c_off + (j4 << 2u)));
                local_sum += (v.x + v.y) + (v.z + v.w);
            }
        }
        float mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
        float local_var = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(x_u16 + c_off + (j4 << 2u)));
                float4 d = v - mean;
                local_var += dot(d, d);
            }
        }
        float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
        float inv_std = rsqrt(var + eps);
        for (uint ci = 0u; ci < cg; ++ci) {
            uint ch = g * cg + ci;
            float sc = inv_std * float(gamma[ch]);
            float sh = float(beta[ch]) - mean * sc;
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                ulong idx = c_off + (j4 << 2u);
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(x_u16 + idx));
                float4 r = v * sc + sh;
                x[idx + 0u] = bfloat(r.x);
                x[idx + 1u] = bfloat(r.y);
                x[idx + 2u] = bfloat(r.z);
                x[idx + 3u] = bfloat(r.w);
            }
        }
        return;
    }
    float local_sum = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) local_sum += float(x[group_offset + i]);
    float mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
    float local_var = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) {
        float d = float(x[group_offset + i]) - mean;
        local_var += d * d;
    }
    float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
    float inv_std = rsqrt(var + eps);
    for (uint ci = 0u; ci < cg; ++ci) {
        uint ch = g * cg + ci;
        float sc = inv_std * float(gamma[ch]);
        float sh = float(beta[ch]) - mean * sc;
        ulong c_off = group_offset + ulong(ci) * hw;
        for (uint j = tid; j < hw; j += tpg) {
            x[c_off + j] = bfloat(float(x[c_off + j]) * sc + sh);
        }
    }
}

// Out-of-place fused GroupNorm + SiLU.
kernel void groupnorm_silu_f16_out(
    device bfloat*     src        [[buffer(0)]],
    device bfloat*     dst        [[buffer(1)]],
    device bfloat*     gamma      [[buffer(2)]],
    device bfloat*     beta       [[buffer(3)]],
    constant uint&     group_size [[buffer(4)]],
    constant uint&     cg         [[buffer(5)]],
    constant uint&     hw         [[buffer(6)]],
    constant uint&     num_groups [[buffer(7)]],
    constant float&    eps        [[buffer(8)]],
    threadgroup float* scratch    [[threadgroup(0)]],
    uint   tid  [[thread_position_in_threadgroup]],
    uint   tpg  [[threads_per_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   gid  [[threadgroup_position_in_grid]]
) {
    uint group_idx = gid;
    ulong group_offset = ulong(group_idx) * group_size;
    uint g = group_idx % num_groups;
    if ((hw & 3u) == 0u) {
        const device ushort* src_u16 = (const device ushort*)src;
        uint hw4 = hw >> 2u;
        float local_sum = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(src_u16 + c_off + (j4 << 2u)));
                local_sum += (v.x + v.y) + (v.z + v.w);
            }
        }
        float mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
        float local_var = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(src_u16 + c_off + (j4 << 2u)));
                float4 d = v - mean;
                local_var += dot(d, d);
            }
        }
        float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
        float inv_std = rsqrt(var + eps);
        for (uint ci = 0u; ci < cg; ++ci) {
            uint ch = g * cg + ci;
            float sc = inv_std * float(gamma[ch]);
            float sh = float(beta[ch]) - mean * sc;
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                ulong idx = c_off + (j4 << 2u);
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(src_u16 + idx));
                float4 n = v * sc + sh;
                float4 s = n / (1.0f + exp(-n));
                dst[idx + 0u] = bfloat(s.x);
                dst[idx + 1u] = bfloat(s.y);
                dst[idx + 2u] = bfloat(s.z);
                dst[idx + 3u] = bfloat(s.w);
            }
        }
        return;
    }
    float local_sum = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) local_sum += float(src[group_offset + i]);
    float mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
    float local_var = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) {
        float d = float(src[group_offset + i]) - mean;
        local_var += d * d;
    }
    float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
    float inv_std = rsqrt(var + eps);
    for (uint ci = 0u; ci < cg; ++ci) {
        uint ch = g * cg + ci;
        float sc = inv_std * float(gamma[ch]);
        float sh = float(beta[ch]) - mean * sc;
        ulong c_off = group_offset + ulong(ci) * hw;
        for (uint j = tid; j < hw; j += tpg) {
            float n = float(src[c_off + j]) * sc + sh;
            dst[c_off + j] = bfloat(n / (1.0f + exp(-n)));
        }
    }
}

// In-place fused GroupNorm + SiLU.
kernel void groupnorm_silu_f16_inplace(
    device bfloat*     x          [[buffer(0)]],
    device bfloat*     gamma      [[buffer(1)]],
    device bfloat*     beta       [[buffer(2)]],
    constant uint&     group_size [[buffer(3)]],
    constant uint&     cg         [[buffer(4)]],
    constant uint&     hw         [[buffer(5)]],
    constant uint&     num_groups [[buffer(6)]],
    constant float&    eps        [[buffer(7)]],
    threadgroup float* scratch    [[threadgroup(0)]],
    uint   tid  [[thread_position_in_threadgroup]],
    uint   tpg  [[threads_per_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   gid  [[threadgroup_position_in_grid]]
) {
    uint group_idx = gid;
    ulong group_offset = ulong(group_idx) * group_size;
    uint g = group_idx % num_groups;
    if ((hw & 3u) == 0u) {
        const device ushort* x_u16 = (const device ushort*)x;
        uint hw4 = hw >> 2u;
        float local_sum = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(x_u16 + c_off + (j4 << 2u)));
                local_sum += (v.x + v.y) + (v.z + v.w);
            }
        }
        float mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
        float local_var = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(x_u16 + c_off + (j4 << 2u)));
                float4 d = v - mean;
                local_var += dot(d, d);
            }
        }
        float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
        float inv_std = rsqrt(var + eps);
        for (uint ci = 0u; ci < cg; ++ci) {
            uint ch = g * cg + ci;
            float sc = inv_std * float(gamma[ch]);
            float sh = float(beta[ch]) - mean * sc;
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                ulong idx = c_off + (j4 << 2u);
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(x_u16 + idx));
                float4 n = v * sc + sh;
                float4 s = n / (1.0f + exp(-n));
                x[idx + 0u] = bfloat(s.x);
                x[idx + 1u] = bfloat(s.y);
                x[idx + 2u] = bfloat(s.z);
                x[idx + 3u] = bfloat(s.w);
            }
        }
        return;
    }
    float local_sum = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) local_sum += float(x[group_offset + i]);
    float mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
    float local_var = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) {
        float d = float(x[group_offset + i]) - mean;
        local_var += d * d;
    }
    float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
    float inv_std = rsqrt(var + eps);
    for (uint ci = 0u; ci < cg; ++ci) {
        uint ch = g * cg + ci;
        float sc = inv_std * float(gamma[ch]);
        float sh = float(beta[ch]) - mean * sc;
        ulong c_off = group_offset + ulong(ci) * hw;
        for (uint j = tid; j < hw; j += tpg) {
            float n = float(x[c_off + j]) * sc + sh;
            x[c_off + j] = bfloat(n / (1.0f + exp(-n)));
        }
    }
}

// im2col for fp16 input → fp16 output. One thread per (ki, hw_out_idx)
// element of the col matrix. Pads with 0 outside input bounds.
//
// Input  [C_in, H_in, W_in], col [kk, HW_out] where kk = C_in * kH * kW
// and HW_out = H_out * W_out.
//
// gid.x = hw_out_idx (0..H_out*W_out)
// gid.y = ki        (0..C_in*kH*kW)
kernel void im2col_f16(
    device bfloat* input    [[buffer(0)]],
    device bfloat*   col      [[buffer(1)]],
    constant uint& c_in     [[buffer(2)]],
    constant uint& h_in     [[buffer(3)]],
    constant uint& w_in     [[buffer(4)]],
    constant uint& kh       [[buffer(5)]],
    constant uint& kw       [[buffer(6)]],
    constant uint& stride   [[buffer(7)]],
    constant uint& pad      [[buffer(8)]],
    constant uint& h_out    [[buffer(9)]],
    constant uint& w_out    [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint hw_out_idx = gid.x;
    uint ki         = gid.y;
    uint hw_out = h_out * w_out;
    uint kk = c_in * kh * kw;
    if (hw_out_idx >= hw_out || ki >= kk) return;

    uint y_out = hw_out_idx / w_out;
    uint x_out = hw_out_idx % w_out;
    uint c     = ki / (kh * kw);
    uint k_pos = ki % (kh * kw);
    uint k_y   = k_pos / kw;
    uint k_x   = k_pos % kw;

    int y_in = (int)(y_out * stride) + (int)k_y - (int)pad;
    int x_in = (int)(x_out * stride) + (int)k_x - (int)pad;

    bfloat v;
    if (y_in < 0 || y_in >= (int)h_in || x_in < 0 || x_in >= (int)w_in) {
        v = bfloat(0.0);
    } else {
        v = input[c * h_in * w_in + (uint)y_in * w_in + (uint)x_in];
    }
    col[ki * hw_out + hw_out_idx] = v;
}

// Bias-add with strided broadcast. `bias_idx = (gid / period) % bias_len`.
//   - Linear bias [out]:    period=1,  bias_len=out_features
//   - Conv bias [C]:        period=HW, bias_len=C
kernel void bias_add_strided_f16(
    device bfloat*       x          [[buffer(0)]],
    device bfloat*     bias       [[buffer(1)]],
    constant uint&     period     [[buffer(2)]],
    constant uint&     bias_len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint bias_idx = (gid / period) % bias_len;
    x[gid] = bfloat(float(x[gid]) + float(bias[bias_idx]));
}

// Fused GeGLU split: input [n, 2*hidden], output gated [n, hidden].
// out[i, j] = in[i, j] * gelu(in[i, hidden + j]). One thread per output element.
kernel void geglu_split_f16(
    device bfloat*     in_buf [[buffer(0)]],
    device bfloat*       out    [[buffer(1)]],
    constant uint&     hidden [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint two_hidden = hidden * 2u;
    uint ni = gid / hidden;
    uint hi = gid % hidden;
    float a = float(in_buf[ni * two_hidden + hi]);
    float b = float(in_buf[ni * two_hidden + hidden + hi]);
    float c = 0.7978845608028654;  // sqrt(2/pi)
    // Clamp tanh-arg — Metal's tanh overflows to NaN for |arg|>~44 because
    // it computes (exp(2·arg)-1)/(exp(2·arg)+1). The cubic blowup makes
    // |arg|>>44 reachable for finite b≈16. tanh saturates by |arg|=10.
    float arg = clamp(c * (b + 0.044715 * b * b * b), -10.0f, 10.0f);
    float gelu_b = 0.5 * b * (1.0 + tanh(arg));
    out[gid] = bfloat(a * gelu_b);
}

// NCHW → NHWC permute: src [N, C, HW] → dst [N, HW, C]. One thread per element.
kernel void nchw_to_nhwc_f16(
    device bfloat*     src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant uint&     c   [[buffer(2)]],
    constant uint&     hw  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint chw = c * hw;
    uint ni = gid / chw;
    uint pos = gid % chw;
    // dst layout [N, HW, C]: dst[ni, j, ci] at ni*HW*C + j*C + ci → flat = gid
    uint j  = pos / c;
    uint ci = pos % c;
    uint src_idx = ni * c * hw + ci * hw + j;
    dst[gid] = src[src_idx];
}

// NHWC → NCHW (inverse).
kernel void nhwc_to_nchw_f16(
    device bfloat*     src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant uint&     c   [[buffer(2)]],
    constant uint&     hw  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint chw = c * hw;
    uint ni = gid / chw;
    uint pos = gid % chw;
    // dst layout [N, C, HW]: dst[ni, ci, j] at ni*C*HW + ci*HW + j → flat = gid
    uint ci = pos / hw;
    uint j  = pos % hw;
    uint src_idx = ni * hw * c + j * c + ci;
    dst[gid] = src[src_idx];
}

// fp16 flash attention. Same algorithm as `flash_attention` (online softmax,
// no score-matrix materialisation) but I/O is bfloat-precision. Internal
// accumulators stay fp32 for stability — only the buffer reads/writes cross
// the bfloat boundary.
kernel void flash_attention_f16(
    const device bfloat* Q       [[buffer(0)]],
    const device bfloat* K       [[buffer(1)]],
    const device bfloat* V       [[buffer(2)]],
    device bfloat*       O       [[buffer(3)]],
    constant uint&     L_q     [[buffer(4)]],
    constant uint&     L_kv    [[buffer(5)]],
    constant uint&     D       [[buffer(6)]],
    constant float&    scale   [[buffer(7)]],
    threadgroup float* smem    [[threadgroup(0)]],
    uint               tid     [[thread_position_in_threadgroup]],
    uint               tpg     [[threads_per_threadgroup]],
    uint               gid     [[threadgroup_position_in_grid]]
) {
    uint nh = gid / L_q;
    uint lq = gid % L_q;
    uint q_base = (nh * L_q + lq) * D;
    uint kv_nh_base = nh * L_kv * D;

    threadgroup float* k_row  = smem;
    threadgroup float* v_row  = smem + tpg;
    threadgroup float* reduce = smem + 2u * tpg;

    float q_d = (tid < D) ? float(Q[q_base + tid]) * scale : 0.0;
    float o_d = 0.0;

    threadgroup float m_tg;
    threadgroup float l_tg;
    if (tid == 0) {
        m_tg = -INFINITY;
        l_tg = 0.0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint lk = 0; lk < L_kv; ++lk) {
        if (tid < D) {
            k_row[tid] = float(K[kv_nh_base + lk * D + tid]);
            v_row[tid] = float(V[kv_nh_base + lk * D + tid]);
        } else {
            k_row[tid] = 0.0;
            v_row[tid] = 0.0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        reduce[tid] = q_d * k_row[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tpg / 2u; stride > 0u; stride /= 2u) {
            if (tid < stride) reduce[tid] += reduce[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float s = reduce[0];

        float m_old = m_tg;
        float m_new = max(m_old, s);
        float factor = exp(m_old - m_new);
        float p      = exp(s - m_new);

        if (tid < D) {
            o_d = o_d * factor + p * v_row[tid];
        }
        // Every thread read m_tg above and thread 0 overwrites it below. With
        // tpg up to 128 (four simdgroups) those do not run in lockstep, so
        // without this barrier thread 0 can clobber m_tg before another
        // simdgroup has read it — a rare, data-dependent wrong answer.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            l_tg = l_tg * factor + p;
            m_tg = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < D) {
        O[q_base + tid] = bfloat(o_d / l_tg);
    }
}

// ---------------------------------------------------------------------------
// Tiled flash attention — bf16 storage, f32 math, simdgroup MMA.
//
// Replaces the one-threadgroup-per-query kernel above, whose cost model falls
// apart at video sequence lengths: it re-reads all of K and V once per query
// (L_q x L_kv x D x 2 bytes of traffic) and runs a log2(D)-step tree reduction
// with a barrier at every step for every single (query, kv) pair.
//
// This version:
//   * tiles queries FA_BM at a time, so each K/V tile is loaded once and
//     amortised over 32 queries instead of being re-read per query;
//   * computes QK^T and PV with simdgroup_matrix MMA rather than scalar
//     reductions, removing the barrier storm entirely (4 barriers per KV
//     tile, not ~9 per KV element);
//   * keeps the online softmax statistics in f32, matching the numerics of
//     the scalar kernel — which stays as the correctness oracle.
//
// Layout matches the scalar kernel: Q/K/V/O are [N, H, L, D], head-contiguous.
//
// Threadgroup: 128 threads = FA_SG simdgroups; simdgroup `sg` owns query rows
// [8*sg, 8*sg+8) of the block. D is a template parameter so the fragment
// arrays stay in registers and every loop over the head dim unrolls — a
// runtime D would force `q_frag[dk]` into a dynamically indexed array and
// spill it to device memory.
//
// Threadgroup memory (floats), total 32*D + 864:
//   [0,        32*D)  `tile` — Q staging, then aliased as K|V tiles, then O
//                     staging on the way out. Q is read into registers and a
//                     barrier taken before the region is reused.
//   [32*D,     +512)  `ss`   — the FA_BM x FA_BN score tile
//   [.,        +96 )  per-row online-softmax state: m, l, rescale
//   [.,        +256)  `rs`   — per-simdgroup 8x8 diagonal scratch
// At D=128 that is 19,840 bytes, inside the 32 KB threadgroup limit.
// ---------------------------------------------------------------------------

// Tile sizes. BN=16 was measured and is worse — 1.31 TF/s against 1.58 at
// BN=32 — so this kernel is limited by tile reuse, not occupancy, even though
// at D=128 it uses 27.4 KB of a 32 KB threadgroup budget (1.17 threadgroups
// per core). Growing BM or BN further needs the K|V staging gone first: it
// shares a 16 KB region with the f32 output staging, and BN=64 alone would
// need 32 KB for K|V.
#define FA_BM 32u   // queries per threadgroup
#define FA_BN 32u   // kv positions per tile (tiled kernel)
// The split kernel reads K/V straight from device memory, so its traversal
// block is not bounded by a staging buffer — only by the score tile, which is
// 2*FA_BM*FA_BNS floats. A wider block amortises the softmax and its barriers
// over more work, which is why Metal FlashAttention runs 80-128 here against
// the 32 a staged kernel can afford.
#define FA_BNS 64u  // kv positions per tile (split kernel)
#define FA_SG 4u    // simdgroups per threadgroup (FA_BM / 8)
#define FA_TPG 128u // threads per threadgroup (FA_SG * 32)

typedef simdgroup_matrix<bfloat, 8, 8> simdgroup_bfloat8x8;

template<uint D>
void flash_attention_tiled_impl(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device bfloat*       O,
    uint L_q, uint L_kv, float scale,
    threadgroup float* smem,
    uint tid, uint sgid, uint gid)
{
    constexpr uint NDK = D / 8u;   // 8-column fragments spanning the head dim

    const uint n_qb = (L_q + FA_BM - 1u) / FA_BM;
    const uint nh   = gid / n_qb;
    const uint qb   = gid % n_qb;
    const uint q0   = qb * FA_BM;

    // Threadgroup layout. Region A is addressed as bfloat while it holds the
    // Q / K / V tiles and as float when it stages the output on the way out;
    // sized by the larger of those (FA_BM*D floats == 2*FA_BN*D bfloats).
    threadgroup bfloat* tile = (threadgroup bfloat*)smem;   // Q tile, then K|V
    threadgroup bfloat* ks   = tile;                        // FA_BN*D bfloat
    threadgroup bfloat* vs   = tile + FA_BN * D;            // FA_BN*D bfloat
    threadgroup float*  ostg = smem;                        // FA_BM*D float
    threadgroup float*  ss   = smem + FA_BM * D;            // FA_BM*FA_BN float
    threadgroup bfloat* ps   = (threadgroup bfloat*)(ss + FA_BM * FA_BN);
    threadgroup float*  mrow = ss + FA_BM * FA_BN + (FA_BM * FA_BN) / 2u;
    threadgroup float*  lrow = mrow + FA_BM;
    threadgroup float*  rrow = lrow + FA_BM;
    threadgroup float*  rs   = rrow + FA_BM;                // FA_SG*64 float

    const uint q_nh_base  = nh * L_q  * D;
    const uint kv_nh_base = nh * L_kv * D;
    const uint r0 = sgid * 8u;

    // Q staging is a straight bf16 copy — no dtype conversion, and no scaling
    // either: the 1/sqrt(d) factor is folded into the softmax, which already
    // touches every score.
    for (uint i = tid; i < FA_BM * D; i += FA_TPG) {
        uint r = i / D, c = i % D;
        uint gq = q0 + r;
        tile[i] = (gq < L_q) ? Q[q_nh_base + gq * D + c] : bfloat(0.0f);
    }
    if (tid < FA_BM) { mrow[tid] = -INFINITY; lrow[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Inputs are bf16 fragments; accumulators stay f32. bf16 carries f32's
    // exponent range, so unlike an IEEE-half MMA this cannot overflow on
    // large activations — the reason the whole stack stores bf16.
    simdgroup_bfloat8x8 q_frag[NDK];
    simdgroup_float8x8  o_frag[NDK];
    for (uint dk = 0; dk < NDK; ++dk) {
        simdgroup_load(q_frag[dk], tile + r0 * D + dk * 8u, D);
        o_frag[dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    // Q now lives in registers; the staging region is free for K/V.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kv0 = 0; kv0 < L_kv; kv0 += FA_BN) {
        for (uint i = tid; i < FA_BN * D; i += FA_TPG) {
            uint r = i / D, c = i % D;
            uint gk = kv0 + r;
            bool ok = gk < L_kv;
            ks[i] = ok ? K[kv_nh_base + gk * D + c] : bfloat(0.0f);
            vs[i] = ok ? V[kv_nh_base + gk * D + c] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T. The (dk, j) tile of K^T is the (j, dk) tile of K read
        // back transposed, which simdgroup_load does natively.
        for (uint j = 0; j < FA_BN / 8u; ++j) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint dk = 0; dk < NDK; ++dk) {
                simdgroup_bfloat8x8 kf;
                simdgroup_load(kf, ks + (j * 8u) * D + dk * 8u, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, q_frag[dk], kf, acc);
            }
            simdgroup_store(acc, ss + r0 * FA_BN + j * 8u, FA_BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over this tile's scores, one thread per query row.
        // Emits P as bf16 for the PV matmul while keeping the running
        // statistics in f32.
        // Same all-threads softmax as the split kernel: FA_TPG / FA_BM lanes
        // per row rather than one thread per row with the rest idle.
        {
            const uint per_row = FA_TPG / FA_BM;      // 4 at 128 threads
            const uint row  = tid / per_row;
            const uint lane = tid % per_row;
            const uint span = FA_BN / per_row;
            const uint c0   = lane * span;
            threadgroup float*  rowp  = ss + row * FA_BN;
            threadgroup bfloat* prowp = ps + row * FA_BN;

            float m_old = mrow[row];
            float m_loc = m_old;
            for (uint j = c0; j < c0 + span; ++j) {
                if (kv0 + j < L_kv) m_loc = max(m_loc, rowp[j] * scale);
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            const float m_new = m_loc;

            // exp(-inf - -inf) is NaN; on the first tile the running max is
            // still -inf and contributes nothing, so pin the factor to 0.
            const float factor = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float lsum = 0.0f;
            for (uint j = c0; j < c0 + span; ++j) {
                float p = (kv0 + j < L_kv) ? exp(rowp[j] * scale - m_new) : 0.0f;
                prowp[j] = bfloat(p);
                lsum += p;
            }
            lsum += simd_shuffle_xor(lsum, 1u);
            lsum += simd_shuffle_xor(lsum, 2u);

            if (lane == 0u) {
                mrow[row] = m_new;
                lrow[row] = lrow[row] * factor + lsum;
                rrow[row] = factor;
            }
        }
        for (uint i = tid; i < FA_SG * 64u; i += FA_TPG) rs[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The running output needs a *per-row* rescale, which a simdgroup
        // matrix cannot express elementwise — but diag(factor) @ O does
        // exactly that, and rides the same MMA path.
        if (tid < FA_BM) {
            uint sg = tid / 8u, r = tid % 8u;
            rs[sg * 64u + r * 8u + r] = rrow[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 rf;
        simdgroup_load(rf, rs + sgid * 64u, 8);
        for (uint dk = 0; dk < NDK; ++dk) {
            simdgroup_float8x8 tmp;
            simdgroup_multiply(tmp, rf, o_frag[dk]);
            o_frag[dk] = tmp;
        }
        // NOTE: hoisting `pf` out of the dk loop (it depends only on j) was
        // tried to cut 64 redundant threadgroup loads per tile per simdgroup.
        // It measured ~11% *slower*: at D=128 the 16 q_frag + 16 o_frag
        // fragments already sit near the register limit, and four more spill.
        // This kernel is register bound, not operand-load bound.
        for (uint dk = 0; dk < NDK; ++dk) {
            for (uint j = 0; j < FA_BN / 8u; ++j) {
                simdgroup_bfloat8x8 pf, vf;
                simdgroup_load(pf, ps + r0 * FA_BN + j * 8u, FA_BN);
                simdgroup_load(vf, vs + (j * 8u) * D + dk * 8u, D);
                simdgroup_multiply_accumulate(o_frag[dk], pf, vf, o_frag[dk]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalise by the softmax denominator, same diagonal-matrix trick.
    for (uint i = tid; i < FA_SG * 64u; i += FA_TPG) rs[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FA_BM) {
        uint sg = tid / 8u, r = tid % 8u;
        float l = lrow[tid];
        rs[sg * 64u + r * 8u + r] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 lf;
    simdgroup_load(lf, rs + sgid * 64u, 8);
    for (uint dk = 0; dk < NDK; ++dk) {
        simdgroup_float8x8 tmp;
        simdgroup_multiply(tmp, lf, o_frag[dk]);
        simdgroup_store(tmp, ostg + r0 * D + dk * 8u, D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < FA_BM * D; i += FA_TPG) {
        uint r = i / D, c = i % D;
        uint gq = q0 + r;
        if (gq < L_q) O[q_nh_base + gq * D + c] = bfloat(ostg[i]);
    }
}

#define FA_TILED_KERNEL(NAME, DVAL)                                  \
kernel void NAME(                                                    \
    const device bfloat* Q   [[buffer(0)]],                          \
    const device bfloat* K   [[buffer(1)]],                          \
    const device bfloat* V   [[buffer(2)]],                          \
    device bfloat*       O   [[buffer(3)]],                          \
    constant uint&    L_q    [[buffer(4)]],                          \
    constant uint&    L_kv   [[buffer(5)]],                          \
    constant float&   scale  [[buffer(6)]],                          \
    threadgroup float* smem  [[threadgroup(0)]],                     \
    uint tid  [[thread_position_in_threadgroup]],                    \
    uint sgid [[simdgroup_index_in_threadgroup]],                    \
    uint gid  [[threadgroup_position_in_grid]]                       \
) {                                                                  \
    flash_attention_tiled_impl<DVAL>(                                \
        Q, K, V, O, L_q, L_kv, scale, smem, tid, sgid, gid);         \
}

// ---------------------------------------------------------------------------
// Head-dim-split variant, for large D.
//
// The kernel above keeps 2*(D/8) simdgroup fragments live per simdgroup —
// q_frag plus the o_frag accumulator. At D=128 that is 32 fragments, past the
// spill boundary: sweeping (h, d) at constant h*d shows d=64 (16 fragments)
// and d=32 (8) both plateau near 1180 GF/s while d=128 collapses to ~708.
//
// This variant halves the fragment count by splitting the head dim across
// simdgroup *pairs*: 8 simdgroups of 256 threads, where simdgroup `sg` owns
// row block `sg/2` and head-dim half `sg%2`, giving (D/16) fragments each for
// q_frag and o_frag — 8+8 at D=128.
//
// Only the score matmul needs combining: each half produces a partial
// Q·K^T over its own columns, summed in threadgroup memory. The PV
// accumulation needs no reduction at all, because each simdgroup already owns
// a disjoint set of output columns.
// ---------------------------------------------------------------------------

#define FA_SG2  8u    // simdgroups per threadgroup (FA_BM/8 row blocks x 2 halves)
#define FA_TPG2 256u  // threads per threadgroup (FA_SG2 * 32)

template<uint D>
void flash_attention_split_impl(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device bfloat*       O,
    uint L_q, uint L_kv, uint kv_rows, float scale,
    threadgroup float* smem,
    uint tid, uint sgid, uint gid)
{
    constexpr uint DH  = D / 2u;    // head-dim columns owned by one simdgroup
    constexpr uint NDH = DH / 8u;   // fragments spanning that half

    const uint n_qb = (L_q + FA_BM - 1u) / FA_BM;
    const uint nh   = gid / n_qb;
    const uint qb   = gid % n_qb;
    const uint q0   = qb * FA_BM;

    const uint rb = sgid / 2u;      // row block owned by this simdgroup
    const uint dh = sgid % 2u;      // head-dim half owned by this simdgroup
    const uint r0 = rb * 8u;
    const uint c0 = dh * DH;

    // Region A holds the Q tile (FA_BM*D bfloat) and later an 8 x D f32
    // output slab; sized by the larger, which is the Q tile.
    threadgroup bfloat* tile = (threadgroup bfloat*)smem;   // Q tile
    threadgroup float*  ostg = smem;                        // 8*D float slab
    threadgroup float*  ss   = smem + (FA_BM * D) / 2u;     // 2*FA_BM*FA_BNS float
    threadgroup bfloat* ps   = (threadgroup bfloat*)(ss + 2u * FA_BM * FA_BNS);
    threadgroup float*  mrow = ss + 2u * FA_BM * FA_BNS + (FA_BM * FA_BNS) / 2u;
    threadgroup float*  lrow = mrow + FA_BM;
    threadgroup float*  rrow = lrow + FA_BM;
    // The diagonal-matrix scratch this kernel used to rescale O is gone: the
    // rescale is now a per-lane scalar multiply.

    // The row of an 8x8 fragment this lane owns, per MLX's steel GEMM mapping
    // (verified by `simdgroup_fragment_layout_matches_mlx`). A lane holds one
    // row and two adjacent columns, which is what makes a per-row rescale a
    // plain multiply instead of a diagonal-matrix MMA.
    const uint frag_lane = tid % 32u;
    const uint frag_qid  = frag_lane / 4u;
    const uint frag_row  = (frag_qid & 4u) + ((frag_lane / 2u) % 4u);

    const uint q_nh_base  = nh * L_q  * D;
    const uint kv_nh_base = nh * L_kv * D;

    for (uint i = tid; i < FA_BM * D; i += FA_TPG2) {
        uint r = i / D, c = i % D;
        uint gq = q0 + r;
        tile[i] = (gq < L_q) ? Q[q_nh_base + gq * D + c] : bfloat(0.0f);
    }
    if (tid < FA_BM) { mrow[tid] = -INFINITY; lrow[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_bfloat8x8 q_frag[NDH];
    simdgroup_float8x8  o_frag[NDH];
    for (uint dk = 0; dk < NDH; ++dk) {
        simdgroup_load(q_frag[dk], tile + r0 * D + c0 + dk * 8u, D);
        o_frag[dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K and V are read straight from device memory as simdgroup fragments —
    // no threadgroup staging. The staged version copied FA_BNS*D elements
    // device->threadgroup per tile and then simdgroup_load'd them back out,
    // paying a full round trip plus a barrier for data each fragment reads
    // once. llama.cpp's Metal flash attention does the same thing (direct
    // simdgroup_load from global, no async copy), and the GPU's own cache
    // handles the reuse across simdgroups.
    //
    // Safety: a fragment that starts past L_kv is clamped back onto the last
    // full 8 rows of this head. Its columns are masked to P == 0 by the
    // softmax below, so the values are multiplied away and the clamp only
    // exists to keep the read inside the buffer.
    //
    // This requires L_kv % 8 == 0, which the dispatcher enforces. Clamping a
    // fragment that *straddles* L_kv would slide its live rows down and
    // silently corrupt them — the throughput benchmark cannot see that, and
    // `flash_attention_tiled_matches_scalar_and_cpu` caught it at (33, 17).
    const uint kv_max_base = L_kv - 8u;
    for (uint kv0 = 0; kv0 < L_kv; kv0 += FA_BNS) {
        // Partial S over this simdgroup's head-dim half, into its own buffer.
        for (uint j = 0; j < FA_BNS / 8u; ++j) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const uint kb = min(kv0 + j * 8u, kv_max_base);
            for (uint dk = 0; dk < NDH; ++dk) {
                simdgroup_bfloat8x8 kf;
                simdgroup_load(kf, K + kv_nh_base + kb * D + c0 + dk * 8u,
                               D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, q_frag[dk], kf, acc);
            }
            simdgroup_store(acc, ss + dh * (FA_BM * FA_BNS) + r0 * FA_BNS + j * 8u, FA_BNS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Combine the two halves, and clear the diagonal scratch while every
        // thread is already here — that lets the softmax write its own
        // rescale slot directly and saves a barrier.
        for (uint i = tid; i < FA_BM * FA_BNS; i += FA_TPG2) {
            ss[i] += ss[FA_BM * FA_BNS + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across ALL threads, 8 per query row.
        //
        // This used to run under `if (tid < FA_BM)`: 32 of 256 threads, each
        // walking two serial 32-iteration loops with `exp()`, while the other
        // 224 waited at the barrier — every KV tile, ~358 times per query
        // block. That idle 87.5% is what pinned this kernel near 1.05 TF/s
        // regardless of head dim.
        //
        // FA_BM rows x 8 lanes = 256 = FA_TPG2, and the 8 lanes of a row are
        // consecutive `tid`s, so they always sit inside one simdgroup and the
        // row reductions are shuffles rather than threadgroup traffic.
        {
            const uint row  = tid / 8u;
            const uint lane = tid % 8u;
            const uint span = FA_BNS / 8u;
            const uint c0   = lane * span;
            threadgroup float*  rowp  = ss + row * FA_BNS;
            threadgroup bfloat* prowp = ps + row * FA_BNS;

            float m_old = mrow[row];
            float m_loc = m_old;
            for (uint j = c0; j < c0 + span; ++j) {
                if (kv0 + j < L_kv) m_loc = max(m_loc, rowp[j] * scale);
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
            const float m_new = m_loc;

            // exp(-inf - -inf) is NaN; on the first tile the running max is
            // still -inf and contributes nothing, so pin the factor to 0.
            const float factor = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float lsum = 0.0f;
            for (uint j = c0; j < c0 + span; ++j) {
                float p = (kv0 + j < L_kv) ? exp(rowp[j] * scale - m_new) : 0.0f;
                prowp[j] = bfloat(p);
                lsum += p;
            }
            lsum += simd_shuffle_xor(lsum, 1u);
            lsum += simd_shuffle_xor(lsum, 2u);
            lsum += simd_shuffle_xor(lsum, 4u);

            if (lane == 0u) {
                mrow[row] = m_new;
                lrow[row] = lrow[row] * factor + lsum;
                rrow[row] = factor;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale the running output by this row's softmax correction.
        //
        // This built a diagonal matrix in threadgroup memory and ran
        // diag(factor) @ O as NDH extra MMAs per tile — 8 on top of the 128
        // doing real work, plus zeroing and reloading the scratch every tile.
        // A lane owns exactly one fragment row, so it is a scalar multiply.
        const float row_factor = rrow[r0 + frag_row];
        for (uint dk = 0; dk < NDH; ++dk) {
            o_frag[dk].thread_elements()[0] *= row_factor;
            o_frag[dk].thread_elements()[1] *= row_factor;
        }
        // `pf` is reloaded for every (dk, j) rather than hoisted out of the dk
        // loop, even though it depends only on j — 64 threadgroup loads a tile
        // where 8 would do.
        //
        // That looks wasteful and is not. Hoisting it measured 2.05 -> 1.55
        // TF/s here (three runs, no overlap). The tiled kernel carries the same
        // note from an earlier attempt at NDK=16; this was re-tested after the
        // head-dim split halved the live fragment count to NDH=8, and one more
        // fragment held across the inner loop still spills. The kernel is
        // register bound, so a redundant threadgroup load is cheaper than the
        // spill that removing it causes.
        for (uint dk = 0; dk < NDH; ++dk) {
            for (uint j = 0; j < FA_BNS / 8u; ++j) {
                simdgroup_bfloat8x8 pf, vf;
                const uint vb = min(kv0 + j * 8u, kv_max_base);
                simdgroup_load(pf, ps + r0 * FA_BNS + j * 8u, FA_BNS);
                simdgroup_load(vf, V + kv_nh_base + vb * D + c0 + dk * 8u, D);
                simdgroup_multiply_accumulate(o_frag[dk], pf, vf, o_frag[dk]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final 1/l normalisation, in the same per-lane scalar form.
    const float l_row = lrow[r0 + frag_row];
    const float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    for (uint dk = 0; dk < NDH; ++dk) {
        o_frag[dk].thread_elements()[0] *= inv_l;
        o_frag[dk].thread_elements()[1] *= inv_l;
    }

    // Write out one row block at a time through an 8 x D staging slab rather
    // than a full FA_BM x D one. Staging the whole tile in f32 cost 16 KB of
    // threadgroup memory for the kernel's entire lifetime — memory that is
    // idle until the last instant, and that capped occupancy at 1.17
    // threadgroups per core. The slab is 4 KB and lives in the region the Q
    // tile already owns.
    //
    // The two simdgroups of a row block hold disjoint head-dim halves, so they
    // write the slab concurrently; only the four row blocks serialise, once
    // per threadgroup rather than once per KV tile.
    for (uint b = 0; b < FA_BM / 8u; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rb == b) {
            for (uint dk = 0; dk < NDH; ++dk) {
                simdgroup_store(o_frag[dk], ostg + c0 + dk * 8u, D);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 8u * D; i += FA_TPG2) {
            uint r = i / D, c = i % D;
            uint gq = q0 + b * 8u + r;
            if (gq < L_q) O[q_nh_base + gq * D + c] = bfloat(ostg[i]);
        }
    }
}

// Register-resident flash attention — CORRECT AND SLOWER. Keep it flag-gated.
//
// Measured on M1 Max at 11440 tokens, D=128:
//
//     split (default)          2.07 TF/s
//     reg, FA_BMR=32           0.52 TF/s
//     reg, FA_BMR=64           0.65 TF/s
//
// The idea was sound and is what Metal FlashAttention and llama.cpp describe:
// the split kernel rounds S and P through threadgroup memory — two simdgroups
// each compute half of S over their head-dim half, so combining them needs
// shared memory and P is re-read as fragments, 64 threadgroup loads and three
// barriers a tile. Here each simdgroup owns 8 query rows across the *whole*
// head dim, so S is its own business: accumulated in registers, softmaxed in
// registers, handed straight to the PV matmul. No sharing, one barrier, no P
// traffic.
//
// It loses anyway, and the reason is the trade it cannot avoid: owning the full
// head dim means `o_frag[D/8]` — 16 fragments at D=128 — stays live across the
// entire traversal. That spills, and spilling to device memory costs more than
// the threadgroup round trip it was meant to remove. The split kernel's design
// is the better bargain at this head dim: share S through memory and halve the
// live fragment count.
//
// MFA escapes this with a third blocking dimension along D. At D=128 that is
// precisely what the split kernel already does — it just shares S rather than
// recomputing it per half. So the way past 2.07 TF/s is not this rewrite.
//
// The softmax reduction rides the fragment layout. A lane owns one row and two
// adjacent columns (MLX's mapping, checked by
// `simdgroup_fragment_layout_matches_mlx`), and a row's eight columns sit in
// lanes {L, L+1, L+8, L+9} — so `simd_shuffle_xor` by 1 and by 8 reduces a row
// with no memory at all.
//
// Register budget is the constraint that shapes the rest. `o_frag[D/8]` must
// stay live across the whole traversal (16 fragments at D=128); Q is left in
// threadgroup memory and re-loaded per head-dim step rather than held as
// another 16.
#define FA_BMR 32u   // queries per threadgroup
// KV positions per tile. Swept at D=128, 11440 tokens with FA_NREG=6:
//
//     8 -> 1.86   16 -> 2.79   24 -> 2.39   32 -> 2.60   48 -> 2.46   64 -> 2.71
//
// Notably *against* Metal FlashAttention's 80-128 guidance — this kernel keeps
// its scores in registers, so a wider tile buys no reuse and costs `FA_BNR / 8`
// live score fragments. The optimum is where that pressure and the per-tile
// softmax overhead cross, and it had to be measured.
#define FA_BNR 16u   // kv positions per tile
#define FA_TPGR 128u // 4 simdgroups, one 8-row block each
// Output fragments kept in registers; the rest live in a threadgroup arena
// this kernel manages itself (see the spill note in the body). Swept at D=128,
// 11440 tokens on M1 Max — the curve is flat across 4-6 and falls away on both
// sides, which is the whole point of choosing the split by hand:
//
//     1 -> 1.96   2 -> 1.98   3 -> 1.91   4 -> 2.67
//     5 -> 2.71   6 -> 2.75   8 -> 2.41  12 -> 2.10   16 -> spills, 0.65
#define FA_NREG 6u

template<uint D>
void flash_attention_reg_impl(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device bfloat*       O,
    uint L_q, uint L_kv, uint L_valid, float scale,
    threadgroup float* smem,
    uint tid, uint sgid, uint gid)
{
    // L_kv is the per-head row stride of K/V; only the first L_valid rows are
    // keys. Equal for ordinary callers. A caller with a ragged key count pads
    // the stride to a multiple of 8 and passes the true count here, which the
    // P == 0 column mask below then enforces exactly.
    constexpr uint NDK = D / 8u;        // head-dim fragments
    constexpr uint NS  = FA_BNR / 8u;   // score fragments per KV tile

    const uint n_qb = (L_q + FA_BMR - 1u) / FA_BMR;
    const uint nh   = gid / n_qb;
    const uint qb   = gid % n_qb;
    const uint q0   = qb * FA_BMR;

    // Region A: the Q tile as bfloat, then an 8 x D f32 slab on the way out.
    threadgroup bfloat* qtile = (threadgroup bfloat*)smem;
    threadgroup float*  ostg  = smem;

    const uint q_nh_base  = nh * L_q  * D;
    const uint kv_nh_base = nh * L_kv * D;
    const uint r0 = sgid * 8u;          // this simdgroup's first query row

    // This lane's (row, first column) inside an 8x8 fragment.
    const uint lane = tid % 32u;
    const uint qid  = lane / 4u;
    const uint frow = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fcol = (qid & 2u) * 2u + (lane % 2u) * 2u;

    for (uint i = tid; i < FA_BMR * D; i += FA_TPGR) {
        uint r = i / D, c = i % D;
        uint gq = q0 + r;
        qtile[i] = (gq < L_q) ? Q[q_nh_base + gq * D + c] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hand-managed spilling.
    //
    // Owning the full head dim needs NDK=16 accumulator fragments live across
    // the traversal, and the compiler's answer to that is to spill them to
    // device memory — which is what made the first version of this kernel 3x
    // slower than the split one. So only FA_NREG stay in registers and the rest
    // go to a threadgroup arena, explicitly: loaded once per head-dim step,
    // accumulated over the whole KV tile, stored once. Threadgroup memory is
    // far closer than the stack the compiler would have used, and the traffic
    // is 8 loads and 8 stores a tile instead of whatever spill code it emits.
    simdgroup_float8x8 o_frag[FA_NREG];
    for (uint dk = 0; dk < FA_NREG; ++dk) {
        o_frag[dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    // Arena: (NDK - FA_NREG) fragments per simdgroup, 64 floats each.
    threadgroup float* arena =
        smem + (FA_BMR * D) / 2u + sgid * (NDK - FA_NREG) * 64u;
    for (uint i = tid % 32u; i < (NDK - FA_NREG) * 64u; i += 32u) {
        arena[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Running softmax statistics for this lane's row. Every lane of a row holds
    // the same values once the shuffles below have run.
    float m_run = -INFINITY;
    float l_run = 0.0f;

    // Fragments starting past L_kv are clamped onto the last full 8 rows; their
    // columns are masked to P == 0, so the values are multiplied away. Needs
    // L_kv % 8 == 0, which the dispatcher enforces.
    const uint kv_max_base = L_kv - 8u;

    for (uint kv0 = 0; kv0 < L_valid; kv0 += FA_BNR) {
        simdgroup_float8x8 s_frag[NS];
        for (uint j = 0; j < NS; ++j) {
            s_frag[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        // dk outermost so Q is fetched once per head-dim step, not once per
        // (step, score fragment).
        for (uint dk = 0; dk < NDK; ++dk) {
            simdgroup_bfloat8x8 qf;
            simdgroup_load(qf, qtile + r0 * D + dk * 8u, D);
            for (uint j = 0; j < NS; ++j) {
                const uint kb = min(kv0 + j * 8u, kv_max_base);
                simdgroup_bfloat8x8 kf;
                simdgroup_load(kf, K + kv_nh_base + kb * D + dk * 8u,
                               D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_frag[j], qf, kf, s_frag[j]);
            }
        }

        // Row max, in registers.
        float m_loc = m_run;
        for (uint j = 0; j < NS; ++j) {
            const uint gc = kv0 + j * 8u + fcol;
            const float e0 = s_frag[j].thread_elements()[0] * scale;
            const float e1 = s_frag[j].thread_elements()[1] * scale;
            if (gc + 0u < L_valid) m_loc = max(m_loc, e0);
            if (gc + 1u < L_valid) m_loc = max(m_loc, e1);
        }
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 8u));
        const float m_new = m_loc;

        // exp(-inf - -inf) is NaN; on the first tile the running max carries
        // nothing, so pin the correction to 0.
        const float factor = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);

        // P, held as two floats per lane per fragment rather than as bfloat
        // fragments — that keeps only `s_frag` and `o_frag` live here.
        float pv[NS][2];
        float lsum = 0.0f;
        for (uint j = 0; j < NS; ++j) {
            const uint gc = kv0 + j * 8u + fcol;
            const float e0 = s_frag[j].thread_elements()[0] * scale;
            const float e1 = s_frag[j].thread_elements()[1] * scale;
            pv[j][0] = (gc + 0u < L_valid) ? exp(e0 - m_new) : 0.0f;
            pv[j][1] = (gc + 1u < L_valid) ? exp(e1 - m_new) : 0.0f;
            lsum += pv[j][0] + pv[j][1];
        }
        lsum += simd_shuffle_xor(lsum, 1u);
        lsum += simd_shuffle_xor(lsum, 8u);

        m_run = m_new;
        l_run = l_run * factor + lsum;

        // Head-dim step outermost so an arena fragment is touched once per
        // tile rather than once per (tile, score fragment).
        for (uint dk = 0; dk < NDK; ++dk) {
            const bool resident = dk < FA_NREG;
            simdgroup_float8x8 acc;
            if (resident) {
                acc = o_frag[dk];
            } else {
                // The store at the end of the previous tile has to be visible
                // to this load. Both are simdgroup-scoped and the arena is
                // private to this simdgroup, so a simdgroup_barrier orders them
                // without any cross-simdgroup synchronisation.
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(acc, arena + (dk - FA_NREG) * 64u, 8);
            }
            acc.thread_elements()[0] *= factor;
            acc.thread_elements()[1] *= factor;
            for (uint j = 0; j < NS; ++j) {
                simdgroup_bfloat8x8 pf;
                pf.thread_elements()[0] = bfloat(pv[j][0]);
                pf.thread_elements()[1] = bfloat(pv[j][1]);
                const uint vb = min(kv0 + j * 8u, kv_max_base);
                simdgroup_bfloat8x8 vf;
                simdgroup_load(vf, V + kv_nh_base + vb * D + dk * 8u, D);
                simdgroup_multiply_accumulate(acc, pf, vf, acc);
            }
            if (resident) {
                o_frag[dk] = acc;
            } else {
                simdgroup_store(acc, arena + (dk - FA_NREG) * 64u, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint dk = 0; dk < FA_NREG; ++dk) {
        o_frag[dk].thread_elements()[0] *= inv_l;
        o_frag[dk].thread_elements()[1] *= inv_l;
    }

    // One 8-row block at a time through the slab that region A already owns.
    // The arena sits past region A, so writing the slab does not disturb it.
    for (uint b = 0; b < FA_BMR / 8u; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == b) {
            for (uint dk = 0; dk < NDK; ++dk) {
                if (dk < FA_NREG) {
                    simdgroup_store(o_frag[dk], ostg + dk * 8u, D);
                } else {
                    simdgroup_float8x8 acc;
                    simdgroup_load(acc, arena + (dk - FA_NREG) * 64u, 8);
                    acc.thread_elements()[0] *= inv_l;
                    acc.thread_elements()[1] *= inv_l;
                    simdgroup_store(acc, ostg + dk * 8u, D);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 8u * D; i += FA_TPGR) {
            uint r = i / D, c = i % D;
            uint gq = q0 + b * 8u + r;
            if (gq < L_q) O[q_nh_base + gq * D + c] = bfloat(ostg[i]);
        }
    }
}

#define FA_REG_KERNEL(NAME, DVAL)                                    \
kernel void NAME(                                                    \
    const device bfloat* Q   [[buffer(0)]],                          \
    const device bfloat* K   [[buffer(1)]],                          \
    const device bfloat* V   [[buffer(2)]],                          \
    device bfloat*       O   [[buffer(3)]],                          \
    constant uint&    L_q    [[buffer(4)]],                          \
    constant uint&    L_kv   [[buffer(5)]],                          \
    constant float&   scale  [[buffer(6)]],                          \
    constant uint&    L_valid [[buffer(8)]],                         \
    threadgroup float* smem  [[threadgroup(0)]],                     \
    uint tid  [[thread_position_in_threadgroup]],                    \
    uint sgid [[simdgroup_index_in_threadgroup]],                    \
    uint gid  [[threadgroup_position_in_grid]]                       \
) {                                                                  \
    flash_attention_reg_impl<DVAL>(                                  \
        Q, K, V, O, L_q, L_kv, L_valid, scale, smem, tid, sgid, gid);\
}

// Next-gen Apple7 FlashAttention (half8x8 MMA, float32 accumulation, ZERO
// spill arena, 12 KB smem at D=128). Supports BOTH bfloat and half I/O,
// arbitrary ragged L_q / L_kv / L_valid >= 1, native GQA (n_q_heads / n_kv_heads),
// and built-in full / causal / hybrid-prefix-causal masking with early KV exit.
template<typename InT, uint D>
void flash_attention_fast_impl(
    const device InT* Q,
    const device InT* K,
    const device InT* V,
    device InT*       O,
    uint L_q, uint L_kv, float scale_log2, uint L_valid,
    uint n_q_heads, uint n_kv_heads, uint mask_mode, uint prefix_len,
    threadgroup float* smem,
    uint tid, uint sgid, uint gid)
{
    constexpr uint NDK = D / 8u;
    constexpr uint BMR = 32u;
    constexpr uint BNR = 16u;
    constexpr uint NS  = 2u;

    const uint n_qb = (L_q + BMR - 1u) / BMR;
    const uint nh   = gid / n_qb;
    const uint qb   = gid % n_qb;
    const uint q0   = qb * BMR;
    const uint batch_idx = nh / n_q_heads;
    const uint qh_idx    = nh % n_q_heads;
    const uint nrep      = n_q_heads / n_kv_heads;
    const uint nh_kv     = batch_idx * n_kv_heads + (qh_idx / nrep);

    const ulong q_base  = ulong(nh)    * L_q  * D;
    const ulong kv_base = ulong(nh_kv) * L_kv * D;
    const uint r0 = sgid * 8u;

    const uint lane = tid & 31u;
    const uint qid  = lane >> 2u;
    const uint frow = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fcol = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const uint gq_lane = q0 + r0 + frow;

    threadgroup half* qtile  = (threadgroup half*)smem;
    threadgroup half* kvtile = qtile + BMR * D;

    for (uint i = tid * 4u; i < BMR * D; i += 512u) {
        uint r = i / D, c = i % D;
        uint gq = q0 + r;
        *(threadgroup half4*)(qtile + i) =
            (gq < L_q) ? load_as_half4(Q + q_base + ulong(gq) * D + c) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_frag[NDK];
    #pragma unroll
    for (uint dk = 0; dk < NDK; ++dk) {
        o_frag[dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    uint kv_end = L_valid;
    if (mask_mode == 1u) {
        kv_end = min(L_valid, q0 + BMR);
    } else if (mask_mode == 2u && (q0 + BMR) <= prefix_len) {
        kv_end = min(L_valid, q0 + BMR);
    }

    for (uint kv0 = 0; kv0 < kv_end; kv0 += BNR) {
        for (uint i = tid * 4u; i < BNR * D; i += 512u) {
            uint r = i / D, c = i % D;
            uint gk = kv0 + r;
            *(threadgroup half4*)(kvtile + i) =
                (gk < L_valid) ? load_as_half4(K + kv_base + ulong(gk) * D + c) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_frag[NS];
        s_frag[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_frag[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            simdgroup_half8x8 qf, kf0, kf1;
            simdgroup_load(qf, qtile + r0 * D + dk * 8u, D);
            simdgroup_load(kf0, kvtile + 0u * D + dk * 8u, D, ulong2(0, 0), true);
            simdgroup_load(kf1, kvtile + 8u * D + dk * 8u, D, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_frag[0], qf, kf0, s_frag[0]);
            simdgroup_multiply_accumulate(s_frag[1], qf, kf1, s_frag[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid * 4u; i < BNR * D; i += 512u) {
            uint r = i / D, c = i % D;
            uint gk = kv0 + r;
            *(threadgroup half4*)(kvtile + i) =
                (gk < L_valid) ? load_as_half4(V + kv_base + ulong(gk) * D + c) : half4(0.0h);
        }

        float m_loc = m_run;
        #pragma unroll
        for (uint j = 0; j < NS; ++j) {
            const uint gc = kv0 + j * 8u + fcol;
            const bool v0 = (gc < L_valid) && (mask_mode == 0u || (mask_mode == 1u ? (gc <= gq_lane) : (gq_lane >= prefix_len || gc <= gq_lane)));
            const bool v1 = (gc + 1u < L_valid) && (mask_mode == 0u || (mask_mode == 1u ? (gc + 1u <= gq_lane) : (gq_lane >= prefix_len || gc + 1u <= gq_lane)));
            if (v0) m_loc = max(m_loc, s_frag[j].thread_elements()[0] * scale_log2);
            if (v1) m_loc = max(m_loc, s_frag[j].thread_elements()[1] * scale_log2);
        }
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 8u));
        const float factor = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_loc);

        simdgroup_half8x8 pf[NS];
        float lsum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < NS; ++j) {
            const uint gc = kv0 + j * 8u + fcol;
            const bool v0 = (gc < L_valid) && (mask_mode == 0u || (mask_mode == 1u ? (gc <= gq_lane) : (gq_lane >= prefix_len || gc <= gq_lane)));
            const bool v1 = (gc + 1u < L_valid) && (mask_mode == 0u || (mask_mode == 1u ? (gc + 1u <= gq_lane) : (gq_lane >= prefix_len || gc + 1u <= gq_lane)));
            const float p0 = v0 ? exp2(s_frag[j].thread_elements()[0] * scale_log2 - m_loc) : 0.0f;
            const float p1 = v1 ? exp2(s_frag[j].thread_elements()[1] * scale_log2 - m_loc) : 0.0f;
            pf[j].thread_elements()[0] = half(p0);
            pf[j].thread_elements()[1] = half(p1);
            lsum += p0 + p1;
        }
        lsum += simd_shuffle_xor(lsum, 1u);
        lsum += simd_shuffle_xor(lsum, 8u);
        m_run = m_loc;
        l_run = l_run * factor + lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            o_frag[dk].thread_elements()[0] *= factor;
            o_frag[dk].thread_elements()[1] *= factor;
            simdgroup_half8x8 vf0, vf1;
            simdgroup_load(vf0, kvtile + 0u * D + dk * 8u, D);
            simdgroup_load(vf1, kvtile + 8u * D + dk * 8u, D);
            simdgroup_multiply_accumulate(o_frag[dk], pf[0], vf0, o_frag[dk]);
            simdgroup_multiply_accumulate(o_frag[dk], pf[1], vf1, o_frag[dk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    if (gq_lane < L_q) {
        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            const uint gc = dk * 8u + fcol;
            O[q_base + ulong(gq_lane) * D + gc]      = InT(o_frag[dk].thread_elements()[0] * inv_l);
            O[q_base + ulong(gq_lane) * D + gc + 1u] = InT(o_frag[dk].thread_elements()[1] * inv_l);
        }
    }
}

#define FA_FAST_KERNEL(NAME, T, DVAL)                                    \
kernel void NAME(                                                        \
    const device T* Q        [[buffer(0)]],                              \
    const device T* K        [[buffer(1)]],                              \
    const device T* V        [[buffer(2)]],                              \
    device T*       O        [[buffer(3)]],                              \
    constant uint&  L_q      [[buffer(4)]],                              \
    constant uint&  L_kv     [[buffer(5)]],                              \
    constant float& sc_log2  [[buffer(6)]],                              \
    constant uint&  L_valid  [[buffer(7)]],                              \
    constant uint&  n_qh     [[buffer(8)]],                              \
    constant uint&  n_kvh    [[buffer(9)]],                              \
    constant uint&  mask_m   [[buffer(10)]],                             \
    constant uint&  pref_len [[buffer(11)]],                             \
    threadgroup float* smem  [[threadgroup(0)]],                         \
    uint tid  [[thread_position_in_threadgroup]],                        \
    uint sgid [[simdgroup_index_in_threadgroup]],                        \
    uint gid  [[threadgroup_position_in_grid]]                           \
) {                                                                      \
    flash_attention_fast_impl<T, DVAL>(                                  \
        Q, K, V, O, L_q, L_kv, sc_log2, L_valid,                         \
        n_qh, n_kvh, mask_m, pref_len, smem, tid, sgid, gid);            \
}

FA_FAST_KERNEL(flash_attention_fast_bf16_d32,  bfloat, 32)
FA_FAST_KERNEL(flash_attention_fast_bf16_d64,  bfloat, 64)
FA_FAST_KERNEL(flash_attention_fast_bf16_d96,  bfloat, 96)
FA_FAST_KERNEL(flash_attention_fast_bf16_d128, bfloat, 128)
FA_FAST_KERNEL(flash_attention_fast_h16_d32,   half,   32)
FA_FAST_KERNEL(flash_attention_fast_h16_d64,   half,   64)
FA_FAST_KERNEL(flash_attention_fast_h16_d96,   half,   96)
FA_FAST_KERNEL(flash_attention_fast_h16_d128,  half,   128)

// Zero-permute strided D=64 FlashAttention (half8x8 MMA -> f32 accum).
// Reads Q/K/V and writes O directly using arbitrary row/head/batch strides
// (e.g., fused [N, L, 3*H*D] QKV for self-attn, or [N, L_q, H*D] Q + [N, H, L_kv, D]
// cached K/V for cross-attn), eliminating all 420 attention permutes/step in SDXL.
// Separate bank-conflict-free ktile & vtile (LD=72, 9 KB total smem) cut
// threadgroup barriers per KV tile from 4 down to 2.
struct StridedFaParams {
    uint  L_q;
    uint  L_kv;
    float scale_log2;
    uint  n_heads;
    uint  q_row_s;
    uint  q_head_s;
    uint  q_batch_s;
    uint  k_row_s;
    uint  k_head_s;
    uint  k_batch_s;
    uint  v_row_s;
    uint  v_head_s;
    uint  v_batch_s;
    uint  o_row_s;
    uint  o_head_s;
    uint  o_batch_s;
};

template<typename InT>
void flash_attention_strided_d64_impl(
    const device InT* Q,
    const device InT* K,
    const device InT* V,
    device InT*       O,
    constant StridedFaParams& p,
    threadgroup half* smem,
    uint tid, uint sgid, uint gid
) {
    constexpr uint D   = 64u;
    constexpr uint NDK = 8u;
    constexpr uint BMR = 32u;
    constexpr uint BNR = 16u;
    constexpr uint NS  = 2u;
    constexpr uint LD  = 72u; // 64 + 8 padding: 16-byte aligned rows, zero bank conflicts

    threadgroup half* qtile = smem;
    threadgroup half* ktile = qtile + BMR * LD;
    threadgroup half* vtile = ktile + BNR * LD;

    const uint L_q = p.L_q;
    const uint L_kv = p.L_kv;
    const float scale_log2 = p.scale_log2;
    const uint n_qb = (L_q + BMR - 1u) / BMR;
    const uint nh   = gid / n_qb;
    const uint qb   = gid % n_qb;
    const uint q0   = qb * BMR;
    const uint batch_idx = nh / p.n_heads;
    const uint qh_idx    = nh % p.n_heads;

    const ulong q_base = ulong(batch_idx) * p.q_batch_s + ulong(qh_idx) * p.q_head_s;
    const ulong k_base = ulong(batch_idx) * p.k_batch_s + ulong(qh_idx) * p.k_head_s;
    const ulong v_base = ulong(batch_idx) * p.v_batch_s + ulong(qh_idx) * p.v_head_s;
    const ulong o_base = ulong(batch_idx) * p.o_batch_s + ulong(qh_idx) * p.o_head_s;
    const uint r0 = sgid * 8u;

    const uint lane = tid & 31u;
    const uint qid  = lane >> 2u;
    const uint frow = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fcol = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const uint gq_lane = q0 + r0 + frow;

    #pragma unroll
    for (uint i = tid * 4u; i < BMR * D; i += 512u) {
        uint r = i >> 6u;
        uint c = i & 63u;
        uint gq = q0 + r;
        *(threadgroup half4*)(qtile + r * LD + c) =
            (gq < L_q) ? load_as_half4(Q + q_base + ulong(gq) * p.q_row_s + c) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_frag[NDK];
    #pragma unroll
    for (uint dk = 0; dk < NDK; ++dk) {
        o_frag[dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint kv0 = 0; kv0 < L_kv; kv0 += BNR) {
        #pragma unroll
        for (uint i = tid * 4u; i < BNR * D; i += 512u) {
            uint r = i >> 6u;
            uint c = i & 63u;
            uint gk = kv0 + r;
            bool ok = gk < L_kv;
            *(threadgroup half4*)(ktile + r * LD + c) =
                ok ? load_as_half4(K + k_base + ulong(gk) * p.k_row_s + c) : half4(0.0h);
            *(threadgroup half4*)(vtile + r * LD + c) =
                ok ? load_as_half4(V + v_base + ulong(gk) * p.v_row_s + c) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_frag[NS];
        s_frag[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_frag[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            simdgroup_half8x8 qf, kf0, kf1;
            simdgroup_load(qf,  qtile + r0 * LD + dk * 8u, LD);
            simdgroup_load(kf0, ktile + 0u * LD + dk * 8u, LD, ulong2(0, 0), true);
            simdgroup_load(kf1, ktile + 8u * LD + dk * 8u, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_frag[0], qf, kf0, s_frag[0]);
            simdgroup_multiply_accumulate(s_frag[1], qf, kf1, s_frag[1]);
        }

        const bool full_kv = (kv0 + BNR <= L_kv);
        float m_loc = m_run;
        if (full_kv) {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                m_loc = max(m_loc, s_frag[j].thread_elements()[0] * scale_log2);
                m_loc = max(m_loc, s_frag[j].thread_elements()[1] * scale_log2);
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                const uint gc = kv0 + j * 8u + fcol;
                if (gc < L_kv)      m_loc = max(m_loc, s_frag[j].thread_elements()[0] * scale_log2);
                if (gc + 1u < L_kv) m_loc = max(m_loc, s_frag[j].thread_elements()[1] * scale_log2);
            }
        }
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 8u));
        const float factor = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_loc);

        simdgroup_half8x8 pf[NS];
        float lsum = 0.0f;
        if (full_kv) {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                const float p0 = exp2(s_frag[j].thread_elements()[0] * scale_log2 - m_loc);
                const float p1 = exp2(s_frag[j].thread_elements()[1] * scale_log2 - m_loc);
                pf[j].thread_elements()[0] = half(p0);
                pf[j].thread_elements()[1] = half(p1);
                lsum += p0 + p1;
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                const uint gc = kv0 + j * 8u + fcol;
                const float p0 = (gc < L_kv)      ? exp2(s_frag[j].thread_elements()[0] * scale_log2 - m_loc) : 0.0f;
                const float p1 = (gc + 1u < L_kv) ? exp2(s_frag[j].thread_elements()[1] * scale_log2 - m_loc) : 0.0f;
                pf[j].thread_elements()[0] = half(p0);
                pf[j].thread_elements()[1] = half(p1);
                lsum += p0 + p1;
            }
        }
        lsum += simd_shuffle_xor(lsum, 1u);
        lsum += simd_shuffle_xor(lsum, 8u);
        m_run = m_loc;
        l_run = l_run * factor + lsum;

        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            o_frag[dk].thread_elements()[0] *= factor;
            o_frag[dk].thread_elements()[1] *= factor;
            simdgroup_half8x8 vf0, vf1;
            simdgroup_load(vf0, vtile + 0u * LD + dk * 8u, LD);
            simdgroup_load(vf1, vtile + 8u * LD + dk * 8u, LD);
            simdgroup_multiply_accumulate(o_frag[dk], pf[0], vf0, o_frag[dk]);
            simdgroup_multiply_accumulate(o_frag[dk], pf[1], vf1, o_frag[dk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    if (gq_lane < L_q) {
        const ulong o_row_off = o_base + ulong(gq_lane) * p.o_row_s;
        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            const uint gc = dk * 8u + fcol;
            O[o_row_off + gc]      = InT(o_frag[dk].thread_elements()[0] * inv_l);
            O[o_row_off + gc + 1u] = InT(o_frag[dk].thread_elements()[1] * inv_l);
        }
    }
}

kernel void flash_attention_strided_bf16_d64(
    const device bfloat*      Q [[buffer(0)]],
    const device bfloat*      K [[buffer(1)]],
    const device bfloat*      V [[buffer(2)]],
    device bfloat*            O [[buffer(3)]],
    constant StridedFaParams& p [[buffer(4)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint gid  [[threadgroup_position_in_grid]]
) {
    threadgroup half4 smem_raw[1152u]; // (32 + 16 + 16) * 72 halves = 9,216 bytes
    flash_attention_strided_d64_impl<bfloat>(Q, K, V, O, p, (threadgroup half*)smem_raw, tid, sgid, gid);
}

kernel void flash_attention_strided_h16_d64(
    const device half*        Q [[buffer(0)]],
    const device half*        K [[buffer(1)]],
    const device half*        V [[buffer(2)]],
    device half*              O [[buffer(3)]],
    constant StridedFaParams& p [[buffer(4)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint gid  [[threadgroup_position_in_grid]]
) {
    threadgroup half4 smem_raw[1152u];
    flash_attention_strided_d64_impl<half>(Q, K, V, O, p, (threadgroup half*)smem_raw, tid, sgid, gid);
}

// Tiled MMA FlashAttention for D=512 (SDXL / SD 1.5 VAE mid_attn).
// Uses simdgroup_float8x8 MMA throughout so large VAE activations never
// overflow fp16. BM=16 queries, BN=64 keys/tile, 8 simdgroups (256 threads),
// 20.6 KB threadgroup memory (Q+K aliased with V slice).
kernel void flash_attention_d512_bf16(
    const device bfloat* Q          [[buffer(0)]],
    const device bfloat* K          [[buffer(1)]],
    const device bfloat* V          [[buffer(2)]],
    device bfloat*       O          [[buffer(3)]],
    constant uint&       L_q        [[buffer(4)]],
    constant uint&       L_kv       [[buffer(5)]],
    constant float&      scale_log2 [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint gid  [[threadgroup_position_in_grid]]
) {
    constexpr uint D   = 512u;
    constexpr uint BM  = 16u;
    constexpr uint BN  = 64u;
    constexpr uint KD  = 32u;
    constexpr uint LDQ = 36u;
    constexpr uint LDS = 68u;
    constexpr uint LDV = 516u;

    if (L_kv == 0u) return;

    threadgroup float4 union_raw[1032u]; // max(16*36 + 64*36 = 2880, 8*516 = 4128) floats, 16-byte aligned
    threadgroup float S_tile[BM * LDS];  // 16 * 68 = 1088
    threadgroup float m_row[BM];
    threadgroup float l_row[BM];
    threadgroup float f_row[BM];

    threadgroup float* union_buf = (threadgroup float*)union_raw;
    threadgroup float* Q_buf = union_buf;
    threadgroup float* K_buf = union_buf + BM * LDQ; // offset 576 floats (16-byte aligned)
    threadgroup float* V_buf = union_buf;

    const uint n_qb = (L_q + BM - 1u) / BM;
    const uint nh   = gid / n_qb;
    const uint qb   = gid % n_qb;
    const uint q0   = qb * BM;

    const ulong q_base  = ulong(nh) * L_q  * D;
    const ulong kv_base = ulong(nh) * L_kv * D;
    const device ushort* Q_u16 = (const device ushort*)Q;
    const device ushort* K_u16 = (const device ushort*)K;
    const device ushort* V_u16 = (const device ushort*)V;

    const uint lane = tid & 31u;
    const uint qid  = lane >> 2u;
    const uint frow = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fcol = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);

    // Output partitioning: each simdgroup owns all 16 query rows and 64 output dims.
    const uint d_off = sgid * 64u;
    // Score partitioning: 8 simdgroups cover 16x64 as 2 row-blocks x 4 col-blocks (8x16 each).
    const uint sr = (sgid >> 2u) * 8u;
    const uint sc = (sgid & 3u) * 16u;

    simdgroup_float8x8 o_frag[2][8];
    #pragma unroll
    for (uint r = 0; r < 2u; ++r) {
        #pragma unroll
        for (uint dk = 0; dk < 8u; ++dk) {
            o_frag[r][dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    if (tid < BM) {
        m_row[tid] = -INFINITY;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qr_load = tid >> 3u;         // 0..15 for tid < 128
    const uint qc_load = (tid & 7u) << 2u;  // 0, 4, ..., 28
    const uint kr_load = tid >> 3u;         // 0..31 for tid < 256
    const uint kc_load = (tid & 7u) << 2u;  // 0, 4, ..., 28
    const uint vr_sub  = tid >> 7u;         // 0 or 1
    const uint vc_load = (tid & 127u) << 2u;// 0, 4, ..., 508

    for (uint kv0 = 0; kv0 < L_kv; kv0 += BN) {
        // Phase A: S[16, 64] = Q[16, 512] @ K[64, 512]^T in chunks of KD=32.
        simdgroup_float8x8 s_acc[2];
        s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0; d0 < D; d0 += KD) {
            if (tid < 128u) {
                uint gq = q0 + qr_load;
                *(threadgroup float4*)(Q_buf + qr_load * LDQ + qc_load) = (gq < L_q)
                    ? bf16x4_to_f32x4(*(const device ushort4*)(Q_u16 + q_base + ulong(gq) * D + d0 + qc_load))
                    : float4(0.0f);
            }
            uint gk0 = kv0 + kr_load;
            uint gk1 = kv0 + kr_load + 32u;
            *(threadgroup float4*)(K_buf + kr_load * LDQ + kc_load) = (gk0 < L_kv)
                ? bf16x4_to_f32x4(*(const device ushort4*)(K_u16 + kv_base + ulong(gk0) * D + d0 + kc_load))
                : float4(0.0f);
            *(threadgroup float4*)(K_buf + (kr_load + 32u) * LDQ + kc_load) = (gk1 < L_kv)
                ? bf16x4_to_f32x4(*(const device ushort4*)(K_u16 + kv_base + ulong(gk1) * D + d0 + kc_load))
                : float4(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < KD; kk += 8u) {
                simdgroup_float8x8 qf, kf0, kf1;
                simdgroup_load(qf,  Q_buf + sr * LDQ + kk, LDQ);
                simdgroup_load(kf0, K_buf + (sc + 0u) * LDQ + kk, LDQ, ulong2(0, 0), true);
                simdgroup_load(kf1, K_buf + (sc + 8u) * LDQ + kk, LDQ, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[0], qf, kf0, s_acc[0]);
                simdgroup_multiply_accumulate(s_acc[1], qf, kf1, s_acc[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc[0], S_tile + sr * LDS + sc + 0u, LDS);
        simdgroup_store(s_acc[1], S_tile + sr * LDS + sc + 8u, LDS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: All-threads online softmax (16 rows x 16 lanes/row).
        {
            const uint s_row = tid >> 4u;
            const uint rlane = tid & 15u;
            const uint j0    = rlane * 4u;
            threadgroup float* rowp = S_tile + s_row * LDS;
            float m_old = m_row[s_row];
            float m_loc = m_old;
            float sv[4];
            #pragma unroll
            for (uint u = 0; u < 4u; ++u) {
                float v = rowp[j0 + u] * scale_log2;
                sv[u] = v;
                if (kv0 + j0 + u < L_kv) m_loc = max(m_loc, v);
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 8u));
            const float m_new = m_loc;
            const float factor = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float lsum = 0.0f;
            #pragma unroll
            for (uint u = 0; u < 4u; ++u) {
                float pv = (kv0 + j0 + u < L_kv) ? exp2(sv[u] - m_new) : 0.0f;
                rowp[j0 + u] = pv;
                lsum += pv;
            }
            lsum += simd_shuffle_xor(lsum, 1u);
            lsum += simd_shuffle_xor(lsum, 2u);
            lsum += simd_shuffle_xor(lsum, 4u);
            lsum += simd_shuffle_xor(lsum, 8u);
            if (rlane == 0u) {
                m_row[s_row] = m_new;
                l_row[s_row] = l_row[s_row] * factor + lsum;
                f_row[s_row] = factor;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase C: Rescale o_frag and accumulate P[16, 64] @ V[64, 512] in 8-row V slices.
        const float fac0 = f_row[0u + frow];
        const float fac1 = f_row[8u + frow];
        #pragma unroll
        for (uint dk = 0; dk < 8u; ++dk) {
            o_frag[0][dk].thread_elements()[0] *= fac0;
            o_frag[0][dk].thread_elements()[1] *= fac0;
            o_frag[1][dk].thread_elements()[0] *= fac1;
            o_frag[1][dk].thread_elements()[1] *= fac1;
        }

        for (uint j = 0; j < BN; j += 8u) {
            #pragma unroll
            for (uint rb = 0; rb < 8u; rb += 2u) {
                uint vr = rb + vr_sub;
                uint gk = kv0 + j + vr;
                *(threadgroup float4*)(V_buf + vr * LDV + vc_load) = (gk < L_kv)
                    ? bf16x4_to_f32x4(*(const device ushort4*)(V_u16 + kv_base + ulong(gk) * D + vc_load))
                    : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pf0, pf1;
            simdgroup_load(pf0, S_tile + 0u * LDS + j, LDS);
            simdgroup_load(pf1, S_tile + 8u * LDS + j, LDS);
            #pragma unroll
            for (uint dk = 0; dk < 8u; ++dk) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, V_buf + d_off + dk * 8u, LDV);
                simdgroup_multiply_accumulate(o_frag[0][dk], pf0, vf, o_frag[0][dk]);
                simdgroup_multiply_accumulate(o_frag[1][dk], pf1, vf, o_frag[1][dk]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Phase D: Normalize and store O directly from fragments.
    const float inv0 = (l_row[0u + frow] > 0.0f) ? (1.0f / l_row[0u + frow]) : 0.0f;
    const float inv1 = (l_row[8u + frow] > 0.0f) ? (1.0f / l_row[8u + frow]) : 0.0f;
    const uint gq0 = q0 + 0u + frow;
    const uint gq1 = q0 + 8u + frow;
    if (gq0 < L_q) {
        const ulong row_off = q_base + ulong(gq0) * D;
        #pragma unroll
        for (uint dk = 0; dk < 8u; ++dk) {
            uint gc = d_off + dk * 8u + fcol;
            O[row_off + gc]      = bfloat(o_frag[0][dk].thread_elements()[0] * inv0);
            O[row_off + gc + 1u] = bfloat(o_frag[0][dk].thread_elements()[1] * inv0);
        }
    }
    if (gq1 < L_q) {
        const ulong row_off = q_base + ulong(gq1) * D;
        #pragma unroll
        for (uint dk = 0; dk < 8u; ++dk) {
            uint gc = d_off + dk * 8u + fcol;
            O[row_off + gc]      = bfloat(o_frag[1][dk].thread_elements()[0] * inv1);
            O[row_off + gc + 1u] = bfloat(o_frag[1][dk].thread_elements()[1] * inv1);
        }
    }
}

FA_REG_KERNEL(flash_attention_reg_d96,  96)
FA_REG_KERNEL(flash_attention_reg_d128, 128)

#define FA_SPLIT_KERNEL(NAME, DVAL)                                  \
kernel void NAME(                                                    \
    const device bfloat* Q   [[buffer(0)]],                          \
    const device bfloat* K   [[buffer(1)]],                          \
    const device bfloat* V   [[buffer(2)]],                          \
    device bfloat*       O   [[buffer(3)]],                          \
    constant uint&    L_q    [[buffer(4)]],                          \
    constant uint&    L_kv   [[buffer(5)]],                          \
    constant float&   scale  [[buffer(6)]],                          \
    constant uint&    kv_rows [[buffer(7)]],                         \
    threadgroup float* smem  [[threadgroup(0)]],                     \
    uint tid  [[thread_position_in_threadgroup]],                    \
    uint sgid [[simdgroup_index_in_threadgroup]],                    \
    uint gid  [[threadgroup_position_in_grid]]                       \
) {                                                                  \
    flash_attention_split_impl<DVAL>(                                \
        Q, K, V, O, L_q, L_kv, kv_rows, scale, smem, tid, sgid, gid);\
}

FA_SPLIT_KERNEL(flash_attention_split_d96,  96)
FA_SPLIT_KERNEL(flash_attention_split_d128, 128)

FA_TILED_KERNEL(flash_attention_tiled_d16,  16)
FA_TILED_KERNEL(flash_attention_tiled_d32,  32)
FA_TILED_KERNEL(flash_attention_tiled_d64,  64)
FA_TILED_KERNEL(flash_attention_tiled_d96,  96)
FA_TILED_KERNEL(flash_attention_tiled_d128, 128)


// Permute fp16 [N, L, H*D] → [N, H, L, D]. One thread per output element.
// Used inside `Attention::forward_gpu` to transition from per-token-interleaved
// heads to head-contiguous layout that flash attention requires.
kernel void permute_lh_to_hl_f16(
    device bfloat*     src    [[buffer(0)]],
    device bfloat*       dst    [[buffer(1)]],
    constant uint&     n      [[buffer(2)]],
    constant uint&     l      [[buffer(3)]],
    constant uint&     h      [[buffer(4)]],
    constant uint&     d      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    // dst layout: [N, H, L, D]
    uint inner = h * d;
    uint hld = h * l * d;
    uint ld = l * d;
    uint ni = gid / hld;
    uint pos = gid % hld;
    uint hi = pos / ld;
    uint pos2 = pos % ld;
    uint li = pos2 / d;
    uint di = pos2 % d;
    // src layout: [N, L, H*D] → src[ni, li, hi*d + di]
    uint src_idx = ni * l * inner + li * inner + hi * d + di;
    dst[gid] = src[src_idx];
}

// Strided variant of `permute_lh_to_hl_f16`. Same output layout, but reads
// the source as if its inner stride were `inner_stride` (allowing the
// caller to alias one third of a fused [N, L, 3·H·D] QKV-projection buffer
// without a copy). Set buffer offset on the encoder to select Q/K/V slice.
kernel void permute_lh_to_hl_f16_strided(
    device bfloat*     src           [[buffer(0)]],
    device bfloat*     dst           [[buffer(1)]],
    constant uint&     n             [[buffer(2)]],
    constant uint&     l             [[buffer(3)]],
    constant uint&     h             [[buffer(4)]],
    constant uint&     d             [[buffer(5)]],
    constant uint&     inner_stride  [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint hld = h * l * d;
    uint ld = l * d;
    uint ni = gid / hld;
    uint pos = gid % hld;
    uint hi = pos / ld;
    uint pos2 = pos % ld;
    uint li = pos2 / d;
    uint di = pos2 % d;
    // src layout: [N, L, inner_stride] where the slice we want is the first
    // h*d columns. Caller has set buffer offset to skip into the desired
    // [Q | K | V] third of the row.
    uint src_idx = ni * l * inner_stride + li * inner_stride + hi * d + di;
    dst[gid] = src[src_idx];
}

// Inverse: fp16 [N, H, L, D] → [N, L, H*D].
kernel void permute_hl_to_lh_f16(
    device bfloat*     src    [[buffer(0)]],
    device bfloat*       dst    [[buffer(1)]],
    constant uint&     n      [[buffer(2)]],
    constant uint&     l      [[buffer(3)]],
    constant uint&     h      [[buffer(4)]],
    constant uint&     d      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    // dst layout: [N, L, H*D]
    uint inner = h * d;
    uint l_inner = l * inner;
    uint ni = gid / l_inner;
    uint pos = gid % l_inner;
    uint li = pos / inner;
    uint pos2 = pos % inner;
    uint hi = pos2 / d;
    uint di = pos2 % d;
    // src layout: [N, H, L, D] → src[ni, hi, li, di]
    uint src_idx = ni * h * l * d + hi * l * d + li * d + di;
    dst[gid] = src[src_idx];
}

// Channel-wise concat: out[N, Ca+Cb, HW] = a[N, Ca, HW] | b[N, Cb, HW].
// One thread per output element. Used in UNet up-path skip-connection merge.
kernel void cat_channels_f16(
    device bfloat*     a   [[buffer(0)]],
    device bfloat*     b   [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant uint&     ca  [[buffer(3)]],
    constant uint&     cb  [[buffer(4)]],
    constant uint&     hw  [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total_c = ca + cb;
    uint c_hw = total_c * hw;
    uint ni = gid / c_hw;
    uint pos = gid % c_hw;
    uint ci = pos / hw;
    uint hi = pos % hw;
    if (ci < ca) {
        out[gid] = a[ni * ca * hw + ci * hw + hi];
    } else {
        out[gid] = b[ni * cb * hw + (ci - ca) * hw + hi];
    }
}

// Nearest-neighbor 2× upsample for fp16 [N, C, H, W] → [N, C, 2H, 2W].
// One thread per output element.
// Zero-pad the *end* of each H/W plane by one row and one column.
//
// The VAE encoder's downsample convs are ZeroPad2d((0,1,0,1)) + a stride-2
// kernel-3 conv with no symmetric padding. MPSGraph's conv takes symmetric
// padding only, so the asymmetry is materialised here and the conv then runs
// with pad 0.
// `avg_down_3d`: the encoder down block's shortcut. Folds a (factor_t,
// factor_s, factor_s) neighbourhood plus channels into one averaged output
// channel, mirroring `vae3d::avg_down_3d`. Frames are padded at the *front*,
// and padded positions contribute zero to the sum but still count in the
// divisor — matching the CPU, which skips them and divides by group_size.
kernel void avg_down_3d_f16(
    device bfloat*     input   [[buffer(0)]],
    device bfloat*     output  [[buffer(1)]],
    constant uint&     in_c    [[buffer(2)]],
    constant uint&     in_t    [[buffer(3)]],
    constant uint&     in_h    [[buffer(4)]],
    constant uint&     in_w    [[buffer(5)]],
    constant uint&     out_c   [[buffer(6)]],
    constant uint&     ft      [[buffer(7)]],
    constant uint&     fs      [[buffer(8)]],
    constant uint&     pad_t   [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint factor = ft * fs * fs;
    uint group_size = in_c * factor / out_c;
    uint oh = in_h / fs;
    uint ow = in_w / fs;
    uint ot = (in_t + pad_t) / ft;
    uint total = out_c * ot * oh * ow;
    if (gid >= total) { return; }

    uint w  = gid % ow;
    uint h  = (gid / ow) % oh;
    uint t  = (gid / (ow * oh)) % ot;
    uint oc = gid / (ow * oh * ot);

    float acc = 0.0f;
    for (uint g = 0u; g < group_size; ++g) {
        uint flat = oc * group_size + g;
        uint c    = flat / factor;
        uint rem  = flat % factor;
        uint it   = rem / (fs * fs);
        uint ih   = (rem / fs) % fs;
        uint iw   = rem % fs;
        int ts = (int)(t * ft + it) - (int)pad_t;
        if (ts < 0) { continue; }
        uint si = ((c * in_t + (uint)ts) * in_h + (h * fs + ih)) * in_w + (w * fs + iw);
        acc += (float)input[si];
    }
    output[gid] = (bfloat)(acc / (float)group_size);
}


// Confirm the simdgroup fragment layout against MLX's documented mapping.
//
// MLX's steel GEMM (mlx/backend/metal/kernels/steel/gemm/mma.h) states that for
// an 8x8 fragment each lane owns one row and two consecutive columns:
//
//     qid = lane / 4;  fm = (qid & 4) + ((lane / 2) % 4);
//                      fn = (qid & 2) * 2 + (lane % 2) * 2;
//
// If that holds, a per-row rescale of the attention accumulator is a plain
// multiply on each lane's two elements — no diagonal-matrix MMA, no
// threadgroup round trip. Worth confirming on the hardware rather than trusting
// a header: a wrong mapping corrupts output silently.
kernel void simdgroup_layout_probe(
    device const float* input  [[buffer(0)]],   // 64 floats, value = row*8+col
    device float*       output [[buffer(1)]],   // 32 lanes x 2 elements
    uint tid [[thread_position_in_threadgroup]]
) {
    simdgroup_float8x8 m;
    simdgroup_load(m, input, 8);
    output[tid * 2u + 0u] = m.thread_elements()[0];
    output[tid * 2u + 1u] = m.thread_elements()[1];
}

kernel void pad_end_1_f16(
    device bfloat*     input  [[buffer(0)]],
    device bfloat*     output [[buffer(1)]],
    constant uint&     c      [[buffer(2)]],
    constant uint&     h      [[buffer(3)]],
    constant uint&     w      [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint w_out = w + 1u;
    uint h_out = h + 1u;
    uint hw_out = h_out * w_out;
    uint ci = gid / hw_out;
    uint pos = gid % hw_out;
    uint hi = pos / w_out;
    uint wi = pos % w_out;
    if (ci >= c) { return; }
    if (hi >= h || wi >= w) { output[gid] = (bfloat)0.0f; return; }
    output[gid] = input[ci * h * w + hi * w + wi];
}

kernel void nearest_upsample_2x_f16(
    const device ushort* input  [[buffer(0)]],
    device ushort*       output [[buffer(1)]],
    constant uint&       h      [[buffer(2)]],
    constant uint&       w      [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= w || gid.y >= h) return;
    uint nc = gid.z;
    uint hi = gid.y;
    uint wi = gid.x;
    ushort v = input[(ulong(nc) * h + hi) * w + wi];
    uint w2 = w * 2u;
    ulong out_base = (ulong(nc) * (h * 2u) + (hi * 2u)) * w2 + (wi * 2u);
    *(device ushort2*)(output + out_base)      = ushort2(v, v);
    *(device ushort2*)(output + out_base + w2) = ushort2(v, v);
}

// Per-batch per-channel bias add: x[n, c, hw] += bias[n, c]. Used by
// ResnetBlock to inject the time-embedding projection into the conv output.
kernel void bias_add_nc_to_nchw_f16(
    device bfloat*       x      [[buffer(0)]],
    device bfloat*     bias   [[buffer(1)]],
    constant uint&     c      [[buffer(2)]],
    constant uint&     hw     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint chw = c * hw;
    uint ni = gid / chw;
    uint pos_in_n = gid % chw;
    uint ci = pos_in_n / hw;
    uint bias_idx = ni * c + ci;
    x[gid] = bfloat(float(x[gid]) + float(bias[bias_idx]));
}

// Convert f32 → f16 GPU buffer. **Use `device` for src** — `constant`
// has a size limit (~64KB on Apple Silicon) and these are dispatched on
// multi-MB buffers in the f16-via-fp32 sgemm wrapper.
kernel void cast_f32_to_f16(
    device float* src [[buffer(0)]],
    device bfloat* dst    [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = bfloat(src[gid]);
}

// Convert f16 → f32 GPU buffer.
kernel void cast_f16_to_f32(
    device bfloat* src [[buffer(0)]],
    device float* dst  [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = float(src[gid]);
}

// Cast bf16 → IEEE half. Used by the sgemm wrapper when MPS f16 (faster)
// is safe — the temporary scratch buffer is half-precision, but storage
// stays bf16 between layers so we keep the f32 dynamic range across the
// network.
kernel void copy_f16(
    device half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = src[gid];
}

kernel void cast_half_to_f32(
    device half*  src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = float(src[gid]);
}

kernel void cast_f32_to_half(
    device float* src [[buffer(0)]],
    device half*  dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = half(src[gid]);
}

kernel void cast_bf16_to_half(
    device bfloat* src [[buffer(0)]],
    device half*   dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = half(float(src[gid]));
}

// Cast IEEE half → bf16 (after MPS f16 sgemm, before storing back to the
// network's bf16 activation cache).
kernel void cast_half_to_bf16(
    device half*   src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = bfloat(float(src[gid]));
}

// Flash attention: fused QK^T + softmax + ·V with online softmax.
// Inputs Q, K, V each [N, H, L, D] in head-contiguous layout. Output O same.
// One threadgroup per (n, h, l_q) row — gid = nh * L_q + lq. Threadgroup
// size = next_pow2(D); first D threads hold q[d]/o[d], remainder zero out.
// Threadgroup memory: 3 * tpg floats (k_row | v_row | reduce_scratch).
//
// Memory footprint per row is O(D), not O(L_kv). We never materialise the
// score matrix — for SDXL self-attn at 32×32 with H=20 that's a 320MB
// intermediate eliminated.
kernel void flash_attention(
    const device float* Q       [[buffer(0)]],
    const device float* K       [[buffer(1)]],
    const device float* V       [[buffer(2)]],
    device float*       O       [[buffer(3)]],
    constant uint&      L_q     [[buffer(4)]],
    constant uint&      L_kv    [[buffer(5)]],
    constant uint&      D       [[buffer(6)]],
    constant float&     scale   [[buffer(7)]],
    threadgroup float*  smem    [[threadgroup(0)]],
    uint                tid     [[thread_position_in_threadgroup]],
    uint                tpg     [[threads_per_threadgroup]],
    uint                gid     [[threadgroup_position_in_grid]]
) {
    uint nh = gid / L_q;
    uint lq = gid % L_q;
    uint q_base = (nh * L_q + lq) * D;
    uint kv_nh_base = nh * L_kv * D;

    threadgroup float* k_row  = smem;
    threadgroup float* v_row  = smem + tpg;
    threadgroup float* reduce = smem + 2u * tpg;

    // Pre-scale q so we don't multiply per-K-row inside the loop.
    float q_d = (tid < D) ? Q[q_base + tid] * scale : 0.0;
    float o_d = 0.0;

    // Online softmax statistics shared across the threadgroup.
    threadgroup float m_tg;
    threadgroup float l_tg;
    if (tid == 0) {
        m_tg = -INFINITY;
        l_tg = 0.0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint lk = 0; lk < L_kv; ++lk) {
        // Load one K, V row cooperatively. Threads tid >= D zero-pad.
        if (tid < D) {
            k_row[tid] = K[kv_nh_base + lk * D + tid];
            v_row[tid] = V[kv_nh_base + lk * D + tid];
        } else {
            k_row[tid] = 0.0;
            v_row[tid] = 0.0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // s = q · k_row (q_d already includes scale; padded threads contribute 0).
        reduce[tid] = q_d * k_row[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tpg / 2u; stride > 0u; stride /= 2u) {
            if (tid < stride) reduce[tid] += reduce[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float s = reduce[0];

        // Online softmax update — every thread computes the same scalars.
        // First iteration: m_tg = -INFINITY, m_new = s, factor = exp(-INF) = 0
        // — so the prior accumulation in o_d (initialised to 0) and l_tg
        // gets correctly dropped. No special-case needed.
        float m_old = m_tg;
        float m_new = max(m_old, s);
        float factor = exp(m_old - m_new);
        float p      = exp(s - m_new);

        if (tid < D) {
            o_d = o_d * factor + p * v_row[tid];
        }
        // Every thread read m_tg above and thread 0 overwrites it below. With
        // tpg up to 128 (four simdgroups) those do not run in lockstep, so
        // without this barrier thread 0 can clobber m_tg before another
        // simdgroup has read it — a rare, data-dependent wrong answer.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            l_tg = l_tg * factor + p;
            m_tg = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalisation. The barrier above ensures all threads see the
    // last l_tg written by tid 0.
    if (tid < D) {
        O[q_base + tid] = o_d / l_tg;
    }
}

// Causal flash attention (f32). Same as `flash_attention` plus a causal
// mask: when lk > lq, that K/V row contributes -INFINITY to s, so its p =
// exp(s − m_new) = 0 and the iteration is a no-op (factor = 1, m_new
// unchanged). The L_kv loop still runs to keep barriers synchronised
// across the threadgroup; the masked iterations are cheap, and the
// real-world gain is having a single GPU kernel handle the per-query
// SDPA in decoder-only transformers (klearu-image).
kernel void flash_attention_causal(
    const device float* Q       [[buffer(0)]],
    const device float* K       [[buffer(1)]],
    const device float* V       [[buffer(2)]],
    device float*       O       [[buffer(3)]],
    constant uint&      L_q     [[buffer(4)]],
    constant uint&      L_kv    [[buffer(5)]],
    constant uint&      D       [[buffer(6)]],
    constant float&     scale   [[buffer(7)]],
    threadgroup float*  smem    [[threadgroup(0)]],
    uint                tid     [[thread_position_in_threadgroup]],
    uint                tpg     [[threads_per_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]],
    uint                sg      [[simdgroup_index_in_threadgroup]],
    uint                gid     [[threadgroup_position_in_grid]]
) {
    uint nh = gid / L_q;
    uint lq = gid % L_q;
    ulong q_base = ulong(nh * L_q + lq) * D;
    ulong kv_nh_base = ulong(nh) * L_kv * D;

    threadgroup float* reduce = smem;

    float q_d = (tid < D) ? Q[q_base + tid] * scale : 0.0f;
    float o_d = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    uint lk_end = min(L_kv, lq + 1u);
    for (uint lk = 0; lk < lk_end; ++lk) {
        float k_d = (tid < D) ? K[kv_nh_base + ulong(lk) * D + tid] : 0.0f;
        float v_d = (tid < D) ? V[kv_nh_base + ulong(lk) * D + tid] : 0.0f;
        float s = tg_reduce_sum(q_d * k_d, reduce, lane, sg, tpg);

        float m_new = max(m_run, s);
        float factor = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float p = exp(s - m_new);
        o_d = o_d * factor + p * v_d;
        l_run = l_run * factor + p;
        m_run = m_new;
    }

    if (tid < D) {
        O[q_base + tid] = (l_run > 0.0f) ? (o_d / l_run) : 0.0f;
    }
}

// RMSNorm (f32). y_i = gamma_i · x_i / sqrt(mean(x²) + eps).
// One threadgroup per row. Matches `layer_norm` shape conventions:
//   x:     [N, dim] flat, row-major. In place.
//   gamma: [dim]
kernel void rms_norm(
    device float*       x       [[buffer(0)]],
    constant float*     gamma   [[buffer(1)]],
    constant uint&      dim     [[buffer(2)]],
    constant float&     eps     [[buffer(3)]],
    threadgroup float*  scratch [[threadgroup(0)]],
    uint                tid     [[thread_position_in_threadgroup]],
    uint                tpg     [[threads_per_threadgroup]],
    uint                gid     [[threadgroup_position_in_grid]]
) {
    uint row = gid;
    uint row_off = row * dim;

    float lss = 0.0;
    for (uint i = tid; i < dim; i += tpg) {
        float v = x[row_off + i];
        lss += v * v;
    }
    scratch[tid] = lss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = 1.0 / sqrt(scratch[0] / float(dim) + eps);

    for (uint i = tid; i < dim; i += tpg) {
        x[row_off + i] = x[row_off + i] * inv_rms * gamma[i];
    }
}

// Temporal reshape: [B*F, C, H, W] (NCHW) -> [B*H*W, F, C].
// One thread per output element.
kernel void temporal_reshape_to_f16(
    device bfloat*     src     [[buffer(0)]],
    device bfloat*     dst     [[buffer(1)]],
    constant uint&     batch   [[buffer(2)]],
    constant uint&     frames  [[buffer(3)]],
    constant uint&     c       [[buffer(4)]],
    constant uint&     h       [[buffer(5)]],
    constant uint&     w       [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint hw = h * w;
    uint fc = frames * c;
    uint bhw_idx = gid / fc;
    uint pos_fc = gid % fc;
    uint fi = pos_fc / c;
    uint ci = pos_fc % c;
    uint bi = bhw_idx / hw;
    uint pos_hw = bhw_idx % hw;
    uint hi = pos_hw / w;
    uint wi = pos_hw % w;
    uint src_n = bi * frames + fi;
    dst[gid] = src[src_n * c * hw + ci * hw + hi * w + wi];
}

// Inverse temporal reshape: [B*H*W, F, C] -> [B*F, C, H, W].
kernel void temporal_reshape_from_f16(
    device bfloat*     src     [[buffer(0)]],
    device bfloat*     dst     [[buffer(1)]],
    constant uint&     batch   [[buffer(2)]],
    constant uint&     frames  [[buffer(3)]],
    constant uint&     c       [[buffer(4)]],
    constant uint&     h       [[buffer(5)]],
    constant uint&     w       [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint hw = h * w;
    uint chw = c * hw;
    uint bf_idx = gid / chw;
    uint pos_chw = gid % chw;
    uint ci = pos_chw / hw;
    uint pos_hw = pos_chw % hw;
    uint hi = pos_hw / w;
    uint wi = pos_hw % w;
    uint bi = bf_idx / frames;
    uint fi = bf_idx % frames;
    uint bhw_idx = bi * hw + hi * w + wi;
    uint fc = frames * c;
    dst[gid] = src[bhw_idx * fc + fi * c + ci];
}

// Add positional embedding: x[n_seq * f * d] += pe[f * d], broadcast across n_seq.
kernel void pos_embed_add_f16(
    device bfloat*       x       [[buffer(0)]],
    device bfloat*       pe      [[buffer(1)]],
    constant uint&       frames  [[buffer(2)]],
    constant uint&       max_f   [[buffer(3)]],
    constant uint&       d       [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint fd = frames * d;
    uint fi = (gid % fd) / d;
    uint di = gid % d;
    if (fi < max_f) {
        x[gid] = bfloat(float(x[gid]) + float(pe[fi * d + di]));
    }
}

// ---- Flux MMDiT kernels ---------------------------------------------------

// Exact (erf-based) GELU: 0.5*v*(1+erf(v/sqrt2)). Flux uses the exact GELU,
// not the tanh approximation in `gelu_f16`. erf via Abramowitz-Stegun 7.1.26
// (matches the CPU `erf_approx` coefficients exactly for GPU/CPU parity).
kernel void gelu_erf_f16(
    device bfloat* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]);
    float xin = v * 0.7071067811865476f; // v / sqrt(2)
    float sign = xin < 0.0f ? -1.0f : 1.0f;
    float xa = fabs(xin);
    float t = 1.0f / (1.0f + 0.3275911f * xa);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                       - 0.284496736f) * t + 0.254829592f) * t * exp(-xa * xa);
    float erf = sign * y;
    x[gid] = bfloat(0.5f * v * (1.0f + erf));
}

// Interleaved-pair RoPE (Flux convention): rotates pairs (2k, 2k+1).
// One thread per (token, head, pair) for coalesced memory accesses.
kernel void rope_pairs_f16(
    device bfloat*       x    [[buffer(0)]],  // [n, num_heads, head_dim]
    device const bfloat* cosb [[buffer(1)]],  // [n, head_dim]
    device const bfloat* sinb [[buffer(2)]],
    constant uint&       num_heads [[buffer(3)]],
    constant uint&       head_dim  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]       // in [0, n*num_heads*(head_dim/2))
) {
    uint hd2 = head_dim >> 1u;
    uint k = gid % hd2;
    uint nh_idx = gid / hd2;
    uint t = nh_idx / num_heads;
    ulong base = ulong(nh_idx) * head_dim + 2u * k;
    ulong cbase = ulong(t) * head_dim + 2u * k;
    float a = float(x[base]);
    float b = float(x[base + 1u]);
    float c = float(cosb[cbase]);
    float s = float(sinb[cbase]);
    x[base]      = bfloat(a * c - b * s);
    x[base + 1u] = bfloat(a * s + b * c);
}

// AdaLN modulate: x[t,di] = x[t,di] * (1 + scale[di]) + shift[di], broadcasting
// scale/shift [d] across the n token rows.
kernel void modulate_f16(
    device bfloat*       x     [[buffer(0)]],  // [n, d]
    device const bfloat* scale [[buffer(1)]],  // [d]
    device const bfloat* shift [[buffer(2)]],  // [d]
    constant uint&       d     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]        // in [0, n*d)
) {
    uint di = gid % d;
    float v = float(x[gid]);
    x[gid] = bfloat(v * (1.0f + float(scale[di])) + float(shift[di]));
}

// Column slice: out[t, j] = in[t, off + j], i.e. extract a contiguous
// `blk`-wide column block from a row-major `[n, stride]` tensor. Used to split
// fused QKV(/MLP) projections into separate q/k/v tensors.
kernel void slice_cols_f16(
    device const bfloat* inp [[buffer(0)]],  // [n, stride]
    device bfloat*       out [[buffer(1)]],  // [n, blk]
    constant uint&       stride [[buffer(2)]],
    constant uint&       off    [[buffer(3)]],
    constant uint&       blk    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]       // [0, n*blk)
) {
    uint t = gid / blk;
    uint j = gid % blk;
    out[gid] = inp[t * stride + off + j];
}

// Bit-preserving rectangular copy for either bf16 or IEEE half storage.
// Used to pack/scatter column tiles without converting their representation.
kernel void copy_matrix_u16(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant uint& src_stride [[buffer(2)]],
    constant uint& dst_stride [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong row = gid / cols;
    uint col = gid % cols;
    dst[row * dst_stride + col] = src[row * src_stride + col];
}

// Gate: x[t,di] *= gate[di], broadcasting gate [d] across n token rows.
kernel void gate_mul_f16(
    device bfloat*       x    [[buffer(0)]],  // [n, d]
    device const bfloat* gate [[buffer(1)]],  // [d]
    constant uint&       d    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint di = gid % d;
    x[gid] = bfloat(float(x[gid]) * float(gate[di]));
}

// ---- Wan AdaLN modulation ------------------------------------------------
//
// `modulate_f16` / `gate_mul_f16` above broadcast one [d] vector over every
// row. Wan 2.2 TI2V modulates **per token**, so scale/shift/gate vary by row.
// A `temb_stride` of 0 collapses these back to the broadcast case, which is
// the Wan 2.1 / 14B path — one kernel serves both.
//
// The effective modulation is always the block's `scale_shift_table` plus the
// timestep projection, so both are passed and summed here rather than
// materialising the sum (which at 30k tokens x 6 x 3072 would be large).

// x[t, i] = x[t, i] * (1 + scale) + shift
kernel void modulate_rows_f16(
    device bfloat*       x         [[buffer(0)]],  // [n, d]
    device const bfloat* table     [[buffer(1)]],  // [6, d]
    device const bfloat* temb      [[buffer(2)]],  // [n, 6, d] or [6, d]
    constant uint&       d         [[buffer(3)]],
    constant uint&       temb_str  [[buffer(4)]],  // 6*d per token, 0 to broadcast
    constant uint&       scale_i   [[buffer(5)]],
    constant uint&       shift_i   [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    uint base = ti * temb_str;
    float scale = float(table[scale_i * d + di]) + float(temb[base + scale_i * d + di]);
    float shift = float(table[shift_i * d + di]) + float(temb[base + shift_i * d + di]);
    x[gid] = bfloat(float(x[gid]) * (1.0f + scale) + shift);
}

// x[t, i] *= gate
kernel void gate_rows_f16(
    device bfloat*       x         [[buffer(0)]],
    device const bfloat* table     [[buffer(1)]],
    device const bfloat* temb      [[buffer(2)]],
    constant uint&       d         [[buffer(3)]],
    constant uint&       temb_str  [[buffer(4)]],
    constant uint&       gate_i    [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    float g = float(table[gate_i * d + di])
            + float(temb[ti * temb_str + gate_i * d + di]);
    x[gid] = bfloat(float(x[gid]) * g);
}

// Wan VAE channel norm: normalise across the CHANNEL axis at each spatial
// position. Layout is [C, P] with P = T*H*W, so channels are the *outer*
// dimension and the reduction is strided by P — unlike `rms_norm_f16`, which
// reduces over a contiguous row.
//
// Semantics follow `F.normalize(x, dim=1) * sqrt(C) * gamma`: the L2 norm is
// **clamped** at 1e-12 rather than eps being added under the root, so an
// all-zero position comes out zero rather than NaN.
kernel void rms_norm_channels_f16(
    device bfloat*       x     [[buffer(0)]],  // [C, P]
    device const bfloat* gamma [[buffer(1)]],  // [C]
    constant uint&       c     [[buffer(2)]],
    constant uint&       p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]        // in [0, P)
) {
    float sum = 0.0f;
    for (uint i = 0; i < c; ++i) {
        float v = float(x[i * p + gid]);
        sum += v * v;
    }
    float inv = 1.0f / max(sqrt(sum), 1e-12f);
    float scale = sqrt(float(c));
    for (uint i = 0; i < c; ++i) {
        x[i * p + gid] = bfloat(float(x[i * p + gid]) * inv * scale * float(gamma[i]));
    }
}

// Row softmax with attention scale folded in — one threadgroup per row with
// simd_max/simd_sum reductions and coalesced memory access.
kernel void softmax_rows_scaled_f16(
    device bfloat*    x     [[buffer(0)]],
    constant uint&    width [[buffer(1)]],
    constant float&   scale [[buffer(2)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    ulong base = ulong(row) * width;
    float lm = -INFINITY;
    for (uint j = tid; j < width; j += tpg) {
        lm = max(lm, float(x[base + j]) * scale);
    }
    float m = tg_reduce_max(lm, partial, lane, sg, tpg);
    float lsum = 0.0f;
    for (uint j = tid; j < width; j += tpg) {
        float e = exp(float(x[base + j]) * scale - m);
        x[base + j] = bfloat(e);
        lsum += e;
    }
    float sum = tg_reduce_sum(lsum, partial, lane, sg, tpg);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint j = tid; j < width; j += tpg) {
        x[base + j] = bfloat(float(x[base + j]) * inv);
    }
}

// Pull one frame's channel slice out of a [total_c, t, p] volume, transposed
// to [p, c] — the layout the attention matmuls want. `c0` selects q, k or v
// from a fused qkv tensor.
kernel void extract_frame_pc_f16(
    device const bfloat* src   [[buffer(0)]],
    device bfloat*       dst   [[buffer(1)]],
    constant uint&       c0    [[buffer(2)]],
    constant uint&       c     [[buffer(3)]],
    constant uint&       t_idx [[buffer(4)]],
    constant uint&       t     [[buffer(5)]],
    constant uint&       p     [[buffer(6)]],
    uint gid [[thread_position_in_grid]]   // over p*c
) {
    uint ci = gid % c;
    uint pi = gid / c;
    dst[gid] = src[((c0 + ci) * t + t_idx) * p + pi];
}

// Inverse: scatter a [p, c] frame back into a [c, t, p] volume.
kernel void insert_frame_pc_f16(
    device const bfloat* src   [[buffer(0)]],
    device bfloat*       dst   [[buffer(1)]],
    constant uint&       c     [[buffer(2)]],
    constant uint&       t_idx [[buffer(3)]],
    constant uint&       t     [[buffer(4)]],
    constant uint&       p     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ci = gid % c;
    uint pi = gid / c;
    dst[(ci * t + t_idx) * p + pi] = src[gid];
}

// Wan VAE `DupUp3D`: duplicate channels, then unfold them into time and space.
// `drop` removes the leading `factor_t - 1` frames on the first chunk, which is
// what makes the first latent frame expand to one output frame rather than
// `factor_t`.
kernel void dup_up_3d_f16(
    device const bfloat* src   [[buffer(0)]],   // [in_c, t, h, w]
    device bfloat*       dst   [[buffer(1)]],   // [out_c, t*ft - drop, h*fs, w*fs]
    constant uint&       in_c  [[buffer(2)]],
    constant uint&       out_c [[buffer(3)]],
    constant uint&       t     [[buffer(4)]],
    constant uint&       h     [[buffer(5)]],
    constant uint&       w     [[buffer(6)]],
    constant uint&       ft    [[buffer(7)]],
    constant uint&       fs    [[buffer(8)]],
    constant uint&       drop  [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ow = w * fs;
    uint oh = h * fs;
    uint ot = t * ft - drop;
    uint wi = gid % ow;
    uint hi = (gid / ow) % oh;
    uint ti = (gid / (ow * oh)) % ot;
    uint oc = gid / (ow * oh * ot);

    uint gt = ti + drop;
    uint tt = gt / ft, it = gt % ft;
    uint hh = hi / fs, ih = hi % fs;
    uint ww = wi / fs, iw = wi % fs;

    uint factor = ft * fs * fs;
    uint repeats = out_c * factor / in_c;
    uint flat = ((oc * ft + it) * fs + ih) * fs + iw;
    uint src_c = flat / repeats;
    dst[gid] = src[(src_c * t + tt) * (h * w) + hh * w + ww];
}

// `upsample3d`'s temporal expansion: the time conv doubles the channel count,
// and the two halves interleave into consecutive frames.
// src [2c, t, p] -> dst [c, 2t, p], dst[ci, 2*tt + k] = src[k*c + ci, tt].
kernel void interleave_time_f16(
    device const bfloat* src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant uint&       c   [[buffer(2)]],
    constant uint&       t   [[buffer(3)]],
    constant uint&       p   [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint pi = gid % p;
    uint ti = (gid / p) % (2u * t);
    uint ci = gid / (p * 2u * t);
    uint tt = ti / 2u;
    uint k = ti % 2u;
    dst[gid] = src[((k * c + ci) * t + tt) * p + pi];
}

// Swap the two outer axes of a [A, B, P] volume -> [B, A, P]. Used to view a
// [C, T, H*W] video volume as [T, C, H*W] for batched 2D convolution, and back.
kernel void transpose_outer_f16(
    device const bfloat* src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant uint&       a   [[buffer(2)]],
    constant uint&       b   [[buffer(3)]],
    constant uint&       p   [[buffer(4)]],
    uint gid [[thread_position_in_grid]]   // in [0, a*b*p)
) {
    uint pi = gid % p;
    uint bi = (gid / p) % b;
    uint ai = gid / (p * b);
    dst[(bi * a + ai) * p + pi] = src[gid];
}

// out[dst_off + i] += src[src_off + i], over `len` elements. Used to fold each
// temporal tap of a causal conv3d into the accumulated output at its own
// frame offset.
kernel void add_shifted_f16(
    device bfloat*       dst     [[buffer(0)]],
    device const bfloat* src     [[buffer(1)]],
    constant uint&       dst_off [[buffer(2)]],
    constant uint&       src_off [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[dst_off + gid] = bfloat(float(dst[dst_off + gid]) + float(src[src_off + gid]));
}

// Final output norm modulation. Unlike the per-block case, shift and scale add
// the *same* temb row; the two halves of the [2, d] table separate them.
kernel void final_modulate_f16(
    device bfloat*       x         [[buffer(0)]],  // [n, d]
    device const bfloat* table     [[buffer(1)]],  // [2, d]
    device const bfloat* temb      [[buffer(2)]],  // [n, d] or [d]
    constant uint&       d         [[buffer(3)]],
    constant uint&       temb_str  [[buffer(4)]],  // d per token, 0 to broadcast
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    float t = float(temb[ti * temb_str + di]);
    float shift = float(table[di]) + t;
    float scale = float(table[d + di]) + t;
    x[gid] = bfloat(float(x[gid]) * (1.0f + scale) + shift);
}


// ---------- IEEE f16 twins of the VAE decoder kernels --------------------
//
// Identical bodies, `half` storage instead of `bfloat`. These exist because the
// GPU VAE decoder sat at cos_sim 0.9985 against diffusers while the CPU decoder
// was exact, and a per-stage bisection showed the error was distributed rather
// than from any one op: ~0.2% per store (bf16 has 8 mantissa bits) over ~100
// sequential stores. half has 10 mantissa bits, so ~4x less rounding for the
// same 2 bytes, and decoder activations peak near 30 against half's 65504 limit
// so the range is not a concern.
//
// Every kernel here uses its storage type only to load and store, computing in
// float throughout, which is what makes the substitution safe and mechanical.

kernel void silu_h16(
    device half* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]);
    x[gid] = half(v / (1.0 + exp(-v)));
}
kernel void elementwise_mul_h16(
    device half*       a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    a[gid] = half(float(a[gid]) * float(b[gid]));
}
kernel void rms_norm_wf32_h16(
    device half*        x      [[buffer(0)]],   // [n_rows, dim]
    device const float* weight [[buffer(1)]],   // [dim]
    constant uint&      dim    [[buffer(2)]],
    constant float&     eps    [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    uint base = row * dim;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += tpg) { float v = float(x[base + i]); ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(dim) + eps);
    for (uint i = tid; i < dim; i += tpg) {
        x[base + i] = half(float(x[base + i]) * inv * weight[i]);
    }
}
kernel void sigmoid_gate_h16(
    device half*       a [[buffer(0)]],
    device const half* g [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float gv = float(g[gid]);
    a[gid] = half(float(a[gid]) / (1.0f + exp(-gv)));
}
kernel void elementwise_add_h16(
    device half*       a [[buffer(0)]],
    device half*     b [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    a[gid] = half(float(a[gid]) + float(b[gid]));
}
kernel void bias_add_strided_h16(
    device half*       x          [[buffer(0)]],
    device half*     bias       [[buffer(1)]],
    constant uint&     period     [[buffer(2)]],
    constant uint&     bias_len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint bias_idx = (gid / period) % bias_len;
    x[gid] = half(float(x[gid]) + float(bias[bias_idx]));
}
kernel void bias_add_nc_to_nchw_h16(
    device half*       x      [[buffer(0)]],
    device half*     bias   [[buffer(1)]],
    constant uint&     c      [[buffer(2)]],
    constant uint&     hw     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint chw = c * hw;
    uint ni = gid / chw;
    uint pos_in_n = gid % chw;
    uint ci = pos_in_n / hw;
    uint bias_idx = ni * c + ci;
    x[gid] = half(float(x[gid]) + float(bias[bias_idx]));
}
// Zero-pad the *end* of each H/W plane by one row and one column.
//
// The VAE encoder's downsample convs are ZeroPad2d((0,1,0,1)) + a stride-2
// kernel-3 conv with no symmetric padding. MPSGraph's conv takes symmetric
// padding only, so the asymmetry is materialised here and the conv then runs
// with pad 0.
// `avg_down_3d`: the encoder down block's shortcut. Folds a (factor_t,
// factor_s, factor_s) neighbourhood plus channels into one averaged output
// channel, mirroring `vae3d::avg_down_3d`. Frames are padded at the *front*,
// and padded positions contribute zero to the sum but still count in the
// divisor — matching the CPU, which skips them and divides by group_size.
kernel void avg_down_3d_h16(
    device half*     input   [[buffer(0)]],
    device half*     output  [[buffer(1)]],
    constant uint&     in_c    [[buffer(2)]],
    constant uint&     in_t    [[buffer(3)]],
    constant uint&     in_h    [[buffer(4)]],
    constant uint&     in_w    [[buffer(5)]],
    constant uint&     out_c   [[buffer(6)]],
    constant uint&     ft      [[buffer(7)]],
    constant uint&     fs      [[buffer(8)]],
    constant uint&     pad_t   [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint factor = ft * fs * fs;
    uint group_size = in_c * factor / out_c;
    uint oh = in_h / fs;
    uint ow = in_w / fs;
    uint ot = (in_t + pad_t) / ft;
    uint total = out_c * ot * oh * ow;
    if (gid >= total) { return; }

    uint w  = gid % ow;
    uint h  = (gid / ow) % oh;
    uint t  = (gid / (ow * oh)) % ot;
    uint oc = gid / (ow * oh * ot);

    float acc = 0.0f;
    for (uint g = 0u; g < group_size; ++g) {
        uint flat = oc * group_size + g;
        uint c    = flat / factor;
        uint rem  = flat % factor;
        uint it   = rem / (fs * fs);
        uint ih   = (rem / fs) % fs;
        uint iw   = rem % fs;
        int ts = (int)(t * ft + it) - (int)pad_t;
        if (ts < 0) { continue; }
        uint si = ((c * in_t + (uint)ts) * in_h + (h * fs + ih)) * in_w + (w * fs + iw);
        acc += (float)input[si];
    }
    output[gid] = (half)(acc / (float)group_size);
}

kernel void pad_end_1_h16(
    device half*     input  [[buffer(0)]],
    device half*     output [[buffer(1)]],
    constant uint&     c      [[buffer(2)]],
    constant uint&     h      [[buffer(3)]],
    constant uint&     w      [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint w_out = w + 1u;
    uint h_out = h + 1u;
    uint hw_out = h_out * w_out;
    uint ci = gid / hw_out;
    uint pos = gid % hw_out;
    uint hi = pos / w_out;
    uint wi = pos % w_out;
    if (ci >= c) { return; }
    if (hi >= h || wi >= w) { output[gid] = (half)0.0f; return; }
    output[gid] = input[ci * h * w + hi * w + wi];
}

kernel void nearest_upsample_2x_h16(
    const device ushort* input  [[buffer(0)]],
    device ushort*       output [[buffer(1)]],
    constant uint&       h      [[buffer(2)]],
    constant uint&       w      [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= w || gid.y >= h) return;
    uint nc = gid.z;
    uint hi = gid.y;
    uint wi = gid.x;
    ushort v = input[(ulong(nc) * h + hi) * w + wi];
    uint w2 = w * 2u;
    ulong out_base = (ulong(nc) * (h * 2u) + (hi * 2u)) * w2 + (wi * 2u);
    *(device ushort2*)(output + out_base)      = ushort2(v, v);
    *(device ushort2*)(output + out_base + w2) = ushort2(v, v);
}
kernel void rms_norm_channels_h16(
    device half*       x     [[buffer(0)]],  // [C, P]
    device const half* gamma [[buffer(1)]],  // [C]
    constant uint&       c     [[buffer(2)]],
    constant uint&       p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]        // in [0, P)
) {
    float sum = 0.0f;
    for (uint i = 0; i < c; ++i) {
        float v = float(x[i * p + gid]);
        sum += v * v;
    }
    float inv = 1.0f / max(sqrt(sum), 1e-12f);
    float scale = sqrt(float(c));
    for (uint i = 0; i < c; ++i) {
        x[i * p + gid] = half(float(x[i * p + gid]) * inv * scale * float(gamma[i]));
    }
}
kernel void softmax_rows_scaled_h16(
    device half*    x     [[buffer(0)]],
    constant uint&    width [[buffer(1)]],
    constant float&   scale [[buffer(2)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    ulong base = ulong(row) * width;
    float lm = -INFINITY;
    for (uint j = tid; j < width; j += tpg) {
        lm = max(lm, float(x[base + j]) * scale);
    }
    float m = tg_reduce_max(lm, partial, lane, sg, tpg);
    float lsum = 0.0f;
    for (uint j = tid; j < width; j += tpg) {
        float e = exp(float(x[base + j]) * scale - m);
        x[base + j] = half(e);
        lsum += e;
    }
    float sum = tg_reduce_sum(lsum, partial, lane, sg, tpg);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint j = tid; j < width; j += tpg) {
        x[base + j] = half(float(x[base + j]) * inv);
    }
}
kernel void extract_frame_pc_h16(
    device const half* src   [[buffer(0)]],
    device half*       dst   [[buffer(1)]],
    constant uint&       c0    [[buffer(2)]],
    constant uint&       c     [[buffer(3)]],
    constant uint&       t_idx [[buffer(4)]],
    constant uint&       t     [[buffer(5)]],
    constant uint&       p     [[buffer(6)]],
    uint gid [[thread_position_in_grid]]   // over p*c
) {
    uint ci = gid % c;
    uint pi = gid / c;
    dst[gid] = src[((c0 + ci) * t + t_idx) * p + pi];
}
kernel void insert_frame_pc_h16(
    device const half* src   [[buffer(0)]],
    device half*       dst   [[buffer(1)]],
    constant uint&       c     [[buffer(2)]],
    constant uint&       t_idx [[buffer(3)]],
    constant uint&       t     [[buffer(4)]],
    constant uint&       p     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ci = gid % c;
    uint pi = gid / c;
    dst[(ci * t + t_idx) * p + pi] = src[gid];
}
kernel void dup_up_3d_h16(
    device const half* src   [[buffer(0)]],   // [in_c, t, h, w]
    device half*       dst   [[buffer(1)]],   // [out_c, t*ft - drop, h*fs, w*fs]
    constant uint&       in_c  [[buffer(2)]],
    constant uint&       out_c [[buffer(3)]],
    constant uint&       t     [[buffer(4)]],
    constant uint&       h     [[buffer(5)]],
    constant uint&       w     [[buffer(6)]],
    constant uint&       ft    [[buffer(7)]],
    constant uint&       fs    [[buffer(8)]],
    constant uint&       drop  [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ow = w * fs;
    uint oh = h * fs;
    uint ot = t * ft - drop;
    uint wi = gid % ow;
    uint hi = (gid / ow) % oh;
    uint ti = (gid / (ow * oh)) % ot;
    uint oc = gid / (ow * oh * ot);

    uint gt = ti + drop;
    uint tt = gt / ft, it = gt % ft;
    uint hh = hi / fs, ih = hi % fs;
    uint ww = wi / fs, iw = wi % fs;

    uint factor = ft * fs * fs;
    uint repeats = out_c * factor / in_c;
    uint flat = ((oc * ft + it) * fs + ih) * fs + iw;
    uint src_c = flat / repeats;
    dst[gid] = src[(src_c * t + tt) * (h * w) + hh * w + ww];
}
kernel void interleave_time_h16(
    device const half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint&       c   [[buffer(2)]],
    constant uint&       t   [[buffer(3)]],
    constant uint&       p   [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint pi = gid % p;
    uint ti = (gid / p) % (2u * t);
    uint ci = gid / (p * 2u * t);
    uint tt = ti / 2u;
    uint k = ti % 2u;
    dst[gid] = src[((k * c + ci) * t + tt) * p + pi];
}
kernel void transpose_outer_h16(
    device const half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint&       a   [[buffer(2)]],
    constant uint&       b   [[buffer(3)]],
    constant uint&       p   [[buffer(4)]],
    uint gid [[thread_position_in_grid]]   // in [0, a*b*p)
) {
    uint pi = gid % p;
    uint bi = (gid / p) % b;
    uint ai = gid / (p * b);
    dst[(bi * a + ai) * p + pi] = src[gid];
}
kernel void add_shifted_h16(
    device half*       dst     [[buffer(0)]],
    device const half* src     [[buffer(1)]],
    constant uint&       dst_off [[buffer(2)]],
    constant uint&       src_off [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[dst_off + gid] = half(float(dst[dst_off + gid]) + float(src[src_off + gid]));
}

kernel void layer_norm_h16(
    device half*       x       [[buffer(0)]],
    device half*       gamma   [[buffer(1)]],
    device half*       beta    [[buffer(2)]],
    constant uint&     dim     [[buffer(3)]],
    constant float&    eps     [[buffer(4)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint   tid  [[thread_position_in_threadgroup]],
    uint   tpg  [[threads_per_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   gid  [[threadgroup_position_in_grid]]
) {
    ulong row_off = ulong(gid) * dim;
    if (dim <= 2048u && tpg == 256u) {
        float vals[8];
        float ls = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            float v = (i < dim) ? float(x[row_off + i]) : 0.0f;
            vals[k] = v;
            ls += v;
        }
        float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
        float lvar = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                float d = vals[k] - mean;
                lvar += d * d;
            }
        }
        float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
        float inv_std = rsqrt(var + eps);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 256u;
            if (i < dim) {
                x[row_off + i] = half((vals[k] - mean) * inv_std * float(gamma[i]) + float(beta[i]));
            }
        }
        return;
    }
    float ls = 0.0f;
    for (uint i = tid; i < dim; i += tpg) ls += float(x[row_off + i]);
    float mean = tg_reduce_sum(ls, scratch, lane, sg, tpg) / float(dim);
    float lvar = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float d = float(x[row_off + i]) - mean;
        lvar += d * d;
    }
    float var = tg_reduce_sum(lvar, scratch, lane, sg, tpg) / float(dim);
    float inv_std = rsqrt(var + eps);
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(x[row_off + i]);
        x[row_off + i] = half((v - mean) * inv_std * float(gamma[i]) + float(beta[i]));
    }
}
kernel void rms_norm_h16(
    device half*       x      [[buffer(0)]],   // [n_rows, dim]
    device const half* weight [[buffer(1)]],   // [dim]
    constant uint&       dim    [[buffer(2)]],
    constant float&      eps    [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    ulong base = ulong(row) * dim;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(x[base + i]);
        ss += v * v;
    }
    float total = tg_reduce_sum(ss, partial, lane, sg, tpg);
    float inv = rsqrt(total / float(dim) + eps);
    for (uint i = tid; i < dim; i += tpg) {
        x[base + i] = half(float(x[base + i]) * inv * float(weight[i]));
    }
}
kernel void rope_pairs_h16(
    device half*       x    [[buffer(0)]],  // [n, num_heads, head_dim]
    device const half* cosb [[buffer(1)]],  // [n, head_dim]
    device const half* sinb [[buffer(2)]],
    constant uint&       num_heads [[buffer(3)]],
    constant uint&       head_dim  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]       // in [0, n*num_heads*(head_dim/2))
) {
    uint hd2 = head_dim >> 1u;
    uint k = gid % hd2;
    uint nh_idx = gid / hd2;
    uint t = nh_idx / num_heads;
    ulong base = ulong(nh_idx) * head_dim + 2u * k;
    ulong cbase = ulong(t) * head_dim + 2u * k;
    float a = float(x[base]);
    float b = float(x[base + 1u]);
    float c = float(cosb[cbase]);
    float s = float(sinb[cbase]);
    x[base]      = half(a * c - b * s);
    x[base + 1u] = half(a * s + b * c);
}
kernel void modulate_rows_h16(
    device half*       x         [[buffer(0)]],  // [n, d]
    device const half* table     [[buffer(1)]],  // [6, d]
    device const half* temb      [[buffer(2)]],  // [n, 6, d] or [6, d]
    constant uint&       d         [[buffer(3)]],
    constant uint&       temb_str  [[buffer(4)]],  // 6*d per token, 0 to broadcast
    constant uint&       scale_i   [[buffer(5)]],
    constant uint&       shift_i   [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    uint base = ti * temb_str;
    float scale = float(table[scale_i * d + di]) + float(temb[base + scale_i * d + di]);
    float shift = float(table[shift_i * d + di]) + float(temb[base + shift_i * d + di]);
    x[gid] = half(float(x[gid]) * (1.0f + scale) + shift);
}
kernel void gate_rows_h16(
    device half*       x         [[buffer(0)]],
    device const half* table     [[buffer(1)]],
    device const half* temb      [[buffer(2)]],
    constant uint&       d         [[buffer(3)]],
    constant uint&       temb_str  [[buffer(4)]],
    constant uint&       gate_i    [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    float g = float(table[gate_i * d + di])
            + float(temb[ti * temb_str + gate_i * d + di]);
    x[gid] = half(float(x[gid]) * g);
}
kernel void final_modulate_h16(
    device half*       x         [[buffer(0)]],  // [n, d]
    device const half* table     [[buffer(1)]],  // [2, d]
    device const half* temb      [[buffer(2)]],  // [n, d] or [d]
    constant uint&       d         [[buffer(3)]],
    constant uint&       temb_str  [[buffer(4)]],  // d per token, 0 to broadcast
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    float t = float(temb[ti * temb_str + di]);
    float shift = float(table[di]) + t;
    float scale = float(table[d + di]) + t;
    x[gid] = half(float(x[gid]) * (1.0f + scale) + shift);
}
kernel void gelu_h16(
    device half* x [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]);
    float c = 0.7978845608028654;
    // Clamp tanh-arg to avoid Metal's tanh overflow → NaN at large |v|.
    // See the f32 `gelu` kernel for the rationale.
    float arg = clamp(c * (v + 0.044715 * v * v * v), -10.0f, 10.0f);
    x[gid] = half(0.5 * v * (1.0 + tanh(arg)));
}
kernel void permute_lh_to_hl_h16(
    device half*     src    [[buffer(0)]],
    device half*       dst    [[buffer(1)]],
    constant uint&     n      [[buffer(2)]],
    constant uint&     l      [[buffer(3)]],
    constant uint&     h      [[buffer(4)]],
    constant uint&     d      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    // dst layout: [N, H, L, D]
    uint inner = h * d;
    uint hld = h * l * d;
    uint ld = l * d;
    uint ni = gid / hld;
    uint pos = gid % hld;
    uint hi = pos / ld;
    uint pos2 = pos % ld;
    uint li = pos2 / d;
    uint di = pos2 % d;
    // src layout: [N, L, H*D] → src[ni, li, hi*d + di]
    uint src_idx = ni * l * inner + li * inner + hi * d + di;
    dst[gid] = src[src_idx];
}
kernel void permute_hl_to_lh_h16(
    device half*     src    [[buffer(0)]],
    device half*       dst    [[buffer(1)]],
    constant uint&     n      [[buffer(2)]],
    constant uint&     l      [[buffer(3)]],
    constant uint&     h      [[buffer(4)]],
    constant uint&     d      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    // dst layout: [N, L, H*D]
    uint inner = h * d;
    uint l_inner = l * inner;
    uint ni = gid / l_inner;
    uint pos = gid % l_inner;
    uint li = pos / inner;
    uint pos2 = pos % inner;
    uint hi = pos2 / d;
    uint di = pos2 % d;
    // src layout: [N, H, L, D] → src[ni, hi, li, di]
    uint src_idx = ni * h * l * d + hi * l * d + li * d + di;
    dst[gid] = src[src_idx];
}

// ---------- Fused elementwise, layout & video-VAE kernels -----------------

kernel void swiglu_f16(
    device bfloat*       gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float g = float(gate[gid]);
    gate[gid] = bfloat((g / (1.0f + exp(-g))) * float(up[gid]));
}

kernel void swiglu_h16(
    device half*       gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float g = float(gate[gid]);
    gate[gid] = half((g / (1.0f + exp(-g))) * float(up[gid]));
}

// dst[t, d] += src[t, d] * gate[d]
kernel void gate_add_f16(
    device bfloat*       dst  [[buffer(0)]],
    device const bfloat* src  [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    constant uint&       d    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint di = gid % d;
    dst[gid] = bfloat(float(dst[gid]) + float(src[gid]) * float(gate[di]));
}

// dst[t, d] += src[t, d] * (table[gate_i, d] + temb[t * temb_str + gate_i * d + d])
kernel void gate_rows_add_f16(
    device bfloat*       dst       [[buffer(0)]],
    device const bfloat* src       [[buffer(1)]],
    device const bfloat* table     [[buffer(2)]],
    device const bfloat* temb      [[buffer(3)]],
    constant uint&       d         [[buffer(4)]],
    constant uint&       temb_str  [[buffer(5)]],
    constant uint&       gate_i    [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    float g = float(table[gate_i * d + di]) + float(temb[ti * temb_str + gate_i * d + di]);
    dst[gid] = bfloat(float(dst[gid]) + float(src[gid]) * g);
}

kernel void gate_rows_add_h16(
    device half*       dst       [[buffer(0)]],
    device const half* src       [[buffer(1)]],
    device const half* table     [[buffer(2)]],
    device const half* temb      [[buffer(3)]],
    constant uint&     d         [[buffer(4)]],
    constant uint&     temb_str  [[buffer(5)]],
    constant uint&     gate_i    [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ti = gid / d;
    uint di = gid % d;
    float g = float(table[gate_i * d + di]) + float(temb[ti * temb_str + gate_i * d + di]);
    dst[gid] = half(float(dst[gid]) + float(src[gid]) * g);
}

// x[t, d] = gelu(x[t, d] + bias[d])
kernel void bias_gelu_f16(
    device bfloat*       x    [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    constant uint&       d    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]) + float(bias[gid % d]);
    float arg = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
    x[gid] = bfloat(0.5f * v * (1.0f + tanh(arg)));
}

kernel void bias_gelu_h16(
    device half*       x    [[buffer(0)]],
    device const half* bias [[buffer(1)]],
    constant uint&     d    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    float v = float(x[gid]) + float(bias[gid % d]);
    float arg = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
    x[gid] = half(0.5f * v * (1.0f + tanh(arg)));
}

// Column concatenation: out[t, 0..da] = a[t, :], out[t, da..da+db] = b[t, :]
// Bit-preserving u16 copy so it works for both bf16 and half.
kernel void concat_cols_u16(
    device const ushort* a   [[buffer(0)]],
    device const ushort* b   [[buffer(1)]],
    device ushort*       out [[buffer(2)]],
    constant uint&       da  [[buffer(3)]],
    constant uint&       db  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint d_tot = da + db;
    ulong t = gid / d_tot;
    uint col = gid % d_tot;
    out[gid] = (col < da) ? a[t * da + col] : b[t * db + (col - da)];
}

// Extract last `keep` frames from [C, T, P] -> [C, keep, P] in one dispatch.
kernel void tail_frames_u16(
    device const ushort* src  [[buffer(0)]],
    device ushort*       dst  [[buffer(1)]],
    constant uint&       t    [[buffer(2)]],
    constant uint&       keep [[buffer(3)]],
    constant uint&       p    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint kp = keep * p;
    uint ci = gid / kp;
    uint rem = gid % kp;
    uint fi = rem / p;
    uint pi = rem % p;
    uint src_f = (t - keep) + fi;
    dst[gid] = src[(ulong(ci) * t + src_f) * p + pi];
}

// Concatenate [C, ta, P] and [C, tb, P] along time -> [C, ta+tb, P] in one dispatch.
kernel void concat_time_u16(
    device const ushort* a   [[buffer(0)]],
    device const ushort* b   [[buffer(1)]],
    device ushort*       out [[buffer(2)]],
    constant uint&       ta  [[buffer(3)]],
    constant uint&       tb  [[buffer(4)]],
    constant uint&       p   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ttot = ta + tb;
    uint tp = ttot * p;
    uint ci = gid / tp;
    uint rem = gid % tp;
    uint fi = rem / p;
    uint pi = rem % p;
    if (fi < ta) {
        out[gid] = a[(ulong(ci) * ta + fi) * p + pi];
    } else {
        out[gid] = b[(ulong(ci) * tb + (fi - ta)) * p + pi];
    }
}

// Fused Wan VAE channel RMSNorm + SiLU (out-of-place and in-place, bf16 & half).
kernel void rms_norm_channels_silu_f16_out(
    device const bfloat* src   [[buffer(0)]],
    device bfloat*       dst   [[buffer(1)]],
    device const bfloat* gamma [[buffer(2)]],
    constant uint&       c     [[buffer(3)]],
    constant uint&       p     [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    float sum = 0.0f;
    for (uint i = 0; i < c; ++i) {
        float v = float(src[ulong(i) * p + gid]);
        sum += v * v;
    }
    float inv_scale = sqrt(float(c)) / max(sqrt(sum), 1e-12f);
    for (uint i = 0; i < c; ++i) {
        ulong idx = ulong(i) * p + gid;
        float v = float(src[idx]) * inv_scale * float(gamma[i]);
        dst[idx] = bfloat(v / (1.0f + exp(-v)));
    }
}

kernel void rms_norm_channels_silu_h16_out(
    device const half* src   [[buffer(0)]],
    device half*       dst   [[buffer(1)]],
    device const half* gamma [[buffer(2)]],
    constant uint&     c     [[buffer(3)]],
    constant uint&     p     [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    float sum = 0.0f;
    for (uint i = 0; i < c; ++i) {
        float v = float(src[ulong(i) * p + gid]);
        sum += v * v;
    }
    float inv_scale = sqrt(float(c)) / max(sqrt(sum), 1e-12f);
    for (uint i = 0; i < c; ++i) {
        ulong idx = ulong(i) * p + gid;
        float v = float(src[idx]) * inv_scale * float(gamma[i]);
        dst[idx] = half(v / (1.0f + exp(-v)));
    }
}

kernel void rms_norm_channels_silu_f16_inplace(
    device bfloat*       x     [[buffer(0)]],
    device const bfloat* gamma [[buffer(1)]],
    constant uint&       c     [[buffer(2)]],
    constant uint&       p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    float sum = 0.0f;
    for (uint i = 0; i < c; ++i) {
        float v = float(x[ulong(i) * p + gid]);
        sum += v * v;
    }
    float inv_scale = sqrt(float(c)) / max(sqrt(sum), 1e-12f);
    for (uint i = 0; i < c; ++i) {
        ulong idx = ulong(i) * p + gid;
        float v = float(x[idx]) * inv_scale * float(gamma[i]);
        x[idx] = bfloat(v / (1.0f + exp(-v)));
    }
}

kernel void rms_norm_channels_silu_h16_inplace(
    device half*       x     [[buffer(0)]],
    device const half* gamma [[buffer(1)]],
    constant uint&     c     [[buffer(2)]],
    constant uint&     p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    float sum = 0.0f;
    for (uint i = 0; i < c; ++i) {
        float v = float(x[ulong(i) * p + gid]);
        sum += v * v;
    }
    float inv_scale = sqrt(float(c)) / max(sqrt(sum), 1e-12f);
    for (uint i = 0; i < c; ++i) {
        ulong idx = ulong(i) * p + gid;
        float v = float(x[idx]) * inv_scale * float(gamma[i]);
        x[idx] = half(v / (1.0f + exp(-v)));
    }
}

// ---------- Native Apple7 Hardware-MMA GEMM & GEMV ------------------------
//
// On Apple7 (M1 Max), `simdgroup_bfloat8x8` is software-emulated (~0.15 TF/s),
// whereas `simdgroup_float8x8` (unpacking bf16 via `<< 16` into threadgroup
// float tiles) reaches ~5.9 TF/s and `simdgroup_half8x8 -> float8x8` reaches
// ~6.4-7.3 TF/s — beating MPS across all orientations with zero scratch
// buffers, zero casts, zero 4 GiB boundary bugs, and exact bounds checks.

struct BatchedGemmParams {
    uint  M;
    uint  N;
    uint  K;
    uint  align_ok;
    ulong stride_a;
    ulong stride_b;
    ulong stride_c;
};

// 1. BF16 NT (C[M,N] = A[M,K] * B[N,K]^T [+ bias] [+ C]), full fp32 range & accum.
// Vectorized float4 stores to untransposed Bs + hardware simdgroup_load transpose.
template<bool HAS_BIAS, bool ADD_C>
void sgemm_bf16_f32_nt_impl(
    const device ushort* A,
    const device ushort* B,
    device bfloat*       C,
    const device ushort* bias,
    uint M, uint N, uint K, uint align_ok,
    threadgroup float* As,
    threadgroup float* Bs,
    uint2 tgid, uint2 ntg, uint tid, uint sgid
) {
    constexpr uint BM = 64u, BN = 64u, BK = 16u;
    constexpr uint LDA = BK + 4u, LDB = BK + 4u;

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 16u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 2u, lc = (tid & 3u) << 2u;
    const bool fast_tile = (align_ok != 0u) && (m0 + BM <= M) && (n0 + BN <= N) && ((K & 15u) == 0u);

    if (fast_tile) {
        const device ushort* Ap = A + ulong(m0 + lr) * K + lc;
        const device ushort* Bp = B + ulong(n0 + lr) * K + lc;
        threadgroup float4* As_dst = (threadgroup float4*)(As + lr * LDA + lc);
        threadgroup float4* Bs_dst = (threadgroup float4*)(Bs + lr * LDB + lc);
        for (uint k0 = 0; k0 < K; k0 += BK) {
            *As_dst = bf16x4_to_f32x4(*(const device ushort4*)(Ap + k0));
            *Bs_dst = bf16x4_to_f32x4(*(const device ushort4*)(Bp + k0));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_float8x8 af[2], bf[2];
                simdgroup_load(af[0], As + (sm + 0u) * LDA + kk, LDA);
                simdgroup_load(af[1], As + (sm + 8u) * LDA + kk, LDA);
                simdgroup_load(bf[0], Bs + (sn + 0u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_load(bf[1], Bs + (sn + 8u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], af[0], bf[0], acc[0][0]);
                simdgroup_multiply_accumulate(acc[1][0], af[1], bf[0], acc[1][0]);
                simdgroup_multiply_accumulate(acc[0][1], af[0], bf[1], acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][1], af[1], bf[1], acc[1][1]);
                simdgroup_load(bf[0], Bs + (sn + 16u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_load(bf[1], Bs + (sn + 24u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][2], af[0], bf[0], acc[0][2]);
                simdgroup_multiply_accumulate(acc[1][2], af[1], bf[0], acc[1][2]);
                simdgroup_multiply_accumulate(acc[0][3], af[0], bf[1], acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][3], af[1], bf[1], acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint gr = m0 + lr;
        const uint br = n0 + lr;
        for (uint k0 = 0; k0 < K; k0 += BK) {
            #pragma unroll
            for (uint u = 0; u < 4u; ++u) {
                const uint gc = k0 + lc + u;
                As[lr * LDA + lc + u] = (gr < M && gc < K) ? bf16_to_f32(A[ulong(gr) * K + gc]) : 0.0f;
                Bs[lr * LDB + lc + u] = (br < N && gc < K) ? bf16_to_f32(B[ulong(br) * K + gc]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_float8x8 af[2], bf[2];
                simdgroup_load(af[0], As + (sm + 0u) * LDA + kk, LDA);
                simdgroup_load(af[1], As + (sm + 8u) * LDA + kk, LDA);
                simdgroup_load(bf[0], Bs + (sn + 0u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_load(bf[1], Bs + (sn + 8u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], af[0], bf[0], acc[0][0]);
                simdgroup_multiply_accumulate(acc[1][0], af[1], bf[0], acc[1][0]);
                simdgroup_multiply_accumulate(acc[0][1], af[0], bf[1], acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][1], af[1], bf[1], acc[1][1]);
                simdgroup_load(bf[0], Bs + (sn + 16u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_load(bf[1], Bs + (sn + 24u) * LDB + kk, LDB, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][2], af[0], bf[0], acc[0][2]);
                simdgroup_multiply_accumulate(acc[1][2], af[1], bf[0], acc[1][2]);
                simdgroup_multiply_accumulate(acc[0][3], af[0], bf[1], acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][3], af[1], bf[1], acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    float b0[4], b1[4];
    if (HAS_BIAS) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint gc = n0 + sn + j * 8u + fn;
            b0[j] = (gc < N)      ? bf16_to_f32(bias[gc])      : 0.0f;
            b1[j] = (gc + 1u < N) ? bf16_to_f32(bias[gc + 1u]) : 0.0f;
        }
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint gr = m0 + sm + i * 8u + fm;
        if (gr < M) {
            const ulong row_base = ulong(gr) * N;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N) {
                    float v0 = acc[i][j].thread_elements()[0];
                    if (HAS_BIAS) v0 += b0[j];
                    if (ADD_C)    v0 += float(C[row_base + gc]);
                    C[row_base + gc] = bfloat(v0);
                }
                if (gc + 1u < N) {
                    float v1 = acc[i][j].thread_elements()[1];
                    if (HAS_BIAS) v1 += b1[j];
                    if (ADD_C)    v1 += float(C[row_base + gc + 1u]);
                    C[row_base + gc + 1u] = bfloat(v1);
                }
            }
        }
    }
}

kernel void sgemm_bf16_f32_nt(
    const device ushort* A [[buffer(0)]],
    const device ushort* B [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 As_raw[320u]; // 64 * 20 floats
    threadgroup float4 Bs_raw[320u]; // 64 * 20 floats
    sgemm_bf16_f32_nt_impl<false, false>(
        A, B, C, A, M, N, K, align_ok,
        (threadgroup float*)As_raw, (threadgroup float*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_f32_nt_bias(
    const device ushort* A    [[buffer(0)]],
    const device ushort* B    [[buffer(1)]],
    device bfloat*       C    [[buffer(2)]],
    constant uint&       M    [[buffer(3)]],
    constant uint&       N    [[buffer(4)]],
    constant uint&       K    [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    const device ushort* bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 As_raw[320u];
    threadgroup float4 Bs_raw[320u];
    sgemm_bf16_f32_nt_impl<true, false>(
        A, B, C, bias, M, N, K, align_ok,
        (threadgroup float*)As_raw, (threadgroup float*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_f32_nt_add(
    const device ushort* A [[buffer(0)]],
    const device ushort* B [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 As_raw[320u];
    threadgroup float4 Bs_raw[320u];
    sgemm_bf16_f32_nt_impl<false, true>(
        A, B, C, A, M, N, K, align_ok,
        (threadgroup float*)As_raw, (threadgroup float*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_f32_nt_bias_add(
    const device ushort* A    [[buffer(0)]],
    const device ushort* B    [[buffer(1)]],
    device bfloat*       C    [[buffer(2)]],
    constant uint&       M    [[buffer(3)]],
    constant uint&       N    [[buffer(4)]],
    constant uint&       K    [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    const device ushort* bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 As_raw[320u];
    threadgroup float4 Bs_raw[320u];
    sgemm_bf16_f32_nt_impl<true, true>(
        A, B, C, bias, M, N, K, align_ok,
        (threadgroup float*)As_raw, (threadgroup float*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_f32_nt_batched(
    const device ushort*        A [[buffer(0)]],
    const device ushort*        B [[buffer(1)]],
    device bfloat*              C [[buffer(2)]],
    constant BatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 As_raw[320u];
    threadgroup float4 Bs_raw[320u];
    const ulong b = ulong(tgid.z);
    const uint ok = (p.align_ok != 0u && ((p.stride_a & 7ul) == 0ul) && ((p.stride_b & 7ul) == 0ul)) ? 1u : 0u;
    sgemm_bf16_f32_nt_impl<false, false>(
        A + b * p.stride_a, B + b * p.stride_b, C + b * p.stride_c, A,
        p.M, p.N, p.K, ok,
        (threadgroup float*)As_raw, (threadgroup float*)Bs_raw, tgid.xy, ntg.xy, tid, sgid);
}

// 2. BF16 NN (C[M,N] = A[M,K] * B[K,N]), full fp32 range & accum (~5.85 TF/s)
kernel void sgemm_bf16_f32_nn(
    const device ushort* A [[buffer(0)]],
    const device ushort* B [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 16u;
    constexpr uint LDA = BK + 4u, LDB = BN + 4u;
    threadgroup float As[BM * LDA];
    threadgroup float Bs[BK * LDB];

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 16u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ar = tid >> 2u, ac = (tid & 3u) << 2u;
    const uint br = tid >> 4u, bc = (tid & 15u) << 2u;
    const bool fast_tile = (align_ok != 0u) && (m0 + BM <= M) && (n0 + BN <= N) && ((K & 15u) == 0u) && ((N & 3u) == 0u);

    if (fast_tile) {
        const device ushort* Ap = A + ulong(m0 + ar) * K + ac;
        const device ushort* Bp = B + ulong(br) * N + n0 + bc;
        threadgroup float4* As_dst = (threadgroup float4*)(As + ar * LDA + ac);
        threadgroup float4* Bs_dst = (threadgroup float4*)(Bs + br * LDB + bc);
        for (uint k0 = 0; k0 < K; k0 += BK) {
            *As_dst = bf16x4_to_f32x4(*(const device ushort4*)(Ap + k0));
            *Bs_dst = bf16x4_to_f32x4(*(const device ushort4*)(Bp + ulong(k0) * N));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_float8x8 af[2], bf[2];
                simdgroup_load(af[0], As + (sm + 0u) * LDA + kk, LDA);
                simdgroup_load(af[1], As + (sm + 8u) * LDA + kk, LDA);
                simdgroup_load(bf[0], Bs + kk * LDB + (sn + 0u), LDB);
                simdgroup_load(bf[1], Bs + kk * LDB + (sn + 8u), LDB);
                simdgroup_multiply_accumulate(acc[0][0], af[0], bf[0], acc[0][0]);
                simdgroup_multiply_accumulate(acc[1][0], af[1], bf[0], acc[1][0]);
                simdgroup_multiply_accumulate(acc[0][1], af[0], bf[1], acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][1], af[1], bf[1], acc[1][1]);
                simdgroup_load(bf[0], Bs + kk * LDB + (sn + 16u), LDB);
                simdgroup_load(bf[1], Bs + kk * LDB + (sn + 24u), LDB);
                simdgroup_multiply_accumulate(acc[0][2], af[0], bf[0], acc[0][2]);
                simdgroup_multiply_accumulate(acc[1][2], af[1], bf[0], acc[1][2]);
                simdgroup_multiply_accumulate(acc[0][3], af[0], bf[1], acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][3], af[1], bf[1], acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0; k0 < K; k0 += BK) {
            const uint gr = m0 + ar;
            const uint bk = k0 + br;
            #pragma unroll
            for (uint u = 0; u < 4u; ++u) {
                const uint ak = k0 + ac + u;
                const uint bn = n0 + bc + u;
                As[ar * LDA + ac + u] = (gr < M && ak < K) ? bf16_to_f32(A[ulong(gr) * K + ak]) : 0.0f;
                Bs[br * LDB + bc + u] = (bk < K && bn < N) ? bf16_to_f32(B[ulong(bk) * N + bn]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_float8x8 af[2], bf[2];
                simdgroup_load(af[0], As + (sm + 0u) * LDA + kk, LDA);
                simdgroup_load(af[1], As + (sm + 8u) * LDA + kk, LDA);
                simdgroup_load(bf[0], Bs + kk * LDB + (sn + 0u), LDB);
                simdgroup_load(bf[1], Bs + kk * LDB + (sn + 8u), LDB);
                simdgroup_multiply_accumulate(acc[0][0], af[0], bf[0], acc[0][0]);
                simdgroup_multiply_accumulate(acc[1][0], af[1], bf[0], acc[1][0]);
                simdgroup_multiply_accumulate(acc[0][1], af[0], bf[1], acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][1], af[1], bf[1], acc[1][1]);
                simdgroup_load(bf[0], Bs + kk * LDB + (sn + 16u), LDB);
                simdgroup_load(bf[1], Bs + kk * LDB + (sn + 24u), LDB);
                simdgroup_multiply_accumulate(acc[0][2], af[0], bf[0], acc[0][2]);
                simdgroup_multiply_accumulate(acc[1][2], af[1], bf[0], acc[1][2]);
                simdgroup_multiply_accumulate(acc[0][3], af[0], bf[1], acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][3], af[1], bf[1], acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint gr = m0 + sm + i * 8u + fm;
        if (gr < M) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N)      C[ulong(gr) * N + gc]      = bfloat(acc[i][j].thread_elements()[0]);
                if (gc + 1u < N) C[ulong(gr) * N + gc + 1u] = bfloat(acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// 3. Double-buffered BF16 I/O via half8x8 MMA -> float32 accum -> bfloat out
// (NT, BK=16, 12 KB smem, 1 barrier/tile, hardware transpose, ~7.51 TF/s).
template<bool HAS_BIAS, bool ADD_C>
void sgemm_bf16_h16_nt_impl(
    const device ushort* A,
    const device ushort* B,
    device bfloat*       C,
    const device ushort* bias,
    uint M, uint N, uint K, uint align_ok,
    threadgroup half* As,
    threadgroup half* Bs,
    uint2 tgid, uint2 ntg, uint tid, uint sgid
) {
    constexpr uint BM = 64u, BN = 64u, BK = 16u;
    constexpr uint LDA = BK + 8u, LDB = BK + 8u;
    constexpr uint STRIDE_BUF = BM * LDA; // 64 * 24 = 1536 halves

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 32u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 1u, lc = (tid & 1u) << 3u;
    const bool fast_tile = (align_ok != 0u) && (m0 + BM <= M) && (n0 + BN <= N) && ((K & 15u) == 0u) && (K > 0u);

    if (fast_tile) {
        const device ushort* Ap = A + ulong(m0 + lr) * K + lc;
        const device ushort* Bp = B + ulong(n0 + lr) * K + lc;
        // Prologue: load k0 = 0 into buffer 0
        uint4 av = *(const device uint4*)(Ap);
        uint4 bv = *(const device uint4*)(Bp);
        *(threadgroup half4*)(As + lr * LDA + lc)      = bf16x4_to_f16x4(as_type<ushort4>(av.xy));
        *(threadgroup half4*)(As + lr * LDA + lc + 4u) = bf16x4_to_f16x4(as_type<ushort4>(av.zw));
        *(threadgroup half4*)(Bs + lr * LDB + lc)      = bf16x4_to_f16x4(as_type<ushort4>(bv.xy));
        *(threadgroup half4*)(Bs + lr * LDB + lc + 4u) = bf16x4_to_f16x4(as_type<ushort4>(bv.zw));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint buf = 0u;
        for (uint k0 = BK; k0 < K; k0 += BK) {
            uint nxt = buf ^ 1u;
            uint4 nav = *(const device uint4*)(Ap + k0);
            uint4 nbv = *(const device uint4*)(Bp + k0);

            threadgroup half* As_cur = As + buf * STRIDE_BUF;
            threadgroup half* Bs_cur = Bs + buf * STRIDE_BUF;
            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(af[i], As_cur + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(bf[j], Bs_cur + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }

            threadgroup half* As_nxt = As + nxt * STRIDE_BUF;
            threadgroup half* Bs_nxt = Bs + nxt * STRIDE_BUF;
            *(threadgroup half4*)(As_nxt + lr * LDA + lc)      = bf16x4_to_f16x4(as_type<ushort4>(nav.xy));
            *(threadgroup half4*)(As_nxt + lr * LDA + lc + 4u) = bf16x4_to_f16x4(as_type<ushort4>(nav.zw));
            *(threadgroup half4*)(Bs_nxt + lr * LDB + lc)      = bf16x4_to_f16x4(as_type<ushort4>(nbv.xy));
            *(threadgroup half4*)(Bs_nxt + lr * LDB + lc + 4u) = bf16x4_to_f16x4(as_type<ushort4>(nbv.zw));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }

        // Epilogue: compute final tile in `buf`
        threadgroup half* As_cur = As + buf * STRIDE_BUF;
        threadgroup half* Bs_cur = Bs + buf * STRIDE_BUF;
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[4], bf[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(af[i], As_cur + (sm + i * 8u) * LDA + kk, LDA);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(bf[j], Bs_cur + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
    } else {
        const uint gr = m0 + lr;
        const uint br = n0 + lr;
        for (uint k0 = 0; k0 < K; k0 += BK) {
            #pragma unroll
            for (uint u = 0; u < 8u; ++u) {
                const uint gc = k0 + lc + u;
                As[lr * LDA + lc + u] = (gr < M && gc < K) ? half(bf16_to_f32(A[ulong(gr) * K + gc])) : 0.0h;
                Bs[lr * LDB + lc + u] = (br < N && gc < K) ? half(bf16_to_f32(B[ulong(br) * K + gc])) : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(bf[j], Bs + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    float b0[4], b1[4];
    if (HAS_BIAS) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint gc = n0 + sn + j * 8u + fn;
            b0[j] = (gc < N)      ? bf16_to_f32(bias[gc])      : 0.0f;
            b1[j] = (gc + 1u < N) ? bf16_to_f32(bias[gc + 1u]) : 0.0f;
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint gr = m0 + sm + i * 8u + fm;
        if (gr < M) {
            const ulong row_base = ulong(gr) * N;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N) {
                    float v0 = acc[i][j].thread_elements()[0];
                    if (HAS_BIAS) v0 += b0[j];
                    if (ADD_C)    v0 += float(C[row_base + gc]);
                    C[row_base + gc] = bfloat(v0);
                }
                if (gc + 1u < N) {
                    float v1 = acc[i][j].thread_elements()[1];
                    if (HAS_BIAS) v1 += b1[j];
                    if (ADD_C)    v1 += float(C[row_base + gc + 1u]);
                    C[row_base + gc + 1u] = bfloat(v1);
                }
            }
        }
    }
}

kernel void sgemm_bf16_h16_nt(
    const device ushort* A [[buffer(0)]],
    const device ushort* B [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 As_raw[384u]; // 2 * 64 * 24 halves = 6,144 bytes, 16-byte aligned
    threadgroup uint4 Bs_raw[384u]; // 2 * 64 * 24 halves = 6,144 bytes, 16-byte aligned
    sgemm_bf16_h16_nt_impl<false, false>(
        A, B, C, A, M, N, K, align_ok,
        (threadgroup half*)As_raw, (threadgroup half*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_h16_nt_bias(
    const device ushort* A    [[buffer(0)]],
    const device ushort* B    [[buffer(1)]],
    device bfloat*       C    [[buffer(2)]],
    constant uint&       M    [[buffer(3)]],
    constant uint&       N    [[buffer(4)]],
    constant uint&       K    [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    const device ushort* bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 As_raw[384u];
    threadgroup uint4 Bs_raw[384u];
    sgemm_bf16_h16_nt_impl<true, false>(
        A, B, C, bias, M, N, K, align_ok,
        (threadgroup half*)As_raw, (threadgroup half*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_h16_nt_add(
    const device ushort* A [[buffer(0)]],
    const device ushort* B [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 As_raw[384u];
    threadgroup uint4 Bs_raw[384u];
    sgemm_bf16_h16_nt_impl<false, true>(
        A, B, C, A, M, N, K, align_ok,
        (threadgroup half*)As_raw, (threadgroup half*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_h16_nt_bias_add(
    const device ushort* A    [[buffer(0)]],
    const device ushort* B    [[buffer(1)]],
    device bfloat*       C    [[buffer(2)]],
    constant uint&       M    [[buffer(3)]],
    constant uint&       N    [[buffer(4)]],
    constant uint&       K    [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    const device ushort* bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 As_raw[384u];
    threadgroup uint4 Bs_raw[384u];
    sgemm_bf16_h16_nt_impl<true, true>(
        A, B, C, bias, M, N, K, align_ok,
        (threadgroup half*)As_raw, (threadgroup half*)Bs_raw, tgid, ntg, tid, sgid);
}

kernel void sgemm_bf16_h16_nt_batched(
    const device ushort*        A [[buffer(0)]],
    const device ushort*        B [[buffer(1)]],
    device bfloat*              C [[buffer(2)]],
    constant BatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 As_raw[384u];
    threadgroup uint4 Bs_raw[384u];
    const ulong b = ulong(tgid.z);
    const uint ok = (p.align_ok != 0u && ((p.stride_a & 7ul) == 0ul) && ((p.stride_b & 7ul) == 0ul)) ? 1u : 0u;
    sgemm_bf16_h16_nt_impl<false, false>(
        A + b * p.stride_a, B + b * p.stride_b, C + b * p.stride_c, A,
        p.M, p.N, p.K, ok,
        (threadgroup half*)As_raw, (threadgroup half*)Bs_raw, tgid.xy, ntg.xy, tid, sgid);
}

// 4. BF16 I/O via half8x8 MMA -> float32 accum -> bfloat out (NN)
kernel void sgemm_bf16_h16_nn(
    const device ushort* A [[buffer(0)]],
    const device ushort* B [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    constexpr uint LDA = BK + 8u, LDB = BN + 8u;
    threadgroup half As[BM * LDA];
    threadgroup half Bs[BK * LDB];

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 32u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ar = tid >> 2u, ac = (tid & 3u) << 3u;
    const uint br = tid >> 3u, bc = (tid & 7u) << 3u;
    const bool fast_tile = (align_ok != 0u) && (m0 + BM <= M) && (n0 + BN <= N) && ((K & 31u) == 0u) && ((N & 7u) == 0u);

    if (fast_tile) {
        const device ushort* Ap0 = A + ulong(m0 + ar) * K + ac;
        const device ushort* Ap1 = A + ulong(m0 + ar + 32u) * K + ac;
        const device ushort* Bp0 = B + ulong(br) * N + n0 + bc;
        const device ushort* Bp1 = B + ulong(br + 16u) * N + n0 + bc;
        for (uint k0 = 0; k0 < K; k0 += BK) {
            const ulong k0N = ulong(k0) * N;
            uint4 a0 = *(const device uint4*)(Ap0 + k0);
            uint4 a1 = *(const device uint4*)(Ap1 + k0);
            uint4 b0 = *(const device uint4*)(Bp0 + k0N);
            uint4 b1 = *(const device uint4*)(Bp1 + k0N);
            *(threadgroup half4*)(As + ar * LDA + ac)              = bf16x4_to_f16x4(as_type<ushort4>(a0.xy));
            *(threadgroup half4*)(As + ar * LDA + ac + 4u)         = bf16x4_to_f16x4(as_type<ushort4>(a0.zw));
            *(threadgroup half4*)(As + (ar + 32u) * LDA + ac)      = bf16x4_to_f16x4(as_type<ushort4>(a1.xy));
            *(threadgroup half4*)(As + (ar + 32u) * LDA + ac + 4u) = bf16x4_to_f16x4(as_type<ushort4>(a1.zw));
            *(threadgroup half4*)(Bs + br * LDB + bc)              = bf16x4_to_f16x4(as_type<ushort4>(b0.xy));
            *(threadgroup half4*)(Bs + br * LDB + bc + 4u)         = bf16x4_to_f16x4(as_type<ushort4>(b0.zw));
            *(threadgroup half4*)(Bs + (br + 16u) * LDB + bc)      = bf16x4_to_f16x4(as_type<ushort4>(b1.xy));
            *(threadgroup half4*)(Bs + (br + 16u) * LDB + bc + 4u) = bf16x4_to_f16x4(as_type<ushort4>(b1.zw));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + kk * LDB + (sn + j * 8u), LDB);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0; k0 < K; k0 += BK) {
            const uint gr0 = m0 + ar, gr1 = gr0 + 32u;
            const uint bk0 = k0 + br, bk1 = bk0 + 16u;
            #pragma unroll
            for (uint u = 0; u < 8u; ++u) {
                const uint ak = k0 + ac + u;
                const uint bn = n0 + bc + u;
                As[ar * LDA + ac + u]         = (gr0 < M && ak < K) ? half(bf16_to_f32(A[ulong(gr0) * K + ak])) : 0.0h;
                As[(ar + 32u) * LDA + ac + u] = (gr1 < M && ak < K) ? half(bf16_to_f32(A[ulong(gr1) * K + ak])) : 0.0h;
                Bs[br * LDB + bc + u]         = (bk0 < K && bn < N) ? half(bf16_to_f32(B[ulong(bk0) * N + bn])) : 0.0h;
                Bs[(br + 16u) * LDB + bc + u] = (bk1 < K && bn < N) ? half(bf16_to_f32(B[ulong(bk1) * N + bn])) : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + kk * LDB + (sn + j * 8u), LDB);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint gr = m0 + sm + i * 8u + fm;
        if (gr < M) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N)      C[ulong(gr) * N + gc]      = bfloat(acc[i][j].thread_elements()[0]);
                if (gc + 1u < N) C[ulong(gr) * N + gc + 1u] = bfloat(acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// 5. Double-buffered IEEE half NT (C[M,N] = A[M,K] * B[N,K]^T), float32 accum (~7.88 TF/s)
kernel void sgemm_h16_nt(
    const device half* A [[buffer(0)]],
    const device half* B [[buffer(1)]],
    device half*       C [[buffer(2)]],
    constant uint&     M [[buffer(3)]],
    constant uint&     N [[buffer(4)]],
    constant uint&     K [[buffer(5)]],
    constant uint&     align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 16u;
    constexpr uint LDA = BK + 8u, LDB = BK + 8u;
    constexpr uint STRIDE_BUF = BM * LDA;
    threadgroup uint4 As_raw[384u];
    threadgroup uint4 Bs_raw[384u];
    threadgroup half* As = (threadgroup half*)As_raw;
    threadgroup half* Bs = (threadgroup half*)Bs_raw;

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 32u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 1u, lc = (tid & 1u) << 3u;
    const bool fast_tile = (align_ok != 0u) && (m0 + BM <= M) && (n0 + BN <= N) && ((K & 15u) == 0u) && (K > 0u);

    if (fast_tile) {
        const device half* Ap = A + ulong(m0 + lr) * K + lc;
        const device half* Bp = B + ulong(n0 + lr) * K + lc;
        *(threadgroup uint4*)(As + lr * LDA + lc) = *(const device uint4*)(Ap);
        *(threadgroup uint4*)(Bs + lr * LDB + lc) = *(const device uint4*)(Bp);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint buf = 0u;
        for (uint k0 = BK; k0 < K; k0 += BK) {
            uint nxt = buf ^ 1u;
            uint4 nav = *(const device uint4*)(Ap + k0);
            uint4 nbv = *(const device uint4*)(Bp + k0);

            threadgroup half* As_cur = As + buf * STRIDE_BUF;
            threadgroup half* Bs_cur = Bs + buf * STRIDE_BUF;
            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(af[i], As_cur + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(bf[j], Bs_cur + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }

            *(threadgroup uint4*)(As + nxt * STRIDE_BUF + lr * LDA + lc) = nav;
            *(threadgroup uint4*)(Bs + nxt * STRIDE_BUF + lr * LDB + lc) = nbv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }

        threadgroup half* As_cur = As + buf * STRIDE_BUF;
        threadgroup half* Bs_cur = Bs + buf * STRIDE_BUF;
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[4], bf[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(af[i], As_cur + (sm + i * 8u) * LDA + kk, LDA);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(bf[j], Bs_cur + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
    } else {
        const uint gr = m0 + lr;
        const uint br = n0 + lr;
        for (uint k0 = 0; k0 < K; k0 += BK) {
            #pragma unroll
            for (uint u = 0; u < 8u; ++u) {
                const uint gc = k0 + lc + u;
                As[lr * LDA + lc + u] = (gr < M && gc < K) ? A[ulong(gr) * K + gc] : 0.0h;
                Bs[lr * LDB + lc + u] = (br < N && gc < K) ? B[ulong(br) * K + gc] : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(bf[j], Bs + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint gr = m0 + sm + i * 8u + fm;
        if (gr < M) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N)      C[ulong(gr) * N + gc]      = half(acc[i][j].thread_elements()[0]);
                if (gc + 1u < N) C[ulong(gr) * N + gc + 1u] = half(acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// 6. IEEE half NN (C[M,N] = A[M,K] * B[K,N]), float32 accum (~7.0 TF/s)
kernel void sgemm_h16_nn(
    const device half* A [[buffer(0)]],
    const device half* B [[buffer(1)]],
    device half*       C [[buffer(2)]],
    constant uint&     M [[buffer(3)]],
    constant uint&     N [[buffer(4)]],
    constant uint&     K [[buffer(5)]],
    constant uint&     align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    constexpr uint LDA = BK + 8u, LDB = BN + 8u;
    threadgroup half As[BM * LDA];
    threadgroup half Bs[BK * LDB];

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 32u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ar = tid >> 2u, ac = (tid & 3u) << 3u;
    const uint br = tid >> 3u, bc = (tid & 7u) << 3u;
    const bool fast_tile = (align_ok != 0u) && (m0 + BM <= M) && (n0 + BN <= N) && ((K & 31u) == 0u) && ((N & 7u) == 0u);

    if (fast_tile) {
        const device half* Ap0 = A + ulong(m0 + ar) * K + ac;
        const device half* Ap1 = A + ulong(m0 + ar + 32u) * K + ac;
        const device half* Bp0 = B + ulong(br) * N + n0 + bc;
        const device half* Bp1 = B + ulong(br + 16u) * N + n0 + bc;
        for (uint k0 = 0; k0 < K; k0 += BK) {
            *(threadgroup uint4*)(As + ar * LDA + ac)         = *(const device uint4*)(Ap0 + k0);
            *(threadgroup uint4*)(As + (ar + 32u) * LDA + ac) = *(const device uint4*)(Ap1 + k0);
            const ulong k0N = ulong(k0) * N;
            *(threadgroup uint4*)(Bs + br * LDB + bc)         = *(const device uint4*)(Bp0 + k0N);
            *(threadgroup uint4*)(Bs + (br + 16u) * LDB + bc) = *(const device uint4*)(Bp1 + k0N);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + kk * LDB + (sn + j * 8u), LDB);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0; k0 < K; k0 += BK) {
            const uint gr0 = m0 + ar, gr1 = gr0 + 32u;
            const uint bk0 = k0 + br, bk1 = bk0 + 16u;
            #pragma unroll
            for (uint u = 0; u < 8u; ++u) {
                const uint ak = k0 + ac + u;
                const uint bn = n0 + bc + u;
                As[ar * LDA + ac + u]         = (gr0 < M && ak < K) ? A[ulong(gr0) * K + ak] : 0.0h;
                As[(ar + 32u) * LDA + ac + u] = (gr1 < M && ak < K) ? A[ulong(gr1) * K + ak] : 0.0h;
                Bs[br * LDB + bc + u]         = (bk0 < K && bn < N) ? B[ulong(bk0) * N + bn] : 0.0h;
                Bs[(br + 16u) * LDB + bc + u] = (bk1 < K && bn < N) ? B[ulong(bk1) * N + bn] : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + kk * LDB + (sn + j * 8u), LDB);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint gr = m0 + sm + i * 8u + fm;
        if (gr < M) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N)      C[ulong(gr) * N + gc]      = half(acc[i][j].thread_elements()[0]);
                if (gc + 1u < N) C[ulong(gr) * N + gc + 1u] = half(acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// 7. Bandwidth-saturated GEMV / small-M (M <= 8) kernels (NT & NN, bf16 & half)
template<typename T, bool HAS_BIAS, bool ADD_C>
void gemv_nt_epilogue_impl(
    const device T* A, const device T* B, device T* C, const device T* bias,
    uint M, uint N, uint K,
    uint tgid, uint sgid, uint lane
) {
    const uint n = tgid * 8u + sgid;
    if (n >= N) return;
    float acc[8];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) acc[m] = 0.0f;
    const device T* brow = B + ulong(n) * K;
    for (uint k = lane; k < K; k += 32u) {
        float bv = float(brow[k]);
        for (uint m = 0; m < M; ++m) {
            acc[m] += float(A[ulong(m) * K + k]) * bv;
        }
    }
    const float bval = (HAS_BIAS && lane == 0u) ? float(bias[n]) : 0.0f;
    for (uint m = 0; m < M; ++m) {
        float sum = simd_sum(acc[m]);
        if (lane == 0u) {
            if (HAS_BIAS) sum += bval;
            if (ADD_C)    sum += float(C[ulong(m) * N + n]);
            C[ulong(m) * N + n] = T(sum);
        }
    }
}

kernel void gemv_bf16_nt(
    const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { gemv_nt_epilogue_impl<bfloat, false, false>(A, B, C, A, M, N, K, tgid, sgid, lane); }

kernel void gemv_bf16_nt_bias(
    const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    const device bfloat* bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { gemv_nt_epilogue_impl<bfloat, true, false>(A, B, C, bias, M, N, K, tgid, sgid, lane); }

kernel void gemv_bf16_nt_add(
    const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { gemv_nt_epilogue_impl<bfloat, false, true>(A, B, C, A, M, N, K, tgid, sgid, lane); }

kernel void gemv_bf16_nt_bias_add(
    const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    const device bfloat* bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { gemv_nt_epilogue_impl<bfloat, true, true>(A, B, C, bias, M, N, K, tgid, sgid, lane); }

kernel void gemv_h16_nt(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device half* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { gemv_nt_epilogue_impl<half, false, false>(A, B, C, A, M, N, K, tgid, sgid, lane); }

template<typename T>
void gemv_nn_impl(
    const device T* A, const device T* B, device T* C,
    uint M, uint N, uint K,
    threadgroup float* As,
    uint tgid, uint tid
) {
    constexpr uint BK = 32u;
    const uint n = tgid * 256u + tid;
    float acc[8];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) acc[m] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        if (tid < M * BK) {
            uint m = tid / BK, kk = tid % BK;
            uint gk = k0 + kk;
            As[tid] = (gk < K) ? float(A[ulong(m) * K + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n < N) {
            uint k_lim = min(BK, K - k0);
            for (uint kk = 0; kk < k_lim; ++kk) {
                float bv = float(B[ulong(k0 + kk) * N + n]);
                for (uint m = 0; m < M; ++m) {
                    acc[m] += As[m * BK + kk] * bv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (n < N) {
        for (uint m = 0; m < M; ++m) {
            C[ulong(m) * N + n] = T(acc[m]);
        }
    }
}

kernel void gemv_bf16_nn(
    const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[8u * 32u];
    gemv_nn_impl<bfloat>(A, B, C, M, N, K, As, tgid, tid);
}

kernel void gemv_h16_nn(
    const device half* A [[buffer(0)]], const device half* B [[buffer(1)]], device half* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[8u * 32u];
    gemv_nn_impl<half>(A, B, C, M, N, K, As, tgid, tid);
}

// Legacy alias kept for pipeline symbol compatibility (routes to fast f32-unpacked MMA).
kernel void sgemm_bf16_btrans(
    const device ushort* A [[buffer(0)]],
    const device ushort* B [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    constant uint&       align_ok [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]]
) {
    // Dispatched via sgemm_bf16_f32_nt directly; stub kept only if referenced.
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)align_ok;
    (void)tgid; (void)ntg; (void)tid; (void)sgid;
}

// ============================================================================
// Shared fused kernels for HiDream, Wan 2.2, Krea 2, and SDXL
// ============================================================================

// Out-of-place RMSNorm (bf16 & half): eliminates clone_data() before RMSNorm.
template <typename T>
inline void rms_norm_out_impl(
    const device T* src,
    device T*       dst,
    const device T* weight,
    uint            dim,
    float           eps,
    threadgroup float* partial,
    uint            row,
    uint            tid,
    uint            tpg,
    uint            lane,
    uint            sg
) {
    ulong base = ulong(row) * dim;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(src[base + i]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(dim) + eps);
    for (uint i = tid; i < dim; i += tpg) {
        dst[base + i] = T(float(src[base + i]) * inv * float(weight[i]));
    }
}

kernel void rms_norm_f16_out(
    const device bfloat* src    [[buffer(0)]],
    device bfloat*       dst    [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]],
    constant uint&       dim    [[buffer(3)]],
    constant float&      eps    [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    rms_norm_out_impl<bfloat>(src, dst, weight, dim, eps, partial, row, tid, tpg, lane, sg);
}

kernel void rms_norm_h16_out(
    const device half* src    [[buffer(0)]],
    device half*       dst    [[buffer(1)]],
    const device half* weight [[buffer(2)]],
    constant uint&     dim    [[buffer(3)]],
    constant float&    eps    [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    rms_norm_out_impl<half>(src, dst, weight, dim, eps, partial, row, tid, tpg, lane, sg);
}

// Fused out-of-place RMSNorm(f32 weight) + row modulation:
//   dst[r, i] = (src[r, i] * rsqrt(mean(src^2)+eps) * weight[i]) * (1 + scale) + shift
// Replaces clone_data() + rms_norm_wf32 + modulate_rows (3 passes -> 1 pass).
template <typename T>
inline void rms_norm_wf32_modulate_out_impl(
    const device T*     src,
    device T*           dst,
    const device float* weight,
    const device T*     table,
    const device T*     temb,
    uint                dim,
    float               eps,
    uint                temb_str,
    uint                scale_i,
    uint                shift_i,
    threadgroup float*  partial,
    uint                row,
    uint                tid,
    uint                tpg,
    uint                lane,
    uint                sg
) {
    ulong base = ulong(row) * dim;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float v = float(src[base + i]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(dim) + eps);
    ulong tbase = ulong(row) * temb_str;
    uint s_off = scale_i * dim;
    uint h_off = shift_i * dim;
    for (uint i = tid; i < dim; i += tpg) {
        float normed = float(src[base + i]) * inv * weight[i];
        float scale = float(table[s_off + i]) + float(temb[tbase + s_off + i]);
        float shift = float(table[h_off + i]) + float(temb[tbase + h_off + i]);
        dst[base + i] = T(normed * (1.0f + scale) + shift);
    }
}

kernel void rms_norm_wf32_modulate_f16_out(
    const device bfloat* src      [[buffer(0)]],
    device bfloat*       dst      [[buffer(1)]],
    const device float*  weight   [[buffer(2)]],
    const device bfloat* table    [[buffer(3)]],
    const device bfloat* temb     [[buffer(4)]],
    constant uint&       dim      [[buffer(5)]],
    constant float&      eps      [[buffer(6)]],
    constant uint&       temb_str [[buffer(7)]],
    constant uint&       scale_i  [[buffer(8)]],
    constant uint&       shift_i  [[buffer(9)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    rms_norm_wf32_modulate_out_impl<bfloat>(
        src, dst, weight, table, temb, dim, eps, temb_str, scale_i, shift_i, partial, row, tid, tpg, lane, sg);
}

kernel void rms_norm_wf32_modulate_h16_out(
    const device half*  src      [[buffer(0)]],
    device half*        dst      [[buffer(1)]],
    const device float* weight   [[buffer(2)]],
    const device half*  table    [[buffer(3)]],
    const device half*  temb     [[buffer(4)]],
    constant uint&      dim      [[buffer(5)]],
    constant float&     eps      [[buffer(6)]],
    constant uint&      temb_str [[buffer(7)]],
    constant uint&      scale_i  [[buffer(8)]],
    constant uint&      shift_i  [[buffer(9)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    rms_norm_wf32_modulate_out_impl<half>(
        src, dst, weight, table, temb, dim, eps, temb_str, scale_i, shift_i, partial, row, tid, tpg, lane, sg);
}

// Fused out-of-place non-affine LayerNorm + row modulation (Wan 2.2 blocks):
//   dst[r, i] = ((src[r, i] - mean) * inv_std) * (1 + scale) + shift
// Replaces layer_norm_f16_gpu_out + modulate_rows_f16_gpu (2 full passes -> 1 pass).
template <typename T>
inline void layer_norm_modulate_out_impl(
    const device T* src,
    device T*       dst,
    const device T* table,
    const device T* temb,
    uint            dim,
    float           eps,
    uint            temb_str,
    uint            scale_i,
    uint            shift_i,
    threadgroup float* partial,
    uint            row,
    uint            tid,
    uint            tpg,
    uint            lane,
    uint            sg
) {
    ulong base = ulong(row) * dim;
    float sum = 0.0f;
    for (uint i = tid; i < dim; i += tpg) sum += float(src[base + i]);
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = partial[0] / float(dim);

    float var = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float d = float(src[base + i]) - mean;
        var += d * d;
    }
    var = simd_sum(var);
    if (lane == 0) partial[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt(partial[0] / float(dim) + eps);

    ulong tbase = ulong(row) * temb_str;
    uint s_off = scale_i * dim;
    uint h_off = shift_i * dim;
    for (uint i = tid; i < dim; i += tpg) {
        float normed = (float(src[base + i]) - mean) * inv_std;
        float scale = float(table[s_off + i]) + float(temb[tbase + s_off + i]);
        float shift = float(table[h_off + i]) + float(temb[tbase + h_off + i]);
        dst[base + i] = T(normed * (1.0f + scale) + shift);
    }
}

kernel void layer_norm_modulate_f16_out(
    const device bfloat* src      [[buffer(0)]],
    device bfloat*       dst      [[buffer(1)]],
    const device bfloat* table    [[buffer(2)]],
    const device bfloat* temb     [[buffer(3)]],
    constant uint&       dim      [[buffer(4)]],
    constant float&      eps      [[buffer(5)]],
    constant uint&       temb_str [[buffer(6)]],
    constant uint&       scale_i  [[buffer(7)]],
    constant uint&       shift_i  [[buffer(8)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    layer_norm_modulate_out_impl<bfloat>(
        src, dst, table, temb, dim, eps, temb_str, scale_i, shift_i, partial, row, tid, tpg, lane, sg);
}

kernel void layer_norm_modulate_h16_out(
    const device half* src      [[buffer(0)]],
    device half*       dst      [[buffer(1)]],
    const device half* table    [[buffer(2)]],
    const device half* temb     [[buffer(3)]],
    constant uint&     dim      [[buffer(4)]],
    constant float&    eps      [[buffer(5)]],
    constant uint&     temb_str [[buffer(6)]],
    constant uint&     scale_i  [[buffer(7)]],
    constant uint&     shift_i  [[buffer(8)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[32];
    layer_norm_modulate_out_impl<half>(
        src, dst, table, temb, dim, eps, temb_str, scale_i, shift_i, partial, row, tid, tpg, lane, sg);
}

// Fused SwiGLU split: input [n_rows, 2*hidden] ([gate | up]) -> out [n_rows, hidden]
// out[r, j] = silu(in[r, j]) * in[r, hidden + j].
kernel void swiglu_split_f16(
    const device bfloat* in_buf [[buffer(0)]],
    device bfloat*       out    [[buffer(1)]],
    constant uint&       hidden [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong r = ulong(gid) / hidden;
    ulong j = ulong(gid) % hidden;
    ulong base = r * (ulong(hidden) * 2u);
    float g = float(in_buf[base + j]);
    float u = float(in_buf[base + hidden + j]);
    out[gid] = bfloat((g / (1.0f + exp(-g))) * u);
}

kernel void swiglu_split_h16(
    const device half* in_buf [[buffer(0)]],
    device half*       out    [[buffer(1)]],
    constant uint&     hidden [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong r = ulong(gid) / hidden;
    ulong j = ulong(gid) % hidden;
    ulong base = r * (ulong(hidden) * 2u);
    float g = float(in_buf[base + j]);
    float u = float(in_buf[base + hidden + j]);
    out[gid] = half((g / (1.0f + exp(-g))) * u);
}

// Single-dispatch 3-way column split [rows, ca + cb + cc] -> a[rows, ca], b[rows, cb], c[rows, cc].
// Works on both bfloat and half (raw 16-bit elements).
kernel void split_3_u16(
    const device ushort* src [[buffer(0)]],
    device ushort*       a   [[buffer(1)]],
    device ushort*       b   [[buffer(2)]],
    device ushort*       c   [[buffer(3)]],
    constant uint&       ca  [[buffer(4)]],
    constant uint&       cb  [[buffer(5)]],
    constant uint&       cc  [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = ca + cb + cc;
    ulong row = ulong(gid) / total;
    uint col = uint(ulong(gid) % total);
    ushort v = src[gid];
    if (col < ca) {
        a[row * ca + col] = v;
    } else if (col < ca + cb) {
        b[row * cb + (col - ca)] = v;
    } else {
        c[row * cc + (col - ca - cb)] = v;
    }
}

// Single-dispatch 4-way column split [rows, ca + cb + cc + cd] -> a, b, c, d.
kernel void split_4_u16(
    const device ushort* src [[buffer(0)]],
    device ushort*       a   [[buffer(1)]],
    device ushort*       b   [[buffer(2)]],
    device ushort*       c   [[buffer(3)]],
    device ushort*       d   [[buffer(4)]],
    constant uint&       ca  [[buffer(5)]],
    constant uint&       cb  [[buffer(6)]],
    constant uint&       cc  [[buffer(7)]],
    constant uint&       cd  [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = ca + cb + cc + cd;
    ulong row = ulong(gid) / total;
    uint col = uint(ulong(gid) % total);
    ushort v = src[gid];
    if (col < ca) {
        a[row * ca + col] = v;
    } else if (col < ca + cb) {
        b[row * cb + (col - ca)] = v;
    } else if (col < ca + cb + cc) {
        c[row * cc + (col - ca - cb)] = v;
    } else {
        d[row * cd + (col - ca - cb - cc)] = v;
    }
}

// Single-dispatch per-head sequence concatenation:
//   prefix [h, l_pre, dh] ++ suffix [h, l_suf, dh] -> out [h, l_pre + l_suf, dh]
kernel void concat_seq_hl_u16(
    const device ushort* pre [[buffer(0)]],
    const device ushort* suf [[buffer(1)]],
    device ushort*       out [[buffer(2)]],
    constant uint&       l_pre [[buffer(3)]],
    constant uint&       l_suf [[buffer(4)]],
    constant uint&       dh    [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint l_tot = l_pre + l_suf;
    uint elem = gid % dh;
    ulong tok = ulong(gid) / dh;
    uint t = uint(tok % l_tot);
    ulong h = tok / l_tot;
    if (t < l_pre) {
        out[gid] = pre[(h * l_pre + t) * dh + elem];
    } else {
        out[gid] = suf[(h * l_suf + (t - l_pre)) * dh + elem];
    }
}

// Batched im2col producing row-major [N * H_out * W_out, C_in * kH * kW]
// so a single sgemm_a_btrans computes Conv2d across all batches (e.g. N=2 CFG)
// reading conv weights once instead of N times.
kernel void im2col_batched_nhwc_f16(
    const device bfloat* inp   [[buffer(0)]],  // [N, C_in, H_in, W_in]
    device bfloat*       col   [[buffer(1)]],  // [N * H_out * W_out, C_in * kH * kW]
    constant uint&       c_in  [[buffer(2)]],
    constant uint&       h_in  [[buffer(3)]],
    constant uint&       w_in  [[buffer(4)]],
    constant uint&       kh    [[buffer(5)]],
    constant uint&       kw    [[buffer(6)]],
    constant uint&       stride [[buffer(7)]],
    constant uint&       pad   [[buffer(8)]],
    constant uint&       h_out [[buffer(9)]],
    constant uint&       w_out [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint kk = c_in * kh * kw;
    uint hw_out = h_out * w_out;
    uint col_idx = gid % kk;
    ulong row_idx = ulong(gid) / kk;
    uint n_idx = uint(row_idx / hw_out);
    uint spatial = uint(row_idx % hw_out);
    uint oh = spatial / w_out;
    uint ow = spatial % w_out;
    uint kh_kw = kh * kw;
    uint ci = col_idx / kh_kw;
    uint kpos = col_idx % kh_kw;
    uint ky = kpos / kw;
    uint kx = kpos % kw;
    int ih = int(oh * stride + ky) - int(pad);
    int iw = int(ow * stride + kx) - int(pad);
    if (ih >= 0 && ih < int(h_in) && iw >= 0 && iw < int(w_in)) {
        ulong src_off = ((ulong(n_idx) * c_in + ci) * h_in + uint(ih)) * w_in + uint(iw);
        col[gid] = inp[src_off];
    } else {
        col[gid] = bfloat(0.0f);
    }
}

// Fused NHWC -> NCHW + optional per-channel bias:
//   src [N, HW, C] -> dst [N, C, HW], dst[n, c, j] = src[n, j, c] + bias[c]
kernel void nhwc_to_nchw_bias_f16(
    const device bfloat* src  [[buffer(0)]],
    device bfloat*       dst  [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    constant uint&       c    [[buffer(3)]],
    constant uint&       hw   [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint chw = c * hw;
    uint ni = gid / chw;
    uint pos = gid % chw;
    uint ci = pos / hw;
    uint j  = pos % hw;
    ulong src_idx = (ulong(ni) * hw + j) * c + ci;
    dst[gid] = bfloat(float(src[src_idx]) + float(bias[ci]));
}

// ---------- Winograd F(2x2, 3x3), direct small-C 3x3 conv & SDXL fused ops ---

struct WinogradInParams {
    uint N;
    uint C_in;
    uint H;
    uint W;
    uint n_tw;
    uint th_start;
    uint n_th_strip;
};

// Winograd F(2x2, 3x3) input transform: NCHW [N, C_in, H, W] -> V [16, P, C_in]
// where P = N * n_th_strip * n_tw. 128 threads/TG, BC=32 channels, BW=8 tiles.
// Coalesced NCHW reads into 9.1 KB bank-conflict-free smem -> B^T d B -> coalesced V writes.
kernel void winograd_in_f16(
    const device bfloat*       inp   [[buffer(0)]],
    device bfloat*             V_buf [[buffer(1)]],
    constant WinogradInParams& p     [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    // 32 channels x (4 rows x 18 cols + 1 pad = 73 floats/ch) = 2336 floats = 9,344 bytes.
    constexpr uint CH_STRIDE = 73u;
    threadgroup float patch[32u * CH_STRIDE];

    const uint tw0 = tgid.x * 8u;
    const uint c0  = tgid.y * 32u;
    const uint n_idx    = tgid.z / p.n_th_strip;
    const uint th_local = tgid.z % p.n_th_strip;
    const uint th_abs   = p.th_start + th_local;

    // Phase 1: coalesced NCHW load (16 consecutive lanes read 16 consecutive W pixels).
    const uint grp16 = tid >> 4u;  // 0..7
    const uint lx    = tid & 15u;  // 0..15
    for (uint it = 0u; it < 16u; ++it) {
        uint row_id = it * 8u + grp16; // 0..127 -> (lc 0..31, r 0..3)
        uint lc = row_id >> 2u;
        uint r  = row_id & 3u;
        uint c  = c0 + lc;
        int  ih = int(2u * th_abs + r) - 1;
        uint dst_off = lc * CH_STRIDE + r * 18u;
        if (c < p.C_in && ih >= 0 && ih < int(p.H)) {
            const device bfloat* row_p = inp + ((ulong(n_idx) * p.C_in + c) * p.H + uint(ih)) * p.W;
            int iw0 = int(2u * tw0 + lx) - 1;
            patch[dst_off + lx] = (iw0 >= 0 && iw0 < int(p.W)) ? float(row_p[uint(iw0)]) : 0.0f;
            if (lx < 2u) {
                int iw1 = int(2u * tw0 + 16u + lx) - 1;
                patch[dst_off + 16u + lx] = (iw1 >= 0 && iw1 < int(p.W)) ? float(row_p[uint(iw1)]) : 0.0f;
            }
        } else {
            patch[dst_off + lx] = 0.0f;
            if (lx < 2u) {
                patch[dst_off + 16u + lx] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: B^T d B transform + coalesced writes along C_in (32 consecutive lanes = 32 channels).
    const uint lc  = tid & 31u;
    const uint sg  = tid >> 5u; // 0..3
    const uint c   = c0 + lc;
    const ulong P  = ulong(p.N) * p.n_th_strip * p.n_tw;
    const ulong stride_alpha = P * p.C_in;

    if (c < p.C_in) {
        const uint ch_base = lc * CH_STRIDE;
        for (uint ltw = sg; ltw < 8u; ltw += 4u) {
            uint tw = tw0 + ltw;
            if (tw >= p.n_tw) continue;
            uint s0 = 2u * ltw;
            float d00 = patch[ch_base +  0u + s0 + 0u], d01 = patch[ch_base +  0u + s0 + 1u], d02 = patch[ch_base +  0u + s0 + 2u], d03 = patch[ch_base +  0u + s0 + 3u];
            float d10 = patch[ch_base + 18u + s0 + 0u], d11 = patch[ch_base + 18u + s0 + 1u], d12 = patch[ch_base + 18u + s0 + 2u], d13 = patch[ch_base + 18u + s0 + 3u];
            float d20 = patch[ch_base + 36u + s0 + 0u], d21 = patch[ch_base + 36u + s0 + 1u], d22 = patch[ch_base + 36u + s0 + 2u], d23 = patch[ch_base + 36u + s0 + 3u];
            float d30 = patch[ch_base + 54u + s0 + 0u], d31 = patch[ch_base + 54u + s0 + 1u], d32 = patch[ch_base + 54u + s0 + 2u], d33 = patch[ch_base + 54u + s0 + 3u];

            // t = B^T * d
            float t00 = d00 - d20, t01 = d01 - d21, t02 = d02 - d22, t03 = d03 - d23;
            float t10 = d10 + d20, t11 = d11 + d21, t12 = d12 + d22, t13 = d13 + d23;
            float t20 = d20 - d10, t21 = d21 - d11, t22 = d22 - d12, t23 = d23 - d13;
            float t30 = d10 - d30, t31 = d11 - d31, t32 = d12 - d32, t33 = d13 - d33;

            // v = t * B
            const ulong p_idx = ulong(tgid.z) * p.n_tw + tw;
            const ulong base  = p_idx * p.C_in + c;
            V_buf[ 0ul * stride_alpha + base] = bfloat(t00 - t02);
            V_buf[ 1ul * stride_alpha + base] = bfloat(t01 + t02);
            V_buf[ 2ul * stride_alpha + base] = bfloat(t02 - t01);
            V_buf[ 3ul * stride_alpha + base] = bfloat(t01 - t03);

            V_buf[ 4ul * stride_alpha + base] = bfloat(t10 - t12);
            V_buf[ 5ul * stride_alpha + base] = bfloat(t11 + t12);
            V_buf[ 6ul * stride_alpha + base] = bfloat(t12 - t11);
            V_buf[ 7ul * stride_alpha + base] = bfloat(t11 - t13);

            V_buf[ 8ul * stride_alpha + base] = bfloat(t20 - t22);
            V_buf[ 9ul * stride_alpha + base] = bfloat(t21 + t22);
            V_buf[10ul * stride_alpha + base] = bfloat(t22 - t21);
            V_buf[11ul * stride_alpha + base] = bfloat(t21 - t23);

            V_buf[12ul * stride_alpha + base] = bfloat(t30 - t32);
            V_buf[13ul * stride_alpha + base] = bfloat(t31 + t32);
            V_buf[14ul * stride_alpha + base] = bfloat(t32 - t31);
            V_buf[15ul * stride_alpha + base] = bfloat(t31 - t33);
        }
    }
}

struct WinogradOutParams {
    uint N;
    uint C_out;
    uint H;
    uint W;
    uint n_tw;
    uint th_start;
    uint n_th_strip;
    uint flags; // bit0=bias[C_out], bit1=temb[N,C_out], bit2=residual[N,C_out,H,W]
};

// Winograd F(2x2, 3x3) output transform: M [16, P, C_out] -> NCHW [N, C_out, H, W]
// with optional fused bias, per-batch temb broadcast add, and residual add.
kernel void winograd_out_f16(
    const device bfloat*        M_buf    [[buffer(0)]],
    device bfloat*              out      [[buffer(1)]],
    const device bfloat*        bias     [[buffer(2)]],
    const device bfloat*        temb     [[buffer(3)]],
    const device bfloat*        residual [[buffer(4)]],
    constant WinogradOutParams& p        [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    // 32 channels x (2 rows x 16 cols + 1 pad = 33 floats/ch) = 1056 floats = 4,224 bytes.
    constexpr uint Y_STRIDE = 33u;
    threadgroup float y_stg[32u * Y_STRIDE];

    const uint tw0 = tgid.x * 8u;
    const uint c0  = tgid.y * 32u;
    const uint n_idx    = tgid.z / p.n_th_strip;
    const uint th_local = tgid.z % p.n_th_strip;
    const uint th_abs   = p.th_start + th_local;

    const bool has_bias = (p.flags & 1u) != 0u;
    const bool has_temb = (p.flags & 2u) != 0u;
    const bool has_res  = (p.flags & 4u) != 0u;

    // Phase 1: coalesced reads from M_buf along C_out -> A^T M A + bias/temb -> y_stg.
    const uint lc  = tid & 31u;
    const uint sg  = tid >> 5u; // 0..3
    const uint c   = c0 + lc;
    const ulong P  = ulong(p.N) * p.n_th_strip * p.n_tw;
    const ulong stride_alpha = P * p.C_out;

    if (c < p.C_out) {
        float add_val = 0.0f;
        if (has_bias) add_val += float(bias[c]);
        if (has_temb) add_val += float(temb[ulong(n_idx) * p.C_out + c]);
        const uint ch_base = lc * Y_STRIDE;

        for (uint ltw = sg; ltw < 8u; ltw += 4u) {
            uint tw = tw0 + ltw;
            if (tw >= p.n_tw) continue;
            const ulong p_idx = ulong(tgid.z) * p.n_tw + tw;
            const ulong base  = p_idx * p.C_out + c;

            float m00 = float(M_buf[ 0ul * stride_alpha + base]);
            float m01 = float(M_buf[ 1ul * stride_alpha + base]);
            float m02 = float(M_buf[ 2ul * stride_alpha + base]);
            float m03 = float(M_buf[ 3ul * stride_alpha + base]);
            float m10 = float(M_buf[ 4ul * stride_alpha + base]);
            float m11 = float(M_buf[ 5ul * stride_alpha + base]);
            float m12 = float(M_buf[ 6ul * stride_alpha + base]);
            float m13 = float(M_buf[ 7ul * stride_alpha + base]);
            float m20 = float(M_buf[ 8ul * stride_alpha + base]);
            float m21 = float(M_buf[ 9ul * stride_alpha + base]);
            float m22 = float(M_buf[10ul * stride_alpha + base]);
            float m23 = float(M_buf[11ul * stride_alpha + base]);
            float m30 = float(M_buf[12ul * stride_alpha + base]);
            float m31 = float(M_buf[13ul * stride_alpha + base]);
            float m32 = float(M_buf[14ul * stride_alpha + base]);
            float m33 = float(M_buf[15ul * stride_alpha + base]);

            // t = A^T * m
            float t00 = m00 + m10 + m20, t01 = m01 + m11 + m21, t02 = m02 + m12 + m22, t03 = m03 + m13 + m23;
            float t10 = m10 - m20 - m30, t11 = m11 - m21 - m31, t12 = m12 - m22 - m32, t13 = m13 - m23 - m33;

            // y = t * A + add_val
            y_stg[ch_base +  0u + 2u * ltw + 0u] = (t00 + t01 + t02) + add_val;
            y_stg[ch_base +  0u + 2u * ltw + 1u] = (t01 - t02 - t03) + add_val;
            y_stg[ch_base + 16u + 2u * ltw + 0u] = (t10 + t11 + t12) + add_val;
            y_stg[ch_base + 16u + 2u * ltw + 1u] = (t11 - t12 - t13) + add_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: coalesced NCHW stores (16 consecutive lanes write 16 consecutive W pixels).
    const uint grp16 = tid >> 4u; // 0..7
    const uint lx    = tid & 15u; // 0..15
    const uint ow    = 2u * tw0 + lx;
    if (ow < p.W) {
        for (uint it = 0u; it < 8u; ++it) {
            uint row_id = it * 8u + grp16; // 0..63 -> (lc 0..31, dy 0..1)
            uint lc_w = row_id >> 1u;
            uint dy   = row_id & 1u;
            uint c_w  = c0 + lc_w;
            uint oh   = 2u * th_abs + dy;
            if (c_w < p.C_out && oh < p.H) {
                ulong dst_idx = ((ulong(n_idx) * p.C_out + c_w) * p.H + oh) * p.W + ow;
                float v = y_stg[lc_w * Y_STRIDE + dy * 16u + lx];
                if (has_res) v += float(residual[dst_idx]);
                out[dst_idx] = bfloat(v);
            }
        }
    }
}

struct DirectConv3x3Params {
    uint N;
    uint in_c;
    uint out_c;
    uint H;
    uint W;
    uint has_bias;
};

// Zero-scratch direct 3x3 stride-1 pad-1 conv for small out_channels <= 16
// (e.g., VAE conv_out 128->3 @ 1024x1024, UNet conv_out 320->4 @ 128x128).
// Eliminates 2.4 GB im2col allocation and runs in ~1 ms at 1024x1024.
kernel void conv2d_3x3_direct_f16(
    const device bfloat*          inp    [[buffer(0)]],
    const device bfloat*          weight [[buffer(1)]],
    const device bfloat*          bias   [[buffer(2)]],
    device bfloat*                out    [[buffer(3)]],
    constant DirectConv3x3Params& p      [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float patch[18u * 18u];
    const uint lx  = lid.x;
    const uint ly  = lid.y;
    const uint tid = ly * 16u + lx;
    const uint ox  = tgid.x * 16u + lx;
    const uint oy  = tgid.y * 16u + ly;
    const uint n_idx = tgid.z;
    const uint oc_n = p.out_c;

    float acc[16];
    for (uint oc = 0u; oc < oc_n; ++oc) {
        acc[oc] = (p.has_bias != 0u) ? float(bias[oc]) : 0.0f;
    }

    const int base_y = int(tgid.y * 16u) - 1;
    const int base_x = int(tgid.x * 16u) - 1;
    const ulong n_in_off = ulong(n_idx) * p.in_c;

    for (uint ic = 0u; ic < p.in_c; ++ic) {
        const ulong ic_off = (n_in_off + ic) * p.H * p.W;
        for (uint idx = tid; idx < 324u; idx += 256u) {
            uint py = idx / 18u;
            uint px = idx % 18u;
            int iy = base_y + int(py);
            int ix = base_x + int(px);
            patch[idx] = (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W))
                ? float(inp[ic_off + ulong(uint(iy)) * p.W + uint(ix)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint p0 = ly * 18u + lx;
        float v00 = patch[p0 +  0u], v01 = patch[p0 +  1u], v02 = patch[p0 +  2u];
        float v10 = patch[p0 + 18u], v11 = patch[p0 + 19u], v12 = patch[p0 + 20u];
        float v20 = patch[p0 + 36u], v21 = patch[p0 + 37u], v22 = patch[p0 + 38u];

        for (uint oc = 0u; oc < oc_n; ++oc) {
            const device bfloat* w = weight + (ulong(oc) * p.in_c + ic) * 9u;
            float s = acc[oc];
            s = fma(v00, float(w[0]), s);
            s = fma(v01, float(w[1]), s);
            s = fma(v02, float(w[2]), s);
            s = fma(v10, float(w[3]), s);
            s = fma(v11, float(w[4]), s);
            s = fma(v12, float(w[5]), s);
            s = fma(v20, float(w[6]), s);
            s = fma(v21, float(w[7]), s);
            s = fma(v22, float(w[8]), s);
            acc[oc] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (oy < p.H && ox < p.W) {
        const ulong n_out_off = ulong(n_idx) * oc_n;
        const ulong hw_off = ulong(oy) * p.W + ox;
        const ulong hw_tot = ulong(p.H) * p.W;
        for (uint oc = 0u; oc < oc_n; ++oc) {
            out[(n_out_off + oc) * hw_tot + hw_off] = bfloat(acc[oc]);
        }
    }
}

// Fused out-of-place GroupNorm + NCHW->NHWC transpose.
// Replaces clone_data + groupnorm_f16 + nchw_to_nhwc_f16 (3 ops -> 1).
kernel void groupnorm_nchw_to_nhwc_f16_out(
    const device bfloat* src        [[buffer(0)]],
    device bfloat*       dst        [[buffer(1)]],
    const device bfloat* gamma      [[buffer(2)]],
    const device bfloat* beta       [[buffer(3)]],
    constant uint&       group_size [[buffer(4)]],
    constant uint&       cg         [[buffer(5)]],
    constant uint&       hw         [[buffer(6)]],
    constant uint&       num_groups [[buffer(7)]],
    constant float&      eps        [[buffer(8)]],
    threadgroup float*   scratch    [[threadgroup(0)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint gid  [[threadgroup_position_in_grid]]
) {
    uint group_idx = gid;
    ulong group_offset = ulong(group_idx) * group_size;
    uint n_idx = group_idx / num_groups;
    uint g     = group_idx % num_groups;
    uint total_c = num_groups * cg;

    float mean, inv_std;
    if ((hw & 3u) == 0u) {
        const device ushort* src_u16 = (const device ushort*)src;
        uint hw4 = hw >> 2u;
        float local_sum = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(src_u16 + c_off + (j4 << 2u)));
                local_sum += (v.x + v.y) + (v.z + v.w);
            }
        }
        mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
        float local_var = 0.0f;
        for (uint ci = 0u; ci < cg; ++ci) {
            ulong c_off = group_offset + ulong(ci) * hw;
            for (uint j4 = tid; j4 < hw4; j4 += tpg) {
                float4 v = bf16x4_to_f32x4(*(const device ushort4*)(src_u16 + c_off + (j4 << 2u)));
                float4 d = v - mean;
                local_var += dot(d, d);
            }
        }
        float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
        inv_std = rsqrt(var + eps);
    } else {
        float local_sum = 0.0f;
        for (uint i = tid; i < group_size; i += tpg) local_sum += float(src[group_offset + i]);
        mean = tg_reduce_sum(local_sum, scratch, lane, sg, tpg) / float(group_size);
        float local_var = 0.0f;
        for (uint i = tid; i < group_size; i += tpg) {
            float d = float(src[group_offset + i]) - mean;
            local_var += d * d;
        }
        float var = tg_reduce_sum(local_var, scratch, lane, sg, tpg) / float(group_size);
        inv_std = rsqrt(var + eps);
    }

    const ulong dst_n_base = ulong(n_idx) * hw * total_c;
    for (uint ci = 0u; ci < cg; ++ci) {
        uint ch = g * cg + ci;
        float sc = inv_std * float(gamma[ch]);
        float sh = float(beta[ch]) - mean * sc;
        ulong c_off = group_offset + ulong(ci) * hw;
        for (uint j = tid; j < hw; j += tpg) {
            float v = float(src[c_off + j]);
            dst[dst_n_base + ulong(j) * total_c + ch] = bfloat(v * sc + sh);
        }
    }
}

// Fused NHWC->NCHW + residual add (3D grid (hw, c, n), zero integer divisions).
// dst[n, c, j] = src[n, j, c] + residual[n, c, j]
kernel void nhwc_to_nchw_add_f16(
    const device bfloat* src      [[buffer(0)]],
    const device bfloat* residual [[buffer(1)]],
    device bfloat*       dst      [[buffer(2)]],
    constant uint&       c        [[buffer(3)]],
    constant uint&       hw       [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= hw || gid.y >= c) return;
    ulong nchw_idx = (ulong(gid.z) * c + gid.y) * hw + gid.x;
    ulong nhwc_idx = (ulong(gid.z) * hw + gid.x) * c + gid.y;
    dst[nchw_idx] = bfloat(float(src[nhwc_idx]) + float(residual[nchw_idx]));
}

// Vectorized 2D GeGLU split (hidden % 4 == 0, zero integer divisions).
kernel void geglu_split_vec4_f16(
    const device ushort* in_buf [[buffer(0)]],
    device bfloat*       out    [[buffer(1)]],
    constant uint&       hidden [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x << 2u;
    if (col >= hidden) return;
    ulong row_in  = ulong(gid.y) * (ulong(hidden) * 2u);
    ulong row_out = ulong(gid.y) * hidden;
    float4 a = bf16x4_to_f32x4(*(const device ushort4*)(in_buf + row_in + col));
    float4 b = bf16x4_to_f32x4(*(const device ushort4*)(in_buf + row_in + hidden + col));
    float4 arg = clamp(0.7978845608028654f * (b + 0.044715f * b * b * b), float4(-10.0f), float4(10.0f));
    float4 res = a * (0.5f * b * (1.0f + tanh(arg)));
    out[row_out + col + 0u] = bfloat(res.x);
    out[row_out + col + 1u] = bfloat(res.y);
    out[row_out + col + 2u] = bfloat(res.z);
    out[row_out + col + 3u] = bfloat(res.w);
}

// Vectorized 2D channel concat (8 bf16 = 16 bytes per thread via uint4, zero divisions).
kernel void cat_channels_vec4_f16(
    const device uint4* a   [[buffer(0)]],
    const device uint4* b   [[buffer(1)]],
    device uint4*       out [[buffer(2)]],
    constant uint&      ca_v [[buffer(3)]], // (ca * hw) / 8
    constant uint&      cb_v [[buffer(4)]], // (cb * hw) / 8
    uint2 gid [[thread_position_in_grid]]
) {
    uint tot_v = ca_v + cb_v;
    uint vi = gid.x;
    if (vi >= tot_v) return;
    ulong ni = ulong(gid.y);
    out[ni * tot_v + vi] = (vi < ca_v) ? a[ni * ca_v + vi] : b[ni * cb_v + (vi - ca_v)];
}

// ============================================================================
// Block-32 Weight-Only Quantized Apple7 MMA GEMM & GEMV (Q8_0 & Q4_0)
//   - Q8_0: B_data [N, K] int8 + B_scales [N, K/32] half  (1.88x smaller than bf16)
//   - Q4_0: B_data [N, K/2] packed nibbles (offset +8) + B_scales [N, K/32] half (3.56x smaller)
//   - BM=64, BN=64, BK=32 (1 exact quant group per K-tile, 10 KB smem -> 2 TGs/core)
//   - Fused optional bias and residual accumulate epilogues (<HAS_BIAS, ADD_C>).
// ============================================================================

template<bool HAS_BIAS, bool ADD_C>
void sgemm_q8_0_h16_nt_impl(
    const device ushort* A,
    const device char*   B_data,
    const device half*   B_scales,
    device bfloat*       C,
    const device ushort* bias,
    uint M, uint N, uint K, uint align_ok,
    threadgroup half* As,
    threadgroup half* Bs,
    uint2 tgid, uint2 ntg, uint tid, uint sgid
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    constexpr uint LDA = 40u, LDB = 40u; // 32 + 8 pad: 16B aligned rows, zero bank conflicts

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 32u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 1u;          // 0..63
    const uint lc = (tid & 1u) << 4u;   // 0 or 16
    const uint gr = m0 + lr;
    const uint br = n0 + lr;
    const uint n_groups = K >> 5u;

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        // Load A [64, 32] (16 bf16 -> half per thread)
        if (gr < M) {
            if (align_ok != 0u) {
                const device ushort* ap = A + ulong(gr) * K + k0 + lc;
                uint4 av0 = *(const device uint4*)(ap);
                uint4 av1 = *(const device uint4*)(ap + 8u);
                *(threadgroup half4*)(As + lr * LDA + lc +  0u) = bf16x4_to_f16x4(as_type<ushort4>(av0.xy));
                *(threadgroup half4*)(As + lr * LDA + lc +  4u) = bf16x4_to_f16x4(as_type<ushort4>(av0.zw));
                *(threadgroup half4*)(As + lr * LDA + lc +  8u) = bf16x4_to_f16x4(as_type<ushort4>(av1.xy));
                *(threadgroup half4*)(As + lr * LDA + lc + 12u) = bf16x4_to_f16x4(as_type<ushort4>(av1.zw));
            } else {
                const ulong row_off = ulong(gr) * K + k0 + lc;
                #pragma unroll
                for (uint u = 0u; u < 16u; ++u) {
                    As[lr * LDA + lc + u] = half(bf16_to_f32(A[row_off + u]));
                }
            }
        } else {
            *(threadgroup half4*)(As + lr * LDA + lc +  0u) = half4(0.0h);
            *(threadgroup half4*)(As + lr * LDA + lc +  4u) = half4(0.0h);
            *(threadgroup half4*)(As + lr * LDA + lc +  8u) = half4(0.0h);
            *(threadgroup half4*)(As + lr * LDA + lc + 12u) = half4(0.0h);
        }

        // Load & dequantize B [64, 32] Q8_0 (16 int8 * 1 half scale per thread)
        if (br < N) {
            half sc = B_scales[ulong(br) * n_groups + (k0 >> 5u)];
            const device char4* bp = (const device char4*)(B_data + ulong(br) * K + k0 + lc);
            *(threadgroup half4*)(Bs + lr * LDB + lc +  0u) = half4(bp[0]) * sc;
            *(threadgroup half4*)(Bs + lr * LDB + lc +  4u) = half4(bp[1]) * sc;
            *(threadgroup half4*)(Bs + lr * LDB + lc +  8u) = half4(bp[2]) * sc;
            *(threadgroup half4*)(Bs + lr * LDB + lc + 12u) = half4(bp[3]) * sc;
        } else {
            *(threadgroup half4*)(Bs + lr * LDB + lc +  0u) = half4(0.0h);
            *(threadgroup half4*)(Bs + lr * LDB + lc +  4u) = half4(0.0h);
            *(threadgroup half4*)(Bs + lr * LDB + lc +  8u) = half4(0.0h);
            *(threadgroup half4*)(Bs + lr * LDB + lc + 12u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[4], bf[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(bf[j], Bs + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    float b0[4], b1[4];
    if (HAS_BIAS) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint gc = n0 + sn + j * 8u + fn;
            b0[j] = (gc < N)      ? bf16_to_f32(bias[gc])      : 0.0f;
            b1[j] = (gc + 1u < N) ? bf16_to_f32(bias[gc + 1u]) : 0.0f;
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint row = m0 + sm + i * 8u + fm;
        if (row < M) {
            const ulong row_base = ulong(row) * N;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N) {
                    float v0 = acc[i][j].thread_elements()[0];
                    if (HAS_BIAS) v0 += b0[j];
                    if (ADD_C)    v0 += float(C[row_base + gc]);
                    C[row_base + gc] = bfloat(v0);
                }
                if (gc + 1u < N) {
                    float v1 = acc[i][j].thread_elements()[1];
                    if (HAS_BIAS) v1 += b1[j];
                    if (ADD_C)    v1 += float(C[row_base + gc + 1u]);
                    C[row_base + gc + 1u] = bfloat(v1);
                }
            }
        }
    }
}

template<bool HAS_BIAS, bool ADD_C>
void sgemm_q4_0_h16_nt_impl(
    const device ushort* A,
    const device uchar*  B_data,
    const device half*   B_scales,
    device bfloat*       C,
    const device ushort* bias,
    uint M, uint N, uint K, uint align_ok,
    threadgroup half* As,
    threadgroup half* Bs,
    uint2 tgid, uint2 ntg, uint tid, uint sgid
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    constexpr uint LDA = 40u, LDB = 40u;

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 32u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 1u;          // 0..63
    const uint lc = (tid & 1u) << 4u;   // 0 or 16
    const uint gr = m0 + lr;
    const uint br = n0 + lr;
    const uint n_groups = K >> 5u;
    const uint half_k = K >> 1u;

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        if (gr < M) {
            if (align_ok != 0u) {
                const device ushort* ap = A + ulong(gr) * K + k0 + lc;
                uint4 av0 = *(const device uint4*)(ap);
                uint4 av1 = *(const device uint4*)(ap + 8u);
                *(threadgroup half4*)(As + lr * LDA + lc +  0u) = bf16x4_to_f16x4(as_type<ushort4>(av0.xy));
                *(threadgroup half4*)(As + lr * LDA + lc +  4u) = bf16x4_to_f16x4(as_type<ushort4>(av0.zw));
                *(threadgroup half4*)(As + lr * LDA + lc +  8u) = bf16x4_to_f16x4(as_type<ushort4>(av1.xy));
                *(threadgroup half4*)(As + lr * LDA + lc + 12u) = bf16x4_to_f16x4(as_type<ushort4>(av1.zw));
            } else {
                const ulong row_off = ulong(gr) * K + k0 + lc;
                #pragma unroll
                for (uint u = 0u; u < 16u; ++u) {
                    As[lr * LDA + lc + u] = half(bf16_to_f32(A[row_off + u]));
                }
            }
        } else {
            *(threadgroup half4*)(As + lr * LDA + lc +  0u) = half4(0.0h);
            *(threadgroup half4*)(As + lr * LDA + lc +  4u) = half4(0.0h);
            *(threadgroup half4*)(As + lr * LDA + lc +  8u) = half4(0.0h);
            *(threadgroup half4*)(As + lr * LDA + lc + 12u) = half4(0.0h);
        }

        // Load & dequantize B [64, 32] Q4_0 (8 packed bytes -> 16 halfs per thread)
        if (br < N) {
            half sc = B_scales[ulong(br) * n_groups + (k0 >> 5u)];
            const device uchar4* bp = (const device uchar4*)(B_data + ulong(br) * half_k + (k0 >> 1u) + (lc >> 1u));
            uchar4 b0 = bp[0];
            uchar4 b1 = bp[1];
            half4 lo0 = half4(b0 & uchar4(uchar(15))) - half4(8.0h);
            half4 hi0 = half4(b0 >> uchar4(uchar(4))) - half4(8.0h);
            half4 lo1 = half4(b1 & uchar4(uchar(15))) - half4(8.0h);
            half4 hi1 = half4(b1 >> uchar4(uchar(4))) - half4(8.0h);
            *(threadgroup half4*)(Bs + lr * LDB + lc +  0u) = half4(lo0.x, hi0.x, lo0.y, hi0.y) * sc;
            *(threadgroup half4*)(Bs + lr * LDB + lc +  4u) = half4(lo0.z, hi0.z, lo0.w, hi0.w) * sc;
            *(threadgroup half4*)(Bs + lr * LDB + lc +  8u) = half4(lo1.x, hi1.x, lo1.y, hi1.y) * sc;
            *(threadgroup half4*)(Bs + lr * LDB + lc + 12u) = half4(lo1.z, hi1.z, lo1.w, hi1.w) * sc;
        } else {
            *(threadgroup half4*)(Bs + lr * LDB + lc +  0u) = half4(0.0h);
            *(threadgroup half4*)(Bs + lr * LDB + lc +  4u) = half4(0.0h);
            *(threadgroup half4*)(Bs + lr * LDB + lc +  8u) = half4(0.0h);
            *(threadgroup half4*)(Bs + lr * LDB + lc + 12u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[4], bf[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(af[i], As + (sm + i * 8u) * LDA + kk, LDA);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(bf[j], Bs + (sn + j * 8u) * LDB + kk, LDB, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    float b0[4], b1[4];
    if (HAS_BIAS) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint gc = n0 + sn + j * 8u + fn;
            b0[j] = (gc < N)      ? bf16_to_f32(bias[gc])      : 0.0f;
            b1[j] = (gc + 1u < N) ? bf16_to_f32(bias[gc + 1u]) : 0.0f;
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint row = m0 + sm + i * 8u + fm;
        if (row < M) {
            const ulong row_base = ulong(row) * N;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N) {
                    float v0 = acc[i][j].thread_elements()[0];
                    if (HAS_BIAS) v0 += b0[j];
                    if (ADD_C)    v0 += float(C[row_base + gc]);
                    C[row_base + gc] = bfloat(v0);
                }
                if (gc + 1u < N) {
                    float v1 = acc[i][j].thread_elements()[1];
                    if (HAS_BIAS) v1 += b1[j];
                    if (ADD_C)    v1 += float(C[row_base + gc + 1u]);
                    C[row_base + gc + 1u] = bfloat(v1);
                }
            }
        }
    }
}

#define SGEMM_QUANT_KERNEL(NAME, IMPL, DATA_T, HAS_BIAS, ADD_C) \
kernel void NAME(                                                \
    const device ushort* A        [[buffer(0)]],                 \
    const device DATA_T* B_data   [[buffer(1)]],                 \
    const device half*   B_scales [[buffer(2)]],                 \
    device bfloat*       C        [[buffer(3)]],                 \
    constant uint&       M        [[buffer(4)]],                 \
    constant uint&       N        [[buffer(5)]],                 \
    constant uint&       K        [[buffer(6)]],                 \
    constant uint&       align_ok [[buffer(7)]],                 \
    const device ushort* bias     [[buffer(8)]],                 \
    uint2 tgid [[threadgroup_position_in_grid]],                 \
    uint2 ntg  [[threadgroups_per_grid]],                        \
    uint  tid  [[thread_index_in_threadgroup]],                  \
    uint  sgid [[simdgroup_index_in_threadgroup]]                \
) {                                                              \
    threadgroup uint4 As_raw[320u];                              \
    threadgroup uint4 Bs_raw[320u];                              \
    IMPL<HAS_BIAS, ADD_C>(                                       \
        A, B_data, B_scales, C, bias, M, N, K, align_ok,         \
        (threadgroup half*)As_raw, (threadgroup half*)Bs_raw,    \
        tgid, ntg, tid, sgid);                                   \
}

SGEMM_QUANT_KERNEL(sgemm_q8_0_h16_nt,          sgemm_q8_0_h16_nt_impl, char,  false, false)
SGEMM_QUANT_KERNEL(sgemm_q8_0_h16_nt_bias,     sgemm_q8_0_h16_nt_impl, char,  true,  false)
SGEMM_QUANT_KERNEL(sgemm_q8_0_h16_nt_add,      sgemm_q8_0_h16_nt_impl, char,  false, true)
SGEMM_QUANT_KERNEL(sgemm_q8_0_h16_nt_bias_add, sgemm_q8_0_h16_nt_impl, char,  true,  true)

SGEMM_QUANT_KERNEL(sgemm_q4_0_h16_nt,          sgemm_q4_0_h16_nt_impl, uchar, false, false)
SGEMM_QUANT_KERNEL(sgemm_q4_0_h16_nt_bias,     sgemm_q4_0_h16_nt_impl, uchar, true,  false)
SGEMM_QUANT_KERNEL(sgemm_q4_0_h16_nt_add,      sgemm_q4_0_h16_nt_impl, uchar, false, true)
SGEMM_QUANT_KERNEL(sgemm_q4_0_h16_nt_bias_add, sgemm_q4_0_h16_nt_impl, uchar, true,  true)

// Full-f32-range Apple7 MMA quantized NT GEMM (BM=64, BN=64, BK=16, 256 threads,
// 10 KB smem -> 2 TGs/core). Used when `scoped_f32_sgemm(true)` is active (e.g.
// Flux mlp2/linear2 and HiDream down_proj whose activations can exceed fp16 max).
template<bool IS_Q4, bool HAS_BIAS, bool ADD_C>
void sgemm_quant_f32_nt_impl(
    const device ushort* A,
    const device uchar*  B_data,
    const device half*   B_scales,
    device bfloat*       C,
    const device ushort* bias,
    uint M, uint N, uint K, uint align_ok,
    threadgroup float* As,
    threadgroup float* Bs,
    uint2 tgid, uint2 ntg, uint tid, uint sgid
) {
    constexpr uint BM = 64u, BN = 64u, BK = 16u;
    constexpr uint LDA = 20u, LDB = 20u; // 16 + 4 pad: 16B aligned float4 rows

    uint flat = tgid.y * ntg.x + tgid.x;
    uint grp = flat / (8u * ntg.y), rem = flat % (8u * ntg.y);
    uint fx = grp * 8u, cw = min(8u, ntg.x - fx);
    uint m0 = (rem / cw) * BM, n0 = (fx + rem % cw) * BN;
    const uint sm = (sgid >> 1u) * 16u, sn = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 2u;         // 0..63
    const uint lc = (tid & 3u) << 2u;  // 0, 4, 8, 12
    const uint gr = m0 + lr;
    const uint br = n0 + lr;
    const uint n_groups = K >> 5u;

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        if (gr < M) {
            if (align_ok != 0u) {
                *(threadgroup float4*)(As + lr * LDA + lc) =
                    bf16x4_to_f32x4(*(const device ushort4*)(A + ulong(gr) * K + k0 + lc));
            } else {
                const ulong row_off = ulong(gr) * K + k0 + lc;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    As[lr * LDA + lc + u] = bf16_to_f32(A[row_off + u]);
                }
            }
        } else {
            *(threadgroup float4*)(As + lr * LDA + lc) = float4(0.0f);
        }

        if (br < N) {
            float sc = float(B_scales[ulong(br) * n_groups + (k0 >> 5u)]);
            if (IS_Q4) {
                ulong boff = ulong(br) * (K >> 1u) + ((k0 + lc) >> 1u);
                uchar b0 = B_data[boff];
                uchar b1 = B_data[boff + 1u];
                float4 qv = float4(
                    float(int(b0 & 15u) - 8),
                    float(int(b0 >> 4u) - 8),
                    float(int(b1 & 15u) - 8),
                    float(int(b1 >> 4u) - 8)
                );
                *(threadgroup float4*)(Bs + lr * LDB + lc) = qv * sc;
            } else {
                const device char4* bp = (const device char4*)(B_data + ulong(br) * K + k0 + lc);
                *(threadgroup float4*)(Bs + lr * LDB + lc) = float4(*bp) * sc;
            }
        } else {
            *(threadgroup float4*)(Bs + lr * LDB + lc) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 af[2], bf[2];
            simdgroup_load(af[0], As + (sm + 0u) * LDA + kk, LDA);
            simdgroup_load(af[1], As + (sm + 8u) * LDA + kk, LDA);
            simdgroup_load(bf[0], Bs + (sn + 0u) * LDB + kk, LDB, ulong2(0, 0), true);
            simdgroup_load(bf[1], Bs + (sn + 8u) * LDB + kk, LDB, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], af[0], bf[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[1][0], af[1], bf[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[0][1], af[0], bf[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][1], af[1], bf[1], acc[1][1]);
            simdgroup_load(bf[0], Bs + (sn + 16u) * LDB + kk, LDB, ulong2(0, 0), true);
            simdgroup_load(bf[1], Bs + (sn + 24u) * LDB + kk, LDB, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][2], af[0], bf[0], acc[0][2]);
            simdgroup_multiply_accumulate(acc[1][2], af[1], bf[0], acc[1][2]);
            simdgroup_multiply_accumulate(acc[0][3], af[0], bf[1], acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][3], af[1], bf[1], acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tid & 31u, qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    float b0[4], b1[4];
    if (HAS_BIAS) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint gc = n0 + sn + j * 8u + fn;
            b0[j] = (gc < N)      ? bf16_to_f32(bias[gc])      : 0.0f;
            b1[j] = (gc + 1u < N) ? bf16_to_f32(bias[gc + 1u]) : 0.0f;
        }
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint row = m0 + sm + i * 8u + fm;
        if (row < M) {
            const ulong row_base = ulong(row) * N;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint gc = n0 + sn + j * 8u + fn;
                if (gc < N) {
                    float v0 = acc[i][j].thread_elements()[0];
                    if (HAS_BIAS) v0 += b0[j];
                    if (ADD_C)    v0 += float(C[row_base + gc]);
                    C[row_base + gc] = bfloat(v0);
                }
                if (gc + 1u < N) {
                    float v1 = acc[i][j].thread_elements()[1];
                    if (HAS_BIAS) v1 += b1[j];
                    if (ADD_C)    v1 += float(C[row_base + gc + 1u]);
                    C[row_base + gc + 1u] = bfloat(v1);
                }
            }
        }
    }
}

#define SGEMM_QUANT_F32_KERNEL(NAME, IS_Q4, HAS_BIAS, ADD_C)      \
kernel void NAME(                                                  \
    const device ushort* A        [[buffer(0)]],                   \
    const device uchar*  B_data   [[buffer(1)]],                   \
    const device half*   B_scales [[buffer(2)]],                   \
    device bfloat*       C        [[buffer(3)]],                   \
    constant uint&       M        [[buffer(4)]],                   \
    constant uint&       N        [[buffer(5)]],                   \
    constant uint&       K        [[buffer(6)]],                   \
    constant uint&       align_ok [[buffer(7)]],                   \
    const device ushort* bias     [[buffer(8)]],                   \
    uint2 tgid [[threadgroup_position_in_grid]],                   \
    uint2 ntg  [[threadgroups_per_grid]],                          \
    uint  tid  [[thread_index_in_threadgroup]],                    \
    uint  sgid [[simdgroup_index_in_threadgroup]]                  \
) {                                                                \
    threadgroup float4 As_raw[320u];                               \
    threadgroup float4 Bs_raw[320u];                               \
    sgemm_quant_f32_nt_impl<IS_Q4, HAS_BIAS, ADD_C>(               \
        A, B_data, B_scales, C, bias, M, N, K, align_ok,           \
        (threadgroup float*)As_raw, (threadgroup float*)Bs_raw,    \
        tgid, ntg, tid, sgid);                                     \
}

SGEMM_QUANT_F32_KERNEL(sgemm_q8_0_f32_nt,          false, false, false)
SGEMM_QUANT_F32_KERNEL(sgemm_q8_0_f32_nt_bias,     false, true,  false)
SGEMM_QUANT_F32_KERNEL(sgemm_q8_0_f32_nt_add,      false, false, true)
SGEMM_QUANT_F32_KERNEL(sgemm_q8_0_f32_nt_bias_add, false, true,  true)

SGEMM_QUANT_F32_KERNEL(sgemm_q4_0_f32_nt,          true,  false, false)
SGEMM_QUANT_F32_KERNEL(sgemm_q4_0_f32_nt_bias,     true,  true,  false)
SGEMM_QUANT_F32_KERNEL(sgemm_q4_0_f32_nt_add,      true,  false, true)
SGEMM_QUANT_F32_KERNEL(sgemm_q4_0_f32_nt_bias_add, true,  true,  true)

template<bool IS_Q4, bool HAS_BIAS, bool ADD_C>
void gemv_quant_nt_impl(
    const device ushort* A,
    const device uchar*  B_data,
    const device half*   B_scales,
    device bfloat*       C,
    const device ushort* bias,
    uint M, uint N, uint K,
    uint tgid, uint sgid, uint lane
) {
    uint col = tgid * 8u + sgid;
    if (col >= N) return;
    uint n_groups = K >> 5u;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const ulong scale_row = ulong(col) * n_groups;
    const ulong data_row  = IS_Q4 ? (ulong(col) * (K >> 1u)) : (ulong(col) * K);

    for (uint g = 0u; g < n_groups; ++g) {
        float sc = float(B_scales[scale_row + g]);
        float w;
        if (IS_Q4) {
            uchar packed = B_data[data_row + (g << 4u) + (lane >> 1u)];
            uint nib = ((lane & 1u) == 0u) ? (packed & 15u) : (packed >> 4u);
            w = float(int(nib) - 8) * sc;
        } else {
            char qv = as_type<char>(B_data[data_row + (g << 5u) + lane]);
            w = float(qv) * sc;
        }
        uint k_idx = (g << 5u) + lane;
        for (uint r = 0u; r < M; ++r) {
            acc[r] = fma(bf16_to_f32(A[ulong(r) * K + k_idx]), w, acc[r]);
        }
    }
    float bv = HAS_BIAS ? bf16_to_f32(bias[col]) : 0.0f;
    for (uint r = 0u; r < M; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u) {
            if (HAS_BIAS) s += bv;
            if (ADD_C)    s += float(C[ulong(r) * N + col]);
            C[ulong(r) * N + col] = bfloat(s);
        }
    }
}

#define GEMV_QUANT_KERNEL(NAME, IS_Q4, HAS_BIAS, ADD_C) \
kernel void NAME(                                        \
    const device ushort* A        [[buffer(0)]],         \
    const device uchar*  B_data   [[buffer(1)]],         \
    const device half*   B_scales [[buffer(2)]],         \
    device bfloat*       C        [[buffer(3)]],         \
    constant uint&       M        [[buffer(4)]],         \
    constant uint&       N        [[buffer(5)]],         \
    constant uint&       K        [[buffer(6)]],         \
    const device ushort* bias     [[buffer(7)]],         \
    uint tgid [[threadgroup_position_in_grid]],          \
    uint sgid [[simdgroup_index_in_threadgroup]],        \
    uint lane [[thread_index_in_simdgroup]]              \
) {                                                      \
    gemv_quant_nt_impl<IS_Q4, HAS_BIAS, ADD_C>(          \
        A, B_data, B_scales, C, bias, M, N, K, tgid, sgid, lane); \
}

GEMV_QUANT_KERNEL(gemv_q8_0_nt,          false, false, false)
GEMV_QUANT_KERNEL(gemv_q8_0_nt_bias,     false, true,  false)
GEMV_QUANT_KERNEL(gemv_q8_0_nt_add,      false, false, true)
GEMV_QUANT_KERNEL(gemv_q8_0_nt_bias_add, false, true,  true)

GEMV_QUANT_KERNEL(gemv_q4_0_nt,          true,  false, false)
GEMV_QUANT_KERNEL(gemv_q4_0_nt_bias,     true,  true,  false)
GEMV_QUANT_KERNEL(gemv_q4_0_nt_add,      true,  false, true)
GEMV_QUANT_KERNEL(gemv_q4_0_nt_bias_add, true,  true,  true)

// ============================================================================
// Orthonormal Block Fast Walsh-Hadamard Transform (bf16 [M, K], block <= 512)
//   - Used by SVDQuant (W = U_r V_r^T + Q4_0((W - U_r V_r^T) H^T) H),
//     Leech Lambda_24 VQ, and Kerdock MUB ETF MLPs (pilot d=256, baseline d=512).
//   - Uses uniform uint2 grid & threadgroup attributes (valid MSL across all SDKs).
// ============================================================================
kernel void fwht_block_bf16(
    const device bfloat* in_buf     [[buffer(0)]],
    device bfloat*       out_buf    [[buffer(1)]],
    constant uint&       K          [[buffer(2)]],
    constant uint&       block_size [[buffer(3)]],
    constant uint&       num_blocks [[buffer(4)]],
    uint2                tgid       [[threadgroup_position_in_grid]],
    uint2                tid2       [[thread_position_in_threadgroup]]
) {
    const uint blk = tgid.x;
    const uint row = tgid.y;
    const uint tid = tid2.x;
    if (blk >= num_blocks) return;

    threadgroup float smem[512];
    const uint base = row * K + blk * block_size;
    smem[tid] = float(in_buf[base + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 1u; h < block_size; h <<= 1u) {
        const uint partner = tid ^ h;
        const float a = smem[tid];
        const float b = smem[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = ((tid & h) == 0u) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sqrt = rsqrt(float(block_size));
    out_buf[base + tid] = bfloat(smem[tid] * inv_sqrt);
}

// ============================================================================
// Zero-Permute Strided 2-Segment GQA FlashAttention (D=128, bf16 I/O, f32 accum)
//   - Serves Flux, HiDream-O1 (single & batched CFG w/ cached prefix KV), and
//     Krea 2 (single & batched CFG w/ per-batch ragged seq_kv) with ZERO layout
//     permutes and ZERO KV-concat / blit_copy dispatches.
//   - BMR=32, BNR=16, LD=136 -> 13,056 B smem (<16 KB -> 2 TGs/core).
// ============================================================================
struct StridedGqaD128Params {
    uint  L_q;
    uint  n_q_heads;
    uint  n_kv_heads;
    float scale_log2;
    uint  q_row_s;
    uint  q_head_s;
    uint  q_batch_s;
    uint  k_row_s;
    uint  k_head_s;
    uint  k_batch_s;
    uint  v_row_s;
    uint  v_head_s;
    uint  v_batch_s;
    uint  o_row_s;
    uint  o_head_s;
    uint  o_batch_s;
    uint  mask_mode;        // 0 = None, 1 = Causal, 2 = HybridPrefixCausal(causal_prefix)
    uint  causal_prefix;
    uint  q_head_start;
    uint  q_head_count;
    uint  suf_valid[4];     // per-batch valid key count in live K/V
    uint  pre_len[4];       // per-batch prefix KV-cache key count in K_pre/V_pre (0 = unused)
    uint  pre_head_s[4];    // head stride inside K_pre/V_pre (= pre_len[b] * 128)
    uint  pre_batch_off[4]; // element offset into K_pre/V_pre for batch b
};

kernel void flash_attention_gqa_strided_bf16_d128(
    const device bfloat*           Q     [[buffer(0)]],
    const device bfloat*           K     [[buffer(1)]],
    const device bfloat*           V     [[buffer(2)]],
    const device bfloat*           K_pre [[buffer(3)]],
    const device bfloat*           V_pre [[buffer(4)]],
    device bfloat*                 O     [[buffer(5)]],
    constant StridedGqaD128Params& p     [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint gid  [[threadgroup_position_in_grid]]
) {
    constexpr uint D   = 128u;
    constexpr uint NDK = 16u;
    constexpr uint BMR = 32u;
    constexpr uint BNR = 16u;
    constexpr uint NS  = 2u;
    constexpr uint LD  = 136u; // 128 + 8 pad: 16B aligned rows, zero bank conflicts

    threadgroup half4 smem_raw[1632u]; // (32 + 16) * 136 halves = 13,056 B (< 16 KB -> 2 TGs/core)
    threadgroup half* qtile  = (threadgroup half*)smem_raw;
    threadgroup half* kvtile = qtile + BMR * LD;

    const uint L_q = p.L_q;
    const uint n_qb = (L_q + BMR - 1u) / BMR;
    const uint nh   = gid / n_qb;
    const uint qb   = gid % n_qb;
    const uint q0   = qb * BMR;

    const uint batch_idx = nh / p.q_head_count;
    const uint qh_idx    = p.q_head_start + (nh % p.q_head_count);
    const uint n_rep     = p.n_q_heads / p.n_kv_heads;
    const uint kvh_idx   = qh_idx / n_rep;

    const uint pre_len   = p.pre_len[batch_idx];
    const uint suf_valid = p.suf_valid[batch_idx];
    const uint total_kv  = pre_len + suf_valid;
    const uint q0_global = pre_len + q0;
    uint kv_limit = total_kv;
    if (p.mask_mode == 1u) {
        kv_limit = min(total_kv, q0_global + BMR);
    } else if (p.mask_mode == 2u && (q0_global + BMR) <= p.causal_prefix) {
        kv_limit = min(total_kv, q0_global + BMR);
    }

    const ulong q_base     = ulong(batch_idx) * p.q_batch_s + ulong(qh_idx)  * p.q_head_s;
    const ulong k_base     = ulong(batch_idx) * p.k_batch_s + ulong(kvh_idx) * p.k_head_s;
    const ulong v_base     = ulong(batch_idx) * p.v_batch_s + ulong(kvh_idx) * p.v_head_s;
    const ulong o_base     = ulong(batch_idx) * p.o_batch_s + ulong(qh_idx)  * p.o_head_s;
    const ulong k_pre_base = ulong(p.pre_batch_off[batch_idx]) + ulong(kvh_idx) * p.pre_head_s[batch_idx];
    const ulong v_pre_base = k_pre_base;

    const uint r0   = sgid * 8u;
    const uint lane = tid & 31u;
    const uint qid  = lane >> 2u;
    const uint frow = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fcol = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const uint gq_lane   = q0 + r0 + frow;
    const uint gq_global = pre_len + gq_lane;

    #pragma unroll
    for (uint i = tid * 4u; i < BMR * D; i += 512u) {
        uint r = i >> 7u;
        uint c = i & 127u;
        uint gq = q0 + r;
        *(threadgroup half4*)(qtile + r * LD + c) =
            (gq < L_q) ? load_as_half4(Q + q_base + ulong(gq) * p.q_row_s + c) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_frag[NDK];
    #pragma unroll
    for (uint dk = 0; dk < NDK; ++dk) {
        o_frag[dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    const float scale_log2 = p.scale_log2;

    for (uint kv0 = 0u; kv0 < kv_limit; kv0 += BNR) {
        // Load K tile into kvtile
        #pragma unroll
        for (uint i = tid * 4u; i < BNR * D; i += 512u) {
            uint r = i >> 7u;
            uint c = i & 127u;
            uint gk = kv0 + r;
            half4 kv_val;
            if (gk < pre_len) {
                kv_val = load_as_half4(K_pre + k_pre_base + ulong(gk) * D + c);
            } else if (gk < total_kv) {
                kv_val = load_as_half4(K + k_base + ulong(gk - pre_len) * p.k_row_s + c);
            } else {
                kv_val = half4(0.0h);
            }
            *(threadgroup half4*)(kvtile + r * LD + c) = kv_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_frag[NS];
        s_frag[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_frag[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            simdgroup_half8x8 qf, kf0, kf1;
            simdgroup_load(qf,  qtile  + r0 * LD + dk * 8u, LD);
            simdgroup_load(kf0, kvtile + 0u * LD + dk * 8u, LD, ulong2(0, 0), true);
            simdgroup_load(kf1, kvtile + 8u * LD + dk * 8u, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_frag[0], qf, kf0, s_frag[0]);
            simdgroup_multiply_accumulate(s_frag[1], qf, kf1, s_frag[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V tile into kvtile while softmax executes in registers right after barrier
        #pragma unroll
        for (uint i = tid * 4u; i < BNR * D; i += 512u) {
            uint r = i >> 7u;
            uint c = i & 127u;
            uint gk = kv0 + r;
            half4 vv_val;
            if (gk < pre_len) {
                vv_val = load_as_half4(V_pre + v_pre_base + ulong(gk) * D + c);
            } else if (gk < total_kv) {
                vv_val = load_as_half4(V + v_base + ulong(gk - pre_len) * p.v_row_s + c);
            } else {
                vv_val = half4(0.0h);
            }
            *(threadgroup half4*)(kvtile + r * LD + c) = vv_val;
        }

        const bool full_kv = (kv0 + BNR <= total_kv) && (
            p.mask_mode == 0u ||
            (p.mask_mode == 1u && kv0 + BNR <= q0_global) ||
            (p.mask_mode == 2u && (q0_global >= p.causal_prefix || kv0 + BNR <= q0_global))
        );

        float m_loc = m_run;
        if (full_kv) {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                m_loc = max(m_loc, s_frag[j].thread_elements()[0] * scale_log2);
                m_loc = max(m_loc, s_frag[j].thread_elements()[1] * scale_log2);
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                const uint gc0 = kv0 + j * 8u + fcol;
                const uint gc1 = gc0 + 1u;
                bool ok0 = gc0 < total_kv;
                bool ok1 = gc1 < total_kv;
                if (p.mask_mode == 1u) {
                    ok0 = ok0 && (gc0 <= gq_global);
                    ok1 = ok1 && (gc1 <= gq_global);
                } else if (p.mask_mode == 2u && gq_global < p.causal_prefix) {
                    ok0 = ok0 && (gc0 <= gq_global);
                    ok1 = ok1 && (gc1 <= gq_global);
                }
                if (ok0) m_loc = max(m_loc, s_frag[j].thread_elements()[0] * scale_log2);
                if (ok1) m_loc = max(m_loc, s_frag[j].thread_elements()[1] * scale_log2);
            }
        }
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 8u));
        const float factor = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_loc);

        simdgroup_half8x8 pf[NS];
        float lsum = 0.0f;
        if (full_kv) {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                const float p0 = exp2(s_frag[j].thread_elements()[0] * scale_log2 - m_loc);
                const float p1 = exp2(s_frag[j].thread_elements()[1] * scale_log2 - m_loc);
                pf[j].thread_elements()[0] = half(p0);
                pf[j].thread_elements()[1] = half(p1);
                lsum += p0 + p1;
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < NS; ++j) {
                const uint gc0 = kv0 + j * 8u + fcol;
                const uint gc1 = gc0 + 1u;
                bool ok0 = gc0 < total_kv;
                bool ok1 = gc1 < total_kv;
                if (p.mask_mode == 1u) {
                    ok0 = ok0 && (gc0 <= gq_global);
                    ok1 = ok1 && (gc1 <= gq_global);
                } else if (p.mask_mode == 2u && gq_global < p.causal_prefix) {
                    ok0 = ok0 && (gc0 <= gq_global);
                    ok1 = ok1 && (gc1 <= gq_global);
                }
                const float p0 = ok0 ? exp2(s_frag[j].thread_elements()[0] * scale_log2 - m_loc) : 0.0f;
                const float p1 = ok1 ? exp2(s_frag[j].thread_elements()[1] * scale_log2 - m_loc) : 0.0f;
                pf[j].thread_elements()[0] = half(p0);
                pf[j].thread_elements()[1] = half(p1);
                lsum += p0 + p1;
            }
        }
        lsum += simd_shuffle_xor(lsum, 1u);
        lsum += simd_shuffle_xor(lsum, 8u);
        m_run = m_loc;
        l_run = l_run * factor + lsum;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            o_frag[dk].thread_elements()[0] *= factor;
            o_frag[dk].thread_elements()[1] *= factor;
            simdgroup_half8x8 vf0, vf1;
            simdgroup_load(vf0, kvtile + 0u * LD + dk * 8u, LD);
            simdgroup_load(vf1, kvtile + 8u * LD + dk * 8u, LD);
            simdgroup_multiply_accumulate(o_frag[dk], pf[0], vf0, o_frag[dk]);
            simdgroup_multiply_accumulate(o_frag[dk], pf[1], vf1, o_frag[dk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    if (gq_lane < L_q) {
        const ulong o_row_off = o_base + ulong(gq_lane) * p.o_row_s;
        #pragma unroll
        for (uint dk = 0; dk < NDK; ++dk) {
            const uint gc = dk * 8u + fcol;
            O[o_row_off + gc]      = bfloat(o_frag[dk].thread_elements()[0] * inv_l);
            O[o_row_off + gc + 1u] = bfloat(o_frag[dk].thread_elements()[1] * inv_l);
        }
    }
}

// ============================================================================
// 1. Zero-LUT Leech Lambda_24 Dequant-GEMV & GEMM (Bit1_5 & Bit2_5, bf16 I/O)
//    - Matches `klearu_accel::leech::ContiguousLeechWeightStore` byte layout
//      with ZERO bit-repacking and ZERO lookup tables (48 B constant G matrix).
// ============================================================================
constant uint GOLAY_G_ROWS[12] = {
    0x00DC5001u, 0x00B8B002u, 0x00F16004u, 0x00E2D008u,
    0x00C5B010u, 0x008B7020u, 0x0096E040u, 0x00ADC080u,
    0x00DB8100u, 0x00B71200u, 0x00EE2400u, 0x007FF800u
};

inline uint leech_golay_encode(uint msg12) {
    uint cw = 0u;
    #pragma unroll
    for (uint i = 0u; i < 12u; ++i) {
        uint mask = 0u - ((msg12 >> i) & 1u);
        cw ^= (GOLAY_G_ROWS[i] & mask);
    }
    return cw;
}

inline ulong leech_read_u64_le(const device uchar* p) {
    uint lo = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
    uint hi = uint(p[4]) | (uint(p[5]) << 8u) | (uint(p[6]) << 16u) | (uint(p[7]) << 24u);
    return ulong(lo) | (ulong(hi) << 32u);
}

inline ulong leech_unpack_block_word(const device uchar* grp_codes, uint blk, uint is_2_5) {
    if (is_2_5 == 0u) {
        const device uchar* pair_ptr = grp_codes + (blk >> 1u) * 9u;
        ulong lo64 = leech_read_u64_le(pair_ptr);
        return ((blk & 1u) == 0u)
            ? (lo64 & 0xFFFFFFFFFUL)
            : ((lo64 >> 36u) | (ulong(pair_ptr[8]) << 28u));
    } else {
        const device uchar* pair_ptr = grp_codes + (blk >> 1u) * 15u;
        return ((blk & 1u) == 0u)
            ? (leech_read_u64_le(pair_ptr) & 0x0FFFFFFFFFFFFFFFUL)
            : (leech_read_u64_le(pair_ptr + 7u) >> 4u);
    }
}

// GEMV (M <= 8): 8 simdgroups = 256 threads per threadgroup, 1 output col per simdgroup.
// Inside each 96-weight group, 32 lanes map 1-to-1 to (4 Leech blocks x 8 triplets = 96 weights).
kernel void gemv_leech_bf16(
    const device bfloat* A        [[buffer(0)]],
    const device uchar*  B_codes  [[buffer(1)]],
    const device bfloat* B_scales [[buffer(2)]],
    device bfloat*       C        [[buffer(3)]],
    constant uint&       M        [[buffer(4)]],
    constant uint&       N        [[buffer(5)]],
    constant uint&       K        [[buffer(6)]],
    constant uint&       flags    [[buffer(7)]], // bit0=is_2_5, bit1=has_bias, bit2=add_c
    const device bfloat* bias     [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = tgid * 8u + sgid;
    if (col >= N) return;

    const uint is_2_5   = flags & 1u;
    const uint has_bias = (flags >> 1u) & 1u;
    const uint add_c    = (flags >> 2u) & 1u;
    const uint m_lim    = min(M, 8u);
    const uint gpr      = (K + 95u) / 96u;
    const uint bpg      = (is_2_5 != 0u) ? 30u : 18u;

    const uint blk = lane >> 3u;     // 0..3 (4 blocks per 96-weight group)
    const uint j0  = (lane & 7u) * 3u; // 0, 3, 6, 9, 12, 15, 18, 21

    const ulong scale_row = ulong(col) * gpr;
    const ulong code_row  = ulong(col) * gpr * bpg;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = 0u; g < gpr; ++g) {
        float sc = float(B_scales[scale_row + g]);
        if (sc == 0.0f) continue;

        ulong w = leech_unpack_block_word(B_codes + code_row + ulong(g) * bpg, blk, is_2_5);
        uint msg12 = uint(w & 0xFFFu);
        uint cw24  = leech_golay_encode(msg12);
        uint h_lo  = uint((w >> 12u) & 0x7FFFFFu);
        uint coset = uint((w >> 35u) & 1u);
        uint h23   = (popcount(h_lo) ^ coset) & 1u;
        uint h24   = h_lo | (h23 << 23u);
        uint k24   = (is_2_5 != 0u) ? uint((w >> 36u) & 0xFFFFFFu) : 0u;
        float off  = (is_2_5 != 0u) ? (-8.0f + float(coset)) : (-4.0f + float(coset));

        uint k_base = g * 96u + blk * 24u + j0;
        float w0 = (k_base + 0u < K) ? (off + float(((cw24 >> (j0 + 0u)) & 1u) << 1u) + float(((h24 >> (j0 + 0u)) & 1u) << 2u) + float(((k24 >> (j0 + 0u)) & 1u) << 3u)) * sc : 0.0f;
        float w1 = (k_base + 1u < K) ? (off + float(((cw24 >> (j0 + 1u)) & 1u) << 1u) + float(((h24 >> (j0 + 1u)) & 1u) << 2u) + float(((k24 >> (j0 + 1u)) & 1u) << 3u)) * sc : 0.0f;
        float w2 = (k_base + 2u < K) ? (off + float(((cw24 >> (j0 + 2u)) & 1u) << 1u) + float(((h24 >> (j0 + 2u)) & 1u) << 2u) + float(((k24 >> (j0 + 2u)) & 1u) << 3u)) * sc : 0.0f;

        for (uint r = 0u; r < m_lim; ++r) {
            ulong a_row = ulong(r) * K;
            float sum3 = 0.0f;
            if (k_base + 0u < K) sum3 = fma(float(A[a_row + k_base + 0u]), w0, sum3);
            if (k_base + 1u < K) sum3 = fma(float(A[a_row + k_base + 1u]), w1, sum3);
            if (k_base + 2u < K) sum3 = fma(float(A[a_row + k_base + 2u]), w2, sum3);
            acc[r] += sum3;
        }
    }

    float bv = (has_bias != 0u) ? float(bias[col]) : 0.0f;
    for (uint r = 0u; r < m_lim; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u) {
            if (has_bias != 0u) s += bv;
            if (add_c != 0u)    s += float(C[ulong(r) * N + col]);
            C[ulong(r) * N + col] = bfloat(s);
        }
    }
}

// Tiled GEMM (M > 8): BM=32, BN=32, BK=24 (1 Leech Lambda_24 block per K-step),
// 16x16 = 256 threads per threadgroup, 2x2 FP32 register micro-tile per thread.
kernel void sgemm_leech_bf16(
    const device bfloat* A        [[buffer(0)]],
    const device uchar*  B_codes  [[buffer(1)]],
    const device bfloat* B_scales [[buffer(2)]],
    device bfloat*       C        [[buffer(3)]],
    constant uint&       M        [[buffer(4)]],
    constant uint&       N        [[buffer(5)]],
    constant uint&       K        [[buffer(6)]],
    constant uint&       flags    [[buffer(7)]], // bit0=is_2_5, bit1=has_bias, bit2=add_c
    const device bfloat* bias     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 24u;

    threadgroup float As[BM][BK];
    threadgroup float Bs[BN][BK];

    const uint is_2_5   = flags & 1u;
    const uint has_bias = (flags >> 1u) & 1u;
    const uint add_c    = (flags >> 2u) & 1u;
    const uint gpr      = (K + 95u) / 96u;
    const uint bpg      = (is_2_5 != 0u) ? 30u : 18u;
    const uint total_blks = (K + BK - 1u) / BK;

    const uint m0  = tgid.y * BM;
    const uint n0  = tgid.x * BN;
    const uint tid = lid.y * 16u + lid.x; // 0..255

    const uint br_loc = tid >> 3u;       // 0..31 (row inside BN=32 tile)
    const uint j0     = (tid & 7u) * 3u; // 0, 3, 6, 9, 12, 15, 18, 21
    const uint br     = n0 + br_loc;
    const ulong b_scale_row = ulong(br) * gpr;
    const ulong b_code_row  = ulong(br) * gpr * bpg;

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    const uint r0 = lid.y * 2u;
    const uint c0 = lid.x * 2u;

    for (uint blk_global = 0u; blk_global < total_blks; ++blk_global) {
        const uint k0  = blk_global * BK;
        const uint g   = blk_global >> 2u;
        const uint blk = blk_global & 3u;

        // Load A tile [32, 24] = 768 elements (3 elements per thread across 256 threads)
        #pragma unroll
        for (uint step = 0u; step < 3u; ++step) {
            uint idx = tid + step * 256u;
            uint ar  = idx / BK;
            uint ac  = idx % BK;
            uint gr  = m0 + ar;
            uint gk  = k0 + ac;
            As[ar][ac] = (gr < M && gk < K) ? float(A[ulong(gr) * K + gk]) : 0.0f;
        }

        // Dequantize B tile [32, 24] directly from zero-LUT Leech codes in registers
        if (br < N) {
            float sc = float(B_scales[b_scale_row + g]);
            if (sc != 0.0f) {
                ulong w    = leech_unpack_block_word(B_codes + b_code_row + ulong(g) * bpg, blk, is_2_5);
                uint msg12 = uint(w & 0xFFFu);
                uint cw24  = leech_golay_encode(msg12);
                uint h_lo  = uint((w >> 12u) & 0x7FFFFFu);
                uint coset = uint((w >> 35u) & 1u);
                uint h23   = (popcount(h_lo) ^ coset) & 1u;
                uint h24   = h_lo | (h23 << 23u);
                uint k24   = (is_2_5 != 0u) ? uint((w >> 36u) & 0xFFFFFFu) : 0u;
                float off  = (is_2_5 != 0u) ? (-8.0f + float(coset)) : (-4.0f + float(coset));

                #pragma unroll
                for (uint u = 0u; u < 3u; ++u) {
                    uint j = j0 + u;
                    if (k0 + j < K) {
                        float zj = off
                            + float(((cw24 >> j) & 1u) << 1u)
                            + float(((h24  >> j) & 1u) << 2u)
                            + float(((k24  >> j) & 1u) << 3u);
                        Bs[br_loc][j] = zj * sc;
                    } else {
                        Bs[br_loc][j] = 0.0f;
                    }
                }
            } else {
                Bs[br_loc][j0 + 0u] = 0.0f;
                Bs[br_loc][j0 + 1u] = 0.0f;
                Bs[br_loc][j0 + 2u] = 0.0f;
            }
        } else {
            Bs[br_loc][j0 + 0u] = 0.0f;
            Bs[br_loc][j0 + 1u] = 0.0f;
            Bs[br_loc][j0 + 2u] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = As[r0 + 0u][kk];
            float a1 = As[r0 + 1u][kk];
            float b0 = Bs[c0 + 0u][kk];
            float b1 = Bs[c0 + 1u][kk];
            acc00 = fma(a0, b0, acc00);
            acc01 = fma(a0, b1, acc01);
            acc10 = fma(a1, b0, acc10);
            acc11 = fma(a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gr0 = m0 + r0;
    const uint gr1 = gr0 + 1u;
    const uint gc0 = n0 + c0;
    const uint gc1 = gc0 + 1u;
    const float bv0 = (has_bias != 0u && gc0 < N) ? float(bias[gc0]) : 0.0f;
    const float bv1 = (has_bias != 0u && gc1 < N) ? float(bias[gc1]) : 0.0f;

    if (gr0 < M) {
        const ulong row_base = ulong(gr0) * N;
        if (gc0 < N) {
            float v = acc00 + bv0;
            if (add_c != 0u) v += float(C[row_base + gc0]);
            C[row_base + gc0] = bfloat(v);
        }
        if (gc1 < N) {
            float v = acc01 + bv1;
            if (add_c != 0u) v += float(C[row_base + gc1]);
            C[row_base + gc1] = bfloat(v);
        }
    }
    if (gr1 < M) {
        const ulong row_base = ulong(gr1) * N;
        if (gc0 < N) {
            float v = acc10 + bv0;
            if (add_c != 0u) v += float(C[row_base + gc0]);
            C[row_base + gc0] = bfloat(v);
        }
        if (gc1 < N) {
            float v = acc11 + bv1;
            if (add_c != 0u) v += float(C[row_base + gc1]);
            C[row_base + gc1] = bfloat(v);
        }
    }
}

// ============================================================================
// 2. Kerdock MUB ETF GPU Kernels (`etf_apply_signs_bf16`, `etf_topk_silu_affine_bf16`)
// ============================================================================

// mode == 0 (analysis):  in[batch, dim] -> out[batch, num_bases, dim]
// mode == 1 (synthesis): in[batch, num_bases, dim] -> out[batch, dim]
kernel void etf_apply_signs_bf16(
    const device bfloat* in_buf         [[buffer(0)]],
    const device uint*   sign_masks_u32 [[buffer(1)]],
    device bfloat*       out_buf        [[buffer(2)]],
    constant uint&       batch          [[buffer(3)]],
    constant uint&       dim            [[buffer(4)]],
    constant uint&       num_bases      [[buffer(5)]],
    constant uint&       words_per_base [[buffer(6)]],
    constant uint&       mode           [[buffer(7)]],
    constant float&      scale          [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (mode == 0u) {
        uint total = batch * num_bases * dim;
        if (gid >= total) return;
        uint i   = gid % dim;
        uint tmp = gid / dim;
        uint m   = tmp % num_bases;
        uint b   = tmp / num_bases;
        uint word = sign_masks_u32[m * words_per_base + (i >> 5u)];
        float s = (((word >> (i & 31u)) & 1u) != 0u) ? -scale : scale;
        out_buf[gid] = bfloat(float(in_buf[ulong(b) * dim + i]) * s);
    } else {
        uint total = batch * dim;
        if (gid >= total) return;
        uint i = gid % dim;
        uint b = gid / dim;
        float acc = 0.0f;
        ulong base_off = ulong(b) * num_bases * dim;
        for (uint m = 0u; m < num_bases; ++m) {
            uint word = sign_masks_u32[m * words_per_base + (i >> 5u)];
            float s = (((word >> (i & 31u)) & 1u) != 0u) ? -scale : scale;
            acc = fma(float(in_buf[base_off + ulong(m) * dim + i]), s, acc);
        }
        out_buf[gid] = bfloat(acc);
    }
}

// Per-row affine gate_scale * h + gate_bias, SiLU, deterministic top-k sparse keep, * out_scale.
// One threadgroup per row (tpg = 256, uniform scalar uint attributes).
kernel void etf_topk_silu_affine_bf16(
    const device bfloat* in_buf     [[buffer(0)]],
    const device bfloat* gate_scale [[buffer(1)]],
    const device bfloat* gate_bias  [[buffer(2)]],
    const device bfloat* out_scale  [[buffer(3)]],
    device bfloat*       out_buf    [[buffer(4)]],
    constant uint&       atoms      [[buffer(5)]],
    constant uint&       top_k      [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[8];
    threadgroup uint  tie_cnt[256];

    const ulong row_off = ulong(tgid) * atoms;

    if (top_k == 0u || top_k >= atoms) {
        for (uint i = tid; i < atoms; i += tpg) {
            float u = fma(float(gate_scale[i]), float(in_buf[row_off + i]), float(gate_bias[i]));
            float a = u / (1.0f + exp(-u));
            out_buf[row_off + i] = bfloat(a * float(out_scale[i]));
        }
        return;
    }

    // Pass 1: compute SiLU activations into out_buf and track exact stored bf16 max |a|.
    float local_max = 0.0f;
    for (uint i = tid; i < atoms; i += tpg) {
        float u = fma(float(gate_scale[i]), float(in_buf[row_off + i]), float(gate_bias[i]));
        float a = u / (1.0f + exp(-u));
        bfloat a_bf = bfloat(a);
        out_buf[row_off + i] = a_bf;
        local_max = fmax(local_max, fabs(float(a_bf)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float hi = tg_reduce_max(local_max, partial, lane, sg, tpg);
    float lo = 0.0f;

    // 24-step binary search for exact top-k magnitude threshold in [lo, hi].
    for (uint iter = 0u; iter < 24u; ++iter) {
        float mid = 0.5f * (lo + hi);
        uint cnt = 0u;
        for (uint i = tid; i < atoms; i += tpg) {
            if (fabs(float(out_buf[row_off + i])) > mid) {
                cnt += 1u;
            }
        }
        uint total_gt = uint(tg_reduce_sum(float(cnt), partial, lane, sg, tpg) + 0.5f);
        if (total_gt >= top_k) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Count strictly above hi and tie candidates in [lo, hi].
    uint my_gt = 0u;
    uint my_tie = 0u;
    for (uint i = tid; i < atoms; i += tpg) {
        float aa = fabs(float(out_buf[row_off + i]));
        if (aa > hi) {
            my_gt += 1u;
        } else if (aa >= lo) {
            my_tie += 1u;
        }
    }
    uint strict_gt = uint(tg_reduce_sum(float(my_gt), partial, lane, sg, tpg) + 0.5f);
    uint rem = (top_k > strict_gt) ? (top_k - strict_gt) : 0u;

    tie_cnt[tid] = my_tie;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint run = 0u;
        for (uint t = 0u; t < tpg; ++t) {
            uint c = tie_cnt[t];
            tie_cnt[t] = run;
            run += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tie_rank = tie_cnt[tid];
    for (uint i = tid; i < atoms; i += tpg) {
        float a  = float(out_buf[row_off + i]);
        float aa = fabs(a);
        bool keep = false;
        if (aa > hi) {
            keep = true;
        } else if (aa >= lo) {
            if (tie_rank < rem) {
                keep = true;
            }
            tie_rank += 1u;
        }
        out_buf[row_off + i] = keep ? bfloat(a * float(out_scale[i])) : bfloat(0.0f);
    }
}

// ============================================================================
// 3. LDR Radix-2 FFT GPU Operator (`ldr_fft_apply_bf16`, power-of-2 n <= 1024)
//    - Applies M x = sum_{j=0..alpha-1} Z_1(g_j) Z_{-1}(h_j) x per row using
//      pre-transformed complex generators G_hat, H_hat and skew twist D_w.
// ============================================================================
inline float2 ldr_cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

inline uint ldr_bit_reverse(uint x, uint log2_n) {
    uint r = 0u;
    for (uint b = 0u; b < log2_n; ++b) {
        r = (r << 1u) | ((x >> b) & 1u);
    }
    return r;
}

inline void ldr_tg_fft(
    threadgroup float2* work,
    uint n,
    uint log2_n,
    uint tid,
    uint tpg,
    bool inverse
) {
    const uint half_n = n >> 1u;
    const float sign = inverse ? 2.0f : -2.0f;
    for (uint s = 0u; s < log2_n; ++s) {
        uint half_len = 1u << s;
        uint len      = half_len << 1u;
        if (tid < half_n) {
            uint grp  = tid >> s;
            uint k    = tid & (half_len - 1u);
            uint idx0 = (grp << (s + 1u)) + k;
            uint idx1 = idx0 + half_len;
            float angle = sign * 3.14159265358979323846f * float(k) / float(len);
            float2 tw = float2(cos(angle), sin(angle));
            float2 u  = work[idx0];
            float2 v  = work[idx1];
            float2 t  = ldr_cmul(v, tw);
            work[idx0] = u + t;
            work[idx1] = u - t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (inverse) {
        float inv_n = 1.0f / float(n);
        for (uint idx = tid; idx < n; idx += tpg) {
            work[idx] *= inv_n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ldr_fft_apply_bf16(
    const device bfloat* x      [[buffer(0)]],
    const device float2* g_hat  [[buffer(1)]],
    const device float2* h_hat  [[buffer(2)]],
    const device float2* twist  [[buffer(3)]],
    device bfloat*       out    [[buffer(4)]],
    constant uint&       n      [[buffer(5)]],
    constant uint&       alpha  [[buffer(6)]],
    constant uint&       log2_n [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]]
) {
    threadgroup float2 work[1024];

    const ulong row_off = ulong(tgid) * n;
    if (alpha == 0u) {
        for (uint idx = tid; idx < n; idx += tpg) {
            out[row_off + idx] = bfloat(0.0f);
        }
        return;
    }

    const uint elems = (n > tpg) ? 2u : 1u;
    float2 tw_reg[2];
    float2 fx_tw[2];
    float2 acc[2];
    uint   br_idx[2];

    for (uint p = 0u; p < elems; ++p) {
        uint idx = tid + p * tpg;
        br_idx[p] = ldr_bit_reverse(idx, log2_n);
        tw_reg[p] = twist[idx];
        acc[p]    = float2(0.0f, 0.0f);
        float xv  = float(x[row_off + idx]);
        work[br_idx[p]] = tw_reg[p] * xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ldr_tg_fft(work, n, log2_n, tid, tpg, false);

    for (uint p = 0u; p < elems; ++p) {
        uint idx = tid + p * tpg;
        fx_tw[p] = work[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < alpha; ++j) {
        const ulong gen_off = ulong(j) * n;
        for (uint p = 0u; p < elems; ++p) {
            uint idx = tid + p * tpg;
            work[br_idx[p]] = ldr_cmul(h_hat[gen_off + idx], fx_tw[p]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ldr_tg_fft(work, n, log2_n, tid, tpg, true);

        float u_re[2];
        for (uint p = 0u; p < elems; ++p) {
            uint idx = tid + p * tpg;
            float2 z = work[idx];
            u_re[p] = z.x * tw_reg[p].x + z.y * tw_reg[p].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0u; p < elems; ++p) {
            work[br_idx[p]] = float2(u_re[p], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ldr_tg_fft(work, n, log2_n, tid, tpg, false);

        for (uint p = 0u; p < elems; ++p) {
            uint idx = tid + p * tpg;
            acc[p] += ldr_cmul(g_hat[gen_off + idx], work[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint p = 0u; p < elems; ++p) {
        work[br_idx[p]] = acc[p];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ldr_tg_fft(work, n, log2_n, tid, tpg, true);

    for (uint p = 0u; p < elems; ++p) {
        uint idx = tid + p * tpg;
        out[row_off + idx] = bfloat(work[idx].x);
    }
}

// ============================================================================
// 4. Symplectic Sp(2n) Conservative Bias + Activation (`symplectic_bias_act_bf16`)
// ============================================================================
kernel void symplectic_bias_act_bf16(
    device bfloat*       x        [[buffer(0)]],
    const device bfloat* bias     [[buffer(1)]],
    constant uint&       hidden   [[buffer(2)]],
    constant uint&       act_kind [[buffer(3)]], // 0=Tanh, 1=SiLU, 2=Sigmoid
    constant uint&       total    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float v = float(x[gid]) + float(bias[gid % hidden]);
    float y;
    if (act_kind == 0u) {
        y = tanh(clamp(v, -15.0f, 15.0f));
    } else if (act_kind == 1u) {
        y = v / (1.0f + exp(-v));
    } else {
        y = 1.0f / (1.0f + exp(-v));
    }
    x[gid] = bfloat(y);
}

// ============================================================================
// 5. Tropical (max, +) Semiring GPU Kernels (Zero Multiplications!)
// ============================================================================
kernel void tropical_matmul_nt_f32(
    const device float* A [[buffer(0)]],
    const device float* B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint&      M [[buffer(3)]],
    constant uint&      N [[buffer(4)]],
    constant uint&      K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float As[16][16];
    threadgroup float Bs[16][16];

    const uint row = tgid.y * 16u + lid.y;
    const uint col = tgid.x * 16u + lid.x;
    float best = -INFINITY;

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        uint ka = k0 + lid.x;
        uint kb = k0 + lid.y;
        As[lid.y][lid.x] = (row < M && ka < K) ? A[ulong(row) * K + ka] : -INFINITY;
        Bs[lid.x][lid.y] = (tgid.x * 16u + lid.x < N && kb < K)
            ? B[ulong(tgid.x * 16u + lid.x) * K + kb]
            : -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_lim = min(16u, K - k0);
        for (uint p = 0u; p < k_lim; ++p) {
            best = fmax(best, As[lid.y][p] + Bs[lid.x][p]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[ulong(row) * N + col] = best;
    }
}

// 100% multiplier-free integer tropical matmul: C[i, j] = max_p (int(A[i, p]) + int(B[j, p])).
kernel void tropical_matmul_nt_i8(
    const device char* A [[buffer(0)]],
    const device char* B [[buffer(1)]],
    device short*      C [[buffer(2)]],
    constant uint&     M [[buffer(3)]],
    constant uint&     N [[buffer(4)]],
    constant uint&     K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup char As[16][16];
    threadgroup char Bs[16][16];

    const uint row = tgid.y * 16u + lid.y;
    const uint col = tgid.x * 16u + lid.x;
    int best = -32768;

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        uint ka = k0 + lid.x;
        uint kb = k0 + lid.y;
        As[lid.y][lid.x] = (row < M && ka < K) ? A[ulong(row) * K + ka] : char(-128);
        Bs[lid.x][lid.y] = (tgid.x * 16u + lid.x < N && kb < K)
            ? B[ulong(tgid.x * 16u + lid.x) * K + kb]
            : char(-128);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_lim = min(16u, K - k0);
        for (uint p = 0u; p < k_lim; ++p) {
            int s = int(As[lid.y][p]) + int(Bs[lid.x][p]);
            best = max(best, s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[ulong(row) * N + col] = short(best);
    }
}

// Sign-split log-magnitude lift of bf16 [rows, d] -> f32 [rows, 2*d] (+ optional opposite-sign layout).
kernel void tropical_lift_bf16_to_f32(
    const device bfloat* src       [[buffer(0)]],
    device float*        dst_same  [[buffer(1)]],
    device float*        dst_opp   [[buffer(2)]],
    constant uint&       rows      [[buffer(3)]],
    constant uint&       d         [[buffer(4)]],
    constant uint&       write_opp [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = rows * d;
    if (gid >= total) return;
    const uint row = gid / d;
    const uint p   = gid % d;
    const float v  = float(src[gid]);

    constexpr float EPS     = 1e-7f;
    constexpr float FLOOR   = -1000.0f;
    constexpr float LOG_MIN = -18.0f;
    constexpr float LOG_MAX = 18.0f;

    float pos_v = FLOOR;
    float neg_v = FLOOR;
    if (v > EPS) {
        pos_v = clamp(precise::log(v), LOG_MIN, LOG_MAX);
    } else if (v < -EPS) {
        neg_v = clamp(precise::log(-v), LOG_MIN, LOG_MAX);
    }

    const ulong out_base = ulong(row) * (2u * d);
    dst_same[out_base + p]     = pos_v;
    dst_same[out_base + d + p] = neg_v;
    if (write_opp != 0u) {
        dst_opp[out_base + p]     = neg_v;
        dst_opp[out_base + d + p] = pos_v;
    }
}

// ============================================================================
// 6. Algebraic Multigrid (AMG) 2D V-Cycle GPU Kernels
// ============================================================================

// Exact cell-centered Galerkin full-weighting 2D restriction R = (1/4) P^T: [C, H_f, W_f] -> [C, H_c, W_c].
kernel void amg_restrict_2d_f32(
    const device float* fine   [[buffer(0)]],
    device float*       coarse [[buffer(1)]],
    constant uint&      C      [[buffer(2)]],
    constant uint&      H_f    [[buffer(3)]],
    constant uint&      W_f    [[buffer(4)]],
    constant uint&      H_c    [[buffer(5)]],
    constant uint&      W_c    [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint xc = gid.x;
    const uint yc = gid.y;
    const uint ch = gid.z;
    if (xc >= W_c || yc >= H_c || ch >= C) return;

    const float wt[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    const int yb = int(yc * 2u) - 1;
    const int xb = int(xc * 2u) - 1;
    const int hf_max = int(H_f) - 1;
    const int wf_max = int(W_f) - 1;
    const ulong fine_plane = ulong(ch) * H_f * W_f;

    float acc = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 4; ++dy) {
        uint yf = uint(clamp(yb + dy, 0, hf_max));
        float wy = wt[dy];
        ulong row_off = fine_plane + ulong(yf) * W_f;
        float row_acc = 0.0f;
        #pragma unroll
        for (int dx = 0; dx < 4; ++dx) {
            uint xf = uint(clamp(xb + dx, 0, wf_max));
            row_acc = fma(wt[dx], fine[row_off + xf], row_acc);
        }
        acc = fma(wy, row_acc, acc);
    }

    coarse[ulong(ch) * H_c * W_c + ulong(yc) * W_c + xc] = acc;
}

// Exact cell-centered 2D bilinear prolongation + scaled accumulate: fine += alpha * P(coarse).
kernel void amg_prolong_add_2d_f32(
    const device float* coarse [[buffer(0)]],
    device float*       fine   [[buffer(1)]],
    constant uint&      C      [[buffer(2)]],
    constant uint&      H_f    [[buffer(3)]],
    constant uint&      W_f    [[buffer(4)]],
    constant uint&      H_c    [[buffer(5)]],
    constant uint&      W_c    [[buffer(6)]],
    constant float&     alpha  [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint xf = gid.x;
    const uint yf = gid.y;
    const uint ch = gid.z;
    if (xf >= W_f || yf >= H_f || ch >= C) return;

    float pos_y = clamp((float(yf) + 0.5f) * (float(H_c) / float(H_f)) - 0.5f, 0.0f, float(H_c - 1u));
    float pos_x = clamp((float(xf) + 0.5f) * (float(W_c) / float(W_f)) - 0.5f, 0.0f, float(W_c - 1u));
    uint y0 = uint(floor(pos_y));
    uint x0 = uint(floor(pos_x));
    uint y1 = min(y0 + 1u, H_c - 1u);
    uint x1 = min(x0 + 1u, W_c - 1u);
    float ty = pos_y - float(y0);
    float tx = pos_x - float(x0);

    const ulong c_plane = ulong(ch) * H_c * W_c;
    float v00 = coarse[c_plane + ulong(y0) * W_c + x0];
    float v01 = coarse[c_plane + ulong(y0) * W_c + x1];
    float v10 = coarse[c_plane + ulong(y1) * W_c + x0];
    float v11 = coarse[c_plane + ulong(y1) * W_c + x1];

    float top = mix(v00, v01, tx);
    float bot = mix(v10, v11, tx);
    float val = mix(top, bot, ty);

    ulong f_idx = ulong(ch) * H_f * W_f + ulong(yf) * W_f + xf;
    fine[f_idx] = fma(alpha, val, fine[f_idx]);
}

// Damped 5-point Laplacian Jacobi smoother (mode=0), exact residual rhs - A*u (mode=1),
// or convex blend (1 - omega) * rhs + omega * u (mode=2) on [C, H, W].
kernel void amg_jacobi_smooth_2d_f32(
    const device float* u_in   [[buffer(0)]],
    const device float* rhs    [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint&      C      [[buffer(3)]],
    constant uint&      H      [[buffer(4)]],
    constant uint&      W      [[buffer(5)]],
    constant float&     lambda [[buffer(6)]],
    constant float&     omega  [[buffer(7)]],
    constant uint&      mode   [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint x  = gid.x;
    const uint y  = gid.y;
    const uint ch = gid.z;
    if (x >= W || y >= H || ch >= C) return;

    const ulong plane = ulong(ch) * H * W;
    const ulong idx   = plane + ulong(y) * W + x;
    const float uc    = u_in[idx];
    const float f     = rhs[idx];

    if (mode == 2u) {
        out[idx] = fma(omega, uc - f, f);
        return;
    }

    const uint ym = (y > 0u) ? (y - 1u) : 0u;
    const uint yp = min(y + 1u, H - 1u);
    const uint xm = (x > 0u) ? (x - 1u) : 0u;
    const uint xp = min(x + 1u, W - 1u);

    float neigh_sum = u_in[plane + ulong(ym) * W + x]
                    + u_in[plane + ulong(yp) * W + x]
                    + u_in[plane + ulong(y)  * W + xm]
                    + u_in[plane + ulong(y)  * W + xp];
    float diag = 1.0f + 4.0f * lambda;

    if (mode == 1u) {
        // Exact residual r = rhs - (I - lambda * Delta) u
        out[idx] = f - (diag * uc - lambda * neigh_sum);
    } else {
        // Damped Jacobi step for (I - lambda * Delta) u = rhs
        float u_jac = (f + lambda * neigh_sum) / diag;
        out[idx] = fma(omega, u_jac - uc, uc);
    }
}

// ============================================================================
// 7. MaxVol/ACA & Multi-Level FMM GPU Attention Support Kernels
// ============================================================================

// Gather `n_rows` rows of width `d` from `src` by `indices[0..n_rows]` into `dst`.
kernel void gather_rows_bf16(
    const device bfloat* src     [[buffer(0)]],
    const device uint*   indices [[buffer(1)]],
    device bfloat*       dst     [[buffer(2)]],
    constant uint&       n_rows  [[buffer(3)]],
    constant uint&       d       [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = n_rows * d;
    if (gid >= total) return;
    const uint r = gid / d;
    const uint c = gid % d;
    const uint src_r = indices[r];
    dst[gid] = src[ulong(src_r) * d + c];
}

// Per-row scaled logit shift-exp + row max & row sum (with optional column bias & normalization).
kernel void row_exp_shift_bf16(
    const device bfloat* logits   [[buffer(0)]],
    const device float*  col_bias [[buffer(1)]],
    device bfloat*       out_exp  [[buffer(2)]],
    device float*        row_max  [[buffer(3)]],
    device float*        row_sum  [[buffer(4)]],
    constant uint&       cols     [[buffer(5)]],
    constant float&      scale    [[buffer(6)]],
    constant uint&       flags    [[buffer(7)]], // bit0=has_bias, bit1=normalize
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[8];

    const ulong row_off = ulong(tgid) * cols;
    const uint has_bias  = flags & 1u;
    const uint normalize = (flags >> 1u) & 1u;

    float lmax = -INFINITY;
    for (uint j = tid; j < cols; j += tpg) {
        float v = float(logits[row_off + j]) * scale;
        if (has_bias != 0u) v += col_bias[j];
        lmax = fmax(lmax, v);
    }
    float m_r = tg_reduce_max(lmax, partial, lane, sg, tpg);
    if (!isfinite(m_r)) m_r = 0.0f;

    float lsum = 0.0f;
    for (uint j = tid; j < cols; j += tpg) {
        float v = float(logits[row_off + j]) * scale;
        if (has_bias != 0u) v += col_bias[j];
        float e = exp(v - m_r);
        lsum += e;
        if (normalize == 0u) {
            out_exp[row_off + j] = bfloat(e);
        }
    }
    float s_r = tg_reduce_sum(lsum, partial, lane, sg, tpg);

    if (normalize != 0u) {
        float inv_s = (s_r > 0.0f) ? (1.0f / s_r) : 0.0f;
        for (uint j = tid; j < cols; j += tpg) {
            float v = float(logits[row_off + j]) * scale;
            if (has_bias != 0u) v += col_bias[j];
            out_exp[row_off + j] = bfloat(exp(v - m_r) * inv_s);
        }
    }

    if (tid == 0u) {
        row_max[tgid] = m_r;
        row_sum[tgid] = s_r;
    }
}

// Online log-sum-exp merge of (O_add, m_add, l_add) into (O_acc, m_acc, l_acc),
// optionally scattering leaf row `tgid` into `dst_rows[tgid]`.
kernel void fmm_far_accumulate_bf16(
    device bfloat*       o_acc       [[buffer(0)]],
    device float*        m_acc       [[buffer(1)]],
    device float*        l_acc       [[buffer(2)]],
    const device bfloat* o_add       [[buffer(3)]],
    const device float*  m_add       [[buffer(4)]],
    const device float*  l_add       [[buffer(5)]],
    const device uint*   dst_rows    [[buffer(6)]],
    constant uint&       d           [[buffer(7)]],
    constant uint&       use_indices [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]]
) {
    const uint dst_row = (use_indices != 0u) ? dst_rows[tgid] : tgid;
    const float ma = m_acc[dst_row];
    const float la = l_acc[dst_row];
    const float mb = m_add[tgid];
    const float lb = l_add[tgid];

    float m_new;
    if (la <= 0.0f && lb <= 0.0f) {
        m_new = -INFINITY;
    } else if (la <= 0.0f) {
        m_new = mb;
    } else if (lb <= 0.0f) {
        m_new = ma;
    } else {
        m_new = fmax(ma, mb);
    }

    const float w_old = (la > 0.0f) ? (la * exp(ma - m_new)) : 0.0f;
    const float w_new = (lb > 0.0f) ? (lb * exp(mb - m_new)) : 0.0f;
    const float l_new = w_old + w_new;
    const float inv_l = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;

    const ulong dst_off = ulong(dst_row) * d;
    const ulong src_off = ulong(tgid) * d;
    for (uint c = tid; c < d; c += tpg) {
        float cur = (w_old > 0.0f) ? float(o_acc[dst_off + c]) : 0.0f;
        float add = (w_new > 0.0f) ? float(o_add[src_off + c]) : 0.0f;
        o_acc[dst_off + c] = bfloat((w_old * cur + w_new * add) * inv_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        m_acc[dst_row] = m_new;
        l_acc[dst_row] = l_new;
    }
}
"#;

struct MetalBackend {
    device: Device,
    queue: CommandQueue,
    silu_pipe: ComputePipelineState,
    quick_gelu_pipe: ComputePipelineState,
    gelu_pipe: ComputePipelineState,
    groupnorm_pipe: ComputePipelineState,
    layernorm_pipe: ComputePipelineState,
    softmax_pipe: ComputePipelineState,
    eadd_pipe: ComputePipelineState,
    bcast_add_pipe: ComputePipelineState,
    flash_attn_pipe: ComputePipelineState,
    flash_attn_causal_pipe: ComputePipelineState,
    rms_norm_pipe: ComputePipelineState,
    // fp16 GPU-residence kernels.
    silu_f16_pipe: ComputePipelineState,
    silu_h16_pipe: ComputePipelineState,
    gelu_f16_pipe: ComputePipelineState,
    gelu_f16_pipe_h: ComputePipelineState,
    quick_gelu_f16_pipe: ComputePipelineState,
    eadd_f16_pipe: ComputePipelineState,
    eadd_f16_h_pipe: ComputePipelineState,
    emul_f16_pipe: ComputePipelineState,
    emul_h16_pipe: ComputePipelineState,
    sigmoid_gate_f16_pipe: ComputePipelineState,
    sigmoid_gate_h16_pipe: ComputePipelineState,
    rms_norm_f16_pipe: ComputePipelineState,
    rms_norm_f16_pipe_h: ComputePipelineState,
    rms_norm_wf32_f16_pipe: ComputePipelineState,
    rms_norm_wf32_h16_pipe: ComputePipelineState,
    rope_apply_f16_pipe: ComputePipelineState,
    gqa_repeat_f16_pipe: ComputePipelineState,
    eadd_scaled_f16_pipe: ComputePipelineState,
    layernorm_f16_pipe: ComputePipelineState,
    layernorm_f16_pipe_h: ComputePipelineState,
    layernorm_f16_out_pipe: ComputePipelineState,
    layernorm_h16_out_pipe: ComputePipelineState,
    groupnorm_f16_pipe: ComputePipelineState,
    groupnorm_silu_f16_out_pipe: ComputePipelineState,
    groupnorm_silu_f16_inplace_pipe: ComputePipelineState,
    cast_f32_to_f16_pipe: ComputePipelineState,
    cast_f16_to_f32_pipe: ComputePipelineState,
    cast_bf16_to_half_pipe: ComputePipelineState,
    cast_half_to_f32_pipe: ComputePipelineState,
    copy_f16_pipe: ComputePipelineState,
    cast_f32_to_half_pipe: ComputePipelineState,
    cast_half_to_bf16_pipe: ComputePipelineState,
    bias_add_f16_pipe: ComputePipelineState,
    bias_add_strided_h_pipe: ComputePipelineState,
    im2col_f16_pipe: ComputePipelineState,
    bias_add_nc_pipe: ComputePipelineState,
    bias_add_nc_h_pipe: ComputePipelineState,
    upsample_2x_pipe: ComputePipelineState,
    pad_end_1_pipe: ComputePipelineState,
    simdgroup_layout_probe_pipe: ComputePipelineState,
    avg_down_3d_pipe: ComputePipelineState,
    upsample_2x_h_pipe: ComputePipelineState,
    pad_end_1_h_pipe: ComputePipelineState,
    avg_down_3d_h_pipe: ComputePipelineState,
    cat_channels_pipe: ComputePipelineState,
    flash_attn_f16_pipe: ComputePipelineState,
    modulate_rows_f16_pipe: ComputePipelineState,
    modulate_rows_f16_pipe_h: ComputePipelineState,
    rms_norm_channels_f16_pipe: ComputePipelineState,
    rms_norm_channels_h16_pipe: ComputePipelineState,
    transpose_outer_f16_pipe: ComputePipelineState,
    transpose_outer_h16_pipe: ComputePipelineState,
    dup_up_3d_f16_pipe: ComputePipelineState,
    dup_up_3d_h16_pipe: ComputePipelineState,
    softmax_rows_scaled_f16_pipe: ComputePipelineState,
    softmax_rows_scaled_h16_pipe: ComputePipelineState,
    extract_frame_pc_f16_pipe: ComputePipelineState,
    extract_frame_pc_h16_pipe: ComputePipelineState,
    insert_frame_pc_f16_pipe: ComputePipelineState,
    insert_frame_pc_h16_pipe: ComputePipelineState,
    interleave_time_f16_pipe: ComputePipelineState,
    interleave_time_h16_pipe: ComputePipelineState,
    add_shifted_f16_pipe: ComputePipelineState,
    add_shifted_h16_pipe: ComputePipelineState,
    gate_rows_f16_pipe: ComputePipelineState,
    gate_rows_f16_pipe_h: ComputePipelineState,
    final_modulate_f16_pipe: ComputePipelineState,
    final_modulate_f16_pipe_h: ComputePipelineState,
    /// Tiled flash attention, one pipeline per supported head dim (D is a
    /// template parameter in MSL so the fragment arrays stay in registers).
    sgemm_bf16_btrans_pipe: ComputePipelineState,
    sgemm_bf16_f32_nt_pipe: ComputePipelineState,
    sgemm_bf16_f32_nt_bias_pipe: ComputePipelineState,
    sgemm_bf16_f32_nt_add_pipe: ComputePipelineState,
    sgemm_bf16_f32_nt_bias_add_pipe: ComputePipelineState,
    sgemm_bf16_f32_nt_batched_pipe: ComputePipelineState,
    sgemm_bf16_f32_nn_pipe: ComputePipelineState,
    sgemm_bf16_h16_nt_pipe: ComputePipelineState,
    sgemm_bf16_h16_nt_bias_pipe: ComputePipelineState,
    sgemm_bf16_h16_nt_add_pipe: ComputePipelineState,
    sgemm_bf16_h16_nt_bias_add_pipe: ComputePipelineState,
    sgemm_bf16_h16_nt_batched_pipe: ComputePipelineState,
    sgemm_bf16_h16_nn_pipe: ComputePipelineState,
    sgemm_h16_nt_pipe: ComputePipelineState,
    sgemm_h16_nn_pipe: ComputePipelineState,
    gemv_bf16_nt_pipe: ComputePipelineState,
    gemv_bf16_nt_bias_pipe: ComputePipelineState,
    gemv_bf16_nt_add_pipe: ComputePipelineState,
    gemv_bf16_nt_bias_add_pipe: ComputePipelineState,
    gemv_bf16_nn_pipe: ComputePipelineState,
    gemv_h16_nt_pipe: ComputePipelineState,
    gemv_h16_nn_pipe: ComputePipelineState,
    flash_attn_strided_bf16_d64_pipe: ComputePipelineState,
    flash_attn_strided_h16_d64_pipe: ComputePipelineState,
    flash_attn_d512_bf16_pipe: ComputePipelineState,
    flash_attn_tiled_pipes: [(usize, ComputePipelineState); 5],
    /// Head-dim-split variant, used in preference to the above where it
    /// exists: at large D the plain kernel spills its simdgroup fragments.
    flash_attn_split_pipes: [(usize, ComputePipelineState); 2],
    /// Register-resident variant: S and P never reach threadgroup memory.
    flash_attn_reg_pipes: [(usize, ComputePipelineState); 2],
    /// Next-gen Apple7 FlashAttention (half8x8 MMA, f32 accum, GQA, masks, ragged L_kv).
    flash_attn_fast_bf16_pipes: [(usize, ComputePipelineState); 4],
    flash_attn_fast_h16_pipes: [(usize, ComputePipelineState); 4],
    // Fused elementwise, layout & video-VAE kernels.
    swiglu_f16_pipe: ComputePipelineState,
    swiglu_h16_pipe: ComputePipelineState,
    gate_add_f16_pipe: ComputePipelineState,
    gate_rows_add_f16_pipe: ComputePipelineState,
    gate_rows_add_h16_pipe: ComputePipelineState,
    bias_gelu_f16_pipe: ComputePipelineState,
    bias_gelu_h16_pipe: ComputePipelineState,
    concat_cols_u16_pipe: ComputePipelineState,
    tail_frames_u16_pipe: ComputePipelineState,
    concat_time_u16_pipe: ComputePipelineState,
    rms_norm_channels_silu_f16_out_pipe: ComputePipelineState,
    rms_norm_channels_silu_h16_out_pipe: ComputePipelineState,
    rms_norm_channels_silu_f16_inplace_pipe: ComputePipelineState,
    rms_norm_channels_silu_h16_inplace_pipe: ComputePipelineState,
    permute_lh_to_hl_pipe: ComputePipelineState,
    permute_lh_to_hl_pipe_h: ComputePipelineState,
    permute_lh_to_hl_strided_pipe: ComputePipelineState,
    permute_hl_to_lh_pipe: ComputePipelineState,
    permute_hl_to_lh_pipe_h: ComputePipelineState,
    geglu_split_pipe: ComputePipelineState,
    nchw_to_nhwc_pipe: ComputePipelineState,
    nhwc_to_nchw_pipe: ComputePipelineState,
    temporal_reshape_to_pipe: ComputePipelineState,
    temporal_reshape_from_pipe: ComputePipelineState,
    pos_embed_add_pipe: ComputePipelineState,
    // Flux MMDiT kernels.
    gelu_erf_f16_pipe: ComputePipelineState,
    rope_pairs_f16_pipe: ComputePipelineState,
    rope_pairs_f16_pipe_h: ComputePipelineState,
    modulate_f16_pipe: ComputePipelineState,
    gate_mul_f16_pipe: ComputePipelineState,
    slice_cols_f16_pipe: ComputePipelineState,
    copy_matrix_u16_pipe: ComputePipelineState,
    // Shared fused optimization kernels (HiDream, Wan 2.2, Krea 2, SDXL).
    rms_norm_f16_out_pipe: ComputePipelineState,
    rms_norm_h16_out_pipe: ComputePipelineState,
    rms_norm_wf32_modulate_f16_out_pipe: ComputePipelineState,
    rms_norm_wf32_modulate_h16_out_pipe: ComputePipelineState,
    layer_norm_modulate_f16_out_pipe: ComputePipelineState,
    layer_norm_modulate_h16_out_pipe: ComputePipelineState,
    swiglu_split_f16_pipe: ComputePipelineState,
    swiglu_split_h16_pipe: ComputePipelineState,
    split_3_u16_pipe: ComputePipelineState,
    split_4_u16_pipe: ComputePipelineState,
    concat_seq_hl_u16_pipe: ComputePipelineState,
    im2col_batched_nhwc_f16_pipe: ComputePipelineState,
    nhwc_to_nchw_bias_f16_pipe: ComputePipelineState,
    // Winograd F(2x2, 3x3), direct small-C 3x3 conv & vectorized SDXL/VAE kernels.
    winograd_in_f16_pipe: ComputePipelineState,
    winograd_out_f16_pipe: ComputePipelineState,
    conv2d_3x3_direct_f16_pipe: ComputePipelineState,
    groupnorm_nchw_to_nhwc_f16_out_pipe: ComputePipelineState,
    nhwc_to_nchw_add_f16_pipe: ComputePipelineState,
    geglu_split_vec4_f16_pipe: ComputePipelineState,
    cat_channels_vec4_f16_pipe: ComputePipelineState,
    // Block-32 weight-only quantized MMA GEMM / GEMV (Q8_0 & Q4_0) + strided GQA D=128 FA.
    sgemm_q8_0_h16_nt_pipe: ComputePipelineState,
    sgemm_q8_0_h16_nt_bias_pipe: ComputePipelineState,
    sgemm_q8_0_h16_nt_add_pipe: ComputePipelineState,
    sgemm_q8_0_h16_nt_bias_add_pipe: ComputePipelineState,
    sgemm_q4_0_h16_nt_pipe: ComputePipelineState,
    sgemm_q4_0_h16_nt_bias_pipe: ComputePipelineState,
    sgemm_q4_0_h16_nt_add_pipe: ComputePipelineState,
    sgemm_q4_0_h16_nt_bias_add_pipe: ComputePipelineState,
    sgemm_q8_0_f32_nt_pipe: ComputePipelineState,
    sgemm_q8_0_f32_nt_bias_pipe: ComputePipelineState,
    sgemm_q8_0_f32_nt_add_pipe: ComputePipelineState,
    sgemm_q8_0_f32_nt_bias_add_pipe: ComputePipelineState,
    sgemm_q4_0_f32_nt_pipe: ComputePipelineState,
    sgemm_q4_0_f32_nt_bias_pipe: ComputePipelineState,
    sgemm_q4_0_f32_nt_add_pipe: ComputePipelineState,
    sgemm_q4_0_f32_nt_bias_add_pipe: ComputePipelineState,
    gemv_q8_0_nt_pipe: ComputePipelineState,
    gemv_q8_0_nt_bias_pipe: ComputePipelineState,
    gemv_q8_0_nt_add_pipe: ComputePipelineState,
    gemv_q8_0_nt_bias_add_pipe: ComputePipelineState,
    gemv_q4_0_nt_pipe: ComputePipelineState,
    gemv_q4_0_nt_bias_pipe: ComputePipelineState,
    gemv_q4_0_nt_add_pipe: ComputePipelineState,
    gemv_q4_0_nt_bias_add_pipe: ComputePipelineState,
    fwht_block_bf16_pipe: ComputePipelineState,
    flash_attn_gqa_strided_bf16_d128_pipe: ComputePipelineState,
    // Exotic kernels: Zero-LUT Leech Lambda_24, Kerdock ETF, LDR FFT, Symplectic, Tropical, AMG, MaxVol/FMM.
    gemv_leech_bf16_pipe: ComputePipelineState,
    sgemm_leech_bf16_pipe: ComputePipelineState,
    etf_apply_signs_bf16_pipe: ComputePipelineState,
    etf_topk_silu_affine_bf16_pipe: ComputePipelineState,
    ldr_fft_apply_bf16_pipe: ComputePipelineState,
    symplectic_bias_act_bf16_pipe: ComputePipelineState,
    tropical_matmul_nt_f32_pipe: ComputePipelineState,
    tropical_matmul_nt_i8_pipe: ComputePipelineState,
    tropical_lift_bf16_to_f32_pipe: ComputePipelineState,
    amg_restrict_2d_f32_pipe: ComputePipelineState,
    amg_prolong_add_2d_f32_pipe: ComputePipelineState,
    amg_jacobi_smooth_2d_f32_pipe: ComputePipelineState,
    gather_rows_bf16_pipe: ComputePipelineState,
    row_exp_shift_bf16_pipe: ComputePipelineState,
    fmm_far_accumulate_bf16_pipe: ComputePipelineState,
}

unsafe impl Send for MetalBackend {}
unsafe impl Sync for MetalBackend {}

static METAL: OnceLock<MetalBackend> = OnceLock::new();

fn get_metal() -> &'static MetalBackend {
    METAL.get_or_init(|| {
        let device = Device::system_default()
            .expect("no system default Metal device");
        let queue = device.new_command_queue();
        let opts = CompileOptions::new();
        let library: Library = device.new_library_with_source(KERNELS_MSL, &opts)
            .expect("compile MSL kernels");

        let make_pipe = |name: &str| -> ComputePipelineState {
            let func = library.get_function(name, None)
                .unwrap_or_else(|_| panic!("kernel function {name} not found"));
            device.new_compute_pipeline_state_with_function(&func)
                .unwrap_or_else(|_| panic!("compute pipeline for {name}"))
        };
        MetalBackend {
            silu_pipe: make_pipe("silu"),
            quick_gelu_pipe: make_pipe("quick_gelu"),
            gelu_pipe: make_pipe("gelu"),
            groupnorm_pipe: make_pipe("groupnorm"),
            layernorm_pipe: make_pipe("layer_norm"),
            softmax_pipe: make_pipe("softmax_rowwise"),
            eadd_pipe: make_pipe("elementwise_add"),
            bcast_add_pipe: make_pipe("broadcast_add_channel"),
            flash_attn_pipe: make_pipe("flash_attention"),
            flash_attn_causal_pipe: make_pipe("flash_attention_causal"),
            rms_norm_pipe: make_pipe("rms_norm"),
            silu_f16_pipe: make_pipe("silu_f16"),
            silu_h16_pipe: make_pipe("silu_h16"),
            gelu_f16_pipe: make_pipe("gelu_f16"),
            gelu_f16_pipe_h: make_pipe("gelu_h16"),
            quick_gelu_f16_pipe: make_pipe("quick_gelu_f16"),
            eadd_f16_pipe: make_pipe("elementwise_add_f16"),
            eadd_f16_h_pipe: make_pipe("elementwise_add_h16"),
            emul_f16_pipe: make_pipe("elementwise_mul_f16"),
            emul_h16_pipe: make_pipe("elementwise_mul_h16"),
            sigmoid_gate_f16_pipe: make_pipe("sigmoid_gate_f16"),
            sigmoid_gate_h16_pipe: make_pipe("sigmoid_gate_h16"),
            rms_norm_f16_pipe: make_pipe("rms_norm_f16"),
            rms_norm_f16_pipe_h: make_pipe("rms_norm_h16"),
            rms_norm_wf32_f16_pipe: make_pipe("rms_norm_wf32_f16"),
            rms_norm_wf32_h16_pipe: make_pipe("rms_norm_wf32_h16"),
            rope_apply_f16_pipe: make_pipe("rope_apply_f16"),
            gqa_repeat_f16_pipe: make_pipe("gqa_repeat_f16"),
            eadd_scaled_f16_pipe: make_pipe("elementwise_add_scaled_f16"),
            layernorm_f16_pipe: make_pipe("layer_norm_f16"),
            layernorm_f16_pipe_h: make_pipe("layer_norm_h16"),
            layernorm_f16_out_pipe: make_pipe("layer_norm_f16_out"),
            layernorm_h16_out_pipe: make_pipe("layer_norm_h16_out"),
            groupnorm_f16_pipe: make_pipe("groupnorm_f16"),
            groupnorm_silu_f16_out_pipe: make_pipe("groupnorm_silu_f16_out"),
            groupnorm_silu_f16_inplace_pipe: make_pipe("groupnorm_silu_f16_inplace"),
            cast_f32_to_f16_pipe: make_pipe("cast_f32_to_f16"),
            cast_f16_to_f32_pipe: make_pipe("cast_f16_to_f32"),
            cast_bf16_to_half_pipe: make_pipe("cast_bf16_to_half"),
            cast_half_to_f32_pipe: make_pipe("cast_half_to_f32"),
            copy_f16_pipe: make_pipe("copy_f16"),
            cast_f32_to_half_pipe: make_pipe("cast_f32_to_half"),
            cast_half_to_bf16_pipe: make_pipe("cast_half_to_bf16"),
            bias_add_f16_pipe: make_pipe("bias_add_strided_f16"),
            bias_add_strided_h_pipe: make_pipe("bias_add_strided_h16"),
            im2col_f16_pipe: make_pipe("im2col_f16"),
            bias_add_nc_pipe: make_pipe("bias_add_nc_to_nchw_f16"),
            bias_add_nc_h_pipe: make_pipe("bias_add_nc_to_nchw_h16"),
            upsample_2x_pipe: make_pipe("nearest_upsample_2x_f16"),
            pad_end_1_pipe: make_pipe("pad_end_1_f16"),
            simdgroup_layout_probe_pipe: make_pipe("simdgroup_layout_probe"),
            avg_down_3d_pipe: make_pipe("avg_down_3d_f16"),
            upsample_2x_h_pipe: make_pipe("nearest_upsample_2x_h16"),
            pad_end_1_h_pipe: make_pipe("pad_end_1_h16"),
            avg_down_3d_h_pipe: make_pipe("avg_down_3d_h16"),
            cat_channels_pipe: make_pipe("cat_channels_f16"),
            flash_attn_f16_pipe: make_pipe("flash_attention_f16"),
            modulate_rows_f16_pipe: make_pipe("modulate_rows_f16"),
            modulate_rows_f16_pipe_h: make_pipe("modulate_rows_h16"),
            rms_norm_channels_f16_pipe: make_pipe("rms_norm_channels_f16"),
            rms_norm_channels_h16_pipe: make_pipe("rms_norm_channels_h16"),
            transpose_outer_f16_pipe: make_pipe("transpose_outer_f16"),
            transpose_outer_h16_pipe: make_pipe("transpose_outer_h16"),
            dup_up_3d_f16_pipe: make_pipe("dup_up_3d_f16"),
            dup_up_3d_h16_pipe: make_pipe("dup_up_3d_h16"),
            softmax_rows_scaled_f16_pipe: make_pipe("softmax_rows_scaled_f16"),
            softmax_rows_scaled_h16_pipe: make_pipe("softmax_rows_scaled_h16"),
            extract_frame_pc_f16_pipe: make_pipe("extract_frame_pc_f16"),
            extract_frame_pc_h16_pipe: make_pipe("extract_frame_pc_h16"),
            insert_frame_pc_f16_pipe: make_pipe("insert_frame_pc_f16"),
            insert_frame_pc_h16_pipe: make_pipe("insert_frame_pc_h16"),
            interleave_time_f16_pipe: make_pipe("interleave_time_f16"),
            interleave_time_h16_pipe: make_pipe("interleave_time_h16"),
            add_shifted_f16_pipe: make_pipe("add_shifted_f16"),
            add_shifted_h16_pipe: make_pipe("add_shifted_h16"),
            gate_rows_f16_pipe: make_pipe("gate_rows_f16"),
            gate_rows_f16_pipe_h: make_pipe("gate_rows_h16"),
            final_modulate_f16_pipe: make_pipe("final_modulate_f16"),
            final_modulate_f16_pipe_h: make_pipe("final_modulate_h16"),
            sgemm_bf16_btrans_pipe: make_pipe("sgemm_bf16_btrans"),
            sgemm_bf16_f32_nt_pipe: make_pipe("sgemm_bf16_f32_nt"),
            sgemm_bf16_f32_nt_bias_pipe: make_pipe("sgemm_bf16_f32_nt_bias"),
            sgemm_bf16_f32_nt_add_pipe: make_pipe("sgemm_bf16_f32_nt_add"),
            sgemm_bf16_f32_nt_bias_add_pipe: make_pipe("sgemm_bf16_f32_nt_bias_add"),
            sgemm_bf16_f32_nt_batched_pipe: make_pipe("sgemm_bf16_f32_nt_batched"),
            sgemm_bf16_f32_nn_pipe: make_pipe("sgemm_bf16_f32_nn"),
            sgemm_bf16_h16_nt_pipe: make_pipe("sgemm_bf16_h16_nt"),
            sgemm_bf16_h16_nt_bias_pipe: make_pipe("sgemm_bf16_h16_nt_bias"),
            sgemm_bf16_h16_nt_add_pipe: make_pipe("sgemm_bf16_h16_nt_add"),
            sgemm_bf16_h16_nt_bias_add_pipe: make_pipe("sgemm_bf16_h16_nt_bias_add"),
            sgemm_bf16_h16_nt_batched_pipe: make_pipe("sgemm_bf16_h16_nt_batched"),
            sgemm_bf16_h16_nn_pipe: make_pipe("sgemm_bf16_h16_nn"),
            sgemm_h16_nt_pipe: make_pipe("sgemm_h16_nt"),
            sgemm_h16_nn_pipe: make_pipe("sgemm_h16_nn"),
            gemv_bf16_nt_pipe: make_pipe("gemv_bf16_nt"),
            gemv_bf16_nt_bias_pipe: make_pipe("gemv_bf16_nt_bias"),
            gemv_bf16_nt_add_pipe: make_pipe("gemv_bf16_nt_add"),
            gemv_bf16_nt_bias_add_pipe: make_pipe("gemv_bf16_nt_bias_add"),
            gemv_bf16_nn_pipe: make_pipe("gemv_bf16_nn"),
            gemv_h16_nt_pipe: make_pipe("gemv_h16_nt"),
            gemv_h16_nn_pipe: make_pipe("gemv_h16_nn"),
            flash_attn_strided_bf16_d64_pipe: make_pipe("flash_attention_strided_bf16_d64"),
            flash_attn_strided_h16_d64_pipe: make_pipe("flash_attention_strided_h16_d64"),
            flash_attn_d512_bf16_pipe: make_pipe("flash_attention_d512_bf16"),
            flash_attn_tiled_pipes: [
                (16,  make_pipe("flash_attention_tiled_d16")),
                (32,  make_pipe("flash_attention_tiled_d32")),
                (64,  make_pipe("flash_attention_tiled_d64")),
                (96,  make_pipe("flash_attention_tiled_d96")),
                (128, make_pipe("flash_attention_tiled_d128")),
            ],
            flash_attn_split_pipes: [
                (96,  make_pipe("flash_attention_split_d96")),
                (128, make_pipe("flash_attention_split_d128")),
            ],
            flash_attn_reg_pipes: [
                (96,  make_pipe("flash_attention_reg_d96")),
                (128, make_pipe("flash_attention_reg_d128")),
            ],
            flash_attn_fast_bf16_pipes: [
                (32,  make_pipe("flash_attention_fast_bf16_d32")),
                (64,  make_pipe("flash_attention_fast_bf16_d64")),
                (96,  make_pipe("flash_attention_fast_bf16_d96")),
                (128, make_pipe("flash_attention_fast_bf16_d128")),
            ],
            flash_attn_fast_h16_pipes: [
                (32,  make_pipe("flash_attention_fast_h16_d32")),
                (64,  make_pipe("flash_attention_fast_h16_d64")),
                (96,  make_pipe("flash_attention_fast_h16_d96")),
                (128, make_pipe("flash_attention_fast_h16_d128")),
            ],
            swiglu_f16_pipe: make_pipe("swiglu_f16"),
            swiglu_h16_pipe: make_pipe("swiglu_h16"),
            gate_add_f16_pipe: make_pipe("gate_add_f16"),
            gate_rows_add_f16_pipe: make_pipe("gate_rows_add_f16"),
            gate_rows_add_h16_pipe: make_pipe("gate_rows_add_h16"),
            bias_gelu_f16_pipe: make_pipe("bias_gelu_f16"),
            bias_gelu_h16_pipe: make_pipe("bias_gelu_h16"),
            concat_cols_u16_pipe: make_pipe("concat_cols_u16"),
            tail_frames_u16_pipe: make_pipe("tail_frames_u16"),
            concat_time_u16_pipe: make_pipe("concat_time_u16"),
            rms_norm_channels_silu_f16_out_pipe: make_pipe("rms_norm_channels_silu_f16_out"),
            rms_norm_channels_silu_h16_out_pipe: make_pipe("rms_norm_channels_silu_h16_out"),
            rms_norm_channels_silu_f16_inplace_pipe: make_pipe("rms_norm_channels_silu_f16_inplace"),
            rms_norm_channels_silu_h16_inplace_pipe: make_pipe("rms_norm_channels_silu_h16_inplace"),
            permute_lh_to_hl_pipe: make_pipe("permute_lh_to_hl_f16"),
            permute_lh_to_hl_pipe_h: make_pipe("permute_lh_to_hl_h16"),
            permute_lh_to_hl_strided_pipe: make_pipe("permute_lh_to_hl_f16_strided"),
            permute_hl_to_lh_pipe: make_pipe("permute_hl_to_lh_f16"),
            permute_hl_to_lh_pipe_h: make_pipe("permute_hl_to_lh_h16"),
            geglu_split_pipe: make_pipe("geglu_split_f16"),
            nchw_to_nhwc_pipe: make_pipe("nchw_to_nhwc_f16"),
            nhwc_to_nchw_pipe: make_pipe("nhwc_to_nchw_f16"),
            temporal_reshape_to_pipe: make_pipe("temporal_reshape_to_f16"),
            temporal_reshape_from_pipe: make_pipe("temporal_reshape_from_f16"),
            pos_embed_add_pipe: make_pipe("pos_embed_add_f16"),
            gelu_erf_f16_pipe: make_pipe("gelu_erf_f16"),
            rope_pairs_f16_pipe: make_pipe("rope_pairs_f16"),
            rope_pairs_f16_pipe_h: make_pipe("rope_pairs_h16"),
            modulate_f16_pipe: make_pipe("modulate_f16"),
            gate_mul_f16_pipe: make_pipe("gate_mul_f16"),
            slice_cols_f16_pipe: make_pipe("slice_cols_f16"),
            copy_matrix_u16_pipe: make_pipe("copy_matrix_u16"),
            rms_norm_f16_out_pipe: make_pipe("rms_norm_f16_out"),
            rms_norm_h16_out_pipe: make_pipe("rms_norm_h16_out"),
            rms_norm_wf32_modulate_f16_out_pipe: make_pipe("rms_norm_wf32_modulate_f16_out"),
            rms_norm_wf32_modulate_h16_out_pipe: make_pipe("rms_norm_wf32_modulate_h16_out"),
            layer_norm_modulate_f16_out_pipe: make_pipe("layer_norm_modulate_f16_out"),
            layer_norm_modulate_h16_out_pipe: make_pipe("layer_norm_modulate_h16_out"),
            swiglu_split_f16_pipe: make_pipe("swiglu_split_f16"),
            swiglu_split_h16_pipe: make_pipe("swiglu_split_h16"),
            split_3_u16_pipe: make_pipe("split_3_u16"),
            split_4_u16_pipe: make_pipe("split_4_u16"),
            concat_seq_hl_u16_pipe: make_pipe("concat_seq_hl_u16"),
            im2col_batched_nhwc_f16_pipe: make_pipe("im2col_batched_nhwc_f16"),
            nhwc_to_nchw_bias_f16_pipe: make_pipe("nhwc_to_nchw_bias_f16"),
            winograd_in_f16_pipe: make_pipe("winograd_in_f16"),
            winograd_out_f16_pipe: make_pipe("winograd_out_f16"),
            conv2d_3x3_direct_f16_pipe: make_pipe("conv2d_3x3_direct_f16"),
            groupnorm_nchw_to_nhwc_f16_out_pipe: make_pipe("groupnorm_nchw_to_nhwc_f16_out"),
            nhwc_to_nchw_add_f16_pipe: make_pipe("nhwc_to_nchw_add_f16"),
            geglu_split_vec4_f16_pipe: make_pipe("geglu_split_vec4_f16"),
            cat_channels_vec4_f16_pipe: make_pipe("cat_channels_vec4_f16"),
            sgemm_q8_0_h16_nt_pipe: make_pipe("sgemm_q8_0_h16_nt"),
            sgemm_q8_0_h16_nt_bias_pipe: make_pipe("sgemm_q8_0_h16_nt_bias"),
            sgemm_q8_0_h16_nt_add_pipe: make_pipe("sgemm_q8_0_h16_nt_add"),
            sgemm_q8_0_h16_nt_bias_add_pipe: make_pipe("sgemm_q8_0_h16_nt_bias_add"),
            sgemm_q4_0_h16_nt_pipe: make_pipe("sgemm_q4_0_h16_nt"),
            sgemm_q4_0_h16_nt_bias_pipe: make_pipe("sgemm_q4_0_h16_nt_bias"),
            sgemm_q4_0_h16_nt_add_pipe: make_pipe("sgemm_q4_0_h16_nt_add"),
            sgemm_q4_0_h16_nt_bias_add_pipe: make_pipe("sgemm_q4_0_h16_nt_bias_add"),
            sgemm_q8_0_f32_nt_pipe: make_pipe("sgemm_q8_0_f32_nt"),
            sgemm_q8_0_f32_nt_bias_pipe: make_pipe("sgemm_q8_0_f32_nt_bias"),
            sgemm_q8_0_f32_nt_add_pipe: make_pipe("sgemm_q8_0_f32_nt_add"),
            sgemm_q8_0_f32_nt_bias_add_pipe: make_pipe("sgemm_q8_0_f32_nt_bias_add"),
            sgemm_q4_0_f32_nt_pipe: make_pipe("sgemm_q4_0_f32_nt"),
            sgemm_q4_0_f32_nt_bias_pipe: make_pipe("sgemm_q4_0_f32_nt_bias"),
            sgemm_q4_0_f32_nt_add_pipe: make_pipe("sgemm_q4_0_f32_nt_add"),
            sgemm_q4_0_f32_nt_bias_add_pipe: make_pipe("sgemm_q4_0_f32_nt_bias_add"),
            gemv_q8_0_nt_pipe: make_pipe("gemv_q8_0_nt"),
            gemv_q8_0_nt_bias_pipe: make_pipe("gemv_q8_0_nt_bias"),
            gemv_q8_0_nt_add_pipe: make_pipe("gemv_q8_0_nt_add"),
            gemv_q8_0_nt_bias_add_pipe: make_pipe("gemv_q8_0_nt_bias_add"),
            gemv_q4_0_nt_pipe: make_pipe("gemv_q4_0_nt"),
            gemv_q4_0_nt_bias_pipe: make_pipe("gemv_q4_0_nt_bias"),
            gemv_q4_0_nt_add_pipe: make_pipe("gemv_q4_0_nt_add"),
            gemv_q4_0_nt_bias_add_pipe: make_pipe("gemv_q4_0_nt_bias_add"),
            fwht_block_bf16_pipe: make_pipe("fwht_block_bf16"),
            flash_attn_gqa_strided_bf16_d128_pipe: make_pipe("flash_attention_gqa_strided_bf16_d128"),
            gemv_leech_bf16_pipe: make_pipe("gemv_leech_bf16"),
            sgemm_leech_bf16_pipe: make_pipe("sgemm_leech_bf16"),
            etf_apply_signs_bf16_pipe: make_pipe("etf_apply_signs_bf16"),
            etf_topk_silu_affine_bf16_pipe: make_pipe("etf_topk_silu_affine_bf16"),
            ldr_fft_apply_bf16_pipe: make_pipe("ldr_fft_apply_bf16"),
            symplectic_bias_act_bf16_pipe: make_pipe("symplectic_bias_act_bf16"),
            tropical_matmul_nt_f32_pipe: make_pipe("tropical_matmul_nt_f32"),
            tropical_matmul_nt_i8_pipe: make_pipe("tropical_matmul_nt_i8"),
            tropical_lift_bf16_to_f32_pipe: make_pipe("tropical_lift_bf16_to_f32"),
            amg_restrict_2d_f32_pipe: make_pipe("amg_restrict_2d_f32"),
            amg_prolong_add_2d_f32_pipe: make_pipe("amg_prolong_add_2d_f32"),
            amg_jacobi_smooth_2d_f32_pipe: make_pipe("amg_jacobi_smooth_2d_f32"),
            gather_rows_bf16_pipe: make_pipe("gather_rows_bf16"),
            row_exp_shift_bf16_pipe: make_pipe("row_exp_shift_bf16"),
            fmm_far_accumulate_bf16_pipe: make_pipe("fmm_far_accumulate_bf16"),
            device,
            queue,
        }
    })
}

// ---------- Buffer pool ----------------------------------------------------

thread_local! {
    /// Pooled buffers, each tagged with the commit sequence in effect when it
    /// was released. A buffer must not be handed out again until the GPU work
    /// that was still reading it has finished.
    static BUF_POOL: RefCell<HashMap<usize, Vec<(Option<metal::CommandBuffer>, Buffer)>>> =
        RefCell::new(HashMap::new());
    static BUF_POOL_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The most recently committed command buffer, so a released scratch
    /// buffer can be held until the work that touched it has finished.
    static LAST_CMD: RefCell<Option<metal::CommandBuffer>> = const { RefCell::new(None) };
}

/// Record a committed command buffer as the one a subsequent `release_buffer`
/// should wait on.
///
/// Without this the pool recycled scratch the moment it was *encoded*, so a
/// later acquire could zero-fill a buffer that an earlier, still-running matmul
/// was reading — and that reader then produced a row of zeros. It only bites
/// when command buffers actually overlap, which is why it looked like a rare
/// per-process flake for most of this project and then reproduced 8 times in 9
/// under GPU contention.
fn note_commit(cmd: &metal::CommandBufferRef) {
    LAST_CMD.with(|c| *c.borrow_mut() = Some(cmd.to_owned()));
}

/// True once the GPU has finished with this command buffer (or there is none).
fn cmd_done(c: &Option<metal::CommandBuffer>) -> bool {
    match c {
        None => true,
        Some(cb) => matches!(
            cb.status(),
            metal::MTLCommandBufferStatus::Completed | metal::MTLCommandBufferStatus::Error
        ),
    }
}

/// Acquire a `[bytes]`-sized MTLBuffer (Shared storage). Pulled from a
/// thread-local pool when one of the same size is available and its last
/// GPU command buffer has completed, else allocated fresh.
///
/// Contents are UNINITIALISED (same contract as fresh allocations). Callers
/// that accumulate into a buffer must call `zero_buffer_gpu` explicitly.
fn acquire_buffer(bytes: usize) -> Buffer {
    let alloc_bytes = bytes.max(16);
    let recycled = BUF_POOL.with_borrow_mut(|pool| {
        if let Some(bufs) = pool.get_mut(&alloc_bytes) {
            if let Some(i) = bufs.iter().position(|(cmd, _)| cmd_done(cmd)) {
                BUF_POOL_BYTES.with(|t| t.set(t.get().saturating_sub(alloc_bytes)));
                return Some(bufs.swap_remove(i).1);
            }
        }
        None
    });
    if let Some(buf) = recycled {
        return buf;
    }
    let backend = get_metal();
    let buf = backend.device.new_buffer(alloc_bytes as u64, metal::MTLResourceOptions::StorageModeShared);
    PEAK_ALLOCATED.fetch_max(backend.device.current_allocated_size(), std::sync::atomic::Ordering::Relaxed);
    buf
}

/// Same as `acquire_buffer`, but blit-zeroes recycled buffers for legacy MPS
/// callers where stale NaNs can poison `beta = 0` matmul outputs.
fn acquire_buffer_zeroed(bytes: usize) -> Buffer {
    let alloc_bytes = bytes.max(16);
    let recycled = BUF_POOL.with_borrow_mut(|pool| {
        if let Some(bufs) = pool.get_mut(&alloc_bytes) {
            if let Some(i) = bufs.iter().position(|(cmd, _)| cmd_done(cmd)) {
                BUF_POOL_BYTES.with(|t| t.set(t.get().saturating_sub(alloc_bytes)));
                return Some(bufs.swap_remove(i).1);
            }
        }
        None
    });
    if let Some(buf) = recycled {
        with_cmd(|cmd| {
            let blit = cmd.new_blit_command_encoder();
            blit.fill_buffer(&buf, metal::NSRange::new(0, alloc_bytes as u64), 0);
            blit.end_encoding();
        });
        return buf;
    }
    let backend = get_metal();
    let buf = backend.device.new_buffer(alloc_bytes as u64, metal::MTLResourceOptions::StorageModeShared);
    PEAK_ALLOCATED.fetch_max(backend.device.current_allocated_size(), std::sync::atomic::Ordering::Relaxed);
    buf
}

/// Whether `buf` straddles a 4 GiB boundary in the GPU's address space.
fn crosses_4gib(buf: &Buffer) -> bool {
    let start = buf.gpu_address();
    let end = start + buf.length().max(1) - 1;
    start >> 32 != end >> 32
}

/// `acquire_buffer` for an MPS matmul operand: never one that straddles a
/// 4 GiB boundary of GPU address space.
///
/// MPSMatrixMultiplication computes garbage for the whole 256-row tile in
/// which an operand crosses such a boundary — measured on the Krea 2 VAE's
/// attention, where the scores buffer crossed at row 2588 and rows 2368-2623
/// came back NaN, identically in every query block and every repeat. Where a
/// buffer lands depends on everything allocated before it, which is why this
/// looked like a race: the same forward failed in one process and not the
/// next, and anything that changed pool reuse (CPU waits around each matmul)
/// changed how often it hit. Large scratch is the exposed case — a 192 MB
/// operand crosses about one time in twenty.
///
/// A crossing buffer is held while the next is fetched, so the retry lands
/// elsewhere, then pooled again for non-MPS use.
fn acquire_mps_buffer(bytes: usize) -> Buffer {
    if bytes as u64 >= 1 << 32 {
        // Cannot fit between two boundaries; the caller must split the matmul.
        panic!("acquire_mps_buffer: a {bytes}-byte MPS operand necessarily crosses a 4 GiB boundary");
    }
    let mut held = Vec::new();
    let buf = loop {
        let b = acquire_buffer_zeroed(bytes);
        if !crosses_4gib(&b) {
            break b;
        }
        held.push(b);
        assert!(held.len() < 64, "acquire_mps_buffer: no {bytes}-byte buffer clear of a 4 GiB boundary");
    };
    for b in held {
        release_buffer(b);
    }
    buf
}

/// Diagnostic, `KLEARU_MPS_ADDR=1`: each MPS operand that ends within 64 MB
/// of a 4 GiB boundary of GPU address space, or starts within 64 MB after one.
fn mps_addr_report(ops: &[(&str, &Buffer)]) {
    // `KLEARU_MPS_ADDR=all` prints every operand.
    thread_local! { static ON: Option<bool> = std::env::var("KLEARU_MPS_ADDR").ok().map(|v| v == "all"); }
    let Some(all) = ON.with(|v| *v) else { return };
    const MARGIN: u64 = 64 << 20;
    for (what, b) in ops {
        let (start, end) = (b.gpu_address(), b.gpu_address() + b.length());
        let to_next = ((end >> 32) + 1) * (1 << 32) - end;
        let from_prev = start - ((start >> 32) << 32);
        if all || crosses_4gib(b) || to_next < MARGIN || from_prev < MARGIN {
            println!(
                "[mps addr] {what} {start:#x}..{end:#x} ({} MB): ends {:.2} MB before a boundary, starts {:.2} MB after one{}",
                b.length() >> 20, to_next as f64 / 1048576.0, from_prev as f64 / 1048576.0,
                if crosses_4gib(b) { " — CROSSES" } else { "" }
            );
        }
    }
}

/// High-water mark of the device's allocated size, sampled at each fresh pool
/// allocation. Reported by `gpu_memory_report`: the size at a quiet point says
/// nothing about how far in-flight work pushed it.
static PEAK_ALLOCATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// ---------- Async dispatch + lazy flush -----------------------------------
//
// Each `*_gpu` / `*_buf` dispatcher commits its command buffer to the
// shared queue WITHOUT calling `wait_until_completed`. Metal serializes
// kernels on the same queue automatically, and Metal's hazard tracker
// inserts the right inter-cmd dependencies for shared buffers — so
// successive kernels see correct ordering without an explicit CPU wait.
//
// The wait is moved to CPU-access boundaries: `download_to_f32`, the
// `upload_*` paths that CPU-write into a freshly-acquired buffer, and
// `convert_or_get_cached_f16` on cache miss. We track the most recent
// committed cmd and `flush()` waits on it (which transitively guarantees
// every prior cmd on the queue is also complete).
//
// Per SDXL inference: ~30K kernel dispatches → ~30K → ~50 waits. At ~1ms
// per wait, that's ~30s saved per inference on the GPU residence path.

thread_local! {
    /// Counter of cmds committed without an explicit wait. When > 0,
    /// `flush()` submits an empty barrier cmd and waits on it — Metal
    /// serializes ops on the queue, so a single trailing wait drains
    /// all prior in-flight work.
    /// Every command buffer committed since the last `flush()`. `flush` waits
    /// on each one individually: command buffers on a single queue are
    /// *scheduled* in order but may *execute* concurrently, so an empty barrier
    /// buffer committed last can complete while a heavy matmul is still
    /// writing. That produced output whose trailing rows were still zero.
    static PENDING_CMDS: std::cell::RefCell<Vec<metal::CommandBuffer>> =
        const { std::cell::RefCell::new(Vec::new()) };

    /// Shared command buffer for the current "batch". When set, every
    /// `*_f16_gpu` kernel dispatch and MPS sgemm appends a new encoder to
    /// this buffer instead of creating its own — saving the
    /// `new_command_buffer + commit` overhead (~50-200μs CPU each) per
    /// kernel call. With ~600+ kernels per SDXL UNet step, this collapses
    /// to a single command-buffer creation+commit per `flush()`.
    static CURRENT_CMD: std::cell::RefCell<Option<metal::CommandBuffer>>
        = const { std::cell::RefCell::new(None) };

    /// Active shared compute command encoder on `CURRENT_CMD`. Kept open across
    /// back-to-back compute dispatches inside `begin_batch()` and automatically
    /// ended before any blit/MPS/flush/rollover. Eliminates ~2,000 encoder
    /// create/destroy round-trips per SDXL step.
    static CURRENT_ENC: std::cell::RefCell<Option<metal::ComputeCommandEncoder>>
        = const { std::cell::RefCell::new(None) };

    /// Dispatches encoded into the open batch since it was created. A batch that
    /// grows without bound eventually holds the GPU long enough to be killed
    /// by the watchdog, so `with_cmd` / `with_compute_encoder` rolls it over at
    /// `MAX_BATCH_ENCODERS`.
    static BATCH_ENCODERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };

    /// When true, the MPS sgemm wrapper uses f32 scratch + MPS f32 sgemm
    /// (the slower-but-safer path). Default is false (fast f16 scratch
    /// path). Set true around code paths whose intermediate matmul
    /// outputs can exceed fp16 max (≈65504) — notably SDXL VAE decoder,
    /// where some activations grow to ~23K and MPS-f16-output overflow
    /// produces Inf → NaN in the final image.
    static USE_F32_SGEMM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_FLASH_ATTN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Route `sgemm_f16_a_btrans_buf` through the native bf16 MMA kernel
    /// instead of MPS. Native Apple7 MMA is now the default for all `sgemm_f16_*`;
    /// set `KLEARU_USE_MPS_GEMM=1` or call `set_use_mps_gemm(true)` to fall back
    /// to legacy MPS for A/B testing.
    static USE_BF16_GEMM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static USE_MPS_GEMM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static USE_MPS_GEMM_ENV: bool = std::env::var_os("KLEARU_USE_MPS_GEMM").is_some();

    /// Fence every thread's MPS matmuls (older spelling of
    /// `KLEARU_MPS_FENCE=on`).
    static MM_FLUSH: bool = std::env::var("KLEARU_MM_FLUSH").is_ok();

    /// Per-thread opt-in to fencing MPS matmuls (see `set_mps_barrier`).
    static MPS_BARRIER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Process-wide override of the MPS fence for A/B runs:
    /// `KLEARU_MPS_FENCE=off` or `on`, whatever the thread asked for.
    static MPS_FENCE_ENV: Option<bool> = match std::env::var("KLEARU_MPS_FENCE").as_deref() {
        Ok("off") => Some(false),
        Ok("on") => Some(true),
        _ => None,
    };

    /// Route the MPS matmul scratch through IEEE f16 storage instead of
    /// bfloat16. Set while a half-storage model (currently the VAE decoder,
    /// and the DiT when enabled) is running.
    static SGEMM_HALF_IO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// Run MPSGraph convolutions in f32 rather than f16.
    ///
    /// The input cast is not what costs precision — bf16's 8 mantissa bits fit
    /// inside f16's 10 — but a 3x3 convolution over up to 1024 channels sums
    /// ~9216 products, and doing that in f16 loses far more than the storage
    /// format does. The VAE decoder is the path where it shows.
    static USE_F32_CONV: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tell the MPS matmul wrapper that its bf16 arguments are actually IEEE f16.
pub fn set_sgemm_half_io(v: bool) {
    SGEMM_HALF_IO.with(|c| c.set(v));
}

/// Run MPSGraph convolutions in f32. Costs ~2x conv memory and time.
pub fn set_use_f32_conv(v: bool) {
    USE_F32_CONV.with(|c| c.set(v));
}

/// Enable the native bf16 simdgroup GEMM for B-transposed matmuls.
pub fn set_use_bf16_gemm(v: bool) {
    USE_BF16_GEMM.with(|c| c.set(v));
}

/// Opt into legacy MPS matrix multiplication instead of the native Apple7 MMA
/// kernels. Returns the previous setting.
pub fn set_use_mps_gemm(v: bool) -> bool {
    USE_MPS_GEMM.with(|c| c.replace(v))
}

fn use_mps_gemm() -> bool {
    !USE_BF16_GEMM.with(|c| c.get())
        && (USE_MPS_GEMM.with(|c| c.get()) || USE_MPS_GEMM_ENV.with(|v| *v))
}

/// RAII scope guard that restores a thread-local Metal flag on drop (even on panic).
pub struct MetalFlagGuard {
    restore: fn(bool),
    prev: bool,
}
impl Drop for MetalFlagGuard {
    fn drop(&mut self) {
        (self.restore)(self.prev);
    }
}

pub fn scoped_f32_sgemm(v: bool) -> MetalFlagGuard {
    let prev = USE_F32_SGEMM.with(|c| c.replace(v));
    MetalFlagGuard { restore: set_use_f32_sgemm, prev }
}

pub fn scoped_sgemm_half_io(v: bool) -> MetalFlagGuard {
    let prev = SGEMM_HALF_IO.with(|c| c.replace(v));
    MetalFlagGuard { restore: set_sgemm_half_io, prev }
}

pub fn scoped_mps_barrier(v: bool) -> MetalFlagGuard {
    let prev = MPS_BARRIER.with(|c| c.replace(v));
    MetalFlagGuard { restore: |p| { set_mps_barrier(p); }, prev }
}

pub fn scoped_force_flash_attn(v: bool) -> MetalFlagGuard {
    let prev = FORCE_FLASH_ATTN.with(|c| c.replace(v));
    MetalFlagGuard { restore: set_force_flash_attn, prev }
}

pub fn scoped_use_f32_conv(v: bool) -> MetalFlagGuard {
    let prev = USE_F32_CONV.with(|c| c.replace(v));
    MetalFlagGuard { restore: set_use_f32_conv, prev }
}

/// Switch the MPS sgemm wrapper to the f32-precision path. Call before
/// VAE decode (or any other matmul-heavy code with large intermediate
/// magnitudes) and reset to false afterward.
pub fn set_use_f32_sgemm(v: bool) {
    USE_F32_SGEMM.with(|c| c.set(v));
}

/// Fence every MPS matmul on both sides with a CPU wait: before it, for the
/// bf16 -> f16/f32 scratch casts and everything else in flight, and after it,
/// before anything reads its output. Returns the previous setting.
///
/// The failure behind Krea 2's all-NaN forwards and the VAE's black bands
/// turned out to be address placement, not ordering: MPSMatrixMultiplication
/// garbles the tile in which an operand crosses a 4 GiB boundary of GPU
/// address space, fenced or not, and `acquire_mps_buffer` now keeps every
/// operand clear of one (`gemm_bench::mps_matmul_across_4gib`). With that,
/// Krea's transformer runs clean unfenced (4 of 4 processes).
///
/// The fence stays on for Krea because one unfenced failure remains:
/// `gemm_bench::mps_unfenced_chain_locate` still garbles a 64-480-row block,
/// fixed per process, in a dependent chain at Krea's FFN shape (6144 x
/// 16384), with no operand near a 4 GiB boundary — but only unfenced. Fenced,
/// it has never failed (every reference run, and ~20 Krea processes), and it
/// costs Krea nothing measurable. SD 1.5, SDXL, Flux, HiDream-O1 and Wan 2.2
/// shapes stay clean unfenced in the same chain, and the fence would cost
/// them up to 2x per matmul (`mps_fence_cost`), so it is opt-in per thread.
///
/// Ruled out along the way, on the Krea transformer: GPU-side ordering (an
/// MTLEvent chain serialising every command buffer), MPS object lifetime,
/// MPS-internal scratch (it allocates none), and working-set overcommit.
///
/// `KLEARU_MPS_FENCE=on|off` overrides this for every thread.
pub fn set_mps_barrier(v: bool) -> bool {
    MPS_BARRIER.with(|c| c.replace(v))
}

/// Whether this thread's MPS matmuls are fenced.
fn mps_fenced() -> bool {
    MPS_FENCE_ENV.with(|v| *v)
        .unwrap_or_else(|| MM_FLUSH.with(|v| *v) || MPS_BARRIER.with(|c| c.get()))
}

/// Run one MPS matmul — its input casts, the matmul and its output cast — with
/// a CPU wait on each side of the matmul when this thread asks for one (see
/// `set_mps_barrier`).
fn fence_mps(casts: impl FnOnce(), matmul: impl FnOnce(), out_cast: impl FnOnce()) {
    let fenced = mps_fenced();
    // `flush` commits the caller's open batch; reopen it, so the fence does
    // not also change how the rest of the caller's work is batched.
    let fence = || {
        if fenced {
            let in_batch = CURRENT_CMD.with(|c| c.borrow().is_some());
            flush();
            if in_batch {
                begin_batch();
            }
        }
    };
    casts();
    fence();
    matmul();
    fence();
    out_cast();
}

/// Force all SDPA to use flash attention (bypass MPSGraph). MPSGraph's
/// SDPA calls `flush()` internally to create its own command buffer,
/// which disrupts the caller's open batch and causes NaN in the
/// per-block video forward path. Flash attention dispatches via
/// `with_cmd` and stays within the caller's batch.
pub fn set_force_flash_attn(v: bool) {
    FORCE_FLASH_ATTN.with(|c| c.set(v));
}

pub fn force_flash_attn() -> bool {
    FORCE_FLASH_ATTN.with(|c| c.get())
}

/// Open a "batch" — subsequent kernel dispatches and MPS sgemms append to
/// a single shared command buffer, committed at the next `flush()`.
/// Idempotent if a batch is already open.
/// Counter for labeling command buffers (diagnostic).
pub static CMD_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Dispatches per batched command buffer before it is committed and a fresh one
/// opened. Purely a duration guard — see `MMA_MAX_ROWS` for why.
const MAX_BATCH_ENCODERS: usize = 128;

/// Close the active shared compute encoder (if any) before encoding a blit/MPS
/// command or committing `CURRENT_CMD`.
#[inline]
fn end_compute_encoder() {
    CURRENT_ENC.with(|e| {
        if let Some(enc) = e.borrow_mut().take() {
            enc.end_encoding();
        }
    });
}

pub fn begin_batch() {
    CURRENT_CMD.with(|c| {
        let mut bw = c.borrow_mut();
        if bw.is_none() {
            let backend = get_metal();
            let cmd = backend.queue.new_command_buffer().to_owned();
            let id = CMD_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            cmd.set_label(&format!("klearu-batch-{id}"));
            *bw = Some(cmd);
            BATCH_ENCODERS.with(|b| b.set(0));
        }
    });
}

/// Run `f` with a `&ComputeCommandEncoderRef`. Inside an open `begin_batch()`
/// window, reuses a single persistent `ComputeCommandEncoder` across adjacent
/// compute dispatches (Metal's serial compute encoder tracks buffer hazards
/// automatically). Outside a batch, creates + commits a dedicated command buffer.
///
/// NOTE: Callers that bind non-zero `set_threadgroup_memory_length(0, len)`
/// MUST reset `enc.set_threadgroup_memory_length(0, 0)` immediately after
/// dispatching so subsequent dispatches on the shared encoder do not inherit
/// dynamic threadgroup memory reservations.
#[inline]
fn with_compute_encoder<F>(f: F)
where
    F: FnOnce(&metal::ComputeCommandEncoderRef),
{
    let in_batch = CURRENT_CMD.with(|c| c.borrow().is_some());
    if in_batch {
        CURRENT_ENC.with(|e| {
            let mut enc_slot = e.borrow_mut();
            if enc_slot.is_none() {
                CURRENT_CMD.with(|c| {
                    let bw = c.borrow();
                    let cmd = bw.as_ref().expect("in_batch implies CURRENT_CMD is Some");
                    *enc_slot = Some(cmd.new_compute_command_encoder().to_owned());
                });
            }
            let enc = enc_slot.as_ref().unwrap();
            f(enc);
        });
        let n = BATCH_ENCODERS.with(|b| { let n = b.get() + 1; b.set(n); n });
        if n >= MAX_BATCH_ENCODERS {
            end_compute_encoder();
            CURRENT_CMD.with(|c| {
                if let Some(cmd) = c.borrow_mut().take() {
                    note_commit(&cmd);
                    cmd.commit();
                    PENDING_CMDS.with(|p| p.borrow_mut().push(cmd));
                }
            });
            BATCH_ENCODERS.with(|b| b.set(0));
            begin_batch();
        }
    } else {
        let backend = get_metal();
        let cmd = backend.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        f(enc);
        enc.end_encoding();
        note_commit(cmd);
        cmd.commit();
        PENDING_CMDS.with(|p| p.borrow_mut().push(cmd.to_owned()));
    }
}

/// Run `f` with a `&CommandBufferRef`. If a batch is open, the shared
/// buffer is used (caller does NOT commit). If not, a fresh buffer is
/// created and committed automatically. Ends any open shared compute encoder
/// first so blit / MPS encoders can legally open on `cmd`.
#[inline]
fn with_cmd<F>(f: F)
where
    F: FnOnce(&metal::CommandBufferRef),
{
    end_compute_encoder();
    CURRENT_CMD.with(|c| {
        let bw = c.borrow();
        if let Some(cmd) = bw.as_ref() {
            // Batch is open — share. Caller must NOT commit.
            f(cmd);
            drop(bw);
            let n = BATCH_ENCODERS.with(|b| { let n = b.get() + 1; b.set(n); n });
            if n >= MAX_BATCH_ENCODERS {
                // Roll over rather than let one command buffer grow long enough
                // for the watchdog to kill it. The queue is serial, so the work
                // still runs in encode order; only the commit boundary moves.
                if let Some(cmd) = c.borrow_mut().take() {
                    note_commit(&cmd);
                    cmd.commit();
                    PENDING_CMDS.with(|p| p.borrow_mut().push(cmd));
                }
                BATCH_ENCODERS.with(|b| b.set(0));
                begin_batch();
            }
        } else {
            drop(bw);
            // No batch. Create + commit our own.
            let backend = get_metal();
            let cmd = backend.queue.new_command_buffer();
            f(cmd);
            note_commit(cmd);
            cmd.commit();
            PENDING_CMDS.with(|p| p.borrow_mut().push(cmd.to_owned()));
        }
    });
}

#[inline]
#[allow(dead_code)] // legacy callers; use with_cmd in new code
fn commit_async(cmd: &metal::CommandBufferRef) {
    // When a batch is open, the caller's cmd IS the shared cmd — don't
    // commit it; flush() will handle that. Detect by reference equality
    // (CommandBufferRef pointer).
    let in_batch = CURRENT_CMD.with(|c| c.borrow().is_some());
    if in_batch { return; }
    note_commit(cmd);
    cmd.commit();
    PENDING_CMDS.with(|c| c.borrow_mut().push(cmd.to_owned()));
}

/// Wait for all in-flight GPU work to complete. Cheap if no async cmds are
/// pending. Call before any CPU read or fresh CPU write to a buffer that
/// may have been touched by an async-committed kernel. If a batch is open,
/// ends any active compute encoder and commits/clears the batch first.
pub fn flush() {
    end_compute_encoder();
    CURRENT_CMD.with(|c| {
        if let Some(cmd) = c.borrow_mut().take() {
            note_commit(&cmd);
            cmd.commit();
            PENDING_CMDS.with(|p| p.borrow_mut().push(cmd));
        }
    });
    // Wait on each committed buffer. An empty barrier buffer is not enough:
    // it can complete before work committed ahead of it has finished.
    let pending: Vec<metal::CommandBuffer> =
        PENDING_CMDS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    for cmd in pending {
        cmd.wait_until_completed();
        // A command buffer that faults or is killed by the GPU watchdog leaves
        // its output *partially written* and reports nothing unless asked, so
        // silence here would look exactly like a miscomputing kernel.
        if cmd.status() == metal::MTLCommandBufferStatus::Error {
            use metal::foreign_types::ForeignType;
            let raw = cmd.as_ptr() as *mut objc2::runtime::AnyObject;
            let err: *mut objc2::runtime::AnyObject = unsafe { objc2::msg_send![raw, error] };
            let desc = if err.is_null() {
                "(no description)".to_string()
            } else {
                unsafe {
                    let s: *mut objc2::runtime::AnyObject =
                        objc2::msg_send![err, localizedDescription];
                    let c: *const std::os::raw::c_char = objc2::msg_send![s, UTF8String];
                    std::ffi::CStr::from_ptr(c).to_string_lossy().into_owned()
                }
            };
            panic!(
                "Metal command buffer failed: {desc}\n\
                 If this is kIOGPUCommandBufferCallbackErrorImpactingInteractivity, \
                 macOS killed the work for holding the GPU too long; the output \
                 buffer is partially written, so continuing would silently produce \
                 zeros. It fires when something else is competing for the GPU — \
                 another generation process, or heavy display work. Run one job at \
                 a time (scripts/wan_run.sh enforces this) and retry."
            );
        }
    }
}

/// Start a GPU trace capture to a `.gputrace` file. Requires
/// `METAL_CAPTURE_ENABLED=1` in the environment. The trace can be
/// opened in Xcode → Open Developer Tool → Metal System Trace, or
/// just double-click the `.gputrace` bundle.
pub fn gpu_capture_start(path: &str) {
    unsafe {
        let mgr_cls = AnyClass::get("MTLCaptureManager").expect("MTLCaptureManager");
        let mgr: *mut AnyObject = msg_send![mgr_cls, sharedCaptureManager];
        let desc_cls = AnyClass::get("MTLCaptureDescriptor").expect("MTLCaptureDescriptor");
        let desc: *mut AnyObject = msg_send![desc_cls, alloc];
        let desc: *mut AnyObject = msg_send![desc, init];
        let backend = get_metal();
        use metal::foreign_types::ForeignType;
        let dev_ptr: *mut AnyObject = ForeignType::as_ptr(&backend.device) as *mut AnyObject;
        let _: () = msg_send![desc, setCaptureObject: dev_ptr];
        // destination = 2 = MTLCaptureDestinationGPUTraceDocument
        let _: () = msg_send![desc, setDestination: 2usize];
        let nsstring_cls = AnyClass::get("NSString").unwrap();
        let path_ns: *mut AnyObject = msg_send![nsstring_cls,
            stringWithUTF8String: std::ffi::CString::new(path).unwrap().as_ptr()];
        let url_cls = AnyClass::get("NSURL").unwrap();
        let url: *mut AnyObject = msg_send![url_cls, fileURLWithPath: path_ns];
        let _: () = msg_send![desc, setOutputURL: url];
        let mut err: *mut AnyObject = std::ptr::null_mut();
        let ok: bool = msg_send![mgr, startCaptureWithDescriptor: desc error: &mut err];
        if !ok {
            if !err.is_null() {
                let reason: *mut AnyObject = msg_send![err, localizedDescription];
                let utf8: *const u8 = msg_send![reason, UTF8String];
                if !utf8.is_null() {
                    let s = std::ffi::CStr::from_ptr(utf8 as *const _).to_string_lossy();
                    eprintln!("[GPU CAPTURE] failed to start: {s}");
                }
            } else {
                eprintln!("[GPU CAPTURE] failed to start (no error)");
            }
        } else {
            eprintln!("[GPU CAPTURE] started → {path}");
        }
    }
}

/// Stop an active GPU trace capture.
pub fn gpu_capture_stop() {
    unsafe {
        let mgr_cls = AnyClass::get("MTLCaptureManager").expect("MTLCaptureManager");
        let mgr: *mut AnyObject = msg_send![mgr_cls, sharedCaptureManager];
        let _: () = msg_send![mgr, stopCapture];
        eprintln!("[GPU CAPTURE] stopped");
    }
}

/// Drain the buffer pool, releasing all cached Metal buffers.
/// Call between per-frame GPU dispatches in the video forward to
/// prevent cross-frame buffer reuse within the pool.
pub fn drain_pool() {
    BUF_POOL.with_borrow_mut(|pool| pool.clear());
    BUF_POOL_BYTES.with(|t| t.set(0));
}

thread_local! {
    /// `KLEARU_NO_BUF_POOL=1` disables buffer recycling entirely: every
    /// `release_buffer` drops its buffer and every `acquire_buffer` allocates
    /// fresh. Diagnostic only — it trades allocation churn for the guarantee
    /// that no buffer is ever handed out while a still-running kernel reads it.
    static NO_POOL: bool = std::env::var("KLEARU_NO_BUF_POOL").is_ok();
}

/// GPU allocation state: what this process has allocated on the device, and
/// what the device says it can hold. MPS silently returns NaN rather than
/// failing when the working set is overcommitted, so this is how you tell an
/// overcommit from a numerical bug.
pub fn gpu_memory_report(tag: &str) {
    let d = &get_metal().device;
    let alloc = d.current_allocated_size() as f64 / 1e9;
    let rec = d.recommended_max_working_set_size() as f64 / 1e9;
    // Cache sizes alongside the total: a cache that grows per frame is a
    // keying bug (an unstable cache key), and it looks identical to a plain
    // leak if you only watch the byte count.
    let graphs = CONV_GRAPH_CACHE.with_borrow(|c| c.len());
    let wcache = MPSGRAPH_WEIGHT_F16_CACHE.with_borrow(|c| c.len());
    let pool = BUF_POOL.with_borrow(|p| p.values().map(|v| v.len()).sum::<usize>());
    let peak = PEAK_ALLOCATED.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
    println!(
        "[gpu] {tag}: allocated {alloc:.2} GB (peak {peak:.2}) / max {rec:.2} GB           conv_graphs={graphs} weight_cache={wcache} pooled_bufs={pool}"
    );
}

/// Blit-zero `bytes` of `buf` on the current command buffer.
fn zero_buffer(buf: &Buffer, bytes: usize) {
    with_cmd(|cmd| {
        let blit = cmd.new_blit_command_encoder();
        blit.fill_buffer(buf, metal::NSRange::new(0, bytes as u64), 0);
        blit.end_encoding();
    });
}

const BUF_POOL_MAX_PER_BUCKET: usize = 8;
const BUF_POOL_MAX_BYTES: usize = 1536 << 20; // 1.5 GiB cap across cached scratch buckets

/// Return a buffer to the pool for reuse.
///
/// Tags the buffer with the currently open batch (`CURRENT_CMD`) if one is
/// active, otherwise `LAST_CMD`. Tagging with `CURRENT_CMD` prevents a buffer
/// released mid-batch from being recycled before that batch is committed and
/// completed on the GPU. Uses `try_with` so dropping a `GpuTensor` during
/// thread teardown never panics.
fn release_buffer(buf: Buffer) {
    let no_pool = NO_POOL.try_with(|v| *v).unwrap_or(true);
    if no_pool {
        return;
    }
    let bytes = buf.length() as usize;
    if bytes == 0 || bytes > (512 << 20) {
        return;
    }
    let cmd = CURRENT_CMD
        .try_with(|c| c.borrow().clone())
        .ok()
        .flatten()
        .or_else(|| LAST_CMD.try_with(|c| c.borrow().clone()).ok().flatten());
    let _ = BUF_POOL.try_with(|pool_cell| {
        let mut pool = pool_cell.borrow_mut();
        // Evict completed buffers if the pool would exceed its byte cap.
        let cur_bytes = BUF_POOL_BYTES.try_with(|t| t.get()).unwrap_or(0);
        if cur_bytes.saturating_add(bytes) > BUF_POOL_MAX_BYTES {
            let mut freed = 0usize;
            for (sz, list) in pool.iter_mut() {
                let before = list.len();
                list.retain(|(c, _)| !cmd_done(c));
                freed += (before - list.len()) * (*sz);
            }
            let _ = BUF_POOL_BYTES.try_with(|t| t.set(t.get().saturating_sub(freed)));
        }
        let cur_bytes = BUF_POOL_BYTES.try_with(|t| t.get()).unwrap_or(0);
        if cur_bytes.saturating_add(bytes) > BUF_POOL_MAX_BYTES {
            return;
        }
        let bucket = pool.entry(bytes).or_default();
        if bucket.len() >= BUF_POOL_MAX_PER_BUCKET {
            // Drop an already-completed entry if present, otherwise drop incoming.
            if let Some(pos) = bucket.iter().position(|(c, _)| cmd_done(c)) {
                bucket.swap_remove(pos);
                bucket.push((cmd, buf));
            }
            return;
        }
        bucket.push((cmd, buf));
        let _ = BUF_POOL_BYTES.try_with(|t| t.set(t.get().saturating_add(bytes)));
    });
}

// ---------- f16 weight cache ----------------------------------------------
//
// Per-call f32→f16 conversion is bandwidth-bound (~2-5MB per side, ~1-3ms
// per call at M1 RAM bandwidth). For SDXL UNet that's ~100 big matmuls × 50
// CFG forwards × 2 sides × 1ms = ~10s of pure conversion work per inference.
//
// Most of those calls re-convert the SAME WEIGHTS — Linear/Conv weights
// don't change across timesteps. Cache the f16 buffer keyed by (ptr, len)
// + a content fingerprint so we re-convert only when the source changes
// (i.e., activations get cache misses, weights get hits).
//
// Activation buffers may collide with cached entries when memory is reused
// — the fingerprint catches that and we re-convert. Weights are stable.

struct CachedF16 { fingerprint: u64, buffer: Buffer }

// SAFETY: `metal::Buffer` is an Objective-C `id<MTLBuffer>` handle with atomic
// retain/release, and cached weight buffers are written once before insertion
// and treated as strictly read-only afterwards.
unsafe impl Send for CachedF16 {}
unsafe impl Sync for CachedF16 {}

/// Process-global bf16 weight cache. Shared across `tokio::spawn_blocking`
/// worker threads so desktop generations reuse uploaded UNet/VAE weights
/// without re-uploading ~5 GB or leaking GPU RAM on idle blocking threads.
static F16_CACHE: OnceLock<std::sync::RwLock<HashMap<(usize, usize), CachedF16>>> = OnceLock::new();
/// Process-global Winograd F(2x2, 3x3) transformed weight cache `[16, out_c, in_c]`.
static WINO_WEIGHT_CACHE: OnceLock<std::sync::RwLock<HashMap<(usize, usize), CachedF16>>> = OnceLock::new();

// SDXL UNet + VAE + ControlNet hold ~2,500+ weight tensors; 8192 gives plenty
// of headroom so steady-state weights never thrash.
const F16_CACHE_MAX: usize = 8192;
const WINO_WEIGHT_CACHE_MAX: usize = 2048;

#[inline]
fn f16_cache() -> &'static std::sync::RwLock<HashMap<(usize, usize), CachedF16>> {
    F16_CACHE.get_or_init(|| std::sync::RwLock::new(HashMap::with_capacity(2048)))
}

#[inline]
fn wino_weight_cache() -> &'static std::sync::RwLock<HashMap<(usize, usize), CachedF16>> {
    WINO_WEIGHT_CACHE.get_or_init(|| std::sync::RwLock::new(HashMap::with_capacity(256)))
}

#[inline]
fn fingerprint_f32(slice: &[f32]) -> u64 {
    if slice.is_empty() { return 0; }
    let n = slice.len();
    let take = n.min(8);
    let mut h: u64 = n as u64;
    // First few + last few elements — collision-resistant enough for f32 weights.
    for i in 0..take {
        h = h.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(slice[i].to_bits() as u64);
    }
    for i in 0..take {
        h = h.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(slice[n - 1 - i].to_bits() as u64);
    }
    h
}

/// Return a Metal buffer holding the bf16-converted contents of `slice`.
///
/// Fast path takes a shared read lock (zero contention across threads).
/// On miss, allocates a FRESH `MTLBuffer` directly from `device.new_buffer`
/// — NEVER from `BUF_POOL`, and NEVER calling `flush()` — so cold step 0
/// never breaks `begin_batch()` with ~1,700 synchronous GPU stalls.
fn convert_or_get_cached_f16(slice: &[f32]) -> Buffer {
    use half::bf16;
    use half::slice::HalfFloatSliceExt;
    use rayon::prelude::*;

    let key = (slice.as_ptr() as usize, slice.len());
    let fp = fingerprint_f32(slice);
    let cache_lock = f16_cache();

    // Fast path: read lock hit.
    {
        let cache = cache_lock.read().unwrap();
        if let Some(cached) = cache.get(&key) {
            if cached.fingerprint == fp {
                static DEBUG_WEIGHT_CACHE: OnceLock<bool> = OnceLock::new();
                if *DEBUG_WEIGHT_CACHE.get_or_init(|| std::env::var_os("KLEARU_DEBUG_WEIGHT_CACHE").is_some()) {
                    let n = slice.len();
                    let mut nan = 0_usize;
                    let mut inf = 0_usize;
                    unsafe {
                        let p: *const bf16 = cached.buffer.contents() as *const bf16;
                        for i in 0..n {
                            let v = (*p.add(i)).to_f32();
                            if v.is_nan() { nan += 1; }
                            else if v.is_infinite() { inf += 1; }
                        }
                    }
                    if nan > 0 || inf > 0 {
                        eprintln!("[weight-cache-corrupt] key=({:#x}, {n}), NaN={nan}, Inf={inf} \
                            — cached f16 weight has been overwritten between iterations.",
                            key.0);
                    }
                }
                return cached.buffer.clone();
            }
        }
    }

    // Miss path: allocate fresh MTLBuffer with ZERO flush() and convert outside the lock.
    let backend = get_metal();
    let alloc_bytes = (slice.len() * 2).max(16);
    let buf = backend.device.new_buffer(alloc_bytes as u64, metal::MTLResourceOptions::StorageModeShared);
    PEAK_ALLOCATED.fetch_max(backend.device.current_allocated_size(), std::sync::atomic::Ordering::Relaxed);
    unsafe {
        let dst: *mut bf16 = buf.contents() as *mut bf16;
        let dst_slice: &mut [bf16] = std::slice::from_raw_parts_mut(dst, slice.len());
        if slice.len() >= 262_144 {
            dst_slice
                .par_chunks_mut(65_536)
                .zip(slice.par_chunks(65_536))
                .for_each(|(d, s)| d.convert_from_f32_slice(s));
        } else {
            dst_slice.convert_from_f32_slice(slice);
        }
    }

    let mut cache = cache_lock.write().unwrap();
    if let Some(cached) = cache.get(&key) {
        if cached.fingerprint == fp {
            return cached.buffer.clone();
        }
        cache.remove(&key);
    }
    if cache.len() >= F16_CACHE_MAX {
        if let Some(evict_key) = cache.keys().next().copied() {
            cache.remove(&evict_key);
        }
    }
    cache.insert(key, CachedF16 { fingerprint: fp, buffer: buf.clone() });
    buf
}

/// Return a cached Winograd F(2x2, 3x3) transformed weight buffer `[16, out_c, in_c]`
/// in bf16 for a 3×3 convolution weight `[out_c, in_c, 3, 3]`.
/// Allocates fresh with zero `flush()`, safe inside `begin_batch()`.
pub fn winograd_weight_bf16_buffer(weight_f32: &[f32], out_c: usize, in_c: usize) -> Buffer {
    debug_assert_eq!(weight_f32.len(), out_c * in_c * 9);
    let key = (weight_f32.as_ptr() as usize, weight_f32.len());
    let fp = fingerprint_f32(weight_f32);
    let cache_lock = wino_weight_cache();

    {
        let cache = cache_lock.read().unwrap();
        if let Some(cached) = cache.get(&key) {
            if cached.fingerprint == fp {
                return cached.buffer.clone();
            }
        }
    }

    let transformed = crate::layers::conv2d::winograd_f2x2_transform_weights_bf16(
        weight_f32, out_c, in_c,
    );
    let buf = upload_bf16_slice_fresh(&transformed);

    let mut cache = cache_lock.write().unwrap();
    if let Some(cached) = cache.get(&key) {
        if cached.fingerprint == fp {
            return cached.buffer.clone();
        }
        cache.remove(&key);
    }
    if cache.len() >= WINO_WEIGHT_CACHE_MAX {
        if let Some(evict_key) = cache.keys().next().copied() {
            cache.remove(&evict_key);
        }
    }
    cache.insert(key, CachedF16 { fingerprint: fp, buffer: buf.clone() });
    buf
}

/// Upload a pre-converted `bf16` slice into a fresh `MTLBuffer` without calling
/// `flush()`. Safe inside `begin_batch()` and ideal for parallel CPU KV precompute.
pub fn upload_bf16_slice_fresh(data: &[half::bf16]) -> Buffer {
    let backend = get_metal();
    let bytes = (data.len() * 2).max(16);
    let buf = backend.device.new_buffer(bytes as u64, metal::MTLResourceOptions::StorageModeShared);
    PEAK_ALLOCATED.fetch_max(backend.device.current_allocated_size(), std::sync::atomic::Ordering::Relaxed);
    if !data.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                buf.contents() as *mut half::bf16,
                data.len(),
            );
        }
    }
    buf
}

// ---------- MPS sgemm ------------------------------------------------------

/// SGEMM via MPS. C[m,n] = A[m,k] · B[k,n], row-major, alpha=1, beta=0, no transpose.
///
/// Apple's MPSMatrixMultiplication is hand-tuned by Apple. Unified-memory
/// MTLBuffers allow CPU/GPU sharing without a PCIe transfer.
pub fn sgemm_metal(
    m: usize, n: usize, k: usize,
    a: &[f32], b: &[f32], c: &mut [f32],
) {
    let backend = get_metal();
    let bytes = std::mem::size_of::<f32>();

    let a_bytes = a.len() * bytes;
    let b_bytes = b.len() * bytes;
    let c_bytes = c.len() * bytes;
    let buf_a = acquire_mps_buffer(a_bytes);
    let buf_b = acquire_mps_buffer(b_bytes);
    let buf_c = acquire_mps_buffer(c_bytes);

    // Copy A and B to GPU buffers (Shared = same pages on M-series).
    // CRITICAL: flush before CPU write — pool may return a buffer still in
    // flight from a prior async-committed kernel; CPU-writing into it would
    // race with the GPU's read of the prior contents.
    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(a.as_ptr(), buf_a.contents() as *mut f32, a.len());
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf_b.contents() as *mut f32, b.len());
    }

    unsafe { dispatch_mps_matmul(backend, &buf_a, &buf_b, &buf_c, m, n, k,
                                 MPS_DATA_TYPE_FLOAT32, std::mem::size_of::<f32>()) };

    // Read result back. Flush async cmd queue first.
    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_c.contents() as *const f32, c.as_mut_ptr(), c.len());
    }

    release_buffer(buf_a);
    release_buffer(buf_b);
    release_buffer(buf_c);
}

/// SGEMM via MPS in fp16. C[m,n] = A[m,k] · B[k,n], inputs/output as f32.
///
/// Internally converts A, B from f32 → f16 into shared MTLBuffers, runs
/// MPSMatrixMultiplication with `MPSDataTypeFloat16`, converts the f16
/// result back to f32. M1 GPU does fp16 matmul at ~5 TFLOPS vs ~1 TFLOPS
/// AMX fp32 — for large matmuls this is a meaningful win even with
/// per-call conversion overhead. fp16 has ~3.5 decimal digits of mantissa
/// precision; SD/SDXL are robust to this in feature-path matmuls (the
/// quality loss is below sampling noise).
///
/// f16 dynamic range is ±65504, so very large activations could
/// overflow. SD's GroupNorm + activation pipeline keeps values bounded
/// in roughly ±10 range, so this is safe in practice.
/// fp16 MPS sgemm with C = A · Bᵀ. A is [m, k], B is [n, k] (logically [k, n]
/// after transpose). Same fp16 conversion + accuracy story as `sgemm_metal_f16`.
/// Used for `Linear::forward_batch` where weight is stored as `[out, in]`.
pub fn sgemm_metal_f16_a_btrans(
    m: usize, n: usize, k: usize,
    a: &[f32], b: &[f32], c: &mut [f32],
) {
    use half::bf16;
    use half::slice::HalfFloatSliceExt;
    let backend = get_metal();

    let c_bytes_f16 = c.len() * 2;
    // Both A and B go through the f16 cache. Weights (B is typical for
    // Linear) hit the cache; activations (A) typically miss and reconvert.
    let buf_a = convert_or_get_cached_f16(a);
    let buf_b = convert_or_get_cached_f16(b);
    let buf_c = acquire_buffer(c_bytes_f16);

    // Storage is f16; MPS doesn't support f16 sgemm so we cast to fp32.
    unsafe {
        dispatch_mps_matmul_bf16_via_f32(
            backend, &buf_a, &buf_b, &buf_c,
            m, n, k,
            /*transpose_left=*/false, /*transpose_right=*/true,
            /*b_rows=*/n, /*b_cols=*/k,
        )
    };

    flush();
    unsafe {
        let src_c: *const bf16 = buf_c.contents() as *const bf16;
        let slice_c: &[bf16] = std::slice::from_raw_parts(src_c, c.len());
        slice_c.convert_to_f32_slice(c);
    }

    // buf_a and buf_b are shared with the F16_CACHE — drop naturally so the
    // ObjC retain count goes back to 1 (cache only). Releasing into BUF_POOL
    // would let `acquire_buffer` hand the same MTLBuffer to another caller
    // who'd overwrite the cached fp16 data.
    drop(buf_a);
    drop(buf_b);
    release_buffer(buf_c);
}

pub fn sgemm_metal_f16(
    m: usize, n: usize, k: usize,
    a: &[f32], b: &[f32], c: &mut [f32],
) {
    use half::bf16;
    use half::slice::HalfFloatSliceExt;
    let backend = get_metal();

    let c_bytes_f16 = c.len() * 2;
    let buf_a = convert_or_get_cached_f16(a);
    let buf_b = convert_or_get_cached_f16(b);
    let buf_c = acquire_buffer(c_bytes_f16);

    unsafe { dispatch_mps_matmul_bf16_via_f32(backend, &buf_a, &buf_b, &buf_c,
                                               m, n, k, false, false, k, n) };

    // f16 → f32 (SIMD-vectorized). Flush async queue first.
    flush();
    unsafe {
        let src_c: *const bf16 = buf_c.contents() as *const bf16;
        let slice_c: &[bf16] = std::slice::from_raw_parts(src_c, c.len());
        slice_c.convert_to_f32_slice(c);
    }

    drop(buf_a);
    drop(buf_b);
    release_buffer(buf_c);
}

unsafe fn dispatch_mps_matmul(
    backend: &MetalBackend,
    a: &Buffer, b: &Buffer, c: &Buffer,
    m: usize, n: usize, k: usize,
    dtype: u32,
    bytes_per_elem: usize,
) {
    dispatch_mps_matmul_with_transpose(
        backend, a, b, c, m, n, k, dtype, bytes_per_elem,
        false, false, k, n,
    )
}

/// GPU f16 → f32 cast via the `cast_f16_to_f32` kernel. (`f16` in the
/// kernel name is historical; the source storage is f16.) Both buffers
/// are GPU-resident.
fn cast_half_to_f32_buf(src: &Buffer, dst: &Buffer, n_elements: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.cast_half_to_f32_pipe);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid  = MTLSize::new(n_elements as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}
fn cast_f32_to_half_buf(src: &Buffer, dst: &Buffer, n_elements: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.cast_f32_to_half_pipe);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid  = MTLSize::new(n_elements as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}
fn cast_bf16_to_f32_buf(src: &Buffer, dst: &Buffer, n_elements: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.cast_f16_to_f32_pipe);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid  = MTLSize::new(n_elements as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// GPU bf16 → IEEE half cast. Used by the MPS f16 sgemm path (faster
/// than the legacy f32 cast wrapper).
fn cast_bf16_to_half_buf(src: &Buffer, dst: &Buffer, n_elements: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.cast_bf16_to_half_pipe);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid  = MTLSize::new(n_elements as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// GPU IEEE half → bf16 cast.
fn cast_half_to_bf16_buf(src: &Buffer, dst: &Buffer, n_elements: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.cast_half_to_bf16_pipe);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid  = MTLSize::new(n_elements as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// GPU f32 → f16 cast.
fn cast_f32_to_bf16_buf(src: &Buffer, dst: &Buffer, n_elements: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.cast_f32_to_f16_pipe);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(dst), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid  = MTLSize::new(n_elements as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// MPS matmul wrapper: f16 inputs → fp32 staging → MPS f32 sgemm → f16
/// output. Used everywhere that storage is f16. MPSMatrixMultiplication
/// supports only fp16/fp32/int dtypes (not f16), so we cast through fp32.
/// Cost: 3 cast dispatches + 3 fp32 buffer allocations per sgemm + ~2× the
/// matmul throughput vs fp16. Required for correctness — fp16 overflows on
/// SDXL deep-stage activations and on SD VAE upper decoder activations.
unsafe fn dispatch_mps_matmul_bf16_via_f32(
    backend: &MetalBackend,
    a_bf16: &Buffer, b_bf16: &Buffer, c_bf16: &Buffer,
    m: usize, n: usize, k: usize,
    transpose_left: bool, transpose_right: bool,
    b_rows: usize, b_cols: usize,
) {
    // Two precision paths share storage (always bf16 between layers):
    //   * Fast f16 scratch — UNet matmul. MPS f16 sgemm, ~2× faster on
    //     Apple Silicon, half the memory. MPS accumulates in fp32 so
    //     transient sums don't overflow; output cast to f16 IS limited
    //     to ±65504 but UNet activation magnitudes stay well under.
    //   * Safe f32 scratch — VAE decoder & anywhere intermediate
    //     activations can exceed fp16 max (~23K in SDXL VAE, would
    //     overflow on the f16 output cast). Caller flips USE_F32_SGEMM.
    let use_f32 = USE_F32_SGEMM.with(|c| c.get());
    let half_io = SGEMM_HALF_IO.with(|c| c.get());
    let a_elems = m * k;
    let b_elems = b_rows * b_cols;
    let c_elems = m * n;

    // Convolution has few output channels (M), but potentially millions of
    // spatial positions (N). Row chunking cannot bound its im2col operand.
    if !transpose_left && !transpose_right
        && n > mps_column_tile_width(m, n, k, if use_f32 { 4 } else { 2 }, MPS_SCRATCH_LIMIT)
    {
        dispatch_mps_matmul_bf16_via_f32_with_offsets(
            backend, a_bf16, 0, b_bf16, 0, c_bf16, 0,
            m, n, k, false, false, b_rows, b_cols,
        );
        return;
    }

    // acquire_buffer zero-initializes recycled buffers, so c_f32/c_f16 are
    // safe inputs to MPS matmul's beta=0 path by construction.
    //
    // Explicitly zeroing C here as well was tried against the deterministic
    // large-sequence NaN and changed nothing (9360 tokens stayed 100%
    // non-finite), so a dirty C is not that bug.
    if use_f32 {
        let a_f32 = acquire_mps_buffer(a_elems * 4);
        let b_f32 = acquire_mps_buffer(b_elems * 4);
        let c_f32 = acquire_mps_buffer(c_elems * 4);
        mps_addr_report(&[("A", &a_f32), ("B", &b_f32), ("C", &c_f32), ("a_src", a_bf16), ("b_src", b_bf16), ("c_dst", c_bf16)]);
        // Large-K MPS matmuls corrupt rows unless the CPU waits around them;
        // `fence_mps` does when this thread asks for it (`set_mps_barrier`).
        fence_mps(
            || {
                // Storage may be bfloat16 or IEEE f16; composing half->bf16->f32
                // would round away the very mantissa bits half exists to keep.
                if half_io {
                    cast_half_to_f32_buf(a_bf16, &a_f32, a_elems);
                    cast_half_to_f32_buf(b_bf16, &b_f32, b_elems);
                } else {
                    cast_bf16_to_f32_buf(a_bf16, &a_f32, a_elems);
                    cast_bf16_to_f32_buf(b_bf16, &b_f32, b_elems);
                }
            },
            || dispatch_mps_matmul_with_transpose(
                backend, &a_f32, &b_f32, &c_f32,
                m, n, k, MPS_DATA_TYPE_FLOAT32, 4,
                transpose_left, transpose_right, b_rows, b_cols,
            ),
            || if half_io {
                cast_f32_to_half_buf(&c_f32, c_bf16, c_elems);
            } else {
                cast_f32_to_bf16_buf(&c_f32, c_bf16, c_elems);
            },
        );
        release_buffer(a_f32);
        release_buffer(b_f32);
        release_buffer(c_f32);
    } else {
        let a_f16 = acquire_mps_buffer(a_elems * 2);
        let b_f16 = acquire_mps_buffer(b_elems * 2);
        let c_f16 = acquire_mps_buffer(c_elems * 2);
        mps_addr_report(&[("A", &a_f16), ("B", &b_f16), ("C", &c_f16), ("a_src", a_bf16), ("b_src", b_bf16), ("c_dst", c_bf16)]);
        // Fenced as in the f32 branch above.
        fence_mps(
            || if half_io {
                // Already IEEE f16 — copy rather than convert.
                blit_copy_f16(a_bf16, 0, &a_f16, 0, a_elems);
                blit_copy_f16(b_bf16, 0, &b_f16, 0, b_elems);
            } else {
                cast_bf16_to_half_buf(a_bf16, &a_f16, a_elems);
                cast_bf16_to_half_buf(b_bf16, &b_f16, b_elems);
            },
            || dispatch_mps_matmul_with_transpose(
                backend, &a_f16, &b_f16, &c_f16,
                m, n, k, MPS_DATA_TYPE_FLOAT16, 2,
                transpose_left, transpose_right, b_rows, b_cols,
            ),
            || if half_io {
                blit_copy_f16(&c_f16, 0, c_bf16, 0, c_elems);
            } else {
                cast_half_to_bf16_buf(&c_f16, c_bf16, c_elems);
            },
        );
        release_buffer(a_f16);
        release_buffer(b_f16);
        release_buffer(c_f16);
    }
}

/// Same as above but with explicit byte offsets into each buffer. Used by
/// `sgemm_f16_buf_with_offsets` for the per-batch im2col→conv loop.
unsafe fn dispatch_mps_matmul_bf16_via_f32_with_offsets(
    backend: &MetalBackend,
    a_bf16: &Buffer, a_off_bytes_bf16: usize,
    b_bf16: &Buffer, b_off_bytes_bf16: usize,
    c_bf16: &Buffer, c_off_bytes_bf16: usize,
    m: usize, n: usize, k: usize,
    transpose_left: bool, transpose_right: bool,
    b_rows: usize, b_cols: usize,
) {
    dispatch_mps_matmul_bf16_tiled_with_offsets(
        backend, a_bf16, a_off_bytes_bf16, b_bf16, b_off_bytes_bf16,
        c_bf16, c_off_bytes_bf16, m, n, k, transpose_left, transpose_right,
        b_rows, b_cols, MPS_SCRATCH_LIMIT,
    );
}

// Keep wide convolution scratch well below 4 GiB, also limiting the cost of
// acquire_mps_buffer's address-boundary retries. Includes K padding in B.
const MPS_SCRATCH_LIMIT: usize = 256 << 20;

fn mps_column_tile_width(m: usize, n: usize, k: usize, bytes: usize, limit: usize) -> usize {
    let k_padded = k.div_ceil(32) * 32;
    n.min((limit / bytes / k_padded.max(m).max(1)).max(1))
}

fn copy_matrix_u16(
    src: &Buffer, src_off_bytes: usize, src_stride: usize,
    dst: &Buffer, dst_off_bytes: usize, dst_stride: usize,
    rows: usize, cols: usize,
) {
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.copy_matrix_u16_pipe);
        enc.set_buffer(0, Some(src), src_off_bytes as u64);
        enc.set_buffer(1, Some(dst), dst_off_bytes as u64);
        for (i, value) in [src_stride, dst_stride, cols].iter().enumerate() {
            let value = *value as u32;
            enc.set_bytes(2 + i as u64, 4, &value as *const _ as *const _);
        }
        enc.dispatch_threads(metal::MTLSize::new((rows * cols) as u64, 1, 1),
                             metal::MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

unsafe fn dispatch_mps_matmul_bf16_tiled_with_offsets(
    backend: &MetalBackend,
    a_bf16: &Buffer, a_off_bytes_bf16: usize,
    b_bf16: &Buffer, b_off_bytes_bf16: usize,
    c_bf16: &Buffer, c_off_bytes_bf16: usize,
    m: usize, n: usize, k: usize,
    transpose_left: bool, transpose_right: bool,
    b_rows: usize, b_cols: usize,
    scratch_limit: usize,
) {
    let bytes = if USE_F32_SGEMM.with(|c| c.get()) { 4 } else { 2 };
    let cols = mps_column_tile_width(m, n, k, bytes, scratch_limit);
    if !transpose_left && !transpose_right && cols < n {
        // B[k,n] and C[m,n] are strided along N. Pack one column tile,
        // compute it with the existing precision/padding path, then scatter it
        // into C. Byte offsets preserve per-batch views of the original buffers.
        for start in (0..n).step_by(cols) {
            let width = cols.min(n - start);
            let b_tile = acquire_buffer(k * width * 2);
            let c_tile = acquire_buffer(m * width * 2);
            copy_matrix_u16(b_bf16, b_off_bytes_bf16 + start * 2, n,
                            &b_tile, 0, width, k, width);
            dispatch_mps_matmul_bf16_untiled_with_offsets(
                backend, a_bf16, a_off_bytes_bf16, &b_tile, 0, &c_tile, 0,
                m, width, k, false, false, k, width,
            );
            copy_matrix_u16(&c_tile, 0, width,
                            c_bf16, c_off_bytes_bf16 + start * 2, n, m, width);
            release_buffer(b_tile);
            release_buffer(c_tile);
            // Bound live scratch and allow the next tile to reuse it instead
            // of queuing an entire multi-GiB convolution's worth of staging.
            flush();
        }
        return;
    }
    dispatch_mps_matmul_bf16_untiled_with_offsets(
        backend, a_bf16, a_off_bytes_bf16, b_bf16, b_off_bytes_bf16,
        c_bf16, c_off_bytes_bf16, m, n, k, transpose_left, transpose_right,
        b_rows, b_cols,
    );
}

unsafe fn dispatch_mps_matmul_bf16_untiled_with_offsets(
    backend: &MetalBackend,
    a_bf16: &Buffer, a_off_bytes_bf16: usize,
    b_bf16: &Buffer, b_off_bytes_bf16: usize,
    c_bf16: &Buffer, c_off_bytes_bf16: usize,
    m: usize, n: usize, k: usize,
    transpose_left: bool, transpose_right: bool,
    b_rows: usize, b_cols: usize,
) {
    use metal::MTLSize;
    let use_f32 = USE_F32_SGEMM.with(|c| c.get());
    // Storage may be bfloat16 or IEEE f16. This variant previously assumed
    // bfloat unconditionally, so when the chunked path (m > MPS_MAX_ROWS) took
    // over for a half-storage model it reinterpreted half bits as bfloat — a
    // DiT that was correct at 192 tokens produced noise at 11440.
    let half_io = SGEMM_HALF_IO.with(|c| c.get());
    let a_elems = m * k;
    let b_elems = b_rows * b_cols;
    let c_elems = m * n;
    let bytes = if use_f32 { 4 } else { 2 };

    // K-alignment workaround: MPSMatrixMultiplication produces NaN in
    // trailing output rows when K is small and not aligned to the
    // simdgroup width (32). Specifically observed: m=128, n=1M, k=27
    // → output rows 24..27 are NaN (4M elements). The trailing 5 K
    // lanes within a 32-wide simdgroup reduce apparently aren't
    // initialised, contaminating the dot-product sum.
    //
    // Workaround: pad K to a multiple of K_ALIGN with zeros. Zero
    // contributes nothing to the dot product (`0 * a_ki = 0`), so the
    // mathematical result is unchanged. We allocate larger A and B
    // buffers, zero them, then copy the original data into the leading K
    // positions. Fresh allocations, unlike recycled buffers, are not zeroed.
    //
    // Only activates when transpose flags are false (the conv2d /
    // im2col path); the linear/attention paths use larger K (≥128)
    // which are already aligned and unaffected.
    const K_ALIGN: usize = 32;
    let needs_pad = k % K_ALIGN != 0 && !transpose_left && !transpose_right;
    let k_padded = if needs_pad {
        k.div_ceil(K_ALIGN) * K_ALIGN
    } else { k };
    let a_alloc_elems = m * k_padded;
    let b_alloc_elems = if needs_pad { k_padded * b_cols } else { b_elems };

    // Recycled buffers are zeroed by acquire_buffer. Explicitly zero padded
    // inputs as well so their unused K lanes are defined on fresh allocations.
    let a_buf = acquire_mps_buffer(a_alloc_elems * bytes);
    let b_buf = acquire_mps_buffer(b_alloc_elems * bytes);
    let c_buf = acquire_mps_buffer(c_elems * bytes);
    if needs_pad {
        zero_buffer(&a_buf, a_alloc_elems * bytes);
        zero_buffer(&b_buf, b_alloc_elems * bytes);
    }
    mps_addr_report(&[("A", &a_buf), ("B", &b_buf), ("C", &c_buf), ("a_src", a_bf16), ("b_src", b_bf16), ("c_dst", c_bf16)]);

    let dispatch_cast = |pipe: &ComputePipelineState, src: &Buffer, src_off: usize,
                         dst: &Buffer, dst_off: usize, n_elem: usize| {
        with_cmd(|cmd| {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(src), src_off as u64);
            enc.set_buffer(1, Some(dst), dst_off as u64);
            let group = MTLSize::new(256, 1, 1);
            let grid  = MTLSize::new(n_elem as u64, 1, 1);
            enc.dispatch_threads(grid, group);
            enc.end_encoding();
        });
    };

    // Cast inputs into the (possibly padded) buffers. Layouts for the
    // non-transposed path:
    //   A is [m, k_padded] row-major. Original A is [m, k]; the trailing
    //     (k_padded - k) columns per row are zero from pool init. To get
    //     this layout we need a row-by-row cast (each row's data lives at
    //     a different stride in the destination).
    //   B is [k_padded, b_cols] row-major. Original B is [k, b_cols] which
    //     is contiguous from position 0. Padded rows (k..k_padded) at
    //     positions [k * b_cols, k_padded * b_cols) stay zero.
    let cast_a_padded = |pipe: &ComputePipelineState| {
        if !needs_pad {
            dispatch_cast(pipe, a_bf16, a_off_bytes_bf16, &a_buf, 0, a_elems);
        } else {
            // Per-row cast — m small dispatches. For the conv2d use case
            // m ∈ {128, 256, 512}, well within reasonable dispatch overhead.
            for mi in 0..m {
                let src_off = a_off_bytes_bf16 + mi * k * 2;
                let dst_off = mi * k_padded * bytes;
                dispatch_cast(pipe, a_bf16, src_off, &a_buf, dst_off, k);
            }
        }
    };
    let cast_b_padded = |pipe: &ComputePipelineState| {
        // Single contiguous cast either way; padded rows at the end stay zero.
        dispatch_cast(pipe, b_bf16, b_off_bytes_bf16, &b_buf, 0, b_elems);
    };

    if use_f32 {
        let to_f32 = if half_io {
            &backend.cast_half_to_f32_pipe
        } else {
            &backend.cast_f16_to_f32_pipe
        };
        fence_mps(
            || {
                cast_a_padded(to_f32);
                cast_b_padded(to_f32);
            },
            || dispatch_mps_matmul_with_offsets(
                backend, &a_buf, 0, &b_buf, 0, &c_buf, 0,
                m, n, k_padded, MPS_DATA_TYPE_FLOAT32, 4,
                transpose_left, transpose_right,
                if needs_pad { k_padded } else { b_rows }, b_cols,
            ),
            || {
                // Diagnostic: snapshot f32 inputs / output of MPS matmul. If c_buf
                // already has NaN here, MPS itself is producing it (independent of
                // the f32→f16 cast or bias-add downstream).
                static DEBUG_MPS_MATMUL: OnceLock<bool> = OnceLock::new();
                if *DEBUG_MPS_MATMUL.get_or_init(|| std::env::var_os("KLEARU_DEBUG_MPS_MATMUL").is_some()) {
                    flush();
                    // Window-scan a buffer at start / mid / end so we can localise
                    // NaN to a specific row range (each row = `n` elements, so each
                    // 1M-element window covers 1M/n rows when c is row-major [m, n]).
                    let win = 1 << 20; // 1M elements per window.
                    let scan_full = |label: &str, buf: &Buffer, total: usize| {
                        let n_total_nan = {
                            // Full scan (slow but definitive).
                            let mut out = vec![0.0_f32; total];
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    buf.contents() as *const f32, out.as_mut_ptr(), total);
                            }
                            let mut nan = 0_usize; let mut inf = 0_usize;
                            let mut mn = f32::INFINITY; let mut mx = f32::NEG_INFINITY;
                            let mut sa = 0.0_f64;
                            let mut first_nan_idx: Option<usize> = None;
                            for (i, &x) in out.iter().enumerate() {
                                if x.is_nan() {
                                    nan += 1;
                                    if first_nan_idx.is_none() { first_nan_idx = Some(i); }
                                } else if x.is_infinite() { inf += 1; }
                                else { mn = mn.min(x); mx = mx.max(x); sa += x.abs() as f64; }
                            }
                            eprintln!("[mps-matmul] {label:<24} m={m} n={n} k={k} total={total} \
                                NaN={nan} Inf={inf} min={mn:.3} max={mx:.3} mean_abs={:.5} \
                                first_nan_idx={first_nan_idx:?} (row={:?})",
                                sa / total as f64,
                                first_nan_idx.map(|i| i / n));
                            nan
                        };
                        let _ = win;
                        n_total_nan
                    };
                    // a_f32 is small, scan in full.
                    scan_full("a_f32 (post-cast)", &a_buf, a_elems);
                    // b_f32 and c_f32 can be huge — full scan is slow but accurate.
                    // Set KLEARU_MPS_MATMUL_QUICK=1 to limit to 1M-element windows.
                    let quick = std::env::var_os("KLEARU_MPS_MATMUL_QUICK").is_some();
                    if quick {
                        let mut out = vec![0.0_f32; c_elems.min(win)];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                c_buf.contents() as *const f32, out.as_mut_ptr(),
                                out.len());
                        }
                        let nan = out.iter().filter(|x| x.is_nan()).count();
                        eprintln!("[mps-matmul] c_f32 first 1M  m={m} n={n} k={k} NaN={nan}");
                        // End window: last 1M elements.
                        let tail_off = c_elems.saturating_sub(win);
                        let tail_len = c_elems - tail_off;
                        let mut tail = vec![0.0_f32; tail_len];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (c_buf.contents() as *const f32).add(tail_off),
                                tail.as_mut_ptr(), tail_len);
                        }
                        let nan_tail = tail.iter().filter(|x| x.is_nan()).count();
                        eprintln!("[mps-matmul] c_f32 last 1M   m={m} n={n} k={k} NaN={nan_tail} \
                            (tail starts at row {})", tail_off / n);
                    } else {
                        scan_full("c_f32 (post-matmul)", &c_buf, c_elems);
                    }
                }
                let from_f32 = if half_io {
                    &backend.cast_f32_to_half_pipe
                } else {
                    &backend.cast_f32_to_f16_pipe
                };
                dispatch_cast(from_f32, &c_buf, 0, c_bf16, c_off_bytes_bf16, c_elems);
            },
        );
    } else {
        // half storage is already IEEE f16, so the cast is a straight copy.
        let to_half = if half_io {
            &backend.copy_f16_pipe
        } else {
            &backend.cast_bf16_to_half_pipe
        };
        fence_mps(
            || {
                cast_a_padded(to_half);
                cast_b_padded(to_half);
            },
            || dispatch_mps_matmul_with_offsets(
                backend, &a_buf, 0, &b_buf, 0, &c_buf, 0,
                m, n, k_padded, MPS_DATA_TYPE_FLOAT16, 2,
                transpose_left, transpose_right,
                if needs_pad { k_padded } else { b_rows }, b_cols,
            ),
            || {
                let from_half = if half_io {
                    &backend.copy_f16_pipe
                } else {
                    &backend.cast_half_to_bf16_pipe
                };
                dispatch_cast(from_half, &c_buf, 0, c_bf16, c_off_bytes_bf16, c_elems);
            },
        );
    }

    release_buffer(a_buf);
    release_buffer(b_buf);
    release_buffer(c_buf);
}

/// MPS matmul with explicit byte offsets into each buffer. Used for batched
/// conv where per-batch slices live at non-zero offsets within larger buffers.
unsafe fn dispatch_mps_matmul_with_offsets(
    backend: &MetalBackend,
    a: &Buffer, a_off: usize,
    b: &Buffer, b_off: usize,
    c: &Buffer, c_off: usize,
    m: usize, n: usize, k: usize,
    dtype: u32,
    bytes_per_elem: usize,
    transpose_left: bool,
    transpose_right: bool,
    b_rows: usize,
    b_cols: usize,
) {
    objc2::rc::autoreleasepool(|_| {
    let row_bytes = bytes_per_elem;
    let descriptor_cls = AnyClass::get("MPSMatrixDescriptor")
        .expect("MPSMatrixDescriptor not registered — link MetalPerformanceShaders.framework");
    let matrix_cls = AnyClass::get("MPSMatrix").expect("MPSMatrix not registered");
    let mul_cls = AnyClass::get("MPSMatrixMultiplication")
        .expect("MPSMatrixMultiplication not registered");

    let a_desc: *mut AnyObject = msg_send![descriptor_cls,
        matrixDescriptorWithRows: m as usize
        columns: k as usize
        rowBytes: (k * row_bytes) as usize
        dataType: dtype];
    let b_desc: *mut AnyObject = msg_send![descriptor_cls,
        matrixDescriptorWithRows: b_rows as usize
        columns: b_cols as usize
        rowBytes: (b_cols * row_bytes) as usize
        dataType: dtype];
    let c_desc: *mut AnyObject = msg_send![descriptor_cls,
        matrixDescriptorWithRows: m as usize
        columns: n as usize
        rowBytes: (n * row_bytes) as usize
        dataType: dtype];

    use metal::foreign_types::ForeignType;
    let a_buf_ptr: *mut AnyObject = ForeignType::as_ptr(a) as *mut AnyObject;
    let b_buf_ptr: *mut AnyObject = ForeignType::as_ptr(b) as *mut AnyObject;
    let c_buf_ptr: *mut AnyObject = ForeignType::as_ptr(c) as *mut AnyObject;

    let a_mat: *mut AnyObject = msg_send![matrix_cls, alloc];
    let a_mat: *mut AnyObject = msg_send![a_mat,
        initWithBuffer: a_buf_ptr offset: a_off as usize descriptor: a_desc];
    let b_mat: *mut AnyObject = msg_send![matrix_cls, alloc];
    let b_mat: *mut AnyObject = msg_send![b_mat,
        initWithBuffer: b_buf_ptr offset: b_off as usize descriptor: b_desc];
    let c_mat: *mut AnyObject = msg_send![matrix_cls, alloc];
    let c_mat: *mut AnyObject = msg_send![c_mat,
        initWithBuffer: c_buf_ptr offset: c_off as usize descriptor: c_desc];

    let device_ptr: *mut AnyObject = ForeignType::as_ptr(&backend.device) as *mut AnyObject;
    let mul: *mut AnyObject = msg_send![mul_cls, alloc];
    let mul: *mut AnyObject = msg_send![mul,
        initWithDevice: device_ptr
        transposeLeft: transpose_left
        transposeRight: transpose_right
        resultRows: m as usize
        resultColumns: n as usize
        interiorColumns: k as usize
        alpha: 1.0_f64
        beta: 0.0_f64
    ];

    with_cmd(|cmd| {
        use metal::foreign_types::ForeignTypeRef;
        let cmd_ptr: *mut AnyObject = ForeignTypeRef::as_ptr(&*cmd) as *mut AnyObject;
        let _: () = msg_send![mul,
            encodeToCommandBuffer: cmd_ptr
            leftMatrix: a_mat
            rightMatrix: b_mat
            resultMatrix: c_mat
        ];
    });

    let _: () = msg_send![mul, release];
    let _: () = msg_send![c_mat, release];
    let _: () = msg_send![b_mat, release];
    let _: () = msg_send![a_mat, release];
    });
}

/// Generalised MPS matmul with transpose flags. `b_rows`/`b_cols` describe
/// the *physical* layout of `b` in memory; MPS applies the transpose when
/// reading. For `transpose_right=true`, `b` is physically [n, k] and is
/// treated as logical [k, n] post-transpose.
unsafe fn dispatch_mps_matmul_with_transpose(
    backend: &MetalBackend,
    a: &Buffer, b: &Buffer, c: &Buffer,
    m: usize, n: usize, k: usize,
    dtype: u32,
    bytes_per_elem: usize,
    transpose_left: bool,
    transpose_right: bool,
    b_rows: usize,
    b_cols: usize,
) {
    objc2::rc::autoreleasepool(|_| {
    let row_bytes = bytes_per_elem;

    // Class lookups. `MPSMatrixDescriptor`, `MPSMatrix`, `MPSMatrixMultiplication`
    // are loaded at runtime from MetalPerformanceShaders.framework.
    let descriptor_cls = AnyClass::get("MPSMatrixDescriptor")
        .expect("MPSMatrixDescriptor not registered — link MetalPerformanceShaders.framework");
    let matrix_cls = AnyClass::get("MPSMatrix")
        .expect("MPSMatrix not registered");
    let mul_cls = AnyClass::get("MPSMatrixMultiplication")
        .expect("MPSMatrixMultiplication not registered");

    // --- Descriptors ---
    let a_desc: *mut AnyObject = msg_send![descriptor_cls,
        matrixDescriptorWithRows: m as usize
        columns: k as usize
        rowBytes: (k * row_bytes) as usize
        dataType: dtype
    ];
    let b_desc: *mut AnyObject = msg_send![descriptor_cls,
        matrixDescriptorWithRows: b_rows as usize
        columns: b_cols as usize
        rowBytes: (b_cols * row_bytes) as usize
        dataType: dtype
    ];
    let c_desc: *mut AnyObject = msg_send![descriptor_cls,
        matrixDescriptorWithRows: m as usize
        columns: n as usize
        rowBytes: (n * row_bytes) as usize
        dataType: dtype
    ];

    // --- Wrap MTLBuffers into MPSMatrices ---
    use metal::foreign_types::ForeignType;
    let a_buf_ptr: *mut AnyObject = ForeignType::as_ptr(a) as *mut AnyObject;
    let b_buf_ptr: *mut AnyObject = ForeignType::as_ptr(b) as *mut AnyObject;
    let c_buf_ptr: *mut AnyObject = ForeignType::as_ptr(c) as *mut AnyObject;

    let a_mat: *mut AnyObject = msg_send![matrix_cls, alloc];
    let a_mat: *mut AnyObject = msg_send![a_mat, initWithBuffer: a_buf_ptr descriptor: a_desc];
    let b_mat: *mut AnyObject = msg_send![matrix_cls, alloc];
    let b_mat: *mut AnyObject = msg_send![b_mat, initWithBuffer: b_buf_ptr descriptor: b_desc];
    let c_mat: *mut AnyObject = msg_send![matrix_cls, alloc];
    let c_mat: *mut AnyObject = msg_send![c_mat, initWithBuffer: c_buf_ptr descriptor: c_desc];

    // --- Multiplication operation ---
    let device_ptr: *mut AnyObject = ForeignType::as_ptr(&backend.device) as *mut AnyObject;
    let mul: *mut AnyObject = msg_send![mul_cls, alloc];
    let mul: *mut AnyObject = msg_send![mul,
        initWithDevice: device_ptr
        transposeLeft: transpose_left
        transposeRight: transpose_right
        resultRows: m as usize
        resultColumns: n as usize
        interiorColumns: k as usize
        alpha: 1.0_f64
        beta: 0.0_f64
    ];

    with_cmd(|cmd| {
        use metal::foreign_types::ForeignTypeRef;
        let cmd_ptr: *mut AnyObject = ForeignTypeRef::as_ptr(&*cmd) as *mut AnyObject;
        let _: () = msg_send![mul,
            encodeToCommandBuffer: cmd_ptr
            leftMatrix: a_mat
            rightMatrix: b_mat
            resultMatrix: c_mat
        ];
    });

    // Release the four objc objects we alloc/init'd. (Descriptors are autoreleased.)
    let _: () = msg_send![mul, release];
    let _: () = msg_send![c_mat, release];
    let _: () = msg_send![b_mat, release];
    let _: () = msg_send![a_mat, release];
    });
}

// ---------- Element-wise activations ---------------------------------------

fn dispatch_elementwise(pipe: &ComputePipelineState, x: &mut [f32]) {
    use metal::MTLSize;
    let backend = get_metal();
    let bytes = x.len() * std::mem::size_of::<f32>();
    let buf = acquire_buffer(bytes);
    flush();  // pool may return in-flight buffer; flush before CPU write
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), buf.contents() as *mut f32, x.len());
    }
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&buf), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(x.len() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents() as *const f32, x.as_mut_ptr(), x.len());
    }
    release_buffer(buf);
}

pub fn silu_metal(x: &mut [f32]) {
    dispatch_elementwise(&get_metal().silu_pipe, x);
}
pub fn quick_gelu_metal(x: &mut [f32]) {
    dispatch_elementwise(&get_metal().quick_gelu_pipe, x);
}
pub fn gelu_metal(x: &mut [f32]) {
    dispatch_elementwise(&get_metal().gelu_pipe, x);
}

// ---------- GroupNorm ------------------------------------------------------

/// In-place GroupNorm on GPU. `x` has layout [N, C, H, W] flat.
pub fn groupnorm_metal(
    x: &mut [f32],
    gamma: &[f32], beta: &[f32],
    n: usize, c: usize, h: usize, w: usize,
    num_groups: usize, eps: f32,
) {
    use metal::MTLSize;
    let backend = get_metal();
    let cg = c / num_groups;
    let hw = h * w;
    let group_size = cg * hw;

    let bytes_x = x.len() * std::mem::size_of::<f32>();
    let bytes_g = gamma.len() * std::mem::size_of::<f32>();
    let buf_x = acquire_buffer(bytes_x);
    let buf_g = acquire_buffer(bytes_g);
    let buf_b = acquire_buffer(bytes_g);
    flush();  // pool may return in-flight buffer; flush before CPU write
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), buf_x.contents() as *mut f32, x.len());
        std::ptr::copy_nonoverlapping(gamma.as_ptr(), buf_g.contents() as *mut f32, gamma.len());
        std::ptr::copy_nonoverlapping(beta.as_ptr(), buf_b.contents() as *mut f32, beta.len());
    }

    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.groupnorm_pipe);
        enc.set_buffer(0, Some(&buf_x), 0);
        enc.set_buffer(1, Some(&buf_g), 0);
        enc.set_buffer(2, Some(&buf_b), 0);
        let group_size_u = group_size as u32;
        let cg_u = cg as u32;
        let hw_u = hw as u32;
        let ng_u = num_groups as u32;
        enc.set_bytes(3, 4, &group_size_u as *const _ as *const _);
        enc.set_bytes(4, 4, &cg_u as *const _ as *const _);
        enc.set_bytes(5, 4, &hw_u as *const _ as *const _);
        enc.set_bytes(6, 4, &ng_u as *const _ as *const _);
        enc.set_bytes(7, 4, &eps as *const _ as *const _);

        let tpg = 256u64;
        let scratch_bytes = (tpg as usize * 2 * std::mem::size_of::<f32>()) as u64;
        enc.set_threadgroup_memory_length(0, scratch_bytes);

        let groups = (n * num_groups) as u64;
        let group_dim = MTLSize::new(tpg, 1, 1);
        let grid_dim = MTLSize::new(groups, 1, 1);
        enc.dispatch_thread_groups(grid_dim, group_dim);
        enc.end_encoding();
    });

    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_x.contents() as *const f32, x.as_mut_ptr(), x.len());
    }
    release_buffer(buf_x);
    release_buffer(buf_g);
    release_buffer(buf_b);
}

// ---------- LayerNorm ------------------------------------------------------

/// In-place LayerNorm. `x.len()` must be a multiple of `dim`; each chunk
/// of `dim` floats is normalised independently.
pub fn layer_norm_metal(x: &mut [f32], gamma: &[f32], beta: &[f32], dim: usize, eps: f32) {
    use metal::MTLSize;
    let backend = get_metal();
    let n_rows = x.len() / dim;

    let bytes_x = x.len() * std::mem::size_of::<f32>();
    let bytes_g = gamma.len() * std::mem::size_of::<f32>();
    let buf_x = acquire_buffer(bytes_x);
    let buf_g = acquire_buffer(bytes_g);
    let buf_b = acquire_buffer(bytes_g);
    flush();  // pool may return in-flight buffer; flush before CPU write
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), buf_x.contents() as *mut f32, x.len());
        std::ptr::copy_nonoverlapping(gamma.as_ptr(), buf_g.contents() as *mut f32, gamma.len());
        std::ptr::copy_nonoverlapping(beta.as_ptr(), buf_b.contents() as *mut f32, beta.len());
    }

    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.layernorm_pipe);
        enc.set_buffer(0, Some(&buf_x), 0);
        enc.set_buffer(1, Some(&buf_g), 0);
        enc.set_buffer(2, Some(&buf_b), 0);
        let dim_u = dim as u32;
        enc.set_bytes(3, 4, &dim_u as *const _ as *const _);
        enc.set_bytes(4, 4, &eps as *const _ as *const _);
        let tpg = 256u64;
        enc.set_threadgroup_memory_length(0, (tpg as usize * 2 * 4) as u64);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });

    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_x.contents() as *const f32, x.as_mut_ptr(), x.len());
    }
    release_buffer(buf_x);
    release_buffer(buf_g);
    release_buffer(buf_b);
}

// ---------- Softmax --------------------------------------------------------

/// In-place row-wise softmax. `x.len()` must be `n_rows * width`. Each row
/// is treated as a separate softmax. With `causal=true`, position i in the
/// row is masked to -inf when i > row_index.
pub fn softmax_metal(x: &mut [f32], width: usize, causal: bool) {
    use metal::MTLSize;
    let backend = get_metal();
    let n_rows = x.len() / width;

    let bytes_x = x.len() * std::mem::size_of::<f32>();
    let buf_x = acquire_buffer(bytes_x);
    flush();  // pool may return in-flight buffer; flush before CPU write
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), buf_x.contents() as *mut f32, x.len());
    }

    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.softmax_pipe);
        enc.set_buffer(0, Some(&buf_x), 0);
        let width_u = width as u32;
        let causal_u: u32 = if causal { 1 } else { 0 };
        enc.set_bytes(1, 4, &width_u as *const _ as *const _);
        enc.set_bytes(2, 4, &causal_u as *const _ as *const _);
        let tpg = 256u64;
        enc.set_threadgroup_memory_length(0, (tpg as usize * 4) as u64);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });

    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_x.contents() as *const f32, x.as_mut_ptr(), x.len());
    }
    release_buffer(buf_x);
}

// ---------- Elementwise add ------------------------------------------------

/// In-place a[i] += b[i]. Slices must have equal length.
pub fn eadd_metal(a: &mut [f32], b: &[f32]) {
    use metal::MTLSize;
    let backend = get_metal();
    debug_assert_eq!(a.len(), b.len());

    let bytes = a.len() * std::mem::size_of::<f32>();
    let buf_a = acquire_buffer(bytes);
    let buf_b = acquire_buffer(bytes);
    flush();  // pool may return in-flight buffer; flush before CPU write
    unsafe {
        std::ptr::copy_nonoverlapping(a.as_ptr(), buf_a.contents() as *mut f32, a.len());
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf_b.contents() as *mut f32, b.len());
    }
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.eadd_pipe);
        enc.set_buffer(0, Some(&buf_a), 0);
        enc.set_buffer(1, Some(&buf_b), 0);
        enc.dispatch_threads(MTLSize::new(a.len() as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_a.contents() as *const f32, a.as_mut_ptr(), a.len());
    }
    release_buffer(buf_a);
    release_buffer(buf_b);
}

// ---------- Flash attention -----------------------------------------------

/// Fused attention: O = softmax(Q · Kᵀ · scale) · V via online softmax,
/// no score-matrix materialisation.
///
/// Inputs are head-contiguous: Q, K, V have shape `[N, H, L, D]` flat
/// (i.e. `q[n, h, l, d]` is at offset `((n*H + h)*L + l)*D + d`). Output
/// `o` has the same `[N, H, L_q, D]` layout.
///
/// One threadgroup per output row; threadgroup size is `next_pow2(D)`. For
/// SDXL the attention head_dim is 64 (already a power of two); SD 1.5 uses
/// 40 which rounds up to 64 (24 padding threads contribute zero). The
/// kernel works for any D ≥ 1.
pub fn flash_attention_metal(
    q: &[f32], k: &[f32], v: &[f32], o: &mut [f32],
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) {
    use metal::MTLSize;
    debug_assert_eq!(q.len(), n * h * l_q * d);
    debug_assert_eq!(k.len(), n * h * l_kv * d);
    debug_assert_eq!(v.len(), n * h * l_kv * d);
    debug_assert_eq!(o.len(), n * h * l_q * d);

    let backend = get_metal();
    let tpg = (d as u64).next_power_of_two().max(1);

    let bytes_q = q.len() * 4;
    let bytes_k = k.len() * 4;
    let bytes_v = v.len() * 4;
    let bytes_o = o.len() * 4;
    let buf_q = acquire_buffer(bytes_q);
    let buf_k = acquire_buffer(bytes_k);
    let buf_v = acquire_buffer(bytes_v);
    let buf_o = acquire_buffer(bytes_o);
    flush();  // pool may return in-flight buffer; flush before CPU write
    unsafe {
        std::ptr::copy_nonoverlapping(q.as_ptr(), buf_q.contents() as *mut f32, q.len());
        std::ptr::copy_nonoverlapping(k.as_ptr(), buf_k.contents() as *mut f32, k.len());
        std::ptr::copy_nonoverlapping(v.as_ptr(), buf_v.contents() as *mut f32, v.len());
    }

    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.flash_attn_pipe);
        enc.set_buffer(0, Some(&buf_q), 0);
        enc.set_buffer(1, Some(&buf_k), 0);
        enc.set_buffer(2, Some(&buf_v), 0);
        enc.set_buffer(3, Some(&buf_o), 0);
        let lq_u = l_q as u32;
        let lkv_u = l_kv as u32;
        let d_u = d as u32;
        enc.set_bytes(4, 4, &lq_u as *const _ as *const _);
        enc.set_bytes(5, 4, &lkv_u as *const _ as *const _);
        enc.set_bytes(6, 4, &d_u as *const _ as *const _);
        enc.set_bytes(7, 4, &scale as *const _ as *const _);

        // Threadgroup memory: k_row (tpg) | v_row (tpg) | reduce (tpg).
        let smem_bytes = (3 * tpg * 4) as u64;
        enc.set_threadgroup_memory_length(0, smem_bytes);

        let groups = (n * h * l_q) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });

    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_o.contents() as *const f32, o.as_mut_ptr(), o.len());
    }
    release_buffer(buf_q);
    release_buffer(buf_k);
    release_buffer(buf_v);
    release_buffer(buf_o);
}

/// Causal flash attention (f32). Same shapes as `flash_attention_metal`:
///   Q: `[n, h, l_q, d]`, K/V: `[n, h, l_kv, d]`, O: `[n, h, l_q, d]`.
/// Each query at position `lq` only attends to keys at positions
/// `lk ≤ lq` (causal mask). For decoder-only transformers (klearu-image,
/// klearu-llm) this replaces the per-row scoring loop with a single GPU
/// kernel call.
pub fn flash_attention_causal_metal(
    q: &[f32], k: &[f32], v: &[f32], o: &mut [f32],
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) {
    use metal::MTLSize;
    debug_assert_eq!(q.len(), n * h * l_q * d);
    debug_assert_eq!(k.len(), n * h * l_kv * d);
    debug_assert_eq!(v.len(), n * h * l_kv * d);
    debug_assert_eq!(o.len(), n * h * l_q * d);

    let backend = get_metal();
    let tpg = (d as u64).next_power_of_two().clamp(32, 1024);

    let buf_q = acquire_buffer(q.len() * 4);
    let buf_k = acquire_buffer(k.len() * 4);
    let buf_v = acquire_buffer(v.len() * 4);
    let buf_o = acquire_buffer(o.len() * 4);
    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(q.as_ptr(), buf_q.contents() as *mut f32, q.len());
        std::ptr::copy_nonoverlapping(k.as_ptr(), buf_k.contents() as *mut f32, k.len());
        std::ptr::copy_nonoverlapping(v.as_ptr(), buf_v.contents() as *mut f32, v.len());
    }

    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.flash_attn_causal_pipe);
        enc.set_buffer(0, Some(&buf_q), 0);
        enc.set_buffer(1, Some(&buf_k), 0);
        enc.set_buffer(2, Some(&buf_v), 0);
        enc.set_buffer(3, Some(&buf_o), 0);
        let lq_u = l_q as u32;
        let lkv_u = l_kv as u32;
        let d_u = d as u32;
        enc.set_bytes(4, 4, &lq_u as *const _ as *const _);
        enc.set_bytes(5, 4, &lkv_u as *const _ as *const _);
        enc.set_bytes(6, 4, &d_u as *const _ as *const _);
        enc.set_bytes(7, 4, &scale as *const _ as *const _);

        let smem_bytes = (32 * 4) as u64;
        enc.set_threadgroup_memory_length(0, smem_bytes);

        let groups = (n * h * l_q) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });

    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_o.contents() as *const f32, o.as_mut_ptr(), o.len());
    }
    release_buffer(buf_q);
    release_buffer(buf_k);
    release_buffer(buf_v);
    release_buffer(buf_o);
}

/// RMSNorm (f32) in place via Metal.
///   `x`: row-major `[n_rows, dim]`. Each row is normalised by
///        `1 / sqrt(mean(x²) + eps)` and scaled by `gamma`.
///   `gamma`: `[dim]` per-channel scale.
pub fn rms_norm_metal(x: &mut [f32], gamma: &[f32], dim: usize, eps: f32) {
    use metal::MTLSize;
    let backend = get_metal();
    debug_assert_eq!(gamma.len(), dim);
    let n_rows = x.len() / dim;
    debug_assert_eq!(n_rows * dim, x.len());
    let tpg = (dim as u64).next_power_of_two().min(1024).max(1);

    let buf_x = acquire_buffer(x.len() * 4);
    let buf_g = acquire_buffer(gamma.len() * 4);
    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), buf_x.contents() as *mut f32, x.len());
        std::ptr::copy_nonoverlapping(gamma.as_ptr(), buf_g.contents() as *mut f32, gamma.len());
    }

    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.rms_norm_pipe);
        enc.set_buffer(0, Some(&buf_x), 0);
        enc.set_buffer(1, Some(&buf_g), 0);
        let dim_u = dim as u32;
        enc.set_bytes(2, 4, &dim_u as *const _ as *const _);
        enc.set_bytes(3, 4, &eps as *const _ as *const _);
        // scratch buffer: tpg floats for the reduction.
        enc.set_threadgroup_memory_length(0, (tpg * 4) as u64);
        enc.dispatch_thread_groups(
            MTLSize::new(n_rows as u64, 1, 1),
            MTLSize::new(tpg, 1, 1),
        );
        enc.end_encoding();
    });

    flush();
    unsafe {
        std::ptr::copy_nonoverlapping(buf_x.contents() as *const f32, x.as_mut_ptr(), x.len());
    }
    release_buffer(buf_x);
    release_buffer(buf_g);
}

// ---------- GpuTensor (GPU-resident pipeline) -----------------------------

/// Element dtype of a `GpuTensor`. The GPU-resident pipeline stores
/// activations as `F16` (bfloat the bandwidth, 4× the M1 GPU throughput vs
/// fp32). Boundary I/O is f32 — `upload_f32_as_f16` and `download_to_f32`
/// handle the conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// `F16` is a misnomer kept for compatibility: it means **bfloat16**, the
/// default storage across this backend. `Half` is genuine IEEE f16 — same two
/// bytes, but 10 mantissa bits against bfloat's 8, which is what the VAE
/// decoder needs to stop shedding precision at every store.
pub enum GpuDtype { F16, Half, F32 }

impl GpuDtype {
    pub fn bytes(self) -> usize {
        match self { GpuDtype::F16 | GpuDtype::Half => 2, GpuDtype::F32 => 4 }
    }
    /// True for the IEEE f16 storage mode.
    pub fn is_half(self) -> bool { matches!(self, GpuDtype::Half) }
}

/// A tensor whose data lives in an MTLBuffer.
///
/// Owned scratch tensors (`pooled = true`) automatically return their backing
/// `MTLBuffer` to the thread-local pool on drop, tagged with the active/last
/// command buffer so Metal finishes reading/writing before reuse. Shared or
/// cached buffers wrapped via `from_buffer` or `upload_f32_as_f16_cached` set
/// `pooled = false` and are never recycled.
pub struct GpuTensor {
    pub buffer: Buffer,
    pub shape: Vec<usize>,
    pub dtype: GpuDtype,
    pooled: bool,
}

impl Drop for GpuTensor {
    fn drop(&mut self) {
        if self.pooled {
            // Bump retain count for BUF_POOL; dropping `self.buffer` right after
            // drops the count back to 1, transferring ownership safely with zero unsafe.
            release_buffer(self.buffer.clone());
        }
    }
}

impl GpuTensor {
    pub fn elements(&self) -> usize { self.shape.iter().product() }

    /// Wrap an existing (non-pooled / shared / cached) `Buffer` as a `GpuTensor`.
    /// Dropping this tensor will NOT return `buffer` to `BUF_POOL`.
    pub fn from_buffer(buffer: Buffer, shape: Vec<usize>, dtype: GpuDtype) -> Self {
        Self { buffer, shape, dtype, pooled: false }
    }

    /// Wrap an owned buffer acquired from the pool (e.g. returned by `mpsgraph_conv2d`)
    /// so it returns to `BUF_POOL` when dropped.
    pub fn from_pooled_buffer(buffer: Buffer, shape: Vec<usize>, dtype: GpuDtype) -> Self {
        Self { buffer, shape, dtype, pooled: true }
    }

    /// Consume the tensor and return its underlying `Buffer` without returning
    /// it to `BUF_POOL`.
    pub fn into_buffer(mut self) -> Buffer {
        self.pooled = false;
        self.buffer.clone()
    }

    /// Allocate a fresh fp16 buffer of the given shape (uninitialised contents).
    pub fn new_f16(shape: Vec<usize>) -> Self {
        let elements: usize = shape.iter().product();
        let bytes = elements * 2;
        Self { buffer: acquire_buffer(bytes), shape, dtype: GpuDtype::F16, pooled: true }
    }

    /// Allocate a fresh fp32 buffer.
    pub fn new_f32(shape: Vec<usize>) -> Self {
        let elements: usize = shape.iter().product();
        let bytes = elements * 4;
        Self { buffer: acquire_buffer(bytes), shape, dtype: GpuDtype::F32, pooled: true }
    }

    /// Upload an f32 slice to GPU as fp16 — the boundary entry point for
    /// the GPU-resident pipeline. Conversion uses SIMD-vectorized
    /// `convert_from_f32_slice` (NEON on M-series).
    pub fn upload_f32_as_f16(shape: Vec<usize>, data: &[f32]) -> Self {
        use half::bf16;
        use half::slice::HalfFloatSliceExt;
        let elements: usize = shape.iter().product();
        debug_assert_eq!(elements, data.len());
        let buffer = acquire_buffer(elements * 2);
        // Pool buffers may still be in flight from prior async cmds; flush
        // before CPU-writing into them.
        flush();
        unsafe {
            let dst: *mut bf16 = buffer.contents() as *mut bf16;
            let dst_slice: &mut [bf16] = std::slice::from_raw_parts_mut(dst, elements);
            dst_slice.convert_from_f32_slice(data);
        }
        Self { buffer, shape, dtype: GpuDtype::F16, pooled: true }
    }

    /// Upload f32 data as f16 using a FRESH Metal buffer allocation
    /// (bypasses pool). Does NOT call `flush()` — safe to use within an
    /// open `begin_batch()` window without breaking the batch.
    pub fn upload_f32_as_f16_fresh(shape: Vec<usize>, data: &[f32]) -> Self {
        use half::bf16;
        use half::slice::HalfFloatSliceExt;
        let elements: usize = shape.iter().product();
        debug_assert_eq!(elements, data.len());
        let backend = get_metal();
        let buffer = backend.device.new_buffer(
            (elements * 2).max(16) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        unsafe {
            let dst: *mut bf16 = buffer.contents() as *mut bf16;
            let dst_slice: &mut [bf16] = std::slice::from_raw_parts_mut(dst, elements);
            dst_slice.convert_from_f32_slice(data);
        }
        Self { buffer, shape, dtype: GpuDtype::F16, pooled: true }
    }

    /// Upload f32 data as IEEE half using a FRESH Metal buffer allocation
    /// (does NOT call `flush()`, safe inside `begin_batch()`).
    pub fn upload_f32_as_half_fresh(shape: Vec<usize>, data: &[f32]) -> Self {
        use half::slice::HalfFloatSliceExt;
        let elements: usize = shape.iter().product();
        debug_assert_eq!(elements, data.len());
        let backend = get_metal();
        let buffer = backend.device.new_buffer(
            (elements * 2).max(16) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        unsafe {
            let dst: *mut half::f16 = buffer.contents() as *mut half::f16;
            let dst_slice: &mut [half::f16] = std::slice::from_raw_parts_mut(dst, elements);
            dst_slice.convert_from_f32_slice(data);
        }
        Self { buffer, shape, dtype: GpuDtype::Half, pooled: true }
    }

    /// Upload via the f16 weight cache. Use for inputs that are **stable
    /// across calls** (same pointer + same contents) like SD's text-embedding
    /// conditioning — uploaded once, reused for every step and every
    /// Transformer2DModel inside the UNet. Cache hit returns a retain-bumped
    /// clone of the cached buffer; no CPU work, no flush, zero conversion.
    pub fn upload_f32_as_f16_cached(shape: Vec<usize>, data: &[f32]) -> Self {
        let elements: usize = shape.iter().product();
        debug_assert_eq!(elements, data.len());
        let buffer = convert_or_get_cached_f16(data);
        Self { buffer, shape, dtype: GpuDtype::F16, pooled: false }
    }

    /// Download an fp16 GPU tensor to CPU as f32. Flushes async cmd queue
    /// first to ensure prior GPU work has completed.
    pub fn download_to_f32(&self) -> Vec<f32> {
        use half::bf16;
        use half::slice::HalfFloatSliceExt;
        flush();
        let elements = self.elements();
        let mut out = vec![0.0f32; elements];
        match self.dtype {
            GpuDtype::F16 => unsafe {
                let src: *const bf16 = self.buffer.contents() as *const bf16;
                let src_slice: &[bf16] = std::slice::from_raw_parts(src, elements);
                src_slice.convert_to_f32_slice(&mut out);
            },
            GpuDtype::Half => unsafe {
                let src: *const half::f16 = self.buffer.contents() as *const half::f16;
                let src_slice: &[half::f16] = std::slice::from_raw_parts(src, elements);
                src_slice.convert_to_f32_slice(&mut out);
            },
            GpuDtype::F32 => unsafe {
                std::ptr::copy_nonoverlapping(
                    self.buffer.contents() as *const f32, out.as_mut_ptr(), elements);
            },
        }
        out
    }

    /// Allocate with the same storage type as `like`.
    ///
    /// Helpers that allocate their own output must not hard-code bf16, or a
    /// half-storage pipeline silently gets a bf16 buffer that later kernels
    /// read as half. The storage type is a runtime field, so nothing catches
    /// that at compile time.
    pub fn new_like(like: &GpuTensor, shape: Vec<usize>) -> Self {
        match like.dtype {
            GpuDtype::Half => Self::new_half(shape),
            GpuDtype::F32 => Self::new_f32(shape),
            GpuDtype::F16 => Self::new_f16(shape),
        }
    }

    /// Allocate IEEE-f16 storage.
    pub fn new_half(shape: Vec<usize>) -> Self {
        let elements: usize = shape.iter().product();
        Self { buffer: acquire_buffer(elements * 2), shape, dtype: GpuDtype::Half, pooled: true }
    }

    /// Upload f32 data as IEEE f16.
    pub fn upload_f32_as_half(shape: Vec<usize>, data: &[f32]) -> Self {
        use half::slice::HalfFloatSliceExt;
        let elements: usize = shape.iter().product();
        debug_assert_eq!(elements, data.len());
        let buffer = acquire_buffer(elements * 2);
        flush();
        unsafe {
            let dst: *mut half::f16 = buffer.contents() as *mut half::f16;
            let dst_slice: &mut [half::f16] = std::slice::from_raw_parts_mut(dst, elements);
            dst_slice.convert_from_f32_slice(data);
        }
        Self { buffer, shape, dtype: GpuDtype::Half, pooled: true }
    }

    /// Reshape (no data movement) — only the shape metadata changes.
    pub fn reshape(mut self, new_shape: Vec<usize>) -> Self {
        let new_elems: usize = new_shape.iter().product();
        debug_assert_eq!(new_elems, self.elements(), "reshape must preserve element count");
        let pooled = self.pooled;
        self.pooled = false;
        Self { buffer: self.buffer.clone(), shape: new_shape, dtype: self.dtype, pooled }
    }
}

// ---------- Buffer-resident kernel dispatchers ----------------------------
//
// These take an MTLBuffer in/out, no CPU↔GPU copying. Used inside layer-level
// `forward_gpu` methods to chain ops on the GPU. Each dispatch still performs
// `wait_until_completed` for safety; future work could batch multiple ops
// into a single command buffer for further latency reduction.

#[inline]
fn dispatch_elementwise_buf_inplace(pipe: &ComputePipelineState, buf: &Buffer, len: usize) {
    use metal::MTLSize;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(buf), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(len as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
}

/// In-place SiLU on an fp16 GPU buffer.
pub fn silu_f16_gpu(x: &mut GpuTensor) {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if x.dtype.is_half() { &get_metal().silu_h16_pipe } else { &get_metal().silu_f16_pipe };
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    dispatch_elementwise_buf_inplace(pipe, &x.buffer, x.elements());
}

/// In-place GELU on an fp16 GPU buffer.
pub fn gelu_f16_gpu(x: &mut GpuTensor) {
    // bfloat or IEEE f16 storage; same kernel body either way.
    let pipe = if x.dtype.is_half() { &get_metal().gelu_f16_pipe_h } else { &get_metal().gelu_f16_pipe };
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    dispatch_elementwise_buf_inplace(pipe, &x.buffer, x.elements());
}

/// In-place quick_gelu on an fp16 GPU buffer.
pub fn quick_gelu_f16_gpu(x: &mut GpuTensor) {
    debug_assert_eq!(x.dtype, GpuDtype::F16);
    dispatch_elementwise_buf_inplace(&get_metal().quick_gelu_f16_pipe, &x.buffer, x.elements());
}

/// In-place a += b for fp16 GPU tensors of equal length.
pub fn eadd_f16_gpu(a: &mut GpuTensor, b: &GpuTensor) {
    let pipe = if a.dtype.is_half() { &get_metal().eadd_f16_h_pipe } else { &get_metal().eadd_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(a.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert!(matches!(b.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert_eq!(a.elements(), b.elements());
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(a.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
}

/// In-place element-wise multiply `a[i] *= b[i]` (fp16 tensors, equal length).
pub fn emul_f16_gpu(a: &mut GpuTensor, b: &GpuTensor) {
    use metal::MTLSize;
    debug_assert_eq!(a.elements(), b.elements());
    debug_assert_eq!(a.dtype.is_half(), b.dtype.is_half());
    // bfloat or IEEE f16 storage; same kernel body either way.
    let pipe = if a.dtype.is_half() { &get_metal().emul_h16_pipe } else { &get_metal().emul_f16_pipe };
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(a.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// `a[i] *= sigmoid(g[i])` — the per-channel output gate of Krea 2's attention.
pub fn sigmoid_gate_f16_gpu(a: &mut GpuTensor, g: &GpuTensor) {
    use metal::MTLSize;
    debug_assert_eq!(a.elements(), g.elements());
    debug_assert_eq!(a.dtype.is_half(), g.dtype.is_half());
    let pipe = if a.dtype.is_half() {
        &get_metal().sigmoid_gate_h16_pipe
    } else {
        &get_metal().sigmoid_gate_f16_pipe
    };
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&g.buffer), 0);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(a.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// In-place RMSNorm over the last `dim` of each of `n_rows` rows, scaled by
/// the fp16 `weight` buffer `[dim]`. One threadgroup per row with `simd_sum`.
pub fn rms_norm_f16_gpu(x: &mut GpuTensor, weight: &Buffer, n_rows: usize, dim: usize, eps: f32) {
    let pipe = if x.dtype.is_half() { &get_metal().rms_norm_f16_pipe_h } else { &get_metal().rms_norm_f16_pipe };
    use metal::MTLSize;
    let tpg = dim.next_power_of_two().clamp(32, 256) as u64;
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(weight), 0);
        let d = dim as u32;
        enc.set_bytes(2, 4, &d as *const _ as *const _);
        enc.set_bytes(3, 4, &eps as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });
}

/// In-place RMSNorm over rows of `dim`, scaled by an **f32** `weight` buffer
/// (see [`upload_f32_buffer`]). Same math as [`rms_norm_f16_gpu`]; the weight
/// keeps full precision, and one threadgroup reduces each row.
pub fn rms_norm_wf32_f16_gpu(x: &mut GpuTensor, weight: &Buffer, n_rows: usize, dim: usize, eps: f32) {
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert!(x.elements() >= n_rows * dim);
    let pipe = if x.dtype.is_half() {
        &get_metal().rms_norm_wf32_h16_pipe
    } else {
        &get_metal().rms_norm_wf32_f16_pipe
    };
    let tpg = (dim.next_power_of_two()).clamp(32, 256) as u64;
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(weight), 0);
        let d = dim as u32;
        enc.set_bytes(2, 4, &d as *const _ as *const _);
        enc.set_bytes(3, 4, &eps as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });
}

/// In-place RoPE on `x[n, num_heads, head_dim]` using fp16 cos/sin buffers
/// `[n, head_dim]` (rotate_half convention). One thread per (token, head, pair).
pub fn rope_apply_f16_gpu(
    x: &mut GpuTensor, cos: &Buffer, sin: &Buffer, n: usize, num_heads: usize, head_dim: usize,
) {
    use metal::MTLSize;
    let backend = get_metal();
    let total_pairs = n * num_heads * (head_dim / 2);
    if total_pairs == 0 { return; }
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.rope_apply_f16_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(cos), 0);
        enc.set_buffer(2, Some(sin), 0);
        let nh = num_heads as u32;
        let hd = head_dim as u32;
        enc.set_bytes(3, 4, &nh as *const _ as *const _);
        enc.set_bytes(4, 4, &hd as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(total_pairs as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Exact (erf) GELU in place on an fp16 buffer — Flux's GELU. (`gelu_f16_gpu`
/// is the tanh approximation; this matches the CPU `gelu_exact`.)
pub fn gelu_erf_f16_gpu(x: &mut GpuTensor) {
    debug_assert_eq!(x.dtype, GpuDtype::F16);
    dispatch_elementwise_buf_inplace(&get_metal().gelu_erf_f16_pipe, &x.buffer, x.elements());
}

/// Interleaved-pair RoPE (Flux/Wan/Krea2): rotate pairs `(2k, 2k+1)` of `x [n, nh, dh]`
/// using `cos`/`sin` `[n, dh]`. One thread per (token, head, pair).
pub fn rope_pairs_f16_gpu(
    x: &mut GpuTensor, cos: &Buffer, sin: &Buffer, n: usize, num_heads: usize, head_dim: usize,
) {
    let pipe = if x.dtype.is_half() { &get_metal().rope_pairs_f16_pipe_h } else { &get_metal().rope_pairs_f16_pipe };
    use metal::MTLSize;
    let total_pairs = n * num_heads * (head_dim / 2);
    if total_pairs == 0 { return; }
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(cos), 0);
        enc.set_buffer(2, Some(sin), 0);
        let nh = num_heads as u32;
        let hd = head_dim as u32;
        enc.set_bytes(3, 4, &nh as *const _ as *const _);
        enc.set_bytes(4, 4, &hd as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(total_pairs as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// AdaLN modulate in place: `x[t,di] = x[t,di]·(1 + scale[di]) + shift[di]`,
/// broadcasting `scale`/`shift` `[d]` across `n` token rows. `scale_off` /
/// `shift_off` are element offsets into their buffers (for binding chunks of a
/// fused modulation output without copying). bf16 → 2 bytes/element.
#[allow(clippy::too_many_arguments)]
pub fn modulate_f16_gpu(
    x: &mut GpuTensor, scale: &Buffer, scale_off: usize, shift: &Buffer, shift_off: usize,
    n: usize, d: usize,
) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.modulate_f16_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(scale), (scale_off * 2) as u64);
        enc.set_buffer(2, Some(shift), (shift_off * 2) as u64);
        let dd = d as u32;
        enc.set_bytes(3, 4, &dd as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new((n * d) as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// Extract a contiguous `blk`-wide column block at column `off` from a
/// row-major `[n, stride]` fp16 tensor → `[n, blk]`.
pub fn slice_cols_f16_gpu(inp: &GpuTensor, n: usize, stride: usize, off: usize, blk: usize) -> GpuTensor {
    use metal::MTLSize;
    let backend = get_metal();
    let out = GpuTensor::new_f16(vec![n, blk]);
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.slice_cols_f16_pipe);
        enc.set_buffer(0, Some(&inp.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        let (s, o, b) = (stride as u32, off as u32, blk as u32);
        enc.set_bytes(2, 4, &s as *const _ as *const _);
        enc.set_bytes(3, 4, &o as *const _ as *const _);
        enc.set_bytes(4, 4, &b as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new((n * blk) as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
    out
}

/// Blit-copy `len` bf16 elements from `src[src_off..]` to `dst[dst_off..]`
/// (offsets and length in elements). Used to concatenate tensors along the
/// token axis (contiguous in `[n, h]` row-major layout).
pub fn blit_copy_f16(src: &Buffer, src_off: usize, dst: &Buffer, dst_off: usize, len: usize) {
    with_cmd(|cmd| {
        let blit = cmd.new_blit_command_encoder();
        blit.copy_from_buffer(
            src, (src_off * 2) as u64,
            dst, (dst_off * 2) as u64,
            (len * 2) as u64,
        );
        blit.end_encoding();
    });
}

/// Gate in place: `x[t,di] *= gate[di]`, broadcasting `gate` `[d]` across `n`.
/// `gate_off` is an element offset into `gate` (bf16, 2 bytes/element).
pub fn gate_mul_f16_gpu(x: &mut GpuTensor, gate: &Buffer, gate_off: usize, n: usize, d: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.gate_mul_f16_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(gate), (gate_off * 2) as u64);
        let dd = d as u32;
        enc.set_bytes(2, 4, &dd as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new((n * d) as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// Grouped-query repeat: `inp[nkv, block]` → `out[nh, block]`, `out[h] =
/// inp[h/nrep]`. `block = n*head_dim`.
pub fn gqa_repeat_f16_gpu(inp: &GpuTensor, out: &mut GpuTensor, nrep: usize, block: usize) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.gqa_repeat_f16_pipe);
        enc.set_buffer(0, Some(&inp.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        let r = nrep as u32;
        let b = block as u32;
        enc.set_bytes(2, 4, &r as *const _ as *const _);
        enc.set_bytes(3, 4, &b as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(out.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// In-place `a += scale * b` for fp16 GPU tensors of equal length. Used
/// by the ControlNet residual injection so non-default `controlnet_weight`
/// values apply on the Metal residence path. When `scale == 1.0`, this
/// produces identical output to `eadd_f16_gpu` (single extra mul per
/// thread; negligible vs the cost of any matmul).
pub fn eadd_scaled_f16_gpu(a: &mut GpuTensor, b: &GpuTensor, scale: f32) {
    use metal::MTLSize;
    debug_assert_eq!(a.dtype, GpuDtype::F16);
    debug_assert_eq!(b.dtype, GpuDtype::F16);
    debug_assert_eq!(a.elements(), b.elements());
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.eadd_scaled_f16_pipe);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        enc.set_bytes(2, 4, &scale as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(a.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// In-place LayerNorm on an fp16 GPU buffer. `gamma`, `beta` are f16
/// GPU buffers (typically pre-uploaded weights from the cache).
pub fn layer_norm_f16_gpu(x: &mut GpuTensor, gamma: &Buffer, beta: &Buffer, dim: usize, eps: f32) {
    let pipe = if x.dtype.is_half() { &get_metal().layernorm_f16_pipe_h } else { &get_metal().layernorm_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert_eq!(x.elements() % dim, 0);
    let n_rows = x.elements() / dim;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(gamma), 0);
        enc.set_buffer(2, Some(beta), 0);
        let dim_u = dim as u32;
        enc.set_bytes(3, 4, &dim_u as *const _ as *const _);
        enc.set_bytes(4, 4, &eps as *const _ as *const _);
        let tpg = 256u64;
        enc.set_threadgroup_memory_length(0, (32 * 4) as u64);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
}

/// Out-of-place LayerNorm (both bf16 and IEEE half). Reads from `src`, writes
/// to a freshly-allocated `dst` GpuTensor of matching dtype.
pub fn layer_norm_f16_gpu_out(
    src: &GpuTensor, gamma: &Buffer, beta: &Buffer, dim: usize, eps: f32,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert_eq!(src.elements() % dim, 0);
    let backend = get_metal();
    let pipe = if src.dtype.is_half() { &backend.layernorm_h16_out_pipe } else { &backend.layernorm_f16_out_pipe };
    let n_rows = src.elements() / dim;
    let dst = GpuTensor::new_like(src, src.shape.clone());
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(gamma), 0);
        enc.set_buffer(3, Some(beta), 0);
        let dim_u = dim as u32;
        enc.set_bytes(4, 4, &dim_u as *const _ as *const _);
        enc.set_bytes(5, 4, &eps as *const _ as *const _);
        let tpg = 256u64;
        enc.set_threadgroup_memory_length(0, (32 * 4) as u64);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
    dst
}

/// In-place GroupNorm on an fp16 GPU buffer with shape `[N, C, H, W]`.
pub fn groupnorm_f16_gpu(
    x: &mut GpuTensor, gamma: &Buffer, beta: &Buffer,
    n: usize, c: usize, h: usize, w: usize,
    num_groups: usize, eps: f32,
) {
    use metal::MTLSize;
    debug_assert_eq!(x.dtype, GpuDtype::F16);
    let backend = get_metal();
    let cg = c / num_groups;
    let hw = h * w;
    let group_size = cg * hw;
    let tpg = if group_size >= 32768 { 512u64 } else { 256u64 };
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.groupnorm_f16_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(gamma), 0);
        enc.set_buffer(2, Some(beta), 0);
        let group_size_u = group_size as u32;
        let cg_u = cg as u32;
        let hw_u = hw as u32;
        let ng_u = num_groups as u32;
        enc.set_bytes(3, 4, &group_size_u as *const _ as *const _);
        enc.set_bytes(4, 4, &cg_u as *const _ as *const _);
        enc.set_bytes(5, 4, &hw_u as *const _ as *const _);
        enc.set_bytes(6, 4, &ng_u as *const _ as *const _);
        enc.set_bytes(7, 4, &eps as *const _ as *const _);
        enc.set_threadgroup_memory_length(0, (32 * 4) as u64);
        let groups = (n * num_groups) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
}

/// Fused out-of-place GroupNorm + NCHW->NHWC transpose (`[N, C, H, W]` -> `[N, HW, C]`).
pub fn groupnorm_nchw_to_nhwc_f16_gpu_out(
    src: &GpuTensor, gamma: &Buffer, beta: &Buffer,
    n: usize, c: usize, h: usize, w: usize,
    num_groups: usize, eps: f32,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let backend = get_metal();
    let cg = c / num_groups;
    let hw = h * w;
    let group_size = cg * hw;
    let tpg = if group_size >= 32768 { 512u64 } else { 256u64 };
    let dst = GpuTensor::new_f16(vec![n, hw, c]);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.groupnorm_nchw_to_nhwc_f16_out_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(gamma), 0);
        enc.set_buffer(3, Some(beta), 0);
        let group_size_u = group_size as u32;
        let cg_u = cg as u32;
        let hw_u = hw as u32;
        let ng_u = num_groups as u32;
        enc.set_bytes(4, 4, &group_size_u as *const _ as *const _);
        enc.set_bytes(5, 4, &cg_u as *const _ as *const _);
        enc.set_bytes(6, 4, &hw_u as *const _ as *const _);
        enc.set_bytes(7, 4, &ng_u as *const _ as *const _);
        enc.set_bytes(8, 4, &eps as *const _ as *const _);
        enc.set_threadgroup_memory_length(0, (32 * 4) as u64);
        let groups = (n * num_groups) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
    dst
}

/// Fused NHWC->NCHW + residual add (`src [N, HW, C]` + `residual [N, C, H, W]` -> `[N, C, H, W]`).
pub fn nhwc_to_nchw_add_f16_gpu(
    src: &GpuTensor, residual: &GpuTensor, n: usize, c: usize, h: usize, w: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    debug_assert_eq!(residual.dtype, GpuDtype::F16);
    let backend = get_metal();
    let hw = h * w;
    let dst = GpuTensor::new_f16(vec![n, c, h, w]);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.nhwc_to_nchw_add_f16_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&residual.buffer), 0);
        enc.set_buffer(2, Some(&dst.buffer), 0);
        let c_u = c as u32;
        let hw_u = hw as u32;
        enc.set_bytes(3, 4, &c_u as *const _ as *const _);
        enc.set_bytes(4, 4, &hw_u as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new(hw as u64, c as u64, n as u64),
            MTLSize::new(16, 16, 1),
        );
    });
    dst
}

/// In-place fused GroupNorm + SiLU. Replaces `groupnorm_inplace + silu_inplace`
/// (2 dispatches → 1) on a buffer that doesn't need to be preserved.
pub fn groupnorm_silu_f16_gpu_inplace(
    x: &mut GpuTensor, gamma: &Buffer, beta: &Buffer,
    n: usize, c: usize, h: usize, w: usize,
    num_groups: usize, eps: f32,
) {
    use metal::MTLSize;
    debug_assert_eq!(x.dtype, GpuDtype::F16);
    let backend = get_metal();
    let cg = c / num_groups;
    let hw = h * w;
    let group_size = cg * hw;
    let tpg = if group_size >= 32768 { 512u64 } else { 256u64 };
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.groupnorm_silu_f16_inplace_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(gamma), 0);
        enc.set_buffer(2, Some(beta), 0);
        let group_size_u = group_size as u32;
        let cg_u = cg as u32;
        let hw_u = hw as u32;
        let ng_u = num_groups as u32;
        enc.set_bytes(3, 4, &group_size_u as *const _ as *const _);
        enc.set_bytes(4, 4, &cg_u as *const _ as *const _);
        enc.set_bytes(5, 4, &hw_u as *const _ as *const _);
        enc.set_bytes(6, 4, &ng_u as *const _ as *const _);
        enc.set_bytes(7, 4, &eps as *const _ as *const _);
        enc.set_threadgroup_memory_length(0, (32 * 4) as u64);
        let groups = (n * num_groups) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
}

/// Out-of-place fused GroupNorm + SiLU. Reads from `src`, writes to a fresh
/// dst, applies SiLU in the same kernel. Replaces the resnet block's
/// `clone + groupnorm + silu` three-dispatch pattern with one dispatch.
pub fn groupnorm_silu_f16_gpu_out(
    src: &GpuTensor, gamma: &Buffer, beta: &Buffer,
    n: usize, c: usize, h: usize, w: usize,
    num_groups: usize, eps: f32,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let backend = get_metal();
    let cg = c / num_groups;
    let hw = h * w;
    let group_size = cg * hw;
    let tpg = if group_size >= 32768 { 512u64 } else { 256u64 };
    let dst = GpuTensor::new_f16(src.shape.clone());
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.groupnorm_silu_f16_out_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(gamma), 0);
        enc.set_buffer(3, Some(beta), 0);
        let group_size_u = group_size as u32;
        let cg_u = cg as u32;
        let hw_u = hw as u32;
        let ng_u = num_groups as u32;
        enc.set_bytes(4, 4, &group_size_u as *const _ as *const _);
        enc.set_bytes(5, 4, &cg_u as *const _ as *const _);
        enc.set_bytes(6, 4, &hw_u as *const _ as *const _);
        enc.set_bytes(7, 4, &ng_u as *const _ as *const _);
        enc.set_bytes(8, 4, &eps as *const _ as *const _);
        enc.set_threadgroup_memory_length(0, (32 * 4) as u64);
        let groups = (n * num_groups) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
    dst
}

/// f16 sgemm where all three buffers are already on the GPU.
pub fn sgemm_f16_gpu(c: &mut GpuTensor, a: &GpuTensor, b: &GpuTensor,
                     m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.dtype, b.dtype);
    debug_assert_eq!(a.dtype, c.dtype);
    if !use_mps_gemm() {
        let half_io = a.dtype.is_half() || SGEMM_HALF_IO.with(|x| x.get());
        let use_f32 = USE_F32_SGEMM.with(|x| x.get());
        dispatch_native_gemm(
            &c.buffer, 0, &a.buffer, 0, &b.buffer, 0,
            m, n, k, false, half_io, use_f32,
        );
        return;
    }
    let backend = get_metal();
    unsafe {
        dispatch_mps_matmul_bf16_via_f32(
            backend, &a.buffer, &b.buffer, &c.buffer,
            m, n, k, false, false, k, n,
        );
    }
}

/// f16 sgemm with B transposed (`C = A · Bᵀ`), all GPU-resident.
pub fn sgemm_f16_a_btrans_gpu(c: &mut GpuTensor, a: &GpuTensor, b: &GpuTensor,
                              m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.dtype, b.dtype);
    debug_assert_eq!(a.dtype, c.dtype);
    if !use_mps_gemm() {
        let half_io = a.dtype.is_half() || SGEMM_HALF_IO.with(|x| x.get());
        let use_f32 = USE_F32_SGEMM.with(|x| x.get());
        dispatch_native_gemm(
            &c.buffer, 0, &a.buffer, 0, &b.buffer, 0,
            m, n, k, true, half_io, use_f32,
        );
        return;
    }
    let backend = get_metal();
    unsafe {
        dispatch_mps_matmul_bf16_via_f32(
            backend, &a.buffer, &b.buffer, &c.buffer,
            m, n, k, false, true, n, k,
        );
    }
}

/// Fetch (or upload) an f16 GPU buffer view of a CPU f32 weight slice.
/// Returns a `Buffer` whose lifetime is tied to the F16 weight cache —
/// callers should NOT release it back to the pool.
pub fn weight_f16_buffer(slice: &[f32]) -> Buffer {
    convert_or_get_cached_f16(slice)
}

/// In-place bias add: `x[i] += bias[(i / period) % bias_len]`.
/// For Linear output `[n_rows, out]`: `period=1, bias_len=out`.
/// For Conv2d output `[N, C, HW]`: `period=HW, bias_len=C`.
pub fn bias_add_f16_gpu(x: &mut GpuTensor, bias: &Buffer, period: usize, bias_len: usize) {
    let pipe = if x.dtype.is_half() { &get_metal().bias_add_strided_h_pipe } else { &get_metal().bias_add_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(bias), 0);
        let p = period as u32;
        let bl = bias_len as u32;
        enc.set_bytes(2, 4, &p as *const _ as *const _);
        enc.set_bytes(3, 4, &bl as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(x.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
}

#[repr(C)]
struct BatchedGemmParamsRust {
    m: u32,
    n: u32,
    k: u32,
    align_ok: u32,
    stride_a: u64,
    stride_b: u64,
    stride_c: u64,
}

#[repr(C)]
struct WinogradInParamsRust {
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    n_tw: u32,
    th_start: u32,
    n_th_strip: u32,
}

#[repr(C)]
struct WinogradOutParamsRust {
    n: u32,
    c_out: u32,
    h: u32,
    w: u32,
    n_tw: u32,
    th_start: u32,
    n_th_strip: u32,
    flags: u32,
}

#[repr(C)]
struct DirectConv3x3ParamsRust {
    n: u32,
    in_c: u32,
    out_c: u32,
    h: u32,
    w: u32,
    has_bias: u32,
}

#[repr(C)]
struct StridedFaParamsRust {
    l_q: u32,
    l_kv: u32,
    scale_log2: f32,
    n_heads: u32,
    q_row_s: u32,
    q_head_s: u32,
    q_batch_s: u32,
    k_row_s: u32,
    k_head_s: u32,
    k_batch_s: u32,
    v_row_s: u32,
    v_head_s: u32,
    v_batch_s: u32,
    o_row_s: u32,
    o_head_s: u32,
    o_batch_s: u32,
}

#[repr(C)]
struct StridedGqaD128ParamsRust {
    l_q: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    scale_log2: f32,
    q_row_s: u32,
    q_head_s: u32,
    q_batch_s: u32,
    k_row_s: u32,
    k_head_s: u32,
    k_batch_s: u32,
    v_row_s: u32,
    v_head_s: u32,
    v_batch_s: u32,
    o_row_s: u32,
    o_head_s: u32,
    o_batch_s: u32,
    mask_mode: u32,
    causal_prefix: u32,
    q_head_start: u32,
    q_head_count: u32,
    suf_valid: [u32; 4],
    pre_len: [u32; 4],
    pre_head_s: [u32; 4],
    pre_batch_off: [u32; 4],
}

/// Maximum rows per single native GEMM dispatch (watchdog duration guard;
/// at 6-7.5 TF/s even 8192×14336×3072 takes ~100 ms, well under macOS's 2s limit).
const NATIVE_GEMM_MAX_ROWS: usize = 8192;

/// Native Apple7 hardware-MMA GEMM/GEMV dispatcher (shared compute encoder).
#[allow(clippy::too_many_arguments)]
fn dispatch_native_gemm(
    out: &Buffer, out_off_bytes: usize,
    a: &Buffer, a_off_bytes: usize,
    b: &Buffer, b_off_bytes: usize,
    m: usize, n: usize, k: usize,
    b_trans: bool,
    half_io: bool,
    use_f32: bool,
) {
    use metal::MTLSize;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let backend = get_metal();

    if m <= 8 {
        let pipe = match (half_io, b_trans) {
            (true, true)   => &backend.gemv_h16_nt_pipe,
            (true, false)  => &backend.gemv_h16_nn_pipe,
            (false, true)  => &backend.gemv_bf16_nt_pipe,
            (false, false) => &backend.gemv_bf16_nn_pipe,
        };
        let (mu, nu, ku) = (m as u32, n as u32, k as u32);
        let grid_x = if b_trans { n.div_ceil(8) } else { n.div_ceil(256) } as u64;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(a), a_off_bytes as u64);
            enc.set_buffer(1, Some(b), b_off_bytes as u64);
            enc.set_buffer(2, Some(out), out_off_bytes as u64);
            enc.set_bytes(3, 4, &mu as *const _ as *const _);
            enc.set_bytes(4, 4, &nu as *const _ as *const _);
            enc.set_bytes(5, 4, &ku as *const _ as *const _);
            enc.dispatch_thread_groups(MTLSize::new(grid_x, 1, 1), MTLSize::new(256, 1, 1));
        });
        return;
    }

    let (pipe, tpg) = match (half_io, use_f32, b_trans) {
        (true,  _,     true)  => (&backend.sgemm_h16_nt_pipe,      128u64),
        (true,  _,     false) => (&backend.sgemm_h16_nn_pipe,      128u64),
        (false, true,  true)  => (&backend.sgemm_bf16_f32_nt_pipe, 256u64),
        (false, true,  false) => (&backend.sgemm_bf16_f32_nn_pipe, 256u64),
        (false, false, true)  => (&backend.sgemm_bf16_h16_nt_pipe, 128u64),
        (false, false, false) => (&backend.sgemm_bf16_h16_nn_pipe, 128u64),
    };
    let (nu, ku) = (n as u32, k as u32);
    let mut start = 0usize;
    while start < m {
        let rows = NATIVE_GEMM_MAX_ROWS.min(m - start);
        let a_off = a_off_bytes + start * k * 2;
        let c_off = out_off_bytes + start * n * 2;
        let align_ok: u32 = if (a_off & 15) == 0 && (b_off_bytes & 15) == 0 { 1 } else { 0 };
        let mu = rows as u32;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(a), a_off as u64);
            enc.set_buffer(1, Some(b), b_off_bytes as u64);
            enc.set_buffer(2, Some(out), c_off as u64);
            enc.set_bytes(3, 4, &mu as *const _ as *const _);
            enc.set_bytes(4, 4, &nu as *const _ as *const _);
            enc.set_bytes(5, 4, &ku as *const _ as *const _);
            enc.set_bytes(6, 4, &align_ok as *const _ as *const _);
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(64) as u64, rows.div_ceil(64) as u64, 1),
                MTLSize::new(tpg, 1, 1),
            );
        });
        start += rows;
    }
}

/// Native bf16 NT GEMM/GEMV with fused optional bias and/or residual accumulate:
/// `out = [out +] A * B^T [+ bias]`. Eliminates separate bias_add & eadd dispatches.
#[allow(clippy::too_many_arguments)]
fn dispatch_native_gemm_nt_epilogue(
    out: &Buffer, a: &Buffer, b: &Buffer,
    bias: Option<&Buffer>, add_to_out: bool,
    m: usize, n: usize, k: usize,
    use_f32: bool,
) {
    use metal::MTLSize;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let backend = get_metal();
    if m <= 8 {
        let pipe = match (bias.is_some(), add_to_out) {
            (false, false) => &backend.gemv_bf16_nt_pipe,
            (true,  false) => &backend.gemv_bf16_nt_bias_pipe,
            (false, true)  => &backend.gemv_bf16_nt_add_pipe,
            (true,  true)  => &backend.gemv_bf16_nt_bias_add_pipe,
        };
        let (mu, nu, ku) = (m as u32, n as u32, k as u32);
        let grid_x = n.div_ceil(8) as u64;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(a), 0);
            enc.set_buffer(1, Some(b), 0);
            enc.set_buffer(2, Some(out), 0);
            enc.set_bytes(3, 4, &mu as *const _ as *const _);
            enc.set_bytes(4, 4, &nu as *const _ as *const _);
            enc.set_bytes(5, 4, &ku as *const _ as *const _);
            if let Some(bb) = bias {
                enc.set_buffer(6, Some(bb), 0);
            }
            enc.dispatch_thread_groups(MTLSize::new(grid_x, 1, 1), MTLSize::new(256, 1, 1));
        });
        return;
    }

    let (pipe, tpg) = match (use_f32, bias.is_some(), add_to_out) {
        (true,  false, false) => (&backend.sgemm_bf16_f32_nt_pipe,          256u64),
        (true,  true,  false) => (&backend.sgemm_bf16_f32_nt_bias_pipe,     256u64),
        (true,  false, true)  => (&backend.sgemm_bf16_f32_nt_add_pipe,      256u64),
        (true,  true,  true)  => (&backend.sgemm_bf16_f32_nt_bias_add_pipe, 256u64),
        (false, false, false) => (&backend.sgemm_bf16_h16_nt_pipe,          128u64),
        (false, true,  false) => (&backend.sgemm_bf16_h16_nt_bias_pipe,     128u64),
        (false, false, true)  => (&backend.sgemm_bf16_h16_nt_add_pipe,      128u64),
        (false, true,  true)  => (&backend.sgemm_bf16_h16_nt_bias_add_pipe, 128u64),
    };
    let (nu, ku) = (n as u32, k as u32);
    let mut start = 0usize;
    while start < m {
        let rows = NATIVE_GEMM_MAX_ROWS.min(m - start);
        let a_off = start * k * 2;
        let c_off = start * n * 2;
        let align_ok: u32 = if (a_off & 15) == 0 { 1 } else { 0 };
        let mu = rows as u32;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(a), a_off as u64);
            enc.set_buffer(1, Some(b), 0);
            enc.set_buffer(2, Some(out), c_off as u64);
            enc.set_bytes(3, 4, &mu as *const _ as *const _);
            enc.set_bytes(4, 4, &nu as *const _ as *const _);
            enc.set_bytes(5, 4, &ku as *const _ as *const _);
            enc.set_bytes(6, 4, &align_ok as *const _ as *const _);
            if let Some(bb) = bias {
                enc.set_buffer(7, Some(bb), 0);
            }
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(64) as u64, rows.div_ceil(64) as u64, 1),
                MTLSize::new(tpg, 1, 1),
            );
        });
        start += rows;
    }
}

/// `out[m, n] = [out +] a[m, k] * b[n, k]^T [+ bias[n]]`.
/// Uses fused native epilogue kernels for bf16 (single dispatch for Linear and
/// Linear + residual add), with seamless fallback for legacy MPS / half modes.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_f16_a_btrans_epilogue_gpu(
    out: &mut GpuTensor,
    a: &GpuTensor,
    b: &Buffer,
    bias: Option<&Buffer>,
    add_to_out: bool,
    m: usize, n: usize, k: usize,
) {
    let half_io = a.dtype.is_half() || SGEMM_HALF_IO.with(|c| c.get());
    if !use_mps_gemm() && !half_io {
        let use_f32 = USE_F32_SGEMM.with(|c| c.get()) || USE_BF16_GEMM.with(|c| c.get());
        dispatch_native_gemm_nt_epilogue(
            &out.buffer, &a.buffer, b, bias, add_to_out, m, n, k, use_f32,
        );
        return;
    }
    if add_to_out {
        let mut tmp = GpuTensor::new_like(out, out.shape.clone());
        sgemm_f16_a_btrans_buf(&tmp.buffer, &a.buffer, b, m, n, k);
        if let Some(bb) = bias {
            bias_add_f16_gpu(&mut tmp, bb, 1, n);
        }
        eadd_f16_gpu(out, &tmp);
    } else {
        sgemm_f16_a_btrans_buf(&out.buffer, &a.buffer, b, m, n, k);
        if let Some(bb) = bias {
            bias_add_f16_gpu(out, bb, 1, n);
        }
    }
}

/// Upload an arbitrary raw byte slice into a shared Metal buffer.
pub fn upload_raw_bytes(bytes: &[u8]) -> Buffer {
    let backend = get_metal();
    let buf = backend.device.new_buffer(
        bytes.len().max(4) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    if !bytes.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.contents() as *mut u8, bytes.len());
        }
    }
    buf
}

/// Orthonormal block Walsh–Hadamard transform along the last dimension (`K`) of a
/// `bf16` `[m, k]` GPU tensor (`block_size` power of 2 in `2..=512`, `k % block_size == 0`).
pub fn fwht_block_f16_gpu(
    input: &GpuTensor,
    m: usize,
    k: usize,
    block_size: usize,
) -> GpuTensor {
    use metal::MTLSize;
    assert!(
        block_size >= 2 && block_size <= 512 && block_size.is_power_of_two(),
        "fwht_block_f16_gpu: block_size must be power of 2 in 2..=512, got {block_size}"
    );
    assert!(
        k.is_multiple_of(block_size),
        "fwht_block_f16_gpu: k={k} must be divisible by block_size={block_size}"
    );
    let out = GpuTensor::new_like(input, input.shape.clone());
    if m == 0 || k == 0 {
        return out;
    }
    let backend = get_metal();
    let ku = k as u32;
    let bsu = block_size as u32;
    let num_blocks = (k / block_size) as u32;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.fwht_block_bf16_pipe);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        enc.set_bytes(2, 4, &ku as *const _ as *const _);
        enc.set_bytes(3, 4, &bsu as *const _ as *const _);
        enc.set_bytes(4, 4, &num_blocks as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(num_blocks as u64, m as u64, 1),
            MTLSize::new(block_size as u64, 1, 1),
        );
    });
    out
}

/// Persistent GPU Compact WY Householder rotation `Q = I - Y T Y^T` (`Y: [d, k]`, `T: [k, k]`).
pub struct GpuCompactWy {
    pub y_bf16: Buffer,
    pub t_bf16: Buffer,
    pub k: usize,
}

impl GpuCompactWy {
    /// Upload a CPU [`klearu_accel::wy::CompactWy`] into BF16 Metal buffers (returns `None` if `k == 0`).
    pub fn from_cpu(wy: &klearu_accel::wy::CompactWy) -> Option<Self> {
        if wy.k == 0 {
            return None;
        }
        Some(Self {
            y_bf16: upload_f32_as_f16_buffer(&wy.y),
            t_bf16: upload_f32_as_f16_buffer(&wy.t),
            k: wy.k,
        })
    }
}

/// Persistent GPU linear weight in lossless `bf16`, quantized `Q8_0` / `Q4_0`,
/// `SVDQuant` (`SvdQ4_0`: rank-`r` BF16 outlier branch + Hadamard + `Q4_0`),
/// zero-LUT Leech $\Lambda_{24}$ (`Leech`: 1.667 or 2.667 bpw + optional SVD + optional WY),
/// or pure low-rank `LowRank` (`U_r V_r^T`, e.g. for Flux AdaLN projections).
pub enum GpuQuantWeight {
    Bf16(Buffer),
    Q8_0 {
        data: Buffer,
        scales: Buffer,
        wy: Option<GpuCompactWy>,
    },
    Q4_0 {
        data: Buffer,
        scales: Buffer,
        wy: Option<GpuCompactWy>,
    },
    SvdQ4_0 {
        data: Buffer,
        scales: Buffer,
        u_bf16: Buffer,
        v_bf16: Buffer,
        rank: usize,
        hadamard_block: usize,
        wy: Option<GpuCompactWy>,
    },
    Leech {
        codes: Buffer,
        scales: Buffer,
        bits: klearu_accel::leech::LeechBits,
        hadamard_block: usize,
        u_bf16: Option<Buffer>,
        v_bf16: Option<Buffer>,
        rank: usize,
        wy: Option<GpuCompactWy>,
    },
    LowRank {
        u_bf16: Buffer,
        v_bf16: Buffer,
        rank: usize,
    },
}

impl GpuQuantWeight {
    fn from_quantized_leech(q: crate::weight::quant::QuantizedLeech) -> Self {
        let hadamard_block = q.hadamard_block();
        let (u_bf16, v_bf16) = if q.rank > 0 {
            (
                Some(upload_f32_as_f16_buffer(&q.u)),
                Some(upload_f32_as_f16_buffer(&q.v)),
            )
        } else {
            (None, None)
        };
        let wy = q.wy.as_ref().and_then(GpuCompactWy::from_cpu);
        Self::Leech {
            codes: upload_raw_bytes(&q.codes),
            scales: upload_raw_bytes(&q.scales_bf16_bytes),
            bits: q.bits,
            hadamard_block,
            u_bf16,
            v_bf16,
            rank: q.rank,
            wy,
        }
    }

    /// Upload an `f32` `[out_f, in_f]` matrix using `quant` (falls back to `Bf16`
    /// automatically if `in_f` is not divisible by 32 or matrix is tiny).
    /// Respects `KLEARU_WEIGHT_QUANT_WY` for optional Compact WY outlier alignment.
    pub fn from_f32(
        weights: &[f32],
        out_f: usize,
        in_f: usize,
        quant: crate::weight::quant::WeightQuant,
    ) -> Self {
        use crate::weight::quant::{
            fit_and_apply_wy_right, quantize_f32_to_leech, quantize_f32_to_q4_0,
            quantize_f32_to_q8_0, quantize_f32_to_svd_q4_0_with_wy, WeightQuant,
        };
        if !quant.applies_to(out_f, in_f) {
            return Self::Bf16(upload_f32_as_f16_buffer(weights));
        }
        let wy_rank = WeightQuant::wy_rank_from_env();
        match quant {
            WeightQuant::Bf16 => Self::Bf16(upload_f32_as_f16_buffer(weights)),
            WeightQuant::Q8_0 => {
                if wy_rank > 0 {
                    let (rot, wy) = fit_and_apply_wy_right(weights, out_f, in_f, wy_rank);
                    let q = quantize_f32_to_q8_0(&rot, out_f, in_f);
                    Self::Q8_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: wy.as_ref().and_then(GpuCompactWy::from_cpu),
                    }
                } else {
                    let q = quantize_f32_to_q8_0(weights, out_f, in_f);
                    Self::Q8_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: None,
                    }
                }
            }
            WeightQuant::Q4_0 | WeightQuant::E8Bit3 => {
                if wy_rank > 0 {
                    let (rot, wy) = fit_and_apply_wy_right(weights, out_f, in_f, wy_rank);
                    let q = quantize_f32_to_q4_0(&rot, out_f, in_f);
                    Self::Q4_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: wy.as_ref().and_then(GpuCompactWy::from_cpu),
                    }
                } else {
                    let q = quantize_f32_to_q4_0(weights, out_f, in_f);
                    Self::Q4_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: None,
                    }
                }
            }
            WeightQuant::SvdQ4_0 { rank } | WeightQuant::SvdE8 { rank } => {
                let q = quantize_f32_to_svd_q4_0_with_wy(weights, out_f, in_f, rank, None, wy_rank);
                Self::SvdQ4_0 {
                    data: upload_raw_bytes(&q.q4.data),
                    scales: upload_raw_bytes(&q.q4.scales_f16_bytes),
                    u_bf16: upload_f32_as_f16_buffer(&q.u),
                    v_bf16: upload_f32_as_f16_buffer(&q.v),
                    rank: q.rank,
                    hadamard_block: q.hadamard_block,
                    wy: q.wy.as_ref().and_then(GpuCompactWy::from_cpu),
                }
            }
            WeightQuant::Leech1_5 => Self::from_quantized_leech(quantize_f32_to_leech(
                weights,
                out_f,
                in_f,
                klearu_accel::leech::LeechBits::Bit1_5,
                0,
                wy_rank,
            )),
            WeightQuant::Leech2_5 => Self::from_quantized_leech(quantize_f32_to_leech(
                weights,
                out_f,
                in_f,
                klearu_accel::leech::LeechBits::Bit2_5,
                0,
                wy_rank,
            )),
            WeightQuant::SvdLeech { rank, bits } => Self::from_quantized_leech(
                quantize_f32_to_leech(weights, out_f, in_f, bits, rank, wy_rank),
            ),
        }
    }

    /// Upload raw little-endian `bf16` bytes `[out_f, in_f]` directly into `Bf16`,
    /// `Q8_0`, `Q4_0`, `SvdQ4_0`, or `Leech` GPU buffers.
    /// Respects `KLEARU_WEIGHT_QUANT_WY` for optional Compact WY outlier alignment.
    pub fn from_bf16_bytes(
        bytes: &[u8],
        out_f: usize,
        in_f: usize,
        quant: crate::weight::quant::WeightQuant,
    ) -> Self {
        use crate::weight::quant::{
            bf16_bytes_to_f32_par, fit_and_apply_wy_right, quantize_bf16_bytes_to_leech,
            quantize_bf16_bytes_to_q4_0, quantize_bf16_bytes_to_q8_0,
            quantize_bf16_bytes_to_svd_q4_0_with_wy, quantize_f32_to_q4_0, quantize_f32_to_q8_0,
            WeightQuant,
        };
        if !quant.applies_to(out_f, in_f) {
            return Self::Bf16(upload_bf16_bytes(bytes));
        }
        let wy_rank = WeightQuant::wy_rank_from_env();
        match quant {
            WeightQuant::Bf16 => Self::Bf16(upload_bf16_bytes(bytes)),
            WeightQuant::Q8_0 => {
                if wy_rank > 0 {
                    let f32_w = bf16_bytes_to_f32_par(bytes, out_f, in_f);
                    let (rot, wy) = fit_and_apply_wy_right(&f32_w, out_f, in_f, wy_rank);
                    let q = quantize_f32_to_q8_0(&rot, out_f, in_f);
                    Self::Q8_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: wy.as_ref().and_then(GpuCompactWy::from_cpu),
                    }
                } else {
                    let q = quantize_bf16_bytes_to_q8_0(bytes, out_f, in_f);
                    Self::Q8_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: None,
                    }
                }
            }
            WeightQuant::Q4_0 | WeightQuant::E8Bit3 => {
                if wy_rank > 0 {
                    let f32_w = bf16_bytes_to_f32_par(bytes, out_f, in_f);
                    let (rot, wy) = fit_and_apply_wy_right(&f32_w, out_f, in_f, wy_rank);
                    let q = quantize_f32_to_q4_0(&rot, out_f, in_f);
                    Self::Q4_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: wy.as_ref().and_then(GpuCompactWy::from_cpu),
                    }
                } else {
                    let q = quantize_bf16_bytes_to_q4_0(bytes, out_f, in_f);
                    Self::Q4_0 {
                        data: upload_raw_bytes(&q.data),
                        scales: upload_raw_bytes(&q.scales_f16_bytes),
                        wy: None,
                    }
                }
            }
            WeightQuant::SvdQ4_0 { rank } | WeightQuant::SvdE8 { rank } => {
                let q = quantize_bf16_bytes_to_svd_q4_0_with_wy(bytes, out_f, in_f, rank, wy_rank);
                Self::SvdQ4_0 {
                    data: upload_raw_bytes(&q.q4.data),
                    scales: upload_raw_bytes(&q.q4.scales_f16_bytes),
                    u_bf16: upload_f32_as_f16_buffer(&q.u),
                    v_bf16: upload_f32_as_f16_buffer(&q.v),
                    rank: q.rank,
                    hadamard_block: q.hadamard_block,
                    wy: q.wy.as_ref().and_then(GpuCompactWy::from_cpu),
                }
            }
            WeightQuant::Leech1_5 => Self::from_quantized_leech(quantize_bf16_bytes_to_leech(
                bytes,
                out_f,
                in_f,
                klearu_accel::leech::LeechBits::Bit1_5,
                0,
                wy_rank,
            )),
            WeightQuant::Leech2_5 => Self::from_quantized_leech(quantize_bf16_bytes_to_leech(
                bytes,
                out_f,
                in_f,
                klearu_accel::leech::LeechBits::Bit2_5,
                0,
                wy_rank,
            )),
            WeightQuant::SvdLeech { rank, bits } => Self::from_quantized_leech(
                quantize_bf16_bytes_to_leech(bytes, out_f, in_f, bits, rank, wy_rank),
            ),
        }
    }

    /// Factorize an `f32` `[out_f, in_f]` matrix into pure low-rank BF16 `U[out_f, r] @ V[r, in_f]`
    /// (ideal for Flux's 6.5 GB AdaLN modulation linears!). Falls back to `Bf16` if rank doesn't save params.
    pub fn from_low_rank_f32(weights: &[f32], out_f: usize, in_f: usize, rank: usize) -> Self {
        let r = rank.min(out_f).min(in_f);
        if r == 0 || (out_f + in_f) * r >= out_f * in_f {
            return Self::Bf16(upload_f32_as_f16_buffer(weights));
        }
        let (u, v, actual_r) =
            crate::weight::quant::randomized_low_rank_uv(weights, out_f, in_f, r, 2);
        Self::LowRank {
            u_bf16: upload_f32_as_f16_buffer(&u),
            v_bf16: upload_f32_as_f16_buffer(&v),
            rank: actual_r,
        }
    }

    /// Factorize raw `bf16` bytes `[out_f, in_f]` into pure low-rank BF16 `U @ V`.
    pub fn from_low_rank_bf16_bytes(
        bytes: &[u8],
        out_f: usize,
        in_f: usize,
        rank: usize,
    ) -> Self {
        let r = rank.min(out_f).min(in_f);
        if r == 0 || (out_f + in_f) * r >= out_f * in_f {
            return Self::Bf16(upload_bf16_bytes(bytes));
        }
        let mut f32_w = vec![0.0f32; out_f * in_f];
        for i in 0..out_f * in_f {
            f32_w[i] = half::bf16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]).to_f32();
        }
        Self::from_low_rank_f32(&f32_w, out_f, in_f, r)
    }

    #[inline]
    pub fn is_quantized(&self) -> bool {
        !matches!(self, Self::Bf16(_))
    }
}

/// Apply optional Hadamard (`X -> X H`) followed by optional Compact WY (`X -> X Q`) to activations,
/// matching the weight-quantization order `W' = (W H) Q` so `(X H Q) (W H Q)^T = X W^T`.
fn apply_quant_input_rotations(
    a: &GpuTensor,
    m: usize,
    k: usize,
    wy: Option<&GpuCompactWy>,
    hadamard_block: usize,
) -> Option<GpuTensor> {
    let mut cur: Option<GpuTensor> = None;
    if hadamard_block > 1 {
        cur = Some(fwht_block_f16_gpu(a, m, k, hadamard_block));
    }
    if let Some(wy_op) = wy {
        if wy_op.k > 0 {
            let src = cur.as_ref().unwrap_or(a);
            let y_t = GpuTensor::from_buffer(wy_op.y_bf16.clone(), vec![k, wy_op.k], src.dtype);
            let t_t =
                GpuTensor::from_buffer(wy_op.t_bf16.clone(), vec![wy_op.k, wy_op.k], src.dtype);
            cur = Some(compact_wy_apply_inverse_f16_gpu(src, &y_t, &t_t, m, k, wy_op.k));
        }
    }
    cur
}

/// `out[m, n] = [out +] a[m, k] * weight[n, k]^T [+ bias[n]]` for any
/// [`GpuQuantWeight`] (`Bf16`, `Q8_0`, `Q4_0`, `SvdQ4_0`, `Leech`, or `LowRank`) with fused bias & residual add.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_quant_epilogue_gpu(
    out: &mut GpuTensor,
    a: &GpuTensor,
    weight: &GpuQuantWeight,
    bias: Option<&Buffer>,
    add_to_out: bool,
    m: usize,
    n: usize,
    k: usize,
) {
    use metal::MTLSize;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let a_rot_holder: Option<GpuTensor>;
    let mut svd_branch: Option<(&Buffer, &Buffer, usize)> = None;
    let (is_q4, b_data, b_scales) = match weight {
        GpuQuantWeight::Bf16(buf) => {
            sgemm_f16_a_btrans_epilogue_gpu(out, a, buf, bias, add_to_out, m, n, k);
            return;
        }
        GpuQuantWeight::LowRank { u_bf16, v_bf16, rank } => {
            let r = *rank;
            let mut tmp = GpuTensor::new_like(a, vec![m, r]);
            sgemm_f16_a_btrans_epilogue_gpu(&mut tmp, a, v_bf16, None, false, m, r, k);
            sgemm_f16_a_btrans_epilogue_gpu(out, &tmp, u_bf16, bias, add_to_out, m, n, r);
            return;
        }
        GpuQuantWeight::Leech {
            codes,
            scales,
            bits,
            hadamard_block,
            u_bf16,
            v_bf16,
            rank,
            wy,
        } => {
            let rot_holder = apply_quant_input_rotations(a, m, k, wy.as_ref(), *hadamard_block);
            let a_q = rot_holder.as_ref().unwrap_or(a);
            let backend = get_metal();
            let bias_bind = bias.unwrap_or(&a_q.buffer);
            let is_2_5 = matches!(bits, klearu_accel::leech::LeechBits::Bit2_5) as u32;
            let flags: u32 = is_2_5
                | ((bias.is_some() as u32) << 1)
                | ((add_to_out as u32) << 2);
            let (nu, ku) = (n as u32, k as u32);
            if m <= 8 {
                let mu = m as u32;
                let grid_x = n.div_ceil(8) as u64;
                with_compute_encoder(|enc| {
                    enc.set_compute_pipeline_state(&backend.gemv_leech_bf16_pipe);
                    enc.set_buffer(0, Some(&a_q.buffer), 0);
                    enc.set_buffer(1, Some(codes), 0);
                    enc.set_buffer(2, Some(scales), 0);
                    enc.set_buffer(3, Some(&out.buffer), 0);
                    enc.set_bytes(4, 4, &mu as *const _ as *const _);
                    enc.set_bytes(5, 4, &nu as *const _ as *const _);
                    enc.set_bytes(6, 4, &ku as *const _ as *const _);
                    enc.set_bytes(7, 4, &flags as *const _ as *const _);
                    enc.set_buffer(8, Some(bias_bind), 0);
                    enc.dispatch_thread_groups(MTLSize::new(grid_x, 1, 1), MTLSize::new(256, 1, 1));
                });
            } else {
                let mut start = 0usize;
                while start < m {
                    let rows = NATIVE_GEMM_MAX_ROWS.min(m - start);
                    let a_off = start * k * 2;
                    let c_off = start * n * 2;
                    let mu = rows as u32;
                    with_compute_encoder(|enc| {
                        enc.set_compute_pipeline_state(&backend.sgemm_leech_bf16_pipe);
                        enc.set_buffer(0, Some(&a_q.buffer), a_off as u64);
                        enc.set_buffer(1, Some(codes), 0);
                        enc.set_buffer(2, Some(scales), 0);
                        enc.set_buffer(3, Some(&out.buffer), c_off as u64);
                        enc.set_bytes(4, 4, &mu as *const _ as *const _);
                        enc.set_bytes(5, 4, &nu as *const _ as *const _);
                        enc.set_bytes(6, 4, &ku as *const _ as *const _);
                        enc.set_bytes(7, 4, &flags as *const _ as *const _);
                        enc.set_buffer(8, Some(bias_bind), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(n.div_ceil(32) as u64, rows.div_ceil(32) as u64, 1),
                            MTLSize::new(16, 16, 1),
                        );
                    });
                    start += rows;
                }
            }
            if *rank > 0 {
                if let (Some(u_b), Some(v_b)) = (u_bf16.as_ref(), v_bf16.as_ref()) {
                    let mut tmp = GpuTensor::new_like(a, vec![m, *rank]);
                    sgemm_f16_a_btrans_epilogue_gpu(&mut tmp, a, v_b, None, false, m, *rank, k);
                    sgemm_f16_a_btrans_epilogue_gpu(out, &tmp, u_b, None, true, m, n, *rank);
                }
            }
            return;
        }
        GpuQuantWeight::Q8_0 { data, scales, wy } => {
            a_rot_holder = apply_quant_input_rotations(a, m, k, wy.as_ref(), 1);
            (false, data, scales)
        }
        GpuQuantWeight::Q4_0 { data, scales, wy } => {
            a_rot_holder = apply_quant_input_rotations(a, m, k, wy.as_ref(), 1);
            (true, data, scales)
        }
        GpuQuantWeight::SvdQ4_0 {
            data,
            scales,
            u_bf16,
            v_bf16,
            rank,
            hadamard_block,
            wy,
        } => {
            a_rot_holder = apply_quant_input_rotations(a, m, k, wy.as_ref(), *hadamard_block);
            if *rank > 0 {
                svd_branch = Some((u_bf16, v_bf16, *rank));
            }
            (true, data, scales)
        }
    };
    let a_q = a_rot_holder.as_ref().unwrap_or(a);
    debug_assert!(k.is_multiple_of(32), "quantized GEMM requires K % 32 == 0, got {k}");
    let backend = get_metal();
    let bias_bind = bias.unwrap_or(&a_q.buffer);

    if m <= 8 {
        let pipe = match (is_q4, bias.is_some(), add_to_out) {
            (false, false, false) => &backend.gemv_q8_0_nt_pipe,
            (false, true,  false) => &backend.gemv_q8_0_nt_bias_pipe,
            (false, false, true)  => &backend.gemv_q8_0_nt_add_pipe,
            (false, true,  true)  => &backend.gemv_q8_0_nt_bias_add_pipe,
            (true,  false, false) => &backend.gemv_q4_0_nt_pipe,
            (true,  true,  false) => &backend.gemv_q4_0_nt_bias_pipe,
            (true,  false, true)  => &backend.gemv_q4_0_nt_add_pipe,
            (true,  true,  true)  => &backend.gemv_q4_0_nt_bias_add_pipe,
        };
        let (mu, nu, ku) = (m as u32, n as u32, k as u32);
        let grid_x = n.div_ceil(8) as u64;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(&a_q.buffer), 0);
            enc.set_buffer(1, Some(b_data), 0);
            enc.set_buffer(2, Some(b_scales), 0);
            enc.set_buffer(3, Some(&out.buffer), 0);
            enc.set_bytes(4, 4, &mu as *const _ as *const _);
            enc.set_bytes(5, 4, &nu as *const _ as *const _);
            enc.set_bytes(6, 4, &ku as *const _ as *const _);
            enc.set_buffer(7, Some(bias_bind), 0);
            enc.dispatch_thread_groups(MTLSize::new(grid_x, 1, 1), MTLSize::new(256, 1, 1));
        });
        if let Some((u_bf16, v_bf16, r)) = svd_branch {
            let mut tmp = GpuTensor::new_like(a, vec![m, r]);
            sgemm_f16_a_btrans_epilogue_gpu(&mut tmp, a, v_bf16, None, false, m, r, k);
            sgemm_f16_a_btrans_epilogue_gpu(out, &tmp, u_bf16, None, true, m, n, r);
        }
        return;
    }

    let use_f32 = USE_F32_SGEMM.with(|c| c.get()) || USE_BF16_GEMM.with(|c| c.get());
    let (pipe, tpg) = match (use_f32, is_q4, bias.is_some(), add_to_out) {
        (false, false, false, false) => (&backend.sgemm_q8_0_h16_nt_pipe,          128u64),
        (false, false, true,  false) => (&backend.sgemm_q8_0_h16_nt_bias_pipe,     128u64),
        (false, false, false, true)  => (&backend.sgemm_q8_0_h16_nt_add_pipe,      128u64),
        (false, false, true,  true)  => (&backend.sgemm_q8_0_h16_nt_bias_add_pipe, 128u64),
        (false, true,  false, false) => (&backend.sgemm_q4_0_h16_nt_pipe,          128u64),
        (false, true,  true,  false) => (&backend.sgemm_q4_0_h16_nt_bias_pipe,     128u64),
        (false, true,  false, true)  => (&backend.sgemm_q4_0_h16_nt_add_pipe,      128u64),
        (false, true,  true,  true)  => (&backend.sgemm_q4_0_h16_nt_bias_add_pipe, 128u64),
        (true,  false, false, false) => (&backend.sgemm_q8_0_f32_nt_pipe,          256u64),
        (true,  false, true,  false) => (&backend.sgemm_q8_0_f32_nt_bias_pipe,     256u64),
        (true,  false, false, true)  => (&backend.sgemm_q8_0_f32_nt_add_pipe,      256u64),
        (true,  false, true,  true)  => (&backend.sgemm_q8_0_f32_nt_bias_add_pipe, 256u64),
        (true,  true,  false, false) => (&backend.sgemm_q4_0_f32_nt_pipe,          256u64),
        (true,  true,  true,  false) => (&backend.sgemm_q4_0_f32_nt_bias_pipe,     256u64),
        (true,  true,  false, true)  => (&backend.sgemm_q4_0_f32_nt_add_pipe,      256u64),
        (true,  true,  true,  true)  => (&backend.sgemm_q4_0_f32_nt_bias_add_pipe, 256u64),
    };
    let (nu, ku) = (n as u32, k as u32);
    let mut start = 0usize;
    while start < m {
        let rows = NATIVE_GEMM_MAX_ROWS.min(m - start);
        let a_off = start * k * 2;
        let c_off = start * n * 2;
        let align_ok: u32 = if (a_off & 15) == 0 { 1 } else { 0 };
        let mu = rows as u32;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(&a_q.buffer), a_off as u64);
            enc.set_buffer(1, Some(b_data), 0);
            enc.set_buffer(2, Some(b_scales), 0);
            enc.set_buffer(3, Some(&out.buffer), c_off as u64);
            enc.set_bytes(4, 4, &mu as *const _ as *const _);
            enc.set_bytes(5, 4, &nu as *const _ as *const _);
            enc.set_bytes(6, 4, &ku as *const _ as *const _);
            enc.set_bytes(7, 4, &align_ok as *const _ as *const _);
            enc.set_buffer(8, Some(bias_bind), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(64) as u64, rows.div_ceil(64) as u64, 1),
                MTLSize::new(tpg, 1, 1),
            );
        });
        start += rows;
    }
    if let Some((u_bf16, v_bf16, r)) = svd_branch {
        let mut tmp = GpuTensor::new_like(a, vec![m, r]);
        sgemm_f16_a_btrans_epilogue_gpu(&mut tmp, a, v_bf16, None, false, m, r, k);
        sgemm_f16_a_btrans_epilogue_gpu(out, &tmp, u_bf16, None, true, m, n, r);
    }
}

/// 3D-grid batched bf16 NT GEMM: `C[b] = A[b] * B[b]^T` for `b in 0..batch`.
#[allow(clippy::too_many_arguments)]
fn dispatch_batched_gemm_nt(
    out: &Buffer, a: &Buffer, b: &Buffer,
    batch: usize, m: usize, n: usize, k: usize,
    stride_a: usize, stride_b: usize, stride_c: usize,
    use_f32: bool,
) {
    use metal::MTLSize;
    let backend = get_metal();
    let (pipe, tpg) = if use_f32 {
        (&backend.sgemm_bf16_f32_nt_batched_pipe, 256u64)
    } else {
        (&backend.sgemm_bf16_h16_nt_batched_pipe, 128u64)
    };
    let params = BatchedGemmParamsRust {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        align_ok: 1,
        stride_a: stride_a as u64,
        stride_b: stride_b as u64,
        stride_c: stride_c as u64,
    };
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(b), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<BatchedGemmParamsRust>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(64) as u64, m.div_ceil(64) as u64, batch as u64),
            MTLSize::new(tpg, 1, 1),
        );
    });
}

/// Winograd F(2×2, 3×3) GPU convolution for 3×3 stride-1 pad-1 (bf16).
///
/// Cuts FLOPs by 2.25× vs im2col+GEMM, fuses bias + optional per-batch `temb[N, C_out]`
/// + optional NCHW `residual` into the output transform, and automatically strip-tiles
/// along H so even 1024×1024 VAE convs stay under ~256 MB scratch (vs 2.4–52.5 GB im2col).
#[allow(clippy::too_many_arguments)]
pub fn conv2d_winograd_f16_gpu(
    input: &GpuTensor,
    weight_f32: &[f32],
    bias: Option<&Buffer>,
    temb_nc: Option<&Buffer>,
    residual: Option<&GpuTensor>,
    n: usize, in_c: usize, h: usize, w: usize, out_c: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(input.dtype, GpuDtype::F16);
    let out = GpuTensor::new_f16(vec![n, out_c, h, w]);
    if n == 0 || h == 0 || w == 0 || in_c == 0 || out_c == 0 {
        return out;
    }

    let backend = get_metal();
    let u_buf = winograd_weight_bf16_buffer(weight_f32, out_c, in_c);
    let use_f32 = USE_F32_SGEMM.with(|c| c.get()) || USE_BF16_GEMM.with(|c| c.get());

    let n_th = h.div_ceil(2);
    let n_tw = w.div_ceil(2);
    let tiles_per_row = n * n_tw;

    // Strip-tile along H so V_buf and M_buf each stay <= 192 MB and P_strip <= 32768.
    // All SDXL UNet convs (32², 64², 128² N=2) fit in 1 strip; VAE 1024² runs in 8 strips.
    const MAX_WINO_BUF_BYTES: usize = 192 * 1024 * 1024;
    const MAX_WINO_P_STRIP: usize = 32_768;
    let max_c = in_c.max(out_c);
    let bytes_per_row = 16usize.saturating_mul(tiles_per_row).saturating_mul(max_c).saturating_mul(2);
    let strip_by_mem = (MAX_WINO_BUF_BYTES / bytes_per_row.max(1)).max(1);
    let strip_by_p = (MAX_WINO_P_STRIP / tiles_per_row.max(1)).max(1);
    let max_strip = strip_by_mem.min(strip_by_p).min(n_th).max(1);
    let n_strips = n_th.div_ceil(max_strip);
    let strip_cap = n_th.div_ceil(n_strips);

    let max_p = n * strip_cap * n_tw;
    let v_buf = acquire_buffer(16 * max_p * in_c * 2);
    let m_buf = acquire_buffer(16 * max_p * out_c * 2);

    let flags: u32 = (bias.is_some() as u32)
        | ((temb_nc.is_some() as u32) << 1)
        | ((residual.is_some() as u32) << 2);
    let bias_bind = bias.unwrap_or(&m_buf);
    let temb_bind = temb_nc.unwrap_or(&m_buf);
    let res_bind = residual.map(|r| &r.buffer).unwrap_or(&m_buf);

    let mut th_start = 0usize;
    while th_start < n_th {
        let n_th_strip = strip_cap.min(n_th - th_start);
        let p_strip = n * n_th_strip * n_tw;

        // 1. Input transform: NCHW -> V[16, P, C_in]
        let in_params = WinogradInParamsRust {
            n: n as u32,
            c_in: in_c as u32,
            h: h as u32,
            w: w as u32,
            n_tw: n_tw as u32,
            th_start: th_start as u32,
            n_th_strip: n_th_strip as u32,
        };
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.winograd_in_f16_pipe);
            enc.set_buffer(0, Some(&input.buffer), 0);
            enc.set_buffer(1, Some(&v_buf), 0);
            enc.set_bytes(
                2,
                std::mem::size_of::<WinogradInParamsRust>() as u64,
                &in_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(n_tw.div_ceil(8) as u64, in_c.div_ceil(32) as u64, (n * n_th_strip) as u64),
                MTLSize::new(128, 1, 1),
            );
        });

        // 2. 16-way batched GEMM: M[a] = V[a] * U[a]^T
        dispatch_batched_gemm_nt(
            &m_buf, &v_buf, &u_buf,
            16, p_strip, out_c, in_c,
            p_strip * in_c, out_c * in_c, p_strip * out_c,
            use_f32,
        );

        // 3. Output transform: M[16, P, C_out] -> NCHW (+ bias + temb + residual)
        let out_params = WinogradOutParamsRust {
            n: n as u32,
            c_out: out_c as u32,
            h: h as u32,
            w: w as u32,
            n_tw: n_tw as u32,
            th_start: th_start as u32,
            n_th_strip: n_th_strip as u32,
            flags,
        };
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.winograd_out_f16_pipe);
            enc.set_buffer(0, Some(&m_buf), 0);
            enc.set_buffer(1, Some(&out.buffer), 0);
            enc.set_buffer(2, Some(bias_bind), 0);
            enc.set_buffer(3, Some(temb_bind), 0);
            enc.set_buffer(4, Some(res_bind), 0);
            enc.set_bytes(
                5,
                std::mem::size_of::<WinogradOutParamsRust>() as u64,
                &out_params as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(n_tw.div_ceil(8) as u64, out_c.div_ceil(32) as u64, (n * n_th_strip) as u64),
                MTLSize::new(128, 1, 1),
            );
        });

        th_start += n_th_strip;
    }

    release_buffer(v_buf);
    release_buffer(m_buf);
    out
}

/// Zero-scratch direct 3×3 stride-1 pad-1 GPU convolution for small `out_c <= 16`
/// (VAE `conv_out 128->3 @ 1024×1024`, UNet `conv_out 320->4 @ 128×128`).
#[allow(clippy::too_many_arguments)]
pub fn conv2d_3x3_direct_f16_gpu(
    input: &GpuTensor,
    weight_buf: &Buffer,
    bias_buf: Option<&Buffer>,
    n: usize, in_c: usize, h: usize, w: usize, out_c: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(input.dtype, GpuDtype::F16);
    debug_assert!(out_c <= 16);
    let out = GpuTensor::new_f16(vec![n, out_c, h, w]);
    if n == 0 || h == 0 || w == 0 || in_c == 0 || out_c == 0 {
        return out;
    }
    let backend = get_metal();
    let params = DirectConv3x3ParamsRust {
        n: n as u32,
        in_c: in_c as u32,
        out_c: out_c as u32,
        h: h as u32,
        w: w as u32,
        has_bias: bias_buf.is_some() as u32,
    };
    let bias_bind = bias_buf.unwrap_or(weight_buf);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.conv2d_3x3_direct_f16_pipe);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(weight_buf), 0);
        enc.set_buffer(2, Some(bias_bind), 0);
        enc.set_buffer(3, Some(&out.buffer), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<DirectConv3x3ParamsRust>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new(w.div_ceil(16) as u64, h.div_ceil(16) as u64, n as u64),
            MTLSize::new(16, 16, 1),
        );
    });
    out
}

/// Native bf16-in / f32-accum / bf16-out hardware-MMA GEMM (`C = A * B^T`).
/// Runs at ~5.9 TF/s on Apple M1 Max with full fp32 dynamic range.
pub fn sgemm_bf16_btrans_gpu(out: &Buffer, a: &Buffer, b: &Buffer,
                             m: usize, n: usize, k: usize) {
    dispatch_native_gemm(out, 0, a, 0, b, 0, m, n, k, true, false, true);
}

/// Legacy MPS row chunk cap (only used when `KLEARU_USE_MPS_GEMM=1`).
const MPS_MAX_ROWS: usize = 4096;

/// `C[m,n] = A[m,k] * B[n,k]^T` — every `Linear` in the model.
///
/// Uses the native Apple7 hardware-MMA kernels by default (~5.9–7.3 TF/s, zero
/// scratch buffers, zero MPS 4 GiB / unfenced-chain bugs). Set
/// `KLEARU_USE_MPS_GEMM=1` or `set_use_mps_gemm(true)` to fall back to MPS.
pub fn sgemm_f16_a_btrans_buf(out: &Buffer, a: &Buffer, b: &Buffer,
                              m: usize, n: usize, k: usize) {
    if !use_mps_gemm() {
        let half_io = SGEMM_HALF_IO.with(|c| c.get());
        let use_f32 = USE_F32_SGEMM.with(|c| c.get()) || USE_BF16_GEMM.with(|c| c.get());
        dispatch_native_gemm(out, 0, a, 0, b, 0, m, n, k, true, half_io, use_f32);
        return;
    }
    let backend = get_metal();
    if m > MPS_MAX_ROWS {
        let rows = MPS_MAX_ROWS;
        let mut start = 0usize;
        loop {
            let last = start + rows >= m;
            let s0 = if last { m - rows } else { start };
            unsafe {
                dispatch_mps_matmul_bf16_via_f32_with_offsets(
                    backend,
                    a, s0 * k * 2,
                    b, 0,
                    out, s0 * n * 2,
                    rows, n, k,
                    false, true, n, k,
                );
            }
            if last { break; }
            start += rows;
        }
        return;
    }
    unsafe {
        dispatch_mps_matmul_bf16_via_f32(
            backend, a, b, out, m, n, k,
            false, true, n, k,
        );
    }
}

/// `C[m,n] = A[m,k] * B[k,n]` (untransposed B).
///
/// Uses the native Apple7 hardware-MMA kernels by default (~5.85–7.0 TF/s).
pub fn sgemm_f16_buf(out: &Buffer, a: &Buffer, b: &Buffer,
                     m: usize, n: usize, k: usize) {
    if !use_mps_gemm() {
        let half_io = SGEMM_HALF_IO.with(|c| c.get());
        let use_f32 = USE_F32_SGEMM.with(|c| c.get());
        dispatch_native_gemm(out, 0, a, 0, b, 0, m, n, k, false, half_io, use_f32);
        return;
    }
    let backend = get_metal();
    if m > MPS_MAX_ROWS {
        let rows = MPS_MAX_ROWS;
        let mut start = 0usize;
        loop {
            let last = start + rows >= m;
            let s0 = if last { m - rows } else { start };
            unsafe {
                dispatch_mps_matmul_bf16_via_f32_with_offsets(
                    backend,
                    a, s0 * k * 2,
                    b, 0,
                    out, s0 * n * 2,
                    rows, n, k,
                    false, false, k, n,
                );
            }
            if last { break; }
            start += rows;
        }
        return;
    }
    unsafe {
        dispatch_mps_matmul_bf16_via_f32(
            backend, a, b, out, m, n, k,
            false, false, k, n,
        );
    }
}

/// im2col on GPU: input fp16 buffer `[C_in × H_in × W_in]` (single batch)
/// → col fp16 buffer `[C_in*kH*kW × H_out*W_out]`. Used by `Conv2d::forward_gpu`.
pub fn im2col_f16_gpu(
    input_buf: &Buffer, col_buf: &Buffer,
    c_in: usize, h_in: usize, w_in: usize,
    kh: usize, kw: usize, stride: usize, pad: usize,
    h_out: usize, w_out: usize,
) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.im2col_f16_pipe);
        enc.set_buffer(0, Some(input_buf), 0);
        enc.set_buffer(1, Some(col_buf), 0);
        let c_in_u = c_in as u32;
        let h_in_u = h_in as u32;
        let w_in_u = w_in as u32;
        let kh_u = kh as u32;
        let kw_u = kw as u32;
        let stride_u = stride as u32;
        let pad_u = pad as u32;
        let h_out_u = h_out as u32;
        let w_out_u = w_out as u32;
        enc.set_bytes(2, 4, &c_in_u as *const _ as *const _);
        enc.set_bytes(3, 4, &h_in_u as *const _ as *const _);
        enc.set_bytes(4, 4, &w_in_u as *const _ as *const _);
        enc.set_bytes(5, 4, &kh_u as *const _ as *const _);
        enc.set_bytes(6, 4, &kw_u as *const _ as *const _);
        enc.set_bytes(7, 4, &stride_u as *const _ as *const _);
        enc.set_bytes(8, 4, &pad_u as *const _ as *const _);
        enc.set_bytes(9, 4, &h_out_u as *const _ as *const _);
        enc.set_bytes(10, 4, &w_out_u as *const _ as *const _);

        let hw_out = (h_out * w_out) as u64;
        let kk = (c_in * kh * kw) as u64;
        let group = MTLSize::new(16, 16, 1);
        let grid = MTLSize::new(hw_out, kk, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// im2col on GPU for a single batch element identified by `batch_idx`.
/// `input_buf` is the full `[N, C_in, H_in, W_in]` fp16 buffer; we offset
/// into it by `batch_idx * C_in * H_in * W_in` elements (× 2 bytes).
pub fn im2col_per_batch_dispatch(
    input_buf: &Buffer, batch_idx: usize, hw_in_per_batch: usize,
    col_buf: &Buffer,
    c_in: usize, h_in: usize, w_in: usize,
    kh: usize, kw: usize, stride: usize, pad: usize,
    h_out: usize, w_out: usize,
) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.im2col_f16_pipe);

        let input_offset_bytes = (batch_idx * c_in * hw_in_per_batch * 2) as u64;
        enc.set_buffer(0, Some(input_buf), input_offset_bytes);
        enc.set_buffer(1, Some(col_buf), 0);

        let c_in_u = c_in as u32;
        let h_in_u = h_in as u32;
        let w_in_u = w_in as u32;
        let kh_u = kh as u32;
        let kw_u = kw as u32;
        let stride_u = stride as u32;
        let pad_u = pad as u32;
        let h_out_u = h_out as u32;
        let w_out_u = w_out as u32;
        enc.set_bytes(2, 4, &c_in_u as *const _ as *const _);
        enc.set_bytes(3, 4, &h_in_u as *const _ as *const _);
        enc.set_bytes(4, 4, &w_in_u as *const _ as *const _);
        enc.set_bytes(5, 4, &kh_u as *const _ as *const _);
        enc.set_bytes(6, 4, &kw_u as *const _ as *const _);
        enc.set_bytes(7, 4, &stride_u as *const _ as *const _);
        enc.set_bytes(8, 4, &pad_u as *const _ as *const _);
        enc.set_bytes(9, 4, &h_out_u as *const _ as *const _);
        enc.set_bytes(10, 4, &w_out_u as *const _ as *const _);

        let hw_out = (h_out * w_out) as u64;
        let kk = (c_in * kh * kw) as u64;
        let group = MTLSize::new(16, 16, 1);
        let grid = MTLSize::new(hw_out, kk, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// MPSGraph-based 2D convolution. Replaces the per-batch im2col + MPS
/// matmul path with Apple's optimised conv kernel. Storage stays bf16
/// across layers; we cast bf16↔f16 around the MPSGraph call (MPSGraph
/// supports f16 natively but not bf16).
///
/// Graphs are cached per (weight_ptr, input shape, conv params). Per call
/// we wrap input/output buffers as MPSGraphTensorData and encode into the
/// shared command buffer.
///
/// Returns (output_buffer, h_out, w_out). Output is freshly allocated bf16.
/// Hand out a process-unique weight identity.
///
/// Used as the key for uploaded-weight caches. A pointer cannot serve: freed
/// allocations hand their address to the next one, and the cache then serves
/// the wrong weights to a same-shaped convolution.
pub fn next_weight_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Drop the uploaded copies of a weight tensor.
///
/// The flip side of `next_weight_id`: ids are unique per conv object, so a
/// caller that builds and drops convs (the VAE encoder builds one per encode)
/// would otherwise grow the upload caches without bound — hundreds of MB per
/// rebuild, never reclaimed. Called from `GpuCausalConv3d::drop`.
pub fn release_weight_id(id: u64) {
    let k = id as usize;
    MPSGRAPH_WEIGHT_HALF_CACHE.with_borrow_mut(|c| c.retain(|(i, _), _| *i != k));
    MPSGRAPH_WEIGHT_F32_CACHE.with_borrow_mut(|c| c.retain(|(i, _), _| *i != k));
    MPSGRAPH_WEIGHT_F16_CACHE.with_borrow_mut(|c| c.retain(|(i, _), _| *i != k));
}

pub fn mpsgraph_conv2d(
    input_bf16: &Buffer,
    weight_f32: &[f32],
    // Stable identity for `weight_f32`, from `next_weight_id`: constant for
    // the life of a weight tensor, never reused for a different one.
    weight_id: u64,
    n: usize, in_c: usize, h_in: usize, w_in: usize,
    out_c: usize, kh: usize, kw: usize,
    stride: usize, pad: usize,
) -> (Buffer, usize, usize) {
    // Drain per call. This path allocates several autoreleased MPSGraph
    // objects per convolution (the MPSGraphTensorData wrappers, plus anything
    // an evicted graph releases), and each holds a reference to its MTLBuffer.
    // With no pool they accumulate for the life of the process: the video
    // decoder leaked ~0.4 GB per frame at 128x192 and ~15 GB per frame at
    // 704x1280, which is what made full-length native decoding impossible.
    // `mpsgraph_sdpa_bf16_gpu` already wraps its graph work the same way.
    objc2::rc::autoreleasepool(|_| {
        mpsgraph_conv2d_inner(
            input_bf16, weight_f32, weight_id, n, in_c, h_in, w_in, out_c, kh, kw,
            stride, pad, false,
        )
    })
}

/// As [`mpsgraph_conv2d`], but the input and returned buffers hold IEEE f16
/// rather than bfloat16.
///
/// This is both more accurate and cheaper: MPSGraph already runs the
/// convolution in f16, so with half storage the bf16->f16 and f16->bf16 casts
/// around it disappear, and with them two roundings per convolution.
pub fn mpsgraph_conv2d_half(
    input_half: &Buffer,
    weight_f32: &[f32],
    // Stable identity for `weight_f32`, from `next_weight_id`: constant for
    // the life of a weight tensor, never reused for a different one.
    weight_id: u64,
    n: usize, in_c: usize, h_in: usize, w_in: usize,
    out_c: usize, kh: usize, kw: usize,
    stride: usize, pad: usize,
) -> (Buffer, usize, usize) {
    objc2::rc::autoreleasepool(|_| {
        mpsgraph_conv2d_inner(
            input_half, weight_f32, weight_id, n, in_c, h_in, w_in, out_c, kh, kw,
            stride, pad, true,
        )
    })
}

fn mpsgraph_conv2d_inner(
    input_bf16: &Buffer,
    weight_f32: &[f32],
    // Stable identity for `weight_f32`, from `next_weight_id`: constant for
    // the life of a weight tensor, never reused for a different one.
    weight_id: u64,
    n: usize, in_c: usize, h_in: usize, w_in: usize,
    out_c: usize, kh: usize, kw: usize,
    stride: usize, pad: usize,
    half_io: bool,
) -> (Buffer, usize, usize) {
    let h_out = (h_in + 2 * pad - kh) / stride + 1;
    let w_out = (w_in + 2 * pad - kw) / stride + 1;

    // Half storage is already the format MPSGraph wants, so the casts drop out.
    let f32_conv = !half_io && USE_F32_CONV.with(|c| c.get());
    let esz = if f32_conv { 4 } else { 2 };
    // Cast input bf16 → f16 (or f32) scratch.
    let input_elems = n * in_c * h_in * w_in;
    // `KLEARU_CONV_MAG=1` reports the peak magnitude entering the conv. The
    // cast below goes to IEEE f16, which saturates at 65504 while the bf16
    // input carries f32's exponent range — so anything above that becomes Inf
    // here and there is no other sign of it.
    static CONV_MAG: OnceLock<bool> = OnceLock::new();
    if *CONV_MAG.get_or_init(|| std::env::var_os("KLEARU_CONV_MAG").is_some()) {
        // Read the bf16 buffer directly. Wrapping it in a GpuTensor would need
        // a retained clone and a matching leak to avoid a double free, which is
        // not worth it for a diagnostic.
        flush();
        let mut mx = 0.0f32;
        let mut over = 0usize;
        unsafe {
            let p = input_bf16.contents() as *const half::bf16;
            for i in 0..input_elems {
                let v = f32::from(*p.add(i));
                if v.is_finite() {
                    mx = mx.max(v.abs());
                    if v.abs() > 65504.0 {
                        over += 1;
                    }
                }
            }
        }
        if mx > 1000.0 || over > 0 {
            println!("[conv] in_c={in_c} {h_in}x{w_in}: max|in|={mx:.4e} over_f16_max={over}");
        }
    }
    let input_f16 = if half_io {
        input_bf16.clone()
    } else {
        let b = acquire_buffer(input_elems * esz);
        if f32_conv {
            cast_bf16_to_f32_buf(input_bf16, &b, input_elems);
        } else {
            cast_bf16_to_half_buf(input_bf16, &b, input_elems);
        }
        b
    };

    let weight_elems = out_c * in_c * kh * kw;
    let weight_f16 = if half_io {
        // Upload from f32 straight to half. Going via the bf16 cache would
        // throw away two mantissa bits before the convolution even starts.
        mpsgraph_weight_half_cached(weight_f32, weight_id)
    } else if f32_conv {
        // Upload the f32 weights directly rather than round-tripping through
        // bf16 — the whole point of this path is to stop discarding mantissa.
        mpsgraph_weight_f32_cached(weight_f32, weight_id)
    } else {
        // Only upload the bf16 cache entry when this bf16→f16 branch actually runs.
        let weight_bf16 = weight_f16_buffer(weight_f32);
        mpsgraph_weight_f16_cached(&weight_bf16, weight_id, weight_elems)
    };

    // Output buffer.
    let out_elems = n * out_c * h_out * w_out;
    let output_f16 = acquire_buffer(out_elems * esz);

    // Shapes only: weights enter the graph as a placeholder, fed per call.
    let key = ConvGraphKey {
        n, in_c, h_in, w_in, out_c, kh, kw, stride, pad,
        f32_compute: f32_conv,
    };

    unsafe {
        encode_mpsgraph_conv(key, &input_f16, &weight_f16, &output_f16, h_out, w_out);
    }

    if half_io {
        // The graph already wrote IEEE f16; hand it straight back.
        return (output_f16, h_out, w_out);
    }

    // Cast output f16 → bf16.
    let output_bf16 = acquire_buffer(out_elems * 2);
    if f32_conv {
        cast_f32_to_bf16_buf(&output_f16, &output_bf16, out_elems);
    } else {
        cast_half_to_bf16_buf(&output_f16, &output_bf16, out_elems);
    }

    release_buffer(input_f16);
    release_buffer(output_f16);

    (output_bf16, h_out, w_out)
}

thread_local! {
    static MPSGRAPH_WEIGHT_F16_CACHE: std::cell::RefCell<HashMap<(usize, usize), Buffer>>
        = std::cell::RefCell::new(HashMap::new());
}

thread_local! {
    static MPSGRAPH_WEIGHT_F32_CACHE: std::cell::RefCell<HashMap<(usize, usize), Buffer>>
        = std::cell::RefCell::new(HashMap::new());
}

/// Weights uploaded as IEEE f16 for the half convolution path.
fn mpsgraph_weight_half_cached(weight_f32: &[f32], weight_id: u64) -> Buffer {
    use half::slice::HalfFloatSliceExt;
    // Keyed by an explicit id, never by the slice's address.
    //
    // An address is not an identity: a freed weight `Vec` releases it, and the
    // next allocation of the same size can land there. Keying on the pointer
    // then returns a buffer holding *different weights* — the convolution runs
    // happily and produces confident nonsense. Adding the length to the key is
    // not enough, because the collision that bites is precisely a same-shaped
    // conv reusing a freed address. Callers that keep their weights alive for
    // the process (the decoder) never noticed; anything that rebuilds conv
    // objects, like the encoder, hit it immediately.
    let key = (weight_id as usize, weight_f32.len());
    MPSGRAPH_WEIGHT_HALF_CACHE.with_borrow_mut(|cache| {
        if let Some(b) = cache.get(&key) {
            return b.clone();
        }
        let backend = get_metal();
        let buf = backend.device.new_buffer(
            (weight_f32.len() * 2).max(16) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        PEAK_ALLOCATED.fetch_max(backend.device.current_allocated_size(), std::sync::atomic::Ordering::Relaxed);
        unsafe {
            let dst: *mut half::f16 = buf.contents() as *mut half::f16;
            let dst_slice: &mut [half::f16] =
                std::slice::from_raw_parts_mut(dst, weight_f32.len());
            dst_slice.convert_from_f32_slice(weight_f32);
        }
        let h = buf.clone();
        cache.insert(key, buf);
        h
    })
}

thread_local! {
    static MPSGRAPH_WEIGHT_HALF_CACHE: std::cell::RefCell<HashMap<(usize, usize), Buffer>>
        = std::cell::RefCell::new(HashMap::new());
}

/// Weights uploaded as f32 for the f32 convolution path, cached for the process
/// lifetime and keyed by weight id like its f16 counterpart.
fn mpsgraph_weight_f32_cached(weight_f32: &[f32], weight_id: u64) -> Buffer {
    let key = (weight_id as usize, weight_f32.len());
    MPSGRAPH_WEIGHT_F32_CACHE.with_borrow_mut(|cache| {
        if let Some(b) = cache.get(&key) {
            return b.clone();
        }
        let bytes = (weight_f32.len() * 4).max(16);
        let backend = get_metal();
        let buf = backend.device.new_buffer(
            bytes as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        PEAK_ALLOCATED.fetch_max(backend.device.current_allocated_size(), std::sync::atomic::Ordering::Relaxed);
        unsafe {
            std::ptr::copy_nonoverlapping(
                weight_f32.as_ptr(),
                buf.contents() as *mut f32,
                weight_f32.len(),
            );
        }
        let h = buf.clone();
        cache.insert(key, buf);
        h
    })
}

/// One-time conversion of a bf16 weight buffer to a f16 buffer that lives
/// for the process lifetime. Keyed by source CPU pointer.
fn mpsgraph_weight_f16_cached(bf16_buf: &Buffer, weight_id: u64, n_elements: usize) -> Buffer {
    // See `mpsgraph_weight_half_cached`: keyed by id, not address.
    let key = (weight_id as usize, n_elements);
    MPSGRAPH_WEIGHT_F16_CACHE.with_borrow_mut(|cache| {
        if let Some(b) = cache.get(&key) {
            return b.clone();
        }
        let f16 = acquire_buffer(n_elements * 2);
        cast_bf16_to_half_buf(bf16_buf, &f16, n_elements);
        // Block here once to ensure cast completes before first use. Subsequent
        // hits never block.
        flush();
        let h = f16.clone();
        cache.insert(key, f16);
        h
    })
}

unsafe fn encode_mpsgraph_conv(
    key: ConvGraphKey,
    input_buf: &Buffer,
    weight_buf: &Buffer,
    output_buf: &Buffer,
    h_out: usize,
    w_out: usize,
) {
    use metal::foreign_types::ForeignType;

    let this_gen = CONV_GRAPH_GEN.with(|c| c.get());
    let cached = CONV_GRAPH_CACHE.with_borrow_mut(|cache| {
        if let Some(c) = cache.get_mut(&key) {
            // Existing cached pointers are valid (objc retain count maintained).
            // Stamp the generation so `conv_graph_end_generation` keeps it.
            c.gen = this_gen;
            (c.graph, c.input_tensor, c.weight_tensor, c.output_tensor)
        } else {
            // Cache miss — build the graph. Catch exceptions so we report
            // the actual NSException reason rather than the opaque "Rust
            // cannot catch foreign exceptions" abort.
            static CONV_KEYS: OnceLock<bool> = OnceLock::new();
            if *CONV_KEYS.get_or_init(|| std::env::var_os("KLEARU_CONV_KEYS").is_some()) {
                println!(
                    "[convkey] n={} in_c={} h={} w={} out_c={} k={}x{} s={} p={}",
                    key.n, key.in_c, key.h_in, key.w_in,
                    key.out_c, key.kh, key.kw, key.stride, key.pad
                );
            }
            let built = match objc2::exception::catch(std::panic::AssertUnwindSafe(|| {
                build_conv_graph(key, h_out, w_out)
            })) {
                Ok(g) => g,
                Err(exc) => {
                    if let Some(exc) = exc {
                        let reason: *mut AnyObject = msg_send![exc.as_ref() as *const _ as *mut AnyObject, reason];
                        let utf8: *const std::os::raw::c_char = msg_send![reason, UTF8String];
                        if !utf8.is_null() {
                            let cstr = std::ffi::CStr::from_ptr(utf8);
                            eprintln!("MPSGraph build_conv_graph threw: {}", cstr.to_string_lossy());
                            eprintln!("  shape: n={} in_c={} h_in={} w_in={} out_c={} kh={} kw={} stride={} pad={}",
                                key.n, key.in_c, key.h_in, key.w_in, key.out_c, key.kh, key.kw, key.stride, key.pad);
                        }
                    }
                    panic!("MPSGraph build failed");
                }
            };
            let result = (built.graph, built.input_tensor, built.weight_tensor, built.output_tensor);
            let mut built = built;
            built.gen = this_gen;
            cache.insert(key, built);
            result
        }
    });
    let (graph, input_tensor, weight_tensor, output_tensor) = cached;

    // Wrap input and weight buffers as MPSGraphTensorData. Wrap output too —
    // MPSGraph writes directly into our pre-allocated output buffer.
    let nsnumber_cls = AnyClass::get("NSNumber").unwrap();
    let make_shape = |dims: &[usize]| -> *mut AnyObject {
        let arr_cls = AnyClass::get("NSMutableArray").unwrap();
        let arr: *mut AnyObject = msg_send![arr_cls, arrayWithCapacity: dims.len()];
        for &d in dims {
            let n: *mut AnyObject = msg_send![nsnumber_cls, numberWithUnsignedLongLong: d as u64];
            let _: () = msg_send![arr, addObject: n];
        }
        arr
    };

    let input_shape = make_shape(&[key.n, key.in_c, key.h_in, key.w_in]);
    let weight_shape = make_shape(&[key.out_c, key.in_c, key.kh, key.kw]);
    let output_shape = make_shape(&[key.n, key.out_c, h_out, w_out]);

    let tensor_data_cls = AnyClass::get("MPSGraphTensorData").unwrap();
    let input_buf_ptr: *mut AnyObject = ForeignType::as_ptr(input_buf) as *mut AnyObject;
    let weight_buf_ptr: *mut AnyObject = ForeignType::as_ptr(weight_buf) as *mut AnyObject;
    let output_buf_ptr: *mut AnyObject = ForeignType::as_ptr(output_buf) as *mut AnyObject;

    let dt = if key.f32_compute { MPS_DATA_TYPE_FLOAT32 } else { MPS_DATA_TYPE_FLOAT16 };
    let input_data: *mut AnyObject = msg_send![tensor_data_cls, alloc];
    let input_data: *mut AnyObject = msg_send![input_data,
        initWithMTLBuffer: input_buf_ptr
        shape: input_shape
        dataType: dt];

    let weight_data: *mut AnyObject = msg_send![tensor_data_cls, alloc];
    let weight_data: *mut AnyObject = msg_send![weight_data,
        initWithMTLBuffer: weight_buf_ptr
        shape: weight_shape
        dataType: dt];

    let output_data: *mut AnyObject = msg_send![tensor_data_cls, alloc];
    let output_data: *mut AnyObject = msg_send![output_data,
        initWithMTLBuffer: output_buf_ptr
        shape: output_shape
        dataType: dt];

    // Build feeds dict: { input_tensor: input_data, weight_tensor: weight_data }
    let dict_cls = AnyClass::get("NSMutableDictionary").unwrap();
    let feeds: *mut AnyObject = msg_send![dict_cls, dictionaryWithCapacity: 2usize];
    let _: () = msg_send![feeds, setObject: input_data forKey: input_tensor];
    let _: () = msg_send![feeds, setObject: weight_data forKey: weight_tensor];

    // Results dict: { output_tensor: output_data }
    let results: *mut AnyObject = msg_send![dict_cls, dictionaryWithCapacity: 1usize];
    let _: () = msg_send![results, setObject: output_data forKey: output_tensor];

    // MPSCommandBuffer self-rotates its underlying MTL buffer (kernels can
    // call commit on the inner buffer and the wrapper allocates a fresh
    // one). Sharing the batched CURRENT_CMD does not work because the
    // wrapper's commit collides with `flush()`'s commit. Mint a dedicated
    // MPSCommandBuffer from the queue, encode + commit + wait synchronously,
    // and let the normal batch resume after.
    //
    // Opt-in via KLEARU_MPSGRAPH_CONV. The default sgemm-based conv path
    // is generally faster.
    flush();
    let backend = get_metal();
    let queue_ptr: *mut AnyObject = ForeignType::as_ptr(&backend.queue) as *mut AnyObject;
    let mps_cmd_cls = AnyClass::get("MPSCommandBuffer").unwrap();
    let result = objc2::exception::catch(std::panic::AssertUnwindSafe(|| {
        let mps_cmd: *mut AnyObject = msg_send![mps_cmd_cls,
            commandBufferFromCommandQueue: queue_ptr];
        let _: () = msg_send![graph,
            encodeToCommandBuffer: mps_cmd
            feeds: feeds
            targetOperations: std::ptr::null_mut::<AnyObject>()
            resultsDictionary: results
            executionDescriptor: std::ptr::null_mut::<AnyObject>()];
        // Wait on the *root* MTLCommandBuffer, not the MPSCommandBuffer.
        // MPSCommandBuffer satisfies MTLCommandBuffer by message forwarding,
        // so `class_getInstanceMethod(MPSCommandBuffer, waitUntilCompleted)`
        // is NULL: the send works at runtime but objc2's debug-build
        // signature check rejects it, and because we are inside
        // `objc2::exception::catch` that panic cannot unwind — the process
        // aborts. `rootCommandBuffer` hands back the concrete MTLCommandBuffer,
        // which implements the selector for real. Captured after encoding so
        // any buffer rotation MPSGraph performed is already reflected.
        let root: *mut AnyObject = msg_send![mps_cmd, rootCommandBuffer];
        let _: *mut AnyObject = msg_send![root, retain];
        let _: () = msg_send![mps_cmd, commit];
        let _: () = msg_send![root, waitUntilCompleted];
        let _: () = msg_send![root, release];
    }));
    if let Err(exc) = result {
        if let Some(exc) = exc {
            let reason: *mut AnyObject = msg_send![exc.as_ref() as *const _ as *mut AnyObject, reason];
            let utf8: *const std::os::raw::c_char = msg_send![reason, UTF8String];
            if !utf8.is_null() {
                let cstr = std::ffi::CStr::from_ptr(utf8);
                eprintln!("MPSGraph dispatch threw: {}", cstr.to_string_lossy());
            } else {
                eprintln!("MPSGraph dispatch threw (no reason string)");
            }
        } else {
            eprintln!("MPSGraph dispatch threw (no exception object)");
        }
        panic!("MPSGraph dispatch failed");
    }

    // Release per-call objects (graph + tensors are kept alive in cache).
    let _: () = msg_send![input_data, release];
    let _: () = msg_send![weight_data, release];
    let _: () = msg_send![output_data, release];
}

fn build_conv_graph(key: ConvGraphKey, h_out: usize, w_out: usize) -> CachedConvGraph {
    unsafe {
        let nsnumber_cls = AnyClass::get("NSNumber").unwrap();
        let make_shape = |dims: &[usize]| -> *mut AnyObject {
            let arr_cls = AnyClass::get("NSMutableArray").unwrap();
            let arr: *mut AnyObject = msg_send![arr_cls, arrayWithCapacity: dims.len()];
            for &d in dims {
                let n: *mut AnyObject = msg_send![nsnumber_cls, numberWithUnsignedLongLong: d as u64];
                let _: () = msg_send![arr, addObject: n];
            }
            arr
        };

        let graph_cls = AnyClass::get("MPSGraph")
            .expect("MPSGraph not registered — link MetalPerformanceShadersGraph.framework");
        let graph: *mut AnyObject = msg_send![graph_cls, alloc];
        let graph: *mut AnyObject = msg_send![graph, init];
        // `alloc` + `init` already yields retain count 1; do not over-retain
        // or `conv_graph_end_generation`'s `release` will leak the graph.

        let input_shape = make_shape(&[key.n, key.in_c, key.h_in, key.w_in]);
        let weight_shape = make_shape(&[key.out_c, key.in_c, key.kh, key.kw]);

        let dt = if key.f32_compute { MPS_DATA_TYPE_FLOAT32 } else { MPS_DATA_TYPE_FLOAT16 };
        let input_tensor: *mut AnyObject = msg_send![graph,
            placeholderWithShape: input_shape
            dataType: dt
            name: std::ptr::null_mut::<AnyObject>()];
        let weight_tensor: *mut AnyObject = msg_send![graph,
            placeholderWithShape: weight_shape
            dataType: dt
            name: std::ptr::null_mut::<AnyObject>()];
        let _: *mut AnyObject = msg_send![input_tensor, retain];
        let _: *mut AnyObject = msg_send![weight_tensor, retain];

        let desc_cls = AnyClass::get("MPSGraphConvolution2DOpDescriptor")
            .expect("MPSGraphConvolution2DOpDescriptor not registered");
        let desc: *mut AnyObject = msg_send![desc_cls,
            descriptorWithStrideInX: key.stride strideInY: key.stride
            dilationRateInX: 1usize dilationRateInY: 1usize
            groups: 1usize
            paddingLeft: key.pad paddingRight: key.pad
            paddingTop: key.pad paddingBottom: key.pad
            paddingStyle: MPSGRAPH_PADDING_EXPLICIT
            dataLayout: MPSGRAPH_LAYOUT_NCHW
            weightsLayout: MPSGRAPH_LAYOUT_OIHW];

        let output_tensor: *mut AnyObject = msg_send![graph,
            convolution2DWithSourceTensor: input_tensor
            weightsTensor: weight_tensor
            descriptor: desc
            name: std::ptr::null_mut::<AnyObject>()];
        let _: *mut AnyObject = msg_send![output_tensor, retain];

        CachedConvGraph {
            graph,
            input_tensor,
            weight_tensor,
            output_tensor,
            h_out, w_out,
            gen: 0,
        }
    }
}

/// MPSGraph scaled-dot-product attention. Opt-in alternative to the
/// hand-rolled `flash_attention_f16_gpu`; the default path uses the
/// hand-rolled kernel for numerical stability. The graph compiler picks
/// tile sizes for the actual shapes and the Q·Kᵀ→softmax→·V chain
/// runs without materialising the full attention matrix.
///
/// MPSGraph placeholders only accept real f16 (bf16 is rejected with
/// `unexpected MPSDataType`), so the wrapper casts bf16 → f16 around the
/// call. Cast cost is small relative to the attention itself
/// (~10MB per Q/K/V at 4096×640).
pub fn mpsgraph_sdpa_bf16_gpu(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) {
    if force_flash_attn() {
        // Tiled when a pipeline exists for this head dim, scalar otherwise.
        // Both are bf16-in / f32-accumulate, so this is a pure speed change:
        // `flash_attention_tiled_matches_scalar_and_cpu` pins them together.
        flash_attention_best_f16_gpu(q, k, v, o, n, h, l_q, l_kv, d, scale);
        return;
    }
    objc2::rc::autoreleasepool(|_| {
        mpsgraph_sdpa_bf16_gpu_inner(q, k, v, o, n, h, l_q, l_kv, d, scale)
    });
}

fn mpsgraph_sdpa_bf16_gpu_inner(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) {
    use metal::foreign_types::ForeignType;
    debug_assert_eq!(q.dtype, GpuDtype::F16);
    debug_assert_eq!(k.dtype, GpuDtype::F16);
    debug_assert_eq!(v.dtype, GpuDtype::F16);
    debug_assert_eq!(o.dtype, GpuDtype::F16);

    let q_elems = n * h * l_q * d;
    let kv_elems = n * h * l_kv * d;

    // Manual SDPA decomposition with f32 internals. MPSGraph rejects
    // bf16 placeholders (assertion in getMLIRElementType), so f16
    // placeholders are used with bf16↔f16 cast scratch buffers (same
    // plumbing as the conv path); inside the graph the chain casts to f32
    // around `transpose → matmul → multiply → softmax → matmul`. The
    // compiler keeps the f32 casts because there is no monolithic f16
    // implementation of that chain to substitute — unlike the fused SDPA
    // op which has a hardware-accelerated f16 path.
    let q_f16 = acquire_buffer(q_elems * 2);
    let k_f16 = acquire_buffer(kv_elems * 2);
    let v_f16 = acquire_buffer(kv_elems * 2);
    let o_f16 = acquire_buffer(q_elems * 2);
    cast_bf16_to_half_buf(&q.buffer, &q_f16, q_elems);
    cast_bf16_to_half_buf(&k.buffer, &k_f16, kv_elems);
    cast_bf16_to_half_buf(&v.buffer, &v_f16, kv_elems);

    let key = SdpaGraphKey { n, h, l_q, l_kv, d, scale_bits: scale.to_bits() };

    let cached = SDPA_GRAPH_CACHE.with_borrow_mut(|cache| {
        if let Some(c) = cache.get(&key) {
            (c.graph, c.q_tensor, c.k_tensor, c.v_tensor, c.o_tensor)
        } else {
            let built = match unsafe {
                objc2::exception::catch(std::panic::AssertUnwindSafe(|| {
                    build_sdpa_graph(key, scale)
                }))
            } {
                Ok(g) => g,
                Err(exc) => {
                    if let Some(exc) = exc {
                        let reason: *mut AnyObject = unsafe { msg_send![exc.as_ref() as *const _ as *mut AnyObject, reason] };
                        let utf8: *const std::os::raw::c_char = unsafe { msg_send![reason, UTF8String] };
                        if !utf8.is_null() {
                            let cstr = unsafe { std::ffi::CStr::from_ptr(utf8) };
                            eprintln!("MPSGraph SDPA build threw: {}", cstr.to_string_lossy());
                            eprintln!("  shape: n={n} h={h} l_q={l_q} l_kv={l_kv} d={d}");
                        }
                    }
                    panic!("MPSGraph SDPA build failed");
                }
            };
            let r = (built.graph, built.q_tensor, built.k_tensor, built.v_tensor, built.o_tensor);
            cache.insert(key, built);
            r
        }
    });
    let (graph, q_tensor, k_tensor, v_tensor, o_tensor) = cached;

    unsafe {
        let nsnumber_cls = AnyClass::get("NSNumber").unwrap();
        let make_shape = |dims: &[usize]| -> *mut AnyObject {
            let arr_cls = AnyClass::get("NSMutableArray").unwrap();
            let arr: *mut AnyObject = msg_send![arr_cls, arrayWithCapacity: dims.len()];
            for &dd in dims {
                let nn: *mut AnyObject = msg_send![nsnumber_cls, numberWithUnsignedLongLong: dd as u64];
                let _: () = msg_send![arr, addObject: nn];
            }
            arr
        };
        let q_shape = make_shape(&[n, h, l_q, d]);
        let kv_shape = make_shape(&[n, h, l_kv, d]);
        let o_shape = make_shape(&[n, h, l_q, d]);

        let tensor_data_cls = AnyClass::get("MPSGraphTensorData").unwrap();
        let q_buf_ptr: *mut AnyObject = ForeignType::as_ptr(&q_f16) as *mut AnyObject;
        let k_buf_ptr: *mut AnyObject = ForeignType::as_ptr(&k_f16) as *mut AnyObject;
        let v_buf_ptr: *mut AnyObject = ForeignType::as_ptr(&v_f16) as *mut AnyObject;
        let o_buf_ptr: *mut AnyObject = ForeignType::as_ptr(&o_f16) as *mut AnyObject;

        let q_data: *mut AnyObject = msg_send![tensor_data_cls, alloc];
        let q_data: *mut AnyObject = msg_send![q_data,
            initWithMTLBuffer: q_buf_ptr shape: q_shape dataType: MPS_DATA_TYPE_FLOAT16];
        let k_data: *mut AnyObject = msg_send![tensor_data_cls, alloc];
        let k_data: *mut AnyObject = msg_send![k_data,
            initWithMTLBuffer: k_buf_ptr shape: kv_shape dataType: MPS_DATA_TYPE_FLOAT16];
        let v_data: *mut AnyObject = msg_send![tensor_data_cls, alloc];
        let v_data: *mut AnyObject = msg_send![v_data,
            initWithMTLBuffer: v_buf_ptr shape: kv_shape dataType: MPS_DATA_TYPE_FLOAT16];
        let o_data: *mut AnyObject = msg_send![tensor_data_cls, alloc];
        let o_data: *mut AnyObject = msg_send![o_data,
            initWithMTLBuffer: o_buf_ptr shape: o_shape dataType: MPS_DATA_TYPE_FLOAT16];

        let dict_cls = AnyClass::get("NSMutableDictionary").unwrap();
        let feeds: *mut AnyObject = msg_send![dict_cls, dictionaryWithCapacity: 3usize];
        let _: () = msg_send![feeds, setObject: q_data forKey: q_tensor];
        let _: () = msg_send![feeds, setObject: k_data forKey: k_tensor];
        let _: () = msg_send![feeds, setObject: v_data forKey: v_tensor];

        let results: *mut AnyObject = msg_send![dict_cls, dictionaryWithCapacity: 1usize];
        let _: () = msg_send![results, setObject: o_data forKey: o_tensor];

        flush();
        let backend = get_metal();
        let queue_ptr: *mut AnyObject = ForeignType::as_ptr(&backend.queue) as *mut AnyObject;
        let mps_cmd_cls = AnyClass::get("MPSCommandBuffer").unwrap();
        let result = objc2::exception::catch(std::panic::AssertUnwindSafe(|| {
            let mps_cmd: *mut AnyObject = msg_send![mps_cmd_cls,
                commandBufferFromCommandQueue: queue_ptr];
            let _: () = msg_send![graph,
                encodeToCommandBuffer: mps_cmd
                feeds: feeds
                targetOperations: std::ptr::null_mut::<AnyObject>()
                resultsDictionary: results
                executionDescriptor: std::ptr::null_mut::<AnyObject>()];
            // Wait on the *root* MTLCommandBuffer, not the MPSCommandBuffer.
            // MPSCommandBuffer satisfies MTLCommandBuffer by message forwarding,
            // so `class_getInstanceMethod(MPSCommandBuffer, waitUntilCompleted)`
            // is NULL: the send works at runtime but objc2's debug-build
            // signature check rejects it, and because we are inside
            // `objc2::exception::catch` that panic cannot unwind — the process
            // aborts. `rootCommandBuffer` hands back the concrete MTLCommandBuffer,
            // which implements the selector for real. Captured after encoding so
            // any buffer rotation MPSGraph performed is already reflected.
            let root: *mut AnyObject = msg_send![mps_cmd, rootCommandBuffer];
            let _: *mut AnyObject = msg_send![root, retain];
            let _: () = msg_send![mps_cmd, commit];
            let _: () = msg_send![root, waitUntilCompleted];
            let _: () = msg_send![root, release];
        }));
        if let Err(exc) = result {
            if let Some(exc) = exc {
                let reason: *mut AnyObject = msg_send![exc.as_ref() as *const _ as *mut AnyObject, reason];
                let utf8: *const std::os::raw::c_char = msg_send![reason, UTF8String];
                if !utf8.is_null() {
                    let cstr = std::ffi::CStr::from_ptr(utf8);
                    eprintln!("MPSGraph SDPA dispatch threw: {}", cstr.to_string_lossy());
                } else {
                    eprintln!("MPSGraph SDPA dispatch threw (no reason string)");
                }
            } else {
                eprintln!("MPSGraph SDPA dispatch threw (no exception object)");
            }
            panic!("MPSGraph SDPA dispatch failed");
        }

        let _: () = msg_send![q_data, release];
        let _: () = msg_send![k_data, release];
        let _: () = msg_send![v_data, release];
        let _: () = msg_send![o_data, release];
    }

    // Defensive NaN/Inf guard: sample the f16 output; if any sampled
    // element has all-1 exponent bits, recompute via the hand-rolled
    // flash_attention_f16_gpu kernel.
    let nan_or_inf = unsafe {
        let ptr = o_f16.contents() as *const u16;
        let n_samples = 32.min(q_elems);
        let stride = (q_elems / n_samples).max(1);
        let mut bad = false;
        for i in 0..n_samples {
            let idx = i * stride;
            if idx >= q_elems { break; }
            // f16 NaN or Inf: all 5 exponent bits set (mask 0x7C00).
            let bits = std::ptr::read(ptr.add(idx));
            if bits & 0x7C00 == 0x7C00 {
                bad = true;
                break;
            }
        }
        bad
    };

    if nan_or_inf {
        eprintln!(
            "[mpsgraph-sdpa] NaN/Inf in output, falling back to flash_attention_f16_gpu \
             (n={n} h={h} l_q={l_q} l_kv={l_kv} d={d})"
        );
        flash_attention_f16_gpu(q, k, v, o, n, h, l_q, l_kv, d, scale);
    } else {
        cast_half_to_bf16_buf(&o_f16, &o.buffer, q_elems);
    }

    release_buffer(q_f16);
    release_buffer(k_f16);
    release_buffer(v_f16);
    release_buffer(o_f16);
}

unsafe fn build_sdpa_graph(key: SdpaGraphKey, scale: f32) -> CachedSdpaGraph {
    let nsnumber_cls = AnyClass::get("NSNumber").unwrap();
    let make_shape = |dims: &[usize]| -> *mut AnyObject {
        let arr_cls = AnyClass::get("NSMutableArray").unwrap();
        let arr: *mut AnyObject = msg_send![arr_cls, arrayWithCapacity: dims.len()];
        for &d in dims {
            let n: *mut AnyObject = msg_send![nsnumber_cls, numberWithUnsignedLongLong: d as u64];
            let _: () = msg_send![arr, addObject: n];
        }
        arr
    };

    let graph_cls = AnyClass::get("MPSGraph")
        .expect("MPSGraph not registered — link MetalPerformanceShadersGraph.framework");
    let graph: *mut AnyObject = msg_send![graph_cls, alloc];
    let graph: *mut AnyObject = msg_send![graph, init];

    let q_shape = make_shape(&[key.n, key.h, key.l_q, key.d]);
    let kv_shape = make_shape(&[key.n, key.h, key.l_kv, key.d]);
    let null = || std::ptr::null_mut::<AnyObject>();

    // f16 placeholders (bf16↔f16 casts happen outside the graph).
    let q_tensor: *mut AnyObject = msg_send![graph,
        placeholderWithShape: q_shape dataType: MPS_DATA_TYPE_FLOAT16 name: null()];
    let k_tensor: *mut AnyObject = msg_send![graph,
        placeholderWithShape: kv_shape dataType: MPS_DATA_TYPE_FLOAT16 name: null()];
    let v_tensor: *mut AnyObject = msg_send![graph,
        placeholderWithShape: kv_shape dataType: MPS_DATA_TYPE_FLOAT16 name: null()];
    let _: *mut AnyObject = msg_send![q_tensor, retain];
    let _: *mut AnyObject = msg_send![k_tensor, retain];
    let _: *mut AnyObject = msg_send![v_tensor, retain];

    // Cast f16 → f32 inside the graph. With manual decomposition (a
    // chain of distinct ops, not a single fused SDPA), the compiler has
    // no monolithic f16 path to substitute, so these casts stick and
    // matmul/softmax run in f32 internals.
    let q_f32: *mut AnyObject = msg_send![graph,
        castTensor: q_tensor toType: MPS_DATA_TYPE_FLOAT32 name: null()];
    let k_f32: *mut AnyObject = msg_send![graph,
        castTensor: k_tensor toType: MPS_DATA_TYPE_FLOAT32 name: null()];
    let v_f32: *mut AnyObject = msg_send![graph,
        castTensor: v_tensor toType: MPS_DATA_TYPE_FLOAT32 name: null()];

    // Decomposed SDPA: transpose K → matmul → scale → softmax → matmul.
    // K transpose [N, H, L_kv, D] → [N, H, D, L_kv] via permutation
    // [0, 1, 3, 2]. matmul on last two dims → scores [N, H, L_q, L_kv].
    let perm = make_shape(&[0, 1, 3, 2]);
    let k_t: *mut AnyObject = msg_send![graph,
        transposeTensor: k_f32 permutation: perm name: null()];

    let scores: *mut AnyObject = msg_send![graph,
        matrixMultiplicationWithPrimaryTensor: q_f32 secondaryTensor: k_t
        name: null()];

    let scale_const: *mut AnyObject = msg_send![graph,
        constantWithScalar: scale as f64 dataType: MPS_DATA_TYPE_FLOAT32];
    let scaled_scores: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: scores secondaryTensor: scale_const
        name: null()];

    let probs: *mut AnyObject = msg_send![graph,
        softMaxWithTensor: scaled_scores axis: 3isize name: null()];

    let o_f32: *mut AnyObject = msg_send![graph,
        matrixMultiplicationWithPrimaryTensor: probs secondaryTensor: v_f32
        name: null()];

    let o_tensor: *mut AnyObject = msg_send![graph,
        castTensor: o_f32 toType: MPS_DATA_TYPE_FLOAT16 name: null()];
    let _: *mut AnyObject = msg_send![o_tensor, retain];

    CachedSdpaGraph { graph, q_tensor, k_tensor, v_tensor, o_tensor }
}

/// MPSGraph-fused GeGLU feed-forward: replaces the three separate dispatches
/// (`proj_in.forward_gpu` matmul + bias, custom split/gelu/multiply kernel,
/// `proj_out.forward_gpu` matmul + bias) with a single compiled graph that
/// the MPSGraph compiler fuses end-to-end.
///
/// Same f16-storage / f32-internal trick as SDPA: the graph casts to f32
/// for the matmuls and gelu, then back to f16 for the output.
pub fn mpsgraph_geglu_ffn_f16_gpu(
    x: &GpuTensor,
    proj_in_w: &[f32],   proj_in_b:  Option<&[f32]>,
    proj_out_w: &[f32],  proj_out_b: Option<&[f32]>,
    n_rows: usize, in_dim: usize, hidden: usize, out_dim: usize,
) -> GpuTensor {
    let mut out = GpuTensor::new_f16(vec![n_rows, out_dim]);
    objc2::rc::autoreleasepool(|_| {
        mpsgraph_geglu_ffn_inner(
            x, proj_in_w, proj_in_b, proj_out_w, proj_out_b,
            n_rows, in_dim, hidden, out_dim, &mut out,
        );
    });
    out
}

fn mpsgraph_geglu_ffn_inner(
    x: &GpuTensor,
    proj_in_w: &[f32],   proj_in_b:  Option<&[f32]>,
    proj_out_w: &[f32],  proj_out_b: Option<&[f32]>,
    n_rows: usize, in_dim: usize, hidden: usize, out_dim: usize,
    out: &mut GpuTensor,
) {
    use metal::foreign_types::ForeignType;
    debug_assert_eq!(x.dtype, GpuDtype::F16);
    debug_assert_eq!(proj_in_w.len(), 2 * hidden * in_dim);
    debug_assert_eq!(proj_out_w.len(), out_dim * hidden);

    let key = GegluGraphKey {
        n_rows, in_dim, hidden, out_dim,
        proj_in_ptr: proj_in_w.as_ptr() as usize,
        proj_out_ptr: proj_out_w.as_ptr() as usize,
        has_in_bias: proj_in_b.is_some(),
        has_out_bias: proj_out_b.is_some(),
    };

    let cached = GEGLU_GRAPH_CACHE.with_borrow_mut(|cache| {
        if let Some(c) = cache.get(&key) {
            (c.graph, c.x_tensor, c.proj_in_w_tensor, c.proj_in_b_tensor,
             c.proj_out_w_tensor, c.proj_out_b_tensor, c.o_tensor)
        } else {
            let built = match unsafe {
                objc2::exception::catch(std::panic::AssertUnwindSafe(|| {
                    build_geglu_graph(key)
                }))
            } {
                Ok(g) => g,
                Err(exc) => {
                    if let Some(exc) = exc {
                        let reason: *mut AnyObject = unsafe { msg_send![exc.as_ref() as *const _ as *mut AnyObject, reason] };
                        let utf8: *const std::os::raw::c_char = unsafe { msg_send![reason, UTF8String] };
                        if !utf8.is_null() {
                            let cstr = unsafe { std::ffi::CStr::from_ptr(utf8) };
                            eprintln!("MPSGraph GeGLU build threw: {}", cstr.to_string_lossy());
                            eprintln!("  shape: n_rows={n_rows} in_dim={in_dim} hidden={hidden} out_dim={out_dim}");
                        }
                    }
                    panic!("MPSGraph GeGLU build failed");
                }
            };
            let r = (built.graph, built.x_tensor, built.proj_in_w_tensor, built.proj_in_b_tensor,
                    built.proj_out_w_tensor, built.proj_out_b_tensor, built.o_tensor);
            cache.insert(key, built);
            r
        }
    });
    let (graph, x_t, win_t, bin_t, wout_t, bout_t, o_t) = cached;

    // weight_f16_buffer stores values as bf16 (project convention).
    // MPSGraph rejects bf16 placeholders for matmul/SDPA, so real f16
    // is required — cast once per weight via mpsgraph_weight_f16_cached
    // and retained for the process lifetime.
    let proj_in_w_bf16 = weight_f16_buffer(proj_in_w);
    let proj_out_w_bf16 = weight_f16_buffer(proj_out_w);
    let proj_in_b_bf16 = proj_in_b.map(weight_f16_buffer);
    let proj_out_b_bf16 = proj_out_b.map(weight_f16_buffer);
    // These weights are owned by a model struct that outlives the call, so the
    // address is stable and unique for as long as it serves as an id. That
    // holds only because nothing here creates and drops weight buffers in a
    // loop; see `next_weight_id` for why an address is otherwise no identity.
    let proj_in_w_buf = mpsgraph_weight_f16_cached(
        &proj_in_w_bf16, proj_in_w.as_ptr() as u64, proj_in_w.len());
    let proj_out_w_buf = mpsgraph_weight_f16_cached(
        &proj_out_w_bf16, proj_out_w.as_ptr() as u64, proj_out_w.len());
    let proj_in_b_buf = proj_in_b_bf16.as_ref().zip(proj_in_b).map(|(b, src)| {
        mpsgraph_weight_f16_cached(b, src.as_ptr() as u64, src.len())
    });
    let proj_out_b_buf = proj_out_b_bf16.as_ref().zip(proj_out_b).map(|(b, src)| {
        mpsgraph_weight_f16_cached(b, src.as_ptr() as u64, src.len())
    });

    // x input is bf16 — cast to f16 scratch for the graph. Output also
    // f16 scratch; cast back to bf16 destination at the end.
    let x_elems = n_rows * in_dim;
    let o_elems = n_rows * out_dim;
    let x_f16 = acquire_buffer(x_elems * 2);
    let o_f16 = acquire_buffer(o_elems * 2);
    cast_bf16_to_half_buf(&x.buffer, &x_f16, x_elems);

    unsafe {
        let nsnumber_cls = AnyClass::get("NSNumber").unwrap();
        let make_shape = |dims: &[usize]| -> *mut AnyObject {
            let arr_cls = AnyClass::get("NSMutableArray").unwrap();
            let arr: *mut AnyObject = msg_send![arr_cls, arrayWithCapacity: dims.len()];
            for &dd in dims {
                let nn: *mut AnyObject = msg_send![nsnumber_cls, numberWithUnsignedLongLong: dd as u64];
                let _: () = msg_send![arr, addObject: nn];
            }
            arr
        };

        let x_shape = make_shape(&[n_rows, in_dim]);
        let win_shape = make_shape(&[2 * hidden, in_dim]);
        let bin_shape = make_shape(&[2 * hidden]);
        let wout_shape = make_shape(&[out_dim, hidden]);
        let bout_shape = make_shape(&[out_dim]);
        let o_shape = make_shape(&[n_rows, out_dim]);

        let tensor_data_cls = AnyClass::get("MPSGraphTensorData").unwrap();

        let make_data = |buf: &Buffer, shape: *mut AnyObject| -> *mut AnyObject {
            let buf_ptr: *mut AnyObject = ForeignType::as_ptr(buf) as *mut AnyObject;
            let d: *mut AnyObject = msg_send![tensor_data_cls, alloc];
            let d: *mut AnyObject = msg_send![d,
                initWithMTLBuffer: buf_ptr shape: shape dataType: MPS_DATA_TYPE_FLOAT16];
            d
        };

        let x_data = make_data(&x_f16, x_shape);
        let win_data = make_data(&proj_in_w_buf, win_shape);
        let wout_data = make_data(&proj_out_w_buf, wout_shape);
        let bin_data = proj_in_b_buf.as_ref().map(|b| make_data(b, bin_shape));
        let bout_data = proj_out_b_buf.as_ref().map(|b| make_data(b, bout_shape));
        let o_data = make_data(&o_f16, o_shape);

        let dict_cls = AnyClass::get("NSMutableDictionary").unwrap();
        let n_feeds = 3usize + bin_data.is_some() as usize + bout_data.is_some() as usize;
        let feeds: *mut AnyObject = msg_send![dict_cls, dictionaryWithCapacity: n_feeds];
        let _: () = msg_send![feeds, setObject: x_data forKey: x_t];
        let _: () = msg_send![feeds, setObject: win_data forKey: win_t];
        let _: () = msg_send![feeds, setObject: wout_data forKey: wout_t];
        if let Some(bd) = bin_data {
            let _: () = msg_send![feeds, setObject: bd forKey: bin_t];
        }
        if let Some(bd) = bout_data {
            let _: () = msg_send![feeds, setObject: bd forKey: bout_t];
        }

        let results: *mut AnyObject = msg_send![dict_cls, dictionaryWithCapacity: 1usize];
        let _: () = msg_send![results, setObject: o_data forKey: o_t];

        flush();
        let backend = get_metal();
        let queue_ptr: *mut AnyObject = ForeignType::as_ptr(&backend.queue) as *mut AnyObject;
        let mps_cmd_cls = AnyClass::get("MPSCommandBuffer").unwrap();
        let result = objc2::exception::catch(std::panic::AssertUnwindSafe(|| {
            let mps_cmd: *mut AnyObject = msg_send![mps_cmd_cls,
                commandBufferFromCommandQueue: queue_ptr];
            let _: () = msg_send![graph,
                encodeToCommandBuffer: mps_cmd
                feeds: feeds
                targetOperations: std::ptr::null_mut::<AnyObject>()
                resultsDictionary: results
                executionDescriptor: std::ptr::null_mut::<AnyObject>()];
            // Wait on the *root* MTLCommandBuffer, not the MPSCommandBuffer.
            // MPSCommandBuffer satisfies MTLCommandBuffer by message forwarding,
            // so `class_getInstanceMethod(MPSCommandBuffer, waitUntilCompleted)`
            // is NULL: the send works at runtime but objc2's debug-build
            // signature check rejects it, and because we are inside
            // `objc2::exception::catch` that panic cannot unwind — the process
            // aborts. `rootCommandBuffer` hands back the concrete MTLCommandBuffer,
            // which implements the selector for real. Captured after encoding so
            // any buffer rotation MPSGraph performed is already reflected.
            let root: *mut AnyObject = msg_send![mps_cmd, rootCommandBuffer];
            let _: *mut AnyObject = msg_send![root, retain];
            let _: () = msg_send![mps_cmd, commit];
            let _: () = msg_send![root, waitUntilCompleted];
            let _: () = msg_send![root, release];
        }));
        if let Err(exc) = result {
            if let Some(exc) = exc {
                let reason: *mut AnyObject = msg_send![exc.as_ref() as *const _ as *mut AnyObject, reason];
                let utf8: *const std::os::raw::c_char = msg_send![reason, UTF8String];
                if !utf8.is_null() {
                    let cstr = std::ffi::CStr::from_ptr(utf8);
                    eprintln!("MPSGraph GeGLU dispatch threw: {}", cstr.to_string_lossy());
                }
            }
            panic!("MPSGraph GeGLU dispatch failed");
        }

        let _: () = msg_send![x_data, release];
        let _: () = msg_send![win_data, release];
        let _: () = msg_send![wout_data, release];
        if let Some(bd) = bin_data { let _: () = msg_send![bd, release]; }
        if let Some(bd) = bout_data { let _: () = msg_send![bd, release]; }
        let _: () = msg_send![o_data, release];
    }

    // f16 graph output → bf16 destination buffer.
    cast_half_to_bf16_buf(&o_f16, &out.buffer, o_elems);
    release_buffer(x_f16);
    release_buffer(o_f16);
}

unsafe fn build_geglu_graph(key: GegluGraphKey) -> CachedGegluGraph {
    let nsnumber_cls = AnyClass::get("NSNumber").unwrap();
    let make_shape = |dims: &[usize]| -> *mut AnyObject {
        let arr_cls = AnyClass::get("NSMutableArray").unwrap();
        let arr: *mut AnyObject = msg_send![arr_cls, arrayWithCapacity: dims.len()];
        for &d in dims {
            let n: *mut AnyObject = msg_send![nsnumber_cls, numberWithUnsignedLongLong: d as u64];
            let _: () = msg_send![arr, addObject: n];
        }
        arr
    };

    let graph_cls = AnyClass::get("MPSGraph").expect("MPSGraph missing");
    let graph: *mut AnyObject = msg_send![graph_cls, alloc];
    let graph: *mut AnyObject = msg_send![graph, init];

    // Placeholders. Weights/biases stored row-major, dtype f16.
    let x_tensor: *mut AnyObject = msg_send![graph,
        placeholderWithShape: make_shape(&[key.n_rows, key.in_dim])
        dataType: MPS_DATA_TYPE_FLOAT16
        name: std::ptr::null_mut::<AnyObject>()];
    let win_tensor: *mut AnyObject = msg_send![graph,
        placeholderWithShape: make_shape(&[2 * key.hidden, key.in_dim])
        dataType: MPS_DATA_TYPE_FLOAT16
        name: std::ptr::null_mut::<AnyObject>()];
    let wout_tensor: *mut AnyObject = msg_send![graph,
        placeholderWithShape: make_shape(&[key.out_dim, key.hidden])
        dataType: MPS_DATA_TYPE_FLOAT16
        name: std::ptr::null_mut::<AnyObject>()];
    let _: *mut AnyObject = msg_send![x_tensor, retain];
    let _: *mut AnyObject = msg_send![win_tensor, retain];
    let _: *mut AnyObject = msg_send![wout_tensor, retain];

    let bin_tensor: *mut AnyObject = if key.has_in_bias {
        let t: *mut AnyObject = msg_send![graph,
            placeholderWithShape: make_shape(&[2 * key.hidden])
            dataType: MPS_DATA_TYPE_FLOAT16
            name: std::ptr::null_mut::<AnyObject>()];
        let _: *mut AnyObject = msg_send![t, retain];
        t
    } else { std::ptr::null_mut() };

    let bout_tensor: *mut AnyObject = if key.has_out_bias {
        let t: *mut AnyObject = msg_send![graph,
            placeholderWithShape: make_shape(&[key.out_dim])
            dataType: MPS_DATA_TYPE_FLOAT16
            name: std::ptr::null_mut::<AnyObject>()];
        let _: *mut AnyObject = msg_send![t, retain];
        t
    } else { std::ptr::null_mut() };

    // Cast everything to f32 inside the graph for stable matmul accumulation
    // and gelu. Compiler folds the casts into the matmul kernel.
    let x_f32: *mut AnyObject = msg_send![graph,
        castTensor: x_tensor toType: MPS_DATA_TYPE_FLOAT32
        name: std::ptr::null_mut::<AnyObject>()];
    let win_f32: *mut AnyObject = msg_send![graph,
        castTensor: win_tensor toType: MPS_DATA_TYPE_FLOAT32
        name: std::ptr::null_mut::<AnyObject>()];
    let wout_f32: *mut AnyObject = msg_send![graph,
        castTensor: wout_tensor toType: MPS_DATA_TYPE_FLOAT32
        name: std::ptr::null_mut::<AnyObject>()];

    // Weight is [out, in]; we want x @ W^T → transpose to [in, out].
    let perm = make_shape(&[1, 0]);
    let win_t: *mut AnyObject = msg_send![graph,
        transposeTensor: win_f32 permutation: perm
        name: std::ptr::null_mut::<AnyObject>()];
    let perm2 = make_shape(&[1, 0]);
    let wout_t: *mut AnyObject = msg_send![graph,
        transposeTensor: wout_f32 permutation: perm2
        name: std::ptr::null_mut::<AnyObject>()];

    let mut h: *mut AnyObject = msg_send![graph,
        matrixMultiplicationWithPrimaryTensor: x_f32 secondaryTensor: win_t
        name: std::ptr::null_mut::<AnyObject>()];
    if key.has_in_bias {
        let bin_f32: *mut AnyObject = msg_send![graph,
            castTensor: bin_tensor toType: MPS_DATA_TYPE_FLOAT32
            name: std::ptr::null_mut::<AnyObject>()];
        h = msg_send![graph,
            additionWithPrimaryTensor: h secondaryTensor: bin_f32
            name: std::ptr::null_mut::<AnyObject>()];
    }

    // Split h [n_rows, 2·hidden] into a, b each [n_rows, hidden] along axis 1.
    let a: *mut AnyObject = msg_send![graph,
        sliceTensor: h dimension: 1isize start: 0isize length: key.hidden as isize
        name: std::ptr::null_mut::<AnyObject>()];
    let b: *mut AnyObject = msg_send![graph,
        sliceTensor: h dimension: 1isize start: key.hidden as isize length: key.hidden as isize
        name: std::ptr::null_mut::<AnyObject>()];
    // GELU via tanh approximation, matching the existing `gelu` MSL kernel:
    //   gelu(b) = 0.5 · b · (1 + tanh(√(2/π) · (b + 0.044715 · b³)))
    // MPSGraph's `geLUWithTensor:` selector availability is version-dependent;
    // building from primitives (tanh + arithmetic) is portable and the graph
    // compiler fuses the chain.
    let null = || std::ptr::null_mut::<AnyObject>();
    let c_half: *mut AnyObject = msg_send![graph,
        constantWithScalar: 0.5f64 dataType: MPS_DATA_TYPE_FLOAT32];
    let c_one: *mut AnyObject = msg_send![graph,
        constantWithScalar: 1.0f64 dataType: MPS_DATA_TYPE_FLOAT32];
    let c_c1: *mut AnyObject = msg_send![graph,
        constantWithScalar: 0.7978845608028654f64 dataType: MPS_DATA_TYPE_FLOAT32];
    let c_c2: *mut AnyObject = msg_send![graph,
        constantWithScalar: 0.044715f64 dataType: MPS_DATA_TYPE_FLOAT32];

    let b_sq: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: b secondaryTensor: b name: null()];
    let b_cubed: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: b_sq secondaryTensor: b name: null()];
    let c2_b3: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: c_c2 secondaryTensor: b_cubed name: null()];
    let inner_sum: *mut AnyObject = msg_send![graph,
        additionWithPrimaryTensor: b secondaryTensor: c2_b3 name: null()];
    let arg: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: c_c1 secondaryTensor: inner_sum name: null()];
    let t: *mut AnyObject = msg_send![graph,
        tanhWithTensor: arg name: null()];
    let plus1: *mut AnyObject = msg_send![graph,
        additionWithPrimaryTensor: c_one secondaryTensor: t name: null()];
    let half_b: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: c_half secondaryTensor: b name: null()];
    let gelu_b: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: half_b secondaryTensor: plus1 name: null()];

    let gated: *mut AnyObject = msg_send![graph,
        multiplicationWithPrimaryTensor: a secondaryTensor: gelu_b name: null()];

    let mut y: *mut AnyObject = msg_send![graph,
        matrixMultiplicationWithPrimaryTensor: gated secondaryTensor: wout_t
        name: std::ptr::null_mut::<AnyObject>()];
    if key.has_out_bias {
        let bout_f32: *mut AnyObject = msg_send![graph,
            castTensor: bout_tensor toType: MPS_DATA_TYPE_FLOAT32
            name: std::ptr::null_mut::<AnyObject>()];
        y = msg_send![graph,
            additionWithPrimaryTensor: y secondaryTensor: bout_f32
            name: std::ptr::null_mut::<AnyObject>()];
    }

    let o_tensor: *mut AnyObject = msg_send![graph,
        castTensor: y toType: MPS_DATA_TYPE_FLOAT16
        name: std::ptr::null_mut::<AnyObject>()];
    let _: *mut AnyObject = msg_send![o_tensor, retain];

    CachedGegluGraph {
        graph,
        x_tensor, proj_in_w_tensor: win_tensor, proj_in_b_tensor: bin_tensor,
        proj_out_w_tensor: wout_tensor, proj_out_b_tensor: bout_tensor,
        o_tensor,
    }
}

/// f16 sgemm with per-buffer element offsets (native Apple7 MMA by default).
pub fn sgemm_f16_buf_with_offsets(
    out_buf: &Buffer, out_off_elems: usize,
    a_buf: &Buffer, a_off_elems: usize,
    b_buf: &Buffer, b_off_elems: usize,
    m: usize, n: usize, k: usize,
) {
    if !use_mps_gemm() {
        let half_io = SGEMM_HALF_IO.with(|c| c.get());
        let use_f32 = USE_F32_SGEMM.with(|c| c.get());
        dispatch_native_gemm(
            out_buf, out_off_elems * 2,
            a_buf, a_off_elems * 2,
            b_buf, b_off_elems * 2,
            m, n, k, false, half_io, use_f32,
        );
        return;
    }
    let backend = get_metal();
    unsafe {
        dispatch_mps_matmul_bf16_via_f32_with_offsets(
            backend,
            a_buf, a_off_elems * 2,
            b_buf, b_off_elems * 2,
            out_buf, out_off_elems * 2,
            m, n, k,
            false, false, k, n,
        );
    }
}

/// Allocate a fresh fp16 GPU buffer of `n_elements` and return as a Buffer
/// that the caller releases via `release_buffer` when done.
pub fn acquire_f16_buffer(n_elements: usize) -> Buffer {
    acquire_buffer(n_elements * 2)
}

/// Non-caching f32→f16 upload for **small per-step values** like resnet
/// time-embedding projections. Allocates fresh (no pool) so we don't have
/// to flush pending GPU work to safely CPU-write — Metal retains the buffer
/// for the lifetime of any cmd buffer that references it, so dropping our
/// handle (or `release_pool_buffer`) just removes our ownership; the GPU
/// keeps it alive until its dispatching cmd completes.
///
/// Per SDXL inference: ~50 resnets × 25 steps × 2 CFG ≈ 2500 calls. With
/// the pool path each call would force a `flush()` (because the pool may
/// hand back an in-flight buffer), serializing the entire async pipeline.
/// Fresh allocation of <4KB is sub-microsecond on Metal, so we eat the
/// allocator cost (~12ms total) instead of ~thousands of sync waits.
/// Upload weights as IEEE f16, for the half-storage decoder path.
pub fn upload_f32_as_half_buffer(slice: &[f32]) -> Buffer {
    use half::slice::HalfFloatSliceExt;
    let backend = get_metal();
    let buf = backend.device.new_buffer(
        (slice.len() * 2) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    unsafe {
        let dst: *mut half::f16 = buf.contents() as *mut half::f16;
        let dst_slice: &mut [half::f16] = std::slice::from_raw_parts_mut(dst, slice.len());
        dst_slice.convert_from_f32_slice(slice);
    }
    buf
}

/// Convert a half tensor to bf16, for the few ops that have no half variant
/// (currently only the mid-block attention's MPS matmuls).
pub fn tensor_half_to_bf16(x: &GpuTensor) -> GpuTensor {
    debug_assert!(x.dtype.is_half());
    let out = GpuTensor::new_f16(x.shape.clone());
    cast_half_to_bf16_buf(&x.buffer, &out.buffer, x.elements());
    out
}

/// Inverse of [`tensor_half_to_bf16`].
pub fn tensor_bf16_to_half(x: &GpuTensor) -> GpuTensor {
    debug_assert!(!x.dtype.is_half());
    let out = GpuTensor::new_half(x.shape.clone());
    cast_bf16_to_half_buf(&x.buffer, &out.buffer, x.elements());
    out
}

pub fn upload_f32_as_f16_buffer(slice: &[f32]) -> Buffer {
    use half::bf16;
    use half::slice::HalfFloatSliceExt;
    let backend = get_metal();
    let buf = backend.device.new_buffer(
        (slice.len() * 2) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    unsafe {
        let dst: *mut bf16 = buf.contents() as *mut bf16;
        let dst_slice: &mut [bf16] = std::slice::from_raw_parts_mut(dst, slice.len());
        dst_slice.convert_from_f32_slice(slice);
    }
    buf
}

/// Upload f32 data as an f32 buffer, unconverted. For small parameters whose
/// precision matters more than their size (e.g. zero-centred norm scales).
pub fn upload_f32_buffer(slice: &[f32]) -> Buffer {
    let backend = get_metal();
    backend.device.new_buffer_with_data(
        slice.as_ptr() as *const std::ffi::c_void,
        std::mem::size_of_val(slice) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    )
}

/// Upload raw **little-endian bf16 bytes** straight into a fresh GPU buffer.
///
/// The companion to [`crate::weight::loader::ComponentTensors::get_bf16`]. For
/// a bf16-native checkpoint the source is an mmap view, so a weight goes
/// disk → page cache → `MTLBuffer` as a single `memcpy` with no decode step
/// and no f32 temporary. The previous route
/// (`get_f32()` → `upload_f32_as_f16_buffer()`) was bit-identical but paid a
/// full f32 materialisation — 2x the bytes and a per-element convert — for
/// every tensor in the model.
///
/// `bytes.len()` must be even; the buffer is sized to match exactly.
///
/// Alignment: safetensors payloads are not guaranteed 2-byte aligned, which is
/// why the input is `&[u8]` and this copies rather than reinterpreting. Do not
/// "optimise" this into a `bytemuck::cast_slice` — it will fault or silently
/// misread on odd header sizes.
///
/// Allocates fresh rather than from `BUF_POOL`, matching
/// `upload_f32_as_f16_buffer`: weights are long-lived, and a pool buffer may
/// still be in flight, which would force a `flush()` per weight.
/// Upload a bf16 payload as IEEE f16.
///
/// Lossless: bfloat's 8 mantissa bits fit inside half's 10, and every bf16
/// magnitude is representable. Needed because a half-storage model cannot be
/// fed weights that are still bfloat — the matmul would reinterpret the bits.
pub fn upload_bf16_bytes_as_half(bytes: &[u8]) -> Buffer {
    debug_assert_eq!(bytes.len() % 2, 0, "bf16 payload must be an even byte count");
    let n = bytes.len() / 2;
    let backend = get_metal();
    let buf = backend.device.new_buffer(
        bytes.len() as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    unsafe {
        let dst: *mut half::f16 = buf.contents() as *mut half::f16;
        for i in 0..n {
            let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
            *dst.add(i) = half::f16::from_f32(half::bf16::from_bits(raw).to_f32());
        }
    }
    buf
}

pub fn upload_bf16_bytes(bytes: &[u8]) -> Buffer {
    debug_assert_eq!(bytes.len() % 2, 0, "bf16 payload must be an even byte count");
    let backend = get_metal();
    let buf = backend.device.new_buffer(
        bytes.len() as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            buf.contents() as *mut u8,
            bytes.len(),
        );
    }
    buf
}

/// In-place per-batch-per-channel bias add for `[N, C, HW]` × `[N, C]` bias.
/// `bias_buf` is f16. Used by ResnetBlock to inject the time-embedding
/// projection (which is per-batch) into the conv output.
pub fn bias_add_nc_to_nchw_f16_gpu(
    x: &mut GpuTensor, bias_buf: &Buffer, c: usize, hw: usize,
) {
    use metal::MTLSize;
    debug_assert_eq!(x.dtype, GpuDtype::F16);
    let backend = get_metal();
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.bias_add_nc_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(bias_buf), 0);
        let c_u = c as u32;
        let hw_u = hw as u32;
        enc.set_bytes(2, 4, &c_u as *const _ as *const _);
        enc.set_bytes(3, 4, &hw_u as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(x.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
}

/// fp16 GPU-resident flash attention. Q/K/V/O are GpuTensors in `[N, H, L, D]`
/// head-contiguous layout. Internal accumulators are fp32 for stability.
/// Automatically dispatches the tiled `simdgroup_float8x8` MMA kernel when
/// `d == 512` (SDXL / SD 1.5 VAE mid_attn), cutting 128×128 VAE attention from
/// ~5.7 s down to ~0.12 s.
pub fn flash_attention_f16_gpu(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) {
    use metal::MTLSize;
    debug_assert_eq!(q.dtype, GpuDtype::F16);
    debug_assert_eq!(k.dtype, GpuDtype::F16);
    debug_assert_eq!(v.dtype, GpuDtype::F16);
    debug_assert_eq!(o.dtype, GpuDtype::F16);

    static FLASH_SCALAR_ENV: OnceLock<bool> = OnceLock::new();
    let force_scalar = *FLASH_SCALAR_ENV.get_or_init(|| std::env::var_os("KLEARU_FLASH_SCALAR").is_some());

    let backend = get_metal();
    if d == 512 && !force_scalar && l_q > 0 && l_kv > 0 {
        let q_blocks = l_q.div_ceil(16);
        let scale_log2 = scale * std::f32::consts::LOG2_E;
        let lq_u = l_q as u32;
        let lkv_u = l_kv as u32;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.flash_attn_d512_bf16_pipe);
            enc.set_buffer(0, Some(&q.buffer), 0);
            enc.set_buffer(1, Some(&k.buffer), 0);
            enc.set_buffer(2, Some(&v.buffer), 0);
            enc.set_buffer(3, Some(&o.buffer), 0);
            enc.set_bytes(4, 4, &lq_u as *const _ as *const _);
            enc.set_bytes(5, 4, &lkv_u as *const _ as *const _);
            enc.set_bytes(6, 4, &scale_log2 as *const _ as *const _);
            let groups = (n * h * q_blocks) as u64;
            enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(256, 1, 1));
        });
        return;
    }

    let tpg = (d as u64).next_power_of_two().max(1);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.flash_attn_f16_pipe);
        enc.set_buffer(0, Some(&q.buffer), 0);
        enc.set_buffer(1, Some(&k.buffer), 0);
        enc.set_buffer(2, Some(&v.buffer), 0);
        enc.set_buffer(3, Some(&o.buffer), 0);
        let lq_u = l_q as u32;
        let lkv_u = l_kv as u32;
        let d_u = d as u32;
        enc.set_bytes(4, 4, &lq_u as *const _ as *const _);
        enc.set_bytes(5, 4, &lkv_u as *const _ as *const _);
        enc.set_bytes(6, 4, &d_u as *const _ as *const _);
        enc.set_bytes(7, 4, &scale as *const _ as *const _);
        let smem_bytes = ((3 * tpg * 4) + 15) & !15;
        enc.set_threadgroup_memory_length(0, smem_bytes);
        let groups = (n * h * l_q) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
}

/// Zero-permute strided D=64 self-attention directly on a fused `[N, L, 3*H*D]`
/// QKV buffer, writing `[N, L, H*D]` directly. Eliminates 4 permutes + 4 temp
/// buffers per self-attention block.
///
/// Returns `false` if `d != 64` or `KLEARU_FLASH_SCALAR` / legacy override is set.
pub fn flash_attention_qkv_self_f16_gpu(
    qkv: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l: usize, d: usize, scale: f32,
) -> bool {
    use metal::MTLSize;
    if d != 64 || l == 0 || n == 0 || h == 0 {
        return false;
    }
    static DISABLE_STRIDED: OnceLock<bool> = OnceLock::new();
    if *DISABLE_STRIDED.get_or_init(|| {
        std::env::var_os("KLEARU_FLASH_SCALAR").is_some()
            || std::env::var_os("KLEARU_FLASH_TILED").is_some()
            || std::env::var_os("KLEARU_FLASH_SPLIT").is_some()
            || std::env::var_os("KLEARU_FLASH_LEGACY_REG").is_some()
    }) {
        return false;
    }
    debug_assert_eq!(qkv.dtype, o.dtype);
    debug_assert!(matches!(qkv.dtype, GpuDtype::F16 | GpuDtype::Half));
    let backend = get_metal();
    let pipe = if qkv.dtype.is_half() {
        &backend.flash_attn_strided_h16_d64_pipe
    } else {
        &backend.flash_attn_strided_bf16_d64_pipe
    };
    let inner = h * d;
    let qkv_row = 3 * inner;
    let params = StridedFaParamsRust {
        l_q: l as u32,
        l_kv: l as u32,
        scale_log2: scale * std::f32::consts::LOG2_E,
        n_heads: h as u32,
        q_row_s: qkv_row as u32,
        q_head_s: d as u32,
        q_batch_s: (l * qkv_row) as u32,
        k_row_s: qkv_row as u32,
        k_head_s: d as u32,
        k_batch_s: (l * qkv_row) as u32,
        v_row_s: qkv_row as u32,
        v_head_s: d as u32,
        v_batch_s: (l * qkv_row) as u32,
        o_row_s: inner as u32,
        o_head_s: d as u32,
        o_batch_s: (l * inner) as u32,
    };
    let q_blocks = l.div_ceil(32);
    let groups = (n * h * q_blocks) as u64;
    let elem_bytes = 2usize;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&qkv.buffer), 0);
        enc.set_buffer(1, Some(&qkv.buffer), (inner * elem_bytes) as u64);
        enc.set_buffer(2, Some(&qkv.buffer), (2 * inner * elem_bytes) as u64);
        enc.set_buffer(3, Some(&o.buffer), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<StridedFaParamsRust>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(128, 1, 1));
    });
    true
}

/// Zero-permute strided D=64 cross-attention: reads `Q` in `[N, L_q, H*D]`,
/// cached `K`/`V` in `[N, H, L_kv, D]`, and writes `O` in `[N, L_q, H*D]`.
/// Eliminates both `Q` and `O` permutes + 2 temp buffers per cross-attention block.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_cross_q_lh_f16_gpu(
    q: &GpuTensor, k_hl: &GpuTensor, v_hl: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) -> bool {
    use metal::MTLSize;
    if d != 64 || l_q == 0 || l_kv == 0 || n == 0 || h == 0 {
        return false;
    }
    static DISABLE_STRIDED: OnceLock<bool> = OnceLock::new();
    if *DISABLE_STRIDED.get_or_init(|| {
        std::env::var_os("KLEARU_FLASH_SCALAR").is_some()
            || std::env::var_os("KLEARU_FLASH_TILED").is_some()
            || std::env::var_os("KLEARU_FLASH_SPLIT").is_some()
            || std::env::var_os("KLEARU_FLASH_LEGACY_REG").is_some()
    }) {
        return false;
    }
    debug_assert_eq!(q.dtype, k_hl.dtype);
    debug_assert_eq!(q.dtype, v_hl.dtype);
    debug_assert_eq!(q.dtype, o.dtype);
    debug_assert!(matches!(q.dtype, GpuDtype::F16 | GpuDtype::Half));
    let backend = get_metal();
    let pipe = if q.dtype.is_half() {
        &backend.flash_attn_strided_h16_d64_pipe
    } else {
        &backend.flash_attn_strided_bf16_d64_pipe
    };
    let inner = h * d;
    let kv_head_s = l_kv * d;
    let kv_batch_s = h * kv_head_s;
    let params = StridedFaParamsRust {
        l_q: l_q as u32,
        l_kv: l_kv as u32,
        scale_log2: scale * std::f32::consts::LOG2_E,
        n_heads: h as u32,
        q_row_s: inner as u32,
        q_head_s: d as u32,
        q_batch_s: (l_q * inner) as u32,
        k_row_s: d as u32,
        k_head_s: kv_head_s as u32,
        k_batch_s: kv_batch_s as u32,
        v_row_s: d as u32,
        v_head_s: kv_head_s as u32,
        v_batch_s: kv_batch_s as u32,
        o_row_s: inner as u32,
        o_head_s: d as u32,
        o_batch_s: (l_q * inner) as u32,
    };
    let q_blocks = l_q.div_ceil(32);
    let groups = (n * h * q_blocks) as u64;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&q.buffer), 0);
        enc.set_buffer(1, Some(&k_hl.buffer), 0);
        enc.set_buffer(2, Some(&v_hl.buffer), 0);
        enc.set_buffer(3, Some(&o.buffer), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<StridedFaParamsRust>() as u64,
            &params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(128, 1, 1));
    });
    true
}

/// Row softmax over `[rows, width]`, with `scale` applied to the logits first.
/// Dispatches one threadgroup per row with `simd_max`/`simd_sum` reductions.
pub fn softmax_rows_scaled_f16_gpu(x: &mut GpuTensor, rows: usize, width: usize, scale: f32) {
    let pipe = if x.dtype.is_half() { &get_metal().softmax_rows_scaled_h16_pipe } else { &get_metal().softmax_rows_scaled_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    let tpg = width.next_power_of_two().clamp(32, 256) as u64;
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        let wu = width as u32;
        enc.set_bytes(1, 4, &wu as *const _ as *const _);
        enc.set_bytes(2, 4, &scale as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });
}

/// Frame `t_idx`, channels `[c0, c0 + c)`, as a `[p, c]` tensor.
pub fn extract_frame_pc_f16_gpu(
    src: &GpuTensor, c0: usize, c: usize, t_idx: usize, t: usize, p: usize,
) -> GpuTensor {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if src.dtype.is_half() { &get_metal().extract_frame_pc_h16_pipe } else { &get_metal().extract_frame_pc_f16_pipe };
    use metal::MTLSize;
    let out = GpuTensor::new_like(src, vec![p, c]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        for (i, v) in [c0, c, t_idx, t, p].iter().enumerate() {
            let u = *v as u32;
            enc.set_bytes(2 + i as u64, 4, &u as *const _ as *const _);
        }
        enc.dispatch_threads(MTLSize::new((p * c) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// Scatter a `[p, c]` frame back into a `[c, t, p]` volume at `t_idx`.
pub fn insert_frame_pc_f16_gpu(
    src: &GpuTensor, dst: &GpuTensor, c: usize, t_idx: usize, t: usize, p: usize,
) {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if src.dtype.is_half() { &get_metal().insert_frame_pc_h16_pipe } else { &get_metal().insert_frame_pc_f16_pipe };
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        for (i, v) in [c, t_idx, t, p].iter().enumerate() {
            let u = *v as u32;
            enc.set_bytes(2 + i as u64, 4, &u as *const _ as *const _);
        }
        enc.dispatch_threads(MTLSize::new((p * c) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Wan VAE `DupUp3D` on the GPU. Returns `[out_c, t*ft - drop, h*fs, w*fs]`.
#[allow(clippy::too_many_arguments)]
pub fn dup_up_3d_f16_gpu(
    src: &GpuTensor, in_c: usize, out_c: usize,
    t: usize, h: usize, w: usize, ft: usize, fs: usize, first_chunk: bool,
) -> GpuTensor {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if src.dtype.is_half() { &get_metal().dup_up_3d_h16_pipe } else { &get_metal().dup_up_3d_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    let drop = if first_chunk { ft - 1 } else { 0 };
    let (ot, oh, ow) = (t * ft - drop, h * fs, w * fs);
    let out = GpuTensor::new_like(src, vec![out_c, ot, oh, ow]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        for (i, v) in [in_c, out_c, t, h, w, ft, fs, drop].iter().enumerate() {
            let u = *v as u32;
            enc.set_bytes(2 + i as u64, 4, &u as *const _ as *const _);
        }
        enc.dispatch_threads(
            MTLSize::new((out_c * ot * oh * ow) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// `upsample3d`'s channel-into-time interleave: `[2c, t, p] -> [c, 2t, p]`.
pub fn interleave_time_f16_gpu(src: &GpuTensor, c: usize, t: usize, p: usize) -> GpuTensor {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if src.dtype.is_half() { &get_metal().interleave_time_h16_pipe } else { &get_metal().interleave_time_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert_eq!(src.elements(), 2 * c * t * p);
    let out = GpuTensor::new_like(src, vec![c, 2 * t, p]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        let (cu, tu, pu) = (c as u32, t as u32, p as u32);
        enc.set_bytes(2, 4, &cu as *const _ as *const _);
        enc.set_bytes(3, 4, &tu as *const _ as *const _);
        enc.set_bytes(4, 4, &pu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((c * 2 * t * p) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// Swap the outer two axes: `[a, b, p] -> [b, a, p]`, into a fresh tensor.
pub fn transpose_outer_f16_gpu(src: &GpuTensor, a: usize, b: usize, p: usize) -> GpuTensor {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if src.dtype.is_half() { &get_metal().transpose_outer_h16_pipe } else { &get_metal().transpose_outer_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert_eq!(src.elements(), a * b * p);
    let mut out = GpuTensor::new_like(src, vec![b, a, p]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        let (au, bu, pu) = (a as u32, b as u32, p as u32);
        enc.set_bytes(2, 4, &au as *const _ as *const _);
        enc.set_bytes(3, 4, &bu as *const _ as *const _);
        enc.set_bytes(4, 4, &pu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((a * b * p) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out.shape = vec![b, a, p];
    out
}

/// Zero a buffer on the GPU via a blit fill.
///
/// `acquire_buffer` clears buffers it recycles, but a freshly created
/// `MTLBuffer` is not contractually zeroed — so anything that accumulates into
/// a new tensor must clear it explicitly.
pub fn zero_buffer_gpu(buf: &Buffer, bytes: usize) {
    with_cmd(|cmd| {
        let blit = cmd.new_blit_command_encoder();
        blit.fill_buffer(buf, metal::NSRange::new(0, bytes as u64), 0);
        blit.end_encoding();
    });
}

/// Zero `len_bytes` of `buf` starting at `offset_bytes` (GPU blit fill).
pub fn zero_range_gpu(buf: &Buffer, offset_bytes: usize, len_bytes: usize) {
    with_cmd(|cmd| {
        let blit = cmd.new_blit_command_encoder();
        blit.fill_buffer(buf, metal::NSRange::new(offset_bytes as u64, len_bytes as u64), 0);
        blit.end_encoding();
    });
}

/// Wan VAE channel norm over a `[C, P]` volume (`P = T*H*W`).
///
/// Reduces across the **outer** channel axis, so the access is strided by `P`
/// — this is not the same operation as [`rms_norm_f16_gpu`], which reduces a
/// contiguous row.
pub fn rms_norm_channels_f16_gpu(x: &mut GpuTensor, gamma: &Buffer, c: usize, p: usize) {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if x.dtype.is_half() { &get_metal().rms_norm_channels_h16_pipe } else { &get_metal().rms_norm_channels_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(gamma), 0);
        let cu = c as u32;
        let pu = p as u32;
        enc.set_bytes(2, 4, &cu as *const _ as *const _);
        enc.set_bytes(3, 4, &pu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(p as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// `dst[dst_off ..][..len] += src[src_off ..][..len]`.
///
/// Takes raw buffers, so unlike the `GpuTensor` dispatchers it cannot read the
/// storage type off its arguments — the caller passes it.
pub fn add_shifted_f16_gpu(
    dst: &Buffer, dst_off: usize, src: &Buffer, src_off: usize, len: usize,
    dtype: GpuDtype,
) {
    // bfloat or IEEE f16 storage; the kernels are otherwise identical.
    let pipe = if dtype.is_half() { &get_metal().add_shifted_h16_pipe } else { &get_metal().add_shifted_f16_pipe };
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(dst), 0);
        enc.set_buffer(1, Some(src), 0);
        let d = dst_off as u32;
        let s = src_off as u32;
        enc.set_bytes(2, 4, &d as *const _ as *const _);
        enc.set_bytes(3, 4, &s as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(len as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// How Wan's AdaLN modulation is laid out.
///
/// `PerToken` is the Wan 2.2 TI2V path (one modulation per token, so some
/// frames can sit at timestep 0 while others denoise); `PerSample` is the
/// Wan 2.1 / 14B path. The kernels take a stride, and 0 collapses per-token
/// indexing into a broadcast, so both share one code path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModLayout {
    PerSample,
    PerToken,
}

impl ModLayout {
    /// Row stride into the timestep projection, in elements.
    fn stride(self, vectors: usize, d: usize) -> u32 {
        match self {
            ModLayout::PerSample => 0,
            ModLayout::PerToken => (vectors * d) as u32,
        }
    }
}

/// `x[t] = x[t] * (1 + (table[scale_i] + temb[t][scale_i])) + (table[shift_i] + temb[t][shift_i])`
///
/// `table` is the block's `[6, d]` scale_shift_table; `temb` the timestep
/// projection, `[n, 6, d]` for `PerToken` or `[6, d]` for `PerSample`.
#[allow(clippy::too_many_arguments)]
pub fn modulate_rows_f16_gpu(
    x: &mut GpuTensor, table: &Buffer, temb: &Buffer,
    n: usize, d: usize, layout: ModLayout, scale_i: usize, shift_i: usize,
) {
    // bfloat or IEEE f16 storage; same kernel body either way.
    let pipe = if x.dtype.is_half() { &get_metal().modulate_rows_f16_pipe_h } else { &get_metal().modulate_rows_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(table), 0);
        enc.set_buffer(2, Some(temb), 0);
        let du = d as u32;
        let st = layout.stride(6, d);
        let si = scale_i as u32;
        let hi = shift_i as u32;
        enc.set_bytes(3, 4, &du as *const _ as *const _);
        enc.set_bytes(4, 4, &st as *const _ as *const _);
        enc.set_bytes(5, 4, &si as *const _ as *const _);
        enc.set_bytes(6, 4, &hi as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n * d) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// `x[t] *= table[gate_i] + temb[t][gate_i]`
pub fn gate_rows_f16_gpu(
    x: &mut GpuTensor, table: &Buffer, temb: &Buffer,
    n: usize, d: usize, layout: ModLayout, gate_i: usize,
) {
    // bfloat or IEEE f16 storage; same kernel body either way.
    let pipe = if x.dtype.is_half() { &get_metal().gate_rows_f16_pipe_h } else { &get_metal().gate_rows_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(table), 0);
        enc.set_buffer(2, Some(temb), 0);
        let du = d as u32;
        let st = layout.stride(6, d);
        let gi = gate_i as u32;
        enc.set_bytes(3, 4, &du as *const _ as *const _);
        enc.set_bytes(4, 4, &st as *const _ as *const _);
        enc.set_bytes(5, 4, &gi as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n * d) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Final output-norm modulation: shift and scale add the **same** `temb` row,
/// with the `[2, d]` table separating them. `temb` is `[n, d]` or `[d]`.
pub fn final_modulate_f16_gpu(
    x: &mut GpuTensor, table: &Buffer, temb: &Buffer,
    n: usize, d: usize, layout: ModLayout,
) {
    // bfloat or IEEE f16 storage; same kernel body either way.
    let pipe = if x.dtype.is_half() { &get_metal().final_modulate_f16_pipe_h } else { &get_metal().final_modulate_f16_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(table), 0);
        enc.set_buffer(2, Some(temb), 0);
        let du = d as u32;
        let st = layout.stride(1, d);
        enc.set_bytes(3, 4, &du as *const _ as *const _);
        enc.set_bytes(4, 4, &st as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n * d) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Head dims with a tiled-attention pipeline. Others fall back to the scalar
/// kernel; adding one is a single `FA_TILED_KERNEL` line in the MSL.
pub const FLASH_ATTN_TILED_DIMS: [usize; 5] = [16, 32, 64, 96, 128];

/// Tiled flash attention. Same contract and same layout as
/// [`flash_attention_f16_gpu`] — Q/K/V/O are bf16 `[N, H, L, D]` — but tiles
/// 32 queries per threadgroup and runs the two matmuls through simdgroup MMA.
///
/// Returns `false` without dispatching when `d` has no compiled pipeline, so
/// callers can fall back. Use [`flash_attention_best_f16_gpu`] to get that
/// fallback automatically.
///
/// Why it matters: the scalar kernel re-reads all of K and V once per query
/// and takes ~9 threadgroup barriers per (query, kv) pair. At video sequence
/// lengths (a 5s 720p Wan clip is ~27k tokens) that is the entire runtime.
pub fn flash_attention_tiled_f16_gpu(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) -> bool {
    flash_attention_tiled_impl(q, k, v, o, n, h, l_q, l_kv, l_kv, d, scale, false)
}

/// Flash attention over a key set **padded** to a stride: K/V are
/// `[N, H, l_kv, D]` but only the first `kv_valid` rows of each head are
/// keys; the rest (any finite values) get exactly zero weight.
///
/// This exists because the fastest kernel (register-resident, ~2.75 TF/s at
/// D=128) needs `l_kv % 8 == 0`, and a model whose real key count is ragged —
/// Krea 2's image + prompt tokens — otherwise falls back to the tiled kernel
/// at under a third of that. Pad the stride to a multiple of 8, pass the true
/// count here.
///
/// Dispatches only the register-resident kernel. Returns `false` without
/// doing anything when it does not apply (head dim without a pipeline,
/// `l_kv % 8 != 0`, or the A/B env overrides), so the caller can fall back.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_masked_f16_gpu(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, kv_valid: usize, d: usize, scale: f32,
) -> bool {
    assert!(kv_valid >= 1 && kv_valid <= l_kv, "kv_valid {kv_valid} out of 1..={l_kv}");
    flash_attention_tiled_impl(q, k, v, o, n, h, l_q, l_kv, kv_valid, d, scale, true)
}

/// Masking mode for [`flash_attention_gqa_f16_gpu`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMask {
    /// Full unmasked attention over `0..kv_valid`.
    None,
    /// Lower-triangular causal mask (`lk <= lq`).
    Causal,
    /// HiDream hybrid mask: queries `< prefix_len` are causal (`lk <= lq`),
    /// queries `>= prefix_len` attend bidirectionally to all `0..kv_valid`.
    HybridPrefixCausal(usize),
}

/// Unified Apple7 FlashAttention with native GQA, arbitrary ragged `l_q`/`l_kv`/`kv_valid`,
/// both `GpuDtype::F16` (bfloat) and `GpuDtype::Half` (IEEE f16), and built-in
/// full / causal / hybrid masking (~4.2–4.3 TF/s on M1 Max).
///
/// Returns `false` if `d` is not in `{32, 64, 96, 128}`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_gqa_f16_gpu(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, n_q_heads: usize, n_kv_heads: usize,
    l_q: usize, l_kv: usize, kv_valid: usize, d: usize, scale: f32,
    mask: AttentionMask,
) -> bool {
    use metal::MTLSize;
    debug_assert_eq!(q.dtype, k.dtype);
    debug_assert_eq!(q.dtype, v.dtype);
    debug_assert_eq!(q.dtype, o.dtype);
    debug_assert!(matches!(q.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert_eq!(n_q_heads % n_kv_heads, 0);
    if l_q == 0 || l_kv == 0 || kv_valid == 0 {
        return false;
    }
    let backend = get_metal();
    let table = if q.dtype.is_half() {
        &backend.flash_attn_fast_h16_pipes
    } else {
        &backend.flash_attn_fast_bf16_pipes
    };
    let Some((_, pipe)) = table.iter().find(|(dim, _)| *dim == d) else {
        return false;
    };
    const BMR: usize = 32;
    const BNR: usize = 16;
    // qtile (32*D half) + kvtile (16*D half) = 48*D*2 bytes (12 KB at D=128).
    let smem_bytes = ((BMR + BNR) * d * 2) as u64;
    let q_blocks = l_q.div_ceil(BMR);
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let (mask_mode, prefix_len): (u32, u32) = match mask {
        AttentionMask::None => (0, 0),
        AttentionMask::Causal => (1, 0),
        AttentionMask::HybridPrefixCausal(p) => (2, p as u32),
    };
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&q.buffer), 0);
        enc.set_buffer(1, Some(&k.buffer), 0);
        enc.set_buffer(2, Some(&v.buffer), 0);
        enc.set_buffer(3, Some(&o.buffer), 0);
        let lq_u = l_q as u32;
        let lkv_u = l_kv as u32;
        let kv_valid_u = kv_valid as u32;
        let nqh_u = n_q_heads as u32;
        let nkvh_u = n_kv_heads as u32;
        enc.set_bytes(4, 4, &lq_u as *const _ as *const _);
        enc.set_bytes(5, 4, &lkv_u as *const _ as *const _);
        enc.set_bytes(6, 4, &scale_log2 as *const _ as *const _);
        enc.set_bytes(7, 4, &kv_valid_u as *const _ as *const _);
        enc.set_bytes(8, 4, &nqh_u as *const _ as *const _);
        enc.set_bytes(9, 4, &nkvh_u as *const _ as *const _);
        enc.set_bytes(10, 4, &mask_mode as *const _ as *const _);
        enc.set_bytes(11, 4, &prefix_len as *const _ as *const _);
        enc.set_threadgroup_memory_length(0, smem_bytes);
        let groups = (n * n_q_heads * q_blocks) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(128, 1, 1));
        enc.set_threadgroup_memory_length(0, 0);
    });
    true
}

/// Zero-permute strided 2-segment GQA FlashAttention for `head_dim = 128` (bf16 I/O, f32 accum).
///
/// Directly reads `Q, K, V` and writes `O` in arbitrary strided layouts (e.g., LH `[B, L, H, 128]`),
/// optionally attending first over per-batch cached HL prefix KV buffers (`K_pre, V_pre`) followed
/// by per-batch ragged `suf_valid[b]` live suffix keys — eliminating all layout permutes, KV
/// concats, and ragged-CFG `blit_copy`s across Flux, HiDream-O1, and Krea 2.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_gqa_strided_d128_gpu(
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    o: &mut GpuTensor,
    batch_size: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    l_q: usize,
    scale: f32,
    q_strides: (usize, usize, usize),
    k_strides: (usize, usize, usize),
    v_strides: (usize, usize, usize),
    o_strides: (usize, usize, usize),
    suf_valid: &[usize],
    prefix_kv: Option<(&Buffer, &Buffer, &[usize], &[usize])>,
    q_head_range: (usize, usize),
    mask: AttentionMask,
) -> bool {
    use metal::MTLSize;
    if batch_size == 0 || batch_size > 4 || l_q == 0 || q_head_range.1 == 0 {
        return false;
    }
    if q.dtype != GpuDtype::F16 || k.dtype != GpuDtype::F16 || v.dtype != GpuDtype::F16 || o.dtype != GpuDtype::F16 {
        return false;
    }
    debug_assert_eq!(n_q_heads % n_kv_heads, 0);
    debug_assert_eq!(suf_valid.len(), batch_size);

    let mut suf_arr = [0u32; 4];
    let mut pre_arr = [0u32; 4];
    let mut pre_hs_arr = [0u32; 4];
    let mut pre_off_arr = [0u32; 4];
    for b in 0..batch_size {
        suf_arr[b] = suf_valid[b] as u32;
    }
    let (k_pre_buf, v_pre_buf) = if let Some((kp, vp, pre_lens, pre_offs)) = prefix_kv {
        debug_assert_eq!(pre_lens.len(), batch_size);
        debug_assert_eq!(pre_offs.len(), batch_size);
        for b in 0..batch_size {
            pre_arr[b] = pre_lens[b] as u32;
            pre_hs_arr[b] = (pre_lens[b] * 128) as u32;
            pre_off_arr[b] = pre_offs[b] as u32;
        }
        (kp, vp)
    } else {
        (&k.buffer, &v.buffer)
    };

    let (mask_mode, causal_prefix): (u32, u32) = match mask {
        AttentionMask::None => (0, 0),
        AttentionMask::Causal => (1, 0),
        AttentionMask::HybridPrefixCausal(p) => (2, p as u32),
    };

    let params = StridedGqaD128ParamsRust {
        l_q: l_q as u32,
        n_q_heads: n_q_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        scale_log2: scale * std::f32::consts::LOG2_E,
        q_row_s: q_strides.0 as u32,
        q_head_s: q_strides.1 as u32,
        q_batch_s: q_strides.2 as u32,
        k_row_s: k_strides.0 as u32,
        k_head_s: k_strides.1 as u32,
        k_batch_s: k_strides.2 as u32,
        v_row_s: v_strides.0 as u32,
        v_head_s: v_strides.1 as u32,
        v_batch_s: v_strides.2 as u32,
        o_row_s: o_strides.0 as u32,
        o_head_s: o_strides.1 as u32,
        o_batch_s: o_strides.2 as u32,
        mask_mode,
        causal_prefix,
        q_head_start: q_head_range.0 as u32,
        q_head_count: q_head_range.1 as u32,
        suf_valid: suf_arr,
        pre_len: pre_arr,
        pre_head_s: pre_hs_arr,
        pre_batch_off: pre_off_arr,
    };

    let backend = get_metal();
    const BMR: usize = 32;
    let q_blocks = l_q.div_ceil(BMR);

    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.flash_attn_gqa_strided_bf16_d128_pipe);
        enc.set_buffer(0, Some(&q.buffer), 0);
        enc.set_buffer(1, Some(&k.buffer), 0);
        enc.set_buffer(2, Some(&v.buffer), 0);
        enc.set_buffer(3, Some(k_pre_buf), 0);
        enc.set_buffer(4, Some(v_pre_buf), 0);
        enc.set_buffer(5, Some(&o.buffer), 0);
        enc.set_bytes(
            6,
            std::mem::size_of::<StridedGqaD128ParamsRust>() as u64,
            &params as *const _ as *const _,
        );
        let groups = (batch_size * q_head_range.1 * q_blocks) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(128, 1, 1));
    });
    true
}

#[allow(clippy::too_many_arguments)]
fn flash_attention_tiled_impl(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, kv_valid: usize, d: usize, scale: f32,
    reg_only: bool,
) -> bool {
    use metal::MTLSize;
    debug_assert_eq!(q.dtype, k.dtype);
    debug_assert_eq!(q.dtype, v.dtype);
    debug_assert_eq!(q.dtype, o.dtype);
    debug_assert!(matches!(q.dtype, GpuDtype::F16 | GpuDtype::Half));

    const BM: usize = 32;
    const SG: usize = 4;
    const TPG: usize = 128;

    let backend = get_metal();
    if l_q == 0 || l_kv == 0 {
        return false;
    }
    static FLASH_SCALAR_ENV: OnceLock<bool> = OnceLock::new();
    static FLASH_TILED_ENV: OnceLock<bool> = OnceLock::new();
    static FLASH_SPLIT_ENV: OnceLock<bool> = OnceLock::new();
    static FLASH_LEGACY_REG_ENV: OnceLock<bool> = OnceLock::new();

    if *FLASH_SCALAR_ENV.get_or_init(|| std::env::var_os("KLEARU_FLASH_SCALAR").is_some()) {
        return false;
    }
    let force_tiled = *FLASH_TILED_ENV.get_or_init(|| std::env::var_os("KLEARU_FLASH_TILED").is_some());
    let force_split = *FLASH_SPLIT_ENV.get_or_init(|| std::env::var_os("KLEARU_FLASH_SPLIT").is_some());
    let force_legacy_reg = *FLASH_LEGACY_REG_ENV.get_or_init(|| std::env::var_os("KLEARU_FLASH_LEGACY_REG").is_some());

    // Default fast path: unified Apple7 half8x8-MMA FlashAttention (~4.29 TF/s),
    // supports both bf16 and half, arbitrary ragged l_kv, and masked kv_valid.
    if !force_tiled && !force_split && !force_legacy_reg {
        if flash_attention_gqa_f16_gpu(
            q, k, v, o, n, h, h, l_q, l_kv, kv_valid, d, scale, AttentionMask::None,
        ) {
            return true;
        }
    }
    if q.dtype.is_half() {
        return false;
    }

    const BN: usize = 32;
    const BNS: usize = 64;
    const BMR: usize = 32;
    const NREG: usize = 6;
    let split_ok = l_kv >= 8 && l_kv % 8 == 0;
    let reg_available = !force_split && !force_tiled && split_ok
        && backend.flash_attn_reg_pipes.iter().any(|(dim, _)| *dim == d);
    if reg_only && !reg_available {
        return false;
    }
    debug_assert!(kv_valid == l_kv || reg_available);
    let (pipe, tpg, smem_floats) =
        if let Some((_, p)) = backend
            .flash_attn_reg_pipes
            .iter()
            .find(|(dim, _)| *dim == d)
            .filter(|_| !force_split && !force_tiled && split_ok)
        {
            (p, 128usize, BMR * d / 2 + (BMR / 8) * (d / 8 - NREG) * 64)
        } else if let Some((_, p)) = backend
            .flash_attn_split_pipes
            .iter()
            .find(|(dim, _)| *dim == d)
            .filter(|_| !force_tiled && split_ok)
        {
            (p, 256usize,
             BM * d / 2 + 2 * BM * BNS + (BM * BNS) / 2 + 3 * BM)
        } else if let Some((_, p)) =
            backend.flash_attn_tiled_pipes.iter().find(|(dim, _)| *dim == d)
        {
            (p, TPG, BM * d + BM * BN + (BM * BN) / 2 + 3 * BM + SG * 64)
        } else {
            return false;
        };
    let smem_bytes = (smem_floats * 4) as u64;
    debug_assert!(
        smem_bytes <= 32 * 1024,
        "tiled attention threadgroup memory {smem_bytes} exceeds 32 KB at d={d}"
    );

    let reg_selected = !force_split && !force_tiled && split_ok && d >= 96;
    let q_blocks = if reg_selected {
        l_q.div_ceil(BMR)
    } else {
        l_q.div_ceil(BM)
    };
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&q.buffer), 0);
        enc.set_buffer(1, Some(&k.buffer), 0);
        enc.set_buffer(2, Some(&v.buffer), 0);
        enc.set_buffer(3, Some(&o.buffer), 0);
        let lq_u = l_q as u32;
        let lkv_u = l_kv as u32;
        enc.set_bytes(4, 4, &lq_u as *const _ as *const _);
        enc.set_bytes(5, 4, &lkv_u as *const _ as *const _);
        enc.set_bytes(6, 4, &scale as *const _ as *const _);
        let kv_rows_u = (n * h * l_kv) as u32;
        enc.set_bytes(7, 4, &kv_rows_u as *const _ as *const _);
        let kv_valid_u = kv_valid as u32;
        enc.set_bytes(8, 4, &kv_valid_u as *const _ as *const _);
        enc.set_threadgroup_memory_length(0, smem_bytes);
        let groups = (n * h * q_blocks) as u64;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg as u64, 1, 1));
        enc.end_encoding();
    });
    true
}

/// Fused SwiGLU in-place: `gate[i] = silu(gate[i]) * up[i]` (bf16 or half).
pub fn swiglu_f16_gpu(gate: &mut GpuTensor, up: &GpuTensor) {
    use metal::MTLSize;
    debug_assert_eq!(gate.elements(), up.elements());
    debug_assert_eq!(gate.dtype, up.dtype);
    let pipe = if gate.dtype.is_half() { &get_metal().swiglu_h16_pipe } else { &get_metal().swiglu_f16_pipe };
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&gate.buffer), 0);
        enc.set_buffer(1, Some(&up.buffer), 0);
        enc.dispatch_threads(MTLSize::new(gate.elements() as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Out-of-place RMSNorm over `n_rows` rows of `dim` (bf16 or half).
/// Eliminates the `clone_data()` + in-place norm pattern in residual blocks.
pub fn rms_norm_f16_gpu_out(
    src: &GpuTensor, weight: &Buffer, n_rows: usize, dim: usize, eps: f32,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert!(src.elements() >= n_rows * dim);
    let dst = if src.dtype.is_half() {
        GpuTensor::new_half(vec![n_rows, dim])
    } else {
        GpuTensor::new_f16(vec![n_rows, dim])
    };
    let pipe = if src.dtype.is_half() {
        &get_metal().rms_norm_h16_out_pipe
    } else {
        &get_metal().rms_norm_f16_out_pipe
    };
    let tpg = dim.next_power_of_two().clamp(32, 256) as u64;
    let d_u = dim as u32;
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(weight), 0);
        enc.set_bytes(3, 4, &d_u as *const _ as *const _);
        enc.set_bytes(4, 4, &eps as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });
    dst
}

/// Fused out-of-place RMSNorm (f32 weight) + row modulation (`(1 + scale) * norm + shift`).
/// Replaces `clone_data() + rms_norm_wf32_f16_gpu + modulate_rows_f16_gpu` in Krea 2 blocks.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_wf32_modulate_f16_gpu_out(
    src: &GpuTensor,
    weight: &Buffer,
    table: &Buffer,
    temb: &Buffer,
    n_rows: usize,
    dim: usize,
    eps: f32,
    layout: ModLayout,
    scale_i: usize,
    shift_i: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert!(src.elements() >= n_rows * dim);
    let dst = if src.dtype.is_half() {
        GpuTensor::new_half(vec![n_rows, dim])
    } else {
        GpuTensor::new_f16(vec![n_rows, dim])
    };
    let pipe = if src.dtype.is_half() {
        &get_metal().rms_norm_wf32_modulate_h16_out_pipe
    } else {
        &get_metal().rms_norm_wf32_modulate_f16_out_pipe
    };
    let tpg = dim.next_power_of_two().clamp(32, 256) as u64;
    let d_u = dim as u32;
    let temb_str: u32 = match layout {
        ModLayout::PerSample => 0,
        ModLayout::PerToken => (6 * dim) as u32,
    };
    let si = scale_i as u32;
    let hi = shift_i as u32;
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(weight), 0);
        enc.set_buffer(3, Some(table), 0);
        enc.set_buffer(4, Some(temb), 0);
        enc.set_bytes(5, 4, &d_u as *const _ as *const _);
        enc.set_bytes(6, 4, &eps as *const _ as *const _);
        enc.set_bytes(7, 4, &temb_str as *const _ as *const _);
        enc.set_bytes(8, 4, &si as *const _ as *const _);
        enc.set_bytes(9, 4, &hi as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });
    dst
}

/// Fused out-of-place non-affine LayerNorm + row modulation (`(1 + scale) * norm + shift`).
/// Replaces `layer_norm_f16_gpu_out + modulate_rows_f16_gpu` in Wan 2.2 blocks.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_modulate_f16_gpu_out(
    src: &GpuTensor,
    table: &Buffer,
    temb: &Buffer,
    n_rows: usize,
    dim: usize,
    eps: f32,
    layout: ModLayout,
    scale_i: usize,
    shift_i: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert!(src.elements() >= n_rows * dim);
    let dst = if src.dtype.is_half() {
        GpuTensor::new_half(vec![n_rows, dim])
    } else {
        GpuTensor::new_f16(vec![n_rows, dim])
    };
    let pipe = if src.dtype.is_half() {
        &get_metal().layer_norm_modulate_h16_out_pipe
    } else {
        &get_metal().layer_norm_modulate_f16_out_pipe
    };
    let tpg = dim.next_power_of_two().clamp(32, 256) as u64;
    let d_u = dim as u32;
    let temb_str: u32 = match layout {
        ModLayout::PerSample => 0,
        ModLayout::PerToken => (6 * dim) as u32,
    };
    let si = scale_i as u32;
    let hi = shift_i as u32;
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(table), 0);
        enc.set_buffer(3, Some(temb), 0);
        enc.set_bytes(4, 4, &d_u as *const _ as *const _);
        enc.set_bytes(5, 4, &eps as *const _ as *const _);
        enc.set_bytes(6, 4, &temb_str as *const _ as *const _);
        enc.set_bytes(7, 4, &si as *const _ as *const _);
        enc.set_bytes(8, 4, &hi as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
        enc.end_encoding();
    });
    dst
}

/// Fused SwiGLU split: `input [n_rows, 2 * hidden]` (`[gate | up]`) -> `[n_rows, hidden]`.
pub fn swiglu_split_f16_gpu(input: &GpuTensor, n_rows: usize, hidden: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert!(matches!(input.dtype, GpuDtype::F16 | GpuDtype::Half));
    debug_assert!(input.elements() >= n_rows * hidden * 2);
    let out = if input.dtype.is_half() {
        GpuTensor::new_half(vec![n_rows, hidden])
    } else {
        GpuTensor::new_f16(vec![n_rows, hidden])
    };
    let pipe = if input.dtype.is_half() {
        &get_metal().swiglu_split_h16_pipe
    } else {
        &get_metal().swiglu_split_f16_pipe
    };
    let hu = hidden as u32;
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        enc.set_bytes(2, 4, &hu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n_rows * hidden) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// Single-dispatch 3-way column split: `[rows, ca + cb + cc]` -> `([rows, ca], [rows, cb], [rows, cc])`.
pub fn split_3_f16_gpu(
    src: &GpuTensor, rows: usize, ca: usize, cb: usize, cc: usize,
) -> (GpuTensor, GpuTensor, GpuTensor) {
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    let total = ca + cb + cc;
    debug_assert!(src.elements() >= rows * total);
    let make = |cols: usize| {
        if src.dtype.is_half() {
            GpuTensor::new_half(vec![rows, cols])
        } else {
            GpuTensor::new_f16(vec![rows, cols])
        }
    };
    let (a, b, c) = (make(ca), make(cb), make(cc));
    let (cau, cbu, ccu) = (ca as u32, cb as u32, cc as u32);
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&get_metal().split_3_u16_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&a.buffer), 0);
        enc.set_buffer(2, Some(&b.buffer), 0);
        enc.set_buffer(3, Some(&c.buffer), 0);
        enc.set_bytes(4, 4, &cau as *const _ as *const _);
        enc.set_bytes(5, 4, &cbu as *const _ as *const _);
        enc.set_bytes(6, 4, &ccu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((rows * total) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    (a, b, c)
}

/// Single-dispatch 4-way column split: `[rows, ca + cb + cc + cd]` -> 4 tensors.
pub fn split_4_f16_gpu(
    src: &GpuTensor, rows: usize, ca: usize, cb: usize, cc: usize, cd: usize,
) -> (GpuTensor, GpuTensor, GpuTensor, GpuTensor) {
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    let total = ca + cb + cc + cd;
    debug_assert!(src.elements() >= rows * total);
    let make = |cols: usize| {
        if src.dtype.is_half() {
            GpuTensor::new_half(vec![rows, cols])
        } else {
            GpuTensor::new_f16(vec![rows, cols])
        }
    };
    let (a, b, c, d) = (make(ca), make(cb), make(cc), make(cd));
    let (cau, cbu, ccu, cdu) = (ca as u32, cb as u32, cc as u32, cd as u32);
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&get_metal().split_4_u16_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&a.buffer), 0);
        enc.set_buffer(2, Some(&b.buffer), 0);
        enc.set_buffer(3, Some(&c.buffer), 0);
        enc.set_buffer(4, Some(&d.buffer), 0);
        enc.set_bytes(5, 4, &cau as *const _ as *const _);
        enc.set_bytes(6, 4, &cbu as *const _ as *const _);
        enc.set_bytes(7, 4, &ccu as *const _ as *const _);
        enc.set_bytes(8, 4, &cdu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((rows * total) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    (a, b, c, d)
}

/// Concatenate head-major `[h, l_pre, dh]` and `[h, l_suf, dh]` -> `[h, l_pre + l_suf, dh]`.
pub fn concat_seq_hl_f16_gpu(
    prefix_hl: &GpuTensor, suffix_hl: &GpuTensor, n_heads: usize, l_pre: usize, l_suf: usize, dh: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(prefix_hl.dtype, suffix_hl.dtype);
    let l_tot = l_pre + l_suf;
    let out = if prefix_hl.dtype.is_half() {
        GpuTensor::new_half(vec![n_heads * l_tot * dh])
    } else {
        GpuTensor::new_f16(vec![n_heads * l_tot * dh])
    };
    let (lp, ls, dhu) = (l_pre as u32, l_suf as u32, dh as u32);
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&get_metal().concat_seq_hl_u16_pipe);
        enc.set_buffer(0, Some(&prefix_hl.buffer), 0);
        enc.set_buffer(1, Some(&suffix_hl.buffer), 0);
        enc.set_buffer(2, Some(&out.buffer), 0);
        enc.set_bytes(3, 4, &lp as *const _ as *const _);
        enc.set_bytes(4, 4, &ls as *const _ as *const _);
        enc.set_bytes(5, 4, &dhu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n_heads * l_tot * dh) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// Batched im2col producing `[N * H_out * W_out, C_in * kH * kW]` (bf16).
#[allow(clippy::too_many_arguments)]
pub fn im2col_batched_nhwc_f16_gpu(
    input_buf: &Buffer, col_buf: &Buffer,
    n: usize, c_in: usize, h_in: usize, w_in: usize,
    kh: usize, kw: usize, stride: usize, pad: usize,
    h_out: usize, w_out: usize,
) {
    use metal::MTLSize;
    let total = n * h_out * w_out * c_in * kh * kw;
    let (c_u, hi_u, wi_u, kh_u, kw_u, st_u, pd_u, ho_u, wo_u) = (
        c_in as u32, h_in as u32, w_in as u32, kh as u32, kw as u32,
        stride as u32, pad as u32, h_out as u32, w_out as u32,
    );
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&get_metal().im2col_batched_nhwc_f16_pipe);
        enc.set_buffer(0, Some(input_buf), 0);
        enc.set_buffer(1, Some(col_buf), 0);
        enc.set_bytes(2, 4, &c_u as *const _ as *const _);
        enc.set_bytes(3, 4, &hi_u as *const _ as *const _);
        enc.set_bytes(4, 4, &wi_u as *const _ as *const _);
        enc.set_bytes(5, 4, &kh_u as *const _ as *const _);
        enc.set_bytes(6, 4, &kw_u as *const _ as *const _);
        enc.set_bytes(7, 4, &st_u as *const _ as *const _);
        enc.set_bytes(8, 4, &pd_u as *const _ as *const _);
        enc.set_bytes(9, 4, &ho_u as *const _ as *const _);
        enc.set_bytes(10, 4, &wo_u as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(total as u64, 1, 1), MTLSize::new(256, 1, 1));
    });
}

/// Fused NHWC `[N, HW, C]` -> NCHW `[N, C, HW]` + per-channel bias (bf16).
pub fn nhwc_to_nchw_bias_f16_gpu(
    src: &GpuTensor, bias: &Buffer, n: usize, c: usize, hw: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let dst = GpuTensor::new_f16(vec![n, c, hw]);
    let (cu, hwu) = (c as u32, hw as u32);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&get_metal().nhwc_to_nchw_bias_f16_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(bias), 0);
        enc.set_bytes(3, 4, &cu as *const _ as *const _);
        enc.set_bytes(4, 4, &hwu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n * c * hw) as u64, 1, 1), MTLSize::new(256, 1, 1));
    });
    dst
}

/// Fused gated residual add: `dst[t, d] += src[t, d] * gate[gate_off + d]` (bf16).
pub fn gate_add_f16_gpu(dst: &mut GpuTensor, src: &GpuTensor, gate: &Buffer, gate_off: usize, n: usize, d: usize) {
    use metal::MTLSize;
    debug_assert_eq!(dst.dtype, GpuDtype::F16);
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.gate_add_f16_pipe);
        enc.set_buffer(0, Some(&dst.buffer), 0);
        enc.set_buffer(1, Some(&src.buffer), 0);
        enc.set_buffer(2, Some(gate), (gate_off * 2) as u64);
        let du = d as u32;
        enc.set_bytes(3, 4, &du as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n * d) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Fused Wan gated residual add: `dst[t, d] += src[t, d] * (table[gate_i, d] + temb[t][gate_i][d])`.
#[allow(clippy::too_many_arguments)]
pub fn gate_rows_add_f16_gpu(
    dst: &mut GpuTensor, src: &GpuTensor, table: &Buffer, temb: &Buffer,
    n: usize, d: usize, layout: ModLayout, gate_i: usize,
) {
    use metal::MTLSize;
    debug_assert_eq!(dst.dtype, src.dtype);
    let pipe = if dst.dtype.is_half() { &get_metal().gate_rows_add_h16_pipe } else { &get_metal().gate_rows_add_f16_pipe };
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&dst.buffer), 0);
        enc.set_buffer(1, Some(&src.buffer), 0);
        enc.set_buffer(2, Some(table), 0);
        enc.set_buffer(3, Some(temb), 0);
        let du = d as u32;
        let st = layout.stride(6, d);
        let gi = gate_i as u32;
        enc.set_bytes(4, 4, &du as *const _ as *const _);
        enc.set_bytes(5, 4, &st as *const _ as *const _);
        enc.set_bytes(6, 4, &gi as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n * d) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Fused bias + tanh-GELU in place: `x[t, d] = gelu(x[t, d] + bias[d])` (bf16 or half).
pub fn bias_gelu_f16_gpu(x: &mut GpuTensor, bias: &Buffer, d: usize) {
    use metal::MTLSize;
    let pipe = if x.dtype.is_half() { &get_metal().bias_gelu_h16_pipe } else { &get_metal().bias_gelu_f16_pipe };
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(bias), 0);
        let du = d as u32;
        enc.set_bytes(2, 4, &du as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(x.elements() as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Single-dispatch column concatenation: `[n, da] | [n, db] -> [n, da + db]` (bf16 or half).
pub fn concat_cols_f16_gpu(a: &GpuTensor, da: usize, b: &GpuTensor, db: usize, n: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(a.dtype, b.dtype);
    let out = GpuTensor::new_like(a, vec![n, da + db]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.concat_cols_u16_pipe);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        enc.set_buffer(2, Some(&out.buffer), 0);
        let dau = da as u32;
        let dbu = db as u32;
        enc.set_bytes(3, 4, &dau as *const _ as *const _);
        enc.set_bytes(4, 4, &dbu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((n * (da + db)) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// Single-dispatch temporal tail extraction `[c, t, p] -> [c, keep, p]` (bf16 or half).
pub fn tail_frames_u16_gpu(src: &GpuTensor, c: usize, t: usize, p: usize, keep: usize) -> GpuTensor {
    use metal::MTLSize;
    let keep = keep.min(t);
    let out = GpuTensor::new_like(src, vec![c, keep, p]);
    if keep == 0 {
        return out;
    }
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.tail_frames_u16_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        let (tu, ku, pu) = (t as u32, keep as u32, p as u32);
        enc.set_bytes(2, 4, &tu as *const _ as *const _);
        enc.set_bytes(3, 4, &ku as *const _ as *const _);
        enc.set_bytes(4, 4, &pu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((c * keep * p) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// Single-dispatch temporal concat `[c, ta, p] + [c, tb, p] -> [c, ta+tb, p]` (bf16 or half).
pub fn concat_time_u16_gpu(a: &GpuTensor, ta: usize, b: &GpuTensor, tb: usize, c: usize, p: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(a.dtype, b.dtype);
    let out = GpuTensor::new_like(a, vec![c, ta + tb, p]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.concat_time_u16_pipe);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        enc.set_buffer(2, Some(&out.buffer), 0);
        let (tau, tbu, pu) = (ta as u32, tb as u32, p as u32);
        enc.set_bytes(3, 4, &tau as *const _ as *const _);
        enc.set_bytes(4, 4, &tbu as *const _ as *const _);
        enc.set_bytes(5, 4, &pu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new((c * (ta + tb) * p) as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    out
}

/// Fused out-of-place Wan VAE channel RMSNorm + SiLU over `[C, P]`.
pub fn rms_norm_channels_silu_f16_gpu_out(src: &GpuTensor, gamma: &Buffer, c: usize, p: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    let pipe = if src.dtype.is_half() {
        &get_metal().rms_norm_channels_silu_h16_out_pipe
    } else {
        &get_metal().rms_norm_channels_silu_f16_out_pipe
    };
    let dst = GpuTensor::new_like(src, src.shape.clone());
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        enc.set_buffer(2, Some(gamma), 0);
        let (cu, pu) = (c as u32, p as u32);
        enc.set_bytes(3, 4, &cu as *const _ as *const _);
        enc.set_bytes(4, 4, &pu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(p as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
    dst
}

/// Fused in-place Wan VAE channel RMSNorm + SiLU over `[C, P]`.
pub fn rms_norm_channels_silu_f16_gpu_inplace(x: &mut GpuTensor, gamma: &Buffer, c: usize, p: usize) {
    use metal::MTLSize;
    debug_assert!(matches!(x.dtype, GpuDtype::F16 | GpuDtype::Half));
    let pipe = if x.dtype.is_half() {
        &get_metal().rms_norm_channels_silu_h16_inplace_pipe
    } else {
        &get_metal().rms_norm_channels_silu_f16_inplace_pipe
    };
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(gamma), 0);
        let (cu, pu) = (c as u32, p as u32);
        enc.set_bytes(2, 4, &cu as *const _ as *const _);
        enc.set_bytes(3, 4, &pu as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(p as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
    });
}

/// Flash attention with the best available kernel: tiled when the head dim has
/// a compiled pipeline, the scalar kernel otherwise. Identical semantics either
/// way — both read bf16 and accumulate the online softmax in f32.
pub fn flash_attention_best_f16_gpu(
    q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, o: &mut GpuTensor,
    n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
) {
    if !flash_attention_tiled_f16_gpu(q, k, v, o, n, h, l_q, l_kv, d, scale) {
        if q.dtype.is_half() {
            let qb = tensor_half_to_bf16(q);
            let kb = tensor_half_to_bf16(k);
            let vb = tensor_half_to_bf16(v);
            let mut ob = GpuTensor::new_f16(o.shape.clone());
            flash_attention_f16_gpu(&qb, &kb, &vb, &mut ob, n, h, l_q, l_kv, d, scale);
            *o = tensor_bf16_to_half(&ob);
        } else {
            flash_attention_f16_gpu(q, k, v, o, n, h, l_q, l_kv, d, scale);
        }
    }
}

/// Permute fp16 [N, L, H*D] → [N, H, L, D]. Returns fresh GpuTensor.
pub fn permute_lh_to_hl_f16_gpu(
    src: &GpuTensor, n: usize, l: usize, h: usize, d: usize,
) -> GpuTensor {
    let pipe = if src.dtype.is_half() { &get_metal().permute_lh_to_hl_pipe_h } else { &get_metal().permute_lh_to_hl_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    let dst = GpuTensor::new_like(src, vec![n, h, l, d]);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        let n_u = n as u32; let l_u = l as u32; let h_u = h as u32; let d_u = d as u32;
        enc.set_bytes(2, 4, &n_u as *const _ as *const _);
        enc.set_bytes(3, 4, &l_u as *const _ as *const _);
        enc.set_bytes(4, 4, &h_u as *const _ as *const _);
        enc.set_bytes(5, 4, &d_u as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(dst.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
    dst
}

/// Strided permute. Reads `src` as [N, L, inner_stride] (in f16 elements)
/// at the given byte offset and writes a fresh [N, H, L, D] GpuTensor.
pub fn permute_lh_to_hl_f16_gpu_strided(
    src: &Buffer, src_byte_offset: usize,
    n: usize, l: usize, h: usize, d: usize, inner_stride: usize,
) -> GpuTensor {
    use metal::MTLSize;
    let backend = get_metal();
    let dst = GpuTensor::new_f16(vec![n, h, l, d]);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.permute_lh_to_hl_strided_pipe);
        enc.set_buffer(0, Some(src), src_byte_offset as u64);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        let n_u = n as u32; let l_u = l as u32; let h_u = h as u32;
        let d_u = d as u32; let stride_u = inner_stride as u32;
        enc.set_bytes(2, 4, &n_u as *const _ as *const _);
        enc.set_bytes(3, 4, &l_u as *const _ as *const _);
        enc.set_bytes(4, 4, &h_u as *const _ as *const _);
        enc.set_bytes(5, 4, &d_u as *const _ as *const _);
        enc.set_bytes(6, 4, &stride_u as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(dst.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
    dst
}

/// Inverse permute fp16 [N, H, L, D] → [N, L, H*D]. Returns fresh GpuTensor.
pub fn permute_hl_to_lh_f16_gpu(
    src: &GpuTensor, n: usize, l: usize, h: usize, d: usize,
) -> GpuTensor {
    let pipe = if src.dtype.is_half() { &get_metal().permute_hl_to_lh_pipe_h } else { &get_metal().permute_hl_to_lh_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(src.dtype, GpuDtype::F16 | GpuDtype::Half));
    let dst = GpuTensor::new_like(src, vec![n, l, h * d]);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        let n_u = n as u32; let l_u = l as u32; let h_u = h as u32; let d_u = d as u32;
        enc.set_bytes(2, 4, &n_u as *const _ as *const _);
        enc.set_bytes(3, 4, &l_u as *const _ as *const _);
        enc.set_bytes(4, 4, &h_u as *const _ as *const _);
        enc.set_bytes(5, 4, &d_u as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(dst.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
    dst
}

/// Fused GeGLU split: input fp16 `[n_rows, 2*hidden]` → output fp16
/// `[n_rows, hidden]` where `out[i,j] = in[i,j] * gelu(in[i, hidden+j])`.
pub fn geglu_split_f16_gpu(input: &GpuTensor, n_rows: usize, hidden: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(input.dtype, GpuDtype::F16);
    debug_assert_eq!(input.elements(), n_rows * 2 * hidden);
    let backend = get_metal();
    let out = GpuTensor::new_f16(vec![n_rows, hidden]);
    let h_u = hidden as u32;
    if hidden.is_multiple_of(4) && n_rows > 0 && hidden > 0 {
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.geglu_split_vec4_f16_pipe);
            enc.set_buffer(0, Some(&input.buffer), 0);
            enc.set_buffer(1, Some(&out.buffer), 0);
            enc.set_bytes(2, 4, &h_u as *const _ as *const _);
            enc.dispatch_threads(
                MTLSize::new((hidden / 4) as u64, n_rows as u64, 1),
                MTLSize::new(64, 4, 1),
            );
        });
    } else {
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.geglu_split_pipe);
            enc.set_buffer(0, Some(&input.buffer), 0);
            enc.set_buffer(1, Some(&out.buffer), 0);
            enc.set_bytes(2, 4, &h_u as *const _ as *const _);
            let group = MTLSize::new(256, 1, 1);
            let grid = MTLSize::new(out.elements() as u64, 1, 1);
            enc.dispatch_threads(grid, group);
        });
    }
    out
}

/// fp16 NCHW→NHWC permute. Returns fresh GpuTensor.
pub fn nchw_to_nhwc_f16_gpu(src: &GpuTensor, n: usize, c: usize, hw: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let backend = get_metal();
    let dst = GpuTensor::new_f16(vec![n, hw, c]);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.nchw_to_nhwc_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        let c_u = c as u32; let hw_u = hw as u32;
        enc.set_bytes(2, 4, &c_u as *const _ as *const _);
        enc.set_bytes(3, 4, &hw_u as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(dst.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
    dst
}

/// fp16 NHWC→NCHW permute (inverse). Returns fresh GpuTensor.
pub fn nhwc_to_nchw_f16_gpu(src: &GpuTensor, n: usize, c: usize, hw: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let backend = get_metal();
    let dst = GpuTensor::new_f16(vec![n, c, hw]);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.nhwc_to_nchw_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        let c_u = c as u32; let hw_u = hw as u32;
        enc.set_bytes(2, 4, &c_u as *const _ as *const _);
        enc.set_bytes(3, 4, &hw_u as *const _ as *const _);
        let group = MTLSize::new(256, 1, 1);
        let grid = MTLSize::new(dst.elements() as u64, 1, 1);
        enc.dispatch_threads(grid, group);
    });
    dst
}

/// Temporal reshape: [B*F, C, H, W] → [B*H*W, F, C]. bf16.
pub fn temporal_reshape_to_f16_gpu(
    src: &GpuTensor, batch: usize, frames: usize, c: usize, h: usize, w: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let dst = GpuTensor::new_f16(vec![batch * h * w, frames, c]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.temporal_reshape_to_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        let b = batch as u32; let f = frames as u32;
        let cu = c as u32; let hu = h as u32; let wu = w as u32;
        enc.set_bytes(2, 4, &b as *const _ as *const _);
        enc.set_bytes(3, 4, &f as *const _ as *const _);
        enc.set_bytes(4, 4, &cu as *const _ as *const _);
        enc.set_bytes(5, 4, &hu as *const _ as *const _);
        enc.set_bytes(6, 4, &wu as *const _ as *const _);
        let grid = MTLSize::new(dst.elements() as u64, 1, 1);
        let group = MTLSize::new(256, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
    dst
}

/// Inverse temporal reshape: [B*H*W, F, C] → [B*F, C, H, W]. bf16.
pub fn temporal_reshape_from_f16_gpu(
    src: &GpuTensor, batch: usize, frames: usize, c: usize, h: usize, w: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(src.dtype, GpuDtype::F16);
    let dst = GpuTensor::new_f16(vec![batch * frames, c, h, w]);
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.temporal_reshape_from_pipe);
        enc.set_buffer(0, Some(&src.buffer), 0);
        enc.set_buffer(1, Some(&dst.buffer), 0);
        let b = batch as u32; let f = frames as u32;
        let cu = c as u32; let hu = h as u32; let wu = w as u32;
        enc.set_bytes(2, 4, &b as *const _ as *const _);
        enc.set_bytes(3, 4, &f as *const _ as *const _);
        enc.set_bytes(4, 4, &cu as *const _ as *const _);
        enc.set_bytes(5, 4, &hu as *const _ as *const _);
        enc.set_bytes(6, 4, &wu as *const _ as *const _);
        let grid = MTLSize::new(dst.elements() as u64, 1, 1);
        let group = MTLSize::new(256, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
    dst
}

/// Add learned positional embedding in-place. x: [n_seq, frames, d], pe: [max_f, d].
pub fn pos_embed_add_f16_gpu(
    x: &mut GpuTensor, pe_buf: &metal::Buffer, frames: usize, max_frames: usize, d: usize,
) {
    use metal::MTLSize;
    let backend = get_metal();
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&backend.pos_embed_add_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(pe_buf), 0);
        let f = frames as u32; let mf = max_frames as u32; let du = d as u32;
        enc.set_bytes(2, 4, &f as *const _ as *const _);
        enc.set_bytes(3, 4, &mf as *const _ as *const _);
        enc.set_bytes(4, 4, &du as *const _ as *const _);
        let grid = MTLSize::new(x.elements() as u64, 1, 1);
        let group = MTLSize::new(256, 1, 1);
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    });
}

/// Channel-wise concat: `[N, Ca, HW]` and `[N, Cb, HW]` → `[N, Ca+Cb, HW]`,
/// fp16. Returns a fresh GpuTensor. Used by UNet up-path skip-connection merge.
pub fn cat_channels_f16_gpu(
    a: &GpuTensor, ca: usize,
    b: &GpuTensor, cb: usize,
    n: usize, h: usize, w: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(a.dtype, GpuDtype::F16);
    debug_assert_eq!(b.dtype, GpuDtype::F16);
    let backend = get_metal();
    let total_c = ca + cb;
    let hw = h * w;
    let out = GpuTensor::new_f16(vec![n, total_c, h, w]);

    let ca_hw = ca * hw;
    let cb_hw = cb * hw;
    if ca_hw.is_multiple_of(8) && cb_hw.is_multiple_of(8) && (ca_hw + cb_hw) > 0 && n > 0 {
        let ca_v = (ca_hw / 8) as u32;
        let cb_v = (cb_hw / 8) as u32;
        let tot_v = (ca_v + cb_v) as u64;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.cat_channels_vec4_f16_pipe);
            enc.set_buffer(0, Some(&a.buffer), 0);
            enc.set_buffer(1, Some(&b.buffer), 0);
            enc.set_buffer(2, Some(&out.buffer), 0);
            enc.set_bytes(3, 4, &ca_v as *const _ as *const _);
            enc.set_bytes(4, 4, &cb_v as *const _ as *const _);
            enc.dispatch_threads(
                MTLSize::new(tot_v, n as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        });
    } else {
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.cat_channels_pipe);
            enc.set_buffer(0, Some(&a.buffer), 0);
            enc.set_buffer(1, Some(&b.buffer), 0);
            enc.set_buffer(2, Some(&out.buffer), 0);
            let ca_u = ca as u32;
            let cb_u = cb as u32;
            let hw_u = hw as u32;
            enc.set_bytes(3, 4, &ca_u as *const _ as *const _);
            enc.set_bytes(4, 4, &cb_u as *const _ as *const _);
            enc.set_bytes(5, 4, &hw_u as *const _ as *const _);
            let group = MTLSize::new(256, 1, 1);
            let grid = MTLSize::new(out.elements() as u64, 1, 1);
            enc.dispatch_threads(grid, group);
        });
    }
    out
}

/// Nearest-neighbor 2× upsample on fp16 GPU buffers. Returns a fresh
/// `[N, C, 2H, 2W]` GpuTensor. Used by `Upsample::forward_gpu`.
/// Zero-pad one row and one column onto the end of each `[h, w]` plane.
///
/// `c` counts planes, so a `[C, T, H, W]` volume passes `C * T`.
/// `avg_down_3d` on the GPU — the encoder down block's averaged shortcut.
#[allow(clippy::too_many_arguments)]
pub fn avg_down_3d_f16_gpu(
    input: &GpuTensor,
    in_c: usize, in_t: usize, in_h: usize, in_w: usize,
    out_c: usize, factor_t: usize, factor_s: usize,
) -> (GpuTensor, usize, usize, usize) {
    use metal::MTLSize;
    debug_assert!(matches!(input.dtype, GpuDtype::F16 | GpuDtype::Half));
    let pipe = if input.dtype.is_half() {
        &get_metal().avg_down_3d_h_pipe
    } else {
        &get_metal().avg_down_3d_pipe
    };
    let pad_t = (factor_t - in_t % factor_t) % factor_t;
    let (ot, oh, ow) = ((in_t + pad_t) / factor_t, in_h / factor_s, in_w / factor_s);
    let out = GpuTensor::new_like(input, vec![out_c, ot, oh, ow]);
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        for (i, v) in [in_c, in_t, in_h, in_w, out_c, factor_t, factor_s, pad_t]
            .iter()
            .enumerate()
        {
            let u = *v as u32;
            enc.set_bytes(2 + i as u64, 4, &u as *const _ as *const _);
        }
        enc.dispatch_threads(
            MTLSize::new(out.elements() as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    });
    (out, ot, oh, ow)
}

pub fn pad_end_1_f16_gpu(input: &GpuTensor, c: usize, h: usize, w: usize) -> GpuTensor {
    use metal::MTLSize;
    debug_assert!(matches!(input.dtype, GpuDtype::F16 | GpuDtype::Half));
    let pipe = if input.dtype.is_half() {
        &get_metal().pad_end_1_h_pipe
    } else {
        &get_metal().pad_end_1_pipe
    };
    let out = GpuTensor::new_like(input, vec![c, h + 1, w + 1]);
    with_cmd(|cmd| {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        let (c_u, h_u, w_u) = (c as u32, h as u32, w as u32);
        enc.set_bytes(2, 4, &c_u as *const _ as *const _);
        enc.set_bytes(3, 4, &h_u as *const _ as *const _);
        enc.set_bytes(4, 4, &w_u as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new(out.elements() as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    });
    out
}

pub fn nearest_upsample_2x_f16_gpu(
    input: &GpuTensor, n: usize, c: usize, h: usize, w: usize,
) -> GpuTensor {
    let pipe = if input.dtype.is_half() { &get_metal().upsample_2x_h_pipe } else { &get_metal().upsample_2x_pipe };
    use metal::MTLSize;
    debug_assert!(matches!(input.dtype, GpuDtype::F16 | GpuDtype::Half));
    let h_up = h * 2;
    let w_up = w * 2;
    let out = GpuTensor::new_like(input, vec![n, c, h_up, w_up]);
    if n == 0 || c == 0 || h == 0 || w == 0 {
        return out;
    }

    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&input.buffer), 0);
        enc.set_buffer(1, Some(&out.buffer), 0);
        let h_u = h as u32;
        let w_u = w as u32;
        enc.set_bytes(2, 4, &h_u as *const _ as *const _);
        enc.set_bytes(3, 4, &w_u as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new(w as u64, h as u64, (n * c) as u64),
            MTLSize::new(16, 16, 1),
        );
    });
    out
}

impl GpuTensor {
    /// Clone the tensor into a fresh GPU buffer (data + shape + dtype).
    /// Required when the caller needs the original after an in-place op.
    /// On M1 unified memory this is a single memcpy via `.contents()`.
    /// GPU→GPU copy via blit encoder. Avoids CPU `contents()` access entirely
    /// — critical with async-committed kernels where the source may still
    /// have writes in flight (a CPU memcpy would race; a blit serializes
    /// after prior queued work via Metal's hazard tracking).
    pub fn clone_data(&self) -> Self {
        let elements = self.elements();
        let bytes = elements * self.dtype.bytes();
        let buf = acquire_buffer(bytes);
        with_cmd(|cmd| {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(&self.buffer, 0, &buf, 0, bytes as u64);
            blit.end_encoding();
        });
        Self { buffer: buf, shape: self.shape.clone(), dtype: self.dtype, pooled: true }
    }
}

/// Release a buffer back to the shared pool.
pub fn release_pool_buffer(buf: Buffer) {
    release_buffer(buf);
}

// ============================================================================
// Exotic GPU Operators (Compact WY, Kerdock ETF, LDR FFT, Cayley SO(d),
// Symplectic Sp(2n), Tropical (max,+), AMG V-Cycle, MaxVol/ACA & FMM Attention)
// ============================================================================

fn upload_u32_slice(data: &[u32]) -> Buffer {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    upload_raw_bytes(bytes)
}

/// Compact WY Householder forward rotation on GPU: `Out[m, d] = X Q^T = X - ((X Y) T^T) Y^T`.
///
/// - `a`: `[m, d]` bf16 (`GpuDtype::F16`)
/// - `y`: `[d, k]` bf16 Householder basis matrix
/// - `t`: `[k, k]` bf16 upper-triangular factor
pub fn compact_wy_apply_f16_gpu(
    a: &GpuTensor,
    y: &GpuTensor,
    t: &GpuTensor,
    m: usize,
    d: usize,
    k: usize,
) -> GpuTensor {
    if m == 0 || d == 0 || k == 0 {
        return a.clone_data();
    }
    let w1 = GpuTensor::new_like(a, vec![m, k]);
    sgemm_f16_buf(&w1.buffer, &a.buffer, &y.buffer, m, k, d);
    let w2 = GpuTensor::new_like(a, vec![m, k]);
    sgemm_f16_a_btrans_buf(&w2.buffer, &w1.buffer, &t.buffer, m, k, k);
    let delta = GpuTensor::new_like(a, vec![m, d]);
    sgemm_f16_a_btrans_buf(&delta.buffer, &w2.buffer, &y.buffer, m, d, k);
    let mut out = a.clone_data();
    eadd_scaled_f16_gpu(&mut out, &delta, -1.0);
    out
}

/// Compact WY Householder inverse rotation on GPU: `Out[m, d] = X Q = X - ((X Y) T) Y^T`.
///
/// Matches right-rotated weights `W' = W Q` so `(X Q) (W Q)^T = X W^T` identically.
pub fn compact_wy_apply_inverse_f16_gpu(
    a: &GpuTensor,
    y: &GpuTensor,
    t: &GpuTensor,
    m: usize,
    d: usize,
    k: usize,
) -> GpuTensor {
    if m == 0 || d == 0 || k == 0 {
        return a.clone_data();
    }
    let w1 = GpuTensor::new_like(a, vec![m, k]);
    sgemm_f16_buf(&w1.buffer, &a.buffer, &y.buffer, m, k, d);
    let w2 = GpuTensor::new_like(a, vec![m, k]);
    sgemm_f16_buf(&w2.buffer, &w1.buffer, &t.buffer, m, k, k);
    let delta = GpuTensor::new_like(a, vec![m, d]);
    sgemm_f16_a_btrans_buf(&delta.buffer, &w2.buffer, &y.buffer, m, d, k);
    let mut out = a.clone_data();
    eadd_scaled_f16_gpu(&mut out, &delta, -1.0);
    out
}

/// Build bit-packed `u32` Kerdock / Gold MUB diagonal sign masks matching
/// [`klearu_accel::etf::AnalyticEtf`] for direct GPU upload into [`etf_mlp_f16_gpu`].
///
/// Layout: `[num_bases * dim.div_ceil(32)]` `u32` words; bit `(i & 31)` of word `(i >> 5)` is `1`
/// for `-1.0` and `0` for `+1.0`.
pub fn etf_sign_masks_u32(dim: usize, num_bases: usize) -> Vec<u32> {
    assert!(
        dim >= 4 && dim.is_power_of_two(),
        "etf_sign_masks_u32: dim must be power of 2 >= 4, got {dim}"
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
            _ => panic!("unsupported GF(2^r) degree {deg}"),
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
    if n.is_multiple_of(2) {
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

/// Zero-weight-matrix Kerdock MUB ETF sparse-superposition MLP on Metal GPU (`dim <= 512`, power of 2):
/// `y = F^T (top_k_silu(gate_scale * (F x) + gate_bias) * out_scale)`.
#[allow(clippy::too_many_arguments)]
pub fn etf_mlp_f16_gpu(
    x: &GpuTensor,
    sign_masks_u32: &Buffer,
    gate_scale: &Buffer,
    gate_bias: &Buffer,
    out_scale: &Buffer,
    batch: usize,
    dim: usize,
    num_bases: usize,
    top_k: usize,
) -> GpuTensor {
    use metal::MTLSize;
    assert!(
        dim >= 4 && dim <= 512 && dim.is_power_of_two(),
        "etf_mlp_f16_gpu: dim must be power of 2 in 4..=512, got {dim}"
    );
    assert!(num_bases >= 1, "etf_mlp_f16_gpu: num_bases must be >= 1");
    let out = GpuTensor::new_like(x, vec![batch, dim]);
    if batch == 0 {
        return out;
    }

    let backend = get_metal();
    let atoms = num_bases * dim;
    let wpb = dim.div_ceil(32) as u32;
    let scale = 1.0f32 / (num_bases as f32).sqrt();
    let (bu, du, mu) = (batch as u32, dim as u32, num_bases as u32);

    // 1. Analysis sign expansion: x[batch, dim] -> signed[batch * num_bases, dim]
    let z_signed = GpuTensor::new_like(x, vec![batch * num_bases, dim]);
    let mode_an: u32 = 0;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.etf_apply_signs_bf16_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(sign_masks_u32), 0);
        enc.set_buffer(2, Some(&z_signed.buffer), 0);
        enc.set_bytes(3, 4, &bu as *const _ as *const _);
        enc.set_bytes(4, 4, &du as *const _ as *const _);
        enc.set_bytes(5, 4, &mu as *const _ as *const _);
        enc.set_bytes(6, 4, &wpb as *const _ as *const _);
        enc.set_bytes(7, 4, &mode_an as *const _ as *const _);
        enc.set_bytes(8, 4, &scale as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new((batch * atoms) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });

    // 2. Orthonormal FWHT per base: [batch * num_bases, dim]
    let z = fwht_block_f16_gpu(&z_signed, batch * num_bases, dim, dim);

    // 3. Per-row affine + SiLU + top-k sparse keep + out_scale: [batch, atoms]
    let h = GpuTensor::new_like(x, vec![batch, atoms]);
    let atoms_u = atoms as u32;
    let topk_u = top_k as u32;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.etf_topk_silu_affine_bf16_pipe);
        enc.set_buffer(0, Some(&z.buffer), 0);
        enc.set_buffer(1, Some(gate_scale), 0);
        enc.set_buffer(2, Some(gate_bias), 0);
        enc.set_buffer(3, Some(out_scale), 0);
        enc.set_buffer(4, Some(&h.buffer), 0);
        enc.set_bytes(5, 4, &atoms_u as *const _ as *const _);
        enc.set_bytes(6, 4, &topk_u as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(batch as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });

    // 4. Synthesis FWHT per base: [batch * num_bases, dim]
    let h_fwht = fwht_block_f16_gpu(&h, batch * num_bases, dim, dim);

    // 5. Synthesis sign reduction across bases: [batch, dim]
    let mode_syn: u32 = 1;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.etf_apply_signs_bf16_pipe);
        enc.set_buffer(0, Some(&h_fwht.buffer), 0);
        enc.set_buffer(1, Some(sign_masks_u32), 0);
        enc.set_buffer(2, Some(&out.buffer), 0);
        enc.set_bytes(3, 4, &bu as *const _ as *const _);
        enc.set_bytes(4, 4, &du as *const _ as *const _);
        enc.set_bytes(5, 4, &mu as *const _ as *const _);
        enc.set_bytes(6, 4, &wpb as *const _ as *const _);
        enc.set_bytes(7, 4, &mode_syn as *const _ as *const _);
        enc.set_bytes(8, 4, &scale as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new((batch * dim) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });

    out
}

/// Precompute and upload `(G_hat, H_hat, twist)` complex `float2` GPU buffers from a
/// [`klearu_accel::ldr::LdrOperator`] for repeated `O(alpha * n log n)` calls to [`ldr_apply_f16_gpu`].
pub fn upload_ldr_operator_gpu(op: &klearu_accel::ldr::LdrOperator) -> (Buffer, Buffer, Buffer) {
    use klearu_accel::ldr::{fft_f32_real, fft_inplace, Complex};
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
    (
        upload_f32_buffer(&g_hat_f32),
        upload_f32_buffer(&h_hat_f32),
        upload_f32_buffer(&twist_f32),
    )
}

/// Apply a Low-Displacement-Rank (`LDR`) operator `M = sum_j Z_1(g_j) Z_{-1}(h_j)` to a batch of
/// rows `x[batch, n]` (`bf16`, power-of-2 `n <= 1024`) in `O(alpha * n log n)` on Metal GPU.
pub fn ldr_apply_f16_gpu(
    x: &GpuTensor,
    g_hat: &Buffer,
    h_hat: &Buffer,
    twist: &Buffer,
    batch: usize,
    n: usize,
    alpha: usize,
) -> GpuTensor {
    use metal::MTLSize;
    assert!(
        n >= 1 && n <= 1024 && n.is_power_of_two(),
        "ldr_apply_f16_gpu: n must be power of 2 in 1..=1024, got {n}"
    );
    let out = GpuTensor::new_like(x, vec![batch, n]);
    if batch == 0 {
        return out;
    }
    if alpha == 0 {
        zero_buffer(&out.buffer, batch * n * 2);
        return out;
    }
    let backend = get_metal();
    let nu = n as u32;
    let au = alpha as u32;
    let log2_n = n.trailing_zeros();
    let tpg = n.min(512) as u64;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.ldr_fft_apply_bf16_pipe);
        enc.set_buffer(0, Some(&x.buffer), 0);
        enc.set_buffer(1, Some(g_hat), 0);
        enc.set_buffer(2, Some(h_hat), 0);
        enc.set_buffer(3, Some(twist), 0);
        enc.set_buffer(4, Some(&out.buffer), 0);
        enc.set_bytes(5, 4, &nu as *const _ as *const _);
        enc.set_bytes(6, 4, &au as *const _ as *const _);
        enc.set_bytes(7, 4, &log2_n as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(batch as u64, 1, 1), MTLSize::new(tpg, 1, 1));
    });
    out
}

/// Non-Abelian `SO(d)` Cayley Rotor GPU operator via Sherman–Morrison–Woodbury:
/// `P = X W`, `T = P M_inv^T`, `Out = X - 2 T W^T`.
///
/// - `x`: `[batch, d]` bf16
/// - `w_uv`: `[d, k2]` bf16 (`W = [U, V]`, `k2 = 2 * rank`)
/// - `m_inv`: `[k2, k2]` bf16 (`J (I + G J)^{-1}` for forward `Q`, or `-J (I - G J)^{-1}` for inverse `Q^T`)
pub fn cayley_rotor_apply_f16_gpu(
    x: &GpuTensor,
    w_uv: &GpuTensor,
    m_inv: &GpuTensor,
    batch: usize,
    d: usize,
    k2: usize,
) -> GpuTensor {
    if batch == 0 || d == 0 || k2 == 0 {
        return x.clone_data();
    }
    let p = GpuTensor::new_like(x, vec![batch, k2]);
    sgemm_f16_buf(&p.buffer, &x.buffer, &w_uv.buffer, batch, k2, d);
    let t = GpuTensor::new_like(x, vec![batch, k2]);
    sgemm_f16_a_btrans_buf(&t.buffer, &p.buffer, &m_inv.buffer, batch, k2, k2);
    let delta = GpuTensor::new_like(x, vec![batch, d]);
    sgemm_f16_a_btrans_buf(&delta.buffer, &t.buffer, &w_uv.buffer, batch, d, k2);
    let mut out = x.clone_data();
    eadd_scaled_f16_gpu(&mut out, &delta, -2.0);
    out
}

/// Conservative Hamiltonian energy gradient on GPU: `g = W^T phi(W x + b)` (`[batch, half_d]`).
#[allow(clippy::too_many_arguments)]
fn symplectic_energy_grad_f16_gpu(
    x: &GpuTensor,
    w: &Buffer,
    b: &Buffer,
    batch: usize,
    half_d: usize,
    hidden: usize,
    act_kind: u32,
) -> GpuTensor {
    use metal::MTLSize;
    let mut act = GpuTensor::new_like(x, vec![batch, hidden]);
    sgemm_f16_a_btrans_epilogue_gpu(&mut act, x, w, None, false, batch, hidden, half_d);

    let backend = get_metal();
    let hidden_u = hidden as u32;
    let total_u = (batch * hidden) as u32;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.symplectic_bias_act_bf16_pipe);
        enc.set_buffer(0, Some(&act.buffer), 0);
        enc.set_buffer(1, Some(b), 0);
        enc.set_bytes(2, 4, &hidden_u as *const _ as *const _);
        enc.set_bytes(3, 4, &act_kind as *const _ as *const _);
        enc.set_bytes(4, 4, &total_u as *const _ as *const _);
        enc.dispatch_threads(MTLSize::new(total_u as u64, 1, 1), MTLSize::new(256, 1, 1));
    });

    let g = GpuTensor::new_like(x, vec![batch, half_d]);
    sgemm_f16_buf(&g.buffer, &act.buffer, w, batch, half_d, hidden);
    g
}

/// Exact volume-preserving Symplectic `Sp(2n)` Strang–Verlet leapfrog forward step on GPU:
/// 1. `p <- p - (dt/2) grad V(q)`
/// 2. `q <- q + dt     grad T(p)`
/// 3. `p <- p - (dt/2) grad V(q)`
///
/// `act_kind`: `0 = Tanh`, `1 = SiLU`, `2 = Sigmoid`.
#[allow(clippy::too_many_arguments)]
pub fn symplectic_block_forward_f16_gpu(
    q: &mut GpuTensor,
    p: &mut GpuTensor,
    w_v: &Buffer,
    b_v: &Buffer,
    w_t: &Buffer,
    b_t: &Buffer,
    batch: usize,
    half_d: usize,
    hidden: usize,
    dt: f32,
    act_kind: u32,
) {
    if batch == 0 || half_d == 0 || hidden == 0 {
        return;
    }
    let half_dt = 0.5 * dt;
    let gv0 = symplectic_energy_grad_f16_gpu(q, w_v, b_v, batch, half_d, hidden, act_kind);
    eadd_scaled_f16_gpu(p, &gv0, -half_dt);
    let gt = symplectic_energy_grad_f16_gpu(p, w_t, b_t, batch, half_d, hidden, act_kind);
    eadd_scaled_f16_gpu(q, &gt, dt);
    let gv1 = symplectic_energy_grad_f16_gpu(q, w_v, b_v, batch, half_d, hidden, act_kind);
    eadd_scaled_f16_gpu(p, &gv1, -half_dt);
}

/// Exact analytical inverse of [`symplectic_block_forward_f16_gpu`] (time-reversed Strang–Verlet):
/// recovers `(q_0, p_0)` from `(q_1, p_1)` with zero saved activations.
#[allow(clippy::too_many_arguments)]
pub fn symplectic_block_inverse_f16_gpu(
    q: &mut GpuTensor,
    p: &mut GpuTensor,
    w_v: &Buffer,
    b_v: &Buffer,
    w_t: &Buffer,
    b_t: &Buffer,
    batch: usize,
    half_d: usize,
    hidden: usize,
    dt: f32,
    act_kind: u32,
) {
    symplectic_block_forward_f16_gpu(q, p, w_v, b_v, w_t, b_t, batch, half_d, hidden, -dt, act_kind);
}

/// Tropical `(max, +)` FP32 matmul on Metal GPU (`zero multiplications`):
/// `C[i, j] = max_{p=0..k} (A[i, p] + B[j, p])`.
pub fn tropical_matmul_nt_f32_gpu(
    a: &GpuTensor,
    b: &GpuTensor,
    m: usize,
    n: usize,
    k: usize,
) -> GpuTensor {
    use metal::MTLSize;
    debug_assert_eq!(a.dtype, GpuDtype::F32);
    debug_assert_eq!(b.dtype, GpuDtype::F32);
    let out = GpuTensor::new_f32(vec![m, n]);
    if m == 0 || n == 0 {
        return out;
    }
    let backend = get_metal();
    let (mu, nu, ku) = (m as u32, n as u32, k as u32);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.tropical_matmul_nt_f32_pipe);
        enc.set_buffer(0, Some(&a.buffer), 0);
        enc.set_buffer(1, Some(&b.buffer), 0);
        enc.set_buffer(2, Some(&out.buffer), 0);
        enc.set_bytes(3, 4, &mu as *const _ as *const _);
        enc.set_bytes(4, 4, &nu as *const _ as *const _);
        enc.set_bytes(5, 4, &ku as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(16) as u64, m.div_ceil(16) as u64, 1),
            MTLSize::new(16, 16, 1),
        );
    });
    out
}

/// 100% multiplier-free INT8 tropical `(max, +)` matmul on Metal GPU:
/// `C_i16[i, j] = max_{p=0..k} ((A_i8[i, p] as i16) + (B_i8[j, p] as i16))`.
/// Returns an `i16` raw Metal buffer of length `m * n * 2` bytes.
pub fn tropical_matmul_nt_i8_gpu(
    a_i8: &Buffer,
    b_i8: &Buffer,
    m: usize,
    n: usize,
    k: usize,
) -> Buffer {
    use metal::MTLSize;
    let out = acquire_buffer((m * n * 2).max(16));
    if m == 0 || n == 0 {
        return out;
    }
    let backend = get_metal();
    let (mu, nu, ku) = (m as u32, n as u32, k as u32);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.tropical_matmul_nt_i8_pipe);
        enc.set_buffer(0, Some(a_i8), 0);
        enc.set_buffer(1, Some(b_i8), 0);
        enc.set_buffer(2, Some(&out), 0);
        enc.set_bytes(3, 4, &mu as *const _ as *const _);
        enc.set_bytes(4, 4, &nu as *const _ as *const _);
        enc.set_bytes(5, 4, &ku as *const _ as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(n.div_ceil(16) as u64, m.div_ceil(16) as u64, 1),
            MTLSize::new(16, 16, 1),
        );
    });
    out
}

/// GPU-accelerated multiplication-free tropical `(max, +)` attention top-`k` candidate routing.
///
/// Lifts `q[seq_q, head_dim]` and `k[seq_k, head_dim]` (`bf16`) into sign-split log-magnitude
/// space on GPU, scores all pairs via [`tropical_matmul_nt_f32_gpu`], and returns the top-`top_k`
/// distinct key indices per query sorted by descending tropical alignment score.
pub fn tropical_attention_candidates_gpu(
    q: &GpuTensor,
    k: &GpuTensor,
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    top_k: usize,
) -> Vec<Vec<usize>> {
    use metal::MTLSize;
    let k_sel = top_k.min(seq_k);
    if seq_q == 0 {
        return Vec::new();
    }
    if k_sel == 0 {
        return vec![Vec::new(); seq_q];
    }
    if head_dim == 0 {
        return vec![(0..k_sel).collect(); seq_q];
    }

    let backend = get_metal();
    let dim2 = head_dim * 2;
    let q_lift = GpuTensor::new_f32(vec![seq_q, dim2]);
    let k_same = GpuTensor::new_f32(vec![seq_k, dim2]);
    let k_opp = GpuTensor::new_f32(vec![seq_k, dim2]);

    let d_u = head_dim as u32;
    let sq_u = seq_q as u32;
    let sk_u = seq_k as u32;
    let no_opp: u32 = 0;
    let yes_opp: u32 = 1;

    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.tropical_lift_bf16_to_f32_pipe);
        enc.set_buffer(0, Some(&q.buffer), 0);
        enc.set_buffer(1, Some(&q_lift.buffer), 0);
        enc.set_buffer(2, Some(&q_lift.buffer), 0);
        enc.set_bytes(3, 4, &sq_u as *const _ as *const _);
        enc.set_bytes(4, 4, &d_u as *const _ as *const _);
        enc.set_bytes(5, 4, &no_opp as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new((seq_q * head_dim) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.tropical_lift_bf16_to_f32_pipe);
        enc.set_buffer(0, Some(&k.buffer), 0);
        enc.set_buffer(1, Some(&k_same.buffer), 0);
        enc.set_buffer(2, Some(&k_opp.buffer), 0);
        enc.set_bytes(3, 4, &sk_u as *const _ as *const _);
        enc.set_bytes(4, 4, &d_u as *const _ as *const _);
        enc.set_bytes(5, 4, &yes_opp as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new((seq_k * head_dim) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });

    let s_pos_gpu = tropical_matmul_nt_f32_gpu(&q_lift, &k_same, seq_q, seq_k, dim2);
    let s_neg_gpu = tropical_matmul_nt_f32_gpu(&q_lift, &k_opp, seq_q, seq_k, dim2);
    let s_pos = s_pos_gpu.download_to_f32();
    let s_neg = s_neg_gpu.download_to_f32();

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

#[allow(clippy::too_many_arguments)]
fn dispatch_amg_jacobi_2d_f32(
    u_in: &Buffer,
    rhs: &Buffer,
    out: &Buffer,
    c: usize,
    h: usize,
    w: usize,
    lambda: f32,
    omega: f32,
    mode: u32,
) {
    use metal::MTLSize;
    let backend = get_metal();
    let (cu, hu, wu) = (c as u32, h as u32, w as u32);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.amg_jacobi_smooth_2d_f32_pipe);
        enc.set_buffer(0, Some(u_in), 0);
        enc.set_buffer(1, Some(rhs), 0);
        enc.set_buffer(2, Some(out), 0);
        enc.set_bytes(3, 4, &cu as *const _ as *const _);
        enc.set_bytes(4, 4, &hu as *const _ as *const _);
        enc.set_bytes(5, 4, &wu as *const _ as *const _);
        enc.set_bytes(6, 4, &lambda as *const _ as *const _);
        enc.set_bytes(7, 4, &omega as *const _ as *const _);
        enc.set_bytes(8, 4, &mode as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new(w as u64, h as u64, c as u64),
            MTLSize::new(16.min(w as u64).max(1), 16.min(h as u64).max(1), 1),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn amg_vcycle_level_f32(
    u: &mut Buffer,
    rhs: &Buffer,
    c: usize,
    h: usize,
    w: usize,
    level: usize,
    lambda: f32,
    pre_smooth: usize,
    post_smooth: usize,
) {
    use metal::MTLSize;
    const OMEGA: f32 = 2.0 / 3.0;
    let n_bytes = c * h * w * 4;
    let mut tmp = acquire_buffer(n_bytes);

    for _ in 0..pre_smooth {
        dispatch_amg_jacobi_2d_f32(u, rhs, &tmp, c, h, w, lambda, OMEGA, 0);
        std::mem::swap(u, &mut tmp);
    }

    if level > 1 && (h > 2 || w > 2) {
        let hc = (h / 2).max(1);
        let wc = (w / 2).max(1);
        // Residual r_f = rhs - A u into tmp
        dispatch_amg_jacobi_2d_f32(u, rhs, &tmp, c, h, w, lambda, OMEGA, 1);

        // Restrict r_c = R r_f
        let r_c = acquire_buffer(c * hc * wc * 4);
        let backend = get_metal();
        let (cu, hfu, wfu, hcu, wcu) = (c as u32, h as u32, w as u32, hc as u32, wc as u32);
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.amg_restrict_2d_f32_pipe);
            enc.set_buffer(0, Some(&tmp), 0);
            enc.set_buffer(1, Some(&r_c), 0);
            enc.set_bytes(2, 4, &cu as *const _ as *const _);
            enc.set_bytes(3, 4, &hfu as *const _ as *const _);
            enc.set_bytes(4, 4, &wfu as *const _ as *const _);
            enc.set_bytes(5, 4, &hcu as *const _ as *const _);
            enc.set_bytes(6, 4, &wcu as *const _ as *const _);
            enc.dispatch_threads(
                MTLSize::new(wc as u64, hc as u64, c as u64),
                MTLSize::new(16.min(wc as u64).max(1), 16.min(hc as u64).max(1), 1),
            );
        });

        // Coarse-grid error solve A_c e_c = r_c starting from e_c = 0
        let mut e_c = acquire_buffer(c * hc * wc * 4);
        zero_buffer(&e_c, c * hc * wc * 4);
        amg_vcycle_level_f32(
            &mut e_c,
            &r_c,
            c,
            hc,
            wc,
            level - 1,
            lambda * 0.25,
            pre_smooth,
            post_smooth,
        );

        // Prolongate & add correction: u += P e_c
        let alpha = 1.0f32;
        with_compute_encoder(|enc| {
            enc.set_compute_pipeline_state(&backend.amg_prolong_add_2d_f32_pipe);
            enc.set_buffer(0, Some(&e_c), 0);
            enc.set_buffer(1, Some(u), 0);
            enc.set_bytes(2, 4, &cu as *const _ as *const _);
            enc.set_bytes(3, 4, &hfu as *const _ as *const _);
            enc.set_bytes(4, 4, &wfu as *const _ as *const _);
            enc.set_bytes(5, 4, &hcu as *const _ as *const _);
            enc.set_bytes(6, 4, &wcu as *const _ as *const _);
            enc.set_bytes(7, 4, &alpha as *const _ as *const _);
            enc.dispatch_threads(
                MTLSize::new(w as u64, h as u64, c as u64),
                MTLSize::new(16.min(w as u64).max(1), 16.min(h as u64).max(1), 1),
            );
        });

        release_buffer(r_c);
        release_buffer(e_c);
    }

    for _ in 0..post_smooth {
        dispatch_amg_jacobi_2d_f32(u, rhs, &tmp, c, h, w, lambda, OMEGA, 0);
        std::mem::swap(u, &mut tmp);
    }

    release_buffer(tmp);
}

/// GPU-accelerated multi-level Algebraic Multigrid (AMG) 2D V-cycle latent denoiser on `[C, H, W]` bf16.
#[allow(clippy::too_many_arguments)]
pub fn amg_vcycle_denoise_f16_gpu(
    x: &GpuTensor,
    channels: usize,
    height: usize,
    width: usize,
    levels: usize,
    blend: f32,
    pre_smooth: usize,
    post_smooth: usize,
) -> GpuTensor {
    let total = channels * height * width;
    if total == 0 || levels == 0 || blend <= 0.0 {
        return x.clone_data();
    }
    let rhs_f32 = acquire_buffer(total * 4);
    cast_bf16_to_f32_buf(&x.buffer, &rhs_f32, total);

    let mut u_f32 = acquire_buffer(total * 4);
    with_cmd(|cmd| {
        let blit = cmd.new_blit_command_encoder();
        blit.copy_from_buffer(&rhs_f32, 0, &u_f32, 0, (total * 4) as u64);
        blit.end_encoding();
    });

    amg_vcycle_level_f32(
        &mut u_f32,
        &rhs_f32,
        channels,
        height,
        width,
        levels,
        0.5,
        pre_smooth.max(1),
        post_smooth.max(1),
    );

    let out = GpuTensor::new_like(x, x.shape.clone());
    if blend < 1.0 {
        let blended = acquire_buffer(total * 4);
        dispatch_amg_jacobi_2d_f32(
            &u_f32,
            &rhs_f32,
            &blended,
            channels,
            height,
            width,
            0.0,
            blend.clamp(0.0, 1.0),
            2,
        );
        cast_f32_to_bf16_buf(&blended, &out.buffer, total);
        release_buffer(blended);
    } else {
        cast_f32_to_bf16_buf(&u_f32, &out.buffer, total);
    }

    release_buffer(u_f32);
    release_buffer(rhs_f32);
    out
}

fn dispatch_gather_rows_bf16(
    src: &Buffer,
    indices_u32: &Buffer,
    dst: &Buffer,
    n_rows: usize,
    d: usize,
) {
    use metal::MTLSize;
    if n_rows == 0 || d == 0 {
        return;
    }
    let backend = get_metal();
    let (nr_u, d_u) = (n_rows as u32, d as u32);
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.gather_rows_bf16_pipe);
        enc.set_buffer(0, Some(src), 0);
        enc.set_buffer(1, Some(indices_u32), 0);
        enc.set_buffer(2, Some(dst), 0);
        enc.set_bytes(3, 4, &nr_u as *const _ as *const _);
        enc.set_bytes(4, 4, &d_u as *const _ as *const _);
        enc.dispatch_threads(
            MTLSize::new((n_rows * d) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn dispatch_row_exp_shift_bf16(
    logits: &Buffer,
    col_bias: Option<&Buffer>,
    out_exp: &Buffer,
    row_max: &Buffer,
    row_sum: &Buffer,
    rows: usize,
    cols: usize,
    scale: f32,
    normalize: bool,
) {
    use metal::MTLSize;
    if rows == 0 || cols == 0 {
        return;
    }
    let backend = get_metal();
    let cols_u = cols as u32;
    let flags: u32 = (col_bias.is_some() as u32) | ((normalize as u32) << 1);
    let bias_bind = col_bias.unwrap_or(row_max);
    let tpg = cols.next_power_of_two().clamp(32, 256) as u64;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.row_exp_shift_bf16_pipe);
        enc.set_buffer(0, Some(logits), 0);
        enc.set_buffer(1, Some(bias_bind), 0);
        enc.set_buffer(2, Some(out_exp), 0);
        enc.set_buffer(3, Some(row_max), 0);
        enc.set_buffer(4, Some(row_sum), 0);
        enc.set_bytes(5, 4, &cols_u as *const _ as *const _);
        enc.set_bytes(6, 4, &scale as *const _ as *const _);
        enc.set_bytes(7, 4, &flags as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
    });
}

#[allow(clippy::too_many_arguments)]
fn dispatch_fmm_far_accumulate_bf16(
    o_acc: &Buffer,
    m_acc: &Buffer,
    l_acc: &Buffer,
    o_add: &Buffer,
    m_add: &Buffer,
    l_add: &Buffer,
    dst_rows: Option<&Buffer>,
    n_rows: usize,
    d: usize,
) {
    use metal::MTLSize;
    if n_rows == 0 || d == 0 {
        return;
    }
    let backend = get_metal();
    let d_u = d as u32;
    let use_idx: u32 = dst_rows.is_some() as u32;
    let idx_bind = dst_rows.unwrap_or(m_acc);
    let tpg = d.next_power_of_two().clamp(32, 256) as u64;
    with_compute_encoder(|enc| {
        enc.set_compute_pipeline_state(&backend.fmm_far_accumulate_bf16_pipe);
        enc.set_buffer(0, Some(o_acc), 0);
        enc.set_buffer(1, Some(m_acc), 0);
        enc.set_buffer(2, Some(l_acc), 0);
        enc.set_buffer(3, Some(o_add), 0);
        enc.set_buffer(4, Some(m_add), 0);
        enc.set_buffer(5, Some(l_add), 0);
        enc.set_buffer(6, Some(idx_bind), 0);
        enc.set_bytes(7, 4, &d_u as *const _ as *const _);
        enc.set_bytes(8, 4, &use_idx as *const _ as *const _);
        enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(tpg, 1, 1));
    });
}

/// Hybrid Metal-GPU + tiny-`r×r`-CPU MaxVol / Adaptive Cross Approximation nonlinear softmax
/// attention (`q: [seq, nh*d]`, `k,v: [seq, nkv*d]` flat LH `bf16` -> `[seq, nh*d]` `bf16`).
///
/// Runs all heavy `O(N r d)` row gathers, logit GEMMs, shifted exponentials, `R @ V`, and
/// `Alpha @ P` reconstructions on Metal while keeping only the tiny `r×r` pivot MaxVol/LU on CPU.
#[allow(clippy::too_many_arguments)]
pub fn maxvol_aca_attention_f16_gpu(
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: &crate::exotic_attn::MaxVolAcaConfig,
) -> GpuTensor {
    use crate::exotic_attn::{aca_discover_pivots, maxvol_refine, solve_core_matrix_f64};
    assert!(num_heads > 0 && num_kv_heads > 0 && head_dim > 0);
    assert!(num_heads.is_multiple_of(num_kv_heads));
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    if seq_len == 0 {
        return GpuTensor::new_like(q, vec![0, q_dim]);
    }

    use rayon::prelude::*;

    let d = head_dim;
    let heads_per_kv = num_heads / num_kv_heads;
    let scale_f32 = 1.0f32 / (d as f32).sqrt();
    let r_target = config.rank.max(1).min(seq_len);

    let was_in_batch = CURRENT_CMD.with(|c| c.borrow().is_some());

    // Pre-slice all Q and KV heads in one GPU batch.
    begin_batch();
    let mut k_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_gpu_heads = Vec::with_capacity(num_kv_heads);
    for kvh in 0..num_kv_heads {
        k_gpu_heads.push(slice_cols_f16_gpu(k, seq_len, kv_dim, kvh * d, d));
        v_gpu_heads.push(slice_cols_f16_gpu(v, seq_len, kv_dim, kvh * d, d));
    }
    let mut q_gpu_heads = Vec::with_capacity(num_heads);
    for hi in 0..num_heads {
        q_gpu_heads.push(slice_cols_f16_gpu(q, seq_len, q_dim, hi * d, d));
    }

    let out_hl = GpuTensor::new_like(q, vec![1, num_heads, seq_len, d]);

    if r_target >= seq_len {
        // Exact GPU attention when rank covers full sequence (all heads in one batch).
        let scores = GpuTensor::new_like(q, vec![seq_len, seq_len]);
        let probs = GpuTensor::new_like(q, vec![seq_len, seq_len]);
        let oh = GpuTensor::new_like(q, vec![seq_len, d]);
        let rmax = acquire_buffer(seq_len * 4);
        let rsum = acquire_buffer(seq_len * 4);
        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            sgemm_f16_a_btrans_buf(
                &scores.buffer,
                &q_gpu_heads[hi].buffer,
                &k_gpu_heads[kvh].buffer,
                seq_len,
                seq_len,
                d,
            );
            dispatch_row_exp_shift_bf16(
                &scores.buffer,
                None,
                &probs.buffer,
                &rmax,
                &rsum,
                seq_len,
                seq_len,
                scale_f32,
                true,
            );
            sgemm_f16_buf(
                &oh.buffer,
                &probs.buffer,
                &v_gpu_heads[kvh].buffer,
                seq_len,
                d,
                seq_len,
            );
            blit_copy_f16(&oh.buffer, 0, &out_hl.buffer, hi * seq_len * d, seq_len * d);
        }
        release_buffer(rmax);
        release_buffer(rsum);
    } else {
        // Step 1: Download Q/K heads (1 single flush!) and run ACA pivot discovery in parallel across heads.
        let k_cpu_heads: Vec<Vec<f32>> =
            k_gpu_heads.iter().map(|kh| kh.download_to_f32()).collect();
        let q_cpu_heads: Vec<Vec<f32>> =
            q_gpu_heads.iter().map(|qh| qh.download_to_f32()).collect();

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

        // Step 2a: All heads' K_J gather + S_C = Q_h K_J^T + C_norm in ONE Metal batch!
        begin_batch();
        let mut step2_gpu = Vec::with_capacity(num_heads);
        let mut step2_holds = Vec::with_capacity(num_heads);
        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            let r = aca_pivots[hi].0.len();
            let col_piv_u32: Vec<u32> = aca_pivots[hi].1.iter().map(|&j| j as u32).collect();
            let col_piv_buf = upload_u32_slice(&col_piv_u32);
            let k_piv_gpu = GpuTensor::new_like(q, vec![r, d]);
            dispatch_gather_rows_bf16(&k_gpu_heads[kvh].buffer, &col_piv_buf, &k_piv_gpu.buffer, r, d);

            let s_c_gpu = GpuTensor::new_like(q, vec![seq_len, r]);
            sgemm_f16_a_btrans_buf(
                &s_c_gpu.buffer,
                &q_gpu_heads[hi].buffer,
                &k_piv_gpu.buffer,
                seq_len,
                r,
                d,
            );

            let c_norm_gpu = GpuTensor::new_like(q, vec![seq_len, r]);
            let row_max_c_buf = acquire_buffer(seq_len * 4);
            let row_sum_c_buf = acquire_buffer(seq_len * 4);
            dispatch_row_exp_shift_bf16(
                &s_c_gpu.buffer,
                None,
                &c_norm_gpu.buffer,
                &row_max_c_buf,
                &row_sum_c_buf,
                seq_len,
                r,
                scale_f32,
                false,
            );
            step2_gpu.push((c_norm_gpu, row_max_c_buf, row_sum_c_buf));
            step2_holds.push((col_piv_buf, k_piv_gpu, s_c_gpu));
        }

        // Download Step 2 results (1 flush total across all heads) and run MaxVol refinement in parallel.
        let mut step2_cpu = Vec::with_capacity(num_heads);
        for (c_norm_gpu, row_max_c_buf, row_sum_c_buf) in step2_gpu {
            let c_norm_f32 = c_norm_gpu.download_to_f32();
            let row_max_c_f32 =
                GpuTensor::from_buffer(row_max_c_buf.clone(), vec![seq_len], GpuDtype::F32)
                    .download_to_f32();
            release_buffer(row_max_c_buf);
            release_buffer(row_sum_c_buf);
            step2_cpu.push((c_norm_f32, row_max_c_f32));
        }
        drop(step2_holds);

        let refined: Vec<(Vec<usize>, Vec<f64>, Vec<f32>)> = step2_cpu
            .into_par_iter()
            .zip(aca_pivots.into_par_iter())
            .map(|((c_norm_f32, row_max_c_f32), (mut row_pivots, _col_pivots))| {
                let r = row_pivots.len();
                let c_f64: Vec<f64> = c_norm_f32.iter().map(|&v| v as f64).collect();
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

        // Step 3: All heads' Q_I gather + S_R = Q_I K_h^T + R_mat + RV = R_mat @ V_h in ONE Metal batch!
        begin_batch();
        let mut step3_gpu = Vec::with_capacity(num_heads);
        let mut step3_holds = Vec::with_capacity(num_heads);
        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            let row_pivots = &refined[hi].0;
            let r = row_pivots.len();
            let row_piv_u32: Vec<u32> = row_pivots.iter().map(|&i| i as u32).collect();
            let row_piv_buf = upload_u32_slice(&row_piv_u32);
            let q_piv_gpu = GpuTensor::new_like(q, vec![r, d]);
            dispatch_gather_rows_bf16(&q_gpu_heads[hi].buffer, &row_piv_buf, &q_piv_gpu.buffer, r, d);

            let s_r_gpu = GpuTensor::new_like(q, vec![r, seq_len]);
            sgemm_f16_a_btrans_buf(
                &s_r_gpu.buffer,
                &q_piv_gpu.buffer,
                &k_gpu_heads[kvh].buffer,
                r,
                seq_len,
                d,
            );

            let r_mat_gpu = GpuTensor::new_like(q, vec![r, seq_len]);
            let m_r_buf = acquire_buffer(r * 4);
            let r_ones_buf = acquire_buffer(r * 4);
            dispatch_row_exp_shift_bf16(
                &s_r_gpu.buffer,
                None,
                &r_mat_gpu.buffer,
                &m_r_buf,
                &r_ones_buf,
                r,
                seq_len,
                scale_f32,
                false,
            );

            let rv_gpu = GpuTensor::new_like(q, vec![r, d]);
            sgemm_f16_buf(
                &rv_gpu.buffer,
                &r_mat_gpu.buffer,
                &v_gpu_heads[kvh].buffer,
                r,
                d,
                seq_len,
            );
            step3_gpu.push((rv_gpu, m_r_buf, r_ones_buf, r));
            step3_holds.push((row_piv_buf, q_piv_gpu, s_r_gpu, r_mat_gpu));
        }

        let mut step3_cpu = Vec::with_capacity(num_heads);
        for (rv_gpu, m_r_buf, r_ones_buf, r) in step3_gpu {
            let rv_f32 = rv_gpu.download_to_f32();
            let m_r_f32 =
                GpuTensor::from_buffer(m_r_buf.clone(), vec![r], GpuDtype::F32).download_to_f32();
            let r_ones_f32 =
                GpuTensor::from_buffer(r_ones_buf.clone(), vec![r], GpuDtype::F32)
                    .download_to_f32();
            release_buffer(m_r_buf);
            release_buffer(r_ones_buf);
            step3_cpu.push((rv_f32, m_r_f32, r_ones_f32));
        }
        drop(step3_holds);

        // Step 4a: Tiny r x r core LU solve + Alpha weights in parallel across all heads!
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

        // Step 4b: All heads' final O_h = Alpha [seq, r] @ P [r, d] in ONE Metal batch!
        begin_batch();
        let oh_gpu = GpuTensor::new_like(q, vec![seq_len, d]);
        let mut step4_holds = Vec::with_capacity(num_heads);
        for (hi, (r, alpha_f32, p_f32)) in step4_cpu.into_iter().enumerate() {
            let alpha_gpu = GpuTensor::upload_f32_as_f16_fresh(vec![seq_len, r], &alpha_f32);
            let p_gpu = GpuTensor::upload_f32_as_f16_fresh(vec![r, d], &p_f32);
            sgemm_f16_buf(&oh_gpu.buffer, &alpha_gpu.buffer, &p_gpu.buffer, seq_len, d, r);
            blit_copy_f16(&oh_gpu.buffer, 0, &out_hl.buffer, hi * seq_len * d, seq_len * d);
            step4_holds.push((alpha_gpu, p_gpu));
        }
        let out = permute_hl_to_lh_f16_gpu(&out_hl, 1, seq_len, num_heads, d)
            .reshape(vec![seq_len, q_dim]);
        if !was_in_batch {
            end_compute_encoder();
            CURRENT_CMD.with(|c| {
                if let Some(cmd) = c.borrow_mut().take() {
                    note_commit(&cmd);
                    cmd.commit();
                    PENDING_CMDS.with(|p| p.borrow_mut().push(cmd));
                }
            });
        }
        drop(step4_holds);
        return out;
    }

    let out = permute_hl_to_lh_f16_gpu(&out_hl, 1, seq_len, num_heads, d)
        .reshape(vec![seq_len, q_dim]);
    if !was_in_batch {
        end_compute_encoder();
        CURRENT_CMD.with(|c| {
            if let Some(cmd) = c.borrow_mut().take() {
                note_commit(&cmd);
                cmd.commit();
                PENDING_CMDS.with(|p| p.borrow_mut().push(cmd));
            }
        });
    }
    out
}

/// GPU-accelerated multi-level 2D/3D Greengard-Rokhlin FMM self-attention
/// (`q: [seq, nh*d]`, `k,v: [seq, nkv*d]` flat LH `bf16` -> `[seq, nh*d]` `bf16`).
///
/// Pools hierarchical multipoles once per KV head, then executes near-field and multi-scale
/// far-field leaf GEMMs on Metal GPU and combines them via exact online log-sum-exp merging
/// (`fmm_far_accumulate_bf16`).
#[allow(clippy::too_many_arguments)]
pub fn fmm_attention_f16_gpu(
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &crate::exotic_attn::FmmTreePlan,
) -> GpuTensor {
    assert!(num_heads > 0 && num_kv_heads > 0 && head_dim > 0);
    assert!(num_heads.is_multiple_of(num_kv_heads));
    let seq = plan.seq_len;
    let d = head_dim;
    let q_dim = num_heads * d;
    let kv_dim = num_kv_heads * d;
    if seq == 0 {
        return GpuTensor::new_like(q, vec![0, q_dim]);
    }

    use rayon::prelude::*;

    let heads_per_kv = num_heads / num_kv_heads;
    let scale_f32 = 1.0f32 / (d as f32).sqrt();
    let num_nodes = plan.num_nodes();

    let was_in_batch = CURRENT_CMD.with(|c| c.borrow().is_some());

    // Slice all KV heads in one GPU batch before downloading once to build P2M + M2M tables in parallel.
    begin_batch();
    let mut k_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_gpu_heads = Vec::with_capacity(num_kv_heads);
    for kvh in 0..num_kv_heads {
        k_gpu_heads.push(slice_cols_f16_gpu(k, seq, kv_dim, kvh * d, d));
        v_gpu_heads.push(slice_cols_f16_gpu(v, seq, kv_dim, kvh * d, d));
    }

    let kv_cpu_heads: Vec<(Vec<f32>, Vec<f32>)> = (0..num_kv_heads)
        .map(|kvh| (k_gpu_heads[kvh].download_to_f32(), v_gpu_heads[kvh].download_to_f32()))
        .collect();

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
        k_node_gpu_heads.push(GpuTensor::upload_f32_as_f16_fresh(vec![num_nodes, d], k_node));
        v_node_gpu_heads.push(GpuTensor::upload_f32_as_f16_fresh(vec![num_nodes, d], v_node));
    }

    let text_len = plan.config.text_len;
    let text_off = plan.text_offset;
    let out_hl = GpuTensor::new_like(q, vec![1, num_heads, seq, d]);
    let neg_inf_init = vec![f32::NEG_INFINITY; seq];
    let zero_init = vec![0.0f32; seq];

    // Pre-upload head-invariant FMM leaf index & log-mass buffers once across all heads,
    // and track max leaf/near/far sizes so we allocate ONE reusable set of GPU scratch buffers!
    struct UploadedFmmLeaf {
        mq: usize,
        q_idx_buf: Buffer,
        near: Option<(usize, Buffer)>,
        far: Option<(usize, Buffer, Buffer)>,
    }
    let mut uploaded_leaves = Vec::with_capacity(plan.leaf_plans.len());
    let mut max_mq = 1usize;
    let mut max_m_near = 1usize;
    let mut max_m_far = 1usize;
    for lp in &plan.leaf_plans {
        let leaf_node = &plan.nodes[lp.leaf_node_id];
        let mq = leaf_node.mass;
        if mq == 0 {
            continue;
        }
        max_mq = max_mq.max(mq);
        let q_idx_u32: Vec<u32> = leaf_node.members.iter().map(|&t| t as u32).collect();
        let q_idx_buf = upload_u32_slice(&q_idx_u32);

        let mut near_idx: Vec<u32> = Vec::with_capacity(text_len + lp.near_tokens.len());
        for t in 0..text_len {
            near_idx.push((text_off + t) as u32);
        }
        for &tok in &lp.near_tokens {
            near_idx.push(tok as u32);
        }
        let near = if !near_idx.is_empty() {
            let m_near = near_idx.len();
            max_m_near = max_m_near.max(m_near);
            Some((m_near, upload_u32_slice(&near_idx)))
        } else {
            None
        };

        let far = if !lp.far_m2l_nodes.is_empty() {
            let m_far = lp.far_m2l_nodes.len();
            max_m_far = max_m_far.max(m_far);
            let far_idx: Vec<u32> = lp.far_m2l_nodes.iter().map(|&nid| nid as u32).collect();
            let far_bias: Vec<f32> = lp
                .far_m2l_nodes
                .iter()
                .map(|&nid| plan.nodes[nid].log_mass)
                .collect();
            Some((m_far, upload_u32_slice(&far_idx), upload_f32_buffer(&far_bias)))
        } else {
            None
        };

        uploaded_leaves.push(UploadedFmmLeaf {
            mq,
            q_idx_buf,
            near,
            far,
        });
    }
    let text_idx_buf = if text_len > 0 {
        let text_idx: Vec<u32> = (0..text_len).map(|t| (text_off + t) as u32).collect();
        Some(upload_u32_slice(&text_idx))
    } else {
        None
    };

    // Single reusable GPU scratch set across ALL heads and ALL leaves (eliminates thousands of allocs!).
    let q_leaf = GpuTensor::new_like(q, vec![max_mq, d]);
    let k_near = GpuTensor::new_like(q, vec![max_m_near, d]);
    let v_near = GpuTensor::new_like(q, vec![max_m_near, d]);
    let s_near = GpuTensor::new_like(q, vec![max_mq, max_m_near]);
    let p_near = GpuTensor::new_like(q, vec![max_mq, max_m_near]);
    let o_near = GpuTensor::new_like(q, vec![max_mq, d]);
    let k_far = GpuTensor::new_like(q, vec![max_m_far, d]);
    let v_far = GpuTensor::new_like(q, vec![max_m_far, d]);
    let s_far = GpuTensor::new_like(q, vec![max_mq, max_m_far]);
    let p_far = GpuTensor::new_like(q, vec![max_mq, max_m_far]);
    let o_far = GpuTensor::new_like(q, vec![max_mq, d]);
    let m_tmp = acquire_buffer(max_mq * 4);
    let l_tmp = acquire_buffer(max_mq * 4);

    // Execute ALL heads & ALL leaf near/far kernels inside batched Metal command buffers!
    begin_batch();
    let oh_gpu = GpuTensor::new_like(q, vec![seq, d]);
    let m_init_buf = upload_f32_buffer(&neg_inf_init);
    let l_init_buf = upload_f32_buffer(&zero_init);
    let m_acc = acquire_buffer(seq * 4);
    let l_acc = acquire_buffer(seq * 4);

    for hi in 0..num_heads {
        let kvh = hi / heads_per_kv;
        let qh_gpu = slice_cols_f16_gpu(q, seq, q_dim, hi * d, d);
        let kh_gpu = &k_gpu_heads[kvh];
        let vh_gpu = &v_gpu_heads[kvh];
        let kn_gpu = &k_node_gpu_heads[kvh];
        let vn_gpu = &v_node_gpu_heads[kvh];

        zero_buffer(&oh_gpu.buffer, seq * d * 2);
        with_cmd(|cmd| {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(&m_init_buf, 0, &m_acc, 0, (seq * 4) as u64);
            blit.copy_from_buffer(&l_init_buf, 0, &l_acc, 0, (seq * 4) as u64);
            blit.end_encoding();
        });

        for ul in &uploaded_leaves {
            let mq = ul.mq;
            dispatch_gather_rows_bf16(&qh_gpu.buffer, &ul.q_idx_buf, &q_leaf.buffer, mq, d);

            // Near-field (+ pinned text tokens) exact attention
            if let Some((m_near, ref near_idx_buf)) = ul.near {
                dispatch_gather_rows_bf16(&kh_gpu.buffer, near_idx_buf, &k_near.buffer, m_near, d);
                dispatch_gather_rows_bf16(&vh_gpu.buffer, near_idx_buf, &v_near.buffer, m_near, d);
                sgemm_f16_a_btrans_buf(&s_near.buffer, &q_leaf.buffer, &k_near.buffer, mq, m_near, d);
                dispatch_row_exp_shift_bf16(
                    &s_near.buffer,
                    None,
                    &p_near.buffer,
                    &m_tmp,
                    &l_tmp,
                    mq,
                    m_near,
                    scale_f32,
                    true,
                );
                sgemm_f16_buf(&o_near.buffer, &p_near.buffer, &v_near.buffer, mq, d, m_near);
                dispatch_fmm_far_accumulate_bf16(
                    &oh_gpu.buffer,
                    &m_acc,
                    &l_acc,
                    &o_near.buffer,
                    &m_tmp,
                    &l_tmp,
                    Some(&ul.q_idx_buf),
                    mq,
                    d,
                );
            }

            // Multi-scale well-separated far-field M2L multipoles with exact +ln(mass) bias
            if let Some((m_far, ref far_idx_buf, ref far_bias_buf)) = ul.far {
                dispatch_gather_rows_bf16(&kn_gpu.buffer, far_idx_buf, &k_far.buffer, m_far, d);
                dispatch_gather_rows_bf16(&vn_gpu.buffer, far_idx_buf, &v_far.buffer, m_far, d);
                sgemm_f16_a_btrans_buf(&s_far.buffer, &q_leaf.buffer, &k_far.buffer, mq, m_far, d);
                dispatch_row_exp_shift_bf16(
                    &s_far.buffer,
                    Some(far_bias_buf),
                    &p_far.buffer,
                    &m_tmp,
                    &l_tmp,
                    mq,
                    m_far,
                    scale_f32,
                    true,
                );
                sgemm_f16_buf(&o_far.buffer, &p_far.buffer, &v_far.buffer, mq, d, m_far);
                dispatch_fmm_far_accumulate_bf16(
                    &oh_gpu.buffer,
                    &m_acc,
                    &l_acc,
                    &o_far.buffer,
                    &m_tmp,
                    &l_tmp,
                    Some(&ul.q_idx_buf),
                    mq,
                    d,
                );
            }
        }

        // Pinned text queries attend at full resolution over the full sequence
        if let Some(ref t_idx_buf) = text_idx_buf {
            let q_text = GpuTensor::new_like(q, vec![text_len, d]);
            dispatch_gather_rows_bf16(&qh_gpu.buffer, t_idx_buf, &q_text.buffer, text_len, d);

            let s_txt = GpuTensor::new_like(q, vec![text_len, seq]);
            sgemm_f16_a_btrans_buf(&s_txt.buffer, &q_text.buffer, &kh_gpu.buffer, text_len, seq, d);
            let p_txt = GpuTensor::new_like(q, vec![text_len, seq]);
            let m_t = acquire_buffer(text_len * 4);
            let l_t = acquire_buffer(text_len * 4);
            dispatch_row_exp_shift_bf16(
                &s_txt.buffer,
                None,
                &p_txt.buffer,
                &m_t,
                &l_t,
                text_len,
                seq,
                scale_f32,
                true,
            );
            let o_txt = GpuTensor::new_like(q, vec![text_len, d]);
            sgemm_f16_buf(&o_txt.buffer, &p_txt.buffer, &vh_gpu.buffer, text_len, d, seq);
            dispatch_fmm_far_accumulate_bf16(
                &oh_gpu.buffer,
                &m_acc,
                &l_acc,
                &o_txt.buffer,
                &m_t,
                &l_t,
                Some(t_idx_buf),
                text_len,
                d,
            );
            release_buffer(m_t);
            release_buffer(l_t);
        }

        blit_copy_f16(&oh_gpu.buffer, 0, &out_hl.buffer, hi * seq * d, seq * d);
    }

    release_buffer(m_tmp);
    release_buffer(l_tmp);
    release_buffer(m_acc);
    release_buffer(l_acc);

    let out = permute_hl_to_lh_f16_gpu(&out_hl, 1, seq, num_heads, d)
        .reshape(vec![seq, q_dim]);
    if !was_in_batch {
        end_compute_encoder();
        CURRENT_CMD.with(|c| {
            if let Some(cmd) = c.borrow_mut().take() {
                note_commit(&cmd);
                cmd.commit();
                PENDING_CMDS.with(|p| p.borrow_mut().push(cmd));
            }
        });
    }
    out
}

// GpuTensor deliberately has no Drop impl. metal::Buffer is itself a
// reference-counted Objective-C handle; when GpuTensor drops, the Buffer
// drop runs and releases its retain. Returning buffers to the pool would
// require taking ownership out of `self` — Rust forbids that in Drop
// without unsafe. Pool reuse is therefore opt-in via direct
// release_buffer() calls from sgemm_metal / groupnorm_metal / etc., which
// know when a buffer is done.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mps_column_tile_bounds_vae_scratch() {
        // 1024-square VAE convolution: the previous full B staging buffer
        // was exactly the reported 4,831,838,208 bytes (128 * 3 * 3 * HW * 4).
        let (m, n, k) = (128, 1024 * 1024, 128 * 3 * 3);
        assert_eq!(k * n * 4, 4_831_838_208);
        for bytes in [2, 4] {
            for (m, k) in [(m, k), (128, 27), (512, 9)] {
                let cols = mps_column_tile_width(m, n, k, bytes, MPS_SCRATCH_LIMIT);
                assert!(cols > 0 && cols <= n);
                if k == 1152 { assert!(cols < n); }
                assert!(k.div_ceil(32) * 32 * cols * bytes <= MPS_SCRATCH_LIMIT);
                assert!(m * cols * bytes <= MPS_SCRATCH_LIMIT);
            }
        }
        assert_eq!(mps_column_tile_width(128, 77, 320, 4, MPS_SCRATCH_LIMIT), 77);
    }

    #[test]
    fn mps_column_tiles_match_reference_with_offsets() {
        // A tiny scratch budget exercises the production tiling path without
        // multi-GiB allocations. Odd-width tiles test packing/scattering and
        // nonzero batch offsets, including a ragged final tile and padded K.
        let (m, n, k) = (8, 41, 27);
        let (a_off, b_off, c_off) = (5, 7, 9);
        for half_io in [false, true] {
            let quantize = |x: f32| if half_io {
                half::f16::from_f32(x).to_f32()
            } else {
                half::bf16::from_f32(x).to_f32()
            };
            let a: Vec<f32> = (0..a_off + m * k + 3)
                .map(|i| quantize((i % 13) as f32 / 16.0 - 0.375)).collect();
            let b: Vec<f32> = (0..b_off + k * n + 3)
                .map(|i| quantize((i % 17) as f32 / 32.0 - 0.25)).collect();
            let initial = vec![-7.0; c_off + m * n + 3];
            let upload = |v: &[f32]| if half_io {
                GpuTensor::upload_f32_as_half(vec![v.len()], v)
            } else {
                GpuTensor::upload_f32_as_f16(vec![v.len()], v)
            };
            let ga = upload(&a);
            let gb = upload(&b);
            for f32_scratch in [false, true] {
                let out = upload(&initial);
                set_sgemm_half_io(half_io);
                set_use_f32_sgemm(f32_scratch);
                unsafe {
                    dispatch_mps_matmul_bf16_tiled_with_offsets(
                        get_metal(), &ga.buffer, a_off * 2, &gb.buffer, b_off * 2,
                        &out.buffer, c_off * 2, m, n, k, false, false, k, n,
                        32 * 4 * 13,
                    );
                }
                let got = out.download_to_f32();
                set_sgemm_half_io(false);
                set_use_f32_sgemm(false);
                assert_eq!(&got[..c_off], &initial[..c_off]);
                assert_eq!(&got[c_off + m * n..], &initial[c_off + m * n..]);
                for row in 0..m {
                    for col in 0..n {
                        let expected: f32 = (0..k).map(|i|
                            a[a_off + row * k + i] * b[b_off + i * n + col]
                        ).sum();
                        let actual = got[c_off + row * n + col];
                        assert!((actual - quantize(expected)).abs() < 0.005,
                            "half={half_io} f32={f32_scratch} row={row} col={col}: {actual} vs {expected}");
                    }
                }
            }
        }
    }

    /// Exercises the reported 4.5 GiB fp32 operand through the public conv
    /// entry point. Run alone: its bf16 source still requires 2.25 GiB.
    #[test]
    #[ignore]
    fn mps_column_tiles_large_vae_operand() {
        let (m, n, k) = (128, 1024 * 1024, 1152);
        let mut weights = vec![0.0; m * k];
        for row in 0..m { weights[row * k] = 1.0; }
        let a = GpuTensor::upload_f32_as_f16(vec![m, k], &weights);
        let b = acquire_buffer(k * n * 2);
        // Every bf16 element is 0x3c3c, a finite exactly representable value.
        with_cmd(|cmd| {
            let blit = cmd.new_blit_command_encoder();
            blit.fill_buffer(&b, metal::NSRange::new(0, (k * n * 2) as u64), 0x3c);
            blit.end_encoding();
        });
        let out = GpuTensor::new_f16(vec![m, n]);
        set_use_f32_sgemm(true);
        sgemm_f16_buf_with_offsets(&out.buffer, 0, &a.buffer, 0, &b, 0, m, n, k);
        flush();
        set_use_f32_sgemm(false);
        let cols = mps_column_tile_width(m, n, k, 4, MPS_SCRATCH_LIMIT);
        for row in [0, m / 2, m - 1] {
            for start in (0..n).step_by(cols) {
                for col in [start, (start + cols - 1).min(n - 1)] {
                    let bits = unsafe { *(out.buffer.contents() as *const u16).add(row * n + col) };
                    assert_eq!(bits, 0x3c3c, "row={row} col={col}");
                }
            }
        }
    }

    #[test]
    fn upload_download_roundtrip_f16() {
        let v: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.01 - 5.0).collect();
        let t = GpuTensor::upload_f32_as_f16(vec![32, 32], &v);
        let back = t.download_to_f32();
        // f16 has 7-bit mantissa (vs fp16's 10) — for values in ±5 range
        // worst-case quantization is ~5 * 2^-7 ≈ 0.04. Tolerance reflects that.
        for (got, want) in back.iter().zip(v.iter()) {
            assert!((got - want).abs() < 0.05,
                "f32→f16→f32 roundtrip diverged: got {got}, want {want}");
        }
    }

    #[test]
    fn silu_f16_gpu_matches_cpu() {
        let v: Vec<f32> = (0..512).map(|i| (i as f32) * 0.1 - 25.0).collect();
        let mut t = GpuTensor::upload_f32_as_f16(vec![v.len()], &v);
        silu_f16_gpu(&mut t);
        let got = t.download_to_f32();
        for (g, x) in got.iter().zip(v.iter()) {
            let want = x / (1.0 + (-x).exp());
            // f16 worst-case for ±25-magnitude values is ~25 * 2^-7 ≈ 0.2.
            assert!((g - want).abs() < 0.25,
                "silu_f16_gpu diverged: x={x}, got={g}, want={want}");
        }
    }

    #[test]
    fn flux_kernels_match_cpu() {
        // ---- gelu_erf (exact GELU) ----
        let v: Vec<f32> = (0..256).map(|i| (i as f32) * 0.05 - 6.0).collect();
        let mut t = GpuTensor::upload_f32_as_f16(vec![v.len()], &v);
        gelu_erf_f16_gpu(&mut t);
        let got = t.download_to_f32();
        let erf = |x: f32| {
            let s = if x < 0.0 { -1.0 } else { 1.0 };
            let xa = x.abs();
            let tt = 1.0 / (1.0 + 0.3275911 * xa);
            let y = 1.0
                - (((((1.061405429 * tt - 1.453152027) * tt) + 1.421413741) * tt - 0.284496736) * tt
                    + 0.254829592)
                    * tt
                    * (-xa * xa).exp();
            s * y
        };
        for (g, &x) in got.iter().zip(v.iter()) {
            let want = 0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2));
            assert!((g - want).abs() < 0.05, "gelu_erf x={x} got={g} want={want}");
        }

        // ---- modulate: x*(1+scale)+shift ----
        let (n, d) = (5usize, 16usize);
        let x: Vec<f32> = (0..n * d).map(|i| (i as f32 * 0.03).sin()).collect();
        let scale: Vec<f32> = (0..d).map(|i| (i as f32 * 0.1).cos() * 0.5).collect();
        let shift: Vec<f32> = (0..d).map(|i| (i as f32 * 0.2).sin() * 0.3).collect();
        let mut xt = GpuTensor::upload_f32_as_f16(vec![n, d], &x);
        let sc_buf = upload_f32_as_f16_buffer(&scale);
        let sh_buf = upload_f32_as_f16_buffer(&shift);
        modulate_f16_gpu(&mut xt, &sc_buf, 0, &sh_buf, 0, n, d);
        let got = xt.download_to_f32();
        for t in 0..n {
            for di in 0..d {
                let want = x[t * d + di] * (1.0 + scale[di]) + shift[di];
                assert!((got[t * d + di] - want).abs() < 0.02, "modulate diverged");
            }
        }

        // ---- gate_mul: x*gate ----
        let gate: Vec<f32> = (0..d).map(|i| (i as f32 * 0.15).sin()).collect();
        let mut xt2 = GpuTensor::upload_f32_as_f16(vec![n, d], &x);
        let g_buf = upload_f32_as_f16_buffer(&gate);
        gate_mul_f16_gpu(&mut xt2, &g_buf, 0, n, d);
        let got2 = xt2.download_to_f32();
        for t in 0..n {
            for di in 0..d {
                let want = x[t * d + di] * gate[di];
                assert!((got2[t * d + di] - want).abs() < 0.02, "gate_mul diverged");
            }
        }

        // ---- rope_pairs (interleaved 2k/2k+1) ----
        let (nt, nh, dh) = (4usize, 2usize, 8usize);
        let xq: Vec<f32> = (0..nt * nh * dh).map(|i| (i as f32 * 0.07).cos()).collect();
        // cos/sin [nt, dh] with cos[2k]==cos[2k+1] (build_rope_2d convention).
        let mut cos = vec![0.0f32; nt * dh];
        let mut sin = vec![0.0f32; nt * dh];
        for tk in 0..nt {
            for k in 0..dh / 2 {
                let ang = (tk as f32 + 1.0) * 0.3 * (k as f32 + 1.0);
                cos[tk * dh + 2 * k] = ang.cos();
                cos[tk * dh + 2 * k + 1] = ang.cos();
                sin[tk * dh + 2 * k] = ang.sin();
                sin[tk * dh + 2 * k + 1] = ang.sin();
            }
        }
        let mut qt = GpuTensor::upload_f32_as_f16(vec![nt * nh * dh], &xq);
        let cos_buf = upload_f32_as_f16_buffer(&cos);
        let sin_buf = upload_f32_as_f16_buffer(&sin);
        rope_pairs_f16_gpu(&mut qt, &cos_buf, &sin_buf, nt, nh, dh);
        let gotq = qt.download_to_f32();
        let mut want = xq.clone();
        for tk in 0..nt {
            for h in 0..nh {
                let off = (tk * nh + h) * dh;
                for k in 0..dh / 2 {
                    let a = xq[off + 2 * k];
                    let b = xq[off + 2 * k + 1];
                    let c = cos[tk * dh + 2 * k];
                    let s = sin[tk * dh + 2 * k];
                    want[off + 2 * k] = a * c - b * s;
                    want[off + 2 * k + 1] = a * s + b * c;
                }
            }
        }
        for (g, w) in gotq.iter().zip(want.iter()) {
            assert!((g - w).abs() < 0.02, "rope_pairs diverged got={g} want={w}");
        }
    }

    #[test]
    fn eadd_f16_gpu_matches_cpu() {
        let a: Vec<f32> = (0..256).map(|i| i as f32 * 0.05).collect();
        let b: Vec<f32> = (0..256).map(|i| (256 - i) as f32 * 0.07).collect();
        let mut ta = GpuTensor::upload_f32_as_f16(vec![256], &a);
        let tb = GpuTensor::upload_f32_as_f16(vec![256], &b);
        eadd_f16_gpu(&mut ta, &tb);
        let got = ta.download_to_f32();
        for (i, (g, _)) in got.iter().zip(a.iter()).enumerate() {
            let want = a[i] + b[i];
            // f16 quantization for sums up to ~30 is ~0.25.
            assert!((g - want).abs() < 0.3,
                "eadd diverged at {i}: got={g}, want={want}");
        }
    }

    #[test]
    fn sgemm_f16_gpu_matches_cpu() {
        // Small matmul end-to-end on GPU.
        let m = 16; let n = 16; let k = 16;
        let a_f32: Vec<f32> = (0..m*k).map(|i| ((i * 7) % 13) as f32 / 13.0 - 0.5).collect();
        let b_f32: Vec<f32> = (0..k*n).map(|i| ((i * 11) % 17) as f32 / 17.0 - 0.5).collect();

        // Reference: f32 sgemm.
        let mut c_ref = vec![0.0f32; m * n];
        for i in 0..m { for j in 0..n {
            let mut s = 0.0f32;
            for kk in 0..k { s += a_f32[i*k + kk] * b_f32[kk*n + j]; }
            c_ref[i*n + j] = s;
        }}

        // GPU-resident: upload, run, download.
        let a_gpu = GpuTensor::upload_f32_as_f16(vec![m, k], &a_f32);
        let b_gpu = GpuTensor::upload_f32_as_f16(vec![k, n], &b_f32);
        let mut c_gpu = GpuTensor::new_f16(vec![m, n]);
        sgemm_f16_gpu(&mut c_gpu, &a_gpu, &b_gpu, m, n, k);
        let c_got = c_gpu.download_to_f32();

        let mut max_diff = 0.0f32;
        for (g, w) in c_got.iter().zip(c_ref.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 0.05,
            "sgemm_f16_gpu diverged from f32 reference: max_diff={max_diff}");
    }

    #[test]
    fn layer_norm_f16_out_matches_inplace() {
        // Compares out-of-place LN against in-place LN for the same input.
        // Catches bugs where the new kernel diverges from the in-place reference.
        let n_rows = 7; let dim = 257;  // intentionally non-power-of-2 dim
        let x_f32: Vec<f32> = (0..n_rows*dim)
            .map(|i| ((i * 13) % 19) as f32 / 19.0 - 0.4).collect();
        let gamma: Vec<f32> = (0..dim).map(|i| 1.0 + (i as f32 * 0.003)).collect();
        let beta:  Vec<f32> = (0..dim).map(|i| (i as f32 * 0.002) - 0.1).collect();
        let g_buf = weight_f16_buffer(&gamma);
        let b_buf = weight_f16_buffer(&beta);

        // In-place reference.
        let mut x_in = GpuTensor::upload_f32_as_f16(vec![n_rows, dim], &x_f32);
        layer_norm_f16_gpu(&mut x_in, &g_buf, &b_buf, dim, 1e-5);
        let want = x_in.download_to_f32();

        // Out-of-place: source unchanged, fresh dst.
        let src = GpuTensor::upload_f32_as_f16(vec![n_rows, dim], &x_f32);
        let dst = layer_norm_f16_gpu_out(&src, &g_buf, &b_buf, dim, 1e-5);
        let got = dst.download_to_f32();

        let mut max_diff = 0.0f32;
        for (g, w) in got.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 1e-3,
            "layer_norm_f16_gpu_out diverges from in-place: max_diff={max_diff}");
    }

    #[test]
    fn groupnorm_silu_f16_out_matches_split() {
        // Verifies fused GroupNorm+SiLU (out-of-place) matches groupnorm+silu
        // applied separately. Tests both out-of-place and in-place variants.
        let n = 1; let c = 16; let h = 8; let w = 8;
        let groups = 4;
        let x_f32: Vec<f32> = (0..n*c*h*w)
            .map(|i| ((i * 11) % 17) as f32 / 17.0 - 0.4).collect();
        let gamma: Vec<f32> = (0..c).map(|i| 1.0 + (i as f32 * 0.01)).collect();
        let beta:  Vec<f32> = (0..c).map(|i| (i as f32 * 0.005) - 0.05).collect();
        let g_buf = weight_f16_buffer(&gamma);
        let b_buf = weight_f16_buffer(&beta);

        // Reference: separate groupnorm + silu (in-place).
        let mut x_ref = GpuTensor::upload_f32_as_f16(vec![n, c, h, w], &x_f32);
        groupnorm_f16_gpu(&mut x_ref, &g_buf, &b_buf, n, c, h, w, groups, 1e-5);
        silu_f16_gpu(&mut x_ref);
        let want = x_ref.download_to_f32();

        // Fused out-of-place.
        let src = GpuTensor::upload_f32_as_f16(vec![n, c, h, w], &x_f32);
        let dst = groupnorm_silu_f16_gpu_out(&src, &g_buf, &b_buf, n, c, h, w, groups, 1e-5);
        let got_out = dst.download_to_f32();

        let mut max_diff = 0.0f32;
        for (g, w) in got_out.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 5e-2,
            "groupnorm_silu_out vs split: max_diff={max_diff}");

        // Fused in-place (src == dst).
        let mut x_inp = GpuTensor::upload_f32_as_f16(vec![n, c, h, w], &x_f32);
        groupnorm_silu_f16_gpu_inplace(&mut x_inp, &g_buf, &b_buf, n, c, h, w, groups, 1e-5);
        let got_inp = x_inp.download_to_f32();

        let mut max_diff = 0.0f32;
        for (g, w) in got_inp.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 5e-2,
            "groupnorm_silu_inplace vs split: max_diff={max_diff}");
    }

    #[test]
    fn fused_norms_at_sdxl_scale() {
        // Catch scale-dependent bugs. SDXL ResnetBlock at stage-1 has
        // c=320, h=w=128, num_groups=32 → group_size=163840.
        // BasicTransformerBlock LN at stage-2 has seq=4096, dim=640.
        let n = 2;

        // GroupNorm + SiLU at SDXL stage-1 scale.
        let c = 320; let h = 32; let w = 32;  // smaller spatial to keep test fast
        let groups = 32;
        let len = n * c * h * w;
        let x_f32: Vec<f32> = (0..len).map(|i| ((i * 13) % 19) as f32 / 19.0 - 0.4).collect();
        let gamma: Vec<f32> = (0..c).map(|i| 1.0 + (i as f32 * 0.001)).collect();
        let beta:  Vec<f32> = (0..c).map(|i| (i as f32 * 0.0005) - 0.05).collect();
        let g_buf = weight_f16_buffer(&gamma);
        let b_buf = weight_f16_buffer(&beta);

        // Reference: split groupnorm + silu, in-place.
        let mut x_ref = GpuTensor::upload_f32_as_f16(vec![n, c, h, w], &x_f32);
        groupnorm_f16_gpu(&mut x_ref, &g_buf, &b_buf, n, c, h, w, groups, 1e-5);
        silu_f16_gpu(&mut x_ref);
        let want = x_ref.download_to_f32();

        // Fused out-of-place.
        let src = GpuTensor::upload_f32_as_f16(vec![n, c, h, w], &x_f32);
        let dst = groupnorm_silu_f16_gpu_out(&src, &g_buf, &b_buf, n, c, h, w, groups, 1e-5);
        let got_out = dst.download_to_f32();
        let mut max_diff = 0.0f32;
        for (g, w) in got_out.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 5e-2,
            "groupnorm_silu_out at SDXL scale: max_diff={max_diff}");

        // Fused in-place.
        let mut x_inp = GpuTensor::upload_f32_as_f16(vec![n, c, h, w], &x_f32);
        groupnorm_silu_f16_gpu_inplace(&mut x_inp, &g_buf, &b_buf, n, c, h, w, groups, 1e-5);
        let got_inp = x_inp.download_to_f32();
        let mut max_diff = 0.0f32;
        for (g, w) in got_inp.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 5e-2,
            "groupnorm_silu_inplace at SDXL scale: max_diff={max_diff}");

        // LayerNorm at SDXL transformer scale.
        let seq = 4096; let dim = 640;
        let x_f32: Vec<f32> = (0..n*seq*dim).map(|i| ((i * 7) % 11) as f32 / 11.0 - 0.4).collect();
        let gamma: Vec<f32> = (0..dim).map(|i| 1.0 + (i as f32 * 0.0005)).collect();
        let beta:  Vec<f32> = (0..dim).map(|i| (i as f32 * 0.0001) - 0.02).collect();
        let g_buf = weight_f16_buffer(&gamma);
        let b_buf = weight_f16_buffer(&beta);
        let mut x_ref = GpuTensor::upload_f32_as_f16(vec![n, seq, dim], &x_f32);
        layer_norm_f16_gpu(&mut x_ref, &g_buf, &b_buf, dim, 1e-5);
        let want = x_ref.download_to_f32();
        let src = GpuTensor::upload_f32_as_f16(vec![n, seq, dim], &x_f32);
        let dst = layer_norm_f16_gpu_out(&src, &g_buf, &b_buf, dim, 1e-5);
        let got = dst.download_to_f32();
        let mut max_diff = 0.0f32;
        for (g, w) in got.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 5e-3,
            "layer_norm_f16_out at SDXL scale: max_diff={max_diff}");
    }

    #[test]
    fn rms_norm_metal_matches_cpu() {
        let dim = 128;
        let n_rows = 32;
        let mut x: Vec<f32> = (0..n_rows * dim)
            .map(|i| ((i * 13) % 97) as f32 / 50.0 - 0.7)
            .collect();
        let gamma: Vec<f32> = (0..dim).map(|i| 1.0 + (i as f32 * 0.003)).collect();
        let eps = 1e-5_f32;

        // CPU reference.
        let mut want = x.clone();
        for r in 0..n_rows {
            let row = &mut want[r * dim..(r + 1) * dim];
            let mut s = 0.0_f64;
            for &v in row.iter() { s += (v as f64) * (v as f64); }
            let inv = ((s / dim as f64) + eps as f64).sqrt().recip() as f32;
            for (xi, &g) in row.iter_mut().zip(gamma.iter()) {
                *xi = *xi * inv * g;
            }
        }
        // GPU.
        rms_norm_metal(&mut x, &gamma, dim, eps);

        let mut max_diff = 0.0_f32;
        for (g, w) in x.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 1e-4,
            "rms_norm_metal vs CPU max_diff={max_diff}");
    }

    #[test]
    fn flash_attention_causal_metal_matches_cpu() {
        // Small problem: 1 batch, 2 heads, l_q = l_kv = 8, d = 16.
        let n = 1; let h = 2; let l_q = 8; let l_kv = 8; let d = 16;
        let total = n * h * l_q * d;
        let q: Vec<f32> = (0..total).map(|i| ((i as i32 % 23) - 11) as f32 * 0.07).collect();
        let k: Vec<f32> = (0..total).map(|i| ((i as i32 % 29) - 14) as f32 * 0.06).collect();
        let v: Vec<f32> = (0..total).map(|i| ((i as i32 % 31) - 15) as f32 * 0.05).collect();
        let scale = 1.0_f32 / (d as f32).sqrt();

        // CPU causal reference.
        let mut want = vec![0.0_f32; total];
        for nh in 0..(n * h) {
            let qkv_base = nh * l_q * d;
            for qi in 0..l_q {
                let q_row = &q[qkv_base + qi * d..qkv_base + (qi + 1) * d];
                let mut scores = vec![0.0_f32; qi + 1];
                for kj in 0..=qi {
                    let k_row = &k[qkv_base + kj * d..qkv_base + (kj + 1) * d];
                    let mut s = 0.0_f32;
                    for di in 0..d { s += q_row[di] * k_row[di]; }
                    scores[kj] = s * scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f32;
                for s in scores.iter_mut() { *s = (*s - max).exp(); sum += *s; }
                let inv = 1.0 / sum;
                for s in scores.iter_mut() { *s *= inv; }
                for kj in 0..=qi {
                    let v_row = &v[qkv_base + kj * d..qkv_base + (kj + 1) * d];
                    let w = scores[kj];
                    let out_row = &mut want[qkv_base + qi * d..qkv_base + (qi + 1) * d];
                    for di in 0..d { out_row[di] += w * v_row[di]; }
                }
            }
        }

        let mut got = vec![0.0_f32; total];
        flash_attention_causal_metal(&q, &k, &v, &mut got, n, h, l_q, l_kv, d, scale);

        let mut max_diff = 0.0_f32;
        for (g, w) in got.iter().zip(want.iter()) {
            let d = (g - w).abs();
            if d > max_diff { max_diff = d; }
        }
        assert!(max_diff < 1e-4,
            "flash_attention_causal_metal vs CPU max_diff={max_diff}");
    }
    // -- tiled flash attention -------------------------------------------

    /// Deterministic pseudo-random fill; distinct `seed` gives distinct data.
    fn fa_fill(len: usize, seed: u32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                ((x >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect()
    }

    /// f32 reference for non-causal attention, matching both GPU kernels.
    fn fa_reference(
        q: &[f32], k: &[f32], v: &[f32],
        n: usize, h: usize, l_q: usize, l_kv: usize, d: usize, scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; n * h * l_q * d];
        for nh in 0..(n * h) {
            let qb = nh * l_q * d;
            let kb = nh * l_kv * d;
            for qi in 0..l_q {
                let mut scores = vec![0.0_f32; l_kv];
                for kj in 0..l_kv {
                    let mut acc = 0.0_f32;
                    for di in 0..d {
                        acc += q[qb + qi * d + di] * k[kb + kj * d + di];
                    }
                    scores[kj] = acc * scale;
                }
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f32;
                for s in scores.iter_mut() {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                for kj in 0..l_kv {
                    let w = scores[kj] / sum;
                    for di in 0..d {
                        out[qb + qi * d + di] += w * v[kb + kj * d + di];
                    }
                }
            }
        }
        out
    }

    /// The tiled kernel must agree with both the scalar GPU kernel it replaces
    /// and an independent f32 CPU reference, across head dims and across
    /// sequence lengths that do and do not divide the 32x16 tiling.
    #[test]
    fn flash_attention_tiled_matches_scalar_and_cpu() {
        // (n, h, l_q, l_kv) — covers exact tile multiples, ragged tails in Q
        // and in KV independently, and lengths shorter than one tile.
        let shapes = [
            (1, 1, 32, 16),
            (1, 1, 33, 17),
            (1, 1, 7, 5),
            (1, 1, 1, 1),
            (2, 3, 64, 48),
            (1, 2, 100, 70),
            (1, 1, 16, 129),
        ];
        for d in FLASH_ATTN_TILED_DIMS {
            for (n, h, l_q, l_kv) in shapes {
                let scale = 1.0 / (d as f32).sqrt();
                let q = fa_fill(n * h * l_q * d, d as u32 * 7 + 1);
                let k = fa_fill(n * h * l_kv * d, d as u32 * 7 + 2);
                let v = fa_fill(n * h * l_kv * d, d as u32 * 7 + 3);

                let qt = GpuTensor::upload_f32_as_f16(vec![n * h * l_q * d], &q);
                let kt = GpuTensor::upload_f32_as_f16(vec![n * h * l_kv * d], &k);
                let vt = GpuTensor::upload_f32_as_f16(vec![n * h * l_kv * d], &v);

                let mut o_tiled = GpuTensor::new_f16(vec![n * h * l_q * d]);
                assert!(
                    flash_attention_tiled_f16_gpu(
                        &qt, &kt, &vt, &mut o_tiled, n, h, l_q, l_kv, d, scale),
                    "no tiled pipeline for d={d}"
                );
                let got_tiled = o_tiled.download_to_f32();

                let mut o_scalar = GpuTensor::new_f16(vec![n * h * l_q * d]);
                flash_attention_f16_gpu(
                    &qt, &kt, &vt, &mut o_scalar, n, h, l_q, l_kv, d, scale);
                let got_scalar = o_scalar.download_to_f32();

                let want = fa_reference(&q, &k, &v, n, h, l_q, l_kv, d, scale);

                let worst = |a: &[f32], b: &[f32]| {
                    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
                };
                let vs_scalar = worst(&got_tiled, &got_scalar);
                let vs_cpu = worst(&got_tiled, &want);
                // Storage is bf16 (~3 decimal digits), so agreement is limited
                // by the output cast, not by the accumulation order.
                assert!(
                    vs_scalar < 8e-3,
                    "d={d} shape=({n},{h},{l_q},{l_kv}) tiled vs scalar max_diff={vs_scalar}"
                );
                assert!(
                    vs_cpu < 8e-3,
                    "d={d} shape=({n},{h},{l_q},{l_kv}) tiled vs cpu max_diff={vs_cpu}"
                );
                assert!(
                    got_tiled.iter().all(|x| x.is_finite()),
                    "d={d} shape=({n},{h},{l_q},{l_kv}) produced non-finite output"
                );
            }
        }
    }

    /// Unsupported head dims must decline rather than dispatch garbage, so
    /// `flash_attention_best_f16_gpu` can fall back.
    #[test]
    fn flash_attention_tiled_declines_unsupported_head_dim() {
        let (n, h, l_q, l_kv, d) = (1, 1, 8, 8, 40);
        let q = fa_fill(n * h * l_q * d, 11);
        let k = fa_fill(n * h * l_kv * d, 12);
        let v = fa_fill(n * h * l_kv * d, 13);
        let qt = GpuTensor::upload_f32_as_f16(vec![n * h * l_q * d], &q);
        let kt = GpuTensor::upload_f32_as_f16(vec![n * h * l_kv * d], &k);
        let vt = GpuTensor::upload_f32_as_f16(vec![n * h * l_kv * d], &v);
        let mut o = GpuTensor::new_f16(vec![n * h * l_q * d]);
        let scale = 1.0 / (d as f32).sqrt();
        assert!(!flash_attention_tiled_f16_gpu(
            &qt, &kt, &vt, &mut o, n, h, l_q, l_kv, d, scale));

        // The auto-selecting entry point still produces the right answer.
        flash_attention_best_f16_gpu(&qt, &kt, &vt, &mut o, n, h, l_q, l_kv, d, scale);
        let want = fa_reference(&q, &k, &v, n, h, l_q, l_kv, d, scale);
        let worst = o.download_to_f32().iter().zip(&want)
            .map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
        assert!(worst < 8e-3, "fallback path max_diff={worst}");
    }
    /// Not a correctness check — prints the timing curve at Wan-like shapes
    /// (head dim 128, 24 heads).
    ///
    /// Reading the columns: `tiled` should be 4-6x `scalar`. `mpsgraph` is
    /// Apple's SDPA and is *faster* than both at these lengths — but that path
    /// materialises the full L x L x H score matrix (6.4 GB at 8192 tokens,
    /// ~70 GB at Wan's 27k), so its advantage collapses as L grows and it
    /// cannot run at video scale at all. Watch its throughput fall from ~4.8
    /// TFLOPS at 2048 to ~0.95 at 8192 while the tiled kernel stays flat.
    /// It also casts to f16 and so cannot be used for Qwen-family activations.
    ///
    /// Warm-up runs at the measured shape on purpose: MPSGraph caches compiled
    /// graphs keyed on shape, and warming at a different size leaves a graph
    /// compile inside the timed region.
    ///
    /// The (h, d) sweep holds h*d = 3072 so every configuration does identical
    /// total FLOPs and the only variable is fragment count. It is what
    /// diagnosed the register cliff: before the head-dim split, d=64 and d=32
    /// plateaued near 1180 GF/s while d=128 collapsed to ~708 because 32 live
    /// fragments spilled. With `flash_attention_split_impl` routing d>=96,
    /// d=128 reaches ~1114 and the sweep is flat. Keep this sweep flat — a
    /// dip at one head dim means fragments started spilling again.
    ///
    /// Run with:
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture flash_attention_tiled_speed
    #[test]
    #[ignore]
    fn flash_attention_tiled_speed() {
        use std::time::Instant;
        // h*d is held at 3072 so every (h, d) pair does identical total FLOPs;
        // any difference is register pressure, since fragment count is D/8.
        for (h, d) in [(24usize, 128usize), (48, 64), (96, 32)] {
        let n = 1usize;
        let scale = 1.0 / (d as f32).sqrt();
        println!("\n=== h={h} d={d} (fragments per simdgroup: 2*{}) ===", d / 8);
        println!("{:>8} {:>12} {:>12} {:>9} {:>12} {:>10}",
                 "tokens", "scalar (ms)", "tiled (ms)", "speedup", "mpsgraph(ms)",
                 "tiled GF/s");
        for &l in &[2048usize, 4096, 8192] {
            let q = fa_fill(n * h * l * d, 1);
            let k = fa_fill(n * h * l * d, 2);
            let v = fa_fill(n * h * l * d, 3);
            let qt = GpuTensor::upload_f32_as_f16(vec![n * h * l * d], &q);
            let kt = GpuTensor::upload_f32_as_f16(vec![n * h * l * d], &k);
            let vt = GpuTensor::upload_f32_as_f16(vec![n * h * l * d], &v);
            let mut o = GpuTensor::new_f16(vec![n * h * l * d]);

            // Warm up at the *measured* shape. MPSGraph caches compiled
            // graphs keyed on shape, so warming at a different size leaves a
            // full graph compile inside the timed region and makes MPSGraph
            // look several times slower than it is.
            set_force_flash_attn(false);
            flash_attention_tiled_f16_gpu(&qt, &kt, &vt, &mut o, n, h, l, l, d, scale);
            flash_attention_f16_gpu(&qt, &kt, &vt, &mut o, n, h, l, l, d, scale);
            mpsgraph_sdpa_bf16_gpu(&qt, &kt, &vt, &mut o, n, h, l, l, d, scale);
            flush();

            let t0 = Instant::now();
            flash_attention_f16_gpu(&qt, &kt, &vt, &mut o, n, h, l, l, d, scale);
            flush();
            let scalar_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            flash_attention_tiled_f16_gpu(&qt, &kt, &vt, &mut o, n, h, l, l, d, scale);
            flush();
            let tiled_ms = t1.elapsed().as_secs_f64() * 1e3;

            // Apple's own SDPA, as a ceiling reference. Not usable as the
            // default path (it casts to f16 and overflows on Qwen-family
            // activations) but it says what this GPU can actually do.
            let t2 = Instant::now();
            mpsgraph_sdpa_bf16_gpu(&qt, &kt, &vt, &mut o, n, h, l, l, d, scale);
            flush();
            let mps_ms = t2.elapsed().as_secs_f64() * 1e3;

            // 4*L^2*(h*d) FLOP: QK^T and PV, each 2*L*L*(h*d).
            let gflop = 4.0 * (l as f64) * (l as f64) * (h * d) as f64 / 1e9;
            println!("{l:>8} {scalar_ms:>12.1} {tiled_ms:>12.1} {:>8.1}x {mps_ms:>12.1} {:>10.0}",
                     scalar_ms / tiled_ms, gflop / (tiled_ms / 1e3));
        }
        }
    }
    /// Probe: does this Metal version expose mixed-precision simdgroup MMA
    /// (half inputs accumulating into float), the way CUDA's WMMA does? If it
    /// does, the tiled attention kernel can halve its tile memory and roughly
    /// double MMA throughput without giving up f32 accumulation.
    #[test]
    #[ignore]
    fn probe_mixed_precision_simdgroup_mma() {
        let backend = get_metal();
        let cases: &[(&str, &str)] = &[
            ("half in / float accum",
             "simdgroup_float8x8 d, c; simdgroup_half8x8 a, b; \
              simdgroup_multiply_accumulate(d, a, b, c);"),
            ("all half",
             "simdgroup_half8x8 d, a, b, c; \
              simdgroup_multiply_accumulate(d, a, b, c);"),
            ("bfloat matrix type",
             "simdgroup_matrix<bfloat, 8, 8> d, a, b, c; \
              simdgroup_multiply_accumulate(d, a, b, c);"),
            ("bfloat in / float accum",
             "simdgroup_float8x8 d, c; simdgroup_matrix<bfloat, 8, 8> a, b; \
              simdgroup_multiply_accumulate(d, a, b, c);"),
            ("simdgroup_load bfloat from threadgroup",
             "threadgroup bfloat tg[64]; simdgroup_matrix<bfloat, 8, 8> a; \
              simdgroup_load(a, tg, 8);"),
            ("simdgroup_load bfloat from device",
             "simdgroup_matrix<bfloat, 8, 8> a; \
              simdgroup_load(a, (const device bfloat*)out, 8);"),
            ("simdgroup_load bfloat transposed",
             "threadgroup bfloat tg[64]; simdgroup_matrix<bfloat, 8, 8> a; \
              simdgroup_load(a, tg, 8, ulong2(0,0), true);"),
        ];
        for (label, body) in cases {
            let src = format!(
                "#include <metal_stdlib>\nusing namespace metal;\n\
                 kernel void probe(device float* out [[buffer(0)]]) {{ {body} out[0] = 0; }}\n"
            );
            let opts = metal::CompileOptions::new();
            match backend.device.new_library_with_source(&src, &opts) {
                Ok(_) => println!("SUPPORTED   {label}"),
                Err(e) => {
                    let first = e.lines().find(|l| l.contains("error")).unwrap_or("");
                    println!("unsupported {label}: {}", first.trim());
                }
            }
        }
    }
    // -- Wan per-token modulation -----------------------------------------

    /// CPU reference for the three modulation kernels, written directly from
    /// the block's arithmetic in `wan::model`.
    fn mod_reference(
        x: &[f32], table: &[f32], temb: &[f32],
        n: usize, d: usize, per_token: bool, scale_i: usize, shift_i: usize,
    ) -> Vec<f32> {
        let mut out = x.to_vec();
        for t in 0..n {
            let base = if per_token { t * 6 * d } else { 0 };
            for i in 0..d {
                let scale = table[scale_i * d + i] + temb[base + scale_i * d + i];
                let shift = table[shift_i * d + i] + temb[base + shift_i * d + i];
                out[t * d + i] = out[t * d + i] * (1.0 + scale) + shift;
            }
        }
        out
    }

    #[test]
    fn wan_modulation_kernels_match_cpu() {
        let (n, d) = (7usize, 16usize);
        let x = fa_fill(n * d, 1);
        let table = fa_fill(6 * d, 2);

        for per_token in [false, true] {
            let temb = fa_fill(if per_token { n * 6 * d } else { 6 * d }, 3);
            let layout = if per_token { ModLayout::PerToken } else { ModLayout::PerSample };
            let tbuf = upload_f32_as_f16_buffer(&table);
            let ebuf = upload_f32_as_f16_buffer(&temb);

            // modulate: shift/scale pair (0,1) is attention, (3,4) is the FFN.
            for (shift_i, scale_i) in [(0usize, 1usize), (3, 4)] {
                let mut g = GpuTensor::upload_f32_as_f16(vec![n * d], &x);
                modulate_rows_f16_gpu(&mut g, &tbuf, &ebuf, n, d, layout, scale_i, shift_i);
                let got = g.download_to_f32();
                let want = mod_reference(&x, &table, &temb, n, d, per_token, scale_i, shift_i);
                let worst =
                    got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                assert!(worst < 5e-2, "modulate per_token={per_token} pair=({shift_i},{scale_i}): {worst}");
            }

            // gate
            let mut g = GpuTensor::upload_f32_as_f16(vec![n * d], &x);
            gate_rows_f16_gpu(&mut g, &tbuf, &ebuf, n, d, layout, 2);
            let got = g.download_to_f32();
            let mut want = x.clone();
            for t in 0..n {
                let base = if per_token { t * 6 * d } else { 0 };
                for i in 0..d {
                    want[t * d + i] *= table[2 * d + i] + temb[base + 2 * d + i];
                }
            }
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(worst < 5e-2, "gate per_token={per_token}: {worst}");
        }
    }

    #[test]
    fn wan_final_modulation_adds_the_same_temb_to_shift_and_scale() {
        // The distinguishing property: one temb row feeds both, and only the
        // [2, d] table separates them.
        let (n, d) = (5usize, 12usize);
        let x = fa_fill(n * d, 4);
        let table = fa_fill(2 * d, 5);

        for per_token in [false, true] {
            let temb = fa_fill(if per_token { n * d } else { d }, 6);
            let layout = if per_token { ModLayout::PerToken } else { ModLayout::PerSample };
            let tbuf = upload_f32_as_f16_buffer(&table);
            let ebuf = upload_f32_as_f16_buffer(&temb);
            let mut g = GpuTensor::upload_f32_as_f16(vec![n * d], &x);
            final_modulate_f16_gpu(&mut g, &tbuf, &ebuf, n, d, layout);
            let got = g.download_to_f32();

            let mut want = x.clone();
            for t in 0..n {
                let base = if per_token { t * d } else { 0 };
                for i in 0..d {
                    let te = temb[base + i];
                    let shift = table[i] + te;
                    let scale = table[d + i] + te;
                    want[t * d + i] = want[t * d + i] * (1.0 + scale) + shift;
                }
            }
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(worst < 5e-2, "final modulate per_token={per_token}: {worst}");
        }
    }

    #[test]
    fn per_token_modulation_with_a_uniform_temb_equals_broadcast() {
        // The same invariant the CPU path has, at the kernel level: repeating
        // one modulation across every row must match the broadcast stride-0
        // path. Catches a wrong row stride, which otherwise only shows up as
        // subtly wrong video.
        let (n, d) = (6usize, 16usize);
        let x = fa_fill(n * d, 7);
        let table = fa_fill(6 * d, 8);
        let one = fa_fill(6 * d, 9);
        let repeated: Vec<f32> = (0..n).flat_map(|_| one.clone()).collect();

        let tbuf = upload_f32_as_f16_buffer(&table);
        let mut a = GpuTensor::upload_f32_as_f16(vec![n * d], &x);
        modulate_rows_f16_gpu(
            &mut a, &tbuf, &upload_f32_as_f16_buffer(&one), n, d, ModLayout::PerSample, 1, 0);
        let mut b = GpuTensor::upload_f32_as_f16(vec![n * d], &x);
        modulate_rows_f16_gpu(
            &mut b, &tbuf, &upload_f32_as_f16_buffer(&repeated), n, d, ModLayout::PerToken, 1, 0);
        assert_eq!(a.download_to_f32(), b.download_to_f32());
    }
    /// Where does the Wan DiT's time actually go? Times one sgemm at each of
    /// the shapes the 5B model uses, so the matmul cost can be separated from
    /// the surrounding dispatch and dtype-cast overhead.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture wan_sgemm_shapes
    #[test]
    #[ignore]
    fn wan_sgemm_shapes() {
        use std::time::Instant;
        // (m = tokens, n = out, k = in), as used by a 1560-token forward.
        let shapes = [
            ("attn qkv/out  3072x3072", 1560usize, 3072usize, 3072usize),
            ("ffn up       14336x3072", 1560, 14336, 3072),
            ("ffn down     3072x14336", 1560, 3072, 14336),
        ];
        for f32_scratch in [false, true] {
            set_use_f32_sgemm(f32_scratch);
            println!("\n--- f32 scratch: {f32_scratch} ---");
            for (label, m, n, k) in shapes {
                let a = GpuTensor::upload_f32_as_f16(vec![m * k], &vec![0.01_f32; m * k]);
                let w = upload_f32_as_f16_buffer(&vec![0.01_f32; n * k]);
                let out = GpuTensor::new_f16(vec![m * n]);
                // Warm up (graph/pipeline creation out of the timed region).
                sgemm_f16_a_btrans_buf(&out.buffer, &a.buffer, &w, m, n, k);
                flush();

                let reps = 5;
                let t0 = Instant::now();
                for _ in 0..reps {
                    sgemm_f16_a_btrans_buf(&out.buffer, &a.buffer, &w, m, n, k);
                }
                flush();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                let gflop = 2.0 * m as f64 * n as f64 * k as f64 / 1e9;
                println!("{label}: {ms:8.2} ms  {:8.0} GFLOP/s", gflop / (ms / 1e3));
            }
        }
        set_use_f32_sgemm(false);
    }

    /// The native bf16 GEMM must agree with the MPS f32 route, which is the
    /// path already validated end-to-end against diffusers.
    ///
    /// Shapes deliberately include ragged M and K: Wan runs 5070 tokens, which
    /// is neither a multiple of the 64-row tile nor of the 32-deep K slice, so
    /// the edge handling is the common case here rather than a corner.
    #[test]
    fn bf16_gemm_matches_mps_f32() {
        let shapes = [
            (64usize, 64usize, 32usize),
            (64, 128, 64),
            (130, 96, 96),   // ragged M
            (65, 64, 33),    // ragged M and K
            (5070, 128, 96), // Wan's token count
        ];
        let mut seed = 12345u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        for (m, n, k) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| rnd()).collect();
            let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);
            let gb = GpuTensor::upload_f32_as_f16(vec![n, k], &b);

            set_use_f32_sgemm(true);
            set_use_bf16_gemm(false);
            set_use_mps_gemm(true);
            let ref_out = GpuTensor::new_f16(vec![m, n]);
            sgemm_f16_a_btrans_buf(&ref_out.buffer, &ga.buffer, &gb.buffer, m, n, k);
            let expect = ref_out.download_to_f32();

            set_use_mps_gemm(false);
            set_use_bf16_gemm(true);
            let got_t = GpuTensor::new_f16(vec![m, n]);
            sgemm_f16_a_btrans_buf(&got_t.buffer, &ga.buffer, &gb.buffer, m, n, k);
            let got = got_t.download_to_f32();
            set_use_bf16_gemm(false);
            set_use_f32_sgemm(false);

            let (mut dot, mut na, mut nb, mut worst) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (x, y) in expect.iter().zip(got.iter()) {
                assert!(y.is_finite(), "{m}x{n}x{k}: non-finite output");
                dot += (*x as f64) * (*y as f64);
                na += (*x as f64) * (*x as f64);
                nb += (*y as f64) * (*y as f64);
                worst = worst.max((x - y).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
            // Both sides round their result to bf16 (8 mantissa bits), so a
            // small absolute gap is expected; the cosine is the real check.
            assert!(cos > 0.9999, "{m}x{n}x{k}: cos_sim {cos:.8}, max_abs {worst:.3e}");
        }
    }

    /// MPS f32 sgemm goes non-finite past a certain M at the FFN's width.
    ///
    /// Found by sweeping Wan's token count: 5070 and 7488 tokens produce a
    /// clean forward, 9360 is 100% NaN. Attention was ruled out first (the
    /// scalar path fails identically), leaving the matmul. This isolates it
    /// with no model involved — the native bf16 kernel runs the same shapes as
    /// a control, since it shares nothing with MPS.
    #[test]
    fn sgemm_is_finite_at_large_m() {
        for (n, k, label) in [(3072usize, 3072usize, "q_proj"), (3072, 14336, "ffn_out")] {
        println!("--- {label}: [M,{k}] x [{n},{k}]^T ---");
        let mut seed = 999u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let b: Vec<f32> = (0..n * k).map(|_| rnd()).collect();
        let gb = GpuTensor::upload_f32_as_f16(vec![n, k], &b);

        for m in [4096usize, 8190, 8192, 8448, 9360, 11440] {
            let a: Vec<f32> = (0..m * k).map(|_| rnd() * 0.1).collect();
            let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);
            let mut bad = [0usize; 2];
            for (i, use_bf16) in [false, true].into_iter().enumerate() {
                set_use_f32_sgemm(!use_bf16);
                set_use_bf16_gemm(use_bf16);
                let out = GpuTensor::new_f16(vec![m, n]);
                sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gb.buffer, m, n, k);
                bad[i] = out.download_to_f32().iter().filter(|v| !v.is_finite()).count();
                set_use_bf16_gemm(false);
                set_use_f32_sgemm(false);
            }
            println!("m={m:>6}  mps_f32 non-finite={:>10}  bf16_mma non-finite={:>10}",
                     bad[0], bad[1]);
        }
        }
    }

    /// The chunked MPS path must be numerically right, not merely finite.
    ///
    /// `sgemm_f16_a_btrans_buf` splits M into fixed-height chunks above
    /// `MPS_MAX_ROWS`, with the last aligned to the bottom of the matrix so it
    /// overlaps the previous one. That path only runs at native resolution, and
    /// the DiT-vs-diffusers validation runs at 256 tokens — so nothing has ever
    /// checked its *values*. A wrong offset or a mishandled overlap would
    /// silently degrade every large generation while still producing finite
    /// output.
    ///
    /// The native bf16 MMA kernel is the reference here: it shares no code with
    /// MPS and is bit-exact against it below the chunking threshold.
    /// The UNTRANSPOSED matmul's chunking, which every DiT `Linear` now uses.
    #[test]
    #[ignore]
    fn chunked_sgemm_f16_buf_matches_reference() {
        let (n, k) = (3072usize, 3072usize);
        let mut seed = 99991u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        // B in [k, n] layout, as the untransposed matmul wants.
        let b: Vec<f32> = (0..k * n).map(|_| rnd() * 0.05).collect();
        let gb = GpuTensor::upload_f32_as_f16(vec![k, n], &b);
        // Both storage modes, and repeated, because the failure is
        // intermittent. The half path is the one that matters: it diverges only
        // above MPS_MAX_ROWS, because the chunked path
        // (`..._with_offsets`) originally ignored `half_io` and cast half data
        // as bfloat — giving a DiT that was correct at 192 tokens and pure
        // noise at 11440, which a bf16-only test could never have caught.
        let gb_half = GpuTensor::upload_f32_as_half(vec![k, n], &b);
        for half_io in [false, true] {
        for m in [4096usize, 8192, 8193, 11440] {
            let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let ga = if half_io {
                GpuTensor::upload_f32_as_half(vec![m, k], &a)
            } else {
                GpuTensor::upload_f32_as_f16(vec![m, k], &a)
            };
            let bmat = if half_io { &gb_half } else { &gb };

            set_use_f32_sgemm(true);
            set_sgemm_half_io(half_io);
            let got_t = if half_io {
                GpuTensor::new_half(vec![m, n])
            } else {
                GpuTensor::new_f16(vec![m, n])
            };
            sgemm_f16_buf(&got_t.buffer, &ga.buffer, &bmat.buffer, m, n, k);
            let got = got_t.download_to_f32();
            set_sgemm_half_io(false);
            set_use_f32_sgemm(false);

            // Reference: the bf16 MMA kernel, which shares no code with MPS.
            // It computes A x B^T, so hand it B transposed to [n, k].
            let mut bt = vec![0.0f32; n * k];
            for i in 0..k {
                for j in 0..n {
                    bt[j * k + i] = b[i * n + j];
                }
            }
            let gbt = GpuTensor::upload_f32_as_f16(vec![n, k], &bt);
            let ga_bf = GpuTensor::upload_f32_as_f16(vec![m, k], &a);
            let want_t = GpuTensor::new_f16(vec![m, n]);
            sgemm_bf16_btrans_gpu(&want_t.buffer, &ga_bf.buffer, &gbt.buffer, m, n, k);
            let want = want_t.download_to_f32();

            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (x, y) in want.iter().zip(got.iter()) {
                dot += (*x as f64) * (*y as f64);
                na += (*x as f64) * (*x as f64);
                nb += (*y as f64) * (*y as f64);
            }
            let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
            let bad = got.iter().filter(|v| !v.is_finite()).count();
            let store = if half_io { "half" } else { "bf16" };
            println!("{store:<5} m={m:>6} chunks={:<2} cos_sim={cos:.8} non-finite={bad}",
                     m.div_ceil(MPS_MAX_ROWS));
            // On disagreement, settle it against exact f32 rather than assuming
            // the reference is right: `want` is the MMA kernel, and either side
            // could be the broken one. One row is n*k multiply-adds, cheap.
            if cos <= 0.999 {
                let row = m - 1;
                let (mut e_mps, mut e_mma, mut refmax) = (0.0f32, 0.0f32, 0.0f32);
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for i in 0..k {
                        acc += (a[row * k + i] as f64) * (b[i * n + j] as f64);
                    }
                    let w = acc as f32;
                    refmax = refmax.max(w.abs());
                    e_mps = e_mps.max((w - got[row * n + j]).abs());
                    e_mma = e_mma.max((w - want[row * n + j]).abs());
                }
                println!(
                    "  CONVICT row {row}: |ref|max={refmax:.4}  mps_err={e_mps:.4e}                       mma_err={e_mma:.4e}  -> {} is wrong",
                    if e_mps > e_mma { "MPS" } else { "MMA(reference)" }
                );
            }
            assert_eq!(bad, 0, "{store} m={m}: non-finite");
            assert!(cos > 0.999, "{store} m={m}: sgemm_f16_buf diverges, cos_sim {cos}");
        }
        }
    }

    /// The chunked MPS path (B-transposed) must be numerically right, not merely
    /// finite: it splits M into fixed-height chunks with the last aligned to the
    /// bottom of the matrix, and that only runs at generation scale.
    #[test]
    fn chunked_sgemm_matches_unchunked() {
        let (n, k) = (3072usize, 3072usize);
        let mut seed = 271828u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let b: Vec<f32> = (0..n * k).map(|_| rnd() * 0.05).collect();
        let gb = GpuTensor::upload_f32_as_f16(vec![n, k], &b);

        // Straddle the threshold: below it MPS runs unchunked, above it the
        // chunked path runs. 11440 is Wan's native token count.
        for m in [8192usize, 8193, 9360, 11440, 16384, 16385] {
            let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);

            set_use_f32_sgemm(true);
            set_use_bf16_gemm(false);
            let mps = GpuTensor::new_f16(vec![m, n]);
            sgemm_f16_a_btrans_buf(&mps.buffer, &ga.buffer, &gb.buffer, m, n, k);
            let got = mps.download_to_f32();

            set_use_bf16_gemm(true);
            let reference = GpuTensor::new_f16(vec![m, n]);
            sgemm_f16_a_btrans_buf(&reference.buffer, &ga.buffer, &gb.buffer, m, n, k);
            let want = reference.download_to_f32();
            set_use_bf16_gemm(false);
            set_use_f32_sgemm(false);

            let (mut dot, mut na, mut nb, mut worst) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            let mut worst_row = 0usize;
            for (i, (x, y)) in want.iter().zip(got.iter()).enumerate() {
                dot += (*x as f64) * (*y as f64);
                na += (*x as f64) * (*x as f64);
                nb += (*y as f64) * (*y as f64);
                if (x - y).abs() > worst { worst = (x - y).abs(); worst_row = i / n; }
            }
            let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
            let bad = got.iter().filter(|v| !v.is_finite()).count();
            println!(
                "m={m:>6} chunks={:<2} cos_sim={cos:.8} max_abs={worst:.3e}                  (worst row {worst_row}) non-finite={bad}",
                m.div_ceil(MPS_MAX_ROWS)
            );
            assert_eq!(bad, 0, "m={m}: non-finite output");
            assert!(cos > 0.99999, "m={m}: chunked result diverges, cos_sim {cos}");
        }
    }

    /// Flash attention at Wan's actual sequence length.
    ///
    /// `flash_attention_tiled_matches_scalar_and_cpu` tops out at l_q=100.
    /// Wan runs 11440 tokens with 24 heads at d=128 — 114x longer than
    /// anything previously tested. The tiled kernels carry a running max and
    /// sum and rescale the accumulator once per KV tile, so at 358 tiles any
    /// error in that rescaling compounds in a way short sequences cannot show.
    /// This is the shape the model actually runs.
    #[test]
    fn flash_attention_matches_scalar_at_generation_length() {
        let (n, h, d) = (1usize, 24usize, 128usize);
        for l in [2048usize, 11440] {
            let mut seed = 8675309u32;
            let mut rnd = || {
                seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                ((seed >> 8) as f32 / 8_388_608.0) - 1.0
            };
            let elems = n * h * l * d;
            let qd: Vec<f32> = (0..elems).map(|_| rnd()).collect();
            let kd: Vec<f32> = (0..elems).map(|_| rnd()).collect();
            let vd: Vec<f32> = (0..elems).map(|_| rnd()).collect();
            let q = GpuTensor::upload_f32_as_f16(vec![n, h, l, d], &qd);
            let k = GpuTensor::upload_f32_as_f16(vec![n, h, l, d], &kd);
            let v = GpuTensor::upload_f32_as_f16(vec![n, h, l, d], &vd);
            let scale = 1.0 / (d as f32).sqrt();

            let mut tiled = GpuTensor::new_f16(vec![n, h, l, d]);
            flash_attention_best_f16_gpu(&q, &k, &v, &mut tiled, n, h, l, l, d, scale);
            let got = tiled.download_to_f32();

            // The scalar reference over all heads at 11440 is one dispatch of
            // several seconds, long enough for the watchdog to kill whenever
            // the display wants the GPU. One head at a time keeps each short.
            let head = l * d;
            let mut want = Vec::with_capacity(elems);
            for hi in 0..h {
                let slice = |x: &[f32]| GpuTensor::upload_f32_as_f16(vec![n, 1, l, d], &x[hi * head..(hi + 1) * head]);
                let mut scalar = GpuTensor::new_f16(vec![n, 1, l, d]);
                flash_attention_f16_gpu(&slice(&qd), &slice(&kd), &slice(&vd), &mut scalar, n, 1, l, l, d, scale);
                want.extend(scalar.download_to_f32());
            }

            let (mut dot, mut na, mut nb, mut worst) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (x, y) in want.iter().zip(got.iter()) {
                dot += (*x as f64) * (*y as f64);
                na += (*x as f64) * (*x as f64);
                nb += (*y as f64) * (*y as f64);
                worst = worst.max((x - y).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
            let bad = got.iter().filter(|x| !x.is_finite()).count();
            println!("l={l:>6} h={h} d={d}: cos_sim={cos:.8} max_abs={worst:.3e} non-finite={bad}");
            assert_eq!(bad, 0, "l={l}: tiled attention produced non-finite output");
            assert!(cos > 0.9999, "l={l}: tiled attention diverges, cos_sim {cos}");
        }
    }
}

#[cfg(test)]
mod gemm_bench {
    use super::*;

    /// Whether unfenced MPS matmuls corrupt a dependent chain at each model's
    /// shapes: `up` then `down` projections, each output feeding the next as
    /// in a forward, compared bitwise with a fenced run.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture mps_unfenced_chain
    #[test]
    #[ignore]
    fn mps_unfenced_chain() {
        // (label, rows, model dim, ffn dim, layers)
        let sets = [
            ("sd15 64x64", 4096usize, 320usize, 1280usize, 16usize),
            ("sd15 16x16", 256, 1280, 5120, 16),
            ("sdxl 32x32", 1024, 1280, 5120, 16),
            ("flux 1024²", 4608, 3072, 12288, 8),
            ("krea 768²", 2336, 6144, 16384, 8),
        ];
        // `KLEARU_CHAIN_SHAPES="m,d,f,layers;..."` sweeps other shapes instead.
        let custom: Vec<(String, usize, usize, usize, usize)> = std::env::var("KLEARU_CHAIN_SHAPES")
            .map(|v| v.split(';').map(|t| {
                let n: Vec<usize> = t.split(',').map(|x| x.trim().parse().unwrap()).collect();
                (format!("{}x{}x{}", n[0], n[1], n[2]), n[0], n[1], n[2], n[3])
            }).collect())
            .unwrap_or_default();
        let sets: Vec<(String, usize, usize, usize, usize)> = if custom.is_empty() {
            sets.iter().map(|&(l, m, d, f, n)| (l.to_string(), m, d, f, n)).collect()
        } else {
            custom
        };
        let runs: usize = std::env::var("KLEARU_CHAIN_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
        let mut seed = 11u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let n_sets = sets.len();
        for (si, (label, m, d, f, layers)) in sets.into_iter().enumerate() {
            let label = label.as_str();
            // Diagnostics: `KLEARU_CHAIN_DRAIN=1` empties the buffer pool before
            // each set; `KLEARU_CHAIN_PRE_FENCED=1` runs every set but the last
            // fenced, so only state they leave behind can reach it.
            if std::env::var_os("KLEARU_CHAIN_DRAIN").is_some() { flush(); drain_pool(); }
            let pre_fenced = std::env::var_os("KLEARU_CHAIN_PRE_FENCED").is_some() && si + 1 < n_sets;
            // `KLEARU_CHAIN_LAST_FENCED=1`: the last set's runs are fenced too, so
            // any difference left is damage done by the unfenced sets before it.
            let pre_fenced = pre_fenced
                || (std::env::var_os("KLEARU_CHAIN_LAST_FENCED").is_some() && si + 1 == n_sets);
            // Scaled so activations stay O(1) through the chain.
            let wu: Vec<f32> = (0..f * d).map(|_| rnd() * (3.0 / d as f32).sqrt()).collect();
            let wd: Vec<f32> = (0..d * f).map(|_| rnd() * (3.0 / f as f32).sqrt()).collect();
            let x0: Vec<f32> = (0..m * d).map(|_| rnd()).collect();
            let (gu, gd) = (GpuTensor::upload_f32_as_f16(vec![f, d], &wu), GpuTensor::upload_f32_as_f16(vec![d, f], &wd));
            let chain = |batched: bool| -> Vec<f32> {
                let x = GpuTensor::upload_f32_as_f16(vec![m, d], &x0);
                let h = GpuTensor::new_f16(vec![m, f]);
                if batched { begin_batch(); }
                for _ in 0..layers {
                    sgemm_f16_a_btrans_buf(&h.buffer, &x.buffer, &gu.buffer, m, f, d);
                    sgemm_f16_a_btrans_buf(&x.buffer, &h.buffer, &gd.buffer, m, d, f);
                }
                x.download_to_f32()
            };
            let modes: &[bool] = if std::env::var_os("KLEARU_CHAIN_SHAPES").is_some() { &[false] } else { &[false, true] };
            for &batched in modes {
                let prev = set_mps_barrier(true);
                let want = chain(batched);
                set_mps_barrier(pre_fenced);
                let (mut bad_runs, mut bad_rows, mut nonfinite) = (0, 0, 0);
                for _ in 0..runs {
                    let got = chain(batched);
                    let rows = (0..m).filter(|r| {
                        got[r * d..(r + 1) * d].iter().zip(&want[r * d..(r + 1) * d]).any(|(a, b)| a.to_bits() != b.to_bits())
                    }).count();
                    if rows > 0 { bad_runs += 1; bad_rows += rows; }
                    nonfinite += got.iter().filter(|v| !v.is_finite()).count();
                }
                set_mps_barrier(prev);
                let wf = want.iter().filter(|v| !v.is_finite()).count();
                println!("{label:<11} batched={batched:<5} fenced ref non-finite={wf}; unfenced: {bad_runs}/{runs} runs differ ({bad_rows} rows), {nonfinite} non-finite values");
            }
        }
    }

    /// `mps_unfenced_chain`'s chain with every matmul writing its own output,
    /// so the first one to go wrong — and its rows — can be read off.
    /// `KLEARU_CHAIN_SHAPES`/`KLEARU_CHAIN_RUNS` as there.
    #[test]
    #[ignore]
    fn mps_unfenced_chain_locate() {
        let shapes: Vec<(usize, usize, usize, usize)> = std::env::var("KLEARU_CHAIN_SHAPES")
            .unwrap_or_else(|_| "4096,320,1280,16;256,1280,5120,16;1024,1280,5120,16;4608,3072,12288,8;2336,6144,16384,8".into())
            .split(';').map(|t| {
                let n: Vec<usize> = t.split(',').map(|x| x.trim().parse().unwrap()).collect();
                (n[0], n[1], n[2], n[3])
            }).collect();
        let runs: usize = std::env::var("KLEARU_CHAIN_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        let mut seed = 11u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        for (m, d, f, layers) in shapes {
            let wu: Vec<f32> = (0..f * d).map(|_| rnd() * (3.0 / d as f32).sqrt()).collect();
            let wd: Vec<f32> = (0..d * f).map(|_| rnd() * (3.0 / f as f32).sqrt()).collect();
            let x0: Vec<f32> = (0..m * d).map(|_| rnd()).collect();
            let (gu, gd) = (GpuTensor::upload_f32_as_f16(vec![f, d], &wu), GpuTensor::upload_f32_as_f16(vec![d, f], &wd));
            // outs[2i] = up i [m, f], outs[2i+1] = down i [m, d]
            let chain = || -> Vec<Vec<f32>> {
                let x = GpuTensor::upload_f32_as_f16(vec![m, d], &x0);
                let outs: Vec<GpuTensor> = (0..2 * layers)
                    .map(|j| GpuTensor::new_f16(vec![m, if j % 2 == 0 { f } else { d }]))
                    .collect();
                for i in 0..layers {
                    let src = if i == 0 { &x } else { &outs[2 * i - 1] };
                    sgemm_f16_a_btrans_buf(&outs[2 * i].buffer, &src.buffer, &gu.buffer, m, f, d);
                    sgemm_f16_a_btrans_buf(&outs[2 * i + 1].buffer, &outs[2 * i].buffer, &gd.buffer, m, d, f);
                }
                outs.iter().map(|o| o.download_to_f32()).collect()
            };
            let prev = set_mps_barrier(true);
            let want = chain();
            set_mps_barrier(false);
            for run in 0..runs {
                let got = chain();
                let first = (0..got.len()).find(|&j| got[j].iter().zip(&want[j]).any(|(a, b)| a.to_bits() != b.to_bits()));
                if let Some(j) = first {
                    let cols = if j % 2 == 0 { f } else { d };
                    let rows: Vec<usize> = (0..m).filter(|r| {
                        got[j][r * cols..(r + 1) * cols].iter().zip(&want[j][r * cols..(r + 1) * cols]).any(|(a, b)| a.to_bits() != b.to_bits())
                    }).collect();
                    let nf = got[j].iter().filter(|v| !v.is_finite()).count();
                    println!("{m}x{d}x{f} run {run}: first bad = {} {} ({m}x{cols}, k={}), {} rows {}..={}, {nf} non-finite",
                        if j % 2 == 0 { "up" } else { "down" }, j / 2, if j % 2 == 0 { d } else { f },
                        rows.len(), rows[0], rows[rows.len() - 1]);
                }
            }
            set_mps_barrier(prev);
            println!("{m}x{d}x{f}: done");
        }
    }

    /// MPSMatrixMultiplication with its output across a 4 GiB boundary of GPU
    /// address space, at the Krea VAE attention's score shape: raw, then
    /// through the wrapper with the pool seeded with that same buffer, which
    /// `acquire_mps_buffer` must refuse.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture mps_matmul_across_4gib
    #[test]
    #[ignore]
    fn mps_matmul_across_4gib() {
        let backend = get_metal();
        let (m, n, k) = (3640usize, 9216usize, 384usize);
        let mut seed = 3u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let new = |bytes: usize| backend.device.new_buffer(bytes as u64, metal::MTLResourceOptions::StorageModeShared);
        let upload = |v: &[f32]| {
            let b = new(v.len() * 4);
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents() as *mut f32, v.len()) };
            b
        };
        let av: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let bv: Vec<f32> = (0..n * k).map(|_| rnd()).collect();
        let (a, b) = (upload(&av), upload(&bv));
        let read = |c: &Buffer| -> Vec<f32> {
            flush();
            unsafe { std::slice::from_raw_parts(c.contents() as *const f32, m * n) }.to_vec()
        };
        let bad_rows = |got: &[f32], want: &[f32]| -> Vec<usize> {
            (0..m).filter(|r| got[r * n..(r + 1) * n].iter().zip(&want[r * n..(r + 1) * n]).any(|(x, y)| x.to_bits() != y.to_bits())).collect()
        };
        let mm = |c: &Buffer| unsafe {
            dispatch_mps_matmul_with_transpose(backend, &a, &b, c, m, n, k, MPS_DATA_TYPE_FLOAT32, 4, false, true, n, k)
        };
        let clean = new(m * n * 4);
        mm(&clean);
        let want = read(&clean);
        let mut held = Vec::new();
        let crossing = loop {
            let c = new(m * n * 4);
            if crosses_4gib(&c) { break c; }
            held.push(c);
        };
        let boundary_row = (((crossing.gpu_address() >> 32) + 1) << 32).saturating_sub(crossing.gpu_address()) as usize / (n * 4);
        mm(&crossing);
        let rows = bad_rows(&read(&crossing), &want);
        println!("raw MPS, output crossing at row {boundary_row}: {} bad rows {:?}..{:?}", rows.len(), rows.first(), rows.last());

        // The wrapper, with the pool primed to hand out the crossing buffer.
        let av16: Vec<f32> = av.iter().map(|v| half::bf16::from_f32(*v).to_f32()).collect();
        let bv16: Vec<f32> = bv.iter().map(|v| half::bf16::from_f32(*v).to_f32()).collect();
        let (ga, gb) = (GpuTensor::upload_f32_as_f16(vec![m, k], &av16), GpuTensor::upload_f32_as_f16(vec![n, k], &bv16));
        let out = GpuTensor::new_f16(vec![m, n]);
        set_use_f32_sgemm(true);
        sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gb.buffer, m, n, k);
        let want16 = out.download_to_f32();
        flush();
        release_buffer(crossing);
        sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gb.buffer, m, n, k);
        let got16 = out.download_to_f32();
        set_use_f32_sgemm(false);
        let rows: Vec<usize> = (0..m).filter(|r| got16[r * n..(r + 1) * n].iter().zip(&want16[r * n..(r + 1) * n]).any(|(x, y)| x.to_bits() != y.to_bits())).collect();
        println!("wrapper with a crossing buffer pooled: {} bad rows", rows.len());
        assert!(rows.is_empty());
    }

    /// Whether MPSGraph convolution shares MPSMatrixMultiplication's 4 GiB
    /// bug (see `acquire_mps_buffer`): the VAE's 3x3 conv at 768² with its
    /// input, then its output, placed across a 4 GiB boundary, against the
    /// same conv on clean buffers.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture mpsgraph_conv_across_4gib
    #[test]
    #[ignore]
    fn mpsgraph_conv_across_4gib() {
        use half::slice::HalfFloatSliceExt;
        let (c, h, w) = (96usize, 768usize, 768usize);
        let mut seed = 5u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let x: Vec<f32> = (0..c * h * w).map(|_| rnd()).collect();
        let wt: Vec<f32> = (0..c * c * 9).map(|_| rnd() * 0.05).collect();
        let wid = next_weight_id();
        let bytes = c * h * w * 2;
        let fill = |buf: &Buffer| unsafe {
            std::slice::from_raw_parts_mut(buf.contents() as *mut half::f16, x.len()).convert_from_f32_slice(&x);
        };
        let read = |buf: &Buffer| -> Vec<f32> {
            flush();
            let mut out = vec![0.0f32; c * h * w];
            unsafe { std::slice::from_raw_parts(buf.contents() as *const half::f16, out.len()) }.convert_to_f32_slice(&mut out);
            out
        };
        // Allocate until a buffer of `bytes` crosses; the rest are held so
        // each attempt lands somewhere new.
        let crossing = || -> (Buffer, Vec<Buffer>) {
            let mut held = Vec::new();
            loop {
                let b = get_metal().device.new_buffer(bytes as u64, metal::MTLResourceOptions::StorageModeShared);
                if crosses_4gib(&b) { return (b, held); }
                held.push(b);
            }
        };
        let clean_in = get_metal().device.new_buffer(bytes as u64, metal::MTLResourceOptions::StorageModeShared);
        fill(&clean_in);
        let (want_buf, ..) = mpsgraph_conv2d_half(&clean_in, &wt, wid, 1, c, h, w, c, 3, 3, 1, 1);
        assert!(!crosses_4gib(&want_buf) && !crosses_4gib(&clean_in));
        let want = read(&want_buf);
        let compare = |what: &str, got: &[f32]| {
            let rows = (0..c * h).filter(|r| got[r * w..(r + 1) * w].iter().zip(&want[r * w..(r + 1) * w]).any(|(a, b)| a.to_bits() != b.to_bits())).count();
            println!("{what}: {rows} of {} channel-rows differ, {} non-finite", c * h, got.iter().filter(|v| !v.is_finite()).count());
        };
        let (cin, _held) = crossing();
        fill(&cin);
        let (out, ..) = mpsgraph_conv2d_half(&cin, &wt, wid, 1, c, h, w, c, 3, 3, 1, 1);
        compare("input across 4 GiB", &read(&out));
        // The conv takes its output from the pool: seed the pool with a
        // crossing buffer of exactly that size.
        let (cout, _held2) = crossing();
        flush();
        release_buffer(cout);
        let (out, ..) = mpsgraph_conv2d_half(&clean_in, &wt, wid, 1, c, h, w, c, 3, 3, 1, 1);
        println!("output buffer crosses 4 GiB: {}", crosses_4gib(&out));
        compare("output across 4 GiB", &read(&out));
    }

    /// What the MPS fence (`set_mps_barrier`) costs at other models' matmul
    /// shapes, batched as SD's UNet batches and unbatched as the DiTs run —
    /// so turning it on for them can be judged without their weights.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture mps_fence_cost
    #[test]
    #[ignore]
    fn mps_fence_cost() {
        // (label, [(m, n, k)]) — one transformer block's projections each.
        let sd15_64: Vec<(usize, usize, usize)> = [(4096, 320, 320); 4].into_iter()
            .chain([(77, 320, 768); 2]).chain([(4096, 2560, 320), (4096, 320, 1280)]).collect();
        let sd15_16: Vec<(usize, usize, usize)> = [(256, 1280, 1280); 4].into_iter()
            .chain([(77, 1280, 768); 2]).chain([(256, 10240, 1280), (256, 1280, 5120)]).collect();
        let sdxl_32: Vec<(usize, usize, usize)> = [(1024, 1280, 1280); 4].into_iter()
            .chain([(77, 1280, 2048); 2]).chain([(1024, 10240, 1280), (1024, 1280, 5120)]).collect();
        let flux: Vec<(usize, usize, usize)> =
            vec![(4096, 9216, 3072), (4096, 3072, 3072), (4096, 12288, 3072), (4096, 3072, 12288)];
        let sets = [("sd15 64x64", sd15_64), ("sd15 16x16", sd15_16), ("sdxl 32x32", sdxl_32), ("flux 1024²", flux)];
        let mut seed = 7u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        println!("{:<11} {:>7} {:>12} {:>12} {:>9}", "set", "batched", "off ms/mm", "on ms/mm", "overhead");
        for (label, shapes) in sets {
            let bufs: Vec<_> = shapes.iter().map(|&(m, n, k)| {
                let a: Vec<f32> = (0..m * k).map(|_| rnd() * 0.1).collect();
                let b: Vec<f32> = (0..n * k).map(|_| rnd() * 0.1).collect();
                (GpuTensor::upload_f32_as_f16(vec![m, k], &a), GpuTensor::upload_f32_as_f16(vec![n, k], &b),
                 GpuTensor::new_f16(vec![m, n]), m, n, k)
            }).collect();
            let reps = if label.starts_with("flux") { 3 } else { 40 };
            for batched in [true, false] {
                let time = |fenced: bool| -> f64 {
                    let prev = set_mps_barrier(fenced);
                    let run = || {
                        if batched { begin_batch(); }
                        for (a, b, c, m, n, k) in &bufs {
                            sgemm_f16_a_btrans_buf(&c.buffer, &a.buffer, &b.buffer, *m, *n, *k);
                        }
                        flush();
                    };
                    run();
                    let t = std::time::Instant::now();
                    for _ in 0..reps { run(); }
                    set_mps_barrier(prev);
                    t.elapsed().as_secs_f64() * 1e3 / (reps * bufs.len()) as f64
                };
                // Interleave to spread drift across both.
                let (mut off, mut on) = (0.0, 0.0);
                for _ in 0..2 { off += time(false); on += time(true); }
                println!("{label:<11} {batched:>7} {:>12.3} {:>12.3} {:>8.1}%", off / 2.0, on / 2.0, (on / off - 1.0) * 100.0);
            }
        }
    }

    /// Krea 2's matmuls at 1024² (4120 rows) through the production path and
    /// through bare MPS on operands already in f16, to separate MPS's own
    /// speed from the wrapper's casts, zero-fills, chunking and fences.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture krea_matmul_ceiling
    #[test]
    #[ignore]
    fn krea_matmul_ceiling() {
        let backend = get_metal();
        let m = 4120usize;
        let half = m / 2;
        // (label, n, k, calls per block)
        let shapes = [
            ("q/gate/out", 6144usize, 6144usize, 3usize),
            ("k/v", 1536, 6144, 2),
            ("ff gate/up", 16384, 6144, 2),
            ("ff down", 6144, 16384, 1),
            ("gate+up as one", 32768, 6144, 0),
        ];
        let mut seed = 5u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let mut held = Vec::new();
        let mut half_buf = |v: &[f32]| loop {
            let b = upload_f32_as_half_buffer(v);
            if !crosses_4gib(&b) { break b; }
            held.push(b);
        };
        let time = |f: &dyn Fn()| -> f64 {
            f();
            flush();
            let reps = 4;
            let t = std::time::Instant::now();
            for _ in 0..reps { f(); }
            flush();
            t.elapsed().as_secs_f64() / reps as f64
        };
        let mut totals = [0.0f64; 5];
        for (label, n, k, per_block) in shapes {
            let av: Vec<f32> = (0..m * k).map(|_| rnd() * 0.1).collect();
            let bv: Vec<f32> = (0..k * n).map(|_| rnd() * 0.05).collect();
            let (a, b) = (GpuTensor::upload_f32_as_f16(vec![m, k], &av), GpuTensor::upload_f32_as_f16(vec![k, n], &bv));
            let out = GpuTensor::new_f16(vec![m, n]);
            let (a16, b16, c16) = (half_buf(&av), half_buf(&bv), half_buf(&vec![0.0; m * n]));
            let wrapper_chunks = || for c in 0..2 {
                sgemm_f16_buf_with_offsets(&out.buffer, c * half * n, &a.buffer, c * half * k, &b.buffer, 0, half, n, k);
            };
            let fenced = |on: bool| move || {
                let prev = set_mps_barrier(on);
                wrapper_chunks();
                set_mps_barrier(prev);
            };
            let runs: [(&str, Box<dyn Fn()>); 5] = [
                ("wrapper 2x2060 fenced", Box::new(fenced(true))),
                ("wrapper 2x2060", Box::new(fenced(false))),
                ("wrapper 1x4120", Box::new(|| unsafe {
                    dispatch_mps_matmul_bf16_via_f32(backend, &a.buffer, &b.buffer, &out.buffer, m, n, k, false, false, k, n)
                })),
                ("MPS f16 2x2060", Box::new(|| unsafe {
                    for c in 0..2 {
                        dispatch_mps_matmul_with_offsets(backend, &a16, c * half * k * 2, &b16, 0, &c16, c * half * n * 2,
                            half, n, k, MPS_DATA_TYPE_FLOAT16, 2, false, false, k, n);
                    }
                })),
                ("MPS f16 1x4120", Box::new(|| unsafe {
                    dispatch_mps_matmul_with_transpose(backend, &a16, &b16, &c16, m, n, k, MPS_DATA_TYPE_FLOAT16, 2, false, false, k, n)
                })),
            ];
            let gflop = 2.0 * (m * n * k) as f64 / 1e9;
            println!("{label} ({m}x{n}x{k}, {gflop:.0} GFLOP, {per_block}/block):");
            for (i, (what, f)) in runs.iter().enumerate() {
                let dt = time(f.as_ref());
                totals[i] += dt * (per_block * 28) as f64;
                println!("  {what:<22} {:7.1} ms  {:5.2} TF/s", dt * 1e3, gflop / 1e3 / dt);
            }
        }
        println!("28 blocks' matmuls (gate/up as two calls):");
        let names = ["wrapper 2x2060 fenced", "wrapper 2x2060", "wrapper 1x4120", "MPS f16 2x2060", "MPS f16 1x4120"];
        for (what, t) in names.iter().zip(totals) {
            println!("  {what:<22} {t:6.2} s");
        }
    }

    /// Krea's FFN up-projection back to back for `KLEARU_SUSTAIN_SECS`
    /// (default 120), printing throughput per 5 s window — whether the GPU
    /// holds its burst rate under a load as long as a generation. Windows
    /// alternate between the production wrapper (bf16 operands cast to f16
    /// every call) and bare MPS on operands already in f16, so both see the
    /// same thermal state; the averages skip the first 30 s.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture krea_matmul_sustained
    #[test]
    #[ignore]
    fn krea_matmul_sustained() {
        let backend = get_metal();
        let secs: f64 = std::env::var("KLEARU_SUSTAIN_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(120.0);
        let (m, n, k) = (2060usize, 16384usize, 6144usize);
        let mut seed = 9u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let av: Vec<f32> = (0..m * k).map(|_| rnd() * 0.1).collect();
        let bv: Vec<f32> = (0..k * n).map(|_| rnd() * 0.05).collect();
        let a = GpuTensor::upload_f32_as_f16(vec![m, k], &av);
        let b = GpuTensor::upload_f32_as_f16(vec![k, n], &bv);
        let out = GpuTensor::new_f16(vec![m, n]);
        let (a16, b16, c16) = (upload_f32_as_half_buffer(&av), upload_f32_as_half_buffer(&bv), upload_f32_as_half_buffer(&vec![0.0; m * n]));
        assert!(![&a16, &b16, &c16].iter().any(|x| crosses_4gib(x)), "rerun: a bare-MPS operand crosses 4 GiB");
        let gflop = 2.0 * (m * n * k) as f64 / 1e9;
        let names = ["wrapper", "bare MPS f16"];
        let mut sums = [(0.0f64, 0usize); 2];
        let start = std::time::Instant::now();
        let (mut window, mut calls, mut mode) = (std::time::Instant::now(), 0usize, 0usize);
        while start.elapsed().as_secs_f64() < secs {
            if mode == 0 {
                sgemm_f16_buf(&out.buffer, &a.buffer, &b.buffer, m, n, k);
            } else {
                unsafe { dispatch_mps_matmul_with_transpose(backend, &a16, &b16, &c16, m, n, k, MPS_DATA_TYPE_FLOAT16, 2, false, false, k, n) };
            }
            calls += 1;
            if calls % 8 == 0 {
                flush();
                let dt = window.elapsed().as_secs_f64();
                if dt >= 5.0 {
                    let tf = calls as f64 * gflop / 1e3 / dt;
                    let t = start.elapsed().as_secs_f64();
                    println!("{t:6.1} s  {:<12} {tf:5.2} TF/s", names[mode]);
                    if t > 30.0 {
                        sums[mode].0 += tf;
                        sums[mode].1 += 1;
                    }
                    (window, calls, mode) = (std::time::Instant::now(), 0, 1 - mode);
                }
            }
        }
        flush();
        for (name, (s, c)) in names.iter().zip(sums) {
            println!("after 30 s, {name:<12} {:5.2} TF/s over {c} windows", s / c.max(1) as f64);
        }
    }

    /// Throughput of the matmul paths at the DiT's real shapes.
    ///
    /// The whole forward runs at ~1.8 TFLOP/s against roughly 10 the hardware
    /// can reach, and matmul is ~65% of it. MPS is pinned to its f32 path
    /// (f16 is still all-NaN here, and only 1.38x anyway), so the native
    /// simdgroup kernel is the only way off that ceiling — this measures the
    /// gap without needing the 10 GB model.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture gemm_throughput
    #[test]
    #[ignore]
    fn gemm_throughput() {
        // m, n, k for one 11440-token forward: QKV/out projections, then the
        // two FFN matmuls that dominate.
        let shapes = [
            ("qkv/out ", 11440usize, 3072usize, 3072usize),
            ("ffn_proj", 11440, 14336, 3072),
            ("ffn_out ", 11440, 3072, 14336),
        ];
        let mut seed = 7u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        println!("{:<9} {:>22} {:>12} {:>12}", "shape", "GFLOP", "mps_f32", "bf16_mma");
        let (mut tot_mps, mut tot_mma) = (0.0f64, 0.0f64);
        for (label, m, n, k) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| rnd() * 0.1).collect();
            let b: Vec<f32> = (0..n * k).map(|_| rnd() * 0.1).collect();
            let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);
            let gb = GpuTensor::upload_f32_as_f16(vec![n, k], &b);
            let out = GpuTensor::new_f16(vec![m, n]);
            let gflop = 2.0 * m as f64 * n as f64 * k as f64 / 1e9;

            let mut time = |use_mma: bool| -> f64 {
                set_use_mps_gemm(!use_mma);
                set_use_bf16_gemm(use_mma);
                set_use_f32_sgemm(!use_mma);
                // Warm up: first call compiles/caches, and MPS pays graph setup.
                sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gb.buffer, m, n, k);
                flush();
                let t = std::time::Instant::now();
                let reps = 3;
                for _ in 0..reps {
                    sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gb.buffer, m, n, k);
                }
                flush();
                let dt = t.elapsed().as_secs_f64() / reps as f64;
                set_use_bf16_gemm(false);
                set_use_mps_gemm(false);
                set_use_f32_sgemm(false);
                dt
            };
            let t_mps = time(false);
            let t_mma = time(true);
            tot_mps += t_mps;
            tot_mma += t_mma;
            println!(
                "{label} {gflop:>12.1} GFLOP  {:>7.2} TF/s  {:>7.2} TF/s",
                gflop / 1e3 / t_mps, gflop / 1e3 / t_mma
            );
        }
        println!("per-block matmul total: mps {:.1} ms, bf16_mma {:.1} ms  ({:.1}x)",
                 tot_mps * 1e3, tot_mma * 1e3, tot_mma / tot_mps);

        // `ffn_out` is 3x slower than `ffn_proj` at identical FLOPs. They differ
        // only in orientation: proj is A[m,k] x W[n,k]^T with k=3072, out is the
        // same call with k=14336. If the B-transposed path is what costs, the
        // untransposed one at the same shape will be much faster — and weights
        // are static, so pre-transposing at load time is free at runtime.
        println!("\n--- ffn_out shape: B-transposed vs untransposed ---");
        let (m, n, k) = (11440usize, 3072usize, 14336usize);
        let a: Vec<f32> = (0..m * k).map(|_| rnd() * 0.1).collect();
        let bt: Vec<f32> = (0..n * k).map(|_| rnd() * 0.1).collect();
        let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);
        let gbt = GpuTensor::upload_f32_as_f16(vec![n, k], &bt);
        let gbn = GpuTensor::upload_f32_as_f16(vec![k, n], &bt);
        let out = GpuTensor::new_f16(vec![m, n]);
        let gflop = 2.0 * m as f64 * n as f64 * k as f64 / 1e9;
        set_use_f32_sgemm(true);
        for (label, transposed) in [("B-transposed", true), ("untransposed", false)] {
            if transposed {
                sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gbt.buffer, m, n, k);
            } else {
                sgemm_f16_buf(&out.buffer, &ga.buffer, &gbn.buffer, m, n, k);
            }
            flush();
            let t = std::time::Instant::now();
            for _ in 0..3 {
                if transposed {
                    sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gbt.buffer, m, n, k);
                } else {
                    sgemm_f16_buf(&out.buffer, &ga.buffer, &gbn.buffer, m, n, k);
                }
            }
            flush();
            let dt = t.elapsed().as_secs_f64() / 3.0;
            println!("{label:<14} {:>7.2} TF/s  ({:.1} ms)", gflop / 1e3 / dt, dt * 1e3);
        }
        set_use_f32_sgemm(false);
    }
}

#[cfg(test)]
mod transpose_semantics {
    use super::*;

    /// Pin down what `transpose_outer_f16_gpu` actually does, since a
    /// weight-layout change built on the wrong assumption produced a DiT with

    /// Confirm MLX's simdgroup fragment mapping on this hardware.
    ///
    /// `mlx/backend/metal/kernels/steel/gemm/mma.h` documents that each lane of
    /// an 8x8 fragment owns one row and two consecutive columns. Two attention
    /// optimisations depend on that being true here — a per-row rescale of the
    /// accumulator without a diagonal-matrix MMA, and keeping the score tile in
    /// registers — and a wrong mapping corrupts output without failing to
    /// compile, so it is checked rather than assumed.
    #[test]
    fn simdgroup_fragment_layout_matches_mlx() {
        use metal::MTLSize;
        let backend = get_metal();
        let src: Vec<f32> = (0..64).map(|i| i as f32).collect();   // r*8 + c
        let inbuf = GpuTensor::new_f32(vec![64]);
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(), inbuf.buffer.contents() as *mut f32, src.len());
        }
        let out = GpuTensor::new_f32(vec![64]);
        with_cmd(|cmd| {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&backend.simdgroup_layout_probe_pipe);
            enc.set_buffer(0, Some(&inbuf.buffer), 0);
            enc.set_buffer(1, Some(&out.buffer), 0);
            enc.dispatch_threads(MTLSize::new(32, 1, 1), MTLSize::new(32, 1, 1));
            enc.end_encoding();
        });
        flush();
        let got = out.download_to_f32();

        let mut mismatches = Vec::new();
        for lane in 0..32usize {
            let qid = lane / 4;
            let fm = (qid & 4) + ((lane / 2) % 4);          // row
            let fn_ = (qid & 2) * 2 + (lane % 2) * 2;       // first column
            let want = [(fm * 8 + fn_) as f32, (fm * 8 + fn_ + 1) as f32];
            let have = [got[lane * 2], got[lane * 2 + 1]];
            if have != want {
                mismatches.push((lane, have, want));
            }
        }
        for (lane, have, want) in mismatches.iter().take(6) {
            println!("lane {lane:2}: got {have:?} want {want:?}");
        }
        // Every element exactly once, so the two per lane really do partition.
        let mut seen = vec![0u32; 64];
        for v in &got {
            assert!(*v >= 0.0 && *v < 64.0, "lane reported {v}");
            seen[*v as usize] += 1;
        }
        assert!(seen.iter().all(|c| *c == 1), "elements do not partition");
        assert!(
            mismatches.is_empty(),
            "{} of 32 lanes disagree with MLX's mapping",
            mismatches.len()
        );
        println!("MLX mapping confirmed: each lane owns row fm, columns fn and fn+1");
    }

    /// `pad_end_1` must put the data in the top-left and zeros on the new
    /// bottom row and right column — not centre it, and not wrap.
    ///
    /// Getting this backwards shifts every downsample in the VAE encoder by a
    /// pixel, which does not crash and does not look obviously wrong; it just
    /// makes the encoded latent subtly not the image.
    #[test]
    fn pad_end_1_puts_zeros_only_on_the_far_edges() {
        let (c, h, w) = (2usize, 3usize, 4usize);
        let src: Vec<f32> = (0..c * h * w).map(|i| (i + 1) as f32).collect();
        for half in [false, true] {
            let t = if half {
                GpuTensor::upload_f32_as_half(vec![c, h, w], &src)
            } else {
                GpuTensor::upload_f32_as_f16(vec![c, h, w], &src)
            };
            let out = pad_end_1_f16_gpu(&t, c, h, w).download_to_f32();
            assert_eq!(out.len(), c * (h + 1) * (w + 1));
            let (ho, wo) = (h + 1, w + 1);
            for ci in 0..c {
                for y in 0..ho {
                    for x in 0..wo {
                        let got = out[(ci * ho + y) * wo + x];
                        let want = if y < h && x < w {
                            src[(ci * h + y) * w + x]
                        } else {
                            0.0
                        };
                        assert_eq!(got, want, "half={half} c={ci} y={y} x={x}");
                    }
                }
            }
        }
    }

    /// cos_sim -0.116.
    #[test]
    fn transpose_outer_is_a_2d_transpose_when_p_is_one() {
        let (a, b) = (3usize, 4usize);
        // src[i][j] = i*10 + j
        let src: Vec<f32> = (0..a * b).map(|e| ((e / b) * 10 + (e % b)) as f32).collect();
        let g = GpuTensor::upload_f32_as_f16(vec![a, b], &src);
        let t = transpose_outer_f16_gpu(&g, a, b, 1);
        let got = t.download_to_f32();
        assert_eq!(got.len(), a * b);
        let mut want = vec![0.0f32; a * b];
        for i in 0..a {
            for j in 0..b {
                want[j * a + i] = src[i * b + j];
            }
        }
        println!("src  {src:?}");
        println!("got  {got:?}");
        println!("want {want:?}");
        assert_eq!(got, want, "transpose_outer(p=1) is not [a,b] -> [b,a]");
    }
}

#[cfg(test)]
mod attn_bench {
    use super::*;

    /// Flash-attention throughput at the DiT's real shape.
    ///
    /// After the weight-transpose fix, attention is 68.6% of a native-resolution
    /// forward and runs at roughly 1.1 TF/s — about a tenth of what the
    /// simdgroup units should reach. This measures it directly so the kernel can
    /// be iterated on without loading the 10 GB model.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture attention_throughput
    #[test]
    #[ignore]
    fn attention_throughput() {
        let (n, h, d) = (1usize, 24usize, 128usize);
        let mut seed = 31337u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        println!("{:<8} {:>12} {:>12} {:>12}", "L", "GFLOP", "time", "TFLOP/s");
        for l in [2048usize, 5070, 11440] {
            let elems = n * h * l * d;
            let q = GpuTensor::upload_f32_as_f16(
                vec![n, h, l, d], &(0..elems).map(|_| rnd()).collect::<Vec<_>>());
            let k = GpuTensor::upload_f32_as_f16(
                vec![n, h, l, d], &(0..elems).map(|_| rnd()).collect::<Vec<_>>());
            let v = GpuTensor::upload_f32_as_f16(
                vec![n, h, l, d], &(0..elems).map(|_| rnd()).collect::<Vec<_>>());
            let mut o = GpuTensor::new_f16(vec![n, h, l, d]);
            let scale = 1.0 / (d as f32).sqrt();
            // QK^T and PV: 2 * L * L * d each.
            let gflop = 2.0 * 2.0 * l as f64 * l as f64 * d as f64 * h as f64 / 1e9;

            flash_attention_best_f16_gpu(&q, &k, &v, &mut o, n, h, l, l, d, scale);
            flush();
            let t = std::time::Instant::now();
            let reps = 3;
            for _ in 0..reps {
                flash_attention_best_f16_gpu(&q, &k, &v, &mut o, n, h, l, l, d, scale);
            }
            flush();
            let dt = t.elapsed().as_secs_f64() / reps as f64;
            println!("{l:<8} {gflop:>10.1} GF {:>10.1} ms {:>10.2} TF/s",
                     dt * 1e3, gflop / 1e3 / dt);
        }
    }
}

#[cfg(test)]
mod attn_occupancy {
    use super::*;

    /// How much threadgroup memory the flash kernels ask for, against the
    /// device limit. Occupancy is capped by this: at D=128 the split kernel's
    /// staging is large enough that few threadgroups fit per core, which would
    /// explain a throughput plateau that does not move with head-dim.
    #[test]
    #[ignore]
    fn flash_threadgroup_memory_budget() {
        let dev = &get_metal().device;
        let limit = dev.max_threadgroup_memory_length() as usize;
        println!("device max threadgroup memory: {} bytes ({} KB)", limit, limit / 1024);
        const BM: usize = 32;
        const BN: usize = 32;
        const BNS: usize = 64;   // split kernel's traversal block
        for d in [64usize, 96, 128] {
            // split kernel's formula, in floats
            // Split: Q tile as bfloat (not a full f32 output stage) plus the two
            // score buffers at the wider traversal block.
            let split = BM * d / 2 + 2 * BM * BNS + (BM * BNS) / 2 + 3 * BM;
            let tiled = BM * d + BM * BN + (BM * BN) / 2 + 3 * BM + 4 * 64;
            let sb = split * 4;
            let tb = tiled * 4;
            println!(
                "d={d:<4} split {:>6} B ({:>4.1} KB, {:.2} threadgroups/core)   \
                 tiled {:>6} B ({:>4.1} KB, {:.2}/core)",
                sb, sb as f64 / 1024.0, limit as f64 / sb as f64,
                tb, tb as f64 / 1024.0, limit as f64 / tb as f64,
            );
        }
    }
}

#[cfg(test)]
mod matmul_stability {
    use super::*;

    /// Which matmul is the intermittent one?
    ///
    /// `chunked_sgemm_f16_buf_matches_reference` fails ~2 runs in 3 with
    /// cos_sim ~0.33, at varying M — but it compares MPS against the bf16 MMA
    /// kernel, so either side could be at fault. This runs each path against
    /// ITSELF repeatedly: whichever one disagrees with its own previous output
    /// on identical inputs is the unstable one.
    #[test]
    #[ignore]
    fn which_matmul_is_unstable() {
        let (m, n, k) = (11440usize, 3072usize, 3072usize);
        let mut seed = 5150u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..n * k).map(|_| rnd() * 0.05).collect();
        let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);
        let gb = GpuTensor::upload_f32_as_f16(vec![n, k], &b);

        for (label, use_mma) in [("mps_f32 ", false), ("bf16_mma", true)] {
            let mut first: Option<Vec<f32>> = None;
            let mut mismatches = 0usize;
            let reps = 8;
            for _ in 0..reps {
                set_use_bf16_gemm(use_mma);
                set_use_f32_sgemm(!use_mma);
                let out = GpuTensor::new_f16(vec![m, n]);
                sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gb.buffer, m, n, k);
                let v = out.download_to_f32();
                set_use_bf16_gemm(false);
                set_use_f32_sgemm(false);
                match &first {
                    None => first = Some(v),
                    Some(f) => {
                        let worst = f.iter().zip(v.iter())
                            .fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs()));
                        if worst > 1e-6 {
                            mismatches += 1;
                            println!("  {label}: run differs from run 0, max_abs={worst:.4e}");
                        }
                    }
                }
            }
            println!("{label}: {mismatches}/{} repeats disagreed with the first",
                     reps - 1);
        }
    }
}

#[cfg(test)]
mod matmul_truth {
    use super::*;

    /// When MPS and the bf16 MMA kernel disagree, which one is wrong?
    ///
    /// `chunked_sgemm_f16_buf_matches_reference` fails ~2 processes in 3 with
    /// cos_sim ~0.33, and both paths are self-consistent within a process — so
    /// one of them is deterministically wrong for that process, and comparing
    /// them to each other cannot say which.
    ///
    /// A full CPU matmul at these sizes is 108 GFLOP, but a single output row
    /// is only n*k = 9.4 MFLOP. Checking a handful of rows against exact f32
    /// arithmetic is enough to convict.
    ///
    ///   cargo test -p klearu-diffusion --features metal --lib --release \
    ///     -- --ignored --nocapture matmul_ground_truth
    #[test]
    #[ignore]
    fn matmul_ground_truth() {
        let (m, n, k) = (11440usize, 3072usize, 3072usize);
        let mut seed = 20260904u32;
        let mut rnd = || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        // Round the inputs to bf16 up front so the CPU reference sees exactly
        // the values the GPU does; otherwise the comparison carries an
        // irrelevant input-quantisation error.
        let q = |v: f32| half::bf16::from_f32(v).to_f32();
        let a: Vec<f32> = (0..m * k).map(|_| q(rnd())).collect();
        let b: Vec<f32> = (0..n * k).map(|_| q(rnd() * 0.05)).collect();
        let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);
        let gbt = GpuTensor::upload_f32_as_f16(vec![n, k], &b);

        let run = |use_mma: bool| -> Vec<f32> {
            set_use_bf16_gemm(use_mma);
            set_use_f32_sgemm(!use_mma);
            let out = GpuTensor::new_f16(vec![m, n]);
            sgemm_f16_a_btrans_buf(&out.buffer, &ga.buffer, &gbt.buffer, m, n, k);
            let v = out.download_to_f32();
            set_use_bf16_gemm(false);
            set_use_f32_sgemm(false);
            v
        };
        // Mirror the failing test's structure: several sizes and both storage
        // modes in one process. The single-shape version above never
        // reproduced, which already says the trigger is not the arithmetic of
        // any one matmul but something about the sequence of allocations.
        let gb_half = GpuTensor::upload_f32_as_half(vec![n, k], &b);
        let ga_half = GpuTensor::upload_f32_as_half(vec![m, k], &a);
        for half_io in [false, true] {
            for mm in [4096usize, 8192, 8193, 11440] {
                let (aa, bb) = if half_io { (&ga_half, &gb_half) } else { (&ga, &gbt) };
                set_use_f32_sgemm(true);
                set_sgemm_half_io(half_io);
                let o = if half_io {
                    GpuTensor::new_half(vec![mm, n])
                } else {
                    GpuTensor::new_f16(vec![mm, n])
                };
                sgemm_f16_a_btrans_buf(&o.buffer, &aa.buffer, &bb.buffer, mm, n, k);
                let got = o.download_to_f32();
                set_sgemm_half_io(false);
                set_use_f32_sgemm(false);

                // Convict against exact f32 on the last row, which is where the
                // bottom-aligned final chunk lands.
                let row = mm - 1;
                let mut err = 0.0f32;
                let mut refmax = 0.0f32;
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for i in 0..k {
                        acc += (a[row * k + i] as f64) * (b[j * k + i] as f64);
                    }
                    let want = acc as f32;
                    refmax = refmax.max(want.abs());
                    err = err.max((want - got[row * n + j]).abs());
                }
                let store = if half_io { "half" } else { "bf16" };
                let verdict = if err > 0.05 * refmax { "  <-- WRONG" } else { "" };
                println!("{store:<5} m={mm:>6} last-row err={err:.4e} |ref|max={refmax:.4}{verdict}");
            }
        }

        let mps = run(false);
        let mma = run(true);

        // Agreement between the two GPU paths, so this run is labelled.
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (x, y) in mma.iter().zip(mps.iter()) {
            d += (*x as f64) * (*y as f64);
            na += (*x as f64) * (*x as f64);
            nb += (*y as f64) * (*y as f64);
        }
        println!("mps vs mma: cos_sim={:.8}", d / (na.sqrt() * nb.sqrt() + 1e-12));

        // Exact f32 reference for a few rows, including the chunk boundaries.
        let bound = MPS_MAX_ROWS;
        for &row in &[0usize, bound - 1, bound, bound + 1, m / 2, m - 1] {
            if row >= m { continue; }
            let mut err_mps = 0.0f32;
            let mut err_mma = 0.0f32;
            let mut ref_absmax = 0.0f32;
            for j in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += (a[row * k + i] as f64) * (b[j * k + i] as f64);
                }
                let want = acc as f32;
                ref_absmax = ref_absmax.max(want.abs());
                err_mps = err_mps.max((want - mps[row * n + j]).abs());
                err_mma = err_mma.max((want - mma[row * n + j]).abs());
            }
            println!(
                "row {row:>6}: |ref|max={ref_absmax:8.4}  mps_err={err_mps:.4e}  \
                 mma_err={err_mma:.4e}"
            );
        }
    }

    #[test]
    fn native_gemm_and_gemv_match_cpu_all_modes_and_edges() {
        let cases = [
            (1usize, 37usize, 29usize),
            (3, 64, 64),
            (8, 131, 97),
            (13, 37, 29),
            (64, 64, 64),
            (73, 131, 97),
        ];
        for &(m, n, k) in &cases {
            let a: Vec<f32> = (0..m * k).map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05).collect();
            let b_nt: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.05).collect();
            let mut b_nn = vec![0.0f32; k * n];
            for row in 0..n {
                for col in 0..k {
                    b_nn[col * n + row] = b_nt[row * k + col];
                }
            }
            let mut want = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += a[r * k + kk] as f64 * b_nt[c * k + kk] as f64;
                    }
                    want[r * n + c] = acc as f32;
                }
            }

            for (half_io, use_f32) in [(false, true), (false, false), (true, false)] {
                let _hg = scoped_sgemm_half_io(half_io);
                let _fg = scoped_f32_sgemm(use_f32);
                let ga = if half_io {
                    GpuTensor::upload_f32_as_half(vec![m, k], &a)
                } else {
                    GpuTensor::upload_f32_as_f16(vec![m, k], &a)
                };
                let gb_nt = if half_io {
                    GpuTensor::upload_f32_as_half(vec![n, k], &b_nt)
                } else {
                    GpuTensor::upload_f32_as_f16(vec![n, k], &b_nt)
                };
                let gb_nn = if half_io {
                    GpuTensor::upload_f32_as_half(vec![k, n], &b_nn)
                } else {
                    GpuTensor::upload_f32_as_f16(vec![k, n], &b_nn)
                };
                let out_nt = if half_io { GpuTensor::new_half(vec![m, n]) } else { GpuTensor::new_f16(vec![m, n]) };
                let out_nn = if half_io { GpuTensor::new_half(vec![m, n]) } else { GpuTensor::new_f16(vec![m, n]) };
                sgemm_f16_a_btrans_buf(&out_nt.buffer, &ga.buffer, &gb_nt.buffer, m, n, k);
                sgemm_f16_buf(&out_nn.buffer, &ga.buffer, &gb_nn.buffer, m, n, k);

                let got_nt = out_nt.download_to_f32();
                let got_nn = out_nn.download_to_f32();
                let tol = if half_io { 0.02 } else { 0.05 };
                for (label, got) in [("NT", &got_nt), ("NN", &got_nn)] {
                    let max_err = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
                    assert!(
                        max_err < tol,
                        "native GEMM/GEMV {label} (half={half_io}, f32={use_f32}) {m}x{n}x{k}: max_err={max_err} >= {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn flash_attention_gqa_causal_hybrid_half_matches_cpu() {
        let (n, hq, hkv, lq, lkv, l_valid, d) = (1usize, 8usize, 2usize, 37usize, 53usize, 41usize, 64usize);
        let scale = 1.0 / (d as f32).sqrt();
        let q: Vec<f32> = (0..n * hq * lq * d).map(|i| (((i * 7 + 1) % 31) as f32 - 15.0) * 0.04).collect();
        let k: Vec<f32> = (0..n * hkv * lkv * d).map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.04).collect();
        let v: Vec<f32> = (0..n * hkv * lkv * d).map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.04).collect();

        for mask in [AttentionMask::None, AttentionMask::Causal, AttentionMask::HybridPrefixCausal(11)] {
            let mut want = vec![0.0f32; n * hq * lq * d];
            let gqa = hq / hkv;
            for h in 0..hq {
                let kh = h / gqa;
                for qi in 0..lq {
                    let max_k = match mask {
                        AttentionMask::None => l_valid,
                        AttentionMask::Causal => l_valid.min(qi + 1),
                        AttentionMask::HybridPrefixCausal(p) => {
                            // Prefix (0..p) is causal; suffix (p..L) is full bidirectional.
                            if qi < p { l_valid.min(qi + 1) } else { l_valid }
                        }
                    };
                    let mut scores = vec![f32::NEG_INFINITY; max_k];
                    let mut m_val = f32::NEG_INFINITY;
                    for ki in 0..max_k {
                        let mut dot = 0.0f64;
                        for di in 0..d {
                            dot += q[(h * lq + qi) * d + di] as f64 * k[(kh * lkv + ki) * d + di] as f64;
                        }
                        let s = (dot as f32) * scale;
                        scores[ki] = s;
                        m_val = m_val.max(s);
                    }
                    let mut sum = 0.0f64;
                    let mut probs = vec![0.0f64; max_k];
                    for ki in 0..max_k {
                        let p = ((scores[ki] - m_val) as f64).exp();
                        probs[ki] = p;
                        sum += p;
                    }
                    for di in 0..d {
                        let mut acc = 0.0f64;
                        for ki in 0..max_k {
                            acc += (probs[ki] / sum) * v[(kh * lkv + ki) * d + di] as f64;
                        }
                        want[(h * lq + qi) * d + di] = acc as f32;
                    }
                }
            }

            for half_io in [false, true] {
                let (gq, gk, gv, mut go) = if half_io {
                    (
                        GpuTensor::upload_f32_as_half(vec![n, hq, lq, d], &q),
                        GpuTensor::upload_f32_as_half(vec![n, hkv, lkv, d], &k),
                        GpuTensor::upload_f32_as_half(vec![n, hkv, lkv, d], &v),
                        GpuTensor::new_half(vec![n, hq, lq, d]),
                    )
                } else {
                    (
                        GpuTensor::upload_f32_as_f16(vec![n, hq, lq, d], &q),
                        GpuTensor::upload_f32_as_f16(vec![n, hkv, lkv, d], &k),
                        GpuTensor::upload_f32_as_f16(vec![n, hkv, lkv, d], &v),
                        GpuTensor::new_f16(vec![n, hq, lq, d]),
                    )
                };
                assert!(flash_attention_gqa_f16_gpu(
                    &gq, &gk, &gv, &mut go, n, hq, hkv, lq, lkv, l_valid, d, scale, mask,
                ));
                let got = go.download_to_f32();
                let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let tol = if half_io { 5e-3 } else { 2e-2 };
                assert!(
                    max_err < tol,
                    "FlashAttention GQA (half={half_io}, mask={mask:?}) max_err={max_err} >= {tol}"
                );
            }
        }
    }

    #[test]
    fn fused_opt_kernels_match_unfused_reference() {
        let rows = 12usize;
        let dim = 64usize;
        let x: Vec<f32> = (0..rows * dim).map(|i| ((i * 17) % 29) as f32 * 0.07 - 0.9).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let table: Vec<f32> = (0..6 * dim).map(|i| ((i * 13) % 19) as f32 * 0.03 - 0.25).collect();
        let temb: Vec<f32> = (0..6 * dim).map(|i| ((i * 7) % 11) as f32 * 0.04 - 0.2).collect();

        // 1. rms_norm_f16_gpu_out vs in-place rms_norm_f16_gpu
        for half_io in [false, true] {
            let (gx, gw) = if half_io {
                (GpuTensor::upload_f32_as_half(vec![rows, dim], &x), upload_f32_as_half_buffer(&w))
            } else {
                (GpuTensor::upload_f32_as_f16(vec![rows, dim], &x), upload_f32_as_f16_buffer(&w))
            };
            let mut ref_x = gx.clone_data();
            rms_norm_f16_gpu(&mut ref_x, &gw, rows, dim, 1e-6);
            let got = rms_norm_f16_gpu_out(&gx, &gw, rows, dim, 1e-6).download_to_f32();
            let want = ref_x.download_to_f32();
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-3, "rms_norm_out half={half_io} err={err}");
        }

        // 2. rms_norm_wf32_modulate_f16_gpu_out vs clone + rms_norm_wf32 + modulate_rows
        {
            let gx = GpuTensor::upload_f32_as_f16(vec![rows, dim], &x);
            let gw = upload_f32_buffer(&w);
            let gt = upload_f32_as_f16_buffer(&table);
            let ge = upload_f32_as_f16_buffer(&temb);
            let mut ref_x = gx.clone_data();
            rms_norm_wf32_f16_gpu(&mut ref_x, &gw, rows, dim, 1e-6);
            modulate_rows_f16_gpu(&mut ref_x, &gt, &ge, rows, dim, ModLayout::PerSample, 0, 1);
            let got = rms_norm_wf32_modulate_f16_gpu_out(
                &gx, &gw, &gt, &ge, rows, dim, 1e-6, ModLayout::PerSample, 0, 1,
            ).download_to_f32();
            let want = ref_x.download_to_f32();
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 3e-2, "rms_norm_wf32_modulate err={err}");
        }

        // 3. layer_norm_modulate_f16_gpu_out vs layer_norm_out(1, 0) + modulate_rows (both bf16 & half)
        for half_io in [false, true] {
            let (gx, gt, ge, ones, zeros) = if half_io {
                (
                    GpuTensor::upload_f32_as_half(vec![rows, dim], &x),
                    upload_f32_as_half_buffer(&table),
                    upload_f32_as_half_buffer(&temb),
                    upload_f32_as_half_buffer(&vec![1.0; dim]),
                    upload_f32_as_half_buffer(&vec![0.0; dim]),
                )
            } else {
                (
                    GpuTensor::upload_f32_as_f16(vec![rows, dim], &x),
                    upload_f32_as_f16_buffer(&table),
                    upload_f32_as_f16_buffer(&temb),
                    upload_f32_as_f16_buffer(&vec![1.0; dim]),
                    upload_f32_as_f16_buffer(&vec![0.0; dim]),
                )
            };
            let mut ref_x = layer_norm_f16_gpu_out(&gx, &ones, &zeros, dim, 1e-6);
            modulate_rows_f16_gpu(&mut ref_x, &gt, &ge, rows, dim, ModLayout::PerSample, 1, 0);
            let got = layer_norm_modulate_f16_gpu_out(
                &gx, &gt, &ge, rows, dim, 1e-6, ModLayout::PerSample, 1, 0,
            ).download_to_f32();
            let want = ref_x.download_to_f32();
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 3e-2, "layer_norm_modulate half={half_io} err={err}");
        }

        // 4. swiglu_split_f16_gpu + split_3 + split_4 + concat_seq_hl
        {
            let hidden = 32usize;
            let gu: Vec<f32> = (0..rows * hidden * 2).map(|i| ((i * 11) % 23) as f32 * 0.1 - 1.0).collect();
            let ggu = GpuTensor::upload_f32_as_f16(vec![rows, hidden * 2], &gu);
            let got = swiglu_split_f16_gpu(&ggu, rows, hidden).download_to_f32();
            for r in 0..rows {
                for j in 0..hidden {
                    let g = gu[r * 2 * hidden + j];
                    let u = gu[r * 2 * hidden + hidden + j];
                    let want = (g / (1.0 + (-g).exp())) * u;
                    assert!((got[r * hidden + j] - want).abs() < 3e-2);
                }
            }

            let fused: Vec<f32> = (0..rows * (16 + 8 + 8 + 16)).map(|i| (i % 97) as f32 * 0.25).collect();
            let gf = GpuTensor::upload_f32_as_f16(vec![rows, 48], &fused);
            let (a, b, c, d) = split_4_f16_gpu(&gf, rows, 16, 8, 8, 16);
            assert_eq!(a.download_to_f32()[0..16], fused[0..16]);
            assert_eq!(b.download_to_f32()[0..8], fused[16..24]);
            assert_eq!(c.download_to_f32()[0..8], fused[24..32]);
            assert_eq!(d.download_to_f32()[0..16], fused[32..48]);

            let (a3, b3, c3) = split_3_f16_gpu(&gf, rows, 16, 16, 16);
            assert_eq!(a3.download_to_f32()[0..16], fused[0..16]);
            assert_eq!(b3.download_to_f32()[0..16], fused[16..32]);
            assert_eq!(c3.download_to_f32()[0..16], fused[32..48]);

            let pre: Vec<f32> = (0..2 * 3 * 4).map(|i| i as f32).collect();
            let suf: Vec<f32> = (0..2 * 2 * 4).map(|i| 100.0 + i as f32).collect();
            let gp = GpuTensor::upload_f32_as_f16(vec![2, 3, 4], &pre);
            let gs = GpuTensor::upload_f32_as_f16(vec![2, 2, 4], &suf);
            let cat = concat_seq_hl_f16_gpu(&gp, &gs, 2, 3, 2, 4).download_to_f32();
            assert_eq!(&cat[0..12], &pre[0..12]);
            assert_eq!(&cat[12..20], &suf[0..8]);
            assert_eq!(&cat[20..32], &pre[12..24]);
            assert_eq!(&cat[32..40], &suf[8..16]);
        }
    }

    /// Pure-CPU test (ZERO Metal/GPU calls): verifies `etf_sign_masks_u32` matches
    /// `klearu_accel::etf::AnalyticEtf` across even (`d=16,64,256`) and odd (`d=8,32,128,512`)
    /// powers of two, and checks that all new exotic MSL kernels are embedded in `KERNELS_MSL`.
    #[test]
    fn pure_cpu_etf_masks_and_msl_exotic_kernels_check() {
        use klearu_accel::e8::fwht_block_inplace;
        use klearu_accel::etf::AnalyticEtf;

        for &(dim, num_bases) in &[(16usize, 4usize), (32, 6), (64, 8), (128, 4), (256, 4), (512, 4)] {
            let etf = AnalyticEtf::new(dim, num_bases);
            let masks = etf_sign_masks_u32(dim, num_bases);
            let wpb = dim.div_ceil(32);
            assert_eq!(masks.len(), num_bases * wpb);

            let x: Vec<f32> = (0..dim).map(|i| ((i as f32 * 0.37).sin()) * 1.5).collect();
            let mut want = vec![0.0f32; num_bases * dim];
            etf.analysis(&x, &mut want);

            let scale = 1.0f32 / (num_bases as f32).sqrt();
            let mut got = vec![0.0f32; num_bases * dim];
            for m in 0..num_bases {
                let dst = &mut got[m * dim..(m + 1) * dim];
                for i in 0..dim {
                    let bit = (masks[m * wpb + (i >> 5)] >> (i & 31)) & 1;
                    dst[i] = x[i] * if bit != 0 { -scale } else { scale };
                }
                fwht_block_inplace(dst, dim);
            }

            let max_diff = want
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "etf_sign_masks_u32 diverged from AnalyticEtf at dim={dim}, bases={num_bases}: {max_diff}"
            );
        }

        for kernel_name in [
            "kernel void fwht_block_bf16(",
            "kernel void gemv_leech_bf16(",
            "kernel void sgemm_leech_bf16(",
            "kernel void etf_apply_signs_bf16(",
            "kernel void etf_topk_silu_affine_bf16(",
            "kernel void ldr_fft_apply_bf16(",
            "kernel void symplectic_bias_act_bf16(",
            "kernel void tropical_matmul_nt_f32(",
            "kernel void tropical_matmul_nt_i8(",
            "kernel void tropical_lift_bf16_to_f32(",
            "kernel void amg_restrict_2d_f32(",
            "kernel void amg_prolong_add_2d_f32(",
            "kernel void amg_jacobi_smooth_2d_f32(",
            "kernel void gather_rows_bf16(",
            "kernel void row_exp_shift_bf16(",
            "kernel void fmm_far_accumulate_bf16(",
        ] {
            assert!(
                KERNELS_MSL.contains(kernel_name),
                "missing MSL kernel: {kernel_name}"
            );
        }
        assert!(KERNELS_MSL.contains("threadgroup float smem[512];"));
    }
}

#[cfg(test)]
mod exotic_metal_tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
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
        fn next_bf16_f32(&mut self) -> f32 {
            half::bf16::from_f32(self.next_f32()).to_f32()
        }
        fn next_i8(&mut self) -> i8 {
            (self.next_u64() & 0xFF) as i8
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    fn rel_l2_err(got: &[f32], want: &[f32]) -> f64 {
        assert_eq!(got.len(), want.len());
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&g, &w) in got.iter().zip(want.iter()) {
            let d = (g as f64) - (w as f64);
            num += d * d;
            den += (w as f64) * (w as f64);
        }
        (num / (den + 1e-12)).sqrt()
    }

    fn upload_u32_vec(vals: &[u32]) -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        upload_raw_bytes(&bytes)
    }

    #[test]
    fn test_metal_fwht_block_256_and_512() {
        use klearu_accel::e8::fwht_block_inplace;

        let mut rng = TestRng::new(0xF00D_1234_5678_9ABC);
        for &(m, k, block_size) in &[(16usize, 512usize, 256usize), (16, 1024, 512)] {
            let x: Vec<f32> = (0..m * k).map(|_| rng.next_bf16_f32() * 1.5).collect();
            let mut want = x.clone();
            for r in 0..m {
                fwht_block_inplace(&mut want[r * k..(r + 1) * k], block_size);
            }

            let gx = GpuTensor::upload_f32_as_f16(vec![m, k], &x);
            let gy = fwht_block_f16_gpu(&gx, m, k, block_size);
            let got = gy.download_to_f32();

            let rerr = rel_l2_err(&got, &want);
            let cos = cosine_sim(&got, &want);
            assert!(
                rerr < 1.5e-2 && cos > 0.9995,
                "fwht_block_f16_gpu(bs={block_size}) mismatch: rel_err={rerr:.5}, cos={cos:.6}"
            );

            // Involution check: H (H x) == x
            let gx_rec = fwht_block_f16_gpu(&gy, m, k, block_size).download_to_f32();
            let inv_err = rel_l2_err(&gx_rec, &x);
            assert!(
                inv_err < 1.5e-2,
                "fwht_block_f16_gpu(bs={block_size}) involution err={inv_err:.5}"
            );
        }
    }

    #[test]
    fn test_metal_leech_gemv_and_sgemm_1_5_and_2_5_with_wy_and_svd() {
        use crate::weight::quant::{
            dequantize_leech, quantize_f32_to_leech, WeightQuant,
        };
        use klearu_accel::blas::sgemm_nt;
        use klearu_accel::leech::LeechBits;

        let mut rng = TestRng::new(0x1EEC_4024_BEEF_CAFE);
        // 256 x 256 satisfies WeightQuant::applies_to (>= 65536, K % 32 == 0) AND exercises
        // partial 96-weight group tail (256 = 2*96 + 64) + Hadamard block 256!
        let (n, k) = (256usize, 256usize);
        let mut weights = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                weights[r * k + c] = rng.next_bf16_f32() * 0.25;
            }
        }
        // Inject strong low-rank & column outlier spikes so SVD and WY branches do real work.
        for mode in 0..4 {
            let u: Vec<f32> = (0..n).map(|_| rng.next_f32() * 1.8).collect();
            let v: Vec<f32> = (0..k)
                .map(|c| if c % 32 == mode { 3.5 } else { rng.next_f32() * 0.1 })
                .collect();
            for r in 0..n {
                for c in 0..k {
                    weights[r * k + c] += u[r] * v[c];
                }
            }
        }
        let bias_f32: Vec<f32> = (0..n).map(|_| rng.next_bf16_f32() * 0.5).collect();
        let bias_buf = upload_f32_as_f16_buffer(&bias_f32);

        // Test 1-3 via GpuQuantWeight::from_f32 (Leech1_5, Leech2_5, SvdLeech{rank:16, Bit2_5}),
        // and test 4-5 with wy_rank = 16 (Leech2_5 + WY16, SvdLeech16 + WY16).
        let configs: Vec<(&str, GpuQuantWeight, Vec<f32>)> = vec![
            {
                let gw = GpuQuantWeight::from_f32(&weights, n, k, WeightQuant::Leech1_5);
                assert!(matches!(gw, GpuQuantWeight::Leech { .. }));
                let q = quantize_f32_to_leech(&weights, n, k, LeechBits::Bit1_5, 0, 0);
                ("Leech1_5", gw, dequantize_leech(&q))
            },
            {
                let gw = GpuQuantWeight::from_f32(&weights, n, k, WeightQuant::Leech2_5);
                assert!(matches!(gw, GpuQuantWeight::Leech { .. }));
                let q = quantize_f32_to_leech(&weights, n, k, LeechBits::Bit2_5, 0, 0);
                ("Leech2_5", gw, dequantize_leech(&q))
            },
            {
                let gw = GpuQuantWeight::from_f32(
                    &weights,
                    n,
                    k,
                    WeightQuant::SvdLeech {
                        rank: 16,
                        bits: LeechBits::Bit2_5,
                    },
                );
                assert!(matches!(gw, GpuQuantWeight::Leech { rank: 16, .. }));
                let q = quantize_f32_to_leech(&weights, n, k, LeechBits::Bit2_5, 16, 0);
                ("SvdLeech2_5_r16", gw, dequantize_leech(&q))
            },
            {
                let q = quantize_f32_to_leech(&weights, n, k, LeechBits::Bit2_5, 0, 16);
                let dq = dequantize_leech(&q);
                let gw = GpuQuantWeight::from_quantized_leech(q);
                assert!(matches!(gw, GpuQuantWeight::Leech { wy: Some(_), .. }));
                ("Leech2_5_wy16", gw, dq)
            },
            {
                let q = quantize_f32_to_leech(&weights, n, k, LeechBits::Bit2_5, 16, 16);
                let dq = dequantize_leech(&q);
                let gw = GpuQuantWeight::from_quantized_leech(q);
                assert!(matches!(
                    gw,
                    GpuQuantWeight::Leech {
                        rank: 16,
                        wy: Some(_),
                        ..
                    }
                ));
                ("SvdLeech2_5_r16_wy16", gw, dq)
            },
        ];

        for &(label, ref gw, ref w_ref) in &configs {
            // Test BOTH M = 1, 4 (gemv_leech_bf16) AND M = 32, 64 (sgemm_leech_bf16)
            for &m in &[1usize, 4, 32, 64] {
                let a: Vec<f32> = (0..m * k).map(|_| rng.next_bf16_f32() * 0.8).collect();
                let c_init: Vec<f32> = (0..m * n).map(|_| rng.next_bf16_f32() * 0.5).collect();
                let ga = GpuTensor::upload_f32_as_f16(vec![m, k], &a);

                let mut base_ref = vec![0.0f32; m * n];
                sgemm_nt(m, n, k, 1.0, &a, k, w_ref, k, 0.0, &mut base_ref, n);

                for &(use_bias, add_c) in &[(false, false), (true, false), (false, true), (true, true)] {
                    let mut want = base_ref.clone();
                    for r in 0..m {
                        for col in 0..n {
                            let idx = r * n + col;
                            if use_bias {
                                want[idx] += bias_f32[col];
                            }
                            if add_c {
                                want[idx] += c_init[idx];
                            }
                        }
                    }

                    let mut out_gpu = if add_c {
                        GpuTensor::upload_f32_as_f16(vec![m, n], &c_init)
                    } else {
                        GpuTensor::new_f16(vec![m, n])
                    };
                    sgemm_quant_epilogue_gpu(
                        &mut out_gpu,
                        &ga,
                        gw,
                        if use_bias { Some(&bias_buf) } else { None },
                        add_c,
                        m,
                        n,
                        k,
                    );
                    let got = out_gpu.download_to_f32();
                    let cos = cosine_sim(&got, &want);
                    let rerr = rel_l2_err(&got, &want);
                    assert!(
                        cos > 0.999 && rerr < 2e-2,
                        "Leech {label} M={m} bias={use_bias} add_c={add_c}: cos={cos:.6}, rel_err={rerr:.5}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_metal_compact_wy_apply_and_inverse() {
        use klearu_accel::wy::CompactWy;

        let mut rng = TestRng::new(0xC049_AC77_BEEF_1234);
        let (d, k, b) = (256usize, 16usize, 16usize);
        let vecs: Vec<Vec<f32>> = (0..k)
            .map(|_| (0..d).map(|_| rng.next_f32()).collect())
            .collect();
        let wy = CompactWy::from_householders(d, &vecs);
        let x: Vec<f32> = (0..b * d).map(|_| rng.next_bf16_f32() * 1.5).collect();

        let mut y_cpu = vec![0.0f32; b * d];
        let mut x_rec_cpu = vec![0.0f32; b * d];
        wy.apply(&x, b, &mut y_cpu);
        wy.apply_inverse(&y_cpu, b, &mut x_rec_cpu);

        let gx = GpuTensor::upload_f32_as_f16(vec![b, d], &x);
        let gy_mat = GpuTensor::upload_f32_as_f16(vec![d, k], &wy.y);
        let gt_mat = GpuTensor::upload_f32_as_f16(vec![k, k], &wy.t);

        let gy_gpu = compact_wy_apply_f16_gpu(&gx, &gy_mat, &gt_mat, b, d, k);
        let y_gpu = gy_gpu.download_to_f32();
        let fwd_err = rel_l2_err(&y_gpu, &y_cpu);
        let fwd_cos = cosine_sim(&y_gpu, &y_cpu);
        assert!(
            fwd_err < 1e-2 && fwd_cos > 0.9995,
            "compact_wy_apply mismatch: rel_err={fwd_err:.5}, cos={fwd_cos:.6}"
        );

        let gx_rec_gpu = compact_wy_apply_inverse_f16_gpu(&gy_gpu, &gy_mat, &gt_mat, b, d, k);
        let x_rec_gpu = gx_rec_gpu.download_to_f32();
        let inv_err = rel_l2_err(&x_rec_gpu, &x);
        let inv_cpu_err = rel_l2_err(&x_rec_gpu, &x_rec_cpu);
        assert!(
            inv_err < 1e-2 && inv_cpu_err < 1e-2,
            "compact_wy_apply_inverse mismatch: roundtrip_err={inv_err:.5}, vs_cpu={inv_cpu_err:.5}"
        );
    }

    #[test]
    fn test_metal_etf_mlp_256_and_512_sparse_and_dense() {
        use klearu_accel::etf::{AnalyticEtf, ZeroWeightEtfMlp};

        let mut rng = TestRng::new(0xE7F0_2560_5120_9999);
        let cases = [
            (256usize, 8usize, 64usize, 16usize),
            (256, 8, 0, 16),
            (512, 8, 64, 16),
            (512, 8, 0, 16),
        ];

        for &(dim, num_bases, top_k, batch) in &cases {
            let etf = AnalyticEtf::new(dim, num_bases);
            let atoms = etf.num_atoms();
            let gate_scale: Vec<f32> = (0..atoms)
                .map(|_| half::bf16::from_f32(0.7 + rng.next_f32() * 0.5).to_f32())
                .collect();
            let gate_bias: Vec<f32> = (0..atoms)
                .map(|_| half::bf16::from_f32(rng.next_f32() * 0.3).to_f32())
                .collect();
            let out_scale: Vec<f32> = (0..atoms)
                .map(|_| half::bf16::from_f32(0.8 + rng.next_f32() * 0.4).to_f32())
                .collect();

            let mlp = ZeroWeightEtfMlp::from_params(
                etf,
                gate_scale.clone(),
                gate_bias.clone(),
                out_scale.clone(),
                top_k,
            );
            let x: Vec<f32> = (0..batch * dim).map(|_| rng.next_bf16_f32() * 1.2).collect();
            let mut want = vec![0.0f32; batch * dim];
            mlp.forward_batch(&x, batch, &mut want);

            let masks_u32 = etf_sign_masks_u32(dim, num_bases);
            let masks_buf = upload_u32_vec(&masks_u32);
            let gs_buf = upload_f32_as_f16_buffer(&gate_scale);
            let gb_buf = upload_f32_as_f16_buffer(&gate_bias);
            let os_buf = upload_f32_as_f16_buffer(&out_scale);
            let gx = GpuTensor::upload_f32_as_f16(vec![batch, dim], &x);

            let got = etf_mlp_f16_gpu(
                &gx, &masks_buf, &gs_buf, &gb_buf, &os_buf, batch, dim, num_bases, top_k,
            )
            .download_to_f32();

            let cos = cosine_sim(&got, &want);
            let rerr = rel_l2_err(&got, &want);
            assert!(
                cos > 0.995,
                "etf_mlp_f16_gpu(d={dim}, bases={num_bases}, top_k={top_k}) mismatch: cos={cos:.6}, rel_err={rerr:.5}"
            );
        }
    }

    #[test]
    fn test_metal_ldr_fft_apply() {
        use klearu_accel::ldr::LdrOperator;

        let mut rng = TestRng::new(0x1D4F_F700_1024_ABCD);
        let alpha = 4usize;
        let batch = 8usize;
        for &n in &[64usize, 256, 512, 1024] {
            let scale = 1.0 / (n as f32).sqrt();
            let g: Vec<f32> = (0..alpha * n).map(|_| rng.next_f32() * scale).collect();
            let h: Vec<f32> = (0..alpha * n).map(|_| rng.next_f32() * scale).collect();
            let op = LdrOperator::new(n, alpha, g, h);

            let x: Vec<f32> = (0..batch * n).map(|_| rng.next_bf16_f32() * 1.2).collect();
            let mut want = vec![0.0f32; batch * n];
            op.forward_batch(&x, batch, &mut want);

            let (g_hat, h_hat, twist) = upload_ldr_operator_gpu(&op);
            let gx = GpuTensor::upload_f32_as_f16(vec![batch, n], &x);
            let got = ldr_apply_f16_gpu(&gx, &g_hat, &h_hat, &twist, batch, n, alpha)
                .download_to_f32();

            let cos = cosine_sim(&got, &want);
            let rerr = rel_l2_err(&got, &want);
            assert!(
                cos > 0.999 && rerr < 2e-2,
                "ldr_apply_f16_gpu(n={n}, alpha={alpha}) mismatch: cos={cos:.6}, rel_err={rerr:.5}"
            );
        }
    }

    #[test]
    fn test_metal_cayley_rotor_apply() {
        let mut rng = TestRng::new(0xCA71_E700_0256_0016);
        let (d, rank, batch) = (256usize, 16usize, 16usize);
        let k2 = 2 * rank;
        let scale = 0.5 / (d as f32).sqrt();
        let u: Vec<f32> = (0..d * rank).map(|_| rng.next_f32() * scale).collect();
        let v: Vec<f32> = (0..d * rank).map(|_| rng.next_f32() * scale).collect();

        // Build W = [U, V] [d, 2k] and M_inv = J (I + G J)^{-1} [2k, 2k] in f64
        let mut w = vec![0.0f32; d * k2];
        for i in 0..d {
            w[i * k2..i * k2 + rank].copy_from_slice(&u[i * rank..(i + 1) * rank]);
            w[i * k2 + rank..(i + 1) * k2].copy_from_slice(&v[i * rank..(i + 1) * rank]);
        }
        let mut g = vec![0.0f64; k2 * k2];
        for i in 0..d {
            for r in 0..k2 {
                let wr = w[i * k2 + r] as f64;
                for c in 0..k2 {
                    g[r * k2 + c] += wr * (w[i * k2 + c] as f64);
                }
            }
        }
        let stride = 2 * k2;
        let mut aug = vec![0.0f64; k2 * stride];
        for r in 0..k2 {
            for c in 0..rank {
                aug[r * stride + c] = if r == c { 1.0 } else { 0.0 } - g[r * k2 + c + rank];
                aug[r * stride + c + rank] = if r == c + rank { 1.0 } else { 0.0 } + g[r * k2 + c];
            }
            aug[r * stride + k2 + r] = 1.0;
        }
        for col in 0..k2 {
            let mut piv = col;
            let mut pval = aug[col * stride + col].abs();
            for r in (col + 1)..k2 {
                if aug[r * stride + col].abs() > pval {
                    pval = aug[r * stride + col].abs();
                    piv = r;
                }
            }
            if piv != col {
                for j in 0..stride {
                    aug.swap(col * stride + j, piv * stride + j);
                }
            }
            let inv_p = 1.0 / aug[col * stride + col];
            for j in col..stride {
                aug[col * stride + j] *= inv_p;
            }
            for r in 0..k2 {
                if r == col {
                    continue;
                }
                let f = aug[r * stride + col];
                for j in col..stride {
                    let val = aug[col * stride + j];
                    aug[r * stride + j] -= f * val;
                }
            }
        }
        let mut m_inv = vec![0.0f32; k2 * k2];
        for r in 0..rank {
            for c in 0..k2 {
                m_inv[r * k2 + c] = aug[(r + rank) * stride + k2 + c] as f32;
                m_inv[(r + rank) * k2 + c] = (-aug[r * stride + k2 + c]) as f32;
            }
        }

        let x: Vec<f32> = (0..batch * d).map(|_| rng.next_bf16_f32() * 1.5).collect();
        // Exact CPU Cayley transform: y = x - 2 W (M_inv (W^T x))
        let mut want = vec![0.0f32; batch * d];
        for b in 0..batch {
            let xb = &x[b * d..(b + 1) * d];
            let mut p = vec![0.0f64; k2];
            for i in 0..d {
                for c in 0..k2 {
                    p[c] += (xb[i] as f64) * (w[i * k2 + c] as f64);
                }
            }
            let mut t = vec![0.0f64; k2];
            for r in 0..k2 {
                for c in 0..k2 {
                    t[r] += (m_inv[r * k2 + c] as f64) * p[c];
                }
            }
            for i in 0..d {
                let mut delta = 0.0f64;
                for c in 0..k2 {
                    delta += (w[i * k2 + c] as f64) * t[c];
                }
                want[b * d + i] = ((xb[i] as f64) - 2.0 * delta) as f32;
            }
        }

        let gx = GpuTensor::upload_f32_as_f16(vec![batch, d], &x);
        let gw = GpuTensor::upload_f32_as_f16(vec![d, k2], &w);
        let gm = GpuTensor::upload_f32_as_f16(vec![k2, k2], &m_inv);
        let got = cayley_rotor_apply_f16_gpu(&gx, &gw, &gm, batch, d, k2).download_to_f32();

        let cos = cosine_sim(&got, &want);
        let rerr = rel_l2_err(&got, &want);
        assert!(
            cos > 0.999 && rerr < 2e-2,
            "cayley_rotor_apply_f16_gpu mismatch: cos={cos:.6}, rel_err={rerr:.5}"
        );
        // Verify SO(d) norm preservation ||y_b|| == ||x_b|| for every row
        for b in 0..batch {
            let nx: f64 = x[b * d..(b + 1) * d]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            let ny: f64 = got[b * d..(b + 1) * d]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            let norm_rel = (ny - nx).abs() / (nx + 1e-12);
            assert!(
                norm_rel < 2e-2,
                "Cayley orthogonality violation at row {b}: ||x||={nx:.4}, ||y||={ny:.4}, rel={norm_rel:.5}"
            );
        }
    }

    #[test]
    fn test_metal_symplectic_block_forward_and_inverse() {
        let mut rng = TestRng::new(0x5749_1EC7_0064_0128);
        let (batch, half_d, hidden) = (16usize, 64usize, 128usize);
        let dt = 0.25f32;
        let wscale = 0.6 / (half_d as f32).sqrt();
        let w_v: Vec<f32> = (0..hidden * half_d).map(|_| rng.next_bf16_f32() * wscale).collect();
        let b_v: Vec<f32> = (0..hidden).map(|_| rng.next_bf16_f32() * 0.2).collect();
        let w_t: Vec<f32> = (0..hidden * half_d).map(|_| rng.next_bf16_f32() * wscale).collect();
        let b_t: Vec<f32> = (0..hidden).map(|_| rng.next_bf16_f32() * 0.2).collect();
        let q0: Vec<f32> = (0..batch * half_d).map(|_| rng.next_bf16_f32() * 1.2).collect();
        let p0: Vec<f32> = (0..batch * half_d).map(|_| rng.next_bf16_f32() * 1.2).collect();

        let w_v_buf = upload_f32_as_f16_buffer(&w_v);
        let b_v_buf = upload_f32_as_f16_buffer(&b_v);
        let w_t_buf = upload_f32_as_f16_buffer(&w_t);
        let b_t_buf = upload_f32_as_f16_buffer(&b_t);

        let cpu_grad = |x: &[f32], w: &[f32], b: &[f32], act_kind: u32| -> Vec<f32> {
            let mut g = vec![0.0f32; batch * half_d];
            let mut act = vec![0.0f32; batch * hidden];
            for r in 0..batch {
                for h in 0..hidden {
                    let mut s = b[h] as f64;
                    for j in 0..half_d {
                        s += (x[r * half_d + j] as f64) * (w[h * half_d + j] as f64);
                    }
                    let v = s as f32;
                    act[r * hidden + h] = match act_kind {
                        0 => v.clamp(-15.0, 15.0).tanh(),
                        1 => v / (1.0 + (-v).exp()),
                        _ => 1.0 / (1.0 + (-v).exp()),
                    };
                }
                for j in 0..half_d {
                    let mut s = 0.0f64;
                    for h in 0..hidden {
                        s += (act[r * hidden + h] as f64) * (w[h * half_d + j] as f64);
                    }
                    g[r * half_d + j] = s as f32;
                }
            }
            g
        };

        for (act_kind, name) in [(0u32, "Tanh"), (1, "SiLU"), (2, "Sigmoid")] {
            let mut q_ref = q0.clone();
            let mut p_ref = p0.clone();
            let gv0 = cpu_grad(&q_ref, &w_v, &b_v, act_kind);
            for i in 0..p_ref.len() {
                p_ref[i] -= 0.5 * dt * gv0[i];
            }
            let gt = cpu_grad(&p_ref, &w_t, &b_t, act_kind);
            for i in 0..q_ref.len() {
                q_ref[i] += dt * gt[i];
            }
            let gv1 = cpu_grad(&q_ref, &w_v, &b_v, act_kind);
            for i in 0..p_ref.len() {
                p_ref[i] -= 0.5 * dt * gv1[i];
            }

            let mut gq = GpuTensor::upload_f32_as_f16(vec![batch, half_d], &q0);
            let mut gp = GpuTensor::upload_f32_as_f16(vec![batch, half_d], &p0);
            symplectic_block_forward_f16_gpu(
                &mut gq, &mut gp, &w_v_buf, &b_v_buf, &w_t_buf, &b_t_buf, batch, half_d, hidden,
                dt, act_kind,
            );
            let q_got = gq.download_to_f32();
            let p_got = gp.download_to_f32();

            let q_err = rel_l2_err(&q_got, &q_ref);
            let p_err = rel_l2_err(&p_got, &p_ref);
            assert!(
                q_err < 2e-2 && p_err < 2e-2,
                "symplectic forward ({name}) mismatch: q_err={q_err:.5}, p_err={p_err:.5}"
            );

            // Analytical inverse must recover (q0, p0) from GPU forward state
            symplectic_block_inverse_f16_gpu(
                &mut gq, &mut gp, &w_v_buf, &b_v_buf, &w_t_buf, &b_t_buf, batch, half_d, hidden,
                dt, act_kind,
            );
            let q_rec = gq.download_to_f32();
            let p_rec = gp.download_to_f32();
            let qr_err = rel_l2_err(&q_rec, &q0);
            let pr_err = rel_l2_err(&p_rec, &p0);
            assert!(
                qr_err < 2e-2 && pr_err < 2e-2,
                "symplectic inverse ({name}) reversibility mismatch: q_err={qr_err:.5}, p_err={pr_err:.5}"
            );
        }
    }

    #[test]
    fn test_metal_tropical_f32_i8_and_candidates() {
        use klearu_accel::tropical::{
            tropical_attention_candidates, tropical_matmul_nt_f32, tropical_matmul_nt_i8,
        };

        let mut rng = TestRng::new(0x7409_1CA1_2026_F320);

        // 1. FP32 tropical (max, +) matmul on non-tile-aligned and tile-aligned shapes
        for &(m, n, k) in &[(37usize, 53usize, 71usize), (64, 64, 128)] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 10.0).collect();
            let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 10.0).collect();
            let mut want = vec![0.0f32; m * n];
            tropical_matmul_nt_f32(&a, &b, m, n, k, &mut want);

            let ga = GpuTensor::from_buffer(upload_f32_buffer(&a), vec![m, k], GpuDtype::F32);
            let gb = GpuTensor::from_buffer(upload_f32_buffer(&b), vec![n, k], GpuDtype::F32);
            let got = tropical_matmul_nt_f32_gpu(&ga, &gb, m, n, k).download_to_f32();

            let max_err = got
                .iter()
                .zip(want.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "tropical_matmul_nt_f32_gpu({m}x{n}x{k}) max_err={max_err:.3e}"
            );
        }

        // 2. Multiplier-free INT8 tropical matmul: BIT-EXACT 0 error vs CPU NEON!
        for &(m, n, k) in &[(37usize, 53usize, 71usize), (64, 64, 128)] {
            let mut a: Vec<i8> = (0..m * k).map(|_| rng.next_i8()).collect();
            let mut b: Vec<i8> = (0..n * k).map(|_| rng.next_i8()).collect();
            a[0] = i8::MIN;
            b[0] = i8::MIN;
            let al = a.len() - 1;
            let bl = b.len() - 1;
            a[al] = i8::MAX;
            b[bl] = i8::MAX;

            let mut want = vec![0i16; m * n];
            tropical_matmul_nt_i8(&a, &b, m, n, k, &mut want);

            let a_bytes: Vec<u8> = a.iter().map(|&v| v as u8).collect();
            let b_bytes: Vec<u8> = b.iter().map(|&v| v as u8).collect();
            let ga = upload_raw_bytes(&a_bytes);
            let gb = upload_raw_bytes(&b_bytes);
            let out_buf = tropical_matmul_nt_i8_gpu(&ga, &gb, m, n, k);
            flush();
            let got: Vec<i16> = unsafe {
                std::slice::from_raw_parts(out_buf.contents() as *const i16, m * n).to_vec()
            };
            release_buffer(out_buf);
            assert_eq!(
                got, want,
                "tropical_matmul_nt_i8_gpu({m}x{n}x{k}) must be bit-exact with CPU NEON"
            );
        }

        // 3. Tropical attention candidates GPU vs CPU on bf16-quantized Q, K
        let (seq_q, seq_k, head_dim, top_k) = (16usize, 64usize, 64usize, 8usize);
        let q: Vec<f32> = (0..seq_q * head_dim)
            .map(|_| half::bf16::from_f32(rng.next_f32() * 0.8).to_f32())
            .collect();
        let mut k_mat: Vec<f32> = (0..seq_k * head_dim)
            .map(|_| half::bf16::from_f32(rng.next_f32() * 0.8).to_f32())
            .collect();
        // Plant distinct strong matches per query so ordering is unambiguous
        for i in 0..seq_q {
            let target = (i * 3 + 5) % seq_k;
            for d in 0..head_dim {
                k_mat[target * head_dim + d] =
                    half::bf16::from_f32(q[i * head_dim + d] * 4.0).to_f32();
            }
        }
        let want_cands =
            tropical_attention_candidates(&q, &k_mat, seq_q, seq_k, head_dim, top_k);
        let gq = GpuTensor::upload_f32_as_f16(vec![seq_q, head_dim], &q);
        let gk = GpuTensor::upload_f32_as_f16(vec![seq_k, head_dim], &k_mat);
        let got_cands =
            tropical_attention_candidates_gpu(&gq, &gk, seq_q, seq_k, head_dim, top_k);
        assert_eq!(got_cands.len(), want_cands.len());
        for i in 0..seq_q {
            assert_eq!(
                got_cands[i], want_cands[i],
                "tropical_attention_candidates_gpu mismatch at query {i}"
            );
        }
    }

    #[test]
    fn test_metal_amg_vcycle_denoise() {
        use crate::exotic_attn::{amg_vcycle_denoise, AmgGrid};

        let (c, h, w) = (4usize, 64usize, 64usize);
        let mut noisy = vec![0.0f32; c * h * w];
        let mut rng = TestRng::new(0xA460_0064_0064_3333);
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    let low = 1.5
                        * (std::f32::consts::PI * (y as f32 + 0.5) / (h as f32)).cos()
                        * (std::f32::consts::PI * (x as f32 + 0.5) / (w as f32)).cos();
                    let high = if (y + x) % 2 == 0 { 0.8 } else { -0.8 };
                    let jitter = rng.next_f32() * 0.2;
                    noisy[ch * h * w + y * w + x] =
                        half::bf16::from_f32(low + high + jitter).to_f32();
                }
            }
        }

        // Exact CPU reference matching metal_backend's linear (I - lambda*Delta) V-cycle
        fn cpu_jacobi(u: &[f32], rhs: &[f32], c: usize, h: usize, w: usize, lambda: f32) -> Vec<f32> {
            const OMEGA: f32 = 2.0 / 3.0;
            let mut out = vec![0.0f32; u.len()];
            let diag = 1.0 + 4.0 * lambda;
            for ch in 0..c {
                let plane = ch * h * w;
                for y in 0..h {
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(h - 1);
                    for x in 0..w {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(w - 1);
                        let idx = plane + y * w + x;
                        let neigh = u[plane + ym * w + x]
                            + u[plane + yp * w + x]
                            + u[plane + y * w + xm]
                            + u[plane + y * w + xp];
                        let u_jac = (rhs[idx] + lambda * neigh) / diag;
                        out[idx] = u[idx] + OMEGA * (u_jac - u[idx]);
                    }
                }
            }
            out
        }
        fn cpu_resid(u: &[f32], rhs: &[f32], c: usize, h: usize, w: usize, lambda: f32) -> Vec<f32> {
            let mut out = vec![0.0f32; u.len()];
            let diag = 1.0 + 4.0 * lambda;
            for ch in 0..c {
                let plane = ch * h * w;
                for y in 0..h {
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(h - 1);
                    for x in 0..w {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(w - 1);
                        let idx = plane + y * w + x;
                        let neigh = u[plane + ym * w + x]
                            + u[plane + yp * w + x]
                            + u[plane + y * w + xm]
                            + u[plane + y * w + xp];
                        out[idx] = rhs[idx] - (diag * u[idx] - lambda * neigh);
                    }
                }
            }
            out
        }
        fn cpu_vcycle_linear(
            u: &mut Vec<f32>,
            rhs: &[f32],
            c: usize,
            h: usize,
            w: usize,
            level: usize,
            lambda: f32,
            pre: usize,
            post: usize,
        ) {
            for _ in 0..pre {
                *u = cpu_jacobi(u, rhs, c, h, w, lambda);
            }
            if level > 1 && (h > 2 || w > 2) {
                let grid = AmgGrid::new(c, h, w);
                let r_f = cpu_resid(u, rhs, c, h, w, lambda);
                let r_c = grid.restrict_2d(&r_f);
                let mut e_c = vec![0.0f32; r_c.len()];
                cpu_vcycle_linear(
                    &mut e_c,
                    &r_c,
                    c,
                    grid.h_coarse,
                    grid.w_coarse,
                    level - 1,
                    lambda * 0.25,
                    pre,
                    post,
                );
                let e_f = grid.prolongate_2d(&e_c);
                for (dst, &corr) in u.iter_mut().zip(e_f.iter()) {
                    *dst += corr;
                }
            }
            for _ in 0..post {
                *u = cpu_jacobi(u, rhs, c, h, w, lambda);
            }
        }

        let mut u_cpu = noisy.clone();
        cpu_vcycle_linear(&mut u_cpu, &noisy, c, h, w, 3, 0.5, 2, 2);

        let gx = GpuTensor::upload_f32_as_f16(vec![c, h, w], &noisy);
        let got = amg_vcycle_denoise_f16_gpu(&gx, c, h, w, 3, 1.0, 2, 2).download_to_f32();
        let cos = cosine_sim(&got, &u_cpu);
        let rerr = rel_l2_err(&got, &u_cpu);
        assert!(
            cos > 0.999 && rerr < 1.5e-2,
            "amg_vcycle_denoise_f16_gpu vs CPU linear V-cycle: cos={cos:.6}, rel_err={rerr:.5}"
        );

        // Also check blend = 0.5 mode
        let got_blend = amg_vcycle_denoise_f16_gpu(&gx, c, h, w, 3, 0.5, 2, 2).download_to_f32();
        let want_blend: Vec<f32> = noisy
            .iter()
            .zip(u_cpu.iter())
            .map(|(&orig, &den)| 0.5 * orig + 0.5 * den)
            .collect();
        let cos_b = cosine_sim(&got_blend, &want_blend);
        assert!(cos_b > 0.999, "amg blend=0.5 cos={cos_b:.6}");

        // Verify high+low frequency noise energy is strongly reduced AND compare correlation
        // against exotic_attn::amg_vcycle_denoise with matched Laplacian smoother!
        let mut u_fas = noisy.clone();
        let lap_smooth = |ch: usize, hh: usize, ww: usize, u: &[f32]| -> Vec<f32> {
            let u_next = cpu_jacobi(u, u, ch, hh, ww, 0.5);
            u_next.iter().zip(u.iter()).map(|(&a, &b)| a - b).collect()
        };
        amg_vcycle_denoise(c, h, w, 3, &mut u_fas, &lap_smooth, &lap_smooth);
        let cos_fas = cosine_sim(&got, &u_fas);
        assert!(
            cos_fas > 0.995,
            "amg_vcycle_denoise_f16_gpu vs exotic_attn::amg_vcycle_denoise cos={cos_fas:.6}"
        );

        let energy = |v: &[f32]| -> f64 { v.iter().map(|&x| (x as f64) * (x as f64)).sum() };
        assert!(
            energy(&got) < energy(&noisy) * 0.75,
            "AMG V-cycle should attenuate high+low freq noise: before={:.2}, after={:.2}",
            energy(&noisy),
            energy(&got)
        );
    }

    #[test]
    fn test_metal_maxvol_aca_and_fmm_attention() {
        use crate::exotic_attn::{
            fmm_attention_forward, maxvol_aca_attention_forward, FmmConfig, FmmTreePlan,
            MaxVolAcaConfig,
        };

        let mut rng = TestRng::new(0xFA57_0F44_ACAA_2026);
        let (gh, gw) = (16usize, 16usize);
        let seq = gh * gw; // 256 tokens on 16x16 2D grid
        let (nh, nkv, d) = (4usize, 2usize, 64usize);
        let q_dim = nh * d;
        let kv_dim = nkv * d;

        // Build clustered / smooth 2D spatial attention features where low-rank & multipole structure holds.
        let mut q = vec![0.0f32; seq * q_dim];
        let mut k = vec![0.0f32; seq * kv_dim];
        let mut v = vec![0.0f32; seq * kv_dim];
        let mut basis_q = vec![0.0f32; 6 * q_dim];
        let mut basis_k = vec![0.0f32; 6 * kv_dim];
        let mut basis_v = vec![0.0f32; 6 * kv_dim];
        for x in basis_q.iter_mut() {
            *x = rng.next_f32() * 0.8;
        }
        for x in basis_k.iter_mut() {
            *x = rng.next_f32() * 0.8;
        }
        for x in basis_v.iter_mut() {
            *x = rng.next_f32() * 0.8;
        }

        for y in 0..gh {
            for x in 0..gw {
                let tok = y * gw + x;
                let fy = (y as f32) / (gh as f32);
                let fx = (x as f32) / (gw as f32);
                let weights = [
                    (std::f32::consts::PI * fx).cos(),
                    (std::f32::consts::PI * fy).cos(),
                    (std::f32::consts::PI * (fx + fy)).sin(),
                    (std::f32::consts::PI * (fx - fy)).cos(),
                    (2.0 * std::f32::consts::PI * fx).sin() * 0.5,
                    (2.0 * std::f32::consts::PI * fy).sin() * 0.5,
                ];
                for c in 0..q_dim {
                    let mut val = rng.next_f32() * 0.04;
                    for m in 0..6 {
                        val += weights[m] * basis_q[m * q_dim + c];
                    }
                    q[tok * q_dim + c] = half::bf16::from_f32(val).to_f32();
                }
                for c in 0..kv_dim {
                    let mut vk = rng.next_f32() * 0.04;
                    let mut vv = rng.next_f32() * 0.04;
                    for m in 0..6 {
                        vk += weights[m] * basis_k[m * kv_dim + c];
                        vv += weights[m] * basis_v[m * kv_dim + c];
                    }
                    k[tok * kv_dim + c] = half::bf16::from_f32(vk).to_f32();
                    v[tok * kv_dim + c] = half::bf16::from_f32(vv).to_f32();
                }
            }
        }

        // Exact dense reference
        let scale = 1.0f32 / (d as f32).sqrt();
        let gqa = nh / nkv;
        let mut dense_ref = vec![0.0f32; seq * q_dim];
        for hi in 0..nh {
            let kvh = hi / gqa;
            for i in 0..seq {
                let mut scores = vec![0.0f32; seq];
                let mut mmax = f32::NEG_INFINITY;
                for j in 0..seq {
                    let mut dot = 0.0f64;
                    for di in 0..d {
                        dot += (q[i * q_dim + hi * d + di] as f64)
                            * (k[j * kv_dim + kvh * d + di] as f64);
                    }
                    let s = (dot as f32) * scale;
                    scores[j] = s;
                    mmax = mmax.max(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    let e = ((*s - mmax) as f64).exp();
                    *s = e as f32;
                    sum += e;
                }
                let inv = (1.0 / sum) as f32;
                for di in 0..d {
                    let mut acc = 0.0f64;
                    for j in 0..seq {
                        acc += (scores[j] * inv) as f64 * (v[j * kv_dim + kvh * d + di] as f64);
                    }
                    dense_ref[i * q_dim + hi * d + di] = acc as f32;
                }
            }
        }

        let gq = GpuTensor::upload_f32_as_f16(vec![seq, q_dim], &q);
        let gk = GpuTensor::upload_f32_as_f16(vec![seq, kv_dim], &k);
        let gv = GpuTensor::upload_f32_as_f16(vec![seq, kv_dim], &v);

        // 1. MaxVol / ACA GPU vs CPU and vs Dense reference
        let aca_cfg = MaxVolAcaConfig::new(24, 32);
        let mut aca_cpu = vec![0.0f32; seq * q_dim];
        maxvol_aca_attention_forward(&q, &k, &v, seq, nh, nkv, d, &aca_cfg, &mut aca_cpu);
        let aca_gpu = maxvol_aca_attention_f16_gpu(&gq, &gk, &gv, seq, nh, nkv, d, &aca_cfg)
            .download_to_f32();
        let aca_cos_dense = cosine_sim(&aca_gpu, &dense_ref);
        let aca_cos_cpu = cosine_sim(&aca_gpu, &aca_cpu);
        assert!(
            aca_cos_dense > 0.99 && aca_cos_cpu > 0.995,
            "maxvol_aca_attention_f16_gpu mismatch: cos_dense={aca_cos_dense:.6}, cos_cpu={aca_cos_cpu:.6}"
        );

        // 2. Multi-level 2D FMM GPU vs CPU and vs Dense reference
        let plan = FmmTreePlan::build(FmmConfig::image_2d(gh, gw, 4, 4));
        let mut fmm_cpu = vec![0.0f32; seq * q_dim];
        fmm_attention_forward(&q, &k, &v, nh, nkv, d, &plan, &mut fmm_cpu);
        let fmm_gpu = fmm_attention_f16_gpu(&gq, &gk, &gv, nh, nkv, d, &plan).download_to_f32();
        let fmm_cos_dense = cosine_sim(&fmm_gpu, &dense_ref);
        let fmm_cos_cpu = cosine_sim(&fmm_gpu, &fmm_cpu);
        assert!(
            fmm_cos_dense > 0.99 && fmm_cos_cpu > 0.999,
            "fmm_attention_f16_gpu mismatch: cos_dense={fmm_cos_dense:.6}, cos_cpu={fmm_cos_cpu:.6}"
        );
    }
}
