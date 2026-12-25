// ============================================================================
// Klearu Apple Metal Shading Language Compute Kernels (`klearu_kernels.metal`)
//   - Unified Apple Silicon / macOS Metal backend for `klearu_accel::gpu::ComputeDevice`
//   - Exact numerical parity with CUDA & AMD ROCm HIP across:
//       * Core LLM & Transformer NN kernels (RMSNorm, LayerNorm, SiLU, GELU,
//         SwiGLU, SigmoidGate, 1D NeoX RoPE, GQA FlashAttention, Permute LH/HL,
//         Embedding lookup, KV cache append, elementwise ops, bias, bf16<->f32)
//       * Native BF16 GEMV/GEMM (`sgemm_bf16_nt`, `sgemm_bf16_nn`), block FWHT,
//         Zero-LUT Leech Lambda_24 (`gemv_leech_bf16`, `sgemm_leech_bf16`),
//         and Tropical (max, +) matmul
//       * All 14 DeepSeek-V4.1-Flash kernels (FP8 E4M3FN [block_r, block_c]
//         UE8M0/F32 GEMV/GEMM, OCP MXFP4 E2M1 block-32 UE8M0 GEMV/GEMM,
//         clamped SwiGLU, split+clamped SwiGLU, mHC Sinkhorn-Knopp read &
//         Birkhoff write-back, mHC scale/bias & stream ops, trailing 1D RoPE,
//         CSA2 sparse / sliding-window attention, 1-launch MoE row gather &
//         weighted scatter-add)
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Exact 256-entry OCP FP8 E4M3FN -> IEEE-754 FP32 lookup table (1 KiB constant cache).
constant float KLEARU_E4M3_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, NAN
};

// Exact 16-entry OCP MXFP4 E2M1 * 2.0 lookup table (64 bytes constant register cache).
constant float KLEARU_E2M1_X2_LUT[16] = {
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

// Optimal 4-level symmetric 2-bit Q2_UE8M0 lookup table matching MXFP4 block-32 UE8M0 scales
// (verified cos=0.9302 on real DeepSeek-V4.1 MXFP4 expert weights at 2.25 bpw = 1.89x smaller!).
constant float KLEARU_Q2_LUT[4] = {
    -3.5f, -1.0f, 1.0f, 3.5f
};

// 16-entry nibble (2 x 2-bit) -> float2 Q2_UE8M0 LUT (128 bytes, zero half->float cast overhead).
constant float2 KLEARU_Q2_NIB_F2[16] = {
    float2(-3.5f, -3.5f), float2(-1.0f, -3.5f), float2( 1.0f, -3.5f), float2( 3.5f, -3.5f),
    float2(-3.5f, -1.0f), float2(-1.0f, -1.0f), float2( 1.0f, -1.0f), float2( 3.5f, -1.0f),
    float2(-3.5f,  1.0f), float2(-1.0f,  1.0f), float2( 1.0f,  1.0f), float2( 3.5f,  1.0f),
    float2(-3.5f,  3.5f), float2(-1.0f,  3.5f), float2( 1.0f,  3.5f), float2( 3.5f,  3.5f)
};

// ----------------------------------------------------------------------------
// Bit-Exact IEEE-754 BF16, FP8 E4M3FN, UE8M0, MXFP4 E2M1, and Leech Helpers
// ----------------------------------------------------------------------------

inline float klearu_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

// Fast-math-safe IEEE-754 sigmoid and GELU helpers.
// Apple Metal compiles MSL with fast-math enabled by default, where `tanh(t)`
// overflows `exp(2*t)` into `Inf / Inf = NaN` for `t > ~44` (`v >= 10.5` in GELU)
// and `exp(-v)` overflows for large negative `v`. Guarding both keeps BF16
// transformer activations exact and NaN-free across the full FP32 range.
inline float klearu_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float e = (x > 80.0f) ? 0.0f : exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = (x < -80.0f) ? 0.0f : exp(x);
        return e / (1.0f + e);
    }
}

inline float klearu_gelu_f32(float v) {
    if (v >= 10.0f) return v;
    if (v <= -10.0f) return 0.0f;
    float t = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
    return 0.5f * v * (1.0f + tanh(t));
}

inline float4 klearu_bf16x4_to_f32x4(ushort4 v) {
    return float4(
        as_type<float>(uint(v.x) << 16u),
        as_type<float>(uint(v.y) << 16u),
        as_type<float>(uint(v.z) << 16u),
        as_type<float>(uint(v.w) << 16u)
    );
}

inline float4 klearu_q2_byte_to_f32x4(uint b) {
    float2 lo = KLEARU_Q2_NIB_F2[b & 0xFu];
    float2 hi = KLEARU_Q2_NIB_F2[(b >> 4u) & 0xFu];
    return float4(lo.x, lo.y, hi.x, hi.y);
}

inline float4 klearu_e2m1_x2_u16_to_f32x4(uint w16) {
    return float4(
        KLEARU_E2M1_X2_LUT[w16 & 0xFu],
        KLEARU_E2M1_X2_LUT[(w16 >> 4u) & 0xFu],
        KLEARU_E2M1_X2_LUT[(w16 >> 8u) & 0xFu],
        KLEARU_E2M1_X2_LUT[(w16 >> 12u) & 0xFu]
    );
}

inline ushort klearu_f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16u) | 0x0040u);
    }
    uint lsb = (u >> 16u) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16u);
}

// Constant-LUT bit-exact OCP FP8 E4M3FN -> IEEE-754 FP32 (identical on all 256 codes).
inline float klearu_e4m3_to_f32(uchar b) {
    return KLEARU_E4M3_LUT[b];
}

inline float klearu_ue8m0_to_f32(uchar e) {
    uint bits = select(uint(e) << 23u, select(0x00400000u, 0x7FC00000u, e == 255u), (e == 0u) | (e == 255u));
    return as_type<float>(bits);
}

// Constant-LUT OCP MXFP4 (E2M1) -> exact 2.0 * E2M1 in 1 constant lookup.
// Multiply each 32-element block's UE8M0 scale by 0.5f once per block.
inline float klearu_e2m1_x2_to_f32(uint nib) {
    return KLEARU_E2M1_X2_LUT[nib & 0x0Fu];
}

inline float klearu_e2m1_to_f32(uint nib) {
    return klearu_e2m1_x2_to_f32(nib) * 0.5f;
}

inline float klearu_read_fp8_scale(const device uchar* scales, ulong idx, uint scale_is_ue8m0) {
    if (scale_is_ue8m0 != 0u) {
        return klearu_ue8m0_to_f32(scales[idx]);
    }
    const device float* fs = reinterpret_cast<const device float*>(scales);
    return fs[idx];
}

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
    float res = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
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
    float res = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// ----------------------------------------------------------------------------
// Zero-LUT Golay G_24 & Leech Lambda_24 Unpackers
// ----------------------------------------------------------------------------
constant uint GOLAY_G_ROWS[12] = {
    0x00DC5001u, 0x00B8B002u, 0x00F16004u, 0x00E2D008u,
    0x00C5B010u, 0x008B7020u, 0x0096E040u, 0x00ADC080u,
    0x00DB8100u, 0x00B71200u, 0x00EE2400u, 0x007FF800u
};

inline uint leech_golay_encode(uint msg12) {
    uint cw = 0u;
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
            ? (lo64 & 0xFFFFFFFFFULL)
            : ((lo64 >> 36u) | (ulong(pair_ptr[8]) << 28u));
    } else {
        const device uchar* pair_ptr = grp_codes + (blk >> 1u) * 15u;
        return ((blk & 1u) == 0u)
            ? (leech_read_u64_le(pair_ptr) & 0x0FFFFFFFFFFFFFFFULL)
            : (leech_read_u64_le(pair_ptr + 7u) >> 4u);
    }
}

inline float leech_dot_block24(const device ushort* a_blk, ulong word, uint is_2_5, uint valid_len) {
    uint msg12 = uint(word & 0xFFFu);
    uint cw24  = leech_golay_encode(msg12);
    uint h_lo  = uint((word >> 12u) & 0x7FFFFFu);
    uint coset = uint((word >> 35u) & 1u);
    uint h23   = (popcount(h_lo) ^ coset) & 1u;
    uint h24   = h_lo | (h23 << 23u);
    uint k24   = (is_2_5 != 0u) ? uint((word >> 36u) & 0xFFFFFFu) : 0u;
    float off  = (is_2_5 != 0u) ? (-8.0f + float(coset)) : (-4.0f + float(coset));
    float acc  = 0.0f;
    for (uint i = 0u; i < valid_len; ++i) {
        uint bits3 = (((cw24 >> i) & 1u) << 1u)
                   | (((h24  >> i) & 1u) << 2u)
                   | (((k24  >> i) & 1u) << 3u);
        float w = off + float(bits3);
        acc = fma(klearu_bf16_to_f32(a_blk[i]), w, acc);
    }
    return acc;
}

// ============================================================================
// Parameter Structs
// ============================================================================
struct GemmParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
    uint add_c;
};

struct Fp8GemmParams {
    uint m;
    uint n;
    uint k;
    uint block_r;
    uint block_c;
    uint scale_is_ue8m0;
    uint add_c;
};

struct MxFp4GemmParams {
    uint m;
    uint n;
    uint k;
    uint add_c;
    float out_scale;
};

struct MxFp4GateUpParams {
    uint m;
    uint n;
    uint k;
    float limit;
};

struct LeechGemmParams {
    uint m;
    uint n;
    uint k;
    uint is_2_5;
    uint has_bias;
    uint add_c;
};

struct NormParams {
    uint rows;
    uint dim;
    float eps;
    uint flags;
};

struct ElemParams {
    uint total;
    float scalar;
};

struct Rope1dParams {
    uint seq;
    uint n_heads;
    uint head_dim;
    uint pos_offset;
    uint interleaved;
};

struct FlashAttnParams {
    uint l_q;
    uint l_kv;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint mask_mode;
    uint causal_offset;
    float scale;
};

struct PermuteParams {
    uint seq;
    uint num_heads;
    uint head_dim;
};

struct KvAppendParams {
    uint n_kv_heads;
    uint src_len;
    uint cache_max_seq;
    uint cache_offset;
    uint head_dim;
};

struct MhcParams {
    uint seq;
    uint hc_mult;
    uint dim;
    uint sinkhorn_iters;
    float eps;
    uint has_pre_in;
    uint has_pre_out;
};

struct Csa2Params {
    uint l_q;
    uint l_kv;
    uint l_compress;
    uint num_heads;
    uint head_dim;
    uint v_dim;
    uint causal_offset;
    uint window_size;
    uint topk_len;
    uint has_compress;
    uint has_sparse;
    uint has_attn_sink;
    float scale;
};

struct SliceParams {
    uint rows;
    uint src_cols;
    uint dst_cols;
    uint col_off;
};

struct MhcScaleBiasParams {
    uint seq;
    uint hc_mult;
    uint scale_mode;
    uint base_len;
    uint has_raw;
    uint has_scale;
    uint has_base;
};

struct MhcStreamOpParams {
    uint seq;
    uint hc_mult;
    uint dim;
    uint mode;
    float scale;
    uint has_weights;
};

struct RopeTailParams {
    uint seq;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    uint flags;
    uint pos_step;
};

struct SwigluSplitParams {
    uint rows;
    uint inter;
    float limit;
};

struct MoeRowOpParams {
    uint count;
    uint dim;
};

struct Fp8GroupedGemmParams {
    uint m;
    uint o_groups;
    uint g_out;
    uint g_in;
    uint block_r;
    uint block_c;
    uint scale_is_ue8m0;
    uint add_c;
};

struct Csa2KvAppendParams {
    uint seq;
    uint src_dim;
    uint dst_dim;
    uint dst_offset;
};

struct EngramGateParams {
    uint seq;
    uint hc_mult;
    uint dim;
    float clamp_val;
    float eps;
    float inv_sqrt_d;
};

// ============================================================================
// Core BF16 GEMV / GEMM & Exotic Kernels
// ============================================================================

// Fast vectorized spill-free simdgroup-parallel BF16 NT GEMV (m == 1): 8 simdgroups/threadgroup.
// Uses coalesced 8-byte `ushort4` 2x-unrolled loads with dual accumulators (310+ GB/s on M1 Max).
kernel void gemv_bf16_nt(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* c [[buffer(2)]],
    const device ushort* bias [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint row_m = tgid.y;
    if (row_m >= p.m || row_n >= p.n) return;

    const device ushort* a_row = a + ulong(row_m) * ulong(p.k);
    const device ushort* b_row = b + ulong(row_n) * ulong(p.k);

    float acc = 0.0f;
    if ((p.k & 3u) == 0u) {
        uint k4 = p.k >> 2u;
        const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_row);
        const device ushort4* b4 = reinterpret_cast<const device ushort4*>(b_row);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint v = lane;
        for (; v + 32u < k4; v += 64u) {
            ushort4 av0 = a4[v];
            ushort4 bv0 = b4[v];
            ushort4 av1 = a4[v + 32u];
            ushort4 bv1 = b4[v + 32u];
            acc0 = fma(klearu_bf16_to_f32(av0.x), klearu_bf16_to_f32(bv0.x), acc0);
            acc1 = fma(klearu_bf16_to_f32(av1.x), klearu_bf16_to_f32(bv1.x), acc1);
            acc0 = fma(klearu_bf16_to_f32(av0.y), klearu_bf16_to_f32(bv0.y), acc0);
            acc1 = fma(klearu_bf16_to_f32(av1.y), klearu_bf16_to_f32(bv1.y), acc1);
            acc0 = fma(klearu_bf16_to_f32(av0.z), klearu_bf16_to_f32(bv0.z), acc0);
            acc1 = fma(klearu_bf16_to_f32(av1.z), klearu_bf16_to_f32(bv1.z), acc1);
            acc0 = fma(klearu_bf16_to_f32(av0.w), klearu_bf16_to_f32(bv0.w), acc0);
            acc1 = fma(klearu_bf16_to_f32(av1.w), klearu_bf16_to_f32(bv1.w), acc1);
        }
        for (; v < k4; v += 32u) {
            ushort4 av = a4[v];
            ushort4 bv = b4[v];
            acc0 = fma(klearu_bf16_to_f32(av.x), klearu_bf16_to_f32(bv.x), acc0);
            acc1 = fma(klearu_bf16_to_f32(av.y), klearu_bf16_to_f32(bv.y), acc1);
            acc0 = fma(klearu_bf16_to_f32(av.z), klearu_bf16_to_f32(bv.z), acc0);
            acc1 = fma(klearu_bf16_to_f32(av.w), klearu_bf16_to_f32(bv.w), acc1);
        }
        acc = acc0 + acc1;
    } else {
        for (uint col = lane; col < p.k; col += 32u) {
            acc = fma(klearu_bf16_to_f32(a_row[col]), klearu_bf16_to_f32(b_row[col]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias != 0u) acc += klearu_bf16_to_f32(bias[row_n]);
        ulong idx = ulong(row_m) * ulong(p.n) + ulong(row_n);
        if (p.add_c != 0u) acc += klearu_bf16_to_f32(c[idx]);
        c[idx] = klearu_f32_to_bf16(acc);
    }
}

// Coalesced 8x64x32 Apple Silicon `simdgroup_float8x8` BF16 NT GEMM for speculative verify (2 <= m <= 8).
// Grid: (ceil(n/64), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups, each computing 8x16).
kernel void sgemm_bf16_nt_m8(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* c [[buffer(2)]],
    const device ushort* bias [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[8][32];
    threadgroup float Bs[64][32];

    uint sg = tid >> 5u;
    uint sg_c = sg * 16u;
    uint gn_base = tgid.x * 64u;

    uint a_r = tid >> 4u;            // 0..7 (8 rows)
    uint a_c = (tid & 15u) << 1u;    // 0, 2, ..., 30 (2 elements/thread)
    uint b_r0 = tid >> 2u;           // 0..31 (first 32 rows)
    uint b_r1 = b_r0 + 32u;          // 32..63 (second 32 rows)
    uint b_c = (tid & 3u) << 3u;     // 0, 8, 16, 24 (8 elements/thread -> coalesced!)

    const device ushort* a_lrow = (a_r < p.m) ? (a + ulong(a_r) * ulong(p.k)) : nullptr;
    const device ushort* b_lrow0 = (gn_base + b_r0 < p.n) ? (b + ulong(gn_base + b_r0) * ulong(p.k)) : nullptr;
    const device ushort* b_lrow1 = (gn_base + b_r1 < p.n) ? (b + ulong(gn_base + b_r1) * ulong(p.k)) : nullptr;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool aligned_k8 = ((p.k & 7u) == 0u);

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        uint ka = k0 + a_c;
        As[a_r][a_c]      = (a_lrow != nullptr && ka < p.k)      ? klearu_bf16_to_f32(a_lrow[ka])      : 0.0f;
        As[a_r][a_c + 1u] = (a_lrow != nullptr && ka + 1u < p.k) ? klearu_bf16_to_f32(a_lrow[ka + 1u]) : 0.0f;

        uint kb = k0 + b_c;
        if (aligned_k8 && kb + 8u <= p.k) {
            if (b_lrow0 != nullptr) {
                const device ushort4* p4 = reinterpret_cast<const device ushort4*>(b_lrow0 + kb);
                ushort4 v0 = p4[0]; ushort4 v1 = p4[1];
                Bs[b_r0][b_c + 0u] = klearu_bf16_to_f32(v0.x); Bs[b_r0][b_c + 1u] = klearu_bf16_to_f32(v0.y);
                Bs[b_r0][b_c + 2u] = klearu_bf16_to_f32(v0.z); Bs[b_r0][b_c + 3u] = klearu_bf16_to_f32(v0.w);
                Bs[b_r0][b_c + 4u] = klearu_bf16_to_f32(v1.x); Bs[b_r0][b_c + 5u] = klearu_bf16_to_f32(v1.y);
                Bs[b_r0][b_c + 6u] = klearu_bf16_to_f32(v1.z); Bs[b_r0][b_c + 7u] = klearu_bf16_to_f32(v1.w);
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[b_r0][b_c + j] = 0.0f;
            }
            if (b_lrow1 != nullptr) {
                const device ushort4* p4 = reinterpret_cast<const device ushort4*>(b_lrow1 + kb);
                ushort4 v0 = p4[0]; ushort4 v1 = p4[1];
                Bs[b_r1][b_c + 0u] = klearu_bf16_to_f32(v0.x); Bs[b_r1][b_c + 1u] = klearu_bf16_to_f32(v0.y);
                Bs[b_r1][b_c + 2u] = klearu_bf16_to_f32(v0.z); Bs[b_r1][b_c + 3u] = klearu_bf16_to_f32(v0.w);
                Bs[b_r1][b_c + 4u] = klearu_bf16_to_f32(v1.x); Bs[b_r1][b_c + 5u] = klearu_bf16_to_f32(v1.y);
                Bs[b_r1][b_c + 6u] = klearu_bf16_to_f32(v1.z); Bs[b_r1][b_c + 7u] = klearu_bf16_to_f32(v1.w);
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[b_r1][b_c + j] = 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kb + j;
                Bs[b_r0][b_c + j] = (b_lrow0 != nullptr && col < p.k) ? klearu_bf16_to_f32(b_lrow0[col]) : 0.0f;
                Bs[b_r1][b_c + j] = (b_lrow1 != nullptr && col < p.k) ? klearu_bf16_to_f32(b_lrow1[col]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, &As[0][kk], 32, ulong2(0, 0), false);
            simdgroup_load(mb0, &Bs[sg_c][kk], 32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[sg_c + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
            simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse Bs[0..8][0..64] as flat [8, 64] staging buffer (fits cleanly in 64*32 floats!).
    threadgroup float* Cs = &Bs[0][0];
    simdgroup_store(mc0, Cs + sg_c, 64, ulong2(0, 0), false);
    simdgroup_store(mc1, Cs + sg_c + 8u, 64, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 8 * 64 = 512 outputs (4 per thread).
    uint out_r = tid >> 4u;          // 0..7
    uint out_c = (tid & 15u) << 2u;  // 0, 4, ..., 60
    if (out_r < p.m) {
        ulong c_row = ulong(out_r) * ulong(p.n);
        for (uint j = 0u; j < 4u; ++j) {
            uint gn = gn_base + out_c + j;
            if (gn < p.n) {
                float val = Cs[out_r * 64u + out_c + j];
                if (p.has_bias != 0u) val += klearu_bf16_to_f32(bias[gn]);
                ulong idx = c_row + ulong(gn);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(c[idx]);
                c[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}

// Coalesced 32x32x32 Apple Silicon `simdgroup_float8x8` BF16 NT SGEMM: C[m, n] = A[m, k] @ B[n, k]^T
// Grid: (ceil(n/32), ceil(m/32), 1), Threadgroup: (128, 1, 1) (4 simdgroups, 100% coalesced along K).
kernel void sgemm_bf16_nt(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* c [[buffer(2)]],
    const device ushort* bias [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs[32][32];

    uint sg = tid >> 5u;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    uint r_load = tid >> 2u;         // 0..31 (row within 32-row tile)
    uint c_load = (tid & 3u) << 3u;  // 0, 8, 16, 24 (8 consecutive cols per thread -> coalesced!)
    uint gm_base = tgid.y * 32u;
    uint gn_base = tgid.x * 32u;
    uint gm_l = gm_base + r_load;
    uint gn_l = gn_base + r_load;
    const device ushort* a_lrow = (gm_l < p.m) ? (a + ulong(gm_l) * ulong(p.k)) : nullptr;
    const device ushort* b_lrow = (gn_l < p.n) ? (b + ulong(gn_l) * ulong(p.k)) : nullptr;

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool aligned_k8 = ((p.k & 7u) == 0u);
    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        uint kc = k0 + c_load;
        if (aligned_k8 && kc + 8u <= p.k) {
            if (a_lrow != nullptr) {
                const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_lrow + kc);
                ushort4 v0 = a4[0]; ushort4 v1 = a4[1];
                As[r_load][c_load + 0u] = klearu_bf16_to_f32(v0.x);
                As[r_load][c_load + 1u] = klearu_bf16_to_f32(v0.y);
                As[r_load][c_load + 2u] = klearu_bf16_to_f32(v0.z);
                As[r_load][c_load + 3u] = klearu_bf16_to_f32(v0.w);
                As[r_load][c_load + 4u] = klearu_bf16_to_f32(v1.x);
                As[r_load][c_load + 5u] = klearu_bf16_to_f32(v1.y);
                As[r_load][c_load + 6u] = klearu_bf16_to_f32(v1.z);
                As[r_load][c_load + 7u] = klearu_bf16_to_f32(v1.w);
            } else {
                for (uint j = 0u; j < 8u; ++j) As[r_load][c_load + j] = 0.0f;
            }
            if (b_lrow != nullptr) {
                const device ushort4* b4 = reinterpret_cast<const device ushort4*>(b_lrow + kc);
                ushort4 v0 = b4[0]; ushort4 v1 = b4[1];
                Bs[r_load][c_load + 0u] = klearu_bf16_to_f32(v0.x);
                Bs[r_load][c_load + 1u] = klearu_bf16_to_f32(v0.y);
                Bs[r_load][c_load + 2u] = klearu_bf16_to_f32(v0.z);
                Bs[r_load][c_load + 3u] = klearu_bf16_to_f32(v0.w);
                Bs[r_load][c_load + 4u] = klearu_bf16_to_f32(v1.x);
                Bs[r_load][c_load + 5u] = klearu_bf16_to_f32(v1.y);
                Bs[r_load][c_load + 6u] = klearu_bf16_to_f32(v1.z);
                Bs[r_load][c_load + 7u] = klearu_bf16_to_f32(v1.w);
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[r_load][c_load + j] = 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kc + j;
                As[r_load][c_load + j] = (a_lrow != nullptr && col < p.k)
                    ? klearu_bf16_to_f32(a_lrow[col]) : 0.0f;
                Bs[r_load][c_load + j] = (b_lrow != nullptr && col < p.k)
                    ? klearu_bf16_to_f32(b_lrow[col]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_r][kk], 32, ulong2(0, 0), false);
            simdgroup_load(ma1, &As[sg_r + 8u][kk], 32, ulong2(0, 0), false);
            simdgroup_load(mb0, &Bs[sg_c][kk], 32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[sg_c + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As as staging buffer for coalesced BF16 output store.
    simdgroup_store(mc00, &As[sg_r][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc01, &As[sg_r][sg_c + 8u], 32, ulong2(0, 0), false);
    simdgroup_store(mc10, &As[sg_r + 8u][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc11, &As[sg_r + 8u][sg_c + 8u], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm_l < p.m) {
        ulong c_row_off = ulong(gm_l) * ulong(p.n);
        for (uint j = 0u; j < 8u; ++j) {
            uint gn = gn_base + c_load + j;
            if (gn < p.n) {
                float val = As[r_load][c_load + j];
                if (p.has_bias != 0u) val += klearu_bf16_to_f32(bias[gn]);
                ulong idx = c_row_off + ulong(gn);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(c[idx]);
                c[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}

// Tiled 16x16 BF16 NN SGEMM: C[m, n] = A[m, k] @ B[k, n] [+ bias[n]]
kernel void sgemm_bf16_nn(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* c [[buffer(2)]],
    const device ushort* bias [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float As[16][16];
    threadgroup float Bs[16][16];
    uint col_n = gid.x;
    uint row_m = gid.y;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) >> 4u;
    for (uint t = 0u; t < tiles; ++t) {
        uint k_a = t * 16u + tid.x;
        uint k_b = t * 16u + tid.y;
        uint gm_a = tgid.y * 16u + tid.y;
        uint gn_b = tgid.x * 16u + tid.x;
        As[tid.y][tid.x] = (gm_a < p.m && k_a < p.k)
            ? klearu_bf16_to_f32(a[ulong(gm_a) * ulong(p.k) + k_a])
            : 0.0f;
        Bs[tid.y][tid.x] = (k_b < p.k && gn_b < p.n)
            ? klearu_bf16_to_f32(b[ulong(k_b) * ulong(p.n) + gn_b])
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc += As[tid.y][i] * Bs[i][tid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row_m < p.m && col_n < p.n) {
        if (p.has_bias != 0u) acc += klearu_bf16_to_f32(bias[col_n]);
        ulong idx = ulong(row_m) * ulong(p.n) + ulong(col_n);
        if (p.add_c != 0u) acc += klearu_bf16_to_f32(c[idx]);
        c[idx] = klearu_f32_to_bf16(acc);
    }
}

// Block FWHT along last dim (block_size power of 2 in 2..=512)
kernel void fwht_block_bf16(
    const device ushort* inp [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint3& dims [[buffer(2)]], // (m, k, block_size)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint blk = tgid.x;
    uint m = dims.x;
    uint k = dims.y;
    uint bs = dims.z;
    if (row >= m || blk * bs >= k || tid >= bs) return;

    threadgroup float buf[512];
    ulong base = ulong(row) * ulong(k) + ulong(blk * bs);
    buf[tid] = klearu_bf16_to_f32(inp[base + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < bs; step <<= 1u) {
        uint partner = tid ^ step;
        float a = buf[tid];
        float b = buf[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = ((tid & step) == 0u) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sqrt = rsqrt(float(bs));
    out[base + tid] = klearu_f32_to_bf16(buf[tid] * inv_sqrt);
}

// Simdgroup-parallel Zero-LUT Leech Lambda_24 GEMV (m <= 4): 8 simdgroups/threadgroup,
// 32 lanes collaboratively process 24-dim lattice blocks along K with 100% occupancy.
kernel void gemv_leech_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* b_codes [[buffer(1)]],
    const device ushort* b_scales [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    const device ushort* bias [[buffer(4)]],
    constant LeechGemmParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint row_m = tgid.y;
    if (row_m >= p.m || row_n >= p.n) return;

    uint gpr = (p.k + 95u) / 96u;
    uint bpg = (p.is_2_5 == 0u) ? 18u : 30u;
    uint total_blks = (p.k + 23u) / 24u;
    const device ushort* a_row = a + ulong(row_m) * ulong(p.k);
    const device uchar* c_row  = b_codes + ulong(row_n) * ulong(gpr * bpg);
    const device ushort* s_row = b_scales + ulong(row_n) * ulong(gpr);

    float acc = 0.0f;
    for (uint bidx = lane; bidx < total_blks; bidx += 32u) {
        uint g = bidx >> 2u;
        float scale = klearu_bf16_to_f32(s_row[g]);
        if (scale == 0.0f) continue;
        uint blk = bidx & 3u;
        uint col = bidx * 24u;
        uint valid_len = min(24u, p.k - col);
        ulong word = leech_unpack_block_word(c_row + ulong(g * bpg), blk, p.is_2_5);
        acc = fma(leech_dot_block24(a_row + col, word, p.is_2_5, valid_len), scale, acc);
    }
    acc = simd_sum(acc);

    if (lane == 0u) {
        if (p.has_bias != 0u) acc += klearu_bf16_to_f32(bias[row_n]);
        ulong idx = ulong(row_m) * ulong(p.n) + ulong(row_n);
        if (p.add_c != 0u) acc += klearu_bf16_to_f32(out[idx]);
        out[idx] = klearu_f32_to_bf16(acc);
    }
}

// Batched Zero-LUT Leech Lambda_24 SGEMM (m > 4)
kernel void sgemm_leech_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* b_codes [[buffer(1)]],
    const device ushort* b_scales [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    const device ushort* bias [[buffer(4)]],
    constant LeechGemmParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row_n = gid.x;
    uint row_m = gid.y;
    if (row_m >= p.m || row_n >= p.n) return;

    uint gpr = (p.k + 95u) / 96u;
    uint bpg = (p.is_2_5 == 0u) ? 18u : 30u;
    const device ushort* a_row = a + ulong(row_m) * ulong(p.k);
    const device uchar* c_row  = b_codes + ulong(row_n) * ulong(gpr * bpg);
    const device ushort* s_row = b_scales + ulong(row_n) * ulong(gpr);

    float total = 0.0f;
    for (uint g = 0u; g < gpr; ++g) {
        float scale = klearu_bf16_to_f32(s_row[g]);
        if (scale == 0.0f) continue;
        const device uchar* grp = c_row + ulong(g * bpg);
        float gacc = 0.0f;
        for (uint blk = 0u; blk < 4u; ++blk) {
            uint col = g * 96u + blk * 24u;
            if (col < p.k) {
                uint valid_len = min(24u, p.k - col);
                ulong word = leech_unpack_block_word(grp, blk, p.is_2_5);
                gacc += leech_dot_block24(a_row + col, word, p.is_2_5, valid_len);
            }
        }
        total = fma(gacc, scale, total);
    }
    if (p.has_bias != 0u) total += klearu_bf16_to_f32(bias[row_n]);
    ulong idx = ulong(row_m) * ulong(p.n) + ulong(row_n);
    if (p.add_c != 0u) total += klearu_bf16_to_f32(out[idx]);
    out[idx] = klearu_f32_to_bf16(total);
}

// ============================================================================
// Core NN Kernels (Parity with CUDA/HIP `nn_kernels`)
// ============================================================================

kernel void rms_norm_bf16(
    const device ushort* x [[buffer(0)]],
    const device ushort* weight [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint row = tgid;
    if (row >= p.rows || p.dim == 0u) return;
    ulong base = ulong(row) * ulong(p.dim);
    threadgroup float partial[32];

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        float v = klearu_bf16_to_f32(x[base + i]);
        ss += v * v;
    }
    float total = tg_reduce_sum(ss, partial, tid & 31u, tid >> 5u, tpg);
    float inv = rsqrt(total / float(p.dim) + p.eps);
    bool has_w = (p.flags & 1u) != 0u;
    for (uint i = tid; i < p.dim; i += tpg) {
        float v = klearu_bf16_to_f32(x[base + i]) * inv;
        if (has_w) v *= klearu_bf16_to_f32(weight[i]);
        out[base + i] = klearu_f32_to_bf16(v);
    }
}

kernel void rms_norm_wf32_bf16(
    const device ushort* x [[buffer(0)]],
    const device float* weight_f32 [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint row = tgid;
    if (row >= p.rows || p.dim == 0u) return;
    ulong base = ulong(row) * ulong(p.dim);
    threadgroup float partial[32];

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        float v = klearu_bf16_to_f32(x[base + i]);
        ss += v * v;
    }
    float total = tg_reduce_sum(ss, partial, tid & 31u, tid >> 5u, tpg);
    float inv = rsqrt(total / float(p.dim) + p.eps);
    bool has_w = (p.flags & 1u) != 0u;
    for (uint i = tid; i < p.dim; i += tpg) {
        float v = klearu_bf16_to_f32(x[base + i]) * inv;
        if (has_w) v *= weight_f32[i];
        out[base + i] = klearu_f32_to_bf16(v);
    }
}

kernel void layer_norm_bf16(
    const device ushort* x [[buffer(0)]],
    const device ushort* weight [[buffer(1)]],
    const device ushort* bias [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint row = tgid;
    if (row >= p.rows || p.dim == 0u) return;
    ulong base = ulong(row) * ulong(p.dim);
    threadgroup float partial[32];

    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) sum += klearu_bf16_to_f32(x[base + i]);
    float mean = tg_reduce_sum(sum, partial, tid & 31u, tid >> 5u, tpg) / float(p.dim);

    float var_sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        float d = klearu_bf16_to_f32(x[base + i]) - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrt(tg_reduce_sum(var_sum, partial, tid & 31u, tid >> 5u, tpg) / float(p.dim) + p.eps);
    bool has_w = (p.flags & 1u) != 0u;
    bool has_b = (p.flags & 2u) != 0u;
    for (uint i = tid; i < p.dim; i += tpg) {
        float y = (klearu_bf16_to_f32(x[base + i]) - mean) * inv_std;
        if (has_w) y *= klearu_bf16_to_f32(weight[i]);
        if (has_b) y += klearu_bf16_to_f32(bias[i]);
        out[base + i] = klearu_f32_to_bf16(y);
    }
}

kernel void silu_bf16(device ushort* x [[buffer(0)]], constant ElemParams& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    float v = klearu_bf16_to_f32(x[i]);
    x[i] = klearu_f32_to_bf16(v * klearu_sigmoid_f32(v));
}

kernel void gelu_bf16(device ushort* x [[buffer(0)]], constant ElemParams& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    float v = klearu_bf16_to_f32(x[i]);
    x[i] = klearu_f32_to_bf16(klearu_gelu_f32(v));
}

kernel void quick_gelu_bf16(device ushort* x [[buffer(0)]], constant ElemParams& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    float v = klearu_bf16_to_f32(x[i]);
    x[i] = klearu_f32_to_bf16(v * klearu_sigmoid_f32(1.702f * v));
}

kernel void swiglu_bf16(
    const device ushort* gate [[buffer(0)]],
    const device ushort* up [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    float g = klearu_bf16_to_f32(gate[i]);
    float u = klearu_bf16_to_f32(up[i]);
    out[i] = klearu_f32_to_bf16((g * klearu_sigmoid_f32(g)) * u);
}

kernel void sigmoid_gate_bf16(
    const device ushort* x [[buffer(0)]],
    const device ushort* gate [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    float xv = klearu_bf16_to_f32(x[i]);
    float gv = klearu_bf16_to_f32(gate[i]);
    out[i] = klearu_f32_to_bf16(xv * klearu_sigmoid_f32(gv));
}

kernel void eadd_bf16(
    device ushort* dst [[buffer(0)]],
    const device ushort* src [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    dst[i] = klearu_f32_to_bf16(klearu_bf16_to_f32(dst[i]) + klearu_bf16_to_f32(src[i]));
}

kernel void emul_bf16(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    out[i] = klearu_f32_to_bf16(klearu_bf16_to_f32(a[i]) * klearu_bf16_to_f32(b[i]));
}

kernel void eadd_scaled_bf16(
    device ushort* y [[buffer(0)]],
    const device ushort* x [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    y[i] = klearu_f32_to_bf16(klearu_bf16_to_f32(y[i]) + p.scalar * klearu_bf16_to_f32(x[i]));
}

kernel void add_bias_rows_bf16(
    device ushort* x [[buffer(0)]],
    const device ushort* bias [[buffer(1)]],
    constant uint2& dims [[buffer(2)]], // (rows, cols)
    uint i [[thread_position_in_grid]]
) {
    uint total = dims.x * dims.y;
    if (i >= total) return;
    uint col = i % dims.y;
    x[i] = klearu_f32_to_bf16(klearu_bf16_to_f32(x[i]) + klearu_bf16_to_f32(bias[col]));
}

kernel void bf16_to_f32_kernel(
    const device ushort* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    dst[i] = klearu_bf16_to_f32(src[i]);
}

kernel void f32_to_bf16_kernel(
    const device float* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    dst[i] = klearu_f32_to_bf16(src[i]);
}

kernel void slice_cols_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant SliceParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    uint total = p.rows * p.dst_cols;
    if (i >= total) return;
    uint r = i / p.dst_cols;
    uint c = i % p.dst_cols;
    dst[i] = src[ulong(r) * ulong(p.src_cols) + ulong(p.col_off + c)];
}

kernel void embedding_lookup_bf16(
    const device ushort* table [[buffer(0)]],
    const device uint* token_ids [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant uint2& dims [[buffer(3)]], // (seq, dim)
    uint i [[thread_position_in_grid]]
) {
    uint total = dims.x * dims.y;
    if (i >= total) return;
    uint t = i / dims.y;
    uint d = i % dims.y;
    uint tok = token_ids[t];
    out[i] = table[ulong(tok) * ulong(dims.y) + ulong(d)];
}

kernel void rope_1d_bf16(
    device ushort* x [[buffer(0)]],
    const device float* cos_tab [[buffer(1)]],
    const device float* sin_tab [[buffer(2)]],
    constant Rope1dParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    uint hd2 = p.head_dim >> 1u;
    if (hd2 == 0u || p.seq == 0u || p.n_heads == 0u) return;
    ulong total_pairs = ulong(p.seq) * ulong(p.n_heads) * ulong(hd2);
    if (ulong(idx) >= total_pairs) return;

    uint k = uint(ulong(idx) % ulong(hd2));
    ulong nh_t = ulong(idx) / ulong(hd2);
    bool hl_layout = ((p.interleaved >> 1u) & 1u) != 0u;

    uint t = 0u;
    uint h = 0u;
    ulong base = 0ul;
    if (!hl_layout) {
        h = uint(nh_t % ulong(p.n_heads));
        t = uint(nh_t / ulong(p.n_heads));
        base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    } else {
        t = uint(nh_t % ulong(p.seq));
        h = uint(nh_t / ulong(p.seq));
        base = (ulong(h) * ulong(p.seq) + ulong(t)) * ulong(p.head_dim);
    }

    ulong tab_idx = (ulong(p.pos_offset) + ulong(t)) * ulong(hd2) + ulong(k);
    float c = cos_tab[tab_idx];
    float s = sin_tab[tab_idx];

    ulong i0;
    ulong i1;
    if ((p.interleaved & 1u) == 0u) {
        i0 = base + ulong(k);
        i1 = base + ulong(hd2 + k);
    } else {
        i0 = base + ulong(2u * k);
        i1 = i0 + 1ul;
    }

    float x0 = klearu_bf16_to_f32(x[i0]);
    float x1 = klearu_bf16_to_f32(x[i1]);
    x[i0] = klearu_f32_to_bf16(x0 * c - x1 * s);
    x[i1] = klearu_f32_to_bf16(x0 * s + x1 * c);
}

kernel void permute_lh_to_hl_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant PermuteParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    uint total = p.seq * p.num_heads * p.head_dim;
    if (i >= total) return;
    uint d = i % p.head_dim;
    uint rem = i / p.head_dim;
    uint h = rem % p.num_heads;
    uint t = rem / p.num_heads;
    ulong dst_idx = (ulong(h) * ulong(p.seq) + ulong(t)) * ulong(p.head_dim) + ulong(d);
    dst[dst_idx] = src[i];
}

kernel void permute_hl_to_lh_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant PermuteParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    uint total = p.seq * p.num_heads * p.head_dim;
    if (i >= total) return;
    uint d = i % p.head_dim;
    uint rem = i / p.head_dim;
    uint t = rem % p.seq;
    uint h = rem / p.seq;
    ulong dst_idx = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim) + ulong(d);
    dst[dst_idx] = src[i];
}

kernel void kv_cache_append_bf16(
    const device ushort* src_hl [[buffer(0)]],
    device ushort* cache_hl [[buffer(1)]],
    constant KvAppendParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (p.n_kv_heads == 0u || p.src_len == 0u || p.head_dim == 0u) return;
    ulong total = ulong(p.n_kv_heads) * ulong(p.src_len) * ulong(p.head_dim);
    if (ulong(idx) >= total) return;

    ulong sd = ulong(p.src_len) * ulong(p.head_dim);
    ulong h = ulong(idx) / sd;
    ulong rem = ulong(idx) % sd;
    ulong s = rem / ulong(p.head_dim);
    ulong d = rem % ulong(p.head_dim);
    ulong dst_pos = ulong(p.cache_offset) + s;
    if (dst_pos < ulong(p.cache_max_seq)) {
        cache_hl[(h * ulong(p.cache_max_seq) + dst_pos) * ulong(p.head_dim) + d] = src_hl[idx];
    }
}

kernel void flash_attention_gqa_bf16(
    const device ushort* q [[buffer(0)]],
    const device ushort* k [[buffer(1)]],
    const device ushort* v [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant FlashAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]]
) {
    uint tpg = tpg2.x;
    uint head = tgid.x;
    uint qi   = tgid.y;
    if (head >= p.n_heads || qi >= p.l_q || p.l_kv == 0u) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    uint kv_head = head / gqa;
    uint max_k = p.l_kv;
    if (p.mask_mode == 1u) {
        max_k = min(p.causal_offset + qi + 1u, p.l_kv);
    } else if (p.mask_mode == 2u && qi < p.causal_offset) {
        max_k = min(qi + 1u, p.l_kv);
    }

    const device ushort* q_vec = q + (ulong(head) * ulong(p.l_q) + ulong(qi)) * ulong(p.head_dim);
    const device ushort* k_base = k + ulong(kv_head) * ulong(p.l_kv) * ulong(p.head_dim);
    const device ushort* v_base = v + ulong(kv_head) * ulong(p.l_kv) * ulong(p.head_dim);
    device ushort* o_vec = out + (ulong(head) * ulong(p.l_q) + ulong(qi)) * ulong(p.head_dim);

    threadgroup float partial[32];
    threadgroup float s_out[512];
    for (uint d = tid; d < p.head_dim; d += tpg) s_out[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < max_k; ++ki) {
        const device ushort* kv = k_base + ulong(ki) * ulong(p.head_dim);
        const device ushort* vv = v_base + ulong(ki) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint d = tid; d < p.head_dim; d += tpg) {
            dot += klearu_bf16_to_f32(q_vec[d]) * klearu_bf16_to_f32(kv[d]);
        }
        float score = tg_reduce_sum(dot, partial, tid & 31u, tid >> 5u, tpg) * p.scale;
        float new_max = (ki == 0u) ? score : max(m_max, score);
        float alpha = (ki == 0u) ? 0.0f : exp(m_max - new_max);
        float w = exp(score - new_max);
        l_sum = l_sum * alpha + w;
        m_max = new_max;
        for (uint d = tid; d < p.head_dim; d += tpg) {
            s_out[d] = s_out[d] * alpha + w * klearu_bf16_to_f32(vv[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint d = tid; d < p.head_dim; d += tpg) {
        o_vec[d] = klearu_f32_to_bf16(s_out[d] * inv_l);
    }
}

kernel void softmax_rows_scaled_bf16(
    device ushort* x [[buffer(0)]],
    constant NormParams& p [[buffer(1)]], // rows, dim, eps = scale
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint row = tgid;
    if (row >= p.rows || p.dim == 0u) return;
    ulong base = ulong(row) * ulong(p.dim);
    threadgroup float partial[32];

    float local_max = -INFINITY;
    for (uint i = tid; i < p.dim; i += tpg) {
        local_max = max(local_max, klearu_bf16_to_f32(x[base + i]) * p.eps);
    }
    float m = tg_reduce_max(local_max, partial, tid & 31u, tid >> 5u, tpg);

    float local_sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        local_sum += exp(klearu_bf16_to_f32(x[base + i]) * p.eps - m);
    }
    float inv = 1.0f / max(tg_reduce_sum(local_sum, partial, tid & 31u, tid >> 5u, tpg), 1e-20f);
    for (uint i = tid; i < p.dim; i += tpg) {
        x[base + i] = klearu_f32_to_bf16(exp(klearu_bf16_to_f32(x[base + i]) * p.eps - m) * inv);
    }
}

// ============================================================================
// DeepSeek-V4.1-Flash Metal Kernels (All 14, 1-to-1 Parity with CUDA & HIP)
// ============================================================================

// 1. Spill-Free Peak-Bandwidth Constant-LUT Block-Scaled FP8 E4M3FN GEMV (m == 1):
//    2 output rows per simdgroup (grid.x = ceil(n/16)), zero dynamic arrays / zero register spills!
kernel void gemv_fp8_block_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_fp8 [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant Fp8GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint br = (p.block_r > 0u) ? p.block_r : 32u;
    uint bc = (p.block_c > 0u) ? p.block_c : 32u;
    uint scale_cols = (p.k + bc - 1u) / bc;

    uint row_m = tgid.y;
    uint row_n0 = tgid.x * 16u + sg * 2u;
    if (row_m >= p.m || row_n0 >= p.n) return;
    uint row_n1 = row_n0 + 1u;
    bool has_r1 = (row_n1 < p.n);
    uint safe_r1 = has_r1 ? row_n1 : row_n0;

    ulong s_off0 = ulong(row_n0 / br) * ulong(scale_cols);
    ulong s_off1 = ulong(safe_r1 / br) * ulong(scale_cols);
    bool same_scale_row = (s_off0 == s_off1);

    const device ushort* a_row = a + ulong(row_m) * ulong(p.k);
    const device uchar* w_row0 = w_fp8 + ulong(row_n0) * ulong(p.k);
    const device uchar* w_row1 = w_fp8 + ulong(safe_r1) * ulong(p.k);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (bc == 32u && (p.k & 3u) == 0u) {
        uint full_blks = p.k >> 5u;
        const device ushort4* a4_row = reinterpret_cast<const device ushort4*>(a_row);
        const device uchar4* w4_0 = reinterpret_cast<const device uchar4*>(w_row0);
        const device uchar4* w4_1 = reinterpret_cast<const device uchar4*>(w_row1);
        uint sub_blk = lane >> 3u;
        uint sc = 0u;

        if (same_scale_row) {
            for (; sc + 7u < full_blks; sc += 8u) {
                float sa = klearu_read_fp8_scale(scales, s_off0 + ulong(sc + sub_blk), p.scale_is_ue8m0);
                float sb = klearu_read_fp8_scale(scales, s_off0 + ulong(sc + 4u + sub_blk), p.scale_is_ue8m0);
                uint v4a = (sc << 3u) + lane;
                uint v4b = ((sc + 4u) << 3u) + lane;

                ushort4 aa = a4_row[v4a];
                float ax0 = klearu_bf16_to_f32(aa.x), ay0 = klearu_bf16_to_f32(aa.y);
                float az0 = klearu_bf16_to_f32(aa.z), aw0 = klearu_bf16_to_f32(aa.w);
                uchar4 wa0 = w4_0[v4a];
                uchar4 wa1 = w4_1[v4a];
                float d0a = fma(aw0, KLEARU_E4M3_LUT[wa0.w], fma(az0, KLEARU_E4M3_LUT[wa0.z], fma(ay0, KLEARU_E4M3_LUT[wa0.y], ax0 * KLEARU_E4M3_LUT[wa0.x])));
                float d1a = fma(aw0, KLEARU_E4M3_LUT[wa1.w], fma(az0, KLEARU_E4M3_LUT[wa1.z], fma(ay0, KLEARU_E4M3_LUT[wa1.y], ax0 * KLEARU_E4M3_LUT[wa1.x])));
                acc0 = fma(d0a, sa, acc0);
                acc1 = fma(d1a, sa, acc1);

                ushort4 ab = a4_row[v4b];
                float ax1 = klearu_bf16_to_f32(ab.x), ay1 = klearu_bf16_to_f32(ab.y);
                float az1 = klearu_bf16_to_f32(ab.z), aw1 = klearu_bf16_to_f32(ab.w);
                uchar4 wb0 = w4_0[v4b];
                uchar4 wb1 = w4_1[v4b];
                float d0b = fma(aw1, KLEARU_E4M3_LUT[wb0.w], fma(az1, KLEARU_E4M3_LUT[wb0.z], fma(ay1, KLEARU_E4M3_LUT[wb0.y], ax1 * KLEARU_E4M3_LUT[wb0.x])));
                float d1b = fma(aw1, KLEARU_E4M3_LUT[wb1.w], fma(az1, KLEARU_E4M3_LUT[wb1.z], fma(ay1, KLEARU_E4M3_LUT[wb1.y], ax1 * KLEARU_E4M3_LUT[wb1.x])));
                acc0 = fma(d0b, sb, acc0);
                acc1 = fma(d1b, sb, acc1);
            }
        }
        for (; sc + 3u < full_blks; sc += 4u) {
            float s0 = klearu_read_fp8_scale(scales, s_off0 + ulong(sc + sub_blk), p.scale_is_ue8m0);
            float s1 = same_scale_row ? s0 : klearu_read_fp8_scale(scales, s_off1 + ulong(sc + sub_blk), p.scale_is_ue8m0);
            uint v4 = (sc << 3u) + lane;
            ushort4 av = a4_row[v4];
            float ax = klearu_bf16_to_f32(av.x), ay = klearu_bf16_to_f32(av.y);
            float az = klearu_bf16_to_f32(av.z), aw = klearu_bf16_to_f32(av.w);
            uchar4 w0 = w4_0[v4];
            uchar4 w1 = w4_1[v4];
            float d0 = fma(aw, KLEARU_E4M3_LUT[w0.w], fma(az, KLEARU_E4M3_LUT[w0.z], fma(ay, KLEARU_E4M3_LUT[w0.y], ax * KLEARU_E4M3_LUT[w0.x])));
            float d1 = fma(aw, KLEARU_E4M3_LUT[w1.w], fma(az, KLEARU_E4M3_LUT[w1.z], fma(ay, KLEARU_E4M3_LUT[w1.y], ax * KLEARU_E4M3_LUT[w1.x])));
            acc0 = fma(d0, s0, acc0);
            acc1 = fma(d1, s1, acc1);
        }
        for (; sc < scale_cols; ++sc) {
            uint c = (sc << 5u) + lane;
            if (c < p.k) {
                float av = klearu_bf16_to_f32(a_row[c]);
                float s0 = klearu_read_fp8_scale(scales, s_off0 + ulong(sc), p.scale_is_ue8m0);
                float s1 = same_scale_row ? s0 : klearu_read_fp8_scale(scales, s_off1 + ulong(sc), p.scale_is_ue8m0);
                acc0 = fma(av, KLEARU_E4M3_LUT[w_row0[c]] * s0, acc0);
                acc1 = fma(av, KLEARU_E4M3_LUT[w_row1[c]] * s1, acc1);
            }
        }
    } else if ((p.k & 3u) == 0u && (bc & 3u) == 0u) {
        const device ushort4* a4_row = reinterpret_cast<const device ushort4*>(a_row);
        const device uchar4* w4_0 = reinterpret_cast<const device uchar4*>(w_row0);
        const device uchar4* w4_1 = reinterpret_cast<const device uchar4*>(w_row1);
        for (uint sc = 0u; sc < scale_cols; ++sc) {
            uint c0_4 = (sc * bc) >> 2u;
            uint c1_4 = min(sc * bc + bc, p.k) >> 2u;
            float s0 = klearu_read_fp8_scale(scales, s_off0 + ulong(sc), p.scale_is_ue8m0);
            float s1 = same_scale_row ? s0 : klearu_read_fp8_scale(scales, s_off1 + ulong(sc), p.scale_is_ue8m0);
            float b0 = 0.0f, b1 = 0.0f;
            for (uint v = c0_4 + lane; v < c1_4; v += 32u) {
                ushort4 av = a4_row[v];
                float ax = klearu_bf16_to_f32(av.x), ay = klearu_bf16_to_f32(av.y);
                float az = klearu_bf16_to_f32(av.z), aw = klearu_bf16_to_f32(av.w);
                uchar4 w0 = w4_0[v];
                uchar4 w1 = w4_1[v];
                b0 = fma(aw, KLEARU_E4M3_LUT[w0.w], fma(az, KLEARU_E4M3_LUT[w0.z], fma(ay, KLEARU_E4M3_LUT[w0.y], fma(ax, KLEARU_E4M3_LUT[w0.x], b0))));
                b1 = fma(aw, KLEARU_E4M3_LUT[w1.w], fma(az, KLEARU_E4M3_LUT[w1.z], fma(ay, KLEARU_E4M3_LUT[w1.y], fma(ax, KLEARU_E4M3_LUT[w1.x], b1))));
            }
            acc0 = fma(b0, s0, acc0);
            acc1 = fma(b1, s1, acc1);
        }
    } else {
        for (uint sc = 0u; sc < scale_cols; ++sc) {
            uint c0 = sc * bc;
            uint c1 = min(c0 + bc, p.k);
            float s0 = klearu_read_fp8_scale(scales, s_off0 + ulong(sc), p.scale_is_ue8m0);
            float s1 = same_scale_row ? s0 : klearu_read_fp8_scale(scales, s_off1 + ulong(sc), p.scale_is_ue8m0);
            float b0 = 0.0f, b1 = 0.0f;
            for (uint c = c0 + lane; c < c1; c += 32u) {
                float av = klearu_bf16_to_f32(a_row[c]);
                b0 = fma(av, KLEARU_E4M3_LUT[w_row0[c]], b0);
                b1 = fma(av, KLEARU_E4M3_LUT[w_row1[c]], b1);
            }
            acc0 = fma(b0, s0, acc0);
            acc1 = fma(b1, s1, acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        ulong base_out = ulong(row_m) * ulong(p.n);
        if (p.add_c != 0u) acc0 += klearu_bf16_to_f32(out[base_out + ulong(row_n0)]);
        out[base_out + ulong(row_n0)] = klearu_f32_to_bf16(acc0);
        if (has_r1) {
            if (p.add_c != 0u) acc1 += klearu_bf16_to_f32(out[base_out + ulong(row_n1)]);
            out[base_out + ulong(row_n1)] = klearu_f32_to_bf16(acc1);
        }
    }
}

// 1b. High-Occupancy 8x32x32 Apple Silicon `simdgroup_float8x8` FP8 E4M3FN GEMM (2 <= m <= 8):
//     2x higher grid occupancy (ceil(n/32) TGs), half TG memory (5 KB), 100% coalesced uchar4 loads!
//     Grid: (ceil(n / 32), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups, each computing 8x8).
kernel void gemm_fp8_block_nt_bf16_m8(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_fp8 [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant Fp8GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[8][32];
    threadgroup float Bs[32][32];

    uint sg = tid >> 5u;
    uint sg_c = sg * 8u;
    uint gn_base = tgid.x * 32u;

    uint a_r = tid >> 4u;            // 0..7
    uint a_c = (tid & 15u) << 1u;    // 0, 2, ..., 30
    uint b_r = tid >> 2u;            // 0..31
    uint b_c = (tid & 3u) << 3u;     // 0, 8, 16, 24

    uint br = (p.block_r > 0u) ? p.block_r : 32u;
    uint bc = (p.block_c > 0u) ? p.block_c : 32u;
    uint scale_cols = (p.k + bc - 1u) / bc;
    uint gn = gn_base + b_r;
    ulong s_off = (gn < p.n) ? (ulong(gn / br) * ulong(scale_cols)) : 0u;

    const device ushort* a_lrow = (a_r < p.m) ? (a + ulong(a_r) * ulong(p.k)) : nullptr;
    const device uchar*  w_lrow = (gn < p.n)  ? (w_fp8 + ulong(gn) * ulong(p.k)) : nullptr;
    bool aligned_bc = ((bc & 31u) == 0u);
    bool aligned_k8 = ((p.k & 7u) == 0u);

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        uint ka = k0 + a_c;
        As[a_r][a_c]      = (a_lrow != nullptr && ka < p.k)      ? klearu_bf16_to_f32(a_lrow[ka])      : 0.0f;
        As[a_r][a_c + 1u] = (a_lrow != nullptr && ka + 1u < p.k) ? klearu_bf16_to_f32(a_lrow[ka + 1u]) : 0.0f;

        uint kb = k0 + b_c;
        if (aligned_k8 && aligned_bc && kb + 8u <= p.k) {
            if (w_lrow != nullptr) {
                uint sc = (bc == 32u) ? (k0 >> 5u) : (k0 / bc);
                float s = klearu_read_fp8_scale(scales, s_off + ulong(sc), p.scale_is_ue8m0);
                const device uchar4* w4 = reinterpret_cast<const device uchar4*>(w_lrow + kb);
                uchar4 u0 = w4[0]; uchar4 u1 = w4[1];
                Bs[b_r][b_c + 0u] = KLEARU_E4M3_LUT[u0.x] * s; Bs[b_r][b_c + 1u] = KLEARU_E4M3_LUT[u0.y] * s;
                Bs[b_r][b_c + 2u] = KLEARU_E4M3_LUT[u0.z] * s; Bs[b_r][b_c + 3u] = KLEARU_E4M3_LUT[u0.w] * s;
                Bs[b_r][b_c + 4u] = KLEARU_E4M3_LUT[u1.x] * s; Bs[b_r][b_c + 5u] = KLEARU_E4M3_LUT[u1.y] * s;
                Bs[b_r][b_c + 6u] = KLEARU_E4M3_LUT[u1.z] * s; Bs[b_r][b_c + 7u] = KLEARU_E4M3_LUT[u1.w] * s;
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[b_r][b_c + j] = 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kb + j;
                if (w_lrow != nullptr && col < p.k) {
                    float s = klearu_read_fp8_scale(scales, s_off + ulong(col / bc), p.scale_is_ue8m0);
                    Bs[b_r][b_c + j] = KLEARU_E4M3_LUT[w_lrow[col]] * s;
                } else {
                    Bs[b_r][b_c + j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &As[0][kk], 32, ulong2(0, 0), false);
            simdgroup_load(mb, &Bs[sg_c][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = &Bs[0][0];
    simdgroup_store(mc, Cs + sg_c, 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 8 * 32 = 256 outputs (2 per thread).
    uint out_r = tid >> 4u;          // 0..7
    uint out_c = (tid & 15u) << 1u;  // 0, 2, ..., 30
    if (out_r < p.m) {
        ulong out_row = ulong(out_r) * ulong(p.n);
        for (uint j = 0u; j < 2u; ++j) {
            uint gn_o = gn_base + out_c + j;
            if (gn_o < p.n) {
                float val = Cs[out_r * 32u + out_c + j];
                ulong idx = out_row + ulong(gn_o);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(out[idx]);
                out[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}

// 2. Coalesced 32x32x32 Apple Silicon `simdgroup_float8x8` block-scaled FP8 E4M3FN GEMM (m > 8).
//    Grid: (ceil(n/32), ceil(m/32), 1), Threadgroup: (128, 1, 1) (100% coalesced along K).
kernel void gemm_fp8_block_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_fp8 [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant Fp8GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs[32][32];

    uint sg = tid >> 5u;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    uint r_load = tid >> 2u;
    uint c_load = (tid & 3u) << 3u;
    uint gm_base = tgid.y * 32u;
    uint gn_base = tgid.x * 32u;
    uint gm_l = gm_base + r_load;
    uint gn_l = gn_base + r_load;

    uint br = (p.block_r > 0u) ? p.block_r : 32u;
    uint bc = (p.block_c > 0u) ? p.block_c : 32u;
    uint scale_cols = (p.k + bc - 1u) / bc;
    ulong scale_row_off = (gn_l < p.n) ? (ulong(gn_l / br) * ulong(scale_cols)) : 0u;
    const device ushort* a_lrow = (gm_l < p.m) ? (a + ulong(gm_l) * ulong(p.k)) : nullptr;
    const device uchar*  w_lrow = (gn_l < p.n) ? (w_fp8 + ulong(gn_l) * ulong(p.k)) : nullptr;
    bool aligned_bc = ((bc & 31u) == 0u);
    bool aligned_k8 = ((p.k & 7u) == 0u);

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        uint kc = k0 + c_load;
        if (aligned_k8 && kc + 8u <= p.k) {
            if (a_lrow != nullptr) {
                const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_lrow + kc);
                ushort4 v0 = a4[0]; ushort4 v1 = a4[1];
                As[r_load][c_load + 0u] = klearu_bf16_to_f32(v0.x);
                As[r_load][c_load + 1u] = klearu_bf16_to_f32(v0.y);
                As[r_load][c_load + 2u] = klearu_bf16_to_f32(v0.z);
                As[r_load][c_load + 3u] = klearu_bf16_to_f32(v0.w);
                As[r_load][c_load + 4u] = klearu_bf16_to_f32(v1.x);
                As[r_load][c_load + 5u] = klearu_bf16_to_f32(v1.y);
                As[r_load][c_load + 6u] = klearu_bf16_to_f32(v1.z);
                As[r_load][c_load + 7u] = klearu_bf16_to_f32(v1.w);
            } else {
                for (uint j = 0u; j < 8u; ++j) As[r_load][c_load + j] = 0.0f;
            }
            if (w_lrow != nullptr) {
                if (aligned_bc) {
                    uint sc = (bc == 32u) ? (k0 >> 5u) : (k0 / bc);
                    float s = klearu_read_fp8_scale(scales, scale_row_off + ulong(sc), p.scale_is_ue8m0);
                    const device uchar4* w4 = reinterpret_cast<const device uchar4*>(w_lrow + kc);
                    uchar4 u0 = w4[0]; uchar4 u1 = w4[1];
                    Bs[r_load][c_load + 0u] = KLEARU_E4M3_LUT[u0.x] * s;
                    Bs[r_load][c_load + 1u] = KLEARU_E4M3_LUT[u0.y] * s;
                    Bs[r_load][c_load + 2u] = KLEARU_E4M3_LUT[u0.z] * s;
                    Bs[r_load][c_load + 3u] = KLEARU_E4M3_LUT[u0.w] * s;
                    Bs[r_load][c_load + 4u] = KLEARU_E4M3_LUT[u1.x] * s;
                    Bs[r_load][c_load + 5u] = KLEARU_E4M3_LUT[u1.y] * s;
                    Bs[r_load][c_load + 6u] = KLEARU_E4M3_LUT[u1.z] * s;
                    Bs[r_load][c_load + 7u] = KLEARU_E4M3_LUT[u1.w] * s;
                } else {
                    for (uint j = 0u; j < 8u; ++j) {
                        uint col = kc + j;
                        float s = klearu_read_fp8_scale(scales, scale_row_off + ulong(col / bc), p.scale_is_ue8m0);
                        Bs[r_load][c_load + j] = KLEARU_E4M3_LUT[w_lrow[col]] * s;
                    }
                }
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[r_load][c_load + j] = 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kc + j;
                As[r_load][c_load + j] = (a_lrow != nullptr && col < p.k)
                    ? klearu_bf16_to_f32(a_lrow[col]) : 0.0f;
                if (w_lrow != nullptr && col < p.k) {
                    float s = klearu_read_fp8_scale(scales, scale_row_off + ulong(col / bc), p.scale_is_ue8m0);
                    Bs[r_load][c_load + j] = KLEARU_E4M3_LUT[w_lrow[col]] * s;
                } else {
                    Bs[r_load][c_load + j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_r][kk], 32, ulong2(0, 0), false);
            simdgroup_load(ma1, &As[sg_r + 8u][kk], 32, ulong2(0, 0), false);
            simdgroup_load(mb0, &Bs[sg_c][kk], 32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[sg_c + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc00, &As[sg_r][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc01, &As[sg_r][sg_c + 8u], 32, ulong2(0, 0), false);
    simdgroup_store(mc10, &As[sg_r + 8u][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc11, &As[sg_r + 8u][sg_c + 8u], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm_l < p.m) {
        ulong out_row = ulong(gm_l) * ulong(p.n);
        for (uint j = 0u; j < 8u; ++j) {
            uint gn = gn_base + c_load + j;
            if (gn < p.n) {
                float val = As[r_load][c_load + j];
                ulong idx = out_row + ulong(gn);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(out[idx]);
                out[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}

// 3. Spill-Free Peak-Bandwidth Constant-LUT OCP MXFP4 (E2M1 + block-32 UE8M0) GEMV (m == 1):
//    2 output rows per simdgroup (grid.x = ceil(n/16)), zero dynamic arrays / zero register spills!
kernel void gemv_mxfp4_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_packed [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint packed_cols = (p.k + 1u) >> 1u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    uint full_blks   = p.k >> 5u;

    uint row_m = tgid.y;
    uint row_n0 = tgid.x * 16u + sg * 2u;
    if (row_m >= p.m || row_n0 >= p.n) return;
    uint row_n1 = row_n0 + 1u;
    bool has_r1 = (row_n1 < p.n);
    uint safe_r1 = has_r1 ? row_n1 : row_n0;

    const device ushort* a_row = a + ulong(row_m) * ulong(p.k);
    const device uchar* p_row0 = w_packed + ulong(row_n0) * ulong(packed_cols);
    const device uchar* p_row1 = w_packed + ulong(safe_r1) * ulong(packed_cols);
    const device uchar* s_row0 = scales_ue8m0 + ulong(row_n0) * ulong(scale_cols);
    const device uchar* s_row1 = scales_ue8m0 + ulong(safe_r1) * ulong(scale_cols);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint blk = 0u;
    if ((p.k & 7u) == 0u) {
        const device ushort4* a4_row = reinterpret_cast<const device ushort4*>(a_row);
        const device uint* p4_0 = reinterpret_cast<const device uint*>(p_row0);
        const device uint* p4_1 = reinterpret_cast<const device uint*>(p_row1);
        uint sub_blk = lane >> 2u;
        for (; blk + 7u < full_blks; blk += 8u) {
            float s0 = klearu_ue8m0_to_f32(s_row0[blk + sub_blk]) * 0.5f;
            float s1 = klearu_ue8m0_to_f32(s_row1[blk + sub_blk]) * 0.5f;
            uint base_v4 = (blk << 3u) + (lane << 1u);
            float4 af0 = klearu_bf16x4_to_f32x4(a4_row[base_v4]);
            float4 af1 = klearu_bf16x4_to_f32x4(a4_row[base_v4 + 1u]);
            uint w0 = p4_0[(blk << 2u) + lane];
            uint w1 = p4_1[(blk << 2u) + lane];
            acc0 = fma(dot(af0, klearu_e2m1_x2_u16_to_f32x4(w0 & 0xFFFFu))
                     + dot(af1, klearu_e2m1_x2_u16_to_f32x4(w0 >> 16u)), s0, acc0);
            acc1 = fma(dot(af0, klearu_e2m1_x2_u16_to_f32x4(w1 & 0xFFFFu))
                     + dot(af1, klearu_e2m1_x2_u16_to_f32x4(w1 >> 16u)), s1, acc1);
        }
    }
    for (; blk < scale_cols; ++blk) {
        uint c = (blk << 5u) + lane;
        if (c < p.k) {
            float av = klearu_bf16_to_f32(a_row[c]);
            float s0 = klearu_ue8m0_to_f32(s_row0[blk]) * 0.5f;
            float s1 = klearu_ue8m0_to_f32(s_row1[blk]) * 0.5f;
            uchar b0 = p_row0[c >> 1u];
            uchar b1 = p_row1[c >> 1u];
            uint n0 = ((c & 1u) == 0u) ? uint(b0 & 0x0Fu) : uint(b0 >> 4u);
            uint n1 = ((c & 1u) == 0u) ? uint(b1 & 0x0Fu) : uint(b1 >> 4u);
            acc0 = fma(av, KLEARU_E2M1_X2_LUT[n0] * s0, acc0);
            acc1 = fma(av, KLEARU_E2M1_X2_LUT[n1] * s1, acc1);
        }
    }
    acc0 = simd_sum(acc0) * p.out_scale;
    acc1 = simd_sum(acc1) * p.out_scale;
    if (lane == 0u) {
        ulong base_out = ulong(row_m) * ulong(p.n);
        if (p.add_c != 0u) acc0 += klearu_bf16_to_f32(out[base_out + ulong(row_n0)]);
        out[base_out + ulong(row_n0)] = klearu_f32_to_bf16(acc0);
        if (has_r1) {
            if (p.add_c != 0u) acc1 += klearu_bf16_to_f32(out[base_out + ulong(row_n1)]);
            out[base_out + ulong(row_n1)] = klearu_f32_to_bf16(acc1);
        }
    }
}

// 3b. Spill-Free Contiguous-K Register-Tiled OCP MXFP4 GEMV (2 <= m <= 8, m_tile = 4):
//     100% coalesced `a` AND `w`, 4 batch rows/TG (zero register spills, zero barriers!).
//     Grid: (ceil(n / 8), ceil(m / 4), 1), Threadgroup: (256, 1, 1).
kernel void gemm_mxfp4_nt_bf16_m8(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_packed [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint m_base = tgid.y * 4u;
    if (row_n >= p.n || m_base >= p.m) return;
    uint m_rem = min(4u, p.m - m_base);

    uint packed_cols = (p.k + 1u) >> 1u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    uint full_blks   = p.k >> 5u;

    const device uchar* p_row = w_packed + ulong(row_n) * ulong(packed_cols);
    const device uchar* s_row = scales_ue8m0 + ulong(row_n) * ulong(scale_cols);
    const device ushort* a_base = a + ulong(m_base) * ulong(p.k);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    uint blk = 0u;
    if ((p.k & 7u) == 0u) {
        const device uint* p4 = reinterpret_cast<const device uint*>(p_row);
        const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_base);
        ulong st4 = ulong(p.k >> 2u);
        uint sub_blk = lane >> 2u;
        for (; blk + 7u < full_blks; blk += 8u) {
            float s = klearu_ue8m0_to_f32(s_row[blk + sub_blk]) * 0.5f;
            uint ww = p4[(blk << 2u) + lane];
            float4 wf0 = klearu_e2m1_x2_u16_to_f32x4(ww & 0xFFFFu);
            float4 wf1 = klearu_e2m1_x2_u16_to_f32x4(ww >> 16u);
            ulong v0 = ulong((blk << 3u) + (lane << 1u));
            c0 = fma(dot(klearu_bf16x4_to_f32x4(a4[v0]), wf0) + dot(klearu_bf16x4_to_f32x4(a4[v0 + 1u]), wf1), s, c0);
            if (m_rem > 1u) c1 = fma(dot(klearu_bf16x4_to_f32x4(a4[st4 + v0]), wf0) + dot(klearu_bf16x4_to_f32x4(a4[st4 + v0 + 1u]), wf1), s, c1);
            if (m_rem > 2u) c2 = fma(dot(klearu_bf16x4_to_f32x4(a4[2u * st4 + v0]), wf0) + dot(klearu_bf16x4_to_f32x4(a4[2u * st4 + v0 + 1u]), wf1), s, c2);
            if (m_rem > 3u) c3 = fma(dot(klearu_bf16x4_to_f32x4(a4[3u * st4 + v0]), wf0) + dot(klearu_bf16x4_to_f32x4(a4[3u * st4 + v0 + 1u]), wf1), s, c3);
        }
    }
    for (; blk < scale_cols; ++blk) {
        uint col = (blk << 5u) + lane;
        if (col < p.k) {
            float s = klearu_ue8m0_to_f32(s_row[blk]) * 0.5f;
            uchar bv = p_row[col >> 1u];
            uint nib = ((col & 1u) == 0u) ? uint(bv & 0x0Fu) : uint(bv >> 4u);
            float wv = KLEARU_E2M1_X2_LUT[nib] * s;
            c0 = fma(klearu_bf16_to_f32(a_base[col]), wv, c0);
            if (m_rem > 1u) c1 = fma(klearu_bf16_to_f32(a_base[ulong(p.k) + col]), wv, c1);
            if (m_rem > 2u) c2 = fma(klearu_bf16_to_f32(a_base[2u * ulong(p.k) + col]), wv, c2);
            if (m_rem > 3u) c3 = fma(klearu_bf16_to_f32(a_base[3u * ulong(p.k) + col]), wv, c3);
        }
    }

    c0 = simd_sum(c0) * p.out_scale;
    if (m_rem > 1u) c1 = simd_sum(c1) * p.out_scale;
    if (m_rem > 2u) c2 = simd_sum(c2) * p.out_scale;
    if (m_rem > 3u) c3 = simd_sum(c3) * p.out_scale;

    if (lane == 0u) {
        ulong stride = ulong(p.n);
        ulong base_i = ulong(m_base) * stride + ulong(row_n);
        if (p.add_c != 0u) c0 += klearu_bf16_to_f32(out[base_i]);
        out[base_i] = klearu_f32_to_bf16(c0);
        if (m_rem > 1u) { ulong i = base_i + stride; if (p.add_c != 0u) c1 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c1); }
        if (m_rem > 2u) { ulong i = base_i + 2u * stride; if (p.add_c != 0u) c2 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c2); }
        if (m_rem > 3u) { ulong i = base_i + 3u * stride; if (p.add_c != 0u) c3 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c3); }
    }
}

// 4. Coalesced 32x32x32 Apple Silicon `simdgroup_float8x8` OCP MXFP4 GEMM (m > 8).
//    Grid: (ceil(n/32), ceil(m/32), 1), Threadgroup: (128, 1, 1) (100% coalesced along K).
kernel void gemm_mxfp4_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_packed [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs[32][32];

    uint sg = tid >> 5u;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    uint r_load = tid >> 2u;
    uint c_load = (tid & 3u) << 3u;
    uint gm_base = tgid.y * 32u;
    uint gn_base = tgid.x * 32u;
    uint gm_l = gm_base + r_load;
    uint gn_l = gn_base + r_load;

    uint packed_cols = (p.k + 1u) >> 1u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    const device ushort* a_lrow = (gm_l < p.m) ? (a + ulong(gm_l) * ulong(p.k)) : nullptr;
    const device uchar*  p_lrow = (gn_l < p.n) ? (w_packed + ulong(gn_l) * ulong(packed_cols)) : nullptr;
    const device uchar*  s_lrow = (gn_l < p.n) ? (scales_ue8m0 + ulong(gn_l) * ulong(scale_cols)) : nullptr;
    bool aligned_k8 = ((p.k & 7u) == 0u);

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < scale_cols; ++blk) {
        uint k0 = blk << 5u;
        uint kc = k0 + c_load;
        if (aligned_k8 && kc + 8u <= p.k) {
            if (a_lrow != nullptr) {
                const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_lrow + kc);
                ushort4 v0 = a4[0]; ushort4 v1 = a4[1];
                As[r_load][c_load + 0u] = klearu_bf16_to_f32(v0.x);
                As[r_load][c_load + 1u] = klearu_bf16_to_f32(v0.y);
                As[r_load][c_load + 2u] = klearu_bf16_to_f32(v0.z);
                As[r_load][c_load + 3u] = klearu_bf16_to_f32(v0.w);
                As[r_load][c_load + 4u] = klearu_bf16_to_f32(v1.x);
                As[r_load][c_load + 5u] = klearu_bf16_to_f32(v1.y);
                As[r_load][c_load + 6u] = klearu_bf16_to_f32(v1.z);
                As[r_load][c_load + 7u] = klearu_bf16_to_f32(v1.w);
            } else {
                for (uint j = 0u; j < 8u; ++j) As[r_load][c_load + j] = 0.0f;
            }
            if (p_lrow != nullptr) {
                float s = klearu_ue8m0_to_f32(s_lrow[blk]) * 0.5f;
                uint w32 = reinterpret_cast<const device uint*>(p_lrow + (kc >> 1u))[0];
                Bs[r_load][c_load + 0u] = KLEARU_E2M1_X2_LUT[w32 & 0xFu] * s;
                Bs[r_load][c_load + 1u] = KLEARU_E2M1_X2_LUT[(w32 >> 4u)  & 0xFu] * s;
                Bs[r_load][c_load + 2u] = KLEARU_E2M1_X2_LUT[(w32 >> 8u)  & 0xFu] * s;
                Bs[r_load][c_load + 3u] = KLEARU_E2M1_X2_LUT[(w32 >> 12u) & 0xFu] * s;
                Bs[r_load][c_load + 4u] = KLEARU_E2M1_X2_LUT[(w32 >> 16u) & 0xFu] * s;
                Bs[r_load][c_load + 5u] = KLEARU_E2M1_X2_LUT[(w32 >> 20u) & 0xFu] * s;
                Bs[r_load][c_load + 6u] = KLEARU_E2M1_X2_LUT[(w32 >> 24u) & 0xFu] * s;
                Bs[r_load][c_load + 7u] = KLEARU_E2M1_X2_LUT[(w32 >> 28u) & 0xFu] * s;
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[r_load][c_load + j] = 0.0f;
            }
        } else {
            float s = (s_lrow != nullptr) ? (klearu_ue8m0_to_f32(s_lrow[blk]) * 0.5f) : 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kc + j;
                As[r_load][c_load + j] = (a_lrow != nullptr && col < p.k)
                    ? klearu_bf16_to_f32(a_lrow[col]) : 0.0f;
                if (p_lrow != nullptr && col < p.k) {
                    uchar bv = p_lrow[col >> 1u];
                    uint nib = ((col & 1u) == 0u) ? uint(bv & 0x0Fu) : uint(bv >> 4u);
                    Bs[r_load][c_load + j] = KLEARU_E2M1_X2_LUT[nib] * s;
                } else {
                    Bs[r_load][c_load + j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_r][kk], 32, ulong2(0, 0), false);
            simdgroup_load(ma1, &As[sg_r + 8u][kk], 32, ulong2(0, 0), false);
            simdgroup_load(mb0, &Bs[sg_c][kk], 32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[sg_c + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc00, &As[sg_r][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc01, &As[sg_r][sg_c + 8u], 32, ulong2(0, 0), false);
    simdgroup_store(mc10, &As[sg_r + 8u][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc11, &As[sg_r + 8u][sg_c + 8u], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm_l < p.m) {
        ulong out_row = ulong(gm_l) * ulong(p.n);
        for (uint j = 0u; j < 8u; ++j) {
            uint gn = gn_base + c_load + j;
            if (gn < p.n) {
                float val = As[r_load][c_load + j] * p.out_scale;
                ulong idx = out_row + ulong(gn);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(out[idx]);
                out[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}

// 5. Clamped SwiGLU (`swiglu_clamped_bf16`)
kernel void swiglu_clamped_bf16(
    const device ushort* gate [[buffer(0)]],
    const device ushort* up [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.total) return;
    float g = klearu_bf16_to_f32(gate[i]);
    float u = klearu_bf16_to_f32(up[i]);
    if (p.scalar > 0.0f) {
        g = min(g, p.scalar);
        u = clamp(u, -p.scalar, p.scalar);
    }
    out[i] = klearu_f32_to_bf16((g * klearu_sigmoid_f32(g)) * u);
}

// 6. mHC Sinkhorn-Knopp + Pre-Read (`mhc_sinkhorn_read_bf16`, register-unrolled M=4)
//    Matches official DeepSeek-V4.1 `hc_split_sinkhorn_kernel` + shifted `pre_mix` pipeline:
//    - Computes `pre_new = sigmoid(rm[0..hc]) + eps`, `post = 2*sigmoid(rm[hc..2*hc])`,
//      and exact Sinkhorn (`row_softmax + eps`, col norm, then `iters-1` row/col norms with `eps`).
//    - Writes `pre_new` to `h_pre_out` if `has_pre_out != 0`.
//    - Collapses `streams` using `h_pre_in` if `has_pre_in != 0`, else `pre_new`.
kernel void mhc_sinkhorn_read_bf16(
    const device ushort* streams [[buffer(0)]],
    const device float* raw_mix [[buffer(1)]],
    const device float* h_pre_in [[buffer(2)]],
    device ushort* h_in_out [[buffer(3)]],
    device float* h_pre_out [[buffer(4)]],
    device float* h_post_out [[buffer(5)]],
    device float* h_res_out [[buffer(6)]],
    constant MhcParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.seq || p.hc_mult == 0u || p.hc_mult > 8u) return;

    threadgroup float s_pre[8];
    threadgroup float s_res[64];

    if (tid == 0u) {
        uint mix_dim = 2u * p.hc_mult + p.hc_mult * p.hc_mult;
        const device float* rm = raw_mix + ulong(t) * ulong(mix_dim);
        device float* hp_dst = h_post_out + ulong(t) * ulong(p.hc_mult);
        device float* hr_dst = h_res_out  + ulong(t) * ulong(p.hc_mult * p.hc_mult);
        float eps = p.eps;

        for (uint i = 0u; i < p.hc_mult; ++i) {
            float pre_new = 1.0f / (1.0f + exp(-rm[i])) + eps;
            if (p.has_pre_out != 0u) {
                h_pre_out[ulong(t) * ulong(p.hc_mult) + i] = pre_new;
            }
            s_pre[i] = (p.has_pre_in != 0u)
                ? h_pre_in[ulong(t) * ulong(p.hc_mult) + i]
                : pre_new;
            hp_dst[i] = 2.0f / (1.0f + exp(-rm[p.hc_mult + i]));
        }
        const device float* comb = rm + 2u * p.hc_mult;
        uint iters = max(p.sinkhorn_iters, 1u);

        if (p.hc_mult == 4u) {
            float mat[4][4];
            for (uint r = 0u; r < 4u; ++r) {
                float mx = max(max(comb[r * 4u], comb[r * 4u + 1u]),
                               max(comb[r * 4u + 2u], comb[r * 4u + 3u]));
                float e0 = exp(comb[r * 4u]      - mx);
                float e1 = exp(comb[r * 4u + 1u] - mx);
                float e2 = exp(comb[r * 4u + 2u] - mx);
                float e3 = exp(comb[r * 4u + 3u] - mx);
                float inv = 1.0f / (e0 + e1 + e2 + e3);
                mat[r][0] = e0 * inv + eps;
                mat[r][1] = e1 * inv + eps;
                mat[r][2] = e2 * inv + eps;
                mat[r][3] = e3 * inv + eps;
            }
            for (uint c = 0u; c < 4u; ++c) {
                float inv = 1.0f / (mat[0][c] + mat[1][c] + mat[2][c] + mat[3][c] + eps);
                mat[0][c] *= inv; mat[1][c] *= inv; mat[2][c] *= inv; mat[3][c] *= inv;
            }
            for (uint it = 1u; it < iters; ++it) {
                for (uint r = 0u; r < 4u; ++r) {
                    float inv = 1.0f / (mat[r][0] + mat[r][1] + mat[r][2] + mat[r][3] + eps);
                    mat[r][0] *= inv; mat[r][1] *= inv; mat[r][2] *= inv; mat[r][3] *= inv;
                }
                for (uint c = 0u; c < 4u; ++c) {
                    float inv = 1.0f / (mat[0][c] + mat[1][c] + mat[2][c] + mat[3][c] + eps);
                    mat[0][c] *= inv; mat[1][c] *= inv; mat[2][c] *= inv; mat[3][c] *= inv;
                }
            }
            for (uint r = 0u; r < 4u; ++r) {
                hr_dst[r * 4u]      = mat[r][0];
                hr_dst[r * 4u + 1u] = mat[r][1];
                hr_dst[r * 4u + 2u] = mat[r][2];
                hr_dst[r * 4u + 3u] = mat[r][3];
            }
        } else {
            for (uint r = 0u; r < p.hc_mult; ++r) {
                float max_v = -INFINITY;
                for (uint c = 0u; c < p.hc_mult; ++c) max_v = max(max_v, comb[r * p.hc_mult + c]);
                float sum = 0.0f;
                for (uint c = 0u; c < p.hc_mult; ++c) {
                    float e = exp(comb[r * p.hc_mult + c] - max_v);
                    s_res[r * p.hc_mult + c] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                for (uint c = 0u; c < p.hc_mult; ++c) {
                    s_res[r * p.hc_mult + c] = s_res[r * p.hc_mult + c] * inv + eps;
                }
            }
            for (uint c = 0u; c < p.hc_mult; ++c) {
                float sum = 0.0f;
                for (uint r = 0u; r < p.hc_mult; ++r) sum += s_res[r * p.hc_mult + c];
                float inv = 1.0f / (sum + eps);
                for (uint r = 0u; r < p.hc_mult; ++r) s_res[r * p.hc_mult + c] *= inv;
            }
            for (uint it = 1u; it < iters; ++it) {
                for (uint r = 0u; r < p.hc_mult; ++r) {
                    float sum = 0.0f;
                    for (uint c = 0u; c < p.hc_mult; ++c) sum += s_res[r * p.hc_mult + c];
                    float inv = 1.0f / (sum + eps);
                    for (uint c = 0u; c < p.hc_mult; ++c) s_res[r * p.hc_mult + c] *= inv;
                }
                for (uint c = 0u; c < p.hc_mult; ++c) {
                    float sum = 0.0f;
                    for (uint r = 0u; r < p.hc_mult; ++r) sum += s_res[r * p.hc_mult + c];
                    float inv = 1.0f / (sum + eps);
                    for (uint r = 0u; r < p.hc_mult; ++r) s_res[r * p.hc_mult + c] *= inv;
                }
            }
            for (uint i = 0u; i < p.hc_mult * p.hc_mult; ++i) hr_dst[i] = s_res[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong stream_base = ulong(t) * ulong(p.hc_mult) * ulong(p.dim);
    ulong out_base    = ulong(t) * ulong(p.dim);
    if (p.hc_mult == 4u) {
        float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
        const device ushort* s0 = streams + stream_base;
        const device ushort* s1 = s0 + p.dim;
        const device ushort* s2 = s1 + p.dim;
        const device ushort* s3 = s2 + p.dim;
        for (uint d = tid; d < p.dim; d += tpg) {
            float acc = p0 * klearu_bf16_to_f32(s0[d])
                      + p1 * klearu_bf16_to_f32(s1[d])
                      + p2 * klearu_bf16_to_f32(s2[d])
                      + p3 * klearu_bf16_to_f32(s3[d]);
            h_in_out[out_base + d] = klearu_f32_to_bf16(acc);
        }
    } else {
        for (uint d = tid; d < p.dim; d += tpg) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.hc_mult; ++s) {
                acc += s_pre[s] * klearu_bf16_to_f32(streams[stream_base + ulong(s) * ulong(p.dim) + d]);
            }
            h_in_out[out_base + d] = klearu_f32_to_bf16(acc);
        }
    }
}

// 7. mHC Write-Back & Birkhoff Stream Mixing (`mhc_write_back_bf16`)
//    Matches official `hc_post`: y[s_out] = post[s_out] * sublayer_y + sum_{s_in} comb[s_in, s_out] * residual[s_in]
kernel void mhc_write_back_bf16(
    const device ushort* streams_in [[buffer(0)]],
    const device ushort* sublayer_y [[buffer(1)]],
    const device float* h_post [[buffer(2)]],
    const device float* h_res [[buffer(3)]],
    device ushort* streams_out [[buffer(4)]],
    constant MhcParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.seq || p.hc_mult == 0u || p.hc_mult > 8u) return;

    threadgroup float s_post[8];
    threadgroup float s_res[64];
    if (tid < p.hc_mult) {
        s_post[tid] = h_post[ulong(t) * ulong(p.hc_mult) + tid];
    }
    if (tid < p.hc_mult * p.hc_mult) {
        s_res[tid] = h_res[ulong(t) * ulong(p.hc_mult * p.hc_mult) + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong stream_base = ulong(t) * ulong(p.hc_mult) * ulong(p.dim);
    ulong y_base      = ulong(t) * ulong(p.dim);
    for (uint d = tid; d < p.dim; d += tpg) {
        float x_in[8];
        for (uint s = 0u; s < p.hc_mult; ++s) {
            x_in[s] = klearu_bf16_to_f32(streams_in[stream_base + ulong(s) * ulong(p.dim) + d]);
        }
        float yv = klearu_bf16_to_f32(sublayer_y[y_base + d]);
        for (uint s_out = 0u; s_out < p.hc_mult; ++s_out) {
            float acc = s_post[s_out] * yv;
            for (uint s_in = 0u; s_in < p.hc_mult; ++s_in) {
                acc += s_res[s_in * p.hc_mult + s_out] * x_in[s_in];
            }
            streams_out[stream_base + ulong(s_out) * ulong(p.dim) + d] = klearu_f32_to_bf16(acc);
        }
    }
}

// 8. CSA2 Dual-Source Sliding-Window + Compressed Sparse Attention with `attn_sink`
//    Register-resident fast path for head_dim <= 512 (zero redundant KV loads, zero s_out barriers).
kernel void csa2_sparse_attention_bf16(
    const device ushort* q [[buffer(0)]],
    const device ushort* kv_cache [[buffer(1)]],
    const device ushort* compress_kv [[buffer(2)]],
    const device int* sparse_indices [[buffer(3)]],
    const device float* attn_sink [[buffer(4)]],
    device ushort* out [[buffer(5)]],
    constant Csa2Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]]
) {
    uint tpg = tpg2.x;
    uint head = tgid.x;
    uint qi   = tgid.y;
    if (head >= p.num_heads || qi >= p.l_q || (p.l_kv == 0u && p.l_compress == 0u)) return;

    uint q_pos = p.causal_offset + qi;
    uint max_k = min(q_pos + 1u, p.l_kv);
    bool dual_compress = (p.has_compress != 0u) && (p.l_compress > 0u) && (p.has_sparse != 0u) && (p.topk_len > 0u);
    bool legacy_sparse = (p.has_compress == 0u) && (p.has_sparse != 0u) && (p.topk_len > 0u);
    uint win_start = (p.window_size > 0u && max_k > p.window_size) ? (max_k - p.window_size) : 0u;

    const device ushort* q_vec = q + (ulong(qi) * ulong(p.num_heads) + ulong(head)) * ulong(p.head_dim);
    device ushort* o_vec = out + (ulong(qi) * ulong(p.num_heads) + ulong(head)) * ulong(p.v_dim);

    threadgroup float partial[32];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    bool has_valid = false;

    if (p.head_dim <= 2u * tpg && p.v_dim <= 2u * tpg) {
        uint d0 = tid;
        uint d1 = tid + tpg;
        float q0 = (d0 < p.head_dim) ? klearu_bf16_to_f32(q_vec[d0]) : 0.0f;
        float q1 = (d1 < p.head_dim) ? klearu_bf16_to_f32(q_vec[d1]) : 0.0f;
        float o0 = 0.0f;
        float o1 = 0.0f;

        if (!legacy_sparse && p.l_kv > 0u) {
            for (uint ki = win_start; ki < max_k; ++ki) {
                const device ushort* kv_vec = kv_cache + ulong(ki) * ulong(p.head_dim);
                float kv0 = (d0 < p.head_dim) ? klearu_bf16_to_f32(kv_vec[d0]) : 0.0f;
                float kv1 = (d1 < p.head_dim) ? klearu_bf16_to_f32(kv_vec[d1]) : 0.0f;
                float score = tg_reduce_sum(q0 * kv0 + q1 * kv1, partial, lane, sg, tpg) * p.scale;
                float new_max = has_valid ? max(m_max, score) : score;
                float alpha = has_valid ? exp(m_max - new_max) : 0.0f;
                has_valid = true;
                float w = exp(score - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                o0 = o0 * alpha + w * kv0;
                o1 = o1 * alpha + w * kv1;
            }
        }
        if (dual_compress || legacy_sparse) {
            const device ushort* sp_kv = dual_compress ? compress_kv : kv_cache;
            uint sp_limit = dual_compress ? p.l_compress : max_k;
            for (uint step = 0u; step < p.topk_len; ++step) {
                int k_idx = sparse_indices[ulong(qi) * ulong(p.topk_len) + ulong(step)];
                if (k_idx < 0 || uint(k_idx) >= sp_limit) continue;
                const device ushort* kv_vec = sp_kv + ulong(k_idx) * ulong(p.head_dim);
                float kv0 = (d0 < p.head_dim) ? klearu_bf16_to_f32(kv_vec[d0]) : 0.0f;
                float kv1 = (d1 < p.head_dim) ? klearu_bf16_to_f32(kv_vec[d1]) : 0.0f;
                float score = tg_reduce_sum(q0 * kv0 + q1 * kv1, partial, lane, sg, tpg) * p.scale;
                float new_max = has_valid ? max(m_max, score) : score;
                float alpha = has_valid ? exp(m_max - new_max) : 0.0f;
                has_valid = true;
                float w = exp(score - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                o0 = o0 * alpha + w * kv0;
                o1 = o1 * alpha + w * kv1;
            }
        }
        if (p.has_attn_sink != 0u) {
            float sink = attn_sink[head];
            float new_max = has_valid ? max(m_max, sink) : sink;
            float alpha = has_valid ? exp(m_max - new_max) : 0.0f;
            has_valid = true;
            l_sum = l_sum * alpha + exp(sink - new_max);
            m_max = new_max;
            o0 *= alpha;
            o1 *= alpha;
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        if (d0 < p.v_dim) o_vec[d0] = klearu_f32_to_bf16(o0 * inv_l);
        if (d1 < p.v_dim) o_vec[d1] = klearu_f32_to_bf16(o1 * inv_l);
        return;
    }

    threadgroup float s_out[512];
    for (uint d = tid; d < p.v_dim; d += tpg) s_out[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!legacy_sparse && p.l_kv > 0u) {
        for (uint ki = win_start; ki < max_k; ++ki) {
            const device ushort* kv_vec = kv_cache + ulong(ki) * ulong(p.head_dim);
            float dot = 0.0f;
            for (uint d = tid; d < p.head_dim; d += tpg) {
                dot += klearu_bf16_to_f32(q_vec[d]) * klearu_bf16_to_f32(kv_vec[d]);
            }
            float score = tg_reduce_sum(dot, partial, lane, sg, tpg) * p.scale;
            float new_max = has_valid ? max(m_max, score) : score;
            float alpha = has_valid ? exp(m_max - new_max) : 0.0f;
            has_valid = true;
            float w = exp(score - new_max);
            l_sum = l_sum * alpha + w;
            m_max = new_max;
            for (uint d = tid; d < p.v_dim; d += tpg) {
                s_out[d] = s_out[d] * alpha + w * klearu_bf16_to_f32(kv_vec[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (dual_compress || legacy_sparse) {
        const device ushort* sp_kv = dual_compress ? compress_kv : kv_cache;
        uint sp_limit = dual_compress ? p.l_compress : max_k;
        for (uint step = 0u; step < p.topk_len; ++step) {
            int k_idx = sparse_indices[ulong(qi) * ulong(p.topk_len) + ulong(step)];
            if (k_idx < 0 || uint(k_idx) >= sp_limit) continue;
            const device ushort* kv_vec = sp_kv + ulong(k_idx) * ulong(p.head_dim);
            float dot = 0.0f;
            for (uint d = tid; d < p.head_dim; d += tpg) {
                dot += klearu_bf16_to_f32(q_vec[d]) * klearu_bf16_to_f32(kv_vec[d]);
            }
            float score = tg_reduce_sum(dot, partial, lane, sg, tpg) * p.scale;
            float new_max = has_valid ? max(m_max, score) : score;
            float alpha = has_valid ? exp(m_max - new_max) : 0.0f;
            has_valid = true;
            float w = exp(score - new_max);
            l_sum = l_sum * alpha + w;
            m_max = new_max;
            for (uint d = tid; d < p.v_dim; d += tpg) {
                s_out[d] = s_out[d] * alpha + w * klearu_bf16_to_f32(kv_vec[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (p.has_attn_sink != 0u) {
        float sink = attn_sink[head];
        float new_max = has_valid ? max(m_max, sink) : sink;
        float alpha = has_valid ? exp(m_max - new_max) : 0.0f;
        has_valid = true;
        l_sum = l_sum * alpha + exp(sink - new_max);
        m_max = new_max;
        for (uint d = tid; d < p.v_dim; d += tpg) s_out[d] *= alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint d = tid; d < p.v_dim; d += tpg) {
        o_vec[d] = klearu_f32_to_bf16(s_out[d] * inv_l);
    }
}

// 9. Zero-Sync Fused mHC Control Scale + Bias (`mhc_scale_bias_bf16_to_f32`)
kernel void mhc_scale_bias_bf16_to_f32(
    const device ushort* raw_bf16 [[buffer(0)]],
    const device float* scale [[buffer(1)]],
    const device float* base [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MhcScaleBiasParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    uint mix_dim = 2u * p.hc_mult + p.hc_mult * p.hc_mult;
    ulong total = ulong(p.seq) * ulong(mix_dim);
    if (ulong(idx) >= total || mix_dim == 0u) return;

    uint col = uint(ulong(idx) % ulong(mix_dim));
    float v = (p.has_raw != 0u) ? klearu_bf16_to_f32(raw_bf16[idx]) : 0.0f;
    if (p.has_scale != 0u) {
        if (p.scale_mode == 1u) {
            v *= scale[0];
        } else if (p.scale_mode == 2u) {
            float s = (col < p.hc_mult) ? scale[0] : ((col < 2u * p.hc_mult) ? scale[1] : scale[2]);
            v *= s;
        } else if (p.scale_mode == 3u) {
            v *= scale[col];
        }
    }
    if (p.has_base != 0u && col < p.base_len) {
        v += base[col];
    }
    out_f32[idx] = v;
}

// 10. 1-Launch mHC Stream Ops (`mhc_stream_ops_bf16`)
//     mode: 0=expand, 1=collapse_mean, 2=bcast_add_per_tok, 3=bcast_add_shared,
//           4=collapse_weighted(weights[t,s]*streams[t,s,d]->vec[t,d]),
//           5=gated_add_per_stream(streams[t,s,d]+=weights[t,s]*vec[t,d])
kernel void mhc_stream_ops_bf16(
    device ushort* streams [[buffer(0)]],
    device ushort* vec [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    constant MhcStreamOpParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (p.seq == 0u || p.hc_mult == 0u || p.dim == 0u) return;
    if (p.mode == 1u || p.mode == 4u) {
        ulong total = ulong(p.seq) * ulong(p.dim);
        if (ulong(idx) >= total) return;
        ulong t = ulong(idx) / ulong(p.dim);
        ulong d = ulong(idx) % ulong(p.dim);
        ulong base = t * ulong(p.hc_mult) * ulong(p.dim) + d;
        float acc = 0.0f;
        if (p.mode == 4u && p.has_weights != 0u) {
            ulong w_base = t * ulong(p.hc_mult);
            for (uint s = 0u; s < p.hc_mult; ++s) {
                acc += weights[w_base + ulong(s)] * klearu_bf16_to_f32(streams[base + ulong(s) * ulong(p.dim)]);
            }
        } else {
            for (uint s = 0u; s < p.hc_mult; ++s) {
                acc += klearu_bf16_to_f32(streams[base + ulong(s) * ulong(p.dim)]);
            }
            acc *= (1.0f / float(p.hc_mult));
        }
        vec[idx] = klearu_f32_to_bf16(acc);
    } else {
        ulong total = ulong(p.seq) * ulong(p.hc_mult) * ulong(p.dim);
        if (ulong(idx) >= total) return;
        ulong stride = ulong(p.hc_mult) * ulong(p.dim);
        ulong t = ulong(idx) / stride;
        ulong rem = ulong(idx) % stride;
        ulong s = rem / ulong(p.dim);
        ulong d = rem % ulong(p.dim);
        if (p.mode == 0u) {
            streams[idx] = vec[t * ulong(p.dim) + d];
        } else if (p.mode == 2u) {
            float cur = klearu_bf16_to_f32(streams[idx]);
            float add = klearu_bf16_to_f32(vec[t * ulong(p.dim) + d]);
            streams[idx] = klearu_f32_to_bf16(cur + p.scale * add);
        } else if (p.mode == 3u) {
            float cur = klearu_bf16_to_f32(streams[idx]);
            float add = klearu_bf16_to_f32(vec[d]);
            streams[idx] = klearu_f32_to_bf16(cur + p.scale * add);
        } else if (p.mode == 5u && p.has_weights != 0u) {
            float cur = klearu_bf16_to_f32(streams[idx]);
            float add = klearu_bf16_to_f32(vec[t * ulong(p.dim) + d]);
            float g = weights[t * ulong(p.hc_mult) + s];
            streams[idx] = klearu_f32_to_bf16(cur + g * add);
        }
    }
}

// 11. Zero-Alloc In-Place Trailing 1D RoPE (`rope_1d_tail_bf16`)
//     flags bit 0: 0=NeoX split-half, 1=interleaved adjacent pairs (DeepSeek-V4.1)
//     flags bit 1: 0=forward (+sin), 1=inverse (-sin)
//     pos_step: position stride per token (0 treated as 1; compress_ratio for compressed latents)
kernel void rope_1d_tail_bf16(
    device ushort* x [[buffer(0)]],
    const device float* cos_tab [[buffer(1)]],
    const device float* sin_tab [[buffer(2)]],
    constant RopeTailParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    uint half_rot = p.rotary_dim >> 1u;
    if (p.seq == 0u || p.n_heads == 0u || half_rot == 0u || p.rotary_dim > p.head_dim) return;
    ulong total_pairs = ulong(p.seq) * ulong(p.n_heads) * ulong(half_rot);
    if (ulong(idx) >= total_pairs) return;

    uint pair = uint(ulong(idx) % ulong(half_rot));
    ulong row = ulong(idx) / ulong(half_rot);
    uint t    = uint(row / ulong(p.n_heads));
    uint step = (p.pos_step > 0u) ? p.pos_step : 1u;
    uint pos  = p.pos_offset + t * step;
    ulong tab = ulong(pos) * ulong(half_rot) + ulong(pair);
    float c = cos_tab[tab];
    float s = ((p.flags & 2u) != 0u) ? -sin_tab[tab] : sin_tab[tab];

    ulong base = row * ulong(p.head_dim) + ulong(p.head_dim - p.rotary_dim);
    ulong idx0 = ((p.flags & 1u) != 0u) ? (base + ulong(pair << 1u)) : (base + ulong(pair));
    ulong idx1 = ((p.flags & 1u) != 0u) ? (idx0 + 1u) : (base + ulong(pair + half_rot));
    float x0 = klearu_bf16_to_f32(x[idx0]);
    float x1 = klearu_bf16_to_f32(x[idx1]);
    x[idx0] = klearu_f32_to_bf16(x0 * c - x1 * s);
    x[idx1] = klearu_f32_to_bf16(x0 * s + x1 * c);
}

// 12. Fused Split + Clamped SwiGLU (`swiglu_clamped_split_bf16`)
kernel void swiglu_clamped_split_bf16(
    const device ushort* gate_up [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant SwigluSplitParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    ulong total = ulong(p.rows) * ulong(p.inter);
    if (ulong(idx) >= total || p.inter == 0u) return;

    ulong r = ulong(idx) / ulong(p.inter);
    ulong c = ulong(idx) % ulong(p.inter);
    ulong src_base = r * (2u * ulong(p.inter));
    float g = klearu_bf16_to_f32(gate_up[src_base + c]);
    float u = klearu_bf16_to_f32(gate_up[src_base + ulong(p.inter) + c]);
    if (p.limit > 0.0f) {
        g = min(g, p.limit);
        u = clamp(u, -p.limit, p.limit);
    }
    out[idx] = klearu_f32_to_bf16((g * klearu_sigmoid_f32(g)) * u);
}

// 13. 1-Launch MoE Row Gather (`moe_gather_rows_bf16`)
//     Copies `dst[j, d] = src[row_indices[j], d]` for `j in 0..count, d in 0..dim`.
//     Grid: (count, ceil(dim / 256), 1), Threadgroup: (128, 1, 1).
kernel void moe_gather_rows_bf16(
    const device ushort* src [[buffer(0)]],
    const device uint* row_indices [[buffer(1)]],
    device ushort* dst [[buffer(2)]],
    constant MoeRowOpParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint j = tgid.x;
    if (j >= p.count || p.dim == 0u) return;
    uint src_row = row_indices[j];
    if ((p.dim & 1u) == 0u) {
        uint half_dim = p.dim >> 1u;
        uint d2 = tgid.y * 128u + tid;
        if (d2 >= half_dim) return;
        const device ushort2* src2 = reinterpret_cast<const device ushort2*>(src);
        device ushort2* dst2 = reinterpret_cast<device ushort2*>(dst);
        dst2[ulong(j) * ulong(half_dim) + ulong(d2)] =
            src2[ulong(src_row) * ulong(half_dim) + ulong(d2)];
    } else {
        uint d0 = tgid.y * 256u + tid;
        uint d1 = d0 + 128u;
        ulong s_base = ulong(src_row) * ulong(p.dim);
        ulong d_base = ulong(j) * ulong(p.dim);
        if (d0 < p.dim) dst[d_base + ulong(d0)] = src[s_base + ulong(d0)];
        if (d1 < p.dim) dst[d_base + ulong(d1)] = src[s_base + ulong(d1)];
    }
}

// 14. 1-Launch MoE Weighted Row Scatter-Add (`moe_scatter_add_rows_bf16`)
//     Accumulates `dst[row_indices[j], d] += weights[j] * src[j, d]` for `j in 0..count, d in 0..dim`.
//     INVARIANT: All `row_indices[0..count]` MUST be unique (within a single MoE expert group
//     `groups[exp_id]`, each token `t` appears at most once). Every thread `(j, d)` therefore
//     updates a disjoint `(row_indices[j], d)` element and no atomics are required.
//     Grid: (count, ceil(dim / 256), 1), Threadgroup: (128, 1, 1).
kernel void moe_scatter_add_rows_bf16(
    const device ushort* src [[buffer(0)]],
    const device uint* row_indices [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    device ushort* dst [[buffer(3)]],
    constant MoeRowOpParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint j = tgid.x;
    if (j >= p.count || p.dim == 0u) return;
    uint dst_row = row_indices[j];
    float w = weights[j];
    if ((p.dim & 1u) == 0u) {
        uint half_dim = p.dim >> 1u;
        uint d2 = tgid.y * 128u + tid;
        if (d2 >= half_dim) return;
        const device ushort2* src2 = reinterpret_cast<const device ushort2*>(src);
        device ushort2* dst2 = reinterpret_cast<device ushort2*>(dst);
        ulong s_off = ulong(j) * ulong(half_dim) + ulong(d2);
        ulong d_off = ulong(dst_row) * ulong(half_dim) + ulong(d2);
        ushort2 sv = src2[s_off];
        ushort2 dv = dst2[d_off];
        ushort o0 = klearu_f32_to_bf16(fma(w, klearu_bf16_to_f32(sv.x), klearu_bf16_to_f32(dv.x)));
        ushort o1 = klearu_f32_to_bf16(fma(w, klearu_bf16_to_f32(sv.y), klearu_bf16_to_f32(dv.y)));
        dst2[d_off] = ushort2(o0, o1);
    } else {
        uint d0 = tgid.y * 256u + tid;
        uint d1 = d0 + 128u;
        ulong s_base = ulong(j) * ulong(p.dim);
        ulong d_base = ulong(dst_row) * ulong(p.dim);
        if (d0 < p.dim) {
            ulong si = s_base + ulong(d0);
            ulong di = d_base + ulong(d0);
            dst[di] = klearu_f32_to_bf16(fma(w, klearu_bf16_to_f32(src[si]), klearu_bf16_to_f32(dst[di])));
        }
        if (d1 < p.dim) {
            ulong si = s_base + ulong(d1);
            ulong di = d_base + ulong(d1);
            dst[di] = klearu_f32_to_bf16(fma(w, klearu_bf16_to_f32(src[si]), klearu_bf16_to_f32(dst[di])));
        }
    }
}

// 15. Spill-Free 1-Launch Grouped Block-Diagonal FP8 E4M3FN GEMV (m == 1)
//     Grid: (ceil(total_out / 16), 1, 1), Threadgroup: (256, 1, 1) (2 rows/simdgroup, zero spills!).
kernel void gemv_fp8_block_grouped_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_fp8 [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant Fp8GroupedGemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint total_out = p.o_groups * p.g_out;
    uint total_in  = p.o_groups * p.g_in;
    uint row_m = tgid.y;
    uint row_n0 = tgid.x * 16u + sg * 2u;
    if (row_m >= p.m || row_n0 >= total_out || p.g_out == 0u || p.g_in == 0u) return;

    uint row_n1 = row_n0 + 1u;
    bool has_r1 = (row_n1 < total_out);
    uint safe_r1 = has_r1 ? row_n1 : row_n0;
    uint g0 = row_n0 / p.g_out;
    uint g1 = safe_r1 / p.g_out;

    uint br = (p.block_r > 0u) ? p.block_r : 32u;
    uint bc = (p.block_c > 0u) ? p.block_c : 32u;
    uint scale_cols = (p.g_in + bc - 1u) / bc;
    ulong s_off0 = ulong(row_n0 / br) * ulong(scale_cols);
    ulong s_off1 = ulong(safe_r1 / br) * ulong(scale_cols);
    bool same_s = (s_off0 == s_off1);

    const device ushort* a_row0 = a + ulong(row_m) * ulong(total_in) + ulong(g0) * ulong(p.g_in);
    const device ushort* a_row1 = a + ulong(row_m) * ulong(total_in) + ulong(g1) * ulong(p.g_in);
    const device uchar* wr0 = w_fp8 + ulong(row_n0) * ulong(p.g_in);
    const device uchar* wr1 = w_fp8 + ulong(safe_r1) * ulong(p.g_in);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (g0 == g1 && bc == 32u && (p.g_in & 3u) == 0u) {
        const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_row0);
        const device uchar4* w4_0 = reinterpret_cast<const device uchar4*>(wr0);
        const device uchar4* w4_1 = reinterpret_cast<const device uchar4*>(wr1);
        uint full_blks = p.g_in >> 5u;
        uint sub_blk = lane >> 3u;
        uint sc = 0u;
        if (same_s) {
            for (; sc + 7u < full_blks; sc += 8u) {
                float sa = klearu_read_fp8_scale(scales, s_off0 + ulong(sc + sub_blk), p.scale_is_ue8m0);
                float sb = klearu_read_fp8_scale(scales, s_off0 + ulong(sc + 4u + sub_blk), p.scale_is_ue8m0);
                uint v4a = (sc << 3u) + lane;
                uint v4b = ((sc + 4u) << 3u) + lane;
                ushort4 aa = a4[v4a];
                float ax0 = klearu_bf16_to_f32(aa.x), ay0 = klearu_bf16_to_f32(aa.y);
                float az0 = klearu_bf16_to_f32(aa.z), aw0 = klearu_bf16_to_f32(aa.w);
                uchar4 wa0 = w4_0[v4a];
                uchar4 wa1 = w4_1[v4a];
                acc0 = fma(fma(aw0, KLEARU_E4M3_LUT[wa0.w], fma(az0, KLEARU_E4M3_LUT[wa0.z], fma(ay0, KLEARU_E4M3_LUT[wa0.y], ax0 * KLEARU_E4M3_LUT[wa0.x]))), sa, acc0);
                acc1 = fma(fma(aw0, KLEARU_E4M3_LUT[wa1.w], fma(az0, KLEARU_E4M3_LUT[wa1.z], fma(ay0, KLEARU_E4M3_LUT[wa1.y], ax0 * KLEARU_E4M3_LUT[wa1.x]))), sa, acc1);
                ushort4 ab = a4[v4b];
                float ax1 = klearu_bf16_to_f32(ab.x), ay1 = klearu_bf16_to_f32(ab.y);
                float az1 = klearu_bf16_to_f32(ab.z), aw1 = klearu_bf16_to_f32(ab.w);
                uchar4 wb0 = w4_0[v4b];
                uchar4 wb1 = w4_1[v4b];
                acc0 = fma(fma(aw1, KLEARU_E4M3_LUT[wb0.w], fma(az1, KLEARU_E4M3_LUT[wb0.z], fma(ay1, KLEARU_E4M3_LUT[wb0.y], ax1 * KLEARU_E4M3_LUT[wb0.x]))), sb, acc0);
                acc1 = fma(fma(aw1, KLEARU_E4M3_LUT[wb1.w], fma(az1, KLEARU_E4M3_LUT[wb1.z], fma(ay1, KLEARU_E4M3_LUT[wb1.y], ax1 * KLEARU_E4M3_LUT[wb1.x]))), sb, acc1);
            }
        }
        for (; sc + 3u < full_blks; sc += 4u) {
            float s0 = klearu_read_fp8_scale(scales, s_off0 + ulong(sc + sub_blk), p.scale_is_ue8m0);
            float s1 = same_s ? s0 : klearu_read_fp8_scale(scales, s_off1 + ulong(sc + sub_blk), p.scale_is_ue8m0);
            uint v4 = (sc << 3u) + lane;
            ushort4 av = a4[v4];
            float ax = klearu_bf16_to_f32(av.x), ay = klearu_bf16_to_f32(av.y);
            float az = klearu_bf16_to_f32(av.z), aw = klearu_bf16_to_f32(av.w);
            uchar4 w0 = w4_0[v4];
            uchar4 w1 = w4_1[v4];
            acc0 = fma(fma(aw, KLEARU_E4M3_LUT[w0.w], fma(az, KLEARU_E4M3_LUT[w0.z], fma(ay, KLEARU_E4M3_LUT[w0.y], ax * KLEARU_E4M3_LUT[w0.x]))), s0, acc0);
            acc1 = fma(fma(aw, KLEARU_E4M3_LUT[w1.w], fma(az, KLEARU_E4M3_LUT[w1.z], fma(ay, KLEARU_E4M3_LUT[w1.y], ax * KLEARU_E4M3_LUT[w1.x]))), s1, acc1);
        }
        for (; sc < scale_cols; ++sc) {
            uint c = (sc << 5u) + lane;
            if (c < p.g_in) {
                float av = klearu_bf16_to_f32(a_row0[c]);
                float s0 = klearu_read_fp8_scale(scales, s_off0 + ulong(sc), p.scale_is_ue8m0);
                float s1 = same_s ? s0 : klearu_read_fp8_scale(scales, s_off1 + ulong(sc), p.scale_is_ue8m0);
                acc0 = fma(av, KLEARU_E4M3_LUT[wr0[c]] * s0, acc0);
                acc1 = fma(av, KLEARU_E4M3_LUT[wr1[c]] * s1, acc1);
            }
        }
    } else {
        for (uint sc = 0u; sc < scale_cols; ++sc) {
            uint c0 = sc * bc;
            uint c1 = min(c0 + bc, p.g_in);
            float s0 = klearu_read_fp8_scale(scales, s_off0 + ulong(sc), p.scale_is_ue8m0);
            float s1 = same_s ? s0 : klearu_read_fp8_scale(scales, s_off1 + ulong(sc), p.scale_is_ue8m0);
            for (uint c = c0 + lane; c < c1; c += 32u) {
                acc0 = fma(klearu_bf16_to_f32(a_row0[c]), KLEARU_E4M3_LUT[wr0[c]] * s0, acc0);
                acc1 = fma(klearu_bf16_to_f32(a_row1[c]), KLEARU_E4M3_LUT[wr1[c]] * s1, acc1);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        ulong out_base = ulong(row_m) * ulong(total_out);
        if (p.add_c != 0u) acc0 += klearu_bf16_to_f32(out[out_base + ulong(row_n0)]);
        out[out_base + ulong(row_n0)] = klearu_f32_to_bf16(acc0);
        if (has_r1) {
            if (p.add_c != 0u) acc1 += klearu_bf16_to_f32(out[out_base + ulong(row_n1)]);
            out[out_base + ulong(row_n1)] = klearu_f32_to_bf16(acc1);
        }
    }
}

// 15b. Coalesced 8x64x32 `simdgroup_float8x8` Grouped FP8 E4M3FN GEMM (`m >= 2`):
//      Grid: (ceil(g_out / 64), ceil(m / 8), o_groups), Threadgroup: (128, 1, 1).
//      Handles BOTH speculative verify (m=2..8) AND prefill (m > 8) at peak hardware matrix speed!
kernel void gemm_fp8_block_grouped_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_fp8 [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant Fp8GroupedGemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[8][32];
    threadgroup float Bs[64][32];

    uint g = tgid.z;
    if (g >= p.o_groups) return;
    uint gm_base = tgid.y * 8u;
    uint local_n_base = tgid.x * 64u;
    if (gm_base >= p.m || local_n_base >= p.g_out) return;

    uint sg = tid >> 5u;
    uint sg_c = sg * 16u;
    uint total_in = p.o_groups * p.g_in;
    uint total_out = p.o_groups * p.g_out;

    uint a_r = tid >> 4u;
    uint a_c = (tid & 15u) << 1u;
    uint b_r0 = tid >> 2u;
    uint b_r1 = b_r0 + 32u;
    uint b_c = (tid & 3u) << 3u;

    uint br = (p.block_r > 0u) ? p.block_r : 32u;
    uint bc = (p.block_c > 0u) ? p.block_c : 32u;
    uint scale_cols = (p.g_in + bc - 1u) / bc;

    uint gm = gm_base + a_r;
    uint ln0 = local_n_base + b_r0;
    uint ln1 = local_n_base + b_r1;
    uint gn0 = g * p.g_out + ln0;
    uint gn1 = g * p.g_out + ln1;

    ulong s_off0 = (ln0 < p.g_out) ? (ulong(gn0 / br) * ulong(scale_cols)) : 0u;
    ulong s_off1 = (ln1 < p.g_out) ? (ulong(gn1 / br) * ulong(scale_cols)) : 0u;

    const device ushort* a_lrow = (gm < p.m) ? (a + ulong(gm) * ulong(total_in) + ulong(g) * ulong(p.g_in)) : nullptr;
    const device uchar* w_lrow0 = (ln0 < p.g_out) ? (w_fp8 + ulong(gn0) * ulong(p.g_in)) : nullptr;
    const device uchar* w_lrow1 = (ln1 < p.g_out) ? (w_fp8 + ulong(gn1) * ulong(p.g_in)) : nullptr;
    bool aligned_bc = ((bc & 31u) == 0u);
    bool aligned_k8 = ((p.g_in & 7u) == 0u);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.g_in; k0 += 32u) {
        uint ka = k0 + a_c;
        As[a_r][a_c]      = (a_lrow != nullptr && ka < p.g_in)      ? klearu_bf16_to_f32(a_lrow[ka])      : 0.0f;
        As[a_r][a_c + 1u] = (a_lrow != nullptr && ka + 1u < p.g_in) ? klearu_bf16_to_f32(a_lrow[ka + 1u]) : 0.0f;

        uint kb = k0 + b_c;
        if (aligned_k8 && aligned_bc && kb + 8u <= p.g_in) {
            uint sc = (bc == 32u) ? (k0 >> 5u) : (k0 / bc);
            if (w_lrow0 != nullptr) {
                float s = klearu_read_fp8_scale(scales, s_off0 + ulong(sc), p.scale_is_ue8m0);
                const device uchar4* w4 = reinterpret_cast<const device uchar4*>(w_lrow0 + kb);
                uchar4 u0 = w4[0]; uchar4 u1 = w4[1];
                Bs[b_r0][b_c + 0u] = KLEARU_E4M3_LUT[u0.x] * s; Bs[b_r0][b_c + 1u] = KLEARU_E4M3_LUT[u0.y] * s;
                Bs[b_r0][b_c + 2u] = KLEARU_E4M3_LUT[u0.z] * s; Bs[b_r0][b_c + 3u] = KLEARU_E4M3_LUT[u0.w] * s;
                Bs[b_r0][b_c + 4u] = KLEARU_E4M3_LUT[u1.x] * s; Bs[b_r0][b_c + 5u] = KLEARU_E4M3_LUT[u1.y] * s;
                Bs[b_r0][b_c + 6u] = KLEARU_E4M3_LUT[u1.z] * s; Bs[b_r0][b_c + 7u] = KLEARU_E4M3_LUT[u1.w] * s;
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[b_r0][b_c + j] = 0.0f;
            }
            if (w_lrow1 != nullptr) {
                float s = klearu_read_fp8_scale(scales, s_off1 + ulong(sc), p.scale_is_ue8m0);
                const device uchar4* w4 = reinterpret_cast<const device uchar4*>(w_lrow1 + kb);
                uchar4 u0 = w4[0]; uchar4 u1 = w4[1];
                Bs[b_r1][b_c + 0u] = KLEARU_E4M3_LUT[u0.x] * s; Bs[b_r1][b_c + 1u] = KLEARU_E4M3_LUT[u0.y] * s;
                Bs[b_r1][b_c + 2u] = KLEARU_E4M3_LUT[u0.z] * s; Bs[b_r1][b_c + 3u] = KLEARU_E4M3_LUT[u0.w] * s;
                Bs[b_r1][b_c + 4u] = KLEARU_E4M3_LUT[u1.x] * s; Bs[b_r1][b_c + 5u] = KLEARU_E4M3_LUT[u1.y] * s;
                Bs[b_r1][b_c + 6u] = KLEARU_E4M3_LUT[u1.z] * s; Bs[b_r1][b_c + 7u] = KLEARU_E4M3_LUT[u1.w] * s;
            } else {
                for (uint j = 0u; j < 8u; ++j) Bs[b_r1][b_c + j] = 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kb + j;
                if (w_lrow0 != nullptr && col < p.g_in) {
                    float s = klearu_read_fp8_scale(scales, s_off0 + ulong(col / bc), p.scale_is_ue8m0);
                    Bs[b_r0][b_c + j] = KLEARU_E4M3_LUT[w_lrow0[col]] * s;
                } else {
                    Bs[b_r0][b_c + j] = 0.0f;
                }
                if (w_lrow1 != nullptr && col < p.g_in) {
                    float s = klearu_read_fp8_scale(scales, s_off1 + ulong(col / bc), p.scale_is_ue8m0);
                    Bs[b_r1][b_c + j] = KLEARU_E4M3_LUT[w_lrow1[col]] * s;
                } else {
                    Bs[b_r1][b_c + j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, &As[0][kk], 32, ulong2(0, 0), false);
            simdgroup_load(mb0, &Bs[sg_c][kk], 32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[sg_c + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
            simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = &Bs[0][0];
    simdgroup_store(mc0, Cs + sg_c, 64, ulong2(0, 0), false);
    simdgroup_store(mc1, Cs + sg_c + 8u, 64, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = tid >> 4u;
    uint out_c = (tid & 15u) << 2u;
    if (gm_base + out_r < p.m) {
        ulong out_row = ulong(gm_base + out_r) * ulong(total_out) + ulong(g) * ulong(p.g_out);
        for (uint j = 0u; j < 4u; ++j) {
            uint ln = local_n_base + out_c + j;
            if (ln < p.g_out) {
                float val = Cs[out_r * 64u + out_c + j];
                ulong idx = out_row + ulong(ln);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(out[idx]);
                out[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}

// 16. 1-Launch Compute-Encoder CSA2 KV Cache Append (`csa2_kv_append_bf16`)
//     Copies `src[t, 0..min(src_dim, dst_dim)] -> dst[dst_offset + t, 0..dst_dim]` with zero-pad,
//     avoiding compute->blit encoder switches on every transformer layer!
kernel void csa2_kv_append_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant Csa2KvAppendParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    ulong total = ulong(p.seq) * ulong(p.dst_dim);
    if (ulong(idx) >= total || p.dst_dim == 0u) return;
    ulong t = ulong(idx) / ulong(p.dst_dim);
    uint d = uint(ulong(idx) % ulong(p.dst_dim));
    ulong dst_idx = (ulong(p.dst_offset) + t) * ulong(p.dst_dim) + ulong(d);
    dst[dst_idx] = (d < p.src_dim) ? src[t * ulong(p.src_dim) + ulong(d)] : ushort(0u);
}

// 17. 1-Launch Zero-Sync GPU Engram Signed-Sqrt Gating & Residual Add (`engram_gate_apply_bf16`)
//     Replaces 2 GPU downloads + CPU scalar loop + 1 upload per Engram layer with ONE compute launch!
//     Grid: (hc_mult, seq, 1), Threadgroup: (256, 1, 1).
kernel void engram_gate_apply_bf16(
    device ushort* streams [[buffer(0)]],
    const device ushort* kv [[buffer(1)]],
    const device float* qk_weight [[buffer(2)]],
    constant EngramGateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]]
) {
    uint tpg = tpg2.x;
    uint c = tgid.x;
    uint t = tgid.y;
    if (c >= p.hc_mult || t >= p.seq || p.dim == 0u) return;

    ulong out_f = ulong(p.hc_mult + 1u) * ulong(p.dim);
    ulong h_base = (ulong(t) * ulong(p.hc_mult) + ulong(c)) * ulong(p.dim);
    ulong k_base = ulong(t) * out_f + ulong(c) * ulong(p.dim);
    ulong v_base = ulong(t) * out_f + ulong(p.hc_mult) * ulong(p.dim);
    ulong w_base = ulong(c) * ulong(p.dim);

    float h_ss = 0.0f;
    float k_ss = 0.0f;
    float dot = 0.0f;
    for (uint d = tid; d < p.dim; d += tpg) {
        float hv = klearu_bf16_to_f32(streams[h_base + ulong(d)]);
        float kv_v = klearu_bf16_to_f32(kv[k_base + ulong(d)]);
        float wv = qk_weight[w_base + ulong(d)];
        h_ss = fma(hv, hv, h_ss);
        k_ss = fma(kv_v, kv_v, k_ss);
        dot = fma(hv * wv, kv_v, dot);
    }

    threadgroup float partial[32];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    float tot_h = tg_reduce_sum(h_ss, partial, lane, sg, tpg);
    float tot_k = tg_reduce_sum(k_ss, partial, lane, sg, tpg);
    float tot_dot = tg_reduce_sum(dot, partial, lane, sg, tpg);

    float rstd_h = rsqrt(tot_h / float(p.dim) + p.eps);
    float rstd_k = rsqrt(tot_k / float(p.dim) + p.eps);
    float scaled = tot_dot * rstd_h * rstd_k * p.inv_sqrt_d;
    float mag = sqrt(max(abs(scaled), p.clamp_val));
    float signed_sqrt = copysign(mag, scaled);
    float gate = klearu_sigmoid_f32(signed_sqrt);

    for (uint d = tid; d < p.dim; d += tpg) {
        ulong hi = h_base + ulong(d);
        float hv = klearu_bf16_to_f32(streams[hi]);
        float vv = klearu_bf16_to_f32(kv[v_base + ulong(d)]);
        streams[hi] = klearu_f32_to_bf16(fma(gate, vv, hv));
    }
}

// 18. 1-Launch Spill-Free Contiguous-K Fused MXFP4 Gate + Up + Clamped SwiGLU (`1 <= m <= 8`, m_tile = 4):
//     100% coalesced `a` AND `wg`/`wu` along K, ZERO register spills, ZERO barriers!
//     Grid: (ceil(n / 8), ceil(m / 4), 1), Threadgroup: (256, 1, 1).
kernel void gemv_mxfp4_gate_up_swiglu_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* wg_packed [[buffer(1)]],
    const device uchar* sg_ue8m0 [[buffer(2)]],
    const device uchar* wu_packed [[buffer(3)]],
    const device uchar* su_ue8m0 [[buffer(4)]],
    device ushort* out [[buffer(5)]],
    constant MxFp4GateUpParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint m_base = tgid.y * 4u;
    if (row_n >= p.n || m_base >= p.m) return;
    uint m_rem = min(4u, p.m - m_base);

    uint packed_cols = (p.k + 1u) >> 1u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    uint full_blks   = p.k >> 5u;

    const device uchar* pg_row = wg_packed + ulong(row_n) * ulong(packed_cols);
    const device uchar* sg_row = sg_ue8m0  + ulong(row_n) * ulong(scale_cols);
    const device uchar* pu_row = wu_packed + ulong(row_n) * ulong(packed_cols);
    const device uchar* su_row = su_ue8m0  + ulong(row_n) * ulong(scale_cols);
    const device ushort* a_base = a + ulong(m_base) * ulong(p.k);

    if (m_rem == 1u) {
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        uint blk = 0u;
        if ((p.k & 7u) == 0u) {
            const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_base);
            const device uint* pg4 = reinterpret_cast<const device uint*>(pg_row);
            const device uint* pu4 = reinterpret_cast<const device uint*>(pu_row);
            uint sub_blk = lane >> 2u;
            for (; blk + 7u < full_blks; blk += 8u) {
                float sg_v = klearu_ue8m0_to_f32(sg_row[blk + sub_blk]) * 0.5f;
                float su_v = klearu_ue8m0_to_f32(su_row[blk + sub_blk]) * 0.5f;
                uint base_v4 = (blk << 3u) + (lane << 1u);
                float4 af0 = klearu_bf16x4_to_f32x4(a4[base_v4]);
                float4 af1 = klearu_bf16x4_to_f32x4(a4[base_v4 + 1u]);
                uint wg = pg4[(blk << 2u) + lane];
                uint wu = pu4[(blk << 2u) + lane];
                acc_g = fma(dot(af0, klearu_e2m1_x2_u16_to_f32x4(wg & 0xFFFFu))
                          + dot(af1, klearu_e2m1_x2_u16_to_f32x4(wg >> 16u)), sg_v, acc_g);
                acc_u = fma(dot(af0, klearu_e2m1_x2_u16_to_f32x4(wu & 0xFFFFu))
                          + dot(af1, klearu_e2m1_x2_u16_to_f32x4(wu >> 16u)), su_v, acc_u);
            }
        }
        for (; blk < scale_cols; ++blk) {
            uint c = (blk << 5u) + lane;
            if (c < p.k) {
                float av = klearu_bf16_to_f32(a_base[c]);
                float sg_v = klearu_ue8m0_to_f32(sg_row[blk]) * 0.5f;
                float su_v = klearu_ue8m0_to_f32(su_row[blk]) * 0.5f;
                uchar bg = pg_row[c >> 1u];
                uchar bu = pu_row[c >> 1u];
                uint ng = ((c & 1u) == 0u) ? uint(bg & 0x0Fu) : uint(bg >> 4u);
                uint nu = ((c & 1u) == 0u) ? uint(bu & 0x0Fu) : uint(bu >> 4u);
                acc_g = fma(av, KLEARU_E2M1_X2_LUT[ng] * sg_v, acc_g);
                acc_u = fma(av, KLEARU_E2M1_X2_LUT[nu] * su_v, acc_u);
            }
        }
        acc_g = simd_sum(acc_g);
        acc_u = simd_sum(acc_u);
        if (lane == 0u) {
            if (p.limit > 0.0f) {
                acc_g = min(acc_g, p.limit);
                acc_u = clamp(acc_u, -p.limit, p.limit);
            }
            out[ulong(m_base) * ulong(p.n) + ulong(row_n)] =
                klearu_f32_to_bf16((acc_g * klearu_sigmoid_f32(acc_g)) * acc_u);
        }
        return;
    }

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    uint blk = 0u;
    if ((p.k & 7u) == 0u) {
        const device uint* pg4 = reinterpret_cast<const device uint*>(pg_row);
        const device uint* pu4 = reinterpret_cast<const device uint*>(pu_row);
        const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_base);
        ulong st4 = ulong(p.k >> 2u);
        uint sub_blk = lane >> 2u;
        for (; blk + 7u < full_blks; blk += 8u) {
            float sg_v = klearu_ue8m0_to_f32(sg_row[blk + sub_blk]) * 0.5f;
            float su_v = klearu_ue8m0_to_f32(su_row[blk + sub_blk]) * 0.5f;
            uint wg = pg4[(blk << 2u) + lane];
            uint wu = pu4[(blk << 2u) + lane];
            float4 wgf0 = klearu_e2m1_x2_u16_to_f32x4(wg & 0xFFFFu);
            float4 wgf1 = klearu_e2m1_x2_u16_to_f32x4(wg >> 16u);
            float4 wuf0 = klearu_e2m1_x2_u16_to_f32x4(wu & 0xFFFFu);
            float4 wuf1 = klearu_e2m1_x2_u16_to_f32x4(wu >> 16u);
            ulong v0 = ulong((blk << 3u) + (lane << 1u));
            { float4 f0 = klearu_bf16x4_to_f32x4(a4[v0]); float4 f1 = klearu_bf16x4_to_f32x4(a4[v0 + 1u]); g0 = fma(dot(f0, wgf0) + dot(f1, wgf1), sg_v, g0); u0 = fma(dot(f0, wuf0) + dot(f1, wuf1), su_v, u0); }
            if (m_rem > 1u) { float4 f0 = klearu_bf16x4_to_f32x4(a4[st4 + v0]); float4 f1 = klearu_bf16x4_to_f32x4(a4[st4 + v0 + 1u]); g1 = fma(dot(f0, wgf0) + dot(f1, wgf1), sg_v, g1); u1 = fma(dot(f0, wuf0) + dot(f1, wuf1), su_v, u1); }
            if (m_rem > 2u) { float4 f0 = klearu_bf16x4_to_f32x4(a4[2u * st4 + v0]); float4 f1 = klearu_bf16x4_to_f32x4(a4[2u * st4 + v0 + 1u]); g2 = fma(dot(f0, wgf0) + dot(f1, wgf1), sg_v, g2); u2 = fma(dot(f0, wuf0) + dot(f1, wuf1), su_v, u2); }
            if (m_rem > 3u) { float4 f0 = klearu_bf16x4_to_f32x4(a4[3u * st4 + v0]); float4 f1 = klearu_bf16x4_to_f32x4(a4[3u * st4 + v0 + 1u]); g3 = fma(dot(f0, wgf0) + dot(f1, wgf1), sg_v, g3); u3 = fma(dot(f0, wuf0) + dot(f1, wuf1), su_v, u3); }
        }
    }
    for (; blk < scale_cols; ++blk) {
        uint c = (blk << 5u) + lane;
        if (c < p.k) {
            float sg_v = klearu_ue8m0_to_f32(sg_row[blk]) * 0.5f;
            float su_v = klearu_ue8m0_to_f32(su_row[blk]) * 0.5f;
            uchar bg = pg_row[c >> 1u];
            uchar bu = pu_row[c >> 1u];
            uint ng = ((c & 1u) == 0u) ? uint(bg & 0x0Fu) : uint(bg >> 4u);
            uint nu = ((c & 1u) == 0u) ? uint(bu & 0x0Fu) : uint(bu >> 4u);
            float wgv = KLEARU_E2M1_X2_LUT[ng] * sg_v;
            float wuv = KLEARU_E2M1_X2_LUT[nu] * su_v;
            { float av = klearu_bf16_to_f32(a_base[c]); g0 = fma(av, wgv, g0); u0 = fma(av, wuv, u0); }
            if (m_rem > 1u) { float av = klearu_bf16_to_f32(a_base[ulong(p.k) + c]); g1 = fma(av, wgv, g1); u1 = fma(av, wuv, u1); }
            if (m_rem > 2u) { float av = klearu_bf16_to_f32(a_base[2u * ulong(p.k) + c]); g2 = fma(av, wgv, g2); u2 = fma(av, wuv, u2); }
            if (m_rem > 3u) { float av = klearu_bf16_to_f32(a_base[3u * ulong(p.k) + c]); g3 = fma(av, wgv, g3); u3 = fma(av, wuv, u3); }
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (m_rem > 1u) { g1 = simd_sum(g1); u1 = simd_sum(u1); }
    if (m_rem > 2u) { g2 = simd_sum(g2); u2 = simd_sum(u2); }
    if (m_rem > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); }

    if (lane == 0u) {
        ulong stride = ulong(p.n);
        ulong base_i = ulong(m_base) * stride + ulong(row_n);
        float lim = p.limit;
        #define KLEARU_STORE_SWIGLU(OFF, GG, UU) do { \
            float _g = (lim > 0.0f) ? min((GG), lim) : (GG); \
            float _u = (lim > 0.0f) ? clamp((UU), -lim, lim) : (UU); \
            out[base_i + (OFF) * stride] = klearu_f32_to_bf16((_g * klearu_sigmoid_f32(_g)) * _u); \
        } while (0)
        KLEARU_STORE_SWIGLU(0u, g0, u0);
        if (m_rem > 1u) KLEARU_STORE_SWIGLU(1u, g1, u1);
        if (m_rem > 2u) KLEARU_STORE_SWIGLU(2u, g2, u2);
        if (m_rem > 3u) KLEARU_STORE_SWIGLU(3u, g3, u3);
        #undef KLEARU_STORE_SWIGLU
    }
}

// 19. Peak-Bandwidth Contiguous-K 2.25-bpw Q2_UE8M0 GEMV (m == 1):
//     100% coalesced `a` AND `w`, 2 output rows/simdgroup, 16-entry `KLEARU_Q2_NIB_H2` LUT!
//     Grid: (ceil(n / 16), 1, 1), Threadgroup: (256, 1, 1).
kernel void gemv_q2_ue8m0_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_q2 [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint packed_cols = (p.k + 3u) >> 2u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    uint full_blks   = p.k >> 5u;

    uint row_m = tgid.y;
    uint row_n0 = tgid.x * 16u + sg * 2u;
    if (row_m >= p.m || row_n0 >= p.n) return;
    uint row_n1 = row_n0 + 1u;
    bool has_r1 = (row_n1 < p.n);
    uint safe_r1 = has_r1 ? row_n1 : row_n0;

    const device ushort* a_row = a + ulong(row_m) * ulong(p.k);
    const device uchar* p_row0 = w_q2 + ulong(row_n0) * ulong(packed_cols);
    const device uchar* p_row1 = w_q2 + ulong(safe_r1) * ulong(packed_cols);
    const device uchar* s_row0 = scales_ue8m0 + ulong(row_n0) * ulong(scale_cols);
    const device uchar* s_row1 = scales_ue8m0 + ulong(safe_r1) * ulong(scale_cols);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint blk = 0u;
    if ((p.k & 15u) == 0u) {
        const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_row);
        const device uint* p4_0 = reinterpret_cast<const device uint*>(p_row0);
        const device uint* p4_1 = reinterpret_cast<const device uint*>(p_row1);
        uint sub_blk = lane >> 1u;
        for (; blk + 15u < full_blks; blk += 16u) {
            float s0 = klearu_ue8m0_to_f32(s_row0[blk + sub_blk]);
            float s1 = klearu_ue8m0_to_f32(s_row1[blk + sub_blk]);
            uint base_v4 = (blk << 3u) + (lane << 2u);
            uint w0 = p4_0[(blk << 1u) + lane];
            uint w1 = p4_1[(blk << 1u) + lane];
            float d0 = 0.0f, d1 = 0.0f;
            for (uint q = 0u; q < 4u; ++q) {
                ushort4 av = a4[base_v4 + q];
                float f0 = klearu_bf16_to_f32(av.x), f1 = klearu_bf16_to_f32(av.y);
                float f2 = klearu_bf16_to_f32(av.z), f3 = klearu_bf16_to_f32(av.w);
                uint sh = q << 3u;
                uint b0 = (w0 >> sh) & 0xFFu;
                uint b1 = (w1 >> sh) & 0xFFu;
                d0 = fma(f3, KLEARU_Q2_LUT[(b0 >> 6u) & 3u],
                     fma(f2, KLEARU_Q2_LUT[(b0 >> 4u) & 3u],
                     fma(f1, KLEARU_Q2_LUT[(b0 >> 2u) & 3u],
                     fma(f0, KLEARU_Q2_LUT[b0 & 3u], d0))));
                d1 = fma(f3, KLEARU_Q2_LUT[(b1 >> 6u) & 3u],
                     fma(f2, KLEARU_Q2_LUT[(b1 >> 4u) & 3u],
                     fma(f1, KLEARU_Q2_LUT[(b1 >> 2u) & 3u],
                     fma(f0, KLEARU_Q2_LUT[b1 & 3u], d1))));
            }
            acc0 = fma(d0, s0, acc0);
            acc1 = fma(d1, s1, acc1);
        }
    }
    for (; blk < scale_cols; ++blk) {
        uint c = (blk << 5u) + lane;
        if (c < p.k) {
            float av = klearu_bf16_to_f32(a_row[c]);
            float s0 = klearu_ue8m0_to_f32(s_row0[blk]);
            float s1 = klearu_ue8m0_to_f32(s_row1[blk]);
            uint sh = (c & 3u) << 1u;
            uint c0 = (p_row0[c >> 2u] >> sh) & 3u;
            uint c1 = (p_row1[c >> 2u] >> sh) & 3u;
            acc0 = fma(av, KLEARU_Q2_LUT[c0] * s0, acc0);
            acc1 = fma(av, KLEARU_Q2_LUT[c1] * s1, acc1);
        }
    }
    acc0 = simd_sum(acc0) * p.out_scale;
    acc1 = simd_sum(acc1) * p.out_scale;
    if (lane == 0u) {
        ulong base_out = ulong(row_m) * ulong(p.n);
        if (p.add_c != 0u) acc0 += klearu_bf16_to_f32(out[base_out + ulong(row_n0)]);
        out[base_out + ulong(row_n0)] = klearu_f32_to_bf16(acc0);
        if (has_r1) {
            if (p.add_c != 0u) acc1 += klearu_bf16_to_f32(out[base_out + ulong(row_n1)]);
            out[base_out + ulong(row_n1)] = klearu_f32_to_bf16(acc1);
        }
    }
}

// 20. 1-Launch Spill-Free Contiguous-K Fused Q2_UE8M0 Gate + Up + Clamped SwiGLU (`1 <= m <= 8`, m_tile = 4):
//     100% coalesced `a` AND `wg`/`wu` along K, ZERO register spills, ZERO barriers!
//     Grid: (ceil(n / 8), ceil(m / 4), 1), Threadgroup: (256, 1, 1).
kernel void gemv_q2_ue8m0_gate_up_swiglu_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* wg_q2 [[buffer(1)]],
    const device uchar* sg_ue8m0 [[buffer(2)]],
    const device uchar* wu_q2 [[buffer(3)]],
    const device uchar* su_ue8m0 [[buffer(4)]],
    device ushort* out [[buffer(5)]],
    constant MxFp4GateUpParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint m_base = tgid.y * 4u;
    if (row_n >= p.n || m_base >= p.m) return;
    uint m_rem = min(4u, p.m - m_base);

    uint packed_cols = (p.k + 3u) >> 2u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    uint full_blks   = p.k >> 5u;

    const device uchar* pg_row = wg_q2    + ulong(row_n) * ulong(packed_cols);
    const device uchar* sg_row = sg_ue8m0 + ulong(row_n) * ulong(scale_cols);
    const device uchar* pu_row = wu_q2    + ulong(row_n) * ulong(packed_cols);
    const device uchar* su_row = su_ue8m0 + ulong(row_n) * ulong(scale_cols);
    const device ushort* a_base = a + ulong(m_base) * ulong(p.k);

    if (m_rem == 1u) {
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        uint blk = 0u;
        if ((p.k & 15u) == 0u) {
            const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_base);
            const device uint* pg4 = reinterpret_cast<const device uint*>(pg_row);
            const device uint* pu4 = reinterpret_cast<const device uint*>(pu_row);
            uint sub_blk = lane >> 1u;
            for (; blk + 15u < full_blks; blk += 16u) {
                float sg_v = klearu_ue8m0_to_f32(sg_row[blk + sub_blk]);
                float su_v = klearu_ue8m0_to_f32(su_row[blk + sub_blk]);
                uint base_v4 = (blk << 3u) + (lane << 2u);
                uint wg = pg4[(blk << 1u) + lane];
                uint wu = pu4[(blk << 1u) + lane];
                float dg = 0.0f, du = 0.0f;
                for (uint q = 0u; q < 4u; ++q) {
                    ushort4 av = a4[base_v4 + q];
                    float f0 = klearu_bf16_to_f32(av.x), f1 = klearu_bf16_to_f32(av.y);
                    float f2 = klearu_bf16_to_f32(av.z), f3 = klearu_bf16_to_f32(av.w);
                    uint sh = q << 3u;
                    uint bg = (wg >> sh) & 0xFFu;
                    uint bu = (wu >> sh) & 0xFFu;
                    dg = fma(f3, KLEARU_Q2_LUT[(bg >> 6u) & 3u],
                         fma(f2, KLEARU_Q2_LUT[(bg >> 4u) & 3u],
                         fma(f1, KLEARU_Q2_LUT[(bg >> 2u) & 3u],
                         fma(f0, KLEARU_Q2_LUT[bg & 3u], dg))));
                    du = fma(f3, KLEARU_Q2_LUT[(bu >> 6u) & 3u],
                         fma(f2, KLEARU_Q2_LUT[(bu >> 4u) & 3u],
                         fma(f1, KLEARU_Q2_LUT[(bu >> 2u) & 3u],
                         fma(f0, KLEARU_Q2_LUT[bu & 3u], du))));
                }
                acc_g = fma(dg, sg_v, acc_g);
                acc_u = fma(du, su_v, acc_u);
            }
        }
        for (; blk < scale_cols; ++blk) {
            uint c = (blk << 5u) + lane;
            if (c < p.k) {
                float av = klearu_bf16_to_f32(a_base[c]);
                float sg_v = klearu_ue8m0_to_f32(sg_row[blk]);
                float su_v = klearu_ue8m0_to_f32(su_row[blk]);
                uint sh = (c & 3u) << 1u;
                uint cg = (pg_row[c >> 2u] >> sh) & 3u;
                uint cu = (pu_row[c >> 2u] >> sh) & 3u;
                acc_g = fma(av, KLEARU_Q2_LUT[cg] * sg_v, acc_g);
                acc_u = fma(av, KLEARU_Q2_LUT[cu] * su_v, acc_u);
            }
        }
        acc_g = simd_sum(acc_g);
        acc_u = simd_sum(acc_u);
        if (lane == 0u) {
            if (p.limit > 0.0f) {
                acc_g = min(acc_g, p.limit);
                acc_u = clamp(acc_u, -p.limit, p.limit);
            }
            out[ulong(m_base) * ulong(p.n) + ulong(row_n)] =
                klearu_f32_to_bf16((acc_g * klearu_sigmoid_f32(acc_g)) * acc_u);
        }
        return;
    }

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    uint blk = 0u;
    if ((p.k & 15u) == 0u) {
        const device uint* pg4 = reinterpret_cast<const device uint*>(pg_row);
        const device uint* pu4 = reinterpret_cast<const device uint*>(pu_row);
        const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_base);
        ulong st4 = ulong(p.k >> 2u);
        uint sub_blk = lane >> 1u;
        for (; blk + 15u < full_blks; blk += 16u) {
            float sg_v = klearu_ue8m0_to_f32(sg_row[blk + sub_blk]);
            float su_v = klearu_ue8m0_to_f32(su_row[blk + sub_blk]);
            uint wg = pg4[(blk << 1u) + lane];
            uint wu = pu4[(blk << 1u) + lane];
            ulong base_v4 = ulong((blk << 3u) + (lane << 2u));
            float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
            float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
            for (uint q = 0u; q < 4u; ++q) {
                uint sh = q << 3u;
                float4 wgf = klearu_q2_byte_to_f32x4(wg >> sh);
                float4 wuf = klearu_q2_byte_to_f32x4(wu >> sh);
                ulong v = base_v4 + ulong(q);
                { float4 f = klearu_bf16x4_to_f32x4(a4[v]); dg0 += dot(f, wgf); du0 += dot(f, wuf); }
                if (m_rem > 1u) { float4 f = klearu_bf16x4_to_f32x4(a4[st4 + v]); dg1 += dot(f, wgf); du1 += dot(f, wuf); }
                if (m_rem > 2u) { float4 f = klearu_bf16x4_to_f32x4(a4[2u * st4 + v]); dg2 += dot(f, wgf); du2 += dot(f, wuf); }
                if (m_rem > 3u) { float4 f = klearu_bf16x4_to_f32x4(a4[3u * st4 + v]); dg3 += dot(f, wgf); du3 += dot(f, wuf); }
            }
            g0 = fma(dg0, sg_v, g0); u0 = fma(du0, su_v, u0);
            if (m_rem > 1u) { g1 = fma(dg1, sg_v, g1); u1 = fma(du1, su_v, u1); }
            if (m_rem > 2u) { g2 = fma(dg2, sg_v, g2); u2 = fma(du2, su_v, u2); }
            if (m_rem > 3u) { g3 = fma(dg3, sg_v, g3); u3 = fma(du3, su_v, u3); }
        }
    }
    for (; blk < scale_cols; ++blk) {
        uint c = (blk << 5u) + lane;
        if (c < p.k) {
            float sg_v = klearu_ue8m0_to_f32(sg_row[blk]);
            float su_v = klearu_ue8m0_to_f32(su_row[blk]);
            uint sh = (c & 3u) << 1u;
            uint cg = (pg_row[c >> 2u] >> sh) & 3u;
            uint cu = (pu_row[c >> 2u] >> sh) & 3u;
            float wgv = KLEARU_Q2_LUT[cg] * sg_v;
            float wuv = KLEARU_Q2_LUT[cu] * su_v;
            { float av = klearu_bf16_to_f32(a_base[c]); g0 = fma(av, wgv, g0); u0 = fma(av, wuv, u0); }
            if (m_rem > 1u) { float av = klearu_bf16_to_f32(a_base[ulong(p.k) + c]); g1 = fma(av, wgv, g1); u1 = fma(av, wuv, u1); }
            if (m_rem > 2u) { float av = klearu_bf16_to_f32(a_base[2u * ulong(p.k) + c]); g2 = fma(av, wgv, g2); u2 = fma(av, wuv, u2); }
            if (m_rem > 3u) { float av = klearu_bf16_to_f32(a_base[3u * ulong(p.k) + c]); g3 = fma(av, wgv, g3); u3 = fma(av, wuv, u3); }
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (m_rem > 1u) { g1 = simd_sum(g1); u1 = simd_sum(u1); }
    if (m_rem > 2u) { g2 = simd_sum(g2); u2 = simd_sum(u2); }
    if (m_rem > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); }

    if (lane == 0u) {
        ulong stride = ulong(p.n);
        ulong base_i = ulong(m_base) * stride + ulong(row_n);
        float lim = p.limit;
        #define KLEARU_STORE_SWIGLU(OFF, GG, UU) do { \
            float _g = (lim > 0.0f) ? min((GG), lim) : (GG); \
            float _u = (lim > 0.0f) ? clamp((UU), -lim, lim) : (UU); \
            out[base_i + (OFF) * stride] = klearu_f32_to_bf16((_g * klearu_sigmoid_f32(_g)) * _u); \
        } while (0)
        KLEARU_STORE_SWIGLU(0u, g0, u0);
        if (m_rem > 1u) KLEARU_STORE_SWIGLU(1u, g1, u1);
        if (m_rem > 2u) KLEARU_STORE_SWIGLU(2u, g2, u2);
        if (m_rem > 3u) KLEARU_STORE_SWIGLU(3u, g3, u3);
        #undef KLEARU_STORE_SWIGLU
    }
}

// 21. Spill-Free Contiguous-K Register-Tiled Q2_UE8M0 GEMV (2 <= m <= 8, m_tile = 4):
//     100% coalesced `a` AND `w`, 4 batch rows/TG (zero register spills, zero barriers!).
//     Grid: (ceil(n / 8), ceil(m / 4), 1), Threadgroup: (256, 1, 1).
kernel void gemm_q2_ue8m0_nt_bf16_m8(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_q2 [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint m_base = tgid.y * 4u;
    if (row_n >= p.n || m_base >= p.m) return;
    uint m_rem = min(4u, p.m - m_base);

    uint packed_cols = (p.k + 3u) >> 2u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    uint full_blks   = p.k >> 5u;

    const device uchar* p_row = w_q2 + ulong(row_n) * ulong(packed_cols);
    const device uchar* s_row = scales_ue8m0 + ulong(row_n) * ulong(scale_cols);
    const device ushort* a_base = a + ulong(m_base) * ulong(p.k);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    uint blk = 0u;
    if ((p.k & 15u) == 0u) {
        const device uint* p4 = reinterpret_cast<const device uint*>(p_row);
        const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_base);
        ulong st4 = ulong(p.k >> 2u);
        uint sub_blk = lane >> 1u;
        for (; blk + 15u < full_blks; blk += 16u) {
            float s = klearu_ue8m0_to_f32(s_row[blk + sub_blk]);
            uint ww = p4[(blk << 1u) + lane];
            ulong base_v4 = ulong((blk << 3u) + (lane << 2u));
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint q = 0u; q < 4u; ++q) {
                uint sh = q << 3u;
                float4 wf = klearu_q2_byte_to_f32x4(ww >> sh);
                ulong v = base_v4 + ulong(q);
                d0 += dot(klearu_bf16x4_to_f32x4(a4[v]), wf);
                if (m_rem > 1u) d1 += dot(klearu_bf16x4_to_f32x4(a4[st4 + v]), wf);
                if (m_rem > 2u) d2 += dot(klearu_bf16x4_to_f32x4(a4[2u * st4 + v]), wf);
                if (m_rem > 3u) d3 += dot(klearu_bf16x4_to_f32x4(a4[3u * st4 + v]), wf);
            }
            c0 = fma(d0, s, c0);
            if (m_rem > 1u) c1 = fma(d1, s, c1);
            if (m_rem > 2u) c2 = fma(d2, s, c2);
            if (m_rem > 3u) c3 = fma(d3, s, c3);
        }
    }
    for (; blk < scale_cols; ++blk) {
        uint col = (blk << 5u) + lane;
        if (col < p.k) {
            float s = klearu_ue8m0_to_f32(s_row[blk]);
            uint sh = (col & 3u) << 1u;
            uint code = (p_row[col >> 2u] >> sh) & 3u;
            float wv = KLEARU_Q2_LUT[code] * s;
            c0 = fma(klearu_bf16_to_f32(a_base[col]), wv, c0);
            if (m_rem > 1u) c1 = fma(klearu_bf16_to_f32(a_base[ulong(p.k) + col]), wv, c1);
            if (m_rem > 2u) c2 = fma(klearu_bf16_to_f32(a_base[2u * ulong(p.k) + col]), wv, c2);
            if (m_rem > 3u) c3 = fma(klearu_bf16_to_f32(a_base[3u * ulong(p.k) + col]), wv, c3);
        }
    }

    c0 = simd_sum(c0) * p.out_scale;
    if (m_rem > 1u) c1 = simd_sum(c1) * p.out_scale;
    if (m_rem > 2u) c2 = simd_sum(c2) * p.out_scale;
    if (m_rem > 3u) c3 = simd_sum(c3) * p.out_scale;

    if (lane == 0u) {
        ulong stride = ulong(p.n);
        ulong base_i = ulong(m_base) * stride + ulong(row_n);
        if (p.add_c != 0u) c0 += klearu_bf16_to_f32(out[base_i]);
        out[base_i] = klearu_f32_to_bf16(c0);
        if (m_rem > 1u) { ulong i = base_i + stride; if (p.add_c != 0u) c1 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c1); }
        if (m_rem > 2u) { ulong i = base_i + 2u * stride; if (p.add_c != 0u) c2 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c2); }
        if (m_rem > 3u) { ulong i = base_i + 3u * stride; if (p.add_c != 0u) c3 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c3); }
    }
}

// 22. Coalesced 32x32x32 `simdgroup_float8x8` Q2_UE8M0 GEMM (m > 8, prefill):
//     Grid: (ceil(n / 32), ceil(m / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_q2_ue8m0_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_q2 [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs[32][32];

    uint sg = tid >> 5u;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    uint r_load = tid >> 2u;
    uint c_load = (tid & 3u) << 3u;
    uint gm_base = tgid.y * 32u;
    uint gn_base = tgid.x * 32u;
    uint gm_l = gm_base + r_load;
    uint gn_l = gn_base + r_load;

    uint packed_cols = (p.k + 3u) >> 2u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    const device ushort* a_lrow = (gm_l < p.m) ? (a + ulong(gm_l) * ulong(p.k)) : nullptr;
    const device uchar*  p_lrow = (gn_l < p.n) ? (w_q2 + ulong(gn_l) * ulong(packed_cols)) : nullptr;
    const device uchar*  s_lrow = (gn_l < p.n) ? (scales_ue8m0 + ulong(gn_l) * ulong(scale_cols)) : nullptr;

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < scale_cols; ++blk) {
        uint k0 = blk << 5u;
        uint kc = k0 + c_load;
        if (a_lrow != nullptr && kc + 8u <= p.k && ((p.k & 7u) == 0u)) {
            const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a_lrow + kc);
            ushort4 v0 = a4[0]; ushort4 v1 = a4[1];
            As[r_load][c_load + 0u] = klearu_bf16_to_f32(v0.x);
            As[r_load][c_load + 1u] = klearu_bf16_to_f32(v0.y);
            As[r_load][c_load + 2u] = klearu_bf16_to_f32(v0.z);
            As[r_load][c_load + 3u] = klearu_bf16_to_f32(v0.w);
            As[r_load][c_load + 4u] = klearu_bf16_to_f32(v1.x);
            As[r_load][c_load + 5u] = klearu_bf16_to_f32(v1.y);
            As[r_load][c_load + 6u] = klearu_bf16_to_f32(v1.z);
            As[r_load][c_load + 7u] = klearu_bf16_to_f32(v1.w);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kc + j;
                As[r_load][c_load + j] = (a_lrow != nullptr && col < p.k)
                    ? klearu_bf16_to_f32(a_lrow[col]) : 0.0f;
            }
        }
        if (p_lrow != nullptr && kc + 8u <= p.k) {
            float s = klearu_ue8m0_to_f32(s_lrow[blk]);
            uchar b0 = p_lrow[kc >> 2u];
            uchar b1 = p_lrow[(kc >> 2u) + 1u];
            Bs[r_load][c_load + 0u] = KLEARU_Q2_LUT[b0 & 3u] * s;
            Bs[r_load][c_load + 1u] = KLEARU_Q2_LUT[(b0 >> 2u) & 3u] * s;
            Bs[r_load][c_load + 2u] = KLEARU_Q2_LUT[(b0 >> 4u) & 3u] * s;
            Bs[r_load][c_load + 3u] = KLEARU_Q2_LUT[(b0 >> 6u) & 3u] * s;
            Bs[r_load][c_load + 4u] = KLEARU_Q2_LUT[b1 & 3u] * s;
            Bs[r_load][c_load + 5u] = KLEARU_Q2_LUT[(b1 >> 2u) & 3u] * s;
            Bs[r_load][c_load + 6u] = KLEARU_Q2_LUT[(b1 >> 4u) & 3u] * s;
            Bs[r_load][c_load + 7u] = KLEARU_Q2_LUT[(b1 >> 6u) & 3u] * s;
        } else {
            float s = (s_lrow != nullptr) ? klearu_ue8m0_to_f32(s_lrow[blk]) : 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kc + j;
                Bs[r_load][c_load + j] = (p_lrow != nullptr && col < p.k)
                    ? KLEARU_Q2_LUT[(p_lrow[col >> 2u] >> ((col & 3u) << 1u)) & 3u] * s : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_r][ks],        32, ulong2(0, 0), false);
            simdgroup_load(ma1, &As[sg_r + 8u][ks],   32, ulong2(0, 0), false);
            simdgroup_load(mb0, &Bs[sg_c][ks],        32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[sg_c + 8u][ks],   32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc00, &As[sg_r][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc01, &As[sg_r][sg_c + 8u], 32, ulong2(0, 0), false);
    simdgroup_store(mc10, &As[sg_r + 8u][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc11, &As[sg_r + 8u][sg_c + 8u], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm_l < p.m) {
        ulong out_row = ulong(gm_l) * ulong(p.n);
        for (uint j = 0u; j < 8u; ++j) {
            uint gn = gn_base + c_load + j;
            if (gn < p.n) {
                float val = As[r_load][c_load + j] * p.out_scale;
                ulong idx = out_row + ulong(gn);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(out[idx]);
                out[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}

// ============================================================================
// 1.85-bpw 1.58-bit Ternary T158_UE8M0 Kernels (5 trits/byte + block-32 UE8M0)
//   Code `b in 0..243` encodes 5 base-3 trits `t[0..5] in {-1, 0, +1}`:
//     b = (t0+1) + 3*(t1+1) + 9*(t2+1) + 27*(t3+1) + 81*(t4+1)
//   Reconstruction value: `t[j] * KLEARU_T158_MAG * UE8M0(scale[col >> 5])`,
//   where `KLEARU_T158_MAG = 2.84375f` (optimal for DeepSeek-V4.1 E2M1 zero<=1.0).
// ============================================================================

constant float KLEARU_T158_MAG = 2.84375f;

inline void klearu_t158_unpack5(uchar b, thread float (&t)[5]) {
    uint v = uint(b);
    uint q0 = (v  * 171u) >> 9u; t[0] = float(int(v  - q0 * 3u) - 1);
    uint q1 = (q0 * 171u) >> 9u; t[1] = float(int(q0 - q1 * 3u) - 1);
    uint q2 = (q1 * 171u) >> 9u; t[2] = float(int(q1 - q2 * 3u) - 1);
    uint q3 = (q2 * 171u) >> 9u; t[3] = float(int(q2 - q3 * 3u) - 1);
    t[4] = float(int(q3) - 1);
}

inline float klearu_t158_trit_at(uchar b, uint rem) {
    uint v = uint(b);
    if (rem == 1u) v = (v * 171u) >> 9u;
    else if (rem == 2u) { v = (v * 171u) >> 9u; v = (v * 171u) >> 9u; }
    else if (rem == 3u) { v = (v * 171u) >> 9u; v = (v * 171u) >> 9u; v = (v * 171u) >> 9u; }
    else if (rem == 4u) { v = (v * 171u) >> 9u; v = (v * 171u) >> 9u; v = (v * 171u) >> 9u; v = (v * 171u) >> 9u; }
    uint q = (v * 171u) >> 9u;
    return float(int(v - q * 3u) - 1);
}

// 23. Peak-Bandwidth Coalesced 1.85-bpw T158_UE8M0 GEMV (m == 1, 2 rows/simdgroup, scalar-register):
//     Grid: (ceil(n / 16), 1, 1), Threadgroup: (256, 1, 1).
kernel void gemv_t158_ue8m0_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_t158 [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint packed_cols = (p.k + 4u) / 5u;
    uint scale_cols  = (p.k + 31u) >> 5u;

    uint row_m = tgid.y;
    uint row_n0 = tgid.x * 16u + sg * 2u;
    if (row_m >= p.m || row_n0 >= p.n) return;
    uint row_n1 = row_n0 + 1u;
    bool has_r1 = (row_n1 < p.n);
    uint safe_r1 = has_r1 ? row_n1 : row_n0;

    const device ushort* a_row = a + ulong(row_m) * ulong(p.k);
    const device uchar* p_row0 = w_t158 + ulong(row_n0) * ulong(packed_cols);
    const device uchar* p_row1 = w_t158 + ulong(safe_r1) * ulong(packed_cols);
    const device uchar* s_row0 = scales_ue8m0 + ulong(row_n0) * ulong(scale_cols);
    const device uchar* s_row1 = scales_ue8m0 + ulong(safe_r1) * ulong(scale_cols);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint bi = lane; bi < packed_cols; bi += 32u) {
        uint col0 = bi * 5u;
        uint v0 = uint(p_row0[bi]);
        uint q00 = (v0  * 171u) >> 9u; float t00 = float(int(v0  - q00 * 3u) - 1);
        uint q01 = (q00 * 171u) >> 9u; float t01 = float(int(q00 - q01 * 3u) - 1);
        uint q02 = (q01 * 171u) >> 9u; float t02 = float(int(q01 - q02 * 3u) - 1);
        uint q03 = (q02 * 171u) >> 9u; float t03 = float(int(q02 - q03 * 3u) - 1);
        float t04 = float(int(q03) - 1);

        uint v1 = uint(p_row1[bi]);
        uint q10 = (v1  * 171u) >> 9u; float t10 = float(int(v1  - q10 * 3u) - 1);
        uint q11 = (q10 * 171u) >> 9u; float t11 = float(int(q10 - q11 * 3u) - 1);
        uint q12 = (q11 * 171u) >> 9u; float t12 = float(int(q11 - q12 * 3u) - 1);
        uint q13 = (q12 * 171u) >> 9u; float t13 = float(int(q12 - q13 * 3u) - 1);
        float t14 = float(int(q13) - 1);

        uint b_lo = col0 >> 5u;
        uint b_hi = (col0 + 4u) >> 5u;
        if (col0 + 5u <= p.k && b_lo == b_hi) {
            float a0 = klearu_bf16_to_f32(a_row[col0 + 0u]);
            float a1 = klearu_bf16_to_f32(a_row[col0 + 1u]);
            float a2 = klearu_bf16_to_f32(a_row[col0 + 2u]);
            float a3 = klearu_bf16_to_f32(a_row[col0 + 3u]);
            float a4 = klearu_bf16_to_f32(a_row[col0 + 4u]);
            float d0 = fma(a4, t04, fma(a3, t03, fma(a2, t02, fma(a1, t01, a0 * t00))));
            float d1 = fma(a4, t14, fma(a3, t13, fma(a2, t12, fma(a1, t11, a0 * t10))));
            acc0 = fma(d0, klearu_ue8m0_to_f32(s_row0[b_lo]), acc0);
            acc1 = fma(d1, klearu_ue8m0_to_f32(s_row1[b_lo]), acc1);
        } else {
            float s0_lo = klearu_ue8m0_to_f32(s_row0[b_lo]);
            float s1_lo = klearu_ue8m0_to_f32(s_row1[b_lo]);
            float s0_hi = (b_hi < scale_cols && b_hi != b_lo) ? klearu_ue8m0_to_f32(s_row0[b_hi]) : s0_lo;
            float s1_hi = (b_hi < scale_cols && b_hi != b_lo) ? klearu_ue8m0_to_f32(s_row1[b_hi]) : s1_lo;
            float ts0[5] = { t00, t01, t02, t03, t04 };
            float ts1[5] = { t10, t11, t12, t13, t14 };
            for (uint j = 0u; j < 5u; ++j) {
                uint c = col0 + j;
                if (c < p.k) {
                    float av = klearu_bf16_to_f32(a_row[c]);
                    bool in_lo = ((c >> 5u) == b_lo);
                    acc0 = fma(av, ts0[j] * (in_lo ? s0_lo : s0_hi), acc0);
                    acc1 = fma(av, ts1[j] * (in_lo ? s1_lo : s1_hi), acc1);
                }
            }
        }
    }
    float total_scale = KLEARU_T158_MAG * p.out_scale;
    acc0 = simd_sum(acc0) * total_scale;
    acc1 = simd_sum(acc1) * total_scale;
    if (lane == 0u) {
        ulong base_out = ulong(row_m) * ulong(p.n);
        if (p.add_c != 0u) acc0 += klearu_bf16_to_f32(out[base_out + ulong(row_n0)]);
        out[base_out + ulong(row_n0)] = klearu_f32_to_bf16(acc0);
        if (has_r1) {
            if (p.add_c != 0u) acc1 += klearu_bf16_to_f32(out[base_out + ulong(row_n1)]);
            out[base_out + ulong(row_n1)] = klearu_f32_to_bf16(acc1);
        }
    }
}

// 24. 1-Launch Fused 1.85-bpw T158_UE8M0 Gate + Up + Clamped SwiGLU (`1 <= m <= 8`, m_tile = 4):
//     Dedicated branch-free scalar-register `m_rem == 1u` fast path (~75% of DSpark verify experts!).
//     Grid: (ceil(n / 8), ceil(m / 4), 1), Threadgroup: (256, 1, 1).
kernel void gemv_t158_ue8m0_gate_up_swiglu_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* wg_t158 [[buffer(1)]],
    const device uchar* sg_ue8m0 [[buffer(2)]],
    const device uchar* wu_t158 [[buffer(3)]],
    const device uchar* su_ue8m0 [[buffer(4)]],
    device ushort* out [[buffer(5)]],
    constant MxFp4GateUpParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint m_base = tgid.y * 4u;
    if (row_n >= p.n || m_base >= p.m) return;
    uint m_rem = min(4u, p.m - m_base);

    uint packed_cols = (p.k + 4u) / 5u;
    uint scale_cols  = (p.k + 31u) >> 5u;

    const device uchar* pg_row = wg_t158  + ulong(row_n) * ulong(packed_cols);
    const device uchar* sg_row = sg_ue8m0 + ulong(row_n) * ulong(scale_cols);
    const device uchar* pu_row = wu_t158  + ulong(row_n) * ulong(packed_cols);
    const device uchar* su_row = su_ue8m0 + ulong(row_n) * ulong(scale_cols);
    const device ushort* a_base = a + ulong(m_base) * ulong(p.k);

    // Dedicated zero-branch single-token fast path (m == 1: ~75% of all active experts!).
    if (m_rem == 1u) {
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint bi = lane; bi < packed_cols; bi += 32u) {
            uint col0 = bi * 5u;
            uint vg = uint(pg_row[bi]);
            uint qg0 = (vg  * 171u) >> 9u; float tg0 = float(int(vg  - qg0 * 3u) - 1);
            uint qg1 = (qg0 * 171u) >> 9u; float tg1 = float(int(qg0 - qg1 * 3u) - 1);
            uint qg2 = (qg1 * 171u) >> 9u; float tg2 = float(int(qg1 - qg2 * 3u) - 1);
            uint qg3 = (qg2 * 171u) >> 9u; float tg3 = float(int(qg2 - qg3 * 3u) - 1);
            float tg4 = float(int(qg3) - 1);

            uint vu = uint(pu_row[bi]);
            uint qu0 = (vu  * 171u) >> 9u; float tu0 = float(int(vu  - qu0 * 3u) - 1);
            uint qu1 = (qu0 * 171u) >> 9u; float tu1 = float(int(qu0 - qu1 * 3u) - 1);
            uint qu2 = (qu1 * 171u) >> 9u; float tu2 = float(int(qu1 - qu2 * 3u) - 1);
            uint qu3 = (qu2 * 171u) >> 9u; float tu3 = float(int(qu2 - qu3 * 3u) - 1);
            float tu4 = float(int(qu3) - 1);

            uint b_lo = col0 >> 5u;
            uint b_hi = (col0 + 4u) >> 5u;
            if (col0 + 5u <= p.k && b_lo == b_hi) {
                float a0 = klearu_bf16_to_f32(a_base[col0 + 0u]);
                float a1 = klearu_bf16_to_f32(a_base[col0 + 1u]);
                float a2 = klearu_bf16_to_f32(a_base[col0 + 2u]);
                float a3 = klearu_bf16_to_f32(a_base[col0 + 3u]);
                float a4 = klearu_bf16_to_f32(a_base[col0 + 4u]);
                float dg = fma(a4, tg4, fma(a3, tg3, fma(a2, tg2, fma(a1, tg1, a0 * tg0))));
                float du = fma(a4, tu4, fma(a3, tu3, fma(a2, tu2, fma(a1, tu1, a0 * tu0))));
                acc_g = fma(dg, klearu_ue8m0_to_f32(sg_row[b_lo]), acc_g);
                acc_u = fma(du, klearu_ue8m0_to_f32(su_row[b_lo]), acc_u);
            } else {
                float sg_lo = klearu_ue8m0_to_f32(sg_row[b_lo]);
                float su_lo = klearu_ue8m0_to_f32(su_row[b_lo]);
                float sg_hi = (b_hi < scale_cols && b_hi != b_lo) ? klearu_ue8m0_to_f32(sg_row[b_hi]) : sg_lo;
                float su_hi = (b_hi < scale_cols && b_hi != b_lo) ? klearu_ue8m0_to_f32(su_row[b_hi]) : su_lo;
                float tg[5] = { tg0, tg1, tg2, tg3, tg4 };
                float tu[5] = { tu0, tu1, tu2, tu3, tu4 };
                for (uint j = 0u; j < 5u; ++j) {
                    uint c = col0 + j;
                    if (c < p.k) {
                        bool in_lo = ((c >> 5u) == b_lo);
                        float av = klearu_bf16_to_f32(a_base[c]);
                        acc_g = fma(av, tg[j] * (in_lo ? sg_lo : sg_hi), acc_g);
                        acc_u = fma(av, tu[j] * (in_lo ? su_lo : su_hi), acc_u);
                    }
                }
            }
        }
        acc_g = simd_sum(acc_g) * KLEARU_T158_MAG;
        acc_u = simd_sum(acc_u) * KLEARU_T158_MAG;
        if (lane == 0u) {
            if (p.limit > 0.0f) {
                acc_g = min(acc_g, p.limit);
                acc_u = clamp(acc_u, -p.limit, p.limit);
            }
            out[ulong(m_base) * ulong(p.n) + ulong(row_n)] =
                klearu_f32_to_bf16((acc_g * klearu_sigmoid_f32(acc_g)) * acc_u);
        }
        return;
    }

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (uint bi = lane; bi < packed_cols; bi += 32u) {
        uint col0 = bi * 5u;
        float tg[5];
        float tu[5];
        klearu_t158_unpack5(pg_row[bi], tg);
        klearu_t158_unpack5(pu_row[bi], tu);
        uint b_lo = col0 >> 5u;
        uint b_hi = (col0 + 4u) >> 5u;
        if (col0 + 5u <= p.k && b_lo == b_hi) {
            float sg_v = klearu_ue8m0_to_f32(sg_row[b_lo]);
            float su_v = klearu_ue8m0_to_f32(su_row[b_lo]);
            float dg0 = 0.0f, du0 = 0.0f;
            float dg1 = 0.0f, du1 = 0.0f;
            float dg2 = 0.0f, du2 = 0.0f;
            float dg3 = 0.0f, du3 = 0.0f;
            for (uint j = 0u; j < 5u; ++j) {
                uint c = col0 + j;
                float av0 = klearu_bf16_to_f32(a_base[c]);
                dg0 = fma(av0, tg[j], dg0);
                du0 = fma(av0, tu[j], du0);
                if (m_rem > 1u) {
                    float av1 = klearu_bf16_to_f32(a_base[ulong(p.k) + c]);
                    dg1 = fma(av1, tg[j], dg1);
                    du1 = fma(av1, tu[j], du1);
                }
                if (m_rem > 2u) {
                    float av2 = klearu_bf16_to_f32(a_base[2u * ulong(p.k) + c]);
                    dg2 = fma(av2, tg[j], dg2);
                    du2 = fma(av2, tu[j], du2);
                }
                if (m_rem > 3u) {
                    float av3 = klearu_bf16_to_f32(a_base[3u * ulong(p.k) + c]);
                    dg3 = fma(av3, tg[j], dg3);
                    du3 = fma(av3, tu[j], du3);
                }
            }
            g0 = fma(dg0, sg_v, g0); u0 = fma(du0, su_v, u0);
            if (m_rem > 1u) { g1 = fma(dg1, sg_v, g1); u1 = fma(du1, su_v, u1); }
            if (m_rem > 2u) { g2 = fma(dg2, sg_v, g2); u2 = fma(du2, su_v, u2); }
            if (m_rem > 3u) { g3 = fma(dg3, sg_v, g3); u3 = fma(du3, su_v, u3); }
        } else {
            float sg_lo = klearu_ue8m0_to_f32(sg_row[b_lo]);
            float su_lo = klearu_ue8m0_to_f32(su_row[b_lo]);
            float sg_hi = (b_hi < scale_cols && b_hi != b_lo) ? klearu_ue8m0_to_f32(sg_row[b_hi]) : sg_lo;
            float su_hi = (b_hi < scale_cols && b_hi != b_lo) ? klearu_ue8m0_to_f32(su_row[b_hi]) : su_lo;
            for (uint j = 0u; j < 5u; ++j) {
                uint c = col0 + j;
                if (c < p.k) {
                    bool in_lo = ((c >> 5u) == b_lo);
                    float wg_v = tg[j] * (in_lo ? sg_lo : sg_hi);
                    float wu_v = tu[j] * (in_lo ? su_lo : su_hi);
                    float av0 = klearu_bf16_to_f32(a_base[c]);
                    g0 = fma(av0, wg_v, g0); u0 = fma(av0, wu_v, u0);
                    if (m_rem > 1u) { float av1 = klearu_bf16_to_f32(a_base[ulong(p.k) + c]); g1 = fma(av1, wg_v, g1); u1 = fma(av1, wu_v, u1); }
                    if (m_rem > 2u) { float av2 = klearu_bf16_to_f32(a_base[2u * ulong(p.k) + c]); g2 = fma(av2, wg_v, g2); u2 = fma(av2, wu_v, u2); }
                    if (m_rem > 3u) { float av3 = klearu_bf16_to_f32(a_base[3u * ulong(p.k) + c]); g3 = fma(av3, wg_v, g3); u3 = fma(av3, wu_v, u3); }
                }
            }
        }
    }

    g0 = simd_sum(g0) * KLEARU_T158_MAG; u0 = simd_sum(u0) * KLEARU_T158_MAG;
    if (m_rem > 1u) { g1 = simd_sum(g1) * KLEARU_T158_MAG; u1 = simd_sum(u1) * KLEARU_T158_MAG; }
    if (m_rem > 2u) { g2 = simd_sum(g2) * KLEARU_T158_MAG; u2 = simd_sum(u2) * KLEARU_T158_MAG; }
    if (m_rem > 3u) { g3 = simd_sum(g3) * KLEARU_T158_MAG; u3 = simd_sum(u3) * KLEARU_T158_MAG; }

    if (lane == 0u) {
        ulong stride = ulong(p.n);
        ulong base_i = ulong(m_base) * stride + ulong(row_n);
        #define KLEARU_STORE_T158_SWIGLU(G, U, IDX) \
            do { \
                float gv = (G), uv = (U); \
                if (p.limit > 0.0f) { gv = min(gv, p.limit); uv = clamp(uv, -p.limit, p.limit); } \
                out[(IDX)] = klearu_f32_to_bf16((gv * klearu_sigmoid_f32(gv)) * uv); \
            } while (0)
        KLEARU_STORE_T158_SWIGLU(g0, u0, base_i);
        if (m_rem > 1u) KLEARU_STORE_T158_SWIGLU(g1, u1, base_i + stride);
        if (m_rem > 2u) KLEARU_STORE_T158_SWIGLU(g2, u2, base_i + 2u * stride);
        if (m_rem > 3u) KLEARU_STORE_T158_SWIGLU(g3, u3, base_i + 3u * stride);
        #undef KLEARU_STORE_T158_SWIGLU
    }
}

// 25. Register-Tiled 1.85-bpw T158_UE8M0 GEMV (2 <= m <= 8, m_tile = 4):
//     Grid: (ceil(n / 8), ceil(m / 4), 1), Threadgroup: (256, 1, 1).
kernel void gemm_t158_ue8m0_nt_bf16_m8(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_t158 [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row_n = tgid.x * 8u + sg;
    uint m_base = tgid.y * 4u;
    if (row_n >= p.n || m_base >= p.m) return;
    uint m_rem = min(4u, p.m - m_base);

    uint packed_cols = (p.k + 4u) / 5u;
    uint scale_cols  = (p.k + 31u) >> 5u;

    const device uchar* p_row = w_t158 + ulong(row_n) * ulong(packed_cols);
    const device uchar* s_row = scales_ue8m0 + ulong(row_n) * ulong(scale_cols);
    const device ushort* a_base = a + ulong(m_base) * ulong(p.k);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint bi = lane; bi < packed_cols; bi += 32u) {
        uint col0 = bi * 5u;
        float t[5];
        klearu_t158_unpack5(p_row[bi], t);
        uint b_lo = col0 >> 5u;
        uint b_hi = (col0 + 4u) >> 5u;
        if (col0 + 5u <= p.k && b_lo == b_hi) {
            float s = klearu_ue8m0_to_f32(s_row[b_lo]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint j = 0u; j < 5u; ++j) {
                uint c = col0 + j;
                d0 = fma(klearu_bf16_to_f32(a_base[c]), t[j], d0);
                if (m_rem > 1u) d1 = fma(klearu_bf16_to_f32(a_base[ulong(p.k) + c]), t[j], d1);
                if (m_rem > 2u) d2 = fma(klearu_bf16_to_f32(a_base[2u * ulong(p.k) + c]), t[j], d2);
                if (m_rem > 3u) d3 = fma(klearu_bf16_to_f32(a_base[3u * ulong(p.k) + c]), t[j], d3);
            }
            c0 = fma(d0, s, c0);
            if (m_rem > 1u) c1 = fma(d1, s, c1);
            if (m_rem > 2u) c2 = fma(d2, s, c2);
            if (m_rem > 3u) c3 = fma(d3, s, c3);
        } else {
            float s_lo = klearu_ue8m0_to_f32(s_row[b_lo]);
            float s_hi = (b_hi < scale_cols && b_hi != b_lo) ? klearu_ue8m0_to_f32(s_row[b_hi]) : s_lo;
            for (uint j = 0u; j < 5u; ++j) {
                uint c = col0 + j;
                if (c < p.k) {
                    float wv = t[j] * (((c >> 5u) == b_lo) ? s_lo : s_hi);
                    c0 = fma(klearu_bf16_to_f32(a_base[c]), wv, c0);
                    if (m_rem > 1u) c1 = fma(klearu_bf16_to_f32(a_base[ulong(p.k) + c]), wv, c1);
                    if (m_rem > 2u) c2 = fma(klearu_bf16_to_f32(a_base[2u * ulong(p.k) + c]), wv, c2);
                    if (m_rem > 3u) c3 = fma(klearu_bf16_to_f32(a_base[3u * ulong(p.k) + c]), wv, c3);
                }
            }
        }
    }

    float total_scale = KLEARU_T158_MAG * p.out_scale;
    c0 = simd_sum(c0) * total_scale;
    if (m_rem > 1u) c1 = simd_sum(c1) * total_scale;
    if (m_rem > 2u) c2 = simd_sum(c2) * total_scale;
    if (m_rem > 3u) c3 = simd_sum(c3) * total_scale;

    if (lane == 0u) {
        ulong stride = ulong(p.n);
        ulong base_i = ulong(m_base) * stride + ulong(row_n);
        if (p.add_c != 0u) c0 += klearu_bf16_to_f32(out[base_i]);
        out[base_i] = klearu_f32_to_bf16(c0);
        if (m_rem > 1u) { ulong i = base_i + stride; if (p.add_c != 0u) c1 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c1); }
        if (m_rem > 2u) { ulong i = base_i + 2u * stride; if (p.add_c != 0u) c2 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c2); }
        if (m_rem > 3u) { ulong i = base_i + 3u * stride; if (p.add_c != 0u) c3 += klearu_bf16_to_f32(out[i]); out[i] = klearu_f32_to_bf16(c3); }
    }
}

// 26. Coalesced 32x32x32 `simdgroup_float8x8` T158_UE8M0 GEMM (m > 8, prefill):
//     Grid: (ceil(n / 32), ceil(m / 32), 1), Threadgroup: (128, 1, 1).
kernel void gemm_t158_ue8m0_nt_bf16(
    const device ushort* a [[buffer(0)]],
    const device uchar* w_t158 [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MxFp4GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float As[32][32];
    threadgroup float Bs[32][32];

    uint sg = tid >> 5u;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    uint r_load = tid >> 2u;
    uint c_load = (tid & 3u) << 3u;
    uint gm_base = tgid.y * 32u;
    uint gn_base = tgid.x * 32u;
    uint gm_l = gm_base + r_load;
    uint gn_l = gn_base + r_load;

    uint packed_cols = (p.k + 4u) / 5u;
    uint scale_cols  = (p.k + 31u) >> 5u;
    const device ushort* a_lrow = (gm_l < p.m) ? (a + ulong(gm_l) * ulong(p.k)) : nullptr;
    const device uchar*  p_lrow = (gn_l < p.n) ? (w_t158 + ulong(gn_l) * ulong(packed_cols)) : nullptr;
    const device uchar*  s_lrow = (gn_l < p.n) ? (scales_ue8m0 + ulong(gn_l) * ulong(scale_cols)) : nullptr;

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < scale_cols; ++blk) {
        uint k0 = blk << 5u;
        uint kc = k0 + c_load;
        for (uint j = 0u; j < 8u; ++j) {
            uint col = kc + j;
            As[r_load][c_load + j] = (a_lrow != nullptr && col < p.k)
                ? klearu_bf16_to_f32(a_lrow[col]) : 0.0f;
        }
        float s = (s_lrow != nullptr) ? (klearu_ue8m0_to_f32(s_lrow[blk]) * KLEARU_T158_MAG) : 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            uint col = kc + j;
            if (p_lrow != nullptr && col < p.k) {
                uint bi = col / 5u;
                uint rem = col - bi * 5u;
                Bs[r_load][c_load + j] = klearu_t158_trit_at(p_lrow[bi], rem) * s;
            } else {
                Bs[r_load][c_load + j] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[sg_r][ks],        32, ulong2(0, 0), false);
            simdgroup_load(ma1, &As[sg_r + 8u][ks],   32, ulong2(0, 0), false);
            simdgroup_load(mb0, &Bs[sg_c][ks],        32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[sg_c + 8u][ks],   32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc00, &As[sg_r][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc01, &As[sg_r][sg_c + 8u], 32, ulong2(0, 0), false);
    simdgroup_store(mc10, &As[sg_r + 8u][sg_c], 32, ulong2(0, 0), false);
    simdgroup_store(mc11, &As[sg_r + 8u][sg_c + 8u], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm_l < p.m) {
        ulong out_row = ulong(gm_l) * ulong(p.n);
        for (uint j = 0u; j < 8u; ++j) {
            uint gn = gn_base + c_load + j;
            if (gn < p.n) {
                float val = As[r_load][c_load + j] * p.out_scale;
                ulong idx = out_row + ulong(gn);
                if (p.add_c != 0u) val += klearu_bf16_to_f32(out[idx]);
                out[idx] = klearu_f32_to_bf16(val);
            }
        }
    }
}
