// ============================================================================
// Klearu Exotic CUDA Common Helpers (`exotic_common.cuh`)
//   - Self-contained header compatible with:
//       1. `nvcc` via `#include "exotic_common.cuh"`
//       2. NVRTC inline concatenation with ZERO `-I` include paths
//       3. Pure-CPU C++17 syntax & numerical parity verification
//   - Bit-exact IEEE-754 BF16 / FP16 <-> FP32 conversion helpers
//   - Zero-LUT Extended Binary Golay G_24 & Leech Lambda_24 unpackers
//   - CUDA warp-32 & block reductions + complex radix-2 FFT primitives
// ============================================================================

#ifndef KLEARU_EXOTIC_CUDA_COMMON_CUH
#define KLEARU_EXOTIC_CUDA_COMMON_CUH

#if defined(__CUDACC_RTC__)
typedef unsigned char      uint8_t;
typedef signed char        int8_t;
typedef unsigned short     uint16_t;
typedef short              int16_t;
typedef unsigned int       uint32_t;
typedef int                int32_t;
typedef unsigned long long uint64_t;
typedef long long          int64_t;
#else
#include <stdint.h>
#include <math.h>
#endif

// ----------------------------------------------------------------------------
// Portable Low-Level Bitcast, Math, and Integer Utilities
// ----------------------------------------------------------------------------

__device__ __forceinline__ float klearu_uint_as_float(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    return __uint_as_float(u);
#else
    union {
        uint32_t u;
        float    f;
    } v;
    v.u = u;
    return v.f;
#endif
}

__device__ __forceinline__ uint32_t klearu_float_as_uint(float f) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    return __float_as_uint(f);
#else
    union {
        float    f;
        uint32_t u;
    } v;
    v.f = f;
    return v.u;
#endif
}

__device__ __forceinline__ float klearu_neg_inf(void) {
    return klearu_uint_as_float(0xFF800000u);
}

__device__ __forceinline__ bool klearu_isfinite(float f) {
    return (klearu_float_as_uint(f) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ uint32_t klearu_popc(uint32_t x) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    return (uint32_t)__popc(x);
#elif defined(__clang__) || defined(__GNUC__)
    return (uint32_t)__builtin_popcount(x);
#else
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
#endif
}

__device__ __forceinline__ uint32_t klearu_min_u32(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ int32_t klearu_max_i32(int32_t a, int32_t b) {
    return (a > b) ? a : b;
}

__device__ __forceinline__ int32_t klearu_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

__device__ __forceinline__ float klearu_clamp_f32(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

// ----------------------------------------------------------------------------
// Exact IEEE-754 BF16 <-> FP32 & FP16 -> FP32 Conversions (Headerless)
// ----------------------------------------------------------------------------

// Exact BF16 -> FP32 bit shift (preserves +/-0, subnormals, +/-Inf, NaN).
__device__ __forceinline__ float klearu_bf16_to_f32(uint16_t h) {
    return klearu_uint_as_float((uint32_t)h << 16u);
}

// Exact IEEE-754 FP32 -> BF16 round-to-nearest-even with NaN preservation.
// Matches `half::bf16::from_f32` and hardware `cvt.rn.bf16.f32` bit-for-bit.
__device__ __forceinline__ uint16_t klearu_f32_to_bf16(float f) {
    const uint32_t u = klearu_float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // Quiet NaN: preserve sign and upper payload, guarantee quiet bit is set
        // so signaling NaNs with low-16-bit payloads never collapse into +/-Inf.
        return (uint16_t)((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16u);
}

// Exact IEEE-754 binary16 (FP16) -> binary32 (FP32) conversion including
// signed zero, all 2046 subnormals, normals, +/-Inf, and quieted NaNs.
__device__ __forceinline__ float klearu_fp16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    const uint32_t exp  = ((uint32_t)h >> 10u) & 0x1Fu;
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) {
            return klearu_uint_as_float(sign);
        }
        // Exact subnormal value: (-1)^sign * mant * 2^-24 (zero rounding error).
        const float sub = (float)mant * klearu_uint_as_float(0x33800000u);
        return klearu_uint_as_float(sign | klearu_float_as_uint(sub));
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return klearu_uint_as_float(sign | 0x7F800000u);
        }
        return klearu_uint_as_float(sign | 0x7FC00000u | (mant << 13u));
    }
    return klearu_uint_as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

// ----------------------------------------------------------------------------
// Zero-LUT Extended Binary Golay G_24 & Leech Lambda_24 Unpackers
//   - Matches `klearu_accel::leech::GOLAY_G_ROWS` and `ContiguousLeechWeightStore`
//     bit-for-bit (48 bytes in __constant__ memory, zero lookup tables).
// ----------------------------------------------------------------------------

static __constant__ uint32_t GOLAY_G_ROWS[12] = {
    0x00DC5001u, 0x00B8B002u, 0x00F16004u, 0x00E2D008u,
    0x00C5B010u, 0x008B7020u, 0x0096E040u, 0x00ADC080u,
    0x00DB8100u, 0x00B71200u, 0x00EE2400u, 0x007FF800u
};

__device__ __forceinline__ uint32_t leech_golay_encode(uint32_t msg12) {
    uint32_t cw = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 12u; ++i) {
        const uint32_t mask = 0u - ((msg12 >> i) & 1u);
        cw ^= (GOLAY_G_ROWS[i] & mask);
    }
    return cw;
}

__device__ __forceinline__ uint64_t leech_read_u64_le(const uint8_t* p) {
    const uint32_t lo = (uint32_t)p[0]
                      | ((uint32_t)p[1] << 8u)
                      | ((uint32_t)p[2] << 16u)
                      | ((uint32_t)p[3] << 24u);
    const uint32_t hi = (uint32_t)p[4]
                      | ((uint32_t)p[5] << 8u)
                      | ((uint32_t)p[6] << 16u)
                      | ((uint32_t)p[7] << 24u);
    return (uint64_t)lo | ((uint64_t)hi << 32u);
}

__device__ __forceinline__ uint64_t leech_unpack_block_word(
    const uint8_t* grp_codes,
    uint32_t blk,
    uint32_t is_2_5
) {
    if (is_2_5 == 0u) {
        const uint8_t* pair_ptr = grp_codes + (blk >> 1u) * 9u;
        const uint64_t lo64 = leech_read_u64_le(pair_ptr);
        return ((blk & 1u) == 0u)
            ? (lo64 & 0xFFFFFFFFFULL)
            : ((lo64 >> 36u) | ((uint64_t)pair_ptr[8] << 28u));
    } else {
        const uint8_t* pair_ptr = grp_codes + (blk >> 1u) * 15u;
        return ((blk & 1u) == 0u)
            ? (leech_read_u64_le(pair_ptr) & 0x0FFFFFFFFFFFFFFFULL)
            : (leech_read_u64_le(pair_ptr + 7u) >> 4u);
    }
}

// ----------------------------------------------------------------------------
// CUDA Warp-32 and Block Reductions (supports any multiple-of-32 blockDim.x <= 1024)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// Block-wide sum reduction over `blockDim.x` threads (multiple of 32, <= 1024).
// `partial` must point to at least 32 floats in `__shared__` memory.
// Includes trailing `__syncthreads()` so back-to-back calls in loops are race-free.
__device__ __forceinline__ float block_reduce_sum(float v, float* partial) {
    const uint32_t tid       = threadIdx.x;
    const uint32_t lane      = tid & 31u;
    const uint32_t warp      = tid >> 5u;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5u;

    v = warp_reduce_sum(v);
    if (lane == 0u) {
        partial[warp] = v;
    }
    __syncthreads();

    if (warp == 0u) {
        float t = (lane < num_warps) ? partial[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0u) {
            partial[0] = t;
        }
    }
    __syncthreads();
    const float res = partial[0];
    __syncthreads();
    return res;
}

// Block-wide max reduction over `blockDim.x` threads (multiple of 32, <= 1024).
// `partial` must point to at least 32 floats in `__shared__` memory.
// Includes trailing `__syncthreads()` so back-to-back calls in loops are race-free.
__device__ __forceinline__ float block_reduce_max(float v, float* partial) {
    const uint32_t tid       = threadIdx.x;
    const uint32_t lane      = tid & 31u;
    const uint32_t warp      = tid >> 5u;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5u;

    v = warp_reduce_max(v);
    if (lane == 0u) {
        partial[warp] = v;
    }
    __syncthreads();

    if (warp == 0u) {
        float t = (lane < num_warps) ? partial[lane] : klearu_neg_inf();
        t = warp_reduce_max(t);
        if (lane == 0u) {
            partial[0] = t;
        }
    }
    __syncthreads();
    const float res = partial[0];
    __syncthreads();
    return res;
}

// ----------------------------------------------------------------------------
// Complex `float2` Helpers & Shared-Memory Radix-2 FFT for LDR Operators
// ----------------------------------------------------------------------------

__device__ __forceinline__ float2 ldr_cadd(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 ldr_csub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 ldr_cscale(float2 a, float s) {
    return make_float2(a.x * s, a.y * s);
}

__device__ __forceinline__ float2 ldr_cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ uint32_t ldr_bit_reverse(uint32_t x, uint32_t log2_n) {
    uint32_t r = 0u;
    for (uint32_t b = 0u; b < log2_n; ++b) {
        r = (r << 1u) | ((x >> b) & 1u);
    }
    return r;
}

__device__ __forceinline__ void ldr_block_fft(
    float2* work,
    uint32_t n,
    uint32_t log2_n,
    uint32_t tid,
    uint32_t tpg,
    bool inverse
) {
    const uint32_t half_n = n >> 1u;
    const float sign = inverse ? 2.0f : -2.0f;
    for (uint32_t s = 0u; s < log2_n; ++s) {
        const uint32_t half_len = 1u << s;
        const uint32_t len      = half_len << 1u;
        for (uint32_t bf = tid; bf < half_n; bf += tpg) {
            const uint32_t grp  = bf >> s;
            const uint32_t k    = bf & (half_len - 1u);
            const uint32_t idx0 = (grp << (s + 1u)) + k;
            const uint32_t idx1 = idx0 + half_len;
            const float angle = sign * 3.14159265358979323846f * (float)k / (float)len;
            const float2 tw = make_float2(cosf(angle), sinf(angle));
            const float2 u  = work[idx0];
            const float2 v  = work[idx1];
            const float2 t  = ldr_cmul(v, tw);
            work[idx0] = ldr_cadd(u, t);
            work[idx1] = ldr_csub(u, t);
        }
        __syncthreads();
    }
    if (inverse) {
        const float inv_n = 1.0f / (float)n;
        for (uint32_t idx = tid; idx < n; idx += tpg) {
            work[idx] = ldr_cscale(work[idx], inv_n);
        }
        __syncthreads();
    }
}

#endif // KLEARU_EXOTIC_CUDA_COMMON_CUH
