// ============================================================================
// Klearu Exotic AMD HIP / ROCm Common Helpers (`exotic_common.hpp`)
//   - Self-contained header compatible with:
//       1. `hipcc` via `#include "exotic_common.hpp"`
//       2. HIPRTC inline concatenation with ZERO external `#include`s
//       3. Pure-CPU C++17 syntax & bit-parity verification (Wave32 & Wave64)
//   - True dual-wavefront support:
//       * AMD CDNA (Wave64: MI100 / MI210 / MI250X / MI300X / MI325X)
//       * AMD RDNA (Wave32: RX 6000 / 7000 / 9000)
//   - Bit-exact IEEE-754 BF16 / FP16 <-> FP32 conversion helpers
//   - Zero-LUT Extended Binary Golay G_24 & Leech Lambda_24 unpackers
//   - Width-32 sub-wave & full-wavefront block reductions + radix-2 FFT
// ============================================================================

#ifndef KLEARU_EXOTIC_HIP_COMMON_HPP
#define KLEARU_EXOTIC_HIP_COMMON_HPP

#if defined(__HIPCC__) && !defined(__HIPCC_RTC__)
#include <hip/hip_runtime.h>
#include <stdint.h>
#elif defined(__HIPCC_RTC__)
// Zero external #include's under HIPRTC.
// Prefer compiler width macros so typedefs match LP64/LLP64 even when ROCm's
// HIPRTC preamble already declares fixed-width integer types.
#ifdef __UINT8_TYPE__
typedef __UINT8_TYPE__  uint8_t;
#else
typedef unsigned char   uint8_t;
#endif
#ifdef __INT8_TYPE__
typedef __INT8_TYPE__   int8_t;
#else
typedef signed char     int8_t;
#endif
#ifdef __UINT16_TYPE__
typedef __UINT16_TYPE__ uint16_t;
#else
typedef unsigned short  uint16_t;
#endif
#ifdef __INT16_TYPE__
typedef __INT16_TYPE__  int16_t;
#else
typedef short           int16_t;
#endif
#ifdef __UINT32_TYPE__
typedef __UINT32_TYPE__ uint32_t;
#else
typedef unsigned int    uint32_t;
#endif
#ifdef __INT32_TYPE__
typedef __INT32_TYPE__  int32_t;
#else
typedef int             int32_t;
#endif
#ifdef __UINT64_TYPE__
typedef __UINT64_TYPE__ uint64_t;
#else
typedef unsigned long long uint64_t;
#endif
#ifdef __INT64_TYPE__
typedef __INT64_TYPE__  int64_t;
#else
typedef long long       int64_t;
#endif
#else
// Pure-CPU C++17 syntax check & numerical bit-parity harness.
#include <stdint.h>
#include <math.h>
#endif

// ----------------------------------------------------------------------------
// Compile-Time AMD Wavefront Width (CDNA Wave64 vs RDNA Wave32)
// ----------------------------------------------------------------------------

#if defined(__AMDGCN_WAVEFRONT_SIZE)
#define KLEARU_WAVE_SIZE (__AMDGCN_WAVEFRONT_SIZE)
#elif defined(__GFX8__) || defined(__GFX9__)
#define KLEARU_WAVE_SIZE 64u
#else
#define KLEARU_WAVE_SIZE 32u
#endif

static_assert(
    (KLEARU_WAVE_SIZE == 32) || (KLEARU_WAVE_SIZE == 64),
    "KLEARU_WAVE_SIZE must be 32 (AMD RDNA) or 64 (AMD CDNA)"
);

// ----------------------------------------------------------------------------
// Portable Low-Level Bitcast, Math, and Integer Utilities
// ----------------------------------------------------------------------------

__device__ __forceinline__ float klearu_uint_as_float(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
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
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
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
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
    return static_cast<uint32_t>(__popc(x));
#elif defined(__clang__) || defined(__GNUC__)
    return static_cast<uint32_t>(__builtin_popcount(x));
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

__device__ __forceinline__ float klearu_mix_f32(float a, float b, float t) {
    return a + (b - a) * t;
}

// ----------------------------------------------------------------------------
// Exact IEEE-754 BF16 <-> FP32 & FP16 -> FP32 Conversions (Headerless)
// ----------------------------------------------------------------------------

// Exact BF16 -> FP32 bit shift (preserves +/-0, subnormals, +/-Inf, NaN).
__device__ __forceinline__ float klearu_bf16_to_f32(uint16_t h) {
    return klearu_uint_as_float(static_cast<uint32_t>(h) << 16u);
}

// Exact IEEE-754 FP32 -> BF16 round-to-nearest-even with NaN preservation.
// Matches `half::bf16::from_f32` and Metal `bfloat(f)` bit-for-bit.
__device__ __forceinline__ uint16_t klearu_f32_to_bf16(float f) {
    const uint32_t u = klearu_float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // Quiet NaN: preserve sign and upper payload, force quiet bit so
        // signaling NaNs with only low-16-bit payloads never collapse to Inf.
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

// Exact IEEE-754 binary16 (FP16) -> binary32 (FP32) conversion including
// signed zero, all 2046 subnormals, normals, +/-Inf, and quieted NaNs.
__device__ __forceinline__ float klearu_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) {
            return klearu_uint_as_float(sign);
        }
        // Exact subnormal value: (-1)^sign * mant * 2^-24 (zero rounding error).
        const float sub = static_cast<float>(mant) * klearu_uint_as_float(0x33800000u);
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
    const uint32_t lo = static_cast<uint32_t>(p[0])
                      | (static_cast<uint32_t>(p[1]) << 8u)
                      | (static_cast<uint32_t>(p[2]) << 16u)
                      | (static_cast<uint32_t>(p[3]) << 24u);
    const uint32_t hi = static_cast<uint32_t>(p[4])
                      | (static_cast<uint32_t>(p[5]) << 8u)
                      | (static_cast<uint32_t>(p[6]) << 16u)
                      | (static_cast<uint32_t>(p[7]) << 24u);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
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
            : ((lo64 >> 36u) | (static_cast<uint64_t>(pair_ptr[8]) << 28u));
    } else {
        const uint8_t* pair_ptr = grp_codes + (blk >> 1u) * 15u;
        return ((blk & 1u) == 0u)
            ? (leech_read_u64_le(pair_ptr) & 0x0FFFFFFFFFFFFFFFULL)
            : (leech_read_u64_le(pair_ptr + 7u) >> 4u);
    }
}

// ----------------------------------------------------------------------------
// AMD HIP Dual-Wavefront (Wave64 CDNA + Wave32 RDNA) Reduction Primitives
// ----------------------------------------------------------------------------

// Strictly reduces within each 32-lane sub-wave on BOTH:
//   - AMD CDNA Wave64 (MI100/MI250X/MI300X/MI325X): lanes 0..31 and 32..63
//     reduce completely independently -> ZERO cross-column contamination!
//   - AMD RDNA Wave32 (RX 6000/7000/9000): native 32-lane wavefront reduction.
__device__ __forceinline__ float subwave32_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

// Full-workgroup sum reduction for BOTH Wave32 (RDNA) and Wave64 (CDNA),
// safe for any blockDim.x in 1..1024 (including blockDim.x == 32 on Wave64).
// `partial` must point to at least 32 floats in `__shared__` memory.
// Includes trailing `__syncthreads()` so back-to-back calls in loops are race-free.
__device__ __forceinline__ float block_reduce_sum(float v, float* partial) {
    constexpr uint32_t W = static_cast<uint32_t>(KLEARU_WAVE_SIZE);
    const uint32_t tid        = threadIdx.x;
    const uint32_t lane       = tid & (W - 1u);
    const uint32_t wid        = tid / W;
    const uint32_t num_waves  = (blockDim.x + W - 1u) / W;
    const uint32_t wave_start = wid * W;
    const uint32_t wave_valid = (blockDim.x > wave_start)
        ? klearu_min_u32(W, blockDim.x - wave_start)
        : 0u;

    #pragma unroll
    for (uint32_t off = W >> 1u; off > 0u; off >>= 1u) {
        const float other = __shfl_xor(v, static_cast<int>(off), static_cast<int>(W));
        if ((lane ^ off) < wave_valid) {
            v += other;
        }
    }
    if (lane == 0u) {
        partial[wid] = v;
    }
    __syncthreads();

    if (wid == 0u) {
        float t = (lane < num_waves) ? partial[lane] : 0.0f;
        #pragma unroll
        for (uint32_t off = W >> 1u; off > 0u; off >>= 1u) {
            const float other = __shfl_xor(t, static_cast<int>(off), static_cast<int>(W));
            if ((lane ^ off) < num_waves) {
                t += other;
            }
        }
        if (lane == 0u) {
            partial[0] = t;
        }
    }
    __syncthreads();
    const float res = partial[0];
    __syncthreads();
    return res;
}

// Full-workgroup max reduction for BOTH Wave32 (RDNA) and Wave64 (CDNA),
// safe for any blockDim.x in 1..1024 (never reads 0.0f from inactive Wave64
// lanes when blockDim.x < 64, e.g. blockDim.x == 32 on MI300X).
// `partial` must point to at least 32 floats in `__shared__` memory.
// Includes trailing `__syncthreads()` so back-to-back calls in loops are race-free.
__device__ __forceinline__ float block_reduce_max(float v, float* partial) {
    constexpr uint32_t W = static_cast<uint32_t>(KLEARU_WAVE_SIZE);
    const uint32_t tid        = threadIdx.x;
    const uint32_t lane       = tid & (W - 1u);
    const uint32_t wid        = tid / W;
    const uint32_t num_waves  = (blockDim.x + W - 1u) / W;
    const uint32_t wave_start = wid * W;
    const uint32_t wave_valid = (blockDim.x > wave_start)
        ? klearu_min_u32(W, blockDim.x - wave_start)
        : 0u;

    #pragma unroll
    for (uint32_t off = W >> 1u; off > 0u; off >>= 1u) {
        const float other = __shfl_xor(v, static_cast<int>(off), static_cast<int>(W));
        if ((lane ^ off) < wave_valid) {
            v = fmaxf(v, other);
        }
    }
    if (lane == 0u) {
        partial[wid] = v;
    }
    __syncthreads();

    if (wid == 0u) {
        float t = (lane < num_waves) ? partial[lane] : klearu_neg_inf();
        #pragma unroll
        for (uint32_t off = W >> 1u; off > 0u; off >>= 1u) {
            const float other = __shfl_xor(t, static_cast<int>(off), static_cast<int>(W));
            if ((lane ^ off) < num_waves) {
                t = fmaxf(t, other);
            }
        }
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

__device__ __forceinline__ float2 klearu_f2(float x, float y) {
    float2 r;
    r.x = x;
    r.y = y;
    return r;
}

__device__ __forceinline__ float2 ldr_cadd(float2 a, float2 b) {
    return klearu_f2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 ldr_csub(float2 a, float2 b) {
    return klearu_f2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 ldr_cscale(float2 a, float s) {
    return klearu_f2(a.x * s, a.y * s);
}

__device__ __forceinline__ float2 ldr_cmul(float2 a, float2 b) {
    return klearu_f2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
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
            const float angle = sign * 3.14159265358979323846f * static_cast<float>(k) / static_cast<float>(len);
            const float2 tw = klearu_f2(cosf(angle), sinf(angle));
            const float2 u  = work[idx0];
            const float2 v  = work[idx1];
            const float2 t  = ldr_cmul(v, tw);
            work[idx0] = ldr_cadd(u, t);
            work[idx1] = ldr_csub(u, t);
        }
        __syncthreads();
    }
    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (uint32_t idx = tid; idx < n; idx += tpg) {
            work[idx] = ldr_cscale(work[idx], inv_n);
        }
        __syncthreads();
    }
}

#endif // KLEARU_EXOTIC_HIP_COMMON_HPP
