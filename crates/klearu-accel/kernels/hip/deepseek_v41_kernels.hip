// ============================================================================
// Klearu DeepSeek-V4.1-Flash AMD ROCm HIP Kernels (`deepseek_v41_kernels.hip`)
//   - 14 `extern "C" __global__ __launch_bounds__(256)` kernels with exact
//     1-to-1 C ABI parity with `cuda/deepseek_v41_kernels.cu` and
//     `metal/klearu_kernels.metal`:
//       1.  gemv_fp8_block_nt_bf16      (division-free subwave-32 block FP8 GEMV)
//       2.  gemm_fp8_block_nt_bf16      (16x16x32 LDS-tiled FP8 GEMM)
//       3.  gemv_mxfp4_nt_bf16          (2x-unrolled branchless ALU E2M1 GEMV)
//       4.  gemm_mxfp4_nt_bf16          (16x16x32 LDS-tiled MXFP4 GEMM)
//       5.  swiglu_clamped_bf16
//       6.  mhc_sinkhorn_read_bf16      (register-unrolled 4x4 Birkhoff Sinkhorn)
//       7.  mhc_write_back_bf16
//       8.  csa2_sparse_attention_bf16  (LDS s_q[512] cached CSA2)
//       9.  mhc_scale_bias_bf16_to_f32  (zero-sync fused mHC control scale+bias)
//       10. mhc_stream_ops_bf16         (1-launch expand / collapse / bcast add)
//       11. rope_1d_tail_bf16           (zero-alloc in-place trailing NeoX RoPE)
//       12. swiglu_clamped_split_bf16   (fused split + clamped SwiGLU)
//       13. moe_gather_rows_bf16        (1-launch MoE row gather)
//       14. moe_scatter_add_rows_bf16   (1-launch MoE weighted row scatter-add)
//   - Dual-wavefront safe for AMD CDNA (Wave64: MI250X/MI300X/MI325X/MI350)
//     and AMD RDNA (Wave32: RX 7000/9000) via `subwave32_reduce_sum` & `block_reduce_sum`.
//   - Zero external SDK includes under HIPRTC (`__HIPCC_RTC__`).
// ============================================================================

#if !defined(KLEARU_EXOTIC_INLINE_COMMON) && !defined(KLEARU_EXOTIC_HIP_COMMON_HPP)
#include "exotic_common.hpp"
#endif

// ----------------------------------------------------------------------------
// OCP FP8 E4M3FN, UE8M0, and Zero-LUT Branchless MXFP4 E2M1 Device Converters
// ----------------------------------------------------------------------------

__device__ __forceinline__ float klearu_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) >> 7u) & 1u;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3u) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 15u && mant == 7u) {
        return klearu_uint_as_float(0x7FC00000u);
    }
    float val;
    if (exp == 0u) {
        val = static_cast<float>(mant) * (1.0f / 512.0f);
    } else {
        const float scale = klearu_uint_as_float((exp + 120u) << 23u);
        val = (1.0f + static_cast<float>(mant) * 0.125f) * scale;
    }
    return (sign != 0u) ? -val : val;
}

__device__ __forceinline__ float klearu_ue8m0_to_f32(uint8_t e) {
    if (e == 255u) {
        return klearu_uint_as_float(0x7FC00000u);
    }
    if (e == 0u) {
        return klearu_uint_as_float(0x00400000u);
    }
    return klearu_uint_as_float(static_cast<uint32_t>(e) << 23u);
}

// Zero-LUT branchless OCP MXFP4 (E2M1) -> exact 2.0 * E2M1 in 2 ALU ops!
__device__ __forceinline__ float klearu_e2m1_x2_to_f32(uint32_t nib) {
    const uint32_t m2 = (0xC8643210u >> ((nib & 7u) << 2u)) & 0x0Fu;
    const float v = static_cast<float>(m2);
    return klearu_uint_as_float(klearu_float_as_uint(v) | ((nib & 8u) << 28u));
}

__device__ __forceinline__ float klearu_e2m1_to_f32(uint32_t nib) {
    return klearu_e2m1_x2_to_f32(nib) * 0.5f;
}

__device__ __forceinline__ float klearu_read_fp8_scale(
    const uint8_t* scales,
    uint64_t idx,
    uint32_t scale_is_ue8m0
) {
    if (scale_is_ue8m0 != 0u) {
        return klearu_ue8m0_to_f32(scales[idx]);
    }
    const float* fs = reinterpret_cast<const float*>(scales);
    return fs[idx];
}

// ============================================================================
// 1. Block-Scaled FP8 E4M3FN GEMV (`gemv_fp8_block_nt_bf16`)
//    Grid: (ceil(n / 8), m, 1), Block: (256, 1, 1) -> 8 subwaves-32/block.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void gemv_fp8_block_nt_bf16(
    const uint16_t* a,
    const uint8_t* w_fp8,
    const uint8_t* scales,
    uint16_t* out,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t block_r,
    uint32_t block_c,
    uint32_t scale_is_ue8m0,
    uint32_t add_c
) {
    const uint32_t subwave_id = threadIdx.x >> 5u;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t row_n      = blockIdx.x * 8u + subwave_id;
    const uint32_t row_m      = blockIdx.y;
    if (row_m >= m || row_n >= n) return;

    const uint32_t br = (block_r > 0u) ? block_r : 32u;
    const uint32_t bc = (block_c > 0u) ? block_c : 32u;
    const uint32_t scale_cols = (k + bc - 1u) / bc;
    const uint64_t scale_row_off = static_cast<uint64_t>(row_n / br) * static_cast<uint64_t>(scale_cols);
    const uint16_t* a_row = a + static_cast<uint64_t>(row_m) * static_cast<uint64_t>(k);
    const uint8_t*  w_row = w_fp8 + static_cast<uint64_t>(row_n) * static_cast<uint64_t>(k);

    float acc = 0.0f;
    if (bc == 32u) {
        const uint32_t full_blks = k >> 5u;
        uint32_t sc = 0u;
        for (; sc + 1u < full_blks; sc += 2u) {
            const float s0 = klearu_read_fp8_scale(scales, scale_row_off + static_cast<uint64_t>(sc), scale_is_ue8m0);
            const uint32_t c0 = (sc << 5u) + lane;
            acc += klearu_bf16_to_f32(a_row[c0]) * (klearu_e4m3_to_f32(w_row[c0]) * s0);

            const float s1 = klearu_read_fp8_scale(scales, scale_row_off + static_cast<uint64_t>(sc + 1u), scale_is_ue8m0);
            const uint32_t c1 = ((sc + 1u) << 5u) + lane;
            acc += klearu_bf16_to_f32(a_row[c1]) * (klearu_e4m3_to_f32(w_row[c1]) * s1);
        }
        for (; sc < scale_cols; ++sc) {
            const uint32_t c = (sc << 5u) + lane;
            if (c < k) {
                const float s = klearu_read_fp8_scale(scales, scale_row_off + static_cast<uint64_t>(sc), scale_is_ue8m0);
                acc += klearu_bf16_to_f32(a_row[c]) * (klearu_e4m3_to_f32(w_row[c]) * s);
            }
        }
    } else {
        for (uint32_t sc = 0u; sc < scale_cols; ++sc) {
            const uint32_t c0 = sc * bc;
            const uint32_t c1 = klearu_min_u32(c0 + bc, k);
            const float s = klearu_read_fp8_scale(scales, scale_row_off + static_cast<uint64_t>(sc), scale_is_ue8m0);
            float blk_acc = 0.0f;
            for (uint32_t c = c0 + lane; c < c1; c += 32u) {
                blk_acc += klearu_bf16_to_f32(a_row[c]) * klearu_e4m3_to_f32(w_row[c]);
            }
            acc += blk_acc * s;
        }
    }
    acc = subwave32_reduce_sum(acc);

    if (lane == 0u) {
        const uint64_t out_idx = static_cast<uint64_t>(row_m) * static_cast<uint64_t>(n) + static_cast<uint64_t>(row_n);
        if (add_c != 0u) {
            acc += klearu_bf16_to_f32(out[out_idx]);
        }
        out[out_idx] = klearu_f32_to_bf16(acc);
    }
}

// ============================================================================
// 2. LDS-Tiled Block-Scaled FP8 E4M3FN GEMM (`gemm_fp8_block_nt_bf16`)
//    Grid: (ceil(n / 16), ceil(m / 16), 1), Block: (16, 16, 1), TILE_K = 32.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void gemm_fp8_block_nt_bf16(
    const uint16_t* a,
    const uint8_t* w_fp8,
    const uint8_t* scales,
    uint16_t* out,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t block_r,
    uint32_t block_c,
    uint32_t scale_is_ue8m0,
    uint32_t add_c
) {
    __shared__ float s_a[16][32];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t row_n = blockIdx.x * 16u + tx;
    const uint32_t row_m = blockIdx.y * 16u + ty;
    const bool valid = (row_m < m) && (row_n < n);

    const uint32_t br = (block_r > 0u) ? block_r : 32u;
    const uint32_t bc = (block_c > 0u) ? block_c : 32u;
    const uint32_t scale_cols = (k + bc - 1u) / bc;
    const uint64_t scale_row_off = valid ? (static_cast<uint64_t>(row_n / br) * static_cast<uint64_t>(scale_cols)) : 0u;
    const uint16_t* a_row = (row_m < m) ? (a + static_cast<uint64_t>(row_m) * static_cast<uint64_t>(k)) : nullptr;
    const uint8_t*  w_row = (row_n < n) ? (w_fp8 + static_cast<uint64_t>(row_n) * static_cast<uint64_t>(k)) : nullptr;
    const bool aligned_bc = ((bc & 31u) == 0u);

    float total = 0.0f;
    for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {
        const uint32_t k_lo = k0 + tx;
        const uint32_t k_hi = k0 + tx + 16u;
        s_a[ty][tx]       = (a_row != nullptr && k_lo < k) ? klearu_bf16_to_f32(a_row[k_lo]) : 0.0f;
        s_a[ty][tx + 16u] = (a_row != nullptr && k_hi < k) ? klearu_bf16_to_f32(a_row[k_hi]) : 0.0f;
        __syncthreads();

        if (valid) {
            const uint32_t tile_len = klearu_min_u32(32u, k - k0);
            if (aligned_bc) {
                const uint32_t sc = (bc == 32u) ? (k0 >> 5u) : (k0 / bc);
                const float s = klearu_read_fp8_scale(scales, scale_row_off + static_cast<uint64_t>(sc), scale_is_ue8m0);
                float blk = 0.0f;
                for (uint32_t kk = 0u; kk < tile_len; ++kk) {
                    blk += s_a[ty][kk] * klearu_e4m3_to_f32(w_row[k0 + kk]);
                }
                total += blk * s;
            } else {
                for (uint32_t kk = 0u; kk < tile_len; ++kk) {
                    const uint32_t c = k0 + kk;
                    const float s = klearu_read_fp8_scale(scales, scale_row_off + static_cast<uint64_t>(c / bc), scale_is_ue8m0);
                    total += s_a[ty][kk] * (klearu_e4m3_to_f32(w_row[c]) * s);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        const uint64_t out_idx = static_cast<uint64_t>(row_m) * static_cast<uint64_t>(n) + static_cast<uint64_t>(row_n);
        if (add_c != 0u) {
            total += klearu_bf16_to_f32(out[out_idx]);
        }
        out[out_idx] = klearu_f32_to_bf16(total);
    }
}

// ============================================================================
// 3. OCP MXFP4 (E2M1 + block-32 UE8M0) GEMV (`gemv_mxfp4_nt_bf16`)
//    Grid: (ceil(n / 8), m, 1), Block: (256, 1, 1) -> 8 subwaves-32/block.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void gemv_mxfp4_nt_bf16(
    const uint16_t* a,
    const uint8_t* w_packed,
    const uint8_t* scales_ue8m0,
    uint16_t* out,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t add_c
) {
    const uint32_t subwave_id = threadIdx.x >> 5u;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t row_n      = blockIdx.x * 8u + subwave_id;
    const uint32_t row_m      = blockIdx.y;
    if (row_m >= m || row_n >= n) return;

    const uint32_t packed_cols = (k + 1u) >> 1u;
    const uint32_t scale_cols  = (k + 31u) >> 5u;
    const uint32_t full_blks   = k >> 5u;
    const uint16_t* a_row = a + static_cast<uint64_t>(row_m) * static_cast<uint64_t>(k);
    const uint8_t*  p_row = w_packed + static_cast<uint64_t>(row_n) * static_cast<uint64_t>(packed_cols);
    const uint8_t*  s_row = scales_ue8m0 + static_cast<uint64_t>(row_n) * static_cast<uint64_t>(scale_cols);

    float acc = 0.0f;
    uint32_t blk = 0u;
    for (; blk + 1u < full_blks; blk += 2u) {
        const float s0 = klearu_ue8m0_to_f32(s_row[blk]) * 0.5f;
        const uint32_t c0 = (blk << 5u) + lane;
        const uint8_t b0 = p_row[c0 >> 1u];
        const uint32_t n0 = ((c0 & 1u) == 0u) ? static_cast<uint32_t>(b0 & 0x0Fu) : static_cast<uint32_t>(b0 >> 4u);
        acc += klearu_bf16_to_f32(a_row[c0]) * (klearu_e2m1_x2_to_f32(n0) * s0);

        const float s1 = klearu_ue8m0_to_f32(s_row[blk + 1u]) * 0.5f;
        const uint32_t c1 = ((blk + 1u) << 5u) + lane;
        const uint8_t b1 = p_row[c1 >> 1u];
        const uint32_t n1 = ((c1 & 1u) == 0u) ? static_cast<uint32_t>(b1 & 0x0Fu) : static_cast<uint32_t>(b1 >> 4u);
        acc += klearu_bf16_to_f32(a_row[c1]) * (klearu_e2m1_x2_to_f32(n1) * s1);
    }
    for (; blk < scale_cols; ++blk) {
        const uint32_t c = (blk << 5u) + lane;
        if (c < k) {
            const float s = klearu_ue8m0_to_f32(s_row[blk]) * 0.5f;
            const uint8_t byte_v = p_row[c >> 1u];
            const uint32_t nib = ((c & 1u) == 0u) ? static_cast<uint32_t>(byte_v & 0x0Fu) : static_cast<uint32_t>(byte_v >> 4u);
            acc += klearu_bf16_to_f32(a_row[c]) * (klearu_e2m1_x2_to_f32(nib) * s);
        }
    }
    acc = subwave32_reduce_sum(acc);

    if (lane == 0u) {
        const uint64_t out_idx = static_cast<uint64_t>(row_m) * static_cast<uint64_t>(n) + static_cast<uint64_t>(row_n);
        if (add_c != 0u) {
            acc += klearu_bf16_to_f32(out[out_idx]);
        }
        out[out_idx] = klearu_f32_to_bf16(acc);
    }
}

// ============================================================================
// 4. LDS-Tiled OCP MXFP4 GEMM (`gemm_mxfp4_nt_bf16`)
//    Grid: (ceil(n / 16), ceil(m / 16), 1), Block: (16, 16, 1), TILE_K = 32.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void gemm_mxfp4_nt_bf16(
    const uint16_t* a,
    const uint8_t* w_packed,
    const uint8_t* scales_ue8m0,
    uint16_t* out,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t add_c
) {
    __shared__ float s_a[16][32];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t row_n = blockIdx.x * 16u + tx;
    const uint32_t row_m = blockIdx.y * 16u + ty;
    const bool valid = (row_m < m) && (row_n < n);

    const uint32_t packed_cols = (k + 1u) >> 1u;
    const uint32_t scale_cols  = (k + 31u) >> 5u;
    const uint16_t* a_row = (row_m < m) ? (a + static_cast<uint64_t>(row_m) * static_cast<uint64_t>(k)) : nullptr;
    const uint8_t*  p_row = (row_n < n) ? (w_packed + static_cast<uint64_t>(row_n) * static_cast<uint64_t>(packed_cols)) : nullptr;
    const uint8_t*  s_row = (row_n < n) ? (scales_ue8m0 + static_cast<uint64_t>(row_n) * static_cast<uint64_t>(scale_cols)) : nullptr;

    float total = 0.0f;
    for (uint32_t blk = 0u; blk < scale_cols; ++blk) {
        const uint32_t c0 = blk << 5u;
        const uint32_t k_lo = c0 + tx;
        const uint32_t k_hi = c0 + tx + 16u;
        s_a[ty][tx]       = (a_row != nullptr && k_lo < k) ? klearu_bf16_to_f32(a_row[k_lo]) : 0.0f;
        s_a[ty][tx + 16u] = (a_row != nullptr && k_hi < k) ? klearu_bf16_to_f32(a_row[k_hi]) : 0.0f;
        __syncthreads();

        if (valid) {
            const float s = klearu_ue8m0_to_f32(s_row[blk]) * 0.5f;
            const uint32_t tile_len = klearu_min_u32(32u, k - c0);
            const uint8_t* p_blk = p_row + (blk << 4u);
            float bsum = 0.0f;
            if (tile_len == 32u) {
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint8_t byte_v = p_blk[b];
                    bsum += s_a[ty][b << 1u] * klearu_e2m1_x2_to_f32(static_cast<uint32_t>(byte_v & 0x0Fu));
                    bsum += s_a[ty][(b << 1u) + 1u] * klearu_e2m1_x2_to_f32(static_cast<uint32_t>(byte_v >> 4u));
                }
            } else {
                for (uint32_t kk = 0u; kk < tile_len; kk += 2u) {
                    const uint8_t byte_v = p_blk[kk >> 1u];
                    bsum += s_a[ty][kk] * klearu_e2m1_x2_to_f32(static_cast<uint32_t>(byte_v & 0x0Fu));
                    if (kk + 1u < tile_len) {
                        bsum += s_a[ty][kk + 1u] * klearu_e2m1_x2_to_f32(static_cast<uint32_t>(byte_v >> 4u));
                    }
                }
            }
            total += bsum * s;
        }
        __syncthreads();
    }

    if (valid) {
        const uint64_t out_idx = static_cast<uint64_t>(row_m) * static_cast<uint64_t>(n) + static_cast<uint64_t>(row_n);
        if (add_c != 0u) {
            total += klearu_bf16_to_f32(out[out_idx]);
        }
        out[out_idx] = klearu_f32_to_bf16(total);
    }
}

// ============================================================================
// 5. Clamped SwiGLU (`swiglu_clamped_bf16`)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void swiglu_clamped_bf16(
    const uint16_t* gate,
    const uint16_t* up,
    uint16_t* out,
    uint32_t total,
    float limit
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = klearu_bf16_to_f32(gate[i]);
    float u = klearu_bf16_to_f32(up[i]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    const float silu_g = g / (1.0f + expf(-g));
    out[i] = klearu_f32_to_bf16(silu_g * u);
}

// ============================================================================
// 6. mHC Sinkhorn-Knopp + Pre-Read (`mhc_sinkhorn_read_bf16`)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void mhc_sinkhorn_read_bf16(
    const uint16_t* streams,
    const float* raw_mix,
    const float* h_pre_in,
    uint16_t* h_in_out,
    float* h_pre_out,
    float* h_post_out,
    float* h_res_out,
    uint32_t seq,
    uint32_t hc_mult,
    uint32_t dim,
    uint32_t sinkhorn_iters,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= seq || hc_mult == 0u || hc_mult > 8u) return;

    __shared__ float s_pre[8];
    __shared__ float s_res[64];

    if (threadIdx.x == 0u) {
        const uint32_t mix_dim = 2u * hc_mult + hc_mult * hc_mult;
        const float* rm = raw_mix + static_cast<uint64_t>(t) * static_cast<uint64_t>(mix_dim);
        float* hp_dst = h_post_out + static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult);
        float* hr_dst = h_res_out  + static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult * hc_mult);

        for (uint32_t i = 0u; i < hc_mult; ++i) {
            const float pre_new = 1.0f / (1.0f + expf(-rm[i])) + eps;
            if (h_pre_out != nullptr) {
                h_pre_out[static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) + i] = pre_new;
            }
            s_pre[i] = (h_pre_in != nullptr)
                ? h_pre_in[static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) + i]
                : pre_new;
            hp_dst[i] = 2.0f / (1.0f + expf(-rm[hc_mult + i]));
        }
        const float* comb = rm + 2u * hc_mult;
        const uint32_t iters = (sinkhorn_iters > 0u) ? sinkhorn_iters : 1u;

        if (hc_mult == 4u) {
            float mat[4][4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                float mx = comb[r * 4u];
                mx = fmaxf(mx, comb[r * 4u + 1u]);
                mx = fmaxf(mx, comb[r * 4u + 2u]);
                mx = fmaxf(mx, comb[r * 4u + 3u]);
                const float e0 = expf(comb[r * 4u]      - mx);
                const float e1 = expf(comb[r * 4u + 1u] - mx);
                const float e2 = expf(comb[r * 4u + 2u] - mx);
                const float e3 = expf(comb[r * 4u + 3u] - mx);
                const float inv = 1.0f / (e0 + e1 + e2 + e3);
                mat[r][0] = e0 * inv + eps;
                mat[r][1] = e1 * inv + eps;
                mat[r][2] = e2 * inv + eps;
                mat[r][3] = e3 * inv + eps;
            }
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float inv = 1.0f / (mat[0][c] + mat[1][c] + mat[2][c] + mat[3][c] + eps);
                mat[0][c] *= inv; mat[1][c] *= inv; mat[2][c] *= inv; mat[3][c] *= inv;
            }
            for (uint32_t it = 1u; it < iters; ++it) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const float inv = 1.0f / (mat[r][0] + mat[r][1] + mat[r][2] + mat[r][3] + eps);
                    mat[r][0] *= inv; mat[r][1] *= inv; mat[r][2] *= inv; mat[r][3] *= inv;
                }
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const float inv = 1.0f / (mat[0][c] + mat[1][c] + mat[2][c] + mat[3][c] + eps);
                    mat[0][c] *= inv; mat[1][c] *= inv; mat[2][c] *= inv; mat[3][c] *= inv;
                }
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                hr_dst[r * 4u]      = mat[r][0];
                hr_dst[r * 4u + 1u] = mat[r][1];
                hr_dst[r * 4u + 2u] = mat[r][2];
                hr_dst[r * 4u + 3u] = mat[r][3];
            }
        } else {
            for (uint32_t r = 0u; r < hc_mult; ++r) {
                float max_v = klearu_neg_inf();
                for (uint32_t c = 0u; c < hc_mult; ++c) {
                    const float v = comb[r * hc_mult + c];
                    if (v > max_v) max_v = v;
                }
                float sum = 0.0f;
                for (uint32_t c = 0u; c < hc_mult; ++c) {
                    const float e = expf(comb[r * hc_mult + c] - max_v);
                    s_res[r * hc_mult + c] = e;
                    sum += e;
                }
                const float inv = 1.0f / sum;
                for (uint32_t c = 0u; c < hc_mult; ++c) {
                    s_res[r * hc_mult + c] = s_res[r * hc_mult + c] * inv + eps;
                }
            }
            for (uint32_t c = 0u; c < hc_mult; ++c) {
                float sum = 0.0f;
                for (uint32_t r = 0u; r < hc_mult; ++r) sum += s_res[r * hc_mult + c];
                const float inv = 1.0f / (sum + eps);
                for (uint32_t r = 0u; r < hc_mult; ++r) s_res[r * hc_mult + c] *= inv;
            }
            for (uint32_t it = 1u; it < iters; ++it) {
                for (uint32_t r = 0u; r < hc_mult; ++r) {
                    float sum = 0.0f;
                    for (uint32_t c = 0u; c < hc_mult; ++c) sum += s_res[r * hc_mult + c];
                    const float inv = 1.0f / (sum + eps);
                    for (uint32_t c = 0u; c < hc_mult; ++c) s_res[r * hc_mult + c] *= inv;
                }
                for (uint32_t c = 0u; c < hc_mult; ++c) {
                    float sum = 0.0f;
                    for (uint32_t r = 0u; r < hc_mult; ++r) sum += s_res[r * hc_mult + c];
                    const float inv = 1.0f / (sum + eps);
                    for (uint32_t r = 0u; r < hc_mult; ++r) s_res[r * hc_mult + c] *= inv;
                }
            }
            for (uint32_t i = 0u; i < hc_mult * hc_mult; ++i) {
                hr_dst[i] = s_res[i];
            }
        }
    }
    __syncthreads();

    const uint64_t stream_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) * static_cast<uint64_t>(dim);
    const uint64_t out_base    = static_cast<uint64_t>(t) * static_cast<uint64_t>(dim);
    if (hc_mult == 4u) {
        const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
        const uint16_t* s0 = streams + stream_base;
        const uint16_t* s1 = s0 + dim;
        const uint16_t* s2 = s1 + dim;
        const uint16_t* s3 = s2 + dim;
        for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
            const float acc = p0 * klearu_bf16_to_f32(s0[d])
                            + p1 * klearu_bf16_to_f32(s1[d])
                            + p2 * klearu_bf16_to_f32(s2[d])
                            + p3 * klearu_bf16_to_f32(s3[d]);
            h_in_out[out_base + d] = klearu_f32_to_bf16(acc);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < hc_mult; ++s) {
                acc += s_pre[s] * klearu_bf16_to_f32(streams[stream_base + static_cast<uint64_t>(s) * static_cast<uint64_t>(dim) + d]);
            }
            h_in_out[out_base + d] = klearu_f32_to_bf16(acc);
        }
    }
}

// ============================================================================
// 7. mHC Write-Back & Birkhoff Stream Mixing (`mhc_write_back_bf16`)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void mhc_write_back_bf16(
    const uint16_t* streams_in,
    const uint16_t* sublayer_y,
    const float* h_post,
    const float* h_res,
    uint16_t* streams_out,
    uint32_t seq,
    uint32_t hc_mult,
    uint32_t dim
) {
    const uint32_t t = blockIdx.x;
    if (t >= seq || hc_mult == 0u || hc_mult > 8u) return;

    __shared__ float s_post[8];
    __shared__ float s_res[64];
    if (threadIdx.x < hc_mult) {
        s_post[threadIdx.x] = h_post[static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) + threadIdx.x];
    }
    if (threadIdx.x < hc_mult * hc_mult) {
        s_res[threadIdx.x] = h_res[static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult * hc_mult) + threadIdx.x];
    }
    __syncthreads();

    const uint64_t stream_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) * static_cast<uint64_t>(dim);
    const uint64_t y_base      = static_cast<uint64_t>(t) * static_cast<uint64_t>(dim);

    for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float x_in[8];
        for (uint32_t s = 0u; s < hc_mult; ++s) {
            x_in[s] = klearu_bf16_to_f32(streams_in[stream_base + static_cast<uint64_t>(s) * static_cast<uint64_t>(dim) + d]);
        }
        const float yv = klearu_bf16_to_f32(sublayer_y[y_base + d]);
        for (uint32_t s_out = 0u; s_out < hc_mult; ++s_out) {
            float acc = s_post[s_out] * yv;
            for (uint32_t s_in = 0u; s_in < hc_mult; ++s_in) {
                acc += s_res[s_in * hc_mult + s_out] * x_in[s_in];
            }
            streams_out[stream_base + static_cast<uint64_t>(s_out) * static_cast<uint64_t>(dim) + d] = klearu_f32_to_bf16(acc);
        }
    }
}

// ============================================================================
// 8. CSA2 Dual-Source Sliding-Window + Compressed Sparse Attention + attn_sink
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void csa2_sparse_attention_bf16(
    const uint16_t* q,
    const uint16_t* kv_cache,
    const uint16_t* compress_kv,
    const int32_t* sparse_indices,
    const float* attn_sink,
    uint16_t* out,
    uint32_t l_q,
    uint32_t l_kv,
    uint32_t l_compress,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t v_dim,
    uint32_t causal_offset,
    uint32_t window_size,
    uint32_t topk_len,
    float scale
) {
    const uint32_t head = blockIdx.x;
    const uint32_t qi   = blockIdx.y;
    if (head >= num_heads || qi >= l_q || (l_kv == 0u && l_compress == 0u)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint32_t q_pos = causal_offset + qi;
    const uint32_t max_k = klearu_min_u32(q_pos + 1u, l_kv);
    const bool dual_compress = (compress_kv != nullptr) && (l_compress > 0u) && (sparse_indices != nullptr) && (topk_len > 0u);
    const bool legacy_sparse = (compress_kv == nullptr) && (sparse_indices != nullptr) && (topk_len > 0u);
    const uint32_t win_start = (window_size > 0u && max_k > window_size) ? (max_k - window_size) : 0u;

    const uint16_t* q_vec = q + (static_cast<uint64_t>(qi) * static_cast<uint64_t>(num_heads) + static_cast<uint64_t>(head)) * static_cast<uint64_t>(head_dim);
    uint16_t* o_vec = out + (static_cast<uint64_t>(qi) * static_cast<uint64_t>(num_heads) + static_cast<uint64_t>(head)) * static_cast<uint64_t>(v_dim);

    __shared__ float partial[32];
    float m_max = klearu_neg_inf();
    float l_sum = 0.0f;

    if (head_dim <= 2u * tpg && v_dim <= 2u * tpg) {
        const uint32_t d0 = tid;
        const uint32_t d1 = tid + tpg;
        const float q0 = (d0 < head_dim) ? klearu_bf16_to_f32(q_vec[d0]) : 0.0f;
        const float q1 = (d1 < head_dim) ? klearu_bf16_to_f32(q_vec[d1]) : 0.0f;
        float o0 = 0.0f;
        float o1 = 0.0f;

        if (!legacy_sparse && l_kv > 0u) {
            for (uint32_t ki = win_start; ki < max_k; ++ki) {
                const uint16_t* kv_vec = kv_cache + static_cast<uint64_t>(ki) * static_cast<uint64_t>(head_dim);
                const float kv0 = (d0 < head_dim) ? klearu_bf16_to_f32(kv_vec[d0]) : 0.0f;
                const float kv1 = (d1 < head_dim) ? klearu_bf16_to_f32(kv_vec[d1]) : 0.0f;
                const float score = block_reduce_sum(q0 * kv0 + q1 * kv1, partial) * scale;
                const float new_max = fmaxf(m_max, score);
                const float alpha = (m_max == klearu_neg_inf()) ? 0.0f : expf(m_max - new_max);
                const float w = expf(score - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                o0 = o0 * alpha + w * kv0;
                o1 = o1 * alpha + w * kv1;
            }
        }
        if (dual_compress || legacy_sparse) {
            const uint16_t* sp_kv = dual_compress ? compress_kv : kv_cache;
            const uint32_t sp_limit = dual_compress ? l_compress : max_k;
            for (uint32_t step = 0u; step < topk_len; ++step) {
                const int32_t k_idx = sparse_indices[static_cast<uint64_t>(qi) * static_cast<uint64_t>(topk_len) + static_cast<uint64_t>(step)];
                if (k_idx < 0 || static_cast<uint32_t>(k_idx) >= sp_limit) continue;
                const uint16_t* kv_vec = sp_kv + static_cast<uint64_t>(k_idx) * static_cast<uint64_t>(head_dim);
                const float kv0 = (d0 < head_dim) ? klearu_bf16_to_f32(kv_vec[d0]) : 0.0f;
                const float kv1 = (d1 < head_dim) ? klearu_bf16_to_f32(kv_vec[d1]) : 0.0f;
                const float score = block_reduce_sum(q0 * kv0 + q1 * kv1, partial) * scale;
                const float new_max = fmaxf(m_max, score);
                const float alpha = (m_max == klearu_neg_inf()) ? 0.0f : expf(m_max - new_max);
                const float w = expf(score - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                o0 = o0 * alpha + w * kv0;
                o1 = o1 * alpha + w * kv1;
            }
        }
        if (attn_sink != nullptr) {
            const float sink = attn_sink[head];
            const float new_max = fmaxf(m_max, sink);
            const float alpha = (m_max == klearu_neg_inf()) ? 0.0f : expf(m_max - new_max);
            l_sum = l_sum * alpha + expf(sink - new_max);
            m_max = new_max;
            o0 *= alpha;
            o1 *= alpha;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        if (d0 < v_dim) o_vec[d0] = klearu_f32_to_bf16(o0 * inv_l);
        if (d1 < v_dim) o_vec[d1] = klearu_f32_to_bf16(o1 * inv_l);
        return;
    }

    __shared__ float s_out[512];
    for (uint32_t d = tid; d < v_dim; d += tpg) s_out[d] = 0.0f;
    __syncthreads();

    if (!legacy_sparse && l_kv > 0u) {
        for (uint32_t ki = win_start; ki < max_k; ++ki) {
            const uint16_t* kv_vec = kv_cache + static_cast<uint64_t>(ki) * static_cast<uint64_t>(head_dim);
            float dot = 0.0f;
            for (uint32_t d = tid; d < head_dim; d += tpg) {
                dot += klearu_bf16_to_f32(q_vec[d]) * klearu_bf16_to_f32(kv_vec[d]);
            }
            const float score = block_reduce_sum(dot, partial) * scale;
            const float new_max = fmaxf(m_max, score);
            const float alpha = (m_max == klearu_neg_inf()) ? 0.0f : expf(m_max - new_max);
            const float w = expf(score - new_max);
            l_sum = l_sum * alpha + w;
            m_max = new_max;
            for (uint32_t d = tid; d < v_dim; d += tpg) {
                s_out[d] = s_out[d] * alpha + w * klearu_bf16_to_f32(kv_vec[d]);
            }
            __syncthreads();
        }
    }
    if (dual_compress || legacy_sparse) {
        const uint16_t* sp_kv = dual_compress ? compress_kv : kv_cache;
        const uint32_t sp_limit = dual_compress ? l_compress : max_k;
        for (uint32_t step = 0u; step < topk_len; ++step) {
            const int32_t k_idx = sparse_indices[static_cast<uint64_t>(qi) * static_cast<uint64_t>(topk_len) + static_cast<uint64_t>(step)];
            if (k_idx < 0 || static_cast<uint32_t>(k_idx) >= sp_limit) continue;
            const uint16_t* kv_vec = sp_kv + static_cast<uint64_t>(k_idx) * static_cast<uint64_t>(head_dim);
            float dot = 0.0f;
            for (uint32_t d = tid; d < head_dim; d += tpg) {
                dot += klearu_bf16_to_f32(q_vec[d]) * klearu_bf16_to_f32(kv_vec[d]);
            }
            const float score = block_reduce_sum(dot, partial) * scale;
            const float new_max = fmaxf(m_max, score);
            const float alpha = (m_max == klearu_neg_inf()) ? 0.0f : expf(m_max - new_max);
            const float w = expf(score - new_max);
            l_sum = l_sum * alpha + w;
            m_max = new_max;
            for (uint32_t d = tid; d < v_dim; d += tpg) {
                s_out[d] = s_out[d] * alpha + w * klearu_bf16_to_f32(kv_vec[d]);
            }
            __syncthreads();
        }
    }
    if (attn_sink != nullptr) {
        const float sink = attn_sink[head];
        const float new_max = fmaxf(m_max, sink);
        const float alpha = (m_max == klearu_neg_inf()) ? 0.0f : expf(m_max - new_max);
        l_sum = l_sum * alpha + expf(sink - new_max);
        m_max = new_max;
        for (uint32_t d = tid; d < v_dim; d += tpg) s_out[d] *= alpha;
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint32_t d = tid; d < v_dim; d += tpg) {
        o_vec[d] = klearu_f32_to_bf16(s_out[d] * inv_l);
    }
}

// ============================================================================
// 9. Zero-Sync Fused mHC Control Scale + Bias (`mhc_scale_bias_bf16_to_f32`)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void mhc_scale_bias_bf16_to_f32(
    const uint16_t* raw_bf16,
    const float* scale,
    const float* base,
    float* out_f32,
    uint32_t seq,
    uint32_t hc_mult,
    uint32_t scale_mode,
    uint32_t base_len
) {
    const uint32_t mix_dim = 2u * hc_mult + hc_mult * hc_mult;
    const uint64_t total = static_cast<uint64_t>(seq) * static_cast<uint64_t>(mix_dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total || mix_dim == 0u) return;

    const uint32_t col = static_cast<uint32_t>(idx % static_cast<uint64_t>(mix_dim));
    float v = (raw_bf16 != nullptr) ? klearu_bf16_to_f32(raw_bf16[idx]) : 0.0f;
    if (scale != nullptr) {
        if (scale_mode == 1u) {
            v *= scale[0];
        } else if (scale_mode == 2u) {
            const float s = (col < hc_mult) ? scale[0] : ((col < 2u * hc_mult) ? scale[1] : scale[2]);
            v *= s;
        } else if (scale_mode == 3u) {
            v *= scale[col];
        }
    }
    if (base != nullptr && col < base_len) {
        v += base[col];
    }
    out_f32[idx] = v;
}

// ============================================================================
// 10. 1-Launch mHC Stream Ops (`mhc_stream_ops_bf16`)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void mhc_stream_ops_bf16(
    uint16_t* streams,
    uint16_t* vec,
    const float* weights,
    uint32_t seq,
    uint32_t hc_mult,
    uint32_t dim,
    uint32_t mode,
    float scale
) {
    if (seq == 0u || hc_mult == 0u || dim == 0u) return;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + static_cast<uint64_t>(threadIdx.x);
    if (mode == 1u || mode == 4u) {
        const uint64_t total = static_cast<uint64_t>(seq) * static_cast<uint64_t>(dim);
        if (idx >= total) return;
        const uint64_t t = idx / static_cast<uint64_t>(dim);
        const uint64_t d = idx % static_cast<uint64_t>(dim);
        const uint64_t base = t * static_cast<uint64_t>(hc_mult) * static_cast<uint64_t>(dim) + d;
        float acc = 0.0f;
        if (mode == 4u && weights != nullptr) {
            const uint64_t w_base = t * static_cast<uint64_t>(hc_mult);
            for (uint32_t s = 0u; s < hc_mult; ++s) {
                acc += weights[w_base + static_cast<uint64_t>(s)] * klearu_bf16_to_f32(streams[base + static_cast<uint64_t>(s) * static_cast<uint64_t>(dim)]);
            }
        } else {
            for (uint32_t s = 0u; s < hc_mult; ++s) {
                acc += klearu_bf16_to_f32(streams[base + static_cast<uint64_t>(s) * static_cast<uint64_t>(dim)]);
            }
            acc *= (1.0f / static_cast<float>(hc_mult));
        }
        vec[idx] = klearu_f32_to_bf16(acc);
    } else {
        const uint64_t total = static_cast<uint64_t>(seq) * static_cast<uint64_t>(hc_mult) * static_cast<uint64_t>(dim);
        if (idx >= total) return;
        const uint64_t stride = static_cast<uint64_t>(hc_mult) * static_cast<uint64_t>(dim);
        const uint64_t t = idx / stride;
        const uint64_t rem = idx % stride;
        const uint64_t s = rem / static_cast<uint64_t>(dim);
        const uint64_t d = rem % static_cast<uint64_t>(dim);
        if (mode == 0u) {
            streams[idx] = vec[t * static_cast<uint64_t>(dim) + d];
        } else if (mode == 2u) {
            const float cur = klearu_bf16_to_f32(streams[idx]);
            const float add = klearu_bf16_to_f32(vec[t * static_cast<uint64_t>(dim) + d]);
            streams[idx] = klearu_f32_to_bf16(cur + scale * add);
        } else if (mode == 3u) {
            const float cur = klearu_bf16_to_f32(streams[idx]);
            const float add = klearu_bf16_to_f32(vec[d]);
            streams[idx] = klearu_f32_to_bf16(cur + scale * add);
        } else if (mode == 5u && weights != nullptr) {
            const float cur = klearu_bf16_to_f32(streams[idx]);
            const float add = klearu_bf16_to_f32(vec[t * static_cast<uint64_t>(dim) + d]);
            const float g = weights[t * static_cast<uint64_t>(hc_mult) + s];
            streams[idx] = klearu_f32_to_bf16(cur + g * add);
        }
    }
}

// ============================================================================
// 11. Zero-Alloc In-Place Trailing 1D RoPE (`rope_1d_tail_bf16`)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rope_1d_tail_bf16(
    uint16_t* x,
    const float* cos_tab,
    const float* sin_tab,
    uint32_t seq,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t pos_offset,
    uint32_t flags,
    uint32_t pos_step
) {
    const uint32_t half_rot = rotary_dim >> 1u;
    if (seq == 0u || n_heads == 0u || half_rot == 0u || rotary_dim > head_dim) return;
    const uint64_t total_pairs = static_cast<uint64_t>(seq) * static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(half_rot);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total_pairs) return;

    const uint32_t pair = static_cast<uint32_t>(idx % static_cast<uint64_t>(half_rot));
    const uint64_t row  = idx / static_cast<uint64_t>(half_rot);
    const uint32_t t    = static_cast<uint32_t>(row / static_cast<uint64_t>(n_heads));
    const uint32_t step = (pos_step > 0u) ? pos_step : 1u;
    const uint32_t pos  = pos_offset + t * step;
    const uint64_t tab  = static_cast<uint64_t>(pos) * static_cast<uint64_t>(half_rot) + static_cast<uint64_t>(pair);
    const float c = cos_tab[tab];
    const float s = ((flags & 2u) != 0u) ? -sin_tab[tab] : sin_tab[tab];

    const uint64_t base = row * static_cast<uint64_t>(head_dim) + static_cast<uint64_t>(head_dim - rotary_dim);
    const uint64_t idx0 = ((flags & 1u) != 0u) ? (base + static_cast<uint64_t>(pair << 1u)) : (base + static_cast<uint64_t>(pair));
    const uint64_t idx1 = ((flags & 1u) != 0u) ? (idx0 + 1u) : (base + static_cast<uint64_t>(pair + half_rot));
    const float x0 = klearu_bf16_to_f32(x[idx0]);
    const float x1 = klearu_bf16_to_f32(x[idx1]);
    x[idx0] = klearu_f32_to_bf16(x0 * c - x1 * s);
    x[idx1] = klearu_f32_to_bf16(x0 * s + x1 * c);
}

// ============================================================================
// 12. Fused Split + Clamped SwiGLU (`swiglu_clamped_split_bf16`)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void swiglu_clamped_split_bf16(
    const uint16_t* gate_up,
    uint16_t* out,
    uint32_t rows,
    uint32_t inter,
    float limit
) {
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(inter);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total || inter == 0u) return;

    const uint64_t r = idx / static_cast<uint64_t>(inter);
    const uint64_t c = idx % static_cast<uint64_t>(inter);
    const uint64_t src_base = r * (2u * static_cast<uint64_t>(inter));
    float g = klearu_bf16_to_f32(gate_up[src_base + c]);
    float u = klearu_bf16_to_f32(gate_up[src_base + static_cast<uint64_t>(inter) + c]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    const float silu_g = g / (1.0f + expf(-g));
    out[idx] = klearu_f32_to_bf16(silu_g * u);
}

// ============================================================================
// 13. 1-Launch MoE Row Gather (`moe_gather_rows_bf16`)
//     Copies `dst[j, d] = src[row_indices[j], d]` for `j in 0..count, d in 0..dim`.
//     Grid: (count, ceil(dim / 256), 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void moe_gather_rows_bf16(
    const uint16_t* src,
    const uint32_t* row_indices,
    uint16_t* dst,
    uint32_t count,
    uint32_t dim
) {
    const uint32_t j = blockIdx.x;
    if (j >= count || dim == 0u) return;
    const uint32_t src_row = row_indices[j];
    if ((dim & 1u) == 0u) {
        const uint32_t half_dim = dim >> 1u;
        const uint32_t d2 = blockIdx.y * 128u + threadIdx.x;
        if (d2 >= half_dim) return;
        const uint32_t* src2 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* dst2 = reinterpret_cast<uint32_t*>(dst);
        dst2[static_cast<uint64_t>(j) * static_cast<uint64_t>(half_dim) + static_cast<uint64_t>(d2)] =
            src2[static_cast<uint64_t>(src_row) * static_cast<uint64_t>(half_dim) + static_cast<uint64_t>(d2)];
    } else {
        const uint32_t d0 = blockIdx.y * 256u + threadIdx.x;
        const uint32_t d1 = d0 + 128u;
        const uint64_t s_base = static_cast<uint64_t>(src_row) * static_cast<uint64_t>(dim);
        const uint64_t d_base = static_cast<uint64_t>(j) * static_cast<uint64_t>(dim);
        if (d0 < dim) dst[d_base + static_cast<uint64_t>(d0)] = src[s_base + static_cast<uint64_t>(d0)];
        if (d1 < dim) dst[d_base + static_cast<uint64_t>(d1)] = src[s_base + static_cast<uint64_t>(d1)];
    }
}

// ============================================================================
// 14. 1-Launch MoE Weighted Row Scatter-Add (`moe_scatter_add_rows_bf16`)
//     Accumulates `dst[row_indices[j], d] += weights[j] * src[j, d]` for
//     `j in 0..count, d in 0..dim`.
//     INVARIANT: All `row_indices[0..count]` MUST be unique (within a single MoE
//     expert group `groups[exp_id]`, each token `t` appears at most once). Every
//     thread `(j, d)` therefore updates a disjoint `(row_indices[j], d)` element
//     and no atomics are required.
//     Grid: (count, ceil(dim / 256), 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void moe_scatter_add_rows_bf16(
    const uint16_t* src,
    const uint32_t* row_indices,
    const float* weights,
    uint16_t* dst,
    uint32_t count,
    uint32_t dim
) {
    const uint32_t j = blockIdx.x;
    if (j >= count || dim == 0u) return;
    const uint32_t dst_row = row_indices[j];
    const float w = weights[j];
    if ((dim & 1u) == 0u) {
        const uint32_t half_dim = dim >> 1u;
        const uint32_t d2 = blockIdx.y * 128u + threadIdx.x;
        if (d2 >= half_dim) return;
        const uint32_t* src2 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* dst2 = reinterpret_cast<uint32_t*>(dst);
        const uint64_t s_off = static_cast<uint64_t>(j) * static_cast<uint64_t>(half_dim) + static_cast<uint64_t>(d2);
        const uint64_t d_off = static_cast<uint64_t>(dst_row) * static_cast<uint64_t>(half_dim) + static_cast<uint64_t>(d2);
        const uint32_t sv = src2[s_off];
        const uint32_t dv = dst2[d_off];
        const uint16_t o0 = klearu_f32_to_bf16(
            fmaf(w, klearu_bf16_to_f32(static_cast<uint16_t>(sv & 0xFFFFu)), klearu_bf16_to_f32(static_cast<uint16_t>(dv & 0xFFFFu)))
        );
        const uint16_t o1 = klearu_f32_to_bf16(
            fmaf(w, klearu_bf16_to_f32(static_cast<uint16_t>(sv >> 16u)), klearu_bf16_to_f32(static_cast<uint16_t>(dv >> 16u)))
        );
        dst2[d_off] = static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16u);
    } else {
        const uint32_t d0 = blockIdx.y * 256u + threadIdx.x;
        const uint32_t d1 = d0 + 128u;
        const uint64_t s_base = static_cast<uint64_t>(j) * static_cast<uint64_t>(dim);
        const uint64_t d_base = static_cast<uint64_t>(dst_row) * static_cast<uint64_t>(dim);
        if (d0 < dim) {
            const uint64_t si = s_base + static_cast<uint64_t>(d0);
            const uint64_t di = d_base + static_cast<uint64_t>(d0);
            dst[di] = klearu_f32_to_bf16(fmaf(w, klearu_bf16_to_f32(src[si]), klearu_bf16_to_f32(dst[di])));
        }
        if (d1 < dim) {
            const uint64_t si = s_base + static_cast<uint64_t>(d1);
            const uint64_t di = d_base + static_cast<uint64_t>(d1);
            dst[di] = klearu_f32_to_bf16(fmaf(w, klearu_bf16_to_f32(src[si]), klearu_bf16_to_f32(dst[di])));
        }
    }
}
