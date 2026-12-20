// ============================================================================
// Klearu Exotic AMD HIP / ROCm Kernels (`exotic_kernels.hip`)
//   - True dual-wavefront support:
//       * AMD CDNA (Wave64: MI100 / MI210 / MI250X / MI300X / MI325X)
//       * AMD RDNA (Wave32: RX 6000 / 7000 / 9000)
//   - 27 `extern "C" __global__` kernels with identical C ABI, symbol names,
//     parameter order, flags, and bit-for-bit math as Metal, CUDA, and Rust CPU:
//       1.  fwht_block_bf16
//       2.  gemv_leech_bf16
//       3.  sgemm_leech_bf16
//       4.  gemv_q8_0_nt_bf16
//       5.  gemv_q4_0_nt_bf16
//       6.  sgemm_q8_0_nt_bf16
//       7.  sgemm_q4_0_nt_bf16
//       8.  etf_apply_signs_bf16
//       9.  etf_topk_silu_affine_bf16
//       10. ldr_fft_apply_bf16
//       11. symplectic_bias_act_bf16
//       12. tropical_matmul_nt_f32
//       13. tropical_matmul_nt_i8
//       14. tropical_lift_bf16_to_f32
//       15. amg_restrict_2d_f32
//       16. amg_prolong_add_2d_f32
//       17. amg_jacobi_smooth_2d_f32
//       18. gather_rows_bf16
//       19. row_exp_shift_bf16
//       20. fmm_far_accumulate_bf16
//       21. sgemm_bf16_nt
//       22. sgemm_bf16_nn
//       23. eadd_scaled_bf16
//       24. slice_cols_bf16
//       25. concat_cols_bf16
//       26. bf16_to_f32
//       27. f32_to_bf16
// ============================================================================

#if !defined(KLEARU_EXOTIC_INLINE_COMMON) && !defined(KLEARU_EXOTIC_HIP_COMMON_HPP)
#include "exotic_common.hpp"
#endif

// ============================================================================
// 1. Orthonormal Block Fast Walsh-Hadamard Transform (`fwht_block_bf16`)
//    Grid:  (num_blocks, M, 1)
//    Block: (block_size, 1, 1), power-of-2 block_size in 2..=512
// ============================================================================
extern "C" __global__ __launch_bounds__(512) void fwht_block_bf16(
    const uint16_t* in_buf,
    uint16_t* out_buf,
    uint32_t K,
    uint32_t block_size,
    uint32_t num_blocks
) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (blk >= num_blocks) return;

    __shared__ float smem[512];
    const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(K)
                        + static_cast<uint64_t>(blk) * static_cast<uint64_t>(block_size);
    if (tid < block_size) {
        smem[tid] = klearu_bf16_to_f32(in_buf[base + tid]);
    }
    __syncthreads();

    for (uint32_t h = 1u; h < block_size; h <<= 1u) {
        float res = 0.0f;
        if (tid < block_size) {
            const uint32_t partner = tid ^ h;
            const float a = smem[tid];
            const float b = smem[partner];
            res = ((tid & h) == 0u) ? (a + b) : (b - a);
        }
        __syncthreads();
        if (tid < block_size) {
            smem[tid] = res;
        }
        __syncthreads();
    }

    if (tid < block_size) {
        const float inv_sqrt = rsqrtf(static_cast<float>(block_size));
        out_buf[base + tid] = klearu_f32_to_bf16(smem[tid] * inv_sqrt);
    }
}

// ============================================================================
// 2 & 3. Zero-LUT Leech Lambda_24 Dequant-GEMV & Tiled GEMM (Bit1_5 & Bit2_5)
//        flags: bit0 = is_2_5, bit1 = has_bias, bit2 = add_c
// ============================================================================

// GEMV (M <= 8): Grid (ceil(N/8), 1, 1), Block (256, 1, 1) -> 8 x 32-lane sub-waves.
// Uses width-32 `__shfl_xor(..., 32)` via `subwave32_reduce_sum` so lanes 0..31 and
// 32..63 inside a CDNA Wave64 wavefront reduce independently with ZERO cross-column leak!
extern "C" __global__ __launch_bounds__(256) void gemv_leech_bf16(
    const uint16_t* A,
    const uint8_t* B_codes,
    const uint16_t* B_scales,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    const uint32_t lane32   = threadIdx.x & 31u;
    const uint32_t sub_wave = threadIdx.x >> 5u; // 0..7 (8 output cols per workgroup)
    const uint32_t col      = blockIdx.x * 8u + sub_wave;
    if (col >= N) return;

    const uint32_t is_2_5   = flags & 1u;
    const uint32_t has_bias = (flags >> 1u) & 1u;
    const uint32_t add_c    = (flags >> 2u) & 1u;
    const uint32_t m_lim    = klearu_min_u32(M, 8u);
    const uint32_t gpr      = (K + 95u) / 96u;
    const uint32_t bpg      = (is_2_5 != 0u) ? 30u : 18u;

    const uint32_t blk = lane32 >> 3u;       // 0..3 (4 Leech blocks per 96-weight group)
    const uint32_t j0  = (lane32 & 7u) * 3u; // 0, 3, 6, 9, 12, 15, 18, 21

    const uint64_t scale_row = static_cast<uint64_t>(col) * static_cast<uint64_t>(gpr);
    const uint64_t code_row  = static_cast<uint64_t>(col) * static_cast<uint64_t>(gpr) * static_cast<uint64_t>(bpg);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t g = 0u; g < gpr; ++g) {
        const float sc = klearu_bf16_to_f32(B_scales[scale_row + g]);
        if (sc == 0.0f) continue;

        const uint64_t w     = leech_unpack_block_word(B_codes + code_row + static_cast<uint64_t>(g) * bpg, blk, is_2_5);
        const uint32_t msg12 = static_cast<uint32_t>(w & 0xFFFu);
        const uint32_t cw24  = leech_golay_encode(msg12);
        const uint32_t h_lo  = static_cast<uint32_t>((w >> 12u) & 0x7FFFFFu);
        const uint32_t coset = static_cast<uint32_t>((w >> 35u) & 1u);
        const uint32_t h23   = (klearu_popc(h_lo) ^ coset) & 1u;
        const uint32_t h24   = h_lo | (h23 << 23u);
        const uint32_t k24   = (is_2_5 != 0u) ? static_cast<uint32_t>((w >> 36u) & 0xFFFFFFu) : 0u;
        const float    off   = (is_2_5 != 0u)
            ? (-8.0f + static_cast<float>(coset))
            : (-4.0f + static_cast<float>(coset));

        const uint32_t k_base = g * 96u + blk * 24u + j0;
        const float w0 = (k_base + 0u < K)
            ? (off + static_cast<float>(((cw24 >> (j0 + 0u)) & 1u) << 1u)
                   + static_cast<float>(((h24  >> (j0 + 0u)) & 1u) << 2u)
                   + static_cast<float>(((k24  >> (j0 + 0u)) & 1u) << 3u)) * sc
            : 0.0f;
        const float w1 = (k_base + 1u < K)
            ? (off + static_cast<float>(((cw24 >> (j0 + 1u)) & 1u) << 1u)
                   + static_cast<float>(((h24  >> (j0 + 1u)) & 1u) << 2u)
                   + static_cast<float>(((k24  >> (j0 + 1u)) & 1u) << 3u)) * sc
            : 0.0f;
        const float w2 = (k_base + 2u < K)
            ? (off + static_cast<float>(((cw24 >> (j0 + 2u)) & 1u) << 1u)
                   + static_cast<float>(((h24  >> (j0 + 2u)) & 1u) << 2u)
                   + static_cast<float>(((k24  >> (j0 + 2u)) & 1u) << 3u)) * sc
            : 0.0f;

        for (uint32_t r = 0u; r < m_lim; ++r) {
            const uint64_t a_row = static_cast<uint64_t>(r) * static_cast<uint64_t>(K);
            float sum3 = 0.0f;
            if (k_base + 0u < K) sum3 = fmaf(klearu_bf16_to_f32(A[a_row + k_base + 0u]), w0, sum3);
            if (k_base + 1u < K) sum3 = fmaf(klearu_bf16_to_f32(A[a_row + k_base + 1u]), w1, sum3);
            if (k_base + 2u < K) sum3 = fmaf(klearu_bf16_to_f32(A[a_row + k_base + 2u]), w2, sum3);
            acc[r] += sum3;
        }
    }

    const float bv = (has_bias != 0u && bias != nullptr) ? klearu_bf16_to_f32(bias[col]) : 0.0f;
    for (uint32_t r = 0u; r < m_lim; ++r) {
        float s = subwave32_reduce_sum(acc[r]);
        if (lane32 == 0u) {
            const uint64_t c_idx = static_cast<uint64_t>(r) * static_cast<uint64_t>(N) + col;
            if (has_bias != 0u) s += bv;
            if (add_c != 0u)    s += klearu_bf16_to_f32(C[c_idx]);
            C[c_idx] = klearu_f32_to_bf16(s);
        }
    }
}

// Tiled GEMM (M > 8): Grid (ceil(N/32), ceil(M/32), 1), Block (16, 16, 1)
// BM=32, BN=32, BK=24 (1 Leech Lambda_24 block per K-step), 2x2 FP32 micro-tile.
extern "C" __global__ __launch_bounds__(256) void sgemm_leech_bf16(
    const uint16_t* A,
    const uint8_t* B_codes,
    const uint16_t* B_scales,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 24u;

    __shared__ float As[32][25];
    __shared__ float Bs[32][25];

    const uint32_t is_2_5     = flags & 1u;
    const uint32_t has_bias   = (flags >> 1u) & 1u;
    const uint32_t add_c      = (flags >> 2u) & 1u;
    const uint32_t gpr        = (K + 95u) / 96u;
    const uint32_t bpg        = (is_2_5 != 0u) ? 30u : 18u;
    const uint32_t total_blks = (K + BK - 1u) / BK;

    const uint32_t m0  = blockIdx.y * BM;
    const uint32_t n0  = blockIdx.x * BN;
    const uint32_t tid = threadIdx.y * 16u + threadIdx.x; // 0..255

    const uint32_t br_loc = tid >> 3u;       // 0..31
    const uint32_t j0     = (tid & 7u) * 3u; // 0, 3, 6, 9, 12, 15, 18, 21
    const uint32_t br     = n0 + br_loc;
    const uint64_t b_scale_row = static_cast<uint64_t>(br) * static_cast<uint64_t>(gpr);
    const uint64_t b_code_row  = static_cast<uint64_t>(br) * static_cast<uint64_t>(gpr) * static_cast<uint64_t>(bpg);

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    const uint32_t r0 = threadIdx.y * 2u;
    const uint32_t c0 = threadIdx.x * 2u;

    for (uint32_t blk_global = 0u; blk_global < total_blks; ++blk_global) {
        const uint32_t k0  = blk_global * BK;
        const uint32_t g   = blk_global >> 2u;
        const uint32_t blk = blk_global & 3u;

        // Load A tile [32, 24] = 768 elements (3 elements per thread across 256 threads)
        #pragma unroll
        for (uint32_t step = 0u; step < 3u; ++step) {
            const uint32_t idx = tid + step * 256u;
            const uint32_t ar  = idx / BK;
            const uint32_t ac  = idx % BK;
            const uint32_t gr  = m0 + ar;
            const uint32_t gk  = k0 + ac;
            As[ar][ac] = (gr < M && gk < K)
                ? klearu_bf16_to_f32(A[static_cast<uint64_t>(gr) * static_cast<uint64_t>(K) + gk])
                : 0.0f;
        }

        // Dequantize B tile [32, 24] directly from zero-LUT Leech codes in registers
        if (br < N) {
            const float sc = klearu_bf16_to_f32(B_scales[b_scale_row + g]);
            if (sc != 0.0f) {
                const uint64_t w     = leech_unpack_block_word(B_codes + b_code_row + static_cast<uint64_t>(g) * bpg, blk, is_2_5);
                const uint32_t msg12 = static_cast<uint32_t>(w & 0xFFFu);
                const uint32_t cw24  = leech_golay_encode(msg12);
                const uint32_t h_lo  = static_cast<uint32_t>((w >> 12u) & 0x7FFFFFu);
                const uint32_t coset = static_cast<uint32_t>((w >> 35u) & 1u);
                const uint32_t h23   = (klearu_popc(h_lo) ^ coset) & 1u;
                const uint32_t h24   = h_lo | (h23 << 23u);
                const uint32_t k24   = (is_2_5 != 0u) ? static_cast<uint32_t>((w >> 36u) & 0xFFFFFFu) : 0u;
                const float    off   = (is_2_5 != 0u)
                    ? (-8.0f + static_cast<float>(coset))
                    : (-4.0f + static_cast<float>(coset));

                #pragma unroll
                for (uint32_t u = 0u; u < 3u; ++u) {
                    const uint32_t j = j0 + u;
                    if (k0 + j < K) {
                        const float zj = off
                            + static_cast<float>(((cw24 >> j) & 1u) << 1u)
                            + static_cast<float>(((h24  >> j) & 1u) << 2u)
                            + static_cast<float>(((k24  >> j) & 1u) << 3u);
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

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < BK; ++kk) {
            const float a0 = As[r0 + 0u][kk];
            const float a1 = As[r0 + 1u][kk];
            const float b0 = Bs[c0 + 0u][kk];
            const float b1 = Bs[c0 + 1u][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }

        __syncthreads();
    }

    const uint32_t gr0 = m0 + r0;
    const uint32_t gr1 = gr0 + 1u;
    const uint32_t gc0 = n0 + c0;
    const uint32_t gc1 = gc0 + 1u;
    const float bv0 = (has_bias != 0u && bias != nullptr && gc0 < N) ? klearu_bf16_to_f32(bias[gc0]) : 0.0f;
    const float bv1 = (has_bias != 0u && bias != nullptr && gc1 < N) ? klearu_bf16_to_f32(bias[gc1]) : 0.0f;

    if (gr0 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr0) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc00 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc01 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
    if (gr1 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr1) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc10 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc11 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
}

// ============================================================================
// 4, 5, 6, 7. Block-32 Q8_0 and Q4_0 Dequant-GEMV & Tiled GEMM (BF16 I/O)
//             flags: bit0 = has_bias, bit1 = add_c
//             B_scales_fp16: IEEE binary16 scales [N, K/32]
// ============================================================================

// Q8_0 GEMV (M <= 8): Grid (ceil(N/8), 1, 1), Block (256, 1, 1) -> 8 x 32-lane sub-waves.
extern "C" __global__ __launch_bounds__(256) void gemv_q8_0_nt_bf16(
    const uint16_t* A,
    const uint8_t* B_data,
    const uint16_t* B_scales_fp16,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    const uint32_t lane32   = threadIdx.x & 31u;
    const uint32_t sub_wave = threadIdx.x >> 5u; // 0..7
    const uint32_t col      = blockIdx.x * 8u + sub_wave;
    if (col >= N) return;

    const uint32_t has_bias = flags & 1u;
    const uint32_t add_c    = (flags >> 1u) & 1u;
    const uint32_t m_lim    = klearu_min_u32(M, 8u);
    const uint32_t n_groups = K >> 5u;

    const uint64_t scale_row = static_cast<uint64_t>(col) * static_cast<uint64_t>(n_groups);
    const uint64_t data_row  = static_cast<uint64_t>(col) * static_cast<uint64_t>(K);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc   = klearu_fp16_to_f32(B_scales_fp16[scale_row + g]);
        const int8_t qv  = static_cast<int8_t>(B_data[data_row + (static_cast<uint64_t>(g) << 5u) + lane32]);
        const float w    = static_cast<float>(qv) * sc;
        const uint32_t k_idx = (g << 5u) + lane32;
        for (uint32_t r = 0u; r < m_lim; ++r) {
            acc[r] = fmaf(
                klearu_bf16_to_f32(A[static_cast<uint64_t>(r) * static_cast<uint64_t>(K) + k_idx]),
                w,
                acc[r]
            );
        }
    }

    const float bv = (has_bias != 0u && bias != nullptr) ? klearu_bf16_to_f32(bias[col]) : 0.0f;
    for (uint32_t r = 0u; r < m_lim; ++r) {
        float s = subwave32_reduce_sum(acc[r]);
        if (lane32 == 0u) {
            const uint64_t c_idx = static_cast<uint64_t>(r) * static_cast<uint64_t>(N) + col;
            if (has_bias != 0u) s += bv;
            if (add_c != 0u)    s += klearu_bf16_to_f32(C[c_idx]);
            C[c_idx] = klearu_f32_to_bf16(s);
        }
    }
}

// Q4_0 GEMV (M <= 8): Grid (ceil(N/8), 1, 1), Block (256, 1, 1) -> 8 x 32-lane sub-waves.
extern "C" __global__ __launch_bounds__(256) void gemv_q4_0_nt_bf16(
    const uint16_t* A,
    const uint8_t* B_data,
    const uint16_t* B_scales_fp16,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    const uint32_t lane32   = threadIdx.x & 31u;
    const uint32_t sub_wave = threadIdx.x >> 5u; // 0..7
    const uint32_t col      = blockIdx.x * 8u + sub_wave;
    if (col >= N) return;

    const uint32_t has_bias = flags & 1u;
    const uint32_t add_c    = (flags >> 1u) & 1u;
    const uint32_t m_lim    = klearu_min_u32(M, 8u);
    const uint32_t n_groups = K >> 5u;

    const uint64_t scale_row = static_cast<uint64_t>(col) * static_cast<uint64_t>(n_groups);
    const uint64_t data_row  = static_cast<uint64_t>(col) * static_cast<uint64_t>(K >> 1u);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc       = klearu_fp16_to_f32(B_scales_fp16[scale_row + g]);
        const uint8_t packed = B_data[data_row + (static_cast<uint64_t>(g) << 4u) + (lane32 >> 1u)];
        const uint32_t nib   = ((lane32 & 1u) == 0u)
            ? (static_cast<uint32_t>(packed) & 15u)
            : (static_cast<uint32_t>(packed) >> 4u);
        const float w        = static_cast<float>(static_cast<int32_t>(nib) - 8) * sc;
        const uint32_t k_idx = (g << 5u) + lane32;
        for (uint32_t r = 0u; r < m_lim; ++r) {
            acc[r] = fmaf(
                klearu_bf16_to_f32(A[static_cast<uint64_t>(r) * static_cast<uint64_t>(K) + k_idx]),
                w,
                acc[r]
            );
        }
    }

    const float bv = (has_bias != 0u && bias != nullptr) ? klearu_bf16_to_f32(bias[col]) : 0.0f;
    for (uint32_t r = 0u; r < m_lim; ++r) {
        float s = subwave32_reduce_sum(acc[r]);
        if (lane32 == 0u) {
            const uint64_t c_idx = static_cast<uint64_t>(r) * static_cast<uint64_t>(N) + col;
            if (has_bias != 0u) s += bv;
            if (add_c != 0u)    s += klearu_bf16_to_f32(C[c_idx]);
            C[c_idx] = klearu_f32_to_bf16(s);
        }
    }
}

// Q8_0 Tiled GEMM: Grid (ceil(N/32), ceil(M/32), 1), Block (16, 16, 1)
// BM=32, BN=32, BK=32, 2x2 FP32 register micro-tile.
extern "C" __global__ __launch_bounds__(256) void sgemm_q8_0_nt_bf16(
    const uint16_t* A,
    const uint8_t* B_data,
    const uint16_t* B_scales_fp16,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    const uint32_t has_bias = flags & 1u;
    const uint32_t add_c    = (flags >> 1u) & 1u;
    const uint32_t n_groups = K >> 5u;

    const uint32_t m0  = blockIdx.y * BM;
    const uint32_t n0  = blockIdx.x * BN;
    const uint32_t tid = threadIdx.y * 16u + threadIdx.x; // 0..255

    const uint32_t lr = tid >> 3u;        // 0..31 row within tile
    const uint32_t lc = (tid & 7u) << 2u; // 0, 4, 8, ..., 28 col within BK=32
    const uint32_t gr = m0 + lr;
    const uint32_t br = n0 + lr;

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    const uint32_t r0 = threadIdx.y * 2u;
    const uint32_t c0 = threadIdx.x * 2u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        // Load A tile [32, 32] (4 elements per thread)
        if (gr < M) {
            const uint64_t a_off = static_cast<uint64_t>(gr) * static_cast<uint64_t>(K) + k0 + lc;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                As[lr][lc + u] = (k0 + lc + u < K) ? klearu_bf16_to_f32(A[a_off + u]) : 0.0f;
            }
        } else {
            As[lr][lc + 0u] = 0.0f;
            As[lr][lc + 1u] = 0.0f;
            As[lr][lc + 2u] = 0.0f;
            As[lr][lc + 3u] = 0.0f;
        }

        // Load & dequantize B tile [32, 32] Q8_0 (4 signed i8 * 1 fp16 scale per thread)
        if (br < N) {
            const float sc = klearu_fp16_to_f32(
                B_scales_fp16[static_cast<uint64_t>(br) * static_cast<uint64_t>(n_groups) + (k0 >> 5u)]
            );
            const uint64_t b_off = static_cast<uint64_t>(br) * static_cast<uint64_t>(K) + k0 + lc;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (k0 + lc + u < K) {
                    const int8_t qv = static_cast<int8_t>(B_data[b_off + u]);
                    Bs[lr][lc + u] = static_cast<float>(qv) * sc;
                } else {
                    Bs[lr][lc + u] = 0.0f;
                }
            }
        } else {
            Bs[lr][lc + 0u] = 0.0f;
            Bs[lr][lc + 1u] = 0.0f;
            Bs[lr][lc + 2u] = 0.0f;
            Bs[lr][lc + 3u] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < BK; ++kk) {
            const float a0 = As[r0 + 0u][kk];
            const float a1 = As[r0 + 1u][kk];
            const float b0 = Bs[c0 + 0u][kk];
            const float b1 = Bs[c0 + 1u][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }

        __syncthreads();
    }

    const uint32_t gr0 = m0 + r0;
    const uint32_t gr1 = gr0 + 1u;
    const uint32_t gc0 = n0 + c0;
    const uint32_t gc1 = gc0 + 1u;
    const float bv0 = (has_bias != 0u && bias != nullptr && gc0 < N) ? klearu_bf16_to_f32(bias[gc0]) : 0.0f;
    const float bv1 = (has_bias != 0u && bias != nullptr && gc1 < N) ? klearu_bf16_to_f32(bias[gc1]) : 0.0f;

    if (gr0 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr0) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc00 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc01 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
    if (gr1 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr1) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc10 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc11 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
}

// Q4_0 Tiled GEMM: Grid (ceil(N/32), ceil(M/32), 1), Block (16, 16, 1)
// BM=32, BN=32, BK=32, 2x2 FP32 register micro-tile.
extern "C" __global__ __launch_bounds__(256) void sgemm_q4_0_nt_bf16(
    const uint16_t* A,
    const uint8_t* B_data,
    const uint16_t* B_scales_fp16,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    const uint32_t has_bias = flags & 1u;
    const uint32_t add_c    = (flags >> 1u) & 1u;
    const uint32_t n_groups = K >> 5u;
    const uint32_t half_k   = K >> 1u;

    const uint32_t m0  = blockIdx.y * BM;
    const uint32_t n0  = blockIdx.x * BN;
    const uint32_t tid = threadIdx.y * 16u + threadIdx.x; // 0..255

    const uint32_t lr = tid >> 3u;        // 0..31
    const uint32_t lc = (tid & 7u) << 2u; // 0, 4, 8, ..., 28
    const uint32_t gr = m0 + lr;
    const uint32_t br = n0 + lr;

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    const uint32_t r0 = threadIdx.y * 2u;
    const uint32_t c0 = threadIdx.x * 2u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        // Load A tile [32, 32] (4 elements per thread)
        if (gr < M) {
            const uint64_t a_off = static_cast<uint64_t>(gr) * static_cast<uint64_t>(K) + k0 + lc;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                As[lr][lc + u] = (k0 + lc + u < K) ? klearu_bf16_to_f32(A[a_off + u]) : 0.0f;
            }
        } else {
            As[lr][lc + 0u] = 0.0f;
            As[lr][lc + 1u] = 0.0f;
            As[lr][lc + 2u] = 0.0f;
            As[lr][lc + 3u] = 0.0f;
        }

        // Load & dequantize B tile [32, 32] Q4_0 (2 packed bytes -> 4 floats per thread)
        if (br < N) {
            const float sc = klearu_fp16_to_f32(
                B_scales_fp16[static_cast<uint64_t>(br) * static_cast<uint64_t>(n_groups) + (k0 >> 5u)]
            );
            const uint64_t b_off = static_cast<uint64_t>(br) * static_cast<uint64_t>(half_k)
                                 + (k0 >> 1u) + (lc >> 1u);
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t k_lo = k0 + lc + 2u * p;
                if (k_lo + 1u < K) {
                    const uint8_t packed = B_data[b_off + p];
                    const int32_t lo = static_cast<int32_t>(packed & 15u) - 8;
                    const int32_t hi = static_cast<int32_t>(packed >> 4u) - 8;
                    Bs[lr][lc + 2u * p + 0u] = static_cast<float>(lo) * sc;
                    Bs[lr][lc + 2u * p + 1u] = static_cast<float>(hi) * sc;
                } else {
                    Bs[lr][lc + 2u * p + 0u] = 0.0f;
                    Bs[lr][lc + 2u * p + 1u] = 0.0f;
                }
            }
        } else {
            Bs[lr][lc + 0u] = 0.0f;
            Bs[lr][lc + 1u] = 0.0f;
            Bs[lr][lc + 2u] = 0.0f;
            Bs[lr][lc + 3u] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < BK; ++kk) {
            const float a0 = As[r0 + 0u][kk];
            const float a1 = As[r0 + 1u][kk];
            const float b0 = Bs[c0 + 0u][kk];
            const float b1 = Bs[c0 + 1u][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }

        __syncthreads();
    }

    const uint32_t gr0 = m0 + r0;
    const uint32_t gr1 = gr0 + 1u;
    const uint32_t gc0 = n0 + c0;
    const uint32_t gc1 = gc0 + 1u;
    const float bv0 = (has_bias != 0u && bias != nullptr && gc0 < N) ? klearu_bf16_to_f32(bias[gc0]) : 0.0f;
    const float bv1 = (has_bias != 0u && bias != nullptr && gc1 < N) ? klearu_bf16_to_f32(bias[gc1]) : 0.0f;

    if (gr0 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr0) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc00 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc01 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
    if (gr1 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr1) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc10 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc11 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
}

// ============================================================================
// 8 & 9. Kerdock MUB ETF GPU Kernels
// ============================================================================

// mode == 0 (analysis):  in[batch, dim] -> out[batch, num_bases, dim]
// mode == 1 (synthesis): in[batch, num_bases, dim] -> out[batch, dim]
extern "C" __global__ __launch_bounds__(256) void etf_apply_signs_bf16(
    const uint16_t* in_buf,
    const uint32_t* sign_masks_u32,
    uint16_t* out_buf,
    uint32_t batch,
    uint32_t dim,
    uint32_t num_bases,
    uint32_t words_per_base,
    uint32_t mode,
    float scale
) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (mode == 0u) {
        const uint64_t total = static_cast<uint64_t>(batch)
                             * static_cast<uint64_t>(num_bases)
                             * static_cast<uint64_t>(dim);
        if (gid >= total) return;
        const uint32_t i   = static_cast<uint32_t>(gid % static_cast<uint64_t>(dim));
        const uint64_t tmp = gid / static_cast<uint64_t>(dim);
        const uint32_t m   = static_cast<uint32_t>(tmp % static_cast<uint64_t>(num_bases));
        const uint64_t b   = tmp / static_cast<uint64_t>(num_bases);
        const uint32_t word = sign_masks_u32[static_cast<uint64_t>(m) * static_cast<uint64_t>(words_per_base) + (i >> 5u)];
        const float s = (((word >> (i & 31u)) & 1u) != 0u) ? -scale : scale;
        out_buf[gid] = klearu_f32_to_bf16(klearu_bf16_to_f32(in_buf[b * static_cast<uint64_t>(dim) + i]) * s);
    } else {
        const uint64_t total = static_cast<uint64_t>(batch) * static_cast<uint64_t>(dim);
        if (gid >= total) return;
        const uint32_t i = static_cast<uint32_t>(gid % static_cast<uint64_t>(dim));
        const uint64_t b = gid / static_cast<uint64_t>(dim);
        float acc = 0.0f;
        const uint64_t base_off = b * static_cast<uint64_t>(num_bases) * static_cast<uint64_t>(dim);
        for (uint32_t m = 0u; m < num_bases; ++m) {
            const uint32_t word = sign_masks_u32[static_cast<uint64_t>(m) * static_cast<uint64_t>(words_per_base) + (i >> 5u)];
            const float s = (((word >> (i & 31u)) & 1u) != 0u) ? -scale : scale;
            acc = fmaf(
                klearu_bf16_to_f32(in_buf[base_off + static_cast<uint64_t>(m) * static_cast<uint64_t>(dim) + i]),
                s,
                acc
            );
        }
        out_buf[gid] = klearu_f32_to_bf16(acc);
    }
}

// Per-row affine gate_scale * h + gate_bias, SiLU, deterministic top-k sparse keep, * out_scale.
// Grid: (batch, 1, 1), Block: (256, 1, 1) (supports any blockDim.x <= 256 on both Wave32 and Wave64).
extern "C" __global__ __launch_bounds__(256) void etf_topk_silu_affine_bf16(
    const uint16_t* in_buf,
    const uint16_t* gate_scale,
    const uint16_t* gate_bias,
    const uint16_t* out_scale,
    uint16_t* out_buf,
    uint32_t atoms,
    uint32_t top_k
) {
    __shared__ float    partial[32];
    __shared__ uint32_t tie_cnt[256];

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t row_off = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(atoms);

    if (top_k == 0u || top_k >= atoms) {
        for (uint32_t i = tid; i < atoms; i += tpg) {
            const float u = fmaf(
                klearu_bf16_to_f32(gate_scale[i]),
                klearu_bf16_to_f32(in_buf[row_off + i]),
                klearu_bf16_to_f32(gate_bias[i])
            );
            const float a = u / (1.0f + expf(-u));
            out_buf[row_off + i] = klearu_f32_to_bf16(a * klearu_bf16_to_f32(out_scale[i]));
        }
        return;
    }

    // Pass 1: compute SiLU activations into out_buf and track exact stored bf16 max |a|.
    float local_max = 0.0f;
    for (uint32_t i = tid; i < atoms; i += tpg) {
        const float u = fmaf(
            klearu_bf16_to_f32(gate_scale[i]),
            klearu_bf16_to_f32(in_buf[row_off + i]),
            klearu_bf16_to_f32(gate_bias[i])
        );
        const float a = u / (1.0f + expf(-u));
        const uint16_t a_bf = klearu_f32_to_bf16(a);
        out_buf[row_off + i] = a_bf;
        local_max = fmaxf(local_max, fabsf(klearu_bf16_to_f32(a_bf)));
    }
    __syncthreads();
    float hi = block_reduce_max(local_max, partial);
    float lo = 0.0f;

    // 24-step binary search for exact top-k magnitude threshold in [lo, hi].
    for (uint32_t iter = 0u; iter < 24u; ++iter) {
        const float mid = 0.5f * (lo + hi);
        uint32_t cnt = 0u;
        for (uint32_t i = tid; i < atoms; i += tpg) {
            if (fabsf(klearu_bf16_to_f32(out_buf[row_off + i])) > mid) {
                cnt += 1u;
            }
        }
        const uint32_t total_gt = static_cast<uint32_t>(block_reduce_sum(static_cast<float>(cnt), partial) + 0.5f);
        if (total_gt >= top_k) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Count strictly above hi and tie candidates in [lo, hi].
    uint32_t my_gt  = 0u;
    uint32_t my_tie = 0u;
    for (uint32_t i = tid; i < atoms; i += tpg) {
        const float aa = fabsf(klearu_bf16_to_f32(out_buf[row_off + i]));
        if (aa > hi) {
            my_gt += 1u;
        } else if (aa >= lo) {
            my_tie += 1u;
        }
    }
    const uint32_t strict_gt = static_cast<uint32_t>(block_reduce_sum(static_cast<float>(my_gt), partial) + 0.5f);
    const uint32_t rem = (top_k > strict_gt) ? (top_k - strict_gt) : 0u;

    tie_cnt[tid] = my_tie;
    __syncthreads();
    if (tid == 0u) {
        uint32_t run = 0u;
        for (uint32_t t = 0u; t < tpg; ++t) {
            const uint32_t c = tie_cnt[t];
            tie_cnt[t] = run;
            run += c;
        }
    }
    __syncthreads();

    uint32_t tie_rank = tie_cnt[tid];
    for (uint32_t i = tid; i < atoms; i += tpg) {
        const float a  = klearu_bf16_to_f32(out_buf[row_off + i]);
        const float aa = fabsf(a);
        bool keep = false;
        if (aa > hi) {
            keep = true;
        } else if (aa >= lo) {
            if (tie_rank < rem) {
                keep = true;
            }
            tie_rank += 1u;
        }
        out_buf[row_off + i] = keep
            ? klearu_f32_to_bf16(a * klearu_bf16_to_f32(out_scale[i]))
            : static_cast<uint16_t>(0u);
    }
}

// ============================================================================
// 10. LDR Radix-2 FFT GPU Operator (`ldr_fft_apply_bf16`, power-of-2 n <= 1024)
//     Grid: (batch, 1, 1), Block: (min(n, 512), 1, 1) (also safe for tpg >= n/4)
// ============================================================================
extern "C" __global__ __launch_bounds__(512) void ldr_fft_apply_bf16(
    const uint16_t* x,
    const float2* g_hat,
    const float2* h_hat,
    const float2* twist,
    uint16_t* out,
    uint32_t n,
    uint32_t alpha,
    uint32_t log2_n
) {
    __shared__ float2 work[1024];

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t row_off = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(n);

    if (alpha == 0u) {
        for (uint32_t idx = tid; idx < n; idx += tpg) {
            out[row_off + idx] = static_cast<uint16_t>(0u);
        }
        return;
    }

    const uint32_t elems = (n > tpg) ? ((n + tpg - 1u) / tpg) : 1u;
    float2   tw_reg[4];
    float2   fx_tw[4];
    float2   acc[4];
    uint32_t br_idx[4];

    for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
        const uint32_t idx = tid + p * tpg;
        if (idx < n) {
            br_idx[p] = ldr_bit_reverse(idx, log2_n);
            tw_reg[p] = twist[idx];
            acc[p]    = klearu_f2(0.0f, 0.0f);
            const float xv = klearu_bf16_to_f32(x[row_off + idx]);
            work[br_idx[p]] = ldr_cscale(tw_reg[p], xv);
        }
    }
    __syncthreads();

    ldr_block_fft(work, n, log2_n, tid, tpg, false);

    for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
        const uint32_t idx = tid + p * tpg;
        if (idx < n) {
            fx_tw[p] = work[idx];
        }
    }
    __syncthreads();

    for (uint32_t j = 0u; j < alpha; ++j) {
        const uint64_t gen_off = static_cast<uint64_t>(j) * static_cast<uint64_t>(n);
        for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
            const uint32_t idx = tid + p * tpg;
            if (idx < n) {
                work[br_idx[p]] = ldr_cmul(h_hat[gen_off + idx], fx_tw[p]);
            }
        }
        __syncthreads();

        ldr_block_fft(work, n, log2_n, tid, tpg, true);

        float u_re[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
            const uint32_t idx = tid + p * tpg;
            if (idx < n) {
                const float2 z = work[idx];
                u_re[p] = z.x * tw_reg[p].x + z.y * tw_reg[p].y;
            }
        }
        __syncthreads();

        for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
            const uint32_t idx = tid + p * tpg;
            if (idx < n) {
                work[br_idx[p]] = klearu_f2(u_re[p], 0.0f);
            }
        }
        __syncthreads();

        ldr_block_fft(work, n, log2_n, tid, tpg, false);

        for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
            const uint32_t idx = tid + p * tpg;
            if (idx < n) {
                acc[p] = ldr_cadd(acc[p], ldr_cmul(g_hat[gen_off + idx], work[idx]));
            }
        }
        __syncthreads();
    }

    for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
        const uint32_t idx = tid + p * tpg;
        if (idx < n) {
            work[br_idx[p]] = acc[p];
        }
    }
    __syncthreads();

    ldr_block_fft(work, n, log2_n, tid, tpg, true);

    for (uint32_t p = 0u; p < elems && p < 4u; ++p) {
        const uint32_t idx = tid + p * tpg;
        if (idx < n) {
            out[row_off + idx] = klearu_f32_to_bf16(work[idx].x);
        }
    }
}

// ============================================================================
// 11. Symplectic Sp(2n) Conservative Bias + Activation (`symplectic_bias_act_bf16`)
//     act_kind: 0 = Tanh(clamp(v, -15, 15)), 1 = SiLU, 2 = Sigmoid
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void symplectic_bias_act_bf16(
    uint16_t* x,
    const uint16_t* bias,
    uint32_t hidden,
    uint32_t act_kind,
    uint32_t total
) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (gid >= static_cast<uint64_t>(total) || hidden == 0u) return;

    const float v = klearu_bf16_to_f32(x[gid])
                  + klearu_bf16_to_f32(bias[gid % static_cast<uint64_t>(hidden)]);
    float y;
    if (act_kind == 0u) {
        y = tanhf(klearu_clamp_f32(v, -15.0f, 15.0f));
    } else if (act_kind == 1u) {
        y = v / (1.0f + expf(-v));
    } else {
        y = 1.0f / (1.0f + expf(-v));
    }
    x[gid] = klearu_f32_to_bf16(y);
}

// ============================================================================
// 12, 13, 14. Tropical (max, +) Semiring GPU Kernels (Zero Multiplications!)
// ============================================================================

// FP32 Tropical Matmul: C[i, j] = max_p (A[i, p] + B[j, p]).
// Grid: (ceil(N/16), ceil(M/16), 1), Block: (16, 16, 1)
extern "C" __global__ __launch_bounds__(256) void tropical_matmul_nt_f32(
    const float* A,
    const float* B,
    float* C,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];

    const uint32_t row   = blockIdx.y * 16u + threadIdx.y;
    const uint32_t col   = blockIdx.x * 16u + threadIdx.x;
    const uint32_t b_row = blockIdx.x * 16u + threadIdx.y;
    const float neg_inf  = klearu_neg_inf();
    float best = neg_inf;

    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t gk = k0 + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < M && gk < K)
            ? A[static_cast<uint64_t>(row) * static_cast<uint64_t>(K) + gk]
            : neg_inf;
        Bs[threadIdx.y][threadIdx.x] = (b_row < N && gk < K)
            ? B[static_cast<uint64_t>(b_row) * static_cast<uint64_t>(K) + gk]
            : neg_inf;
        __syncthreads();

        const uint32_t k_lim = klearu_min_u32(16u, K - k0);
        for (uint32_t p = 0u; p < k_lim; ++p) {
            best = fmaxf(best, As[threadIdx.y][p] + Bs[threadIdx.x][p]);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<uint64_t>(row) * static_cast<uint64_t>(N) + col] = best;
    }
}

// 100% multiplier-free INT8 Tropical Matmul: C[i, j] = max_p (int(A[i, p]) + int(B[j, p])).
// Grid: (ceil(N/16), ceil(M/16), 1), Block: (16, 16, 1)
extern "C" __global__ __launch_bounds__(256) void tropical_matmul_nt_i8(
    const int8_t* A,
    const int8_t* B,
    int16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    __shared__ int8_t As[16][17];
    __shared__ int8_t Bs[16][17];

    const uint32_t row   = blockIdx.y * 16u + threadIdx.y;
    const uint32_t col   = blockIdx.x * 16u + threadIdx.x;
    const uint32_t b_row = blockIdx.x * 16u + threadIdx.y;
    int32_t best = -32768;

    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t gk = k0 + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < M && gk < K)
            ? A[static_cast<uint64_t>(row) * static_cast<uint64_t>(K) + gk]
            : static_cast<int8_t>(-128);
        Bs[threadIdx.y][threadIdx.x] = (b_row < N && gk < K)
            ? B[static_cast<uint64_t>(b_row) * static_cast<uint64_t>(K) + gk]
            : static_cast<int8_t>(-128);
        __syncthreads();

        const uint32_t k_lim = klearu_min_u32(16u, K - k0);
        for (uint32_t p = 0u; p < k_lim; ++p) {
            const int32_t s = static_cast<int32_t>(As[threadIdx.y][p])
                            + static_cast<int32_t>(Bs[threadIdx.x][p]);
            best = klearu_max_i32(best, s);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<uint64_t>(row) * static_cast<uint64_t>(N) + col] = static_cast<int16_t>(best);
    }
}

// Sign-split log-magnitude lift of bf16 [rows, d] -> f32 [rows, 2*d] (+ optional opposite-sign layout).
extern "C" __global__ __launch_bounds__(256) void tropical_lift_bf16_to_f32(
    const uint16_t* src,
    float* dst_same,
    float* dst_opp,
    uint32_t rows,
    uint32_t d,
    uint32_t write_opp
) {
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(d);
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                         + static_cast<uint64_t>(threadIdx.x);
    if (gid >= total) return;

    const uint64_t row = gid / static_cast<uint64_t>(d);
    const uint32_t p   = static_cast<uint32_t>(gid % static_cast<uint64_t>(d));
    const float    v   = klearu_bf16_to_f32(src[gid]);

    constexpr float EPS     = 1e-7f;
    constexpr float FLOOR   = -1000.0f;
    constexpr float LOG_MIN = -18.0f;
    constexpr float LOG_MAX = 18.0f;

    float pos_v = FLOOR;
    float neg_v = FLOOR;
    if (v > EPS) {
        pos_v = klearu_clamp_f32(logf(v), LOG_MIN, LOG_MAX);
    } else if (v < -EPS) {
        neg_v = klearu_clamp_f32(logf(-v), LOG_MIN, LOG_MAX);
    }

    const uint64_t out_base = row * (2ULL * static_cast<uint64_t>(d));
    dst_same[out_base + p]     = pos_v;
    dst_same[out_base + d + p] = neg_v;
    if (write_opp != 0u && dst_opp != nullptr) {
        dst_opp[out_base + p]     = neg_v;
        dst_opp[out_base + d + p] = pos_v;
    }
}

// ============================================================================
// 15, 16, 17. Algebraic Multigrid (AMG) 2D V-Cycle GPU Kernels
// ============================================================================

// Exact cell-centered Galerkin full-weighting 2D restriction R = (1/4) P^T: [C, H_f, W_f] -> [C, H_c, W_c].
extern "C" __global__ __launch_bounds__(256) void amg_restrict_2d_f32(
    const float* fine,
    float* coarse,
    uint32_t C,
    uint32_t H_f,
    uint32_t W_f,
    uint32_t H_c,
    uint32_t W_c
) {
    const uint32_t xc = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t yc = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t ch = blockIdx.z * blockDim.z + threadIdx.z;
    if (xc >= W_c || yc >= H_c || ch >= C || H_f == 0u || W_f == 0u) return;

    const float wt[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    const int32_t yb = static_cast<int32_t>(yc * 2u) - 1;
    const int32_t xb = static_cast<int32_t>(xc * 2u) - 1;
    const int32_t hf_max = static_cast<int32_t>(H_f) - 1;
    const int32_t wf_max = static_cast<int32_t>(W_f) - 1;
    const uint64_t fine_plane = static_cast<uint64_t>(ch)
                              * static_cast<uint64_t>(H_f)
                              * static_cast<uint64_t>(W_f);

    float acc = 0.0f;
    #pragma unroll
    for (int32_t dy = 0; dy < 4; ++dy) {
        const uint32_t yf = static_cast<uint32_t>(klearu_clamp_i32(yb + dy, 0, hf_max));
        const float wy = wt[dy];
        const uint64_t row_off = fine_plane + static_cast<uint64_t>(yf) * static_cast<uint64_t>(W_f);
        float row_acc = 0.0f;
        #pragma unroll
        for (int32_t dx = 0; dx < 4; ++dx) {
            const uint32_t xf = static_cast<uint32_t>(klearu_clamp_i32(xb + dx, 0, wf_max));
            row_acc = fmaf(wt[dx], fine[row_off + xf], row_acc);
        }
        acc = fmaf(wy, row_acc, acc);
    }

    coarse[static_cast<uint64_t>(ch) * static_cast<uint64_t>(H_c) * static_cast<uint64_t>(W_c)
         + static_cast<uint64_t>(yc) * static_cast<uint64_t>(W_c) + xc] = acc;
}

// Exact cell-centered 2D bilinear prolongation + scaled accumulate: fine += alpha * P(coarse).
extern "C" __global__ __launch_bounds__(256) void amg_prolong_add_2d_f32(
    const float* coarse,
    float* fine,
    uint32_t C,
    uint32_t H_f,
    uint32_t W_f,
    uint32_t H_c,
    uint32_t W_c,
    float alpha
) {
    const uint32_t xf = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t yf = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t ch = blockIdx.z * blockDim.z + threadIdx.z;
    if (xf >= W_f || yf >= H_f || ch >= C || H_c == 0u || W_c == 0u) return;

    const float pos_y = klearu_clamp_f32(
        (static_cast<float>(yf) + 0.5f) * (static_cast<float>(H_c) / static_cast<float>(H_f)) - 0.5f,
        0.0f,
        static_cast<float>(H_c - 1u)
    );
    const float pos_x = klearu_clamp_f32(
        (static_cast<float>(xf) + 0.5f) * (static_cast<float>(W_c) / static_cast<float>(W_f)) - 0.5f,
        0.0f,
        static_cast<float>(W_c - 1u)
    );
    const uint32_t y0 = static_cast<uint32_t>(floorf(pos_y));
    const uint32_t x0 = static_cast<uint32_t>(floorf(pos_x));
    const uint32_t y1 = klearu_min_u32(y0 + 1u, H_c - 1u);
    const uint32_t x1 = klearu_min_u32(x0 + 1u, W_c - 1u);
    const float ty = pos_y - static_cast<float>(y0);
    const float tx = pos_x - static_cast<float>(x0);

    const uint64_t c_plane = static_cast<uint64_t>(ch)
                           * static_cast<uint64_t>(H_c)
                           * static_cast<uint64_t>(W_c);
    const float v00 = coarse[c_plane + static_cast<uint64_t>(y0) * static_cast<uint64_t>(W_c) + x0];
    const float v01 = coarse[c_plane + static_cast<uint64_t>(y0) * static_cast<uint64_t>(W_c) + x1];
    const float v10 = coarse[c_plane + static_cast<uint64_t>(y1) * static_cast<uint64_t>(W_c) + x0];
    const float v11 = coarse[c_plane + static_cast<uint64_t>(y1) * static_cast<uint64_t>(W_c) + x1];

    const float top = fmaf(tx, v01 - v00, v00);
    const float bot = fmaf(tx, v11 - v10, v10);
    const float val = fmaf(ty, bot - top, top);

    const uint64_t f_idx = static_cast<uint64_t>(ch) * static_cast<uint64_t>(H_f) * static_cast<uint64_t>(W_f)
                         + static_cast<uint64_t>(yf) * static_cast<uint64_t>(W_f) + xf;
    fine[f_idx] = fmaf(alpha, val, fine[f_idx]);
}

// Damped 5-point Laplacian Jacobi smoother (mode=0), exact residual rhs - A*u (mode=1),
// or convex blend (1 - omega) * rhs + omega * u (mode=2) on [C, H, W].
extern "C" __global__ __launch_bounds__(256) void amg_jacobi_smooth_2d_f32(
    const float* u_in,
    const float* rhs,
    float* out,
    uint32_t C,
    uint32_t H,
    uint32_t W,
    float lambda,
    float omega,
    uint32_t mode
) {
    const uint32_t x  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y  = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t ch = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= W || y >= H || ch >= C) return;

    const uint64_t plane = static_cast<uint64_t>(ch)
                         * static_cast<uint64_t>(H)
                         * static_cast<uint64_t>(W);
    const uint64_t idx   = plane + static_cast<uint64_t>(y) * static_cast<uint64_t>(W) + x;
    const float uc = u_in[idx];
    const float f  = rhs[idx];

    if (mode == 2u) {
        out[idx] = fmaf(omega, uc - f, f);
        return;
    }

    const uint32_t ym = (y > 0u) ? (y - 1u) : 0u;
    const uint32_t yp = klearu_min_u32(y + 1u, H - 1u);
    const uint32_t xm = (x > 0u) ? (x - 1u) : 0u;
    const uint32_t xp = klearu_min_u32(x + 1u, W - 1u);

    const float neigh_sum = u_in[plane + static_cast<uint64_t>(ym) * static_cast<uint64_t>(W) + x]
                          + u_in[plane + static_cast<uint64_t>(yp) * static_cast<uint64_t>(W) + x]
                          + u_in[plane + static_cast<uint64_t>(y)  * static_cast<uint64_t>(W) + xm]
                          + u_in[plane + static_cast<uint64_t>(y)  * static_cast<uint64_t>(W) + xp];
    const float diag = 1.0f + 4.0f * lambda;

    if (mode == 1u) {
        // Exact residual r = rhs - (I - lambda * Delta) u
        out[idx] = f - (diag * uc - lambda * neigh_sum);
    } else {
        // Damped Jacobi step for (I - lambda * Delta) u = rhs
        const float u_jac = (f + lambda * neigh_sum) / diag;
        out[idx] = fmaf(omega, u_jac - uc, uc);
    }
}

// ============================================================================
// 18, 19, 20. MaxVol/ACA & Multi-Level FMM GPU Attention Support Kernels
// ============================================================================

// Gather `n_rows` rows of width `d` from `src` by `indices[0..n_rows]` into `dst`.
extern "C" __global__ __launch_bounds__(256) void gather_rows_bf16(
    const uint16_t* src,
    const uint32_t* indices,
    uint16_t* dst,
    uint32_t n_rows,
    uint32_t d
) {
    const uint64_t total = static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(d);
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                         + static_cast<uint64_t>(threadIdx.x);
    if (gid >= total) return;

    const uint64_t r     = gid / static_cast<uint64_t>(d);
    const uint32_t c     = static_cast<uint32_t>(gid % static_cast<uint64_t>(d));
    const uint32_t src_r = indices[r];
    dst[gid] = src[static_cast<uint64_t>(src_r) * static_cast<uint64_t>(d) + c];
}

// Per-row scaled logit shift-exp + row max & row sum (with optional column bias & normalization).
// Grid: (rows, 1, 1), Block: (tpg, 1, 1), tpg <= 256 (safe for 32/64/128/256 on Wave32 & Wave64).
// flags: bit0 = has_bias, bit1 = normalize.
extern "C" __global__ __launch_bounds__(256) void row_exp_shift_bf16(
    const uint16_t* logits,
    const float* col_bias,
    uint16_t* out_exp,
    float* row_max,
    float* row_sum,
    uint32_t cols,
    float scale,
    uint32_t flags
) {
    __shared__ float partial[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t row_off = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(cols);

    const uint32_t has_bias  = flags & 1u;
    const uint32_t normalize = (flags >> 1u) & 1u;

    float lmax = klearu_neg_inf();
    for (uint32_t j = tid; j < cols; j += tpg) {
        float v = klearu_bf16_to_f32(logits[row_off + j]) * scale;
        if (has_bias != 0u && col_bias != nullptr) v += col_bias[j];
        lmax = fmaxf(lmax, v);
    }
    float m_r = block_reduce_max(lmax, partial);
    if (!klearu_isfinite(m_r)) m_r = 0.0f;

    float lsum = 0.0f;
    for (uint32_t j = tid; j < cols; j += tpg) {
        float v = klearu_bf16_to_f32(logits[row_off + j]) * scale;
        if (has_bias != 0u && col_bias != nullptr) v += col_bias[j];
        const float e = expf(v - m_r);
        lsum += e;
        if (normalize == 0u) {
            out_exp[row_off + j] = klearu_f32_to_bf16(e);
        }
    }
    const float s_r = block_reduce_sum(lsum, partial);

    if (normalize != 0u) {
        const float inv_s = (s_r > 0.0f) ? (1.0f / s_r) : 0.0f;
        for (uint32_t j = tid; j < cols; j += tpg) {
            float v = klearu_bf16_to_f32(logits[row_off + j]) * scale;
            if (has_bias != 0u && col_bias != nullptr) v += col_bias[j];
            out_exp[row_off + j] = klearu_f32_to_bf16(expf(v - m_r) * inv_s);
        }
    }

    if (tid == 0u) {
        row_max[blockIdx.x] = m_r;
        row_sum[blockIdx.x] = s_r;
    }
}

// Online log-sum-exp merge of (o_add, m_add, l_add) into (o_acc, m_acc, l_acc),
// optionally scattering leaf row `blockIdx.x` into `dst_rows[blockIdx.x]`.
// Grid: (n_rows, 1, 1), Block: (tpg, 1, 1), tpg <= 256.
extern "C" __global__ __launch_bounds__(256) void fmm_far_accumulate_bf16(
    uint16_t* o_acc,
    float* m_acc,
    float* l_acc,
    const uint16_t* o_add,
    const float* m_add,
    const float* l_add,
    const uint32_t* dst_rows,
    uint32_t d,
    uint32_t use_indices
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint32_t row = blockIdx.x;
    const uint32_t dst_row = (use_indices != 0u && dst_rows != nullptr) ? dst_rows[row] : row;

    const float ma = m_acc[dst_row];
    const float la = l_acc[dst_row];
    const float mb = m_add[row];
    const float lb = l_add[row];

    float m_new;
    if (la <= 0.0f && lb <= 0.0f) {
        m_new = klearu_neg_inf();
    } else if (la <= 0.0f) {
        m_new = mb;
    } else if (lb <= 0.0f) {
        m_new = ma;
    } else {
        m_new = fmaxf(ma, mb);
    }

    const float w_old = (la > 0.0f) ? (la * expf(ma - m_new)) : 0.0f;
    const float w_new = (lb > 0.0f) ? (lb * expf(mb - m_new)) : 0.0f;
    const float l_new = w_old + w_new;
    const float inv_l = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;

    const uint64_t dst_off = static_cast<uint64_t>(dst_row) * static_cast<uint64_t>(d);
    const uint64_t src_off = static_cast<uint64_t>(row) * static_cast<uint64_t>(d);
    for (uint32_t c = tid; c < d; c += tpg) {
        const float cur = (w_old > 0.0f) ? klearu_bf16_to_f32(o_acc[dst_off + c]) : 0.0f;
        const float add = (w_new > 0.0f) ? klearu_bf16_to_f32(o_add[src_off + c]) : 0.0f;
        o_acc[dst_off + c] = klearu_f32_to_bf16((w_old * cur + w_new * add) * inv_l);
    }
    __syncthreads();
    if (tid == 0u) {
        m_acc[dst_row] = m_new;
        l_acc[dst_row] = l_new;
    }
}

// ============================================================================
// 21 & 22. Tiled BF16 GEMMs (`sgemm_bf16_nt`, `sgemm_bf16_nn`)
//          Grid: (ceil(N/32), ceil(M/32), 1), Block: (16, 16, 1)
//          BM=32, BN=32, BK=16, FP32 accumulation, 2x2 micro-tile.
//          flags: bit0 = has_bias, bit1 = add_c.
// ============================================================================

// C[M, N] = A[M, K] @ B[N, K]^T (+ optional bias + optional add_c)
extern "C" __global__ __launch_bounds__(256) void sgemm_bf16_nt(
    const uint16_t* A,
    const uint16_t* B,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 16u;

    __shared__ float As[32][17];
    __shared__ float Bs[32][17];

    const uint32_t has_bias = flags & 1u;
    const uint32_t add_c    = (flags >> 1u) & 1u;

    const uint32_t m0  = blockIdx.y * BM;
    const uint32_t n0  = blockIdx.x * BN;
    const uint32_t tid = threadIdx.y * 16u + threadIdx.x; // 0..255

    const uint32_t lr0 = tid >> 4u;  // 0..15
    const uint32_t lc  = tid & 15u;  // 0..15

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    const uint32_t r0 = threadIdx.y * 2u;
    const uint32_t c0 = threadIdx.x * 2u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t gk = k0 + lc;

        const uint32_t ar0 = m0 + lr0;
        const uint32_t ar1 = ar0 + 16u;
        As[lr0][lc]       = (ar0 < M && gk < K)
            ? klearu_bf16_to_f32(A[static_cast<uint64_t>(ar0) * static_cast<uint64_t>(K) + gk])
            : 0.0f;
        As[lr0 + 16u][lc] = (ar1 < M && gk < K)
            ? klearu_bf16_to_f32(A[static_cast<uint64_t>(ar1) * static_cast<uint64_t>(K) + gk])
            : 0.0f;

        const uint32_t br0 = n0 + lr0;
        const uint32_t br1 = br0 + 16u;
        Bs[lr0][lc]       = (br0 < N && gk < K)
            ? klearu_bf16_to_f32(B[static_cast<uint64_t>(br0) * static_cast<uint64_t>(K) + gk])
            : 0.0f;
        Bs[lr0 + 16u][lc] = (br1 < N && gk < K)
            ? klearu_bf16_to_f32(B[static_cast<uint64_t>(br1) * static_cast<uint64_t>(K) + gk])
            : 0.0f;

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < BK; ++kk) {
            const float a0 = As[r0 + 0u][kk];
            const float a1 = As[r0 + 1u][kk];
            const float b0 = Bs[c0 + 0u][kk];
            const float b1 = Bs[c0 + 1u][kk];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }

        __syncthreads();
    }

    const uint32_t gr0 = m0 + r0;
    const uint32_t gr1 = gr0 + 1u;
    const uint32_t gc0 = n0 + c0;
    const uint32_t gc1 = gc0 + 1u;
    const float bv0 = (has_bias != 0u && bias != nullptr && gc0 < N) ? klearu_bf16_to_f32(bias[gc0]) : 0.0f;
    const float bv1 = (has_bias != 0u && bias != nullptr && gc1 < N) ? klearu_bf16_to_f32(bias[gc1]) : 0.0f;

    if (gr0 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr0) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc00 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc01 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
    if (gr1 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr1) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc10 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc11 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
}

// C[M, N] = A[M, K] @ B[K, N] (+ optional bias + optional add_c)
extern "C" __global__ __launch_bounds__(256) void sgemm_bf16_nn(
    const uint16_t* A,
    const uint16_t* B,
    uint16_t* C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t flags,
    const uint16_t* bias
) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 16u;

    __shared__ float As[32][17];
    __shared__ float Bs[16][33];

    const uint32_t has_bias = flags & 1u;
    const uint32_t add_c    = (flags >> 1u) & 1u;

    const uint32_t m0  = blockIdx.y * BM;
    const uint32_t n0  = blockIdx.x * BN;
    const uint32_t tid = threadIdx.y * 16u + threadIdx.x; // 0..255

    const uint32_t lr0 = tid >> 4u; // 0..15
    const uint32_t lc  = tid & 15u; // 0..15

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    const uint32_t r0 = threadIdx.y * 2u;
    const uint32_t c0 = threadIdx.x * 2u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t ak  = k0 + lc;
        const uint32_t ar0 = m0 + lr0;
        const uint32_t ar1 = ar0 + 16u;
        As[lr0][lc]       = (ar0 < M && ak < K)
            ? klearu_bf16_to_f32(A[static_cast<uint64_t>(ar0) * static_cast<uint64_t>(K) + ak])
            : 0.0f;
        As[lr0 + 16u][lc] = (ar1 < M && ak < K)
            ? klearu_bf16_to_f32(A[static_cast<uint64_t>(ar1) * static_cast<uint64_t>(K) + ak])
            : 0.0f;

        const uint32_t bk  = k0 + lr0;
        const uint32_t bc0 = n0 + lc;
        const uint32_t bc1 = bc0 + 16u;
        Bs[lr0][lc]       = (bk < K && bc0 < N)
            ? klearu_bf16_to_f32(B[static_cast<uint64_t>(bk) * static_cast<uint64_t>(N) + bc0])
            : 0.0f;
        Bs[lr0][lc + 16u] = (bk < K && bc1 < N)
            ? klearu_bf16_to_f32(B[static_cast<uint64_t>(bk) * static_cast<uint64_t>(N) + bc1])
            : 0.0f;

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < BK; ++kk) {
            const float a0 = As[r0 + 0u][kk];
            const float a1 = As[r0 + 1u][kk];
            const float b0 = Bs[kk][c0 + 0u];
            const float b1 = Bs[kk][c0 + 1u];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }

        __syncthreads();
    }

    const uint32_t gr0 = m0 + r0;
    const uint32_t gr1 = gr0 + 1u;
    const uint32_t gc0 = n0 + c0;
    const uint32_t gc1 = gc0 + 1u;
    const float bv0 = (has_bias != 0u && bias != nullptr && gc0 < N) ? klearu_bf16_to_f32(bias[gc0]) : 0.0f;
    const float bv1 = (has_bias != 0u && bias != nullptr && gc1 < N) ? klearu_bf16_to_f32(bias[gc1]) : 0.0f;

    if (gr0 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr0) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc00 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc01 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
    if (gr1 < M) {
        const uint64_t row_base = static_cast<uint64_t>(gr1) * static_cast<uint64_t>(N);
        if (gc0 < N) {
            float v = acc10 + bv0;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc0]);
            C[row_base + gc0] = klearu_f32_to_bf16(v);
        }
        if (gc1 < N) {
            float v = acc11 + bv1;
            if (add_c != 0u) v += klearu_bf16_to_f32(C[row_base + gc1]);
            C[row_base + gc1] = klearu_f32_to_bf16(v);
        }
    }
}

// ============================================================================
// 23, 24, 25, 26, 27. Elementwise, Layout & Cast Support Kernels
// ============================================================================

// In-place scaled accumulate: dst[i] += scale * src[i]
extern "C" __global__ __launch_bounds__(256) void eadd_scaled_bf16(
    uint16_t* dst,
    const uint16_t* src,
    float scale,
    uint32_t total
) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (gid >= static_cast<uint64_t>(total)) return;

    const float v = fmaf(scale, klearu_bf16_to_f32(src[gid]), klearu_bf16_to_f32(dst[gid]));
    dst[gid] = klearu_f32_to_bf16(v);
}

// Column slice: dst[r, c] = src[r, col_off + c] (bit-preserving u16 copy).
extern "C" __global__ __launch_bounds__(256) void slice_cols_bf16(
    const uint16_t* src,
    uint16_t* dst,
    uint32_t rows,
    uint32_t src_cols,
    uint32_t col_off,
    uint32_t dst_cols
) {
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(dst_cols);
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                         + static_cast<uint64_t>(threadIdx.x);
    if (gid >= total) return;

    const uint64_t r = gid / static_cast<uint64_t>(dst_cols);
    const uint32_t c = static_cast<uint32_t>(gid % static_cast<uint64_t>(dst_cols));
    dst[gid] = src[r * static_cast<uint64_t>(src_cols) + static_cast<uint64_t>(col_off) + c];
}

// Column concat: dst[r, 0..cols_a) = a[r, :], dst[r, cols_a..cols_a+cols_b) = b[r, :].
extern "C" __global__ __launch_bounds__(256) void concat_cols_bf16(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* dst,
    uint32_t rows,
    uint32_t cols_a,
    uint32_t cols_b
) {
    const uint32_t cols_tot = cols_a + cols_b;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols_tot);
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                         + static_cast<uint64_t>(threadIdx.x);
    if (gid >= total) return;

    const uint64_t r = gid / static_cast<uint64_t>(cols_tot);
    const uint32_t c = static_cast<uint32_t>(gid % static_cast<uint64_t>(cols_tot));
    dst[gid] = (c < cols_a)
        ? a[r * static_cast<uint64_t>(cols_a) + c]
        : b[r * static_cast<uint64_t>(cols_b) + (c - cols_a)];
}

// BF16 -> FP32 cast
extern "C" __global__ __launch_bounds__(256) void bf16_to_f32(
    const uint16_t* src,
    float* dst,
    uint32_t total
) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (gid >= static_cast<uint64_t>(total)) return;

    dst[gid] = klearu_bf16_to_f32(src[gid]);
}

// FP32 -> BF16 cast (IEEE-754 RNE with NaN preservation)
extern "C" __global__ __launch_bounds__(256) void f32_to_bf16(
    const float* src,
    uint16_t* dst,
    uint32_t total
) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (gid >= static_cast<uint64_t>(total)) return;

    dst[gid] = klearu_f32_to_bf16(src[gid]);
}
