// ============================================================================
// Klearu GPU Training, Autograd & Optimizer AMD HIP / ROCm Kernels (`train_kernels.hip`)
//   - True dual-wavefront support:
//       * AMD CDNA (Wave64: MI100 / MI210 / MI250X / MI300X / MI325X)
//       * AMD RDNA (Wave32: RX 6000 / 7000 / 9000)
//   - 24 `extern "C" __global__ __launch_bounds__(256)` kernels with exact
//     1-to-1 C ABI, symbol names, parameter order, flags, and math parity with
//     `cuda/train_kernels.cu`:
//       1.  sgemm_tn_accum_f32              (dW[M, N] += A^T[M, K] * B[K, N])
//       2.  sgemm_nn_grad_x_f32             (dX[M, N] = dY[M, K] * W[K, N])
//       3.  sgemm_nt_bf16_accum_f32         (Mixed-precision BF16 -> FP32 GEMM)
//       4.  rmsnorm_bwd_f32                 (Exact RMSNorm dX + dGamma backward)
//       5.  silu_swiglu_bwd_f32             (Exact fused SwiGLU dGate, dUp backward)
//       6.  rope_2d_3d_bwd_f32              (Exact inverse 2D/3D RoPE backward)
//       7.  adaln_modulate_bwd_f32          (Exact AdaLN shift/scale/gate backward)
//       8.  flash_attn_bwd_f32              (IO-aware tiled FlashAttention-2 backward)
//       9.  cross_entropy_bregman_bwd_f32   (Fused CE / NegEntropy KL Bregman bwd)
//       10. mse_adaptive_meanflow_bwd_f32   (Fused MeanFlow adaptive p-norm bwd)
//       11. birkhoff_sinkhorn_ift_bwd_f32   (O(1)-mem Schur/CG Birkhoff IFT bwd)
//       12. port_hamiltonian_rk2_bwd_f32    (Fused RK2 midpoint Port-Hamiltonian bwd)
//       13. contractive_deq_anderson_step_f32 (Batched Anderson damped DEQ step)
//       14. contractive_deq_ift_bwd_step_f32  (Batched J_f^T v + d_z_star DEQ bwd)
//       15. fractional_soe_scan_fwd_f32     (Parallel multi-pole SOE scan forward)
//       16. fractional_soe_scan_bwd_f32     (Exact reverse-time SOE adjoint bwd)
//       17. icnn_brenier_grad_hess_f32      (ICNN Brenier grad + diag/full PSD Hess)
//       18. sigreg_etf_fwht_bwd_f32         (Fused Epps-Pulley Kerdock ETF FWHT bwd)
//       19. adamw_fused_bf16_master_f32     (Fused AdamW + FP32 master + SR BF16)
//       20. zolotarev_muon_poly_step_f32    (Batched a*X + b*X*G + c*X*G^2 step)
//       21. sketchy_galore_proj_f32         (GaLore P^T*G / P*G_low low-rank proj)
//       23. wy_nullspace_grad_proj_f32      (Compact WY / orthogonal nullspace proj)
//       24. grad_clip_scale_f32             (Fused L2 norm + conditional grad scale)
//   - Zero external SDK includes under HIPRTC (`__HIPCC_RTC__`).
// ============================================================================

#if !defined(KLEARU_EXOTIC_INLINE_COMMON) && !defined(KLEARU_EXOTIC_HIP_COMMON_HPP)
#include "exotic_common.hpp"
#endif

// ----------------------------------------------------------------------------
// Portable Training Device Helpers (HIPRTC + hipcc + Host C++17 Mock Safe)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float train_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

__device__ __forceinline__ float train_atomic_add_f32(float* addr, float val) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
    return atomicAdd(addr, val);
#else
    const float old = *addr;
    *addr = old + val;
    return old;
#endif
}

// Strictly reduces within each 32-lane sub-wave on BOTH AMD CDNA (Wave64) and
// AMD RDNA (Wave32) via `subwave32_reduce_sum` (`__shfl_xor(..., 32)`).
__device__ __forceinline__ float train_subwave32_reduce_sum(float v) {
    return subwave32_reduce_sum(v);
}

__device__ __forceinline__ float train_sigmoidf(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    } else {
        const float e = expf(x);
        return e / (1.0f + e);
    }
}

__device__ __forceinline__ float train_softplusf(float x, float beta) {
    const float bx = beta * x;
    if (bx > 20.0f) {
        return x;
    }
    if (bx < -20.0f) {
        return expf(bx) / beta;
    }
    return log1pf(expf(-fabsf(bx))) / beta + fmaxf(x, 0.0f);
}

// Fast stateless 32-bit avalanche hash (SplitMix32 / Murmur3 finalizer) for
// deterministic unbiased stochastic rounding FP32 -> BF16.
__device__ __forceinline__ uint32_t train_hash_u32(uint32_t x, uint32_t seed) {
    uint32_t h = x ^ (seed * 0x9E3779B9u + 0x85EBCA6Bu);
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    h *= 0x846CA68Bu;
    h ^= h >> 16u;
    return h;
}

__device__ __forceinline__ uint16_t train_f32_to_bf16_sr(float f, uint32_t rand16) {
    const uint32_t u = klearu_float_as_uint(f);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    // Preserve Inf, NaN, and max-finite boundary without overflowing to Inf.
    if (abs_u >= 0x7F7F0000u) {
        return klearu_f32_to_bf16(f);
    }
    return static_cast<uint16_t>((u + (rand16 & 0xFFFFu)) >> 16u);
}

__device__ __forceinline__ float train_etf_sign(
    const uint32_t* sign_masks,
    uint32_t base_idx,
    uint32_t wpb,
    uint32_t d
) {
    if (sign_masks == nullptr) {
        return 1.0f;
    }
    const uint32_t word = sign_masks[static_cast<uint64_t>(base_idx) * static_cast<uint64_t>(wpb)
                                   + static_cast<uint64_t>(d >> 5u)];
    return (((word >> (d & 31u)) & 1u) != 0u) ? -1.0f : 1.0f;
}

// In-workgroup orthogonal Fast Walsh-Hadamard Transform on `vec[0..D]` (D power of 2).
__device__ __forceinline__ void train_block_fwht_f32(
    float* vec,
    uint32_t D,
    uint32_t tid,
    uint32_t tpg
) {
    const uint32_t half_d = D >> 1u;
    for (uint32_t len = 1u; len < D; len <<= 1u) {
        const uint32_t mask = len - 1u;
        for (uint32_t bf = tid; bf < half_d; bf += tpg) {
            const uint32_t grp = bf & ~mask;
            const uint32_t k   = bf & mask;
            const uint32_t i0  = (grp << 1u) + k;
            const uint32_t i1  = i0 + len;
            const float a = vec[i0];
            const float b = vec[i1];
            vec[i0] = a + b;
            vec[i1] = a - b;
        }
        __syncthreads();
    }
    const float inv_sqrt_d = train_rsqrtf(static_cast<float>(D));
    for (uint32_t d = tid; d < D; d += tpg) {
        vec[d] *= inv_sqrt_d;
    }
    __syncthreads();
}

// ============================================================================
// 1. Transposed-A Weight Gradient Accumulation SGEMM (`sgemm_tn_accum_f32`)
//    dW[M, N] = beta * dW[M, N] + alpha * A^T[M, K] * B[K, N]
//    - A: [K, M] row-major, B: [K, N] row-major, dW: [M, N] row-major
//    Grid:  ((N + 15) / 16, (M + 15) / 16, 1)
//    Block: (16, 16, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sgemm_tn_accum_f32(
    const float* A,
    const float* B,
    float* dW,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha,
    float beta
) {
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t row = blockIdx.y * 16u + ty;
    const uint32_t col = blockIdx.x * 16u + tx;

    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t a_k = k0 + tx;
        const uint32_t b_k = k0 + ty;
        As[ty][tx] = (row < M && a_k < K)
            ? A[static_cast<uint64_t>(a_k) * static_cast<uint64_t>(M) + static_cast<uint64_t>(row)]
            : 0.0f;
        Bs[ty][tx] = (b_k < K && col < N)
            ? B[static_cast<uint64_t>(b_k) * static_cast<uint64_t>(N) + static_cast<uint64_t>(col)]
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(As[ty][kk], Bs[kk][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        const uint64_t out_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(N)
                               + static_cast<uint64_t>(col);
        dW[out_idx] = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, dW[out_idx], alpha * acc);
    }
}

// ============================================================================
// 2. Input Gradient SGEMM (`sgemm_nn_grad_x_f32`)
//    dX[M, N] = beta * dX[M, N] + alpha * dY[M, K] * W[K, N]
//    - dY: [M, K] row-major, W: [K, N] row-major, dX: [M, N] row-major
//    Grid:  ((N + 15) / 16, (M + 15) / 16, 1)
//    Block: (16, 16, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sgemm_nn_grad_x_f32(
    const float* dY,
    const float* W,
    float* dX,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha,
    float beta
) {
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t row = blockIdx.y * 16u + ty;
    const uint32_t col = blockIdx.x * 16u + tx;

    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t a_k = k0 + tx;
        const uint32_t b_k = k0 + ty;
        As[ty][tx] = (row < M && a_k < K)
            ? dY[static_cast<uint64_t>(row) * static_cast<uint64_t>(K) + static_cast<uint64_t>(a_k)]
            : 0.0f;
        Bs[ty][tx] = (b_k < K && col < N)
            ? W[static_cast<uint64_t>(b_k) * static_cast<uint64_t>(N) + static_cast<uint64_t>(col)]
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(As[ty][kk], Bs[kk][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        const uint64_t out_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(N)
                               + static_cast<uint64_t>(col);
        dX[out_idx] = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, dX[out_idx], alpha * acc);
    }
}

// ============================================================================
// 3. Mixed-Precision BF16 NT GEMM with FP32 Accumulation (`sgemm_nt_bf16_accum_f32`)
//    C_f32[M, N] = beta * C_f32[M, N] + alpha * A_bf16[M, K] * B_bf16[N, K]^T
//    Grid:  ((N + 15) / 16, (M + 15) / 16, 1)
//    Block: (16, 16, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sgemm_nt_bf16_accum_f32(
    const uint16_t* A_bf16,
    const uint16_t* B_bf16,
    float* C_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha,
    float beta
) {
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t row = blockIdx.y * 16u + ty;
    const uint32_t col = blockIdx.x * 16u + tx;

    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t a_k = k0 + tx;
        const uint32_t b_k = k0 + ty;
        As[ty][tx] = (row < M && a_k < K)
            ? klearu_bf16_to_f32(A_bf16[static_cast<uint64_t>(row) * static_cast<uint64_t>(K)
                                      + static_cast<uint64_t>(a_k)])
            : 0.0f;
        Bs[ty][tx] = (col < N && b_k < K)
            ? klearu_bf16_to_f32(B_bf16[static_cast<uint64_t>(col) * static_cast<uint64_t>(K)
                                      + static_cast<uint64_t>(b_k)])
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(As[ty][kk], Bs[kk][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        const uint64_t out_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(N)
                               + static_cast<uint64_t>(col);
        C_f32[out_idx] = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, C_f32[out_idx], alpha * acc);
    }
}

// ============================================================================
// 4. Exact RMSNorm Backward (`rmsnorm_bwd_f32`)
//    Forward:  inv_rms = rsqrt(mean(x^2) + eps),  y_j = gamma_j * x_j * inv_rms
//    Backward: dX_j    = inv_rms * (dY_j * gamma_j) - (inv_rms^3 / D) * dot * x_j
//              dGamma_j += dY_j * x_j * inv_rms  (atomic accumulate if dGamma != nullptr)
//    Grid:  (rows, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rmsnorm_bwd_f32(
    const float* x,
    const float* gamma,
    const float* dY,
    float* dX,
    float* dGamma,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || dim == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);

    __shared__ float partial[32];

    float ss = 0.0f;
    float dot = 0.0f;
    for (uint32_t j = tid; j < dim; j += tpg) {
        const float xv = x[base + j];
        const float gv = (gamma != nullptr) ? gamma[j] : 1.0f;
        const float dy = dY[base + j];
        ss = fmaf(xv, xv, ss);
        dot = fmaf(dy * gv, xv, dot);
    }

    const float total_ss = block_reduce_sum(ss, partial);
    const float total_dot = block_reduce_sum(dot, partial);

    const float inv_dim = 1.0f / static_cast<float>(dim);
    const float inv_rms = train_rsqrtf(total_ss * inv_dim + eps);
    const float coeff = (inv_rms * inv_rms * inv_rms) * inv_dim * total_dot;

    for (uint32_t j = tid; j < dim; j += tpg) {
        const float xv = x[base + j];
        const float dy = dY[base + j];
        const float gv = (gamma != nullptr) ? gamma[j] : 1.0f;
        dX[base + j] = fmaf(-coeff, xv, inv_rms * dy * gv);
        if (dGamma != nullptr) {
            train_atomic_add_f32(&dGamma[j], dy * xv * inv_rms);
        }
    }
}

// ============================================================================
// 5. Exact Fused SwiGLU Backward (`silu_swiglu_bwd_f32`)
//    Forward:  y = (gate * sigmoid(gate)) * up
//    Backward: dUp   = dY * gate * sigmoid(gate)
//              dGate = dY * up * sigmoid(gate) * (1 + gate * (1 - sigmoid(gate)))
//    Grid:  ((n + 255) / 256, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void silu_swiglu_bwd_f32(
    const float* gate,
    const float* up,
    const float* dY,
    float* dGate,
    float* dUp,
    uint32_t n
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float g = gate[idx];
    const float u = up[idx];
    const float dy = dY[idx];
    const float s = train_sigmoidf(g);
    const float silu_g = g * s;
    const float dsilu = s * fmaf(g, 1.0f - s, 1.0f);

    dUp[idx] = dy * silu_g;
    dGate[idx] = dy * u * dsilu;
}

// ============================================================================
// 6. Exact Inverse 2D/3D RoPE Rotation Backward (`rope_2d_3d_bwd_f32`)
//    Forward:  y0 = x0 * c - x1 * s,   y1 = x0 * s + x1 * c
//    Backward: dX0 = dY0 * c + dY1 * s, dX1 = -dY0 * s + dY1 * c
//    - cos_sin: [seq, head_dim] FP32 packed (cos, sin) pairs (works for 1D/2D/3D)
//    - flags: bit0 = layout (0 = LH [seq, n_heads, head_dim], 1 = HL [n_heads, seq, head_dim])
//             bit1 = split_half (0 = interleaved (2k, 2k+1), 1 = split-half (k, hd2+k))
//    - Supports in-place (`dX == dY`).
//    Grid:  (((seq * n_heads * (head_dim / 2)) + 255) / 256, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rope_2d_3d_bwd_f32(
    const float* dY,
    const float* cos_sin,
    float* dX,
    uint32_t seq,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t flags
) {
    const uint32_t hd2 = head_dim >> 1u;
    if (hd2 == 0u || seq == 0u || n_heads == 0u) return;

    const uint64_t total_pairs = static_cast<uint64_t>(seq)
                               * static_cast<uint64_t>(n_heads)
                               * static_cast<uint64_t>(hd2);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total_pairs) return;

    const uint32_t k = static_cast<uint32_t>(idx % static_cast<uint64_t>(hd2));
    const uint64_t nh_t = idx / static_cast<uint64_t>(hd2);
    const bool hl_layout = (flags & 1u) != 0u;
    const bool split_half = ((flags >> 1u) & 1u) != 0u;

    uint32_t t = 0u;
    uint32_t h = 0u;
    uint64_t base = 0ull;
    if (!hl_layout) {
        h = static_cast<uint32_t>(nh_t % static_cast<uint64_t>(n_heads));
        t = static_cast<uint32_t>(nh_t / static_cast<uint64_t>(n_heads));
        base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + static_cast<uint64_t>(h))
             * static_cast<uint64_t>(head_dim);
    } else {
        t = static_cast<uint32_t>(nh_t % static_cast<uint64_t>(seq));
        h = static_cast<uint32_t>(nh_t / static_cast<uint64_t>(seq));
        base = (static_cast<uint64_t>(h) * static_cast<uint64_t>(seq) + static_cast<uint64_t>(t))
             * static_cast<uint64_t>(head_dim);
    }

    const uint64_t i0 = split_half
        ? (base + static_cast<uint64_t>(k))
        : (base + static_cast<uint64_t>(2u * k));
    const uint64_t i1 = split_half
        ? (base + static_cast<uint64_t>(hd2 + k))
        : (i0 + 1ull);
    const uint64_t cs_off = static_cast<uint64_t>(t) * static_cast<uint64_t>(head_dim)
                          + static_cast<uint64_t>(2u * k);

    const float c = cos_sin[cs_off];
    const float s = cos_sin[cs_off + 1ull];
    const float dy0 = dY[i0];
    const float dy1 = dY[i1];

    dX[i0] = fmaf(dy0, c, dy1 * s);
    dX[i1] = fmaf(-dy0, s, dy1 * c);
}

// ============================================================================
// 7. Exact AdaLN Shift / Scale / Gate Backward (`adaln_modulate_bwd_f32`)
//    Forward:  m = x * (1 + scale) + shift,   y = (gate != nullptr ? gate : 1) * m
//    Backward: dM = dY * g,  dX = dM * (1 + scale),
//              dShift += dM, dScale += dM * x, dGate += dY * m
//    - broadcast_row != 0: [1, dim] modulation params (atomic-accumulated into dShift/dScale/dGate)
//    - broadcast_row == 0: [rows, dim] per-row modulation params (direct write)
//    Grid:  (((rows * dim) + 255) / 256, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void adaln_modulate_bwd_f32(
    const float* x,
    const float* shift,
    const float* scale,
    const float* gate,
    const float* dY,
    float* dX,
    float* dShift,
    float* dScale,
    float* dGate,
    uint32_t rows,
    uint32_t dim,
    uint32_t broadcast_row
) {
    if (rows == 0u || dim == 0u) return;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(dim);
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                       + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t p_idx = (broadcast_row != 0u) ? (idx % static_cast<uint64_t>(dim)) : idx;
    const float xv = x[idx];
    const float sh = (shift != nullptr) ? shift[p_idx] : 0.0f;
    const float sc = (scale != nullptr) ? scale[p_idx] : 0.0f;
    const float gv = (gate != nullptr) ? gate[p_idx] : 1.0f;
    const float dy = dY[idx];

    const float one_p_sc = 1.0f + sc;
    const float m = fmaf(xv, one_p_sc, sh);
    const float dm = dy * gv;

    dX[idx] = dm * one_p_sc;

    if (broadcast_row != 0u) {
        if (dShift != nullptr) train_atomic_add_f32(&dShift[p_idx], dm);
        if (dScale != nullptr) train_atomic_add_f32(&dScale[p_idx], dm * xv);
        if (dGate != nullptr)  train_atomic_add_f32(&dGate[p_idx], dy * m);
    } else {
        if (dShift != nullptr) dShift[p_idx] = dm;
        if (dScale != nullptr) dScale[p_idx] = dm * xv;
        if (dGate != nullptr)  dGate[p_idx] = dy * m;
    }
}

// ============================================================================
// 8. IO-Aware Tiled FlashAttention-2 Backward (`flash_attn_bwd_f32`)
//    HL layout: Q/O/dO/dQ [n_q_heads, L_q, head_dim], K/V/dK/dV [n_kv_heads, L_kv, head_dim],
//               L [n_q_heads, L_q] saved log-sum-exp (optional: recomputed online if nullptr).
//    - Supports native GQA, arbitrary head_dim in 1..=256, and mask_mode:
//        0 = Bidirectional, 1 = Causal (k <= causal_offset + q), 2 = HybridPrefixCausal.
//    - Dual Wave64 (CDNA) / Wave32 (RDNA) safe via `subwave32_reduce_sum`.
//    - Caller must zero dK and dV before launch.
//    Grid:  (L_q, n_q_heads, 1)
//    Block: (256, 1, 1) -> 8 x 32-lane sub-waves
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void flash_attn_bwd_f32(
    const float* Q,
    const float* K,
    const float* V,
    const float* O,
    const float* dO,
    const float* L,
    float* dQ,
    float* dK,
    float* dV,
    uint32_t L_q,
    uint32_t L_kv,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float scale,
    uint32_t mask_mode,
    uint32_t causal_offset
) {
    const uint32_t lq = blockIdx.x;
    const uint32_t qh = blockIdx.y;
    if (lq >= L_q || qh >= n_q_heads || head_dim == 0u || head_dim > 256u || n_kv_heads == 0u) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t gqa_ratio = n_q_heads / n_kv_heads;
    const uint32_t kvh = (gqa_ratio > 0u) ? (qh / gqa_ratio) : 0u;
    const uint64_t q_row = (static_cast<uint64_t>(qh) * static_cast<uint64_t>(L_q)
                          + static_cast<uint64_t>(lq)) * static_cast<uint64_t>(head_dim);
    const uint64_t kv_head_base = static_cast<uint64_t>(kvh)
                                * static_cast<uint64_t>(L_kv)
                                * static_cast<uint64_t>(head_dim);

    __shared__ float partial[32];
    __shared__ float q_smem[256];
    __shared__ float do_smem[256];
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_dq[8][256];

    float local_d_i = 0.0f;
    if (tid < head_dim) {
        const float qv = Q[q_row + tid];
        const float dov = dO[q_row + tid];
        const float ov = O[q_row + tid];
        q_smem[tid] = qv;
        do_smem[tid] = dov;
        local_d_i = dov * ov;
    }
    const float D_i = block_reduce_sum(local_d_i, partial);

    const uint32_t n_chunks = (head_dim + 31u) >> 5u;
    float q_reg[8];
    float do_reg[8];
    float dq_reg[8];
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        const uint32_t d = lane + (c << 5u);
        q_reg[c] = (d < head_dim) ? q_smem[d] : 0.0f;
        do_reg[c] = (d < head_dim) ? do_smem[d] : 0.0f;
        dq_reg[c] = 0.0f;
    }

    uint32_t kv_end = L_kv;
    if (mask_mode == 1u) {
        const uint64_t lim = static_cast<uint64_t>(causal_offset)
                           + static_cast<uint64_t>(lq) + 1ull;
        kv_end = (lim < static_cast<uint64_t>(L_kv)) ? static_cast<uint32_t>(lim) : L_kv;
    } else if (mask_mode == 2u) {
        if (lq < causal_offset) {
            const uint64_t lim = static_cast<uint64_t>(lq) + 1ull;
            kv_end = (lim < static_cast<uint64_t>(L_kv)) ? static_cast<uint32_t>(lim) : L_kv;
        }
    }

    const uint32_t kv_iters = (kv_end + 7u) >> 3u;

    // Obtain log-sum-exp L_i: read directly if supplied, otherwise compute online in O(1) LDS.
    float lse = 0.0f;
    if (L != nullptr) {
        lse = L[static_cast<uint64_t>(qh) * static_cast<uint64_t>(L_q) + static_cast<uint64_t>(lq)];
    } else {
        float m_w = klearu_neg_inf();
        float l_w = 0.0f;
        for (uint32_t it = 0u; it < kv_iters; ++it) {
            const uint32_t lk = (it << 3u) + sw;
            const bool valid = (lk < kv_end);
            const uint64_t kv_row = kv_head_base + static_cast<uint64_t>(lk) * static_cast<uint64_t>(head_dim);
            float dot = 0.0f;
            if (valid) {
                for (uint32_t c = 0u; c < n_chunks; ++c) {
                    const uint32_t d = lane + (c << 5u);
                    if (d < head_dim) {
                        dot = fmaf(q_reg[c], K[kv_row + d], dot);
                    }
                }
            }
            const float s = train_subwave32_reduce_sum(dot) * scale;
            if (valid) {
                const float m_new = fmaxf(m_w, s);
                const float alpha = (m_w == klearu_neg_inf()) ? 0.0f : expf(m_w - m_new);
                l_w = fmaf(l_w, alpha, expf(s - m_new));
                m_w = m_new;
            }
        }
        if (lane == 0u) {
            sm_m[sw] = m_w;
            sm_l[sw] = l_w;
        }
        __syncthreads();
        float m_all = klearu_neg_inf();
        #pragma unroll
        for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
            if (sm_l[s_i] > 0.0f) {
                m_all = fmaxf(m_all, sm_m[s_i]);
            }
        }
        float l_all = 0.0f;
        if (klearu_isfinite(m_all)) {
            #pragma unroll
            for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
                if (sm_l[s_i] > 0.0f) {
                    l_all += sm_l[s_i] * expf(sm_m[s_i] - m_all);
                }
            }
            lse = m_all + logf(fmaxf(l_all, 1e-38f));
        } else {
            lse = 0.0f;
        }
        __syncthreads();
    }

    // Stream over KV rows to accumulate dQ in registers and dK, dV via atomicAdd.
    for (uint32_t it = 0u; it < kv_iters; ++it) {
        const uint32_t lk = (it << 3u) + sw;
        const bool valid = (lk < kv_end);
        const uint64_t kv_row = kv_head_base + static_cast<uint64_t>(lk) * static_cast<uint64_t>(head_dim);

        float qk_dot = 0.0f;
        float dp_dot = 0.0f;
        if (valid) {
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t d = lane + (c << 5u);
                if (d < head_dim) {
                    qk_dot = fmaf(q_reg[c], K[kv_row + d], qk_dot);
                    dp_dot = fmaf(do_reg[c], V[kv_row + d], dp_dot);
                }
            }
        }
        const float s = train_subwave32_reduce_sum(qk_dot) * scale;
        const float dp = train_subwave32_reduce_sum(dp_dot);

        if (valid) {
            const float diff = s - lse;
            const float p = klearu_isfinite(diff) ? expf(diff) : 0.0f;
            const float ds = p * (dp - D_i);
            const float scale_ds = scale * ds;
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t d = lane + (c << 5u);
                if (d < head_dim) {
                    dq_reg[c] = fmaf(scale_ds, K[kv_row + d], dq_reg[c]);
                    train_atomic_add_f32(&dK[kv_row + d], scale_ds * q_reg[c]);
                    train_atomic_add_f32(&dV[kv_row + d], p * do_reg[c]);
                }
            }
        }
    }

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t d = lane + (c << 5u);
        if (d < head_dim) {
            sm_dq[sw][d] = dq_reg[c];
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
            acc += sm_dq[s_i][tid];
        }
        dQ[q_row + tid] = acc;
    }
}

// ============================================================================
// 9. Fused Cross-Entropy / NegEntropy KL Bregman Loss & Logit Gradient
//    (`cross_entropy_bregman_bwd_f32`)
//    - If target_probs != nullptr: D_KL(q || softmax(z)), dZ = grad_scale * (p - q)
//    - Else: hard target y = targets[row] (< 0 => ignore_index, zero loss & grad)
//      with optional label_smoothing eps in [0, 1).
//    - Supports in-place (`dLogits == logits`).
//    Grid:  (rows, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void cross_entropy_bregman_bwd_f32(
    const float* logits,
    const int32_t* targets,
    const float* target_probs,
    float* losses,
    float* dLogits,
    uint32_t rows,
    uint32_t vocab,
    float label_smoothing,
    float grad_scale
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || vocab == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(vocab);

    const bool soft_mode = (target_probs != nullptr);
    const int32_t tgt = (!soft_mode && targets != nullptr) ? targets[row] : -1;

    if (!soft_mode && (tgt < 0 || static_cast<uint32_t>(tgt) >= vocab)) {
        if (tid == 0u && losses != nullptr) {
            losses[row] = 0.0f;
        }
        for (uint32_t j = tid; j < vocab; j += tpg) {
            dLogits[base + j] = 0.0f;
        }
        return;
    }

    __shared__ float partial[32];

    float lmax = klearu_neg_inf();
    for (uint32_t j = tid; j < vocab; j += tpg) {
        lmax = fmaxf(lmax, logits[base + j]);
    }
    const float row_max = block_reduce_max(lmax, partial);

    float lsum = 0.0f;
    for (uint32_t j = tid; j < vocab; j += tpg) {
        lsum += expf(logits[base + j] - row_max);
    }
    const float sum_exp = block_reduce_sum(lsum, partial);
    const float lse = row_max + logf(fmaxf(sum_exp, 1e-38f));

    const float eps_ls = klearu_clamp_f32(label_smoothing, 0.0f, 0.999999f);
    const float smooth_val = eps_ls / static_cast<float>(vocab);
    const float one_m_eps = 1.0f - eps_ls;

    float local_loss = 0.0f;
    for (uint32_t j = tid; j < vocab; j += tpg) {
        const float log_p = logits[base + j] - lse;
        const float p = expf(log_p);
        float q = 0.0f;
        if (soft_mode) {
            q = fmaxf(target_probs[base + j], 0.0f);
            if (q > 1e-12f) {
                local_loss += q * (logf(q) - log_p);
            }
        } else {
            q = smooth_val + ((static_cast<int32_t>(j) == tgt) ? one_m_eps : 0.0f);
            local_loss -= q * log_p;
        }
        dLogits[base + j] = grad_scale * (p - q);
    }
    const float row_loss = block_reduce_sum(local_loss, partial);
    if (tid == 0u && losses != nullptr) {
        losses[row] = row_loss;
    }
}

// ============================================================================
// 10. Fused MeanFlow Adaptive p-Norm Loss & Gradient (`mse_adaptive_meanflow_bwd_f32`)
//     e = u_pred - u_tgt,  sq = ||e||_2^2,  w = 1 / (sq + c)^p
//     loss[b] = 0.5 * w * sq
//     - stop_grad_weight != 0 (MeanFlow sg(w)):  dU = grad_scale * w * e
//     - stop_grad_weight == 0 (exact d/du):      dU = grad_scale * w * (1 - p*sq/(sq+c)) * e
//     Grid:  (B, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void mse_adaptive_meanflow_bwd_f32(
    const float* u_pred,
    const float* u_tgt,
    float* losses,
    float* dU,
    uint32_t B,
    uint32_t D,
    float p_exp,
    float c_eps,
    float grad_scale,
    uint32_t stop_grad_weight
) {
    const uint32_t b = blockIdx.x;
    if (b >= B || D == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t base = static_cast<uint64_t>(b) * static_cast<uint64_t>(D);

    __shared__ float partial[32];

    float lsq = 0.0f;
    for (uint32_t d = tid; d < D; d += tpg) {
        const float e = u_pred[base + d] - u_tgt[base + d];
        lsq = fmaf(e, e, lsq);
    }
    const float sq = block_reduce_sum(lsq, partial);
    const float denom = sq + fmaxf(c_eps, 1e-12f);
    const float w = powf(denom, -p_exp);

    if (tid == 0u && losses != nullptr) {
        losses[b] = 0.5f * w * sq;
    }

    const float mult = (stop_grad_weight != 0u)
        ? (grad_scale * w)
        : (grad_scale * w * (1.0f - (p_exp * sq) / denom));

    for (uint32_t d = tid; d < D; d += tpg) {
        const float e = u_pred[base + d] - u_tgt[base + d];
        dU[base + d] = mult * e;
    }
}

// ============================================================================
// 11. Birkhoff-Sinkhorn O(1)-Memory Implicit Function Theorem CG Backward
//     (`birkhoff_sinkhorn_ift_bwd_f32`)
//     Solves Schur complement (I - P^T P + (1/N) 1 1^T) beta = P^T r - c via CG,
//     alpha = -r - P beta,  dS_{ij} = (P_{ij} / tau) * (dP_{ij} + alpha_i + beta_j).
//     Matches `klearu_accel::birkhoff::sinkhorn_birkhoff_backward` for N <= 1024.
//     Grid:  (B, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void birkhoff_sinkhorn_ift_bwd_f32(
    const float* P,
    const float* dP,
    float* dS,
    int B,
    int N,
    float tau,
    int cg_max_iters,
    float cg_tol
) {
    const int b = static_cast<int>(blockIdx.x);
    if (B <= 0 || N <= 0 || N > 1024 || b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t n_u64 = static_cast<uint64_t>(N);
    const uint64_t nn = n_u64 * n_u64;
    const float* P_b = P + static_cast<uint64_t>(b) * nn;
    const float* dP_b = dP + static_cast<uint64_t>(b) * nn;
    float* dS_b = dS + static_cast<uint64_t>(b) * nn;

    if (N == 1) {
        if (tid == 0u) {
            dS_b[0] = 0.0f;
        }
        return;
    }

    __shared__ float partial[32];
    __shared__ float sh_r[1024];
    __shared__ float sh_beta[1024];
    __shared__ float sh_res[1024];
    __shared__ float sh_p[1024];
    __shared__ float sh_ap[1024];
    __shared__ float sh_tmp[1024];

    // 1. r_i = sum_j P_{ij} dP_{ij},  c_j = sum_i P_{ij} dP_{ij} (stored in sh_tmp)
    for (int i = static_cast<int>(tid); i < N; i += static_cast<int>(tpg)) {
        const uint64_t row_off = static_cast<uint64_t>(i) * n_u64;
        float ra = 0.0f;
        for (int j = 0; j < N; ++j) {
            ra = fmaf(P_b[row_off + static_cast<uint64_t>(j)],
                      dP_b[row_off + static_cast<uint64_t>(j)], ra);
        }
        sh_r[i] = ra;

        float ca = 0.0f;
        for (int k = 0; k < N; ++k) {
            const uint64_t idx = static_cast<uint64_t>(k) * n_u64 + static_cast<uint64_t>(i);
            ca = fmaf(P_b[idx], dP_b[idx], ca);
        }
        sh_tmp[i] = ca;
    }
    __syncthreads();

    // 2. rhs_j = (P^T r)_j - c_j, centered to exact zero mean.
    float local_rhs_sum = 0.0f;
    for (int j = static_cast<int>(tid); j < N; j += static_cast<int>(tpg)) {
        float ptr = 0.0f;
        for (int i = 0; i < N; ++i) {
            ptr = fmaf(P_b[static_cast<uint64_t>(i) * n_u64 + static_cast<uint64_t>(j)], sh_r[i], ptr);
        }
        const float val = ptr - sh_tmp[j];
        sh_res[j] = val;
        local_rhs_sum += val;
    }
    const float rhs_mean = block_reduce_sum(local_rhs_sum, partial) / static_cast<float>(N);

    float local_rr = 0.0f;
    for (int j = static_cast<int>(tid); j < N; j += static_cast<int>(tpg)) {
        const float rj = sh_res[j] - rhs_mean;
        sh_res[j] = rj;
        sh_p[j] = rj;
        sh_beta[j] = 0.0f;
        local_rr = fmaf(rj, rj, local_rr);
    }
    float rr = block_reduce_sum(local_rr, partial);
    const float tol_sq = fmaxf(cg_tol * cg_tol * fmaxf(rr, 1.0f), 1e-24f);
    const float inv_n = 1.0f / static_cast<float>(N);
    const int max_it = (cg_max_iters > 0) ? cg_max_iters : 100;

    // 3. Conjugate Gradient for (I - P^T P + (1/N) 1 1^T + 1e-6 I) beta = rhs
    for (int it = 0; it < max_it && rr > tol_sq; ++it) {
        float local_p_sum = 0.0f;
        for (int i = static_cast<int>(tid); i < N; i += static_cast<int>(tpg)) {
            const uint64_t row_off = static_cast<uint64_t>(i) * n_u64;
            float tp = 0.0f;
            for (int j = 0; j < N; ++j) {
                tp = fmaf(P_b[row_off + static_cast<uint64_t>(j)], sh_p[j], tp);
            }
            sh_tmp[i] = tp;
            local_p_sum += sh_p[i];
        }
        const float p_mean = block_reduce_sum(local_p_sum, partial) * inv_n;

        float local_pap = 0.0f;
        for (int j = static_cast<int>(tid); j < N; j += static_cast<int>(tpg)) {
            float pt_tp = 0.0f;
            for (int i = 0; i < N; ++i) {
                pt_tp = fmaf(P_b[static_cast<uint64_t>(i) * n_u64 + static_cast<uint64_t>(j)],
                             sh_tmp[i], pt_tp);
            }
            const float ap = (1.0f + 1e-6f) * sh_p[j] - pt_tp + p_mean;
            sh_ap[j] = ap;
            local_pap = fmaf(sh_p[j], ap, local_pap);
        }
        const float pap = block_reduce_sum(local_pap, partial);
        if (pap <= 1e-30f) {
            break;
        }
        const float alpha_cg = rr / pap;

        float local_rr_new = 0.0f;
        for (int j = static_cast<int>(tid); j < N; j += static_cast<int>(tpg)) {
            sh_beta[j] = fmaf(alpha_cg, sh_p[j], sh_beta[j]);
            const float r_new = fmaf(-alpha_cg, sh_ap[j], sh_res[j]);
            sh_res[j] = r_new;
            local_rr_new = fmaf(r_new, r_new, local_rr_new);
        }
        const float rr_new = block_reduce_sum(local_rr_new, partial);
        const float beta_cg = rr_new / fmaxf(rr, 1e-30f);

        for (int j = static_cast<int>(tid); j < N; j += static_cast<int>(tpg)) {
            sh_p[j] = fmaf(beta_cg, sh_p[j], sh_res[j]);
        }
        __syncthreads();
        rr = rr_new;
    }

    // 4. alpha_i = -r_i - (P beta)_i (stored into sh_tmp)
    for (int i = static_cast<int>(tid); i < N; i += static_cast<int>(tpg)) {
        const uint64_t row_off = static_cast<uint64_t>(i) * n_u64;
        float pb = 0.0f;
        for (int j = 0; j < N; ++j) {
            pb = fmaf(P_b[row_off + static_cast<uint64_t>(j)], sh_beta[j], pb);
        }
        sh_tmp[i] = -sh_r[i] - pb;
    }
    __syncthreads();

    // 5. dS_{ij} = (P_{ij} / tau) * (dP_{ij} + alpha_i + beta_j)
    const float inv_tau = 1.0f / fmaxf(tau, 1e-6f);
    for (uint64_t ij = static_cast<uint64_t>(tid); ij < nn; ij += static_cast<uint64_t>(tpg)) {
        const uint64_t i = ij / n_u64;
        const uint64_t j = ij - i * n_u64;
        dS_b[ij] = P_b[ij] * inv_tau * (dP_b[ij] + sh_tmp[i] + sh_beta[j]);
    }
}

// ============================================================================
// 12. Fused RK2 Midpoint Port-Hamiltonian Backward (`port_hamiltonian_rk2_bwd_f32`)
//     Exact reverse-mode adjoint of `port_hamiltonian_step_f32` (for D <= 1024):
//       f(z) = (U_J V_J^T - V_J U_J^T - L_R L_R^T)(h_diag * z) + B_port * u_ctrl
//       k1 = f(x),  x_mid = x + 0.5*dt*k1,  k2 = f(x_mid),  x_out = x + dt*k2.
//     Parameter grads (dU_j, dV_j, dL_r, dh_diag, dB_port) are optional (nullptr => skip)
//     and atomic-accumulated across batch items.
//     Grid:  (B, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void port_hamiltonian_rk2_bwd_f32(
    const float* X,
    const float* dX_out,
    const float* U_j,
    const float* V_j,
    const float* L_r,
    const float* h_diag,
    const float* B_port,
    const float* u_ctrl,
    float* dX,
    float* dU_j,
    float* dV_j,
    float* dL_r,
    float* dh_diag,
    float* dB_port,
    float* du_ctrl,
    int B,
    int D,
    int r_skew,
    int r_diss,
    int port_dim,
    float dt
) {
    const int b = static_cast<int>(blockIdx.x);
    if (B <= 0 || D <= 0 || D > 1024 || b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t x_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(D);
    const uint64_t u_off = static_cast<uint64_t>(b) * static_cast<uint64_t>((port_dim > 0) ? port_dim : 0);

    const bool has_skew = (r_skew > 0) && (U_j != nullptr) && (V_j != nullptr);
    const bool has_diss = (r_diss > 0) && (L_r != nullptr);
    const bool has_port = (port_dim > 0) && (B_port != nullptr) && (u_ctrl != nullptr);

    __shared__ float partial[32];
    __shared__ float sh_a[64];
    __shared__ float sh_b[64];
    __shared__ float sh_c[64];
    __shared__ float sh_d[64];
    __shared__ float sh_x[1024];
    __shared__ float sh_xmid[1024];
    __shared__ float sh_kbar[1024];
    __shared__ float sh_dx[1024];
    __shared__ float sh_w[1024];

    // Load x and initialize dX = dX_out, kbar_2 = dt * dX_out.
    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
        const float xi = X[x_off + static_cast<uint64_t>(i)];
        const float gi = dX_out[x_off + static_cast<uint64_t>(i)];
        sh_x[i] = xi;
        sh_dx[i] = gi;
        sh_kbar[i] = dt * gi;
        float port_acc = 0.0f;
        if (has_port) {
            const uint64_t b_row = static_cast<uint64_t>(i) * static_cast<uint64_t>(port_dim);
            for (int p = 0; p < port_dim; ++p) {
                port_acc = fmaf(B_port[b_row + static_cast<uint64_t>(p)],
                                u_ctrl[u_off + static_cast<uint64_t>(p)], port_acc);
            }
        }
        sh_w[i] = port_acc; // temporarily holds k1
    }
    __syncthreads();

    // Forward recompute k1 = f(x) to get x_mid = x + 0.5*dt*k1.
    if (has_skew) {
        for (int r0 = 0; r0 < r_skew; r0 += 64) {
            const int r_tile = ((r_skew - r0) < 64) ? (r_skew - r0) : 64;
            for (int rl = 0; rl < r_tile; ++rl) {
                const int r = r0 + rl;
                float la = 0.0f;
                float lb = 0.0f;
                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    const float g = h_diag[i] * sh_x[i];
                    const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                                       + static_cast<uint64_t>(r);
                    la = fmaf(V_j[idx], g, la);
                    lb = fmaf(U_j[idx], g, lb);
                }
                const float ar = block_reduce_sum(la, partial);
                const float br = block_reduce_sum(lb, partial);
                if (tid == 0u) {
                    sh_a[rl] = ar;
                    sh_b[rl] = br;
                }
            }
            __syncthreads();
            for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                float acc = sh_w[i];
                const uint64_t row = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                                   + static_cast<uint64_t>(r0);
                for (int rl = 0; rl < r_tile; ++rl) {
                    acc = fmaf(U_j[row + static_cast<uint64_t>(rl)], sh_a[rl], acc);
                    acc = fmaf(-V_j[row + static_cast<uint64_t>(rl)], sh_b[rl], acc);
                }
                sh_w[i] = acc;
            }
            __syncthreads();
        }
    }
    if (has_diss) {
        for (int r0 = 0; r0 < r_diss; r0 += 64) {
            const int r_tile = ((r_diss - r0) < 64) ? (r_diss - r0) : 64;
            for (int rl = 0; rl < r_tile; ++rl) {
                const int r = r0 + rl;
                float lc = 0.0f;
                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    const float g = h_diag[i] * sh_x[i];
                    const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                                       + static_cast<uint64_t>(r);
                    lc = fmaf(L_r[idx], g, lc);
                }
                const float cr = block_reduce_sum(lc, partial);
                if (tid == 0u) sh_c[rl] = cr;
            }
            __syncthreads();
            for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                float acc = sh_w[i];
                const uint64_t row = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                                   + static_cast<uint64_t>(r0);
                for (int rl = 0; rl < r_tile; ++rl) {
                    acc = fmaf(-L_r[row + static_cast<uint64_t>(rl)], sh_c[rl], acc);
                }
                sh_w[i] = acc;
            }
            __syncthreads();
        }
    }
    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
        sh_xmid[i] = fmaf(0.5f * dt, sh_w[i], sh_x[i]);
    }
    if (has_port && du_ctrl != nullptr) {
        for (int p = static_cast<int>(tid); p < port_dim; p += static_cast<int>(tpg)) {
            du_ctrl[u_off + static_cast<uint64_t>(p)] = 0.0f;
        }
    }
    __syncthreads();

    // Reverse stage 0 = adjoint of k2 = f(x_mid), stage 1 = adjoint of k1 = f(x).
    for (int rev_stage = 0; rev_stage < 2; ++rev_stage) {
        const float* z_ptr = (rev_stage == 0) ? sh_xmid : sh_x;

        for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
            sh_w[i] = 0.0f; // accumulates M^T * kbar
        }
        __syncthreads();

        if (has_skew) {
            for (int r0 = 0; r0 < r_skew; r0 += 64) {
                const int r_tile = ((r_skew - r0) < 64) ? (r_skew - r0) : 64;
                for (int rl = 0; rl < r_tile; ++rl) {
                    const int r = r0 + rl;
                    float l_vg = 0.0f;
                    float l_ug = 0.0f;
                    float l_vk = 0.0f;
                    float l_uk = 0.0f;
                    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                        const float g = h_diag[i] * z_ptr[i];
                        const float kb = sh_kbar[i];
                        const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                                           + static_cast<uint64_t>(r);
                        const float uval = U_j[idx];
                        const float vval = V_j[idx];
                        l_vg = fmaf(vval, g, l_vg);
                        l_ug = fmaf(uval, g, l_ug);
                        l_vk = fmaf(vval, kb, l_vk);
                        l_uk = fmaf(uval, kb, l_uk);
                    }
                    const float vg = block_reduce_sum(l_vg, partial);
                    const float ug = block_reduce_sum(l_ug, partial);
                    const float vk = block_reduce_sum(l_vk, partial);
                    const float uk = block_reduce_sum(l_uk, partial);
                    if (tid == 0u) {
                        sh_a[rl] = vg;
                        sh_b[rl] = ug;
                        sh_c[rl] = vk;
                        sh_d[rl] = uk;
                    }
                }
                __syncthreads();

                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    const float g = h_diag[i] * z_ptr[i];
                    const float kb = sh_kbar[i];
                    float w_acc = sh_w[i];
                    const uint64_t row = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                                       + static_cast<uint64_t>(r0);
                    for (int rl = 0; rl < r_tile; ++rl) {
                        const uint64_t idx = row + static_cast<uint64_t>(rl);
                        w_acc = fmaf(V_j[idx], sh_d[rl], w_acc);
                        w_acc = fmaf(-U_j[idx], sh_c[rl], w_acc);
                        if (dU_j != nullptr) {
                            const float du = fmaf(kb, sh_a[rl], -g * sh_c[rl]);
                            train_atomic_add_f32(&dU_j[idx], du);
                        }
                        if (dV_j != nullptr) {
                            const float dv = fmaf(g, sh_d[rl], -kb * sh_b[rl]);
                            train_atomic_add_f32(&dV_j[idx], dv);
                        }
                    }
                    sh_w[i] = w_acc;
                }
                __syncthreads();
            }
        }

        if (has_diss) {
            for (int r0 = 0; r0 < r_diss; r0 += 64) {
                const int r_tile = ((r_diss - r0) < 64) ? (r_diss - r0) : 64;
                for (int rl = 0; rl < r_tile; ++rl) {
                    const int r = r0 + rl;
                    float l_lg = 0.0f;
                    float l_lk = 0.0f;
                    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                        const float g = h_diag[i] * z_ptr[i];
                        const float kb = sh_kbar[i];
                        const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                                           + static_cast<uint64_t>(r);
                        const float lval = L_r[idx];
                        l_lg = fmaf(lval, g, l_lg);
                        l_lk = fmaf(lval, kb, l_lk);
                    }
                    const float lg = block_reduce_sum(l_lg, partial);
                    const float lk = block_reduce_sum(l_lk, partial);
                    if (tid == 0u) {
                        sh_a[rl] = lg;
                        sh_b[rl] = lk;
                    }
                }
                __syncthreads();

                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    const float g = h_diag[i] * z_ptr[i];
                    const float kb = sh_kbar[i];
                    float w_acc = sh_w[i];
                    const uint64_t row = static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                                       + static_cast<uint64_t>(r0);
                    for (int rl = 0; rl < r_tile; ++rl) {
                        const uint64_t idx = row + static_cast<uint64_t>(rl);
                        w_acc = fmaf(-L_r[idx], sh_b[rl], w_acc);
                        if (dL_r != nullptr) {
                            const float dl = -(kb * sh_a[rl] + g * sh_b[rl]);
                            train_atomic_add_f32(&dL_r[idx], dl);
                        }
                    }
                    sh_w[i] = w_acc;
                }
                __syncthreads();
            }
        }

        if (has_port) {
            if (du_ctrl != nullptr) {
                for (int p = static_cast<int>(tid); p < port_dim; p += static_cast<int>(tpg)) {
                    float acc = 0.0f;
                    for (int i = 0; i < D; ++i) {
                        acc = fmaf(B_port[static_cast<uint64_t>(i) * static_cast<uint64_t>(port_dim)
                                        + static_cast<uint64_t>(p)], sh_kbar[i], acc);
                    }
                    du_ctrl[u_off + static_cast<uint64_t>(p)] += acc;
                }
            }
            if (dB_port != nullptr) {
                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    const float kb = sh_kbar[i];
                    const uint64_t b_row = static_cast<uint64_t>(i) * static_cast<uint64_t>(port_dim);
                    for (int p = 0; p < port_dim; ++p) {
                        train_atomic_add_f32(&dB_port[b_row + static_cast<uint64_t>(p)],
                                             kb * u_ctrl[u_off + static_cast<uint64_t>(p)]);
                    }
                }
            }
        }

        for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
            const float wi = sh_w[i];
            if (dh_diag != nullptr) {
                train_atomic_add_f32(&dh_diag[i], z_ptr[i] * wi);
            }
            const float dz = h_diag[i] * wi;
            sh_dx[i] += dz;
            if (rev_stage == 0) {
                sh_kbar[i] = 0.5f * dt * dz;
            }
        }
        __syncthreads();
    }

    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
        dX[x_off + static_cast<uint64_t>(i)] = sh_dx[i];
    }
}

// ============================================================================
// 13. Contractive DEQ Residual & Anderson Damped Update Step
//     (`contractive_deq_anderson_step_f32`)
//     Computes g_curr = f_curr - z_curr, forms the Gram matrix over the `m_hist`
//     history residuals (<= 15) plus g_curr, solves the regularized KKT system
//     (H + reg_lambda * I) w = 1, alpha = w / sum(w), and emits:
//       z_next = sum_{k=0}^{K-1} alpha_k * (Z_k + beta * G_k).
//     When m_hist == 0, reduces exactly to damped Picard z_next = z_curr + beta * g_curr.
//     Grid:  (B, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void contractive_deq_anderson_step_f32(
    const float* z_curr,
    const float* f_curr,
    const float* Z_hist,
    const float* G_hist,
    float* z_next,
    float* res_out,
    float* res_norm_sq,
    uint32_t B,
    uint32_t D,
    uint32_t m_hist,
    float beta,
    float reg_lambda
) {
    const uint32_t b = blockIdx.x;
    if (b >= B || D == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t d_u64 = static_cast<uint64_t>(D);
    const uint64_t z_off = static_cast<uint64_t>(b) * d_u64;

    __shared__ float partial[32];
    __shared__ float sh_H[16][16];
    __shared__ float sh_alpha[16];

    float lnorm = 0.0f;
    for (uint32_t d = tid; d < D; d += tpg) {
        const float r = f_curr[z_off + d] - z_curr[z_off + d];
        lnorm = fmaf(r, r, lnorm);
        if (res_out != nullptr) {
            res_out[z_off + d] = r;
        }
    }
    const float rsq = block_reduce_sum(lnorm, partial);
    if (tid == 0u && res_norm_sq != nullptr) {
        res_norm_sq[b] = rsq;
    }

    const uint32_t m_eff = (Z_hist != nullptr && G_hist != nullptr)
        ? klearu_min_u32(m_hist, 15u)
        : 0u;
    const uint32_t K = m_eff + 1u;

    if (m_eff == 0u) {
        for (uint32_t d = tid; d < D; d += tpg) {
            const float zc = z_curr[z_off + d];
            const float rc = f_curr[z_off + d] - zc;
            z_next[z_off + d] = fmaf(beta, rc, zc);
        }
        return;
    }

    const uint64_t hist_b_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(m_hist) * d_u64;
    const float lam = fmaxf(reg_lambda, 1e-6f);

    // Build K x K Gram matrix H_{jk} = <G_j, G_k> + lam * delta_{jk}, where slot m_eff is g_curr.
    for (uint32_t j = 0u; j < K; ++j) {
        for (uint32_t k = j; k < K; ++k) {
            float ldot = 0.0f;
            for (uint32_t d = tid; d < D; d += tpg) {
                const float gj = (j < m_eff)
                    ? G_hist[hist_b_off + static_cast<uint64_t>(j) * d_u64 + d]
                    : (f_curr[z_off + d] - z_curr[z_off + d]);
                const float gk = (k < m_eff)
                    ? G_hist[hist_b_off + static_cast<uint64_t>(k) * d_u64 + d]
                    : (f_curr[z_off + d] - z_curr[z_off + d]);
                ldot = fmaf(gj, gk, ldot);
            }
            const float dot = block_reduce_sum(ldot, partial);
            if (tid == 0u) {
                const float v = (j == k) ? (dot + lam) : dot;
                sh_H[j][k] = v;
                sh_H[k][j] = v;
            }
        }
    }
    __syncthreads();

    // Thread 0 solves SPD system H * w = 1 via Gaussian elimination with partial pivoting.
    if (tid == 0u) {
        float rhs[16];
        for (uint32_t i = 0u; i < K; ++i) {
            rhs[i] = 1.0f;
        }
        for (uint32_t col = 0u; col < K; ++col) {
            uint32_t piv = col;
            float max_a = fabsf(sh_H[col][col]);
            for (uint32_t r = col + 1u; r < K; ++r) {
                const float a = fabsf(sh_H[r][col]);
                if (a > max_a) {
                    max_a = a;
                    piv = r;
                }
            }
            if (piv != col) {
                for (uint32_t c = col; c < K; ++c) {
                    const float tmp = sh_H[col][c];
                    sh_H[col][c] = sh_H[piv][c];
                    sh_H[piv][c] = tmp;
                }
                const float tr = rhs[col];
                rhs[col] = rhs[piv];
                rhs[piv] = tr;
            }
            float diag = sh_H[col][col];
            if (fabsf(diag) < 1e-12f) {
                diag = (diag >= 0.0f) ? 1e-12f : -1e-12f;
                sh_H[col][col] = diag;
            }
            for (uint32_t r = col + 1u; r < K; ++r) {
                const float factor = sh_H[r][col] / diag;
                sh_H[r][col] = 0.0f;
                for (uint32_t c = col + 1u; c < K; ++c) {
                    sh_H[r][c] = fmaf(-factor, sh_H[col][c], sh_H[r][c]);
                }
                rhs[r] = fmaf(-factor, rhs[col], rhs[r]);
            }
        }
        float sum_w = 0.0f;
        for (int i = static_cast<int>(K) - 1; i >= 0; --i) {
            float acc = rhs[i];
            for (uint32_t c = static_cast<uint32_t>(i) + 1u; c < K; ++c) {
                acc = fmaf(-sh_H[i][c], sh_alpha[c], acc);
            }
            const float wi = acc / sh_H[i][i];
            sh_alpha[i] = wi;
            sum_w += wi;
        }
        if (fabsf(sum_w) > 1e-12f && klearu_isfinite(sum_w)) {
            const float inv_sum = 1.0f / sum_w;
            for (uint32_t i = 0u; i < K; ++i) {
                sh_alpha[i] *= inv_sum;
            }
        } else {
            for (uint32_t i = 0u; i < m_eff; ++i) {
                sh_alpha[i] = 0.0f;
            }
            sh_alpha[m_eff] = 1.0f;
        }
    }
    __syncthreads();

    for (uint32_t d = tid; d < D; d += tpg) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < m_eff; ++k) {
            const uint64_t hoff = hist_b_off + static_cast<uint64_t>(k) * d_u64 + d;
            const float zk = Z_hist[hoff];
            const float gk = G_hist[hoff];
            acc = fmaf(sh_alpha[k], fmaf(beta, gk, zk), acc);
        }
        const float zc = z_curr[z_off + d];
        const float gc = f_curr[z_off + d] - zc;
        acc = fmaf(sh_alpha[m_eff], fmaf(beta, gc, zc), acc);
        z_next[z_off + d] = acc;
    }
}

// ============================================================================
// 14. Contractive DEQ O(1)-Memory IFT Backward Fixed-Point Step
//     (`contractive_deq_ift_bwd_step_f32`)
//     Computes v_raw = J_f^T * v_curr + d_z_star,
//              v_next = (1 - damping) * v_curr + damping * v_raw,
//              res_norm_sq[b] = ||v_raw - v_curr||_2^2.
//     - If J_f != nullptr: uses Jacobian [B, D, D] (or shared [D, D] if shared_jac != 0).
//     - Else if jtv_in != nullptr: uses externally-computed matrix-free VJP J_f^T v [B, D].
//     Grid:  (B, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void contractive_deq_ift_bwd_step_f32(
    const float* v_curr,
    const float* d_z_star,
    const float* J_f,
    const float* jtv_in,
    float* v_next,
    float* res_norm_sq,
    uint32_t B,
    uint32_t D,
    float damping,
    uint32_t shared_jac
) {
    const uint32_t b = blockIdx.x;
    if (b >= B || D == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t d_u64 = static_cast<uint64_t>(D);
    const uint64_t v_off = static_cast<uint64_t>(b) * d_u64;
    const float* v_b = v_curr + v_off;
    const float* dz_b = d_z_star + v_off;
    float* vn_b = v_next + v_off;

    __shared__ float partial[32];
    __shared__ float sh_v[1024];

    const bool cache_v = (J_f != nullptr) && (D <= 1024u);
    if (cache_v) {
        for (uint32_t i = tid; i < D; i += tpg) {
            sh_v[i] = v_b[i];
        }
        __syncthreads();
    }

    const float* J_b = (J_f != nullptr)
        ? (J_f + ((shared_jac != 0u) ? 0ull : (static_cast<uint64_t>(b) * d_u64 * d_u64)))
        : nullptr;

    float lrsq = 0.0f;
    for (uint32_t j = tid; j < D; j += tpg) {
        float jtv = 0.0f;
        if (J_b != nullptr) {
            if (cache_v) {
                for (uint32_t i = 0u; i < D; ++i) {
                    jtv = fmaf(J_b[static_cast<uint64_t>(i) * d_u64 + static_cast<uint64_t>(j)],
                               sh_v[i], jtv);
                }
            } else {
                for (uint32_t i = 0u; i < D; ++i) {
                    jtv = fmaf(J_b[static_cast<uint64_t>(i) * d_u64 + static_cast<uint64_t>(j)],
                               v_b[i], jtv);
                }
            }
        } else if (jtv_in != nullptr) {
            jtv = jtv_in[v_off + j];
        }
        const float vc = cache_v ? sh_v[j] : v_b[j];
        const float v_raw = jtv + dz_b[j];
        const float diff = v_raw - vc;
        lrsq = fmaf(diff, diff, lrsq);
        vn_b[j] = fmaf(damping, diff, vc);
    }

    const float rsq = block_reduce_sum(lrsq, partial);
    if (tid == 0u && res_norm_sq != nullptr) {
        res_norm_sq[b] = rsq;
    }
}

// ============================================================================
// 15. Parallel Multi-Pole Fractional SOE Scan Forward (`fractional_soe_scan_fwd_f32`)
//     H_t[b, d, m] = exp_s_dt[m] * H_{t-1}[b, d, m] + x_drive[b, t, d]
//     y_out[b, t, d] = sum_{m=0}^{M-1} weights[m] * H_t[b, d, m]
//     - Arbitrary M supported via zero-workspace 32-pole register tiling!
//     Grid:  (((B * D) + 255) / 256, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void fractional_soe_scan_fwd_f32(
    const float* x_drive,
    const float* exp_s_dt,
    const float* weights,
    const float* H_init,
    float* y_out,
    float* H_final,
    uint32_t B,
    uint32_t T,
    uint32_t D,
    uint32_t M
) {
    if (B == 0u || T == 0u || D == 0u || M == 0u) return;

    __shared__ float sh_decay[256];
    __shared__ float sh_weights[256];

    const bool cache_poles = (M <= 256u);
    if (cache_poles) {
        for (uint32_t m = threadIdx.x; m < M; m += blockDim.x) {
            sh_decay[m] = exp_s_dt[m];
            sh_weights[m] = weights[m];
        }
        __syncthreads();
    }

    const uint64_t total_bd = static_cast<uint64_t>(B) * static_cast<uint64_t>(D);
    const uint64_t bd = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                      + static_cast<uint64_t>(threadIdx.x);
    if (bd >= total_bd) return;

    const uint64_t b = bd / static_cast<uint64_t>(D);
    const uint64_t d = bd - b * static_cast<uint64_t>(D);
    const uint64_t bt_base = b * static_cast<uint64_t>(T) * static_cast<uint64_t>(D) + d;
    const uint64_t h_base = bd * static_cast<uint64_t>(M);

    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        const uint32_t tile_m = klearu_min_u32(32u, M - m0);
        float h_reg[32];
        float a_reg[32];
        float w_reg[32];
        for (uint32_t ml = 0u; ml < tile_m; ++ml) {
            const uint32_t m = m0 + ml;
            h_reg[ml] = (H_init != nullptr) ? H_init[h_base + m] : 0.0f;
            a_reg[ml] = cache_poles ? sh_decay[m] : exp_s_dt[m];
            w_reg[ml] = cache_poles ? sh_weights[m] : weights[m];
        }

        for (uint32_t t = 0u; t < T; ++t) {
            const uint64_t td_idx = bt_base + static_cast<uint64_t>(t) * static_cast<uint64_t>(D);
            const float xv = x_drive[td_idx];
            float acc = 0.0f;
            for (uint32_t ml = 0u; ml < tile_m; ++ml) {
                const float hn = fmaf(a_reg[ml], h_reg[ml], xv);
                h_reg[ml] = hn;
                acc = fmaf(w_reg[ml], hn, acc);
            }
            if (m0 == 0u) {
                y_out[td_idx] = acc;
            } else {
                y_out[td_idx] += acc;
            }
        }

        if (H_final != nullptr) {
            for (uint32_t ml = 0u; ml < tile_m; ++ml) {
                H_final[h_base + m0 + ml] = h_reg[ml];
            }
        }
    }
}

// ============================================================================
// 16. Exact Reverse-Time Multi-Pole SOE Adjoint Backward (`fractional_soe_scan_bwd_f32`)
//     Computes exact dX [B, T, D], optional dH_init [B, D, M], and optional
//     dWeights [M] (atomic-accumulated when x_drive != nullptr && dWeights != nullptr).
//     Grid:  (((B * D) + 255) / 256, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void fractional_soe_scan_bwd_f32(
    const float* dY,
    const float* dH_final,
    const float* x_drive,
    const float* H_init,
    const float* exp_s_dt,
    const float* weights,
    float* dX,
    float* dH_init,
    float* dWeights,
    uint32_t B,
    uint32_t T,
    uint32_t D,
    uint32_t M
) {
    if (B == 0u || T == 0u || D == 0u || M == 0u) return;

    __shared__ float sh_decay[256];
    __shared__ float sh_weights[256];

    const bool cache_poles = (M <= 256u);
    if (cache_poles) {
        for (uint32_t m = threadIdx.x; m < M; m += blockDim.x) {
            sh_decay[m] = exp_s_dt[m];
            sh_weights[m] = weights[m];
        }
        __syncthreads();
    }

    const uint64_t total_bd = static_cast<uint64_t>(B) * static_cast<uint64_t>(D);
    const uint64_t bd = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
                      + static_cast<uint64_t>(threadIdx.x);
    if (bd >= total_bd) return;

    const uint64_t b = bd / static_cast<uint64_t>(D);
    const uint64_t d = bd - b * static_cast<uint64_t>(D);
    const uint64_t bt_base = b * static_cast<uint64_t>(T) * static_cast<uint64_t>(D) + d;
    const uint64_t h_base = bd * static_cast<uint64_t>(M);
    const bool want_dw = (dWeights != nullptr) && (x_drive != nullptr);

    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        const uint32_t tile_m = klearu_min_u32(32u, M - m0);
        float carry[32];
        float a_reg[32];
        float w_reg[32];
        for (uint32_t ml = 0u; ml < tile_m; ++ml) {
            const uint32_t m = m0 + ml;
            carry[ml] = (dH_final != nullptr) ? dH_final[h_base + m] : 0.0f;
            a_reg[ml] = cache_poles ? sh_decay[m] : exp_s_dt[m];
            w_reg[ml] = cache_poles ? sh_weights[m] : weights[m];
        }

        for (uint32_t rev = 0u; rev < T; ++rev) {
            const uint32_t t = T - 1u - rev;
            const uint64_t td_idx = bt_base + static_cast<uint64_t>(t) * static_cast<uint64_t>(D);
            const float dy = dY[td_idx];
            float dx_acc = 0.0f;
            for (uint32_t ml = 0u; ml < tile_m; ++ml) {
                const float bar_h = fmaf(w_reg[ml], dy, carry[ml]);
                dx_acc += bar_h;
                carry[ml] = a_reg[ml] * bar_h;
            }
            if (m0 == 0u) {
                dX[td_idx] = dx_acc;
            } else {
                dX[td_idx] += dx_acc;
            }
        }

        if (dH_init != nullptr) {
            for (uint32_t ml = 0u; ml < tile_m; ++ml) {
                dH_init[h_base + m0 + ml] = carry[ml];
            }
        }

        if (want_dw) {
            float h_reg[32];
            float dw_acc[32];
            for (uint32_t ml = 0u; ml < tile_m; ++ml) {
                const uint32_t m = m0 + ml;
                h_reg[ml] = (H_init != nullptr) ? H_init[h_base + m] : 0.0f;
                dw_acc[ml] = 0.0f;
            }
            for (uint32_t t = 0u; t < T; ++t) {
                const uint64_t td_idx = bt_base + static_cast<uint64_t>(t) * static_cast<uint64_t>(D);
                const float xv = x_drive[td_idx];
                const float dy = dY[td_idx];
                for (uint32_t ml = 0u; ml < tile_m; ++ml) {
                    const float hn = fmaf(a_reg[ml], h_reg[ml], xv);
                    h_reg[ml] = hn;
                    dw_acc[ml] = fmaf(hn, dy, dw_acc[ml]);
                }
            }
            for (uint32_t ml = 0u; ml < tile_m; ++ml) {
                train_atomic_add_f32(&dWeights[m0 + ml], dw_acc[ml]);
            }
        }
    }
}

// ============================================================================
// 17. Batched ICNN Brenier Map Gradient & Diagonal/Full PSD Hessian
//     (`icnn_brenier_grad_hess_f32`)
//     psi(x) = 0.5*alpha*||x||^2 + sum_{h=0}^{H-1} max(w_h, 0) * softplus_beta(A_h . x + b_h)
//     - psi_out:  optional [B] potential value
//     - grad_out: [B, D] Brenier transport map grad psi(x)
//     - hess_out: optional [B, D] diagonal Hessian (full_hess == 0)
//                 or [B, D, D] full symmetric PSD Hessian (full_hess != 0)
//     Grid:  (B, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void icnn_brenier_grad_hess_f32(
    const float* x,
    const float* A,
    const float* b_bias,
    const float* w_out,
    float* psi_out,
    float* grad_out,
    float* hess_out,
    uint32_t B,
    uint32_t D,
    uint32_t H,
    float beta,
    float alpha_quad,
    uint32_t full_hess
) {
    const uint32_t b = blockIdx.x;
    if (b >= B || D == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t d_u64 = static_cast<uint64_t>(D);
    const float* x_b = x + static_cast<uint64_t>(b) * d_u64;
    float* g_b = grad_out + static_cast<uint64_t>(b) * d_u64;

    const float beta_safe = fmaxf(beta, 1e-4f);
    const float alpha_safe = fmaxf(alpha_quad, 0.0f);

    __shared__ float partial[32];
    __shared__ float sh_x[1024];
    __shared__ float sh_g1[256];
    __shared__ float sh_g2[256];

    const bool cache_x = (D <= 1024u);
    float local_xsq = 0.0f;
    for (uint32_t d = tid; d < D; d += tpg) {
        const float xv = x_b[d];
        if (cache_x) sh_x[d] = xv;
        local_xsq = fmaf(xv, xv, local_xsq);
        g_b[d] = alpha_safe * xv;
    }
    const float xsq = block_reduce_sum(local_xsq, partial);
    float psi_acc = 0.5f * alpha_safe * xsq;

    if (hess_out != nullptr) {
        if (full_hess == 0u) {
            for (uint32_t d = tid; d < D; d += tpg) {
                hess_out[static_cast<uint64_t>(b) * d_u64 + d] = alpha_safe;
            }
        } else {
            const uint64_t dd = d_u64 * d_u64;
            float* H_b = hess_out + static_cast<uint64_t>(b) * dd;
            for (uint64_t ij = static_cast<uint64_t>(tid); ij < dd; ij += static_cast<uint64_t>(tpg)) {
                const uint64_t i = ij / d_u64;
                const uint64_t j = ij - i * d_u64;
                H_b[ij] = (i == j) ? alpha_safe : 0.0f;
            }
        }
    }
    __syncthreads();

    for (uint32_t h0 = 0u; h0 < H; h0 += 256u) {
        const uint32_t h_tile = klearu_min_u32(256u, H - h0);
        float local_psi = 0.0f;
        if (tid < h_tile) {
            const uint32_t h = h0 + tid;
            const uint64_t a_off = static_cast<uint64_t>(h) * d_u64;
            float z = (b_bias != nullptr) ? b_bias[h] : 0.0f;
            if (cache_x) {
                for (uint32_t d = 0u; d < D; ++d) {
                    z = fmaf(A[a_off + d], sh_x[d], z);
                }
            } else {
                for (uint32_t d = 0u; d < D; ++d) {
                    z = fmaf(A[a_off + d], x_b[d], z);
                }
            }
            const float wp = (w_out != nullptr) ? fmaxf(w_out[h], 0.0f) : 1.0f;
            const float sig = train_sigmoidf(beta_safe * z);
            sh_g1[tid] = wp * sig;
            sh_g2[tid] = wp * beta_safe * sig * (1.0f - sig);
            local_psi = wp * train_softplusf(z, beta_safe);
        }
        psi_acc += block_reduce_sum(local_psi, partial);

        for (uint32_t d = tid; d < D; d += tpg) {
            float ga = g_b[d];
            float h_diag_acc = (hess_out != nullptr && full_hess == 0u)
                ? hess_out[static_cast<uint64_t>(b) * d_u64 + d]
                : 0.0f;
            for (uint32_t hl = 0u; hl < h_tile; ++hl) {
                const float ahd = A[static_cast<uint64_t>(h0 + hl) * d_u64 + d];
                ga = fmaf(sh_g1[hl], ahd, ga);
                if (hess_out != nullptr && full_hess == 0u) {
                    h_diag_acc = fmaf(sh_g2[hl], ahd * ahd, h_diag_acc);
                }
            }
            g_b[d] = ga;
            if (hess_out != nullptr && full_hess == 0u) {
                hess_out[static_cast<uint64_t>(b) * d_u64 + d] = h_diag_acc;
            }
        }

        if (hess_out != nullptr && full_hess != 0u) {
            const uint64_t dd = d_u64 * d_u64;
            float* H_b = hess_out + static_cast<uint64_t>(b) * dd;
            for (uint64_t ij = static_cast<uint64_t>(tid); ij < dd; ij += static_cast<uint64_t>(tpg)) {
                const uint64_t i = ij / d_u64;
                const uint64_t j = ij - i * d_u64;
                float ha = H_b[ij];
                for (uint32_t hl = 0u; hl < h_tile; ++hl) {
                    const uint64_t a_off = static_cast<uint64_t>(h0 + hl) * d_u64;
                    ha = fmaf(sh_g2[hl] * A[a_off + i], A[a_off + j], ha);
                }
                H_b[ij] = ha;
            }
        }
        __syncthreads();
    }

    if (tid == 0u && psi_out != nullptr) {
        psi_out[b] = psi_acc;
    }
}

// ============================================================================
// 18. Fused Epps-Pulley SIGReg Gradient in Kerdock ETF FWHT Space
//     (`sigreg_etf_fwht_bwd_f32`)
//     Computes p_{b, k} = FWHT(sigma_k * X_b) in LDS (zero HBM scratch),
//     evaluates Epps-Pulley ECF loss across quadrature nodes (t_nodes, w_nodes),
//     and pulls back the exact gradient dX += sigma_k * FWHT(dL / dp_{b, k}).
//     - D must be a power of 2 in 1..=1024. Caller must zero dX before launch.
//     Grid:  (num_bases, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sigreg_etf_fwht_bwd_f32(
    const float* X,
    const uint32_t* sign_masks,
    const float* t_nodes,
    const float* w_nodes,
    float* slice_losses,
    float* dX,
    uint32_t B,
    uint32_t D,
    uint32_t num_bases,
    uint32_t Q,
    float grad_scale
) {
    const uint32_t k = blockIdx.x;
    if (k >= num_bases || D == 0u || D > 1024u || (D & (D - 1u)) != 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint32_t wpb = (D + 31u) >> 5u;

    if (B == 0u || Q == 0u) {
        if (slice_losses != nullptr) {
            for (uint32_t d = tid; d < D; d += tpg) {
                slice_losses[static_cast<uint64_t>(k) * static_cast<uint64_t>(D) + d] = 0.0f;
            }
        }
        return;
    }

    __shared__ float sh_vec[1024];
    __shared__ float sh_c[1024];
    __shared__ float sh_s[1024];

    if (slice_losses != nullptr) {
        for (uint32_t d = tid; d < D; d += tpg) {
            slice_losses[static_cast<uint64_t>(k) * static_cast<uint64_t>(D) + d] = 0.0f;
        }
    }
    __syncthreads();

    const float inv_B = 1.0f / static_cast<float>(B);

    for (uint32_t q = 0u; q < Q; ++q) {
        const float tq = t_nodes[q];
        const float wq = w_nodes[q];
        const float phi0 = expf(-0.5f * tq * tq);

        for (uint32_t d = tid; d < D; d += tpg) {
            sh_c[d] = 0.0f;
            sh_s[d] = 0.0f;
        }
        __syncthreads();

        // Pass 1: mean cos(tq * p) and sin(tq * p) over batch B.
        for (uint32_t b = 0u; b < B; ++b) {
            const uint64_t x_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(D);
            for (uint32_t d = tid; d < D; d += tpg) {
                const float sg = train_etf_sign(sign_masks, k, wpb, d);
                sh_vec[d] = sg * X[x_off + d];
            }
            __syncthreads();
            train_block_fwht_f32(sh_vec, D, tid, tpg);

            for (uint32_t d = tid; d < D; d += tpg) {
                const float arg = tq * sh_vec[d];
                sh_c[d] += cosf(arg);
                sh_s[d] += sinf(arg);
            }
            __syncthreads();
        }

        const float coeff = (2.0f * inv_B) * grad_scale * wq * tq;
        for (uint32_t d = tid; d < D; d += tpg) {
            const float dc = sh_c[d] * inv_B - phi0;
            const float ds = sh_s[d] * inv_B;
            if (slice_losses != nullptr) {
                slice_losses[static_cast<uint64_t>(k) * static_cast<uint64_t>(D) + d]
                    += wq * (dc * dc + ds * ds);
            }
            sh_c[d] = dc * coeff;
            sh_s[d] = ds * coeff;
        }
        __syncthreads();

        // Pass 2: slice gradient pulled back through orthogonal FWHT & Kerdock signs.
        if (dX != nullptr) {
            for (uint32_t b = 0u; b < B; ++b) {
                const uint64_t x_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(D);
                for (uint32_t d = tid; d < D; d += tpg) {
                    const float sg = train_etf_sign(sign_masks, k, wpb, d);
                    sh_vec[d] = sg * X[x_off + d];
                }
                __syncthreads();
                train_block_fwht_f32(sh_vec, D, tid, tpg);

                for (uint32_t d = tid; d < D; d += tpg) {
                    const float arg = tq * sh_vec[d];
                    sh_vec[d] = sh_s[d] * cosf(arg) - sh_c[d] * sinf(arg);
                }
                __syncthreads();
                train_block_fwht_f32(sh_vec, D, tid, tpg);

                for (uint32_t d = tid; d < D; d += tpg) {
                    const float sg = train_etf_sign(sign_masks, k, wpb, d);
                    train_atomic_add_f32(&dX[x_off + d], sg * sh_vec[d]);
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 19. Fused Decoupled AdamW with FP32 Master & Stochastic-Rounded BF16 Copy
//     (`adamw_fused_bf16_master_f32`)
//     Grid:  ((n + 255) / 256, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void adamw_fused_bf16_master_f32(
    float* master_f32,
    float* m_f32,
    float* v_f32,
    const float* grad_f32,
    uint16_t* weights_bf16,
    uint32_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float grad_scale,
    uint32_t step,
    uint32_t rng_seed,
    uint32_t use_stochastic_round
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float g = grad_f32[idx] * grad_scale;
    const float m_new = fmaf(beta1, m_f32[idx], (1.0f - beta1) * g);
    const float v_new = fmaf(beta2, v_f32[idx], (1.0f - beta2) * g * g);

    const uint32_t step_safe = (step > 0u) ? step : 1u;
    const float bc1 = fmaxf(1.0f - powf(beta1, static_cast<float>(step_safe)), 1e-12f);
    const float bc2 = fmaxf(1.0f - powf(beta2, static_cast<float>(step_safe)), 1e-12f);
    const float m_hat = m_new / bc1;
    const float v_hat = v_new / bc2;

    float w = master_f32[idx];
    w = fmaf(-lr * weight_decay, w, w);
    w -= lr * m_hat / (sqrtf(v_hat) + eps);

    master_f32[idx] = w;
    m_f32[idx] = m_new;
    v_f32[idx] = v_new;

    if (weights_bf16 != nullptr) {
        if (use_stochastic_round != 0u) {
            const uint32_t h = train_hash_u32(idx ^ (step_safe * 0x27D4EB2Du), rng_seed);
            weights_bf16[idx] = train_f32_to_bf16_sr(w, h & 0xFFFFu);
        } else {
            weights_bf16[idx] = klearu_f32_to_bf16(w);
        }
    }
}

// ============================================================================
// 20. Batched Zolotarev-Muon Matrix Polynomial Step (`zolotarev_muon_poly_step_f32`)
//     X_out[b] = a * X[b] + b * (X[b] * G[b]) + c * (X[b] * G[b]^2)
//     - X, X_out: [B, M, N],  G: [B, N, N],  G_sq: optional [B, N, N] precomputed G^2
//     - When G_sq == nullptr and N <= 1024, fuses X*G and (X*G)*G in LDS
//       (in-place safe `X_out == X`). When G_sq != nullptr, supports arbitrary N.
//     Grid:  (M, B, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void zolotarev_muon_poly_step_f32(
    const float* X,
    const float* G,
    const float* G_sq,
    float* X_out,
    uint32_t B,
    uint32_t M,
    uint32_t N,
    float coeff_a,
    float coeff_b,
    float coeff_c
) {
    const uint32_t row = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= B || row >= M || N == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t n_u64 = static_cast<uint64_t>(N);
    const uint64_t x_row_off = (static_cast<uint64_t>(b) * static_cast<uint64_t>(M)
                              + static_cast<uint64_t>(row)) * n_u64;
    const uint64_t g_off = static_cast<uint64_t>(b) * n_u64 * n_u64;

    const float* x_row = X + x_row_off;
    const float* g_mat = G + g_off;
    float* out_row = X_out + x_row_off;

    __shared__ float sh_x[1024];
    __shared__ float sh_xg[1024];

    if (G_sq != nullptr) {
        const float* g2_mat = G_sq + g_off;
        const bool cache_x = (N <= 1024u);
        if (cache_x) {
            for (uint32_t k = tid; k < N; k += tpg) {
                sh_x[k] = x_row[k];
            }
            __syncthreads();
        }
        for (uint32_t j = tid; j < N; j += tpg) {
            float acc = coeff_a * (cache_x ? sh_x[j] : x_row[j]);
            for (uint32_t k = 0u; k < N; ++k) {
                const uint64_t gk = static_cast<uint64_t>(k) * n_u64 + static_cast<uint64_t>(j);
                const float comb = fmaf(coeff_b, g_mat[gk], coeff_c * g2_mat[gk]);
                acc = fmaf(cache_x ? sh_x[k] : x_row[k], comb, acc);
            }
            out_row[j] = acc;
        }
        return;
    }

    if (N > 1024u) return;

    for (uint32_t k = tid; k < N; k += tpg) {
        sh_x[k] = x_row[k];
    }
    __syncthreads();

    for (uint32_t j = tid; j < N; j += tpg) {
        float xg = 0.0f;
        for (uint32_t k = 0u; k < N; ++k) {
            xg = fmaf(sh_x[k], g_mat[static_cast<uint64_t>(k) * n_u64 + static_cast<uint64_t>(j)], xg);
        }
        sh_xg[j] = xg;
    }
    __syncthreads();

    for (uint32_t j = tid; j < N; j += tpg) {
        float xg2 = 0.0f;
        for (uint32_t k = 0u; k < N; ++k) {
            xg2 = fmaf(sh_xg[k], g_mat[static_cast<uint64_t>(k) * n_u64 + static_cast<uint64_t>(j)], xg2);
        }
        out_row[j] = fmaf(coeff_c, xg2, fmaf(coeff_b, sh_xg[j], coeff_a * sh_x[j]));
    }
}

// ============================================================================
// 21. SketchyGaLore Low-Rank Gradient Projection / Unprojection
//     (`sketchy_galore_proj_f32`)
//     - P: [M, R] row-major orthonormal projector basis
//     - direction == 0 (Project):   G_out[R, N] = beta*G_out + alpha * P^T[R, M] * G_in[M, N]
//     - direction != 0 (Unproject): G_out[M, N] = beta*G_out + alpha * P[M, R] * G_in[R, N]
//     Grid:  ((N + 15) / 16, ((direction == 0 ? R : M) + 15) / 16, 1)
//     Block: (16, 16, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sketchy_galore_proj_f32(
    const float* P,
    const float* G_in,
    float* G_out,
    uint32_t M,
    uint32_t N,
    uint32_t R,
    float alpha,
    float beta,
    uint32_t direction
) {
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t out_rows = (direction == 0u) ? R : M;
    const uint32_t inner_k  = (direction == 0u) ? M : R;
    const uint32_t row = blockIdx.y * 16u + ty;
    const uint32_t col = blockIdx.x * 16u + tx;

    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < inner_k; k0 += 16u) {
        const uint32_t a_k = k0 + tx;
        const uint32_t b_k = k0 + ty;
        if (direction == 0u) {
            As[ty][tx] = (row < R && a_k < M)
                ? P[static_cast<uint64_t>(a_k) * static_cast<uint64_t>(R) + static_cast<uint64_t>(row)]
                : 0.0f;
        } else {
            As[ty][tx] = (row < M && a_k < R)
                ? P[static_cast<uint64_t>(row) * static_cast<uint64_t>(R) + static_cast<uint64_t>(a_k)]
                : 0.0f;
        }
        Bs[ty][tx] = (b_k < inner_k && col < N)
            ? G_in[static_cast<uint64_t>(b_k) * static_cast<uint64_t>(N) + static_cast<uint64_t>(col)]
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(As[ty][kk], Bs[kk][tx], acc);
        }
        __syncthreads();
    }

    if (row < out_rows && col < N) {
        const uint64_t out_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(N)
                               + static_cast<uint64_t>(col);
        G_out[out_idx] = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, G_out[out_idx], alpha * acc);
    }
}

// ============================================================================
// 23. Compact WY / Orthogonal Null-Space Continual-Learning Gradient Projection
//     (`wy_nullspace_grad_proj_f32`)
//     - T_wy == nullptr: g_safe[b] = g_in[b] - alpha * U (U^T g_in[b])  (orthonormal U)
//     - T_wy != nullptr: g_safe[b] = g_in[b] - alpha * U (T_wy (U^T g_in[b])) (Compact WY)
//     - U: [D, R] row-major, T_wy: optional [R, R] row-major (requires R <= 256 if non-null).
//     - Supports in-place (`g_safe == g_in`).
//     Grid:  (B, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void wy_nullspace_grad_proj_f32(
    const float* g_in,
    const float* U,
    const float* T_wy,
    float* g_safe,
    uint32_t B,
    uint32_t D,
    uint32_t R,
    float alpha
) {
    const uint32_t b = blockIdx.x;
    if (b >= B || D == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t g_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(D);
    const float* gb = g_in + g_off;
    float* out_b = g_safe + g_off;

    if (R == 0u || U == nullptr) {
        if (out_b != gb) {
            for (uint32_t d = tid; d < D; d += tpg) {
                out_b[d] = gb[d];
            }
        }
        return;
    }

    __shared__ float partial[32];
    __shared__ float sh_c[256];
    __shared__ float sh_tc[256];

    if (T_wy != nullptr) {
        if (R > 256u) return;
        for (uint32_t r = 0u; r < R; ++r) {
            float ldot = 0.0f;
            for (uint32_t d = tid; d < D; d += tpg) {
                ldot = fmaf(U[static_cast<uint64_t>(d) * static_cast<uint64_t>(R)
                            + static_cast<uint64_t>(r)], gb[d], ldot);
            }
            const float dot = block_reduce_sum(ldot, partial);
            if (tid == 0u) {
                sh_c[r] = dot;
            }
        }
        __syncthreads();

        for (uint32_t r = tid; r < R; r += tpg) {
            float acc = 0.0f;
            const uint64_t t_row = static_cast<uint64_t>(r) * static_cast<uint64_t>(R);
            for (uint32_t c = 0u; c < R; ++c) {
                acc = fmaf(T_wy[t_row + c], sh_c[c], acc);
            }
            sh_tc[r] = acc;
        }
        __syncthreads();

        for (uint32_t d = tid; d < D; d += tpg) {
            float proj = 0.0f;
            const uint64_t u_row = static_cast<uint64_t>(d) * static_cast<uint64_t>(R);
            for (uint32_t r = 0u; r < R; ++r) {
                proj = fmaf(U[u_row + r], sh_tc[r], proj);
            }
            out_b[d] = fmaf(-alpha, proj, gb[d]);
        }
        return;
    }

    // Orthonormal U mode: copy g_in -> g_safe first (safe if aliased), then tile R by 256.
    if (out_b != gb) {
        for (uint32_t d = tid; d < D; d += tpg) {
            out_b[d] = gb[d];
        }
        __syncthreads();
    }

    for (uint32_t r0 = 0u; r0 < R; r0 += 256u) {
        const uint32_t r_tile = klearu_min_u32(256u, R - r0);
        for (uint32_t rl = 0u; rl < r_tile; ++rl) {
            const uint32_t r = r0 + rl;
            float ldot = 0.0f;
            for (uint32_t d = tid; d < D; d += tpg) {
                ldot = fmaf(U[static_cast<uint64_t>(d) * static_cast<uint64_t>(R)
                            + static_cast<uint64_t>(r)], gb[d], ldot);
            }
            const float dot = block_reduce_sum(ldot, partial);
            if (tid == 0u) {
                sh_c[rl] = dot;
            }
        }
        __syncthreads();

        for (uint32_t d = tid; d < D; d += tpg) {
            float proj = 0.0f;
            const uint64_t u_row = static_cast<uint64_t>(d) * static_cast<uint64_t>(R)
                                 + static_cast<uint64_t>(r0);
            for (uint32_t rl = 0u; rl < r_tile; ++rl) {
                proj = fmaf(U[u_row + rl], sh_c[rl], proj);
            }
            out_b[d] = fmaf(-alpha, proj, out_b[d]);
        }
        __syncthreads();
    }
}

// ============================================================================
// 24. Fused Global L2 Norm Reduction & Conditional Gradient Scaling
//     (`grad_clip_scale_f32`)
//     - mode == 0: Single-block fused norm + conditional clip (`Grid: (1,1,1), Block: (256,1,1)`)
//     - mode == 1: Multi-block Phase 1 — atomicAdd block L2 norm^2 into `global_norm_sq[0]`
//     - mode == 2: Multi-block Phase 2 — scale `grad` using `sqrt(global_norm_sq[0])`
//     Grid:  (mode == 0 ? 1 : ((n + 255) / 256), 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void grad_clip_scale_f32(
    float* grad,
    float* global_norm_sq,
    uint32_t n,
    float max_norm,
    float eps,
    uint32_t mode
) {
    if (n == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    __shared__ float partial[32];

    if (mode == 0u) {
        if (blockIdx.x != 0u) return;
        float lsq = 0.0f;
        for (uint32_t i = tid; i < n; i += tpg) {
            const float g = grad[i];
            lsq = fmaf(g, g, lsq);
        }
        const float nsq = block_reduce_sum(lsq, partial);
        if (tid == 0u && global_norm_sq != nullptr) {
            global_norm_sq[0] = nsq;
        }
        const float norm = sqrtf(nsq);
        if (max_norm > 0.0f && norm > max_norm) {
            const float scale = max_norm / (norm + fmaxf(eps, 1e-12f));
            for (uint32_t i = tid; i < n; i += tpg) {
                grad[i] *= scale;
            }
        }
        return;
    }

    const uint32_t idx = blockIdx.x * tpg + tid;

    if (mode == 1u) {
        const float g = (idx < n) ? grad[idx] : 0.0f;
        const float block_sq = block_reduce_sum(g * g, partial);
        if (tid == 0u && global_norm_sq != nullptr) {
            train_atomic_add_f32(&global_norm_sq[0], block_sq);
        }
        return;
    }

    if (idx >= n || global_norm_sq == nullptr) return;
    const float norm = sqrtf(fmaxf(global_norm_sq[0], 0.0f));
    if (max_norm > 0.0f && norm > max_norm) {
        const float scale = max_norm / (norm + fmaxf(eps, 1e-12f));
        grad[idx] *= scale;
    }
}
