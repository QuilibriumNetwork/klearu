// ============================================================================
// Klearu Systems M–V Exotic Math AMD HIP / ROCm Kernels (`mv_kernels.hip`)
//   - True dual-wavefront support:
//       * AMD CDNA (Wave64: MI100 / MI210 / MI250X / MI300X / MI325X)
//       * AMD RDNA (Wave32: RX 6000 / 7000 / 9000)
//   - 6 `extern "C" __global__ __launch_bounds__(256)` kernels with exact
//     1-to-1 C ABI, symbol names, parameter order, and math parity with
//     `cuda/mv_kernels.cu`:
//       1. lorentz_distance_attn_f32      (Hyperbolic Minkowski dist + softmax + Einstein midpoint)
//       2. chebyshev_wavelet_step_2d_f32  (Matrix-free 2D normalized grid Laplacian Chebyshev step)
//       3. tt_core_contract_f32           (Batched Tensor-Train core contraction)
//       4. signature_chen_combine_f32     (Parallel associative depth-2 Chen signature product)
//       5. port_hamiltonian_step_f32      (Fused RK2 low-rank Port-Hamiltonian step)
//       6. kalman_rank1_update_f32        (Batched Potter square-root rank-1 Kalman update)
//   - Zero external SDK includes under HIPRTC (`__HIPCC_RTC__`).
// ============================================================================

#if !defined(KLEARU_EXOTIC_INLINE_COMMON) && !defined(KLEARU_EXOTIC_HIP_COMMON_HPP)
#include "exotic_common.hpp"
#endif

__device__ __forceinline__ float mv_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

// Numerically stable acosh(max(z, 1)) avoiding catastrophic cancellation near z = 1
// and requiring zero extra RTC math headers beyond `log1pf` / `sqrtf`.
__device__ __forceinline__ float mv_acoshf(float z) {
    const float zc = fmaxf(z, 1.0f);
    const float d  = zc - 1.0f;
    return log1pf(d + sqrtf(d * (d + 2.0f)));
}

__device__ __forceinline__ float mv_grid_inv_sqrt_deg(int y, int x, int H, int W) {
    const int deg = ((y > 0) ? 1 : 0)
                  + ((y + 1 < H) ? 1 : 0)
                  + ((x > 0) ? 1 : 0)
                  + ((x + 1 < W) ? 1 : 0);
    return (deg > 0) ? mv_rsqrtf(static_cast<float>(deg)) : 0.0f;
}

// ============================================================================
// 1. Hyperbolic Lorentz Distance Attention & Einstein Midpoint Aggregation
//    - Q: [N, D_plus_1], K: [M, D_plus_1], V: [M, D_plus_1], Out: [N, D_plus_1]
//    - Minkowski inner product: <x, y>_L = -x_0 * y_0 + sum_{d=1..D} x_d * y_d
//    - Geodesic distance:       d_L(q, k) = (1 / sqrt(c)) * acosh(max(-c * <q, k>_L, 1))
//    - Attention logit:         s_{i, j}  = -beta * d_L(q_i, k_j)
//    - Einstein / Lorentz midpoint projection back onto H^d_c (<m, m>_L = -1/c):
//        m_i = m_tilde_i / sqrt(c * max(m_tilde_{i,0}^2 - ||m_tilde_{i,1:}||^2, eps))
//    Grid:  (N, 1, 1)  — one workgroup per query i in 0..N
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void lorentz_distance_attn_f32(
    const float* Q,
    const float* K,
    const float* V,
    float* Out,
    int N,
    int M,
    int D_plus_1,
    float curvature,
    float beta
) {
    const int qi = static_cast<int>(blockIdx.x);
    if (N <= 0 || M <= 0 || D_plus_1 <= 1 || qi >= N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const float c = fmaxf(curvature, 1e-6f);
    const float inv_sqrt_c = mv_rsqrtf(c);

    __shared__ float partial[32];
    __shared__ float sh_w[256];
    __shared__ float sh_q[1024];
    __shared__ float sh_m0;

    const uint64_t d_stride = static_cast<uint64_t>(D_plus_1);
    const float* q_row = Q + static_cast<uint64_t>(qi) * d_stride;
    float* out_row = Out + static_cast<uint64_t>(qi) * d_stride;

    const bool cache_q = (D_plus_1 <= 1024);
    if (cache_q) {
        for (int d = static_cast<int>(tid); d < D_plus_1; d += static_cast<int>(tpg)) {
            sh_q[d] = q_row[d];
        }
    }
    for (int d = static_cast<int>(tid); d < D_plus_1; d += static_cast<int>(tpg)) {
        out_row[d] = 0.0f;
    }
    __syncthreads();

    const int tile_cap = (tpg < 256u) ? static_cast<int>(tpg) : 256;
    float running_max = klearu_neg_inf();
    float running_sum = 0.0f;

    for (int j0 = 0; j0 < M; j0 += tile_cap) {
        const int rem = M - j0;
        const int tile_m = (rem < tile_cap) ? rem : tile_cap;

        float logit = klearu_neg_inf();
        if (static_cast<int>(tid) < tile_m) {
            const float* k_row = K + static_cast<uint64_t>(j0 + static_cast<int>(tid)) * d_stride;
            const float q0 = cache_q ? sh_q[0] : q_row[0];
            float mink = -q0 * k_row[0];
            if (cache_q) {
                for (int d = 1; d < D_plus_1; ++d) {
                    mink = fmaf(sh_q[d], k_row[d], mink);
                }
            } else {
                for (int d = 1; d < D_plus_1; ++d) {
                    mink = fmaf(q_row[d], k_row[d], mink);
                }
            }
            const float dist = inv_sqrt_c * mv_acoshf(-c * mink);
            logit = -beta * dist;
        }

        const float tile_max = block_reduce_max(logit, partial);
        float new_max = fmaxf(running_max, tile_max);
        if (!klearu_isfinite(new_max)) {
            new_max = 0.0f;
        }
        const float rescale = klearu_isfinite(running_max) ? expf(running_max - new_max) : 0.0f;

        const float w_unnorm = (static_cast<int>(tid) < tile_m && klearu_isfinite(logit))
            ? expf(logit - new_max)
            : 0.0f;
        if (static_cast<int>(tid) < tile_m) {
            sh_w[tid] = w_unnorm;
        }
        const float tile_sum = block_reduce_sum(w_unnorm, partial);
        running_sum = running_sum * rescale + tile_sum;
        running_max = new_max;

        for (int d = static_cast<int>(tid); d < D_plus_1; d += static_cast<int>(tpg)) {
            float acc = out_row[d] * rescale;
            for (int jj = 0; jj < tile_m; ++jj) {
                acc = fmaf(
                    sh_w[jj],
                    V[static_cast<uint64_t>(j0 + jj) * d_stride + static_cast<uint64_t>(d)],
                    acc
                );
            }
            out_row[d] = acc;
        }
        __syncthreads();
    }

    const float inv_sum = 1.0f / fmaxf(running_sum, 1e-38f);
    float local_space_sq = 0.0f;
    for (int d = static_cast<int>(tid); d < D_plus_1; d += static_cast<int>(tpg)) {
        const float md = out_row[d] * inv_sum;
        out_row[d] = md;
        if (d == 0) {
            sh_m0 = md;
        } else {
            local_space_sq = fmaf(md, md, local_space_sq);
        }
    }
    const float space_sq = block_reduce_sum(local_space_sq, partial);
    const float m0 = sh_m0;
    const float neg_mink = fmaxf(m0 * m0 - space_sq, 1e-12f);
    const float proj_scale = mv_rsqrtf(c * neg_mink);

    for (int d = static_cast<int>(tid); d < D_plus_1; d += static_cast<int>(tpg)) {
        out_row[d] *= proj_scale;
    }
}

// ============================================================================
// 2. Matrix-Free 2D Normalized Grid Laplacian Chebyshev Wavelet Recurrence Step
//    - Symmetric normalized 4-neighbor grid Laplacian:
//        L_tilde(f)[c, y, x] = (L_sym - I)(f)[c, y, x]
//                            = -sum_{(y',x')~(y,x)} f[c, y', x'] / sqrt(deg(y,x)*deg(y',x'))
//      (spectrum strictly in [-1, 1]; isolated 1x1 pixel uses L_tilde = -I).
//    - Recurrence step:
//        is_first_step != 0: t_next = L_tilde(t_curr)
//        is_first_step == 0: t_next = 2 * L_tilde(t_curr) - t_prev
//        if (accum != nullptr): accum += coeff_next * t_next
//    - Host loop for y = sum_{k=0}^{K_order} c_k * T_k(L_tilde) * x:
//        0. Set t0 = x, accum = c[0] * x.
//        1. If K_order >= 1: launch with (nullptr, t0, t1, accum, c[1], C, H, W, 1).
//        2. For k = 2..=K_order: launch with (t_prev, t_curr, t_next, accum, c[k], C, H, W, 0)
//           and cyclically rotate (t_prev, t_curr, t_next).
//    Grid:  (ceil(C * H * W / 256), 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void chebyshev_wavelet_step_2d_f32(
    const float* t_prev,
    const float* t_curr,
    float* t_next,
    float* accum,
    float coeff_next,
    int C,
    int H,
    int W,
    int is_first_step
) {
    if (C <= 0 || H <= 0 || W <= 0) return;

    const uint64_t hw = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t total = static_cast<uint64_t>(C) * hw;
    const uint64_t idx =
        static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
        + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t c = idx / hw;
    const uint64_t rem = idx - c * hw;
    const int y = static_cast<int>(rem / static_cast<uint64_t>(W));
    const int x = static_cast<int>(rem - static_cast<uint64_t>(y) * static_cast<uint64_t>(W));
    const uint64_t plane_off = c * hw;

    const float inv_sdeg = mv_grid_inv_sqrt_deg(y, x, H, W);
    float lt_val;
    if (inv_sdeg == 0.0f) {
        lt_val = -t_curr[idx];
    } else {
        float nbr_sum = 0.0f;
        if (y > 0) {
            nbr_sum = fmaf(
                t_curr[plane_off + static_cast<uint64_t>(y - 1) * static_cast<uint64_t>(W) + static_cast<uint64_t>(x)],
                mv_grid_inv_sqrt_deg(y - 1, x, H, W),
                nbr_sum
            );
        }
        if (y + 1 < H) {
            nbr_sum = fmaf(
                t_curr[plane_off + static_cast<uint64_t>(y + 1) * static_cast<uint64_t>(W) + static_cast<uint64_t>(x)],
                mv_grid_inv_sqrt_deg(y + 1, x, H, W),
                nbr_sum
            );
        }
        if (x > 0) {
            nbr_sum = fmaf(
                t_curr[plane_off + static_cast<uint64_t>(y) * static_cast<uint64_t>(W) + static_cast<uint64_t>(x - 1)],
                mv_grid_inv_sqrt_deg(y, x - 1, H, W),
                nbr_sum
            );
        }
        if (x + 1 < W) {
            nbr_sum = fmaf(
                t_curr[plane_off + static_cast<uint64_t>(y) * static_cast<uint64_t>(W) + static_cast<uint64_t>(x + 1)],
                mv_grid_inv_sqrt_deg(y, x + 1, H, W),
                nbr_sum
            );
        }
        lt_val = -inv_sdeg * nbr_sum;
    }

    const float next_val = (is_first_step != 0 || t_prev == nullptr)
        ? lt_val
        : fmaf(2.0f, lt_val, -t_prev[idx]);
    t_next[idx] = next_val;
    if (accum != nullptr) {
        accum[idx] = fmaf(coeff_next, next_val, accum[idx]);
    }
}

// ============================================================================
// 3. Batched Tensor-Train Core Contraction
//    Y[b, o, rr] = sum_{rl=0}^{r_left-1} sum_{i=0}^{n_in-1}
//                    X[b, rl, i] * Core[rl, o, i, rr]
//    - X:    [B, r_left, n_in]
//    - Core: [r_left, n_out, n_in, r_right]
//    - Y:    [B, n_out, r_right]
//    Grid:  (ceil(B * n_out * r_right / 256), 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void tt_core_contract_f32(
    const float* X,
    const float* Core,
    float* Y,
    int B,
    int r_left,
    int n_out,
    int n_in,
    int r_right
) {
    if (B <= 0 || r_left <= 0 || n_out <= 0 || n_in <= 0 || r_right <= 0) return;

    const uint64_t out_stride = static_cast<uint64_t>(n_out) * static_cast<uint64_t>(r_right);
    const uint64_t total = static_cast<uint64_t>(B) * out_stride;
    const uint64_t idx =
        static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
        + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total) return;

    const uint64_t b = idx / out_stride;
    const uint64_t rem = idx - b * out_stride;
    const uint64_t o = rem / static_cast<uint64_t>(r_right);
    const uint64_t rr = rem - o * static_cast<uint64_t>(r_right);

    const uint64_t x_b_off = b * static_cast<uint64_t>(r_left) * static_cast<uint64_t>(n_in);
    float acc = 0.0f;
    for (int rl = 0; rl < r_left; ++rl) {
        const uint64_t x_row = x_b_off + static_cast<uint64_t>(rl) * static_cast<uint64_t>(n_in);
        const uint64_t c_base =
            (static_cast<uint64_t>(rl) * static_cast<uint64_t>(n_out) + o)
            * static_cast<uint64_t>(n_in);
        for (int i = 0; i < n_in; ++i) {
            const float xv = X[x_row + static_cast<uint64_t>(i)];
            const float cv = Core[(c_base + static_cast<uint64_t>(i)) * static_cast<uint64_t>(r_right) + rr];
            acc = fmaf(xv, cv, acc);
        }
    }
    Y[idx] = acc;
}

// ============================================================================
// 4. Parallel Associative Depth-2 Chen Path Signature Multiplication
//    - C1[k, i]    = A1[k, i] + B1[k, i]
//    - C2[k, i, j] = A2[k, i, j] + B2[k, i, j] + A1[k, i] * B1[k, j]
//    - Alias-safe / in-place safe (computes C2 before overwriting C1).
//    Grid:  (count, 1, 1)  — one workgroup per signature pair k in 0..count
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void signature_chen_combine_f32(
    const float* A1,
    const float* A2,
    const float* B1,
    const float* B2,
    float* C1,
    float* C2,
    int count,
    int D
) {
    const int k = static_cast<int>(blockIdx.x);
    if (count <= 0 || D <= 0 || k >= count) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t d_u64 = static_cast<uint64_t>(D);
    const uint64_t dd = d_u64 * d_u64;
    const uint64_t off1 = static_cast<uint64_t>(k) * d_u64;
    const uint64_t off2 = static_cast<uint64_t>(k) * dd;

    for (uint64_t ij = static_cast<uint64_t>(tid); ij < dd; ij += static_cast<uint64_t>(tpg)) {
        const uint64_t i = ij / d_u64;
        const uint64_t j = ij - i * d_u64;
        const float a1_i = A1[off1 + i];
        const float b1_j = B1[off1 + j];
        C2[off2 + ij] = fmaf(a1_i, b1_j, A2[off2 + ij] + B2[off2 + ij]);
    }
    __syncthreads();

    for (uint64_t i = static_cast<uint64_t>(tid); i < d_u64; i += static_cast<uint64_t>(tpg)) {
        C1[off1 + i] = A1[off1 + i] + B1[off1 + i];
    }
}

// ============================================================================
// 5. Fused Low-Rank Port-Hamiltonian Midpoint RK2 Step
//    dx/dt = (U_J V_J^T - V_J U_J^T - L_R L_R^T) (h_diag * x) + B_port * u_ctrl
//    - Fast shared-memory RK2 midpoint path for D <= 1024 (in-place safe).
//    - Arbitrary-D global fallback for D > 1024.
//    Grid:  (B, 1, 1)  — one workgroup per batch element b in 0..B
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void port_hamiltonian_step_f32(
    const float* X,
    const float* U_j,
    const float* V_j,
    const float* L_r,
    const float* h_diag,
    const float* B_port,
    const float* u_ctrl,
    float* X_out,
    int B,
    int D,
    int r_skew,
    int r_diss,
    int port_dim,
    float dt
) {
    const int b = static_cast<int>(blockIdx.x);
    if (B <= 0 || D <= 0 || b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t x_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(D);
    const uint64_t u_off =
        static_cast<uint64_t>(b) * static_cast<uint64_t>((port_dim > 0) ? port_dim : 0);

    const bool has_skew = (r_skew > 0) && (U_j != nullptr) && (V_j != nullptr);
    const bool has_diss = (r_diss > 0) && (L_r != nullptr);
    const bool has_port = (port_dim > 0) && (B_port != nullptr) && (u_ctrl != nullptr);

    __shared__ float partial[32];
    __shared__ float sh_a[64];
    __shared__ float sh_b[64];
    __shared__ float sh_c[64];
    __shared__ float sh_x[1024];
    __shared__ float sh_state[1024];
    __shared__ float sh_k[1024];

    if (D <= 1024) {
        for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
            const float xi = X[x_off + static_cast<uint64_t>(i)];
            sh_x[i] = xi;
            sh_state[i] = xi;
        }
        __syncthreads();

        for (int stage = 0; stage < 2; ++stage) {
            const float step_dt = (stage == 0) ? (0.5f * dt) : dt;

            for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                float acc = 0.0f;
                if (has_port) {
                    const uint64_t b_row =
                        static_cast<uint64_t>(i) * static_cast<uint64_t>(port_dim);
                    for (int p = 0; p < port_dim; ++p) {
                        acc = fmaf(
                            B_port[b_row + static_cast<uint64_t>(p)],
                            u_ctrl[u_off + static_cast<uint64_t>(p)],
                            acc
                        );
                    }
                }
                sh_k[i] = acc;
            }
            __syncthreads();

            if (has_skew) {
                for (int r0 = 0; r0 < r_skew; r0 += 64) {
                    const int rem = r_skew - r0;
                    const int r_tile = (rem < 64) ? rem : 64;
                    for (int rl = 0; rl < r_tile; ++rl) {
                        const int r = r0 + rl;
                        float la = 0.0f;
                        float lb = 0.0f;
                        for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                            const float g = h_diag[i] * sh_state[i];
                            const uint64_t idx =
                                static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                                + static_cast<uint64_t>(r);
                            la = fmaf(V_j[idx], g, la);
                            lb = fmaf(U_j[idx], g, lb);
                        }
                        const float a_r = block_reduce_sum(la, partial);
                        const float b_r = block_reduce_sum(lb, partial);
                        if (tid == 0u) {
                            sh_a[rl] = a_r;
                            sh_b[rl] = b_r;
                        }
                    }
                    __syncthreads();

                    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                        float acc = sh_k[i];
                        const uint64_t row =
                            static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                            + static_cast<uint64_t>(r0);
                        for (int rl = 0; rl < r_tile; ++rl) {
                            acc = fmaf(U_j[row + static_cast<uint64_t>(rl)], sh_a[rl], acc);
                            acc = fmaf(-V_j[row + static_cast<uint64_t>(rl)], sh_b[rl], acc);
                        }
                        sh_k[i] = acc;
                    }
                    __syncthreads();
                }
            }

            if (has_diss) {
                for (int r0 = 0; r0 < r_diss; r0 += 64) {
                    const int rem = r_diss - r0;
                    const int r_tile = (rem < 64) ? rem : 64;
                    for (int rl = 0; rl < r_tile; ++rl) {
                        const int r = r0 + rl;
                        float lc = 0.0f;
                        for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                            const float g = h_diag[i] * sh_state[i];
                            const uint64_t idx =
                                static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                                + static_cast<uint64_t>(r);
                            lc = fmaf(L_r[idx], g, lc);
                        }
                        const float c_r = block_reduce_sum(lc, partial);
                        if (tid == 0u) {
                            sh_c[rl] = c_r;
                        }
                    }
                    __syncthreads();

                    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                        float acc = sh_k[i];
                        const uint64_t row =
                            static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                            + static_cast<uint64_t>(r0);
                        for (int rl = 0; rl < r_tile; ++rl) {
                            acc = fmaf(-L_r[row + static_cast<uint64_t>(rl)], sh_c[rl], acc);
                        }
                        sh_k[i] = acc;
                    }
                    __syncthreads();
                }
            }

            if (stage == 0) {
                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    sh_state[i] = fmaf(step_dt, sh_k[i], sh_x[i]);
                }
                __syncthreads();
            } else {
                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    X_out[x_off + static_cast<uint64_t>(i)] = fmaf(step_dt, sh_k[i], sh_x[i]);
                }
            }
        }
        return;
    }

    // Arbitrary-D fallback (Euler step when D > 1024; requires X_out != X when ranks > 64).
    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
        float acc = 0.0f;
        if (has_port) {
            const uint64_t b_row = static_cast<uint64_t>(i) * static_cast<uint64_t>(port_dim);
            for (int p = 0; p < port_dim; ++p) {
                acc = fmaf(
                    B_port[b_row + static_cast<uint64_t>(p)],
                    u_ctrl[u_off + static_cast<uint64_t>(p)],
                    acc
                );
            }
        }
        X_out[x_off + static_cast<uint64_t>(i)] =
            fmaf(dt, acc, X[x_off + static_cast<uint64_t>(i)]);
    }
    __syncthreads();

    if (has_skew) {
        for (int r0 = 0; r0 < r_skew; r0 += 64) {
            const int rem = r_skew - r0;
            const int r_tile = (rem < 64) ? rem : 64;
            for (int rl = 0; rl < r_tile; ++rl) {
                const int r = r0 + rl;
                float la = 0.0f;
                float lb = 0.0f;
                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    const float g = h_diag[i] * X[x_off + static_cast<uint64_t>(i)];
                    const uint64_t idx =
                        static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                        + static_cast<uint64_t>(r);
                    la = fmaf(V_j[idx], g, la);
                    lb = fmaf(U_j[idx], g, lb);
                }
                const float a_r = block_reduce_sum(la, partial);
                const float b_r = block_reduce_sum(lb, partial);
                if (tid == 0u) {
                    sh_a[rl] = a_r;
                    sh_b[rl] = b_r;
                }
            }
            __syncthreads();

            for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                float delta = 0.0f;
                const uint64_t row =
                    static_cast<uint64_t>(i) * static_cast<uint64_t>(r_skew)
                    + static_cast<uint64_t>(r0);
                for (int rl = 0; rl < r_tile; ++rl) {
                    delta = fmaf(U_j[row + static_cast<uint64_t>(rl)], sh_a[rl], delta);
                    delta = fmaf(-V_j[row + static_cast<uint64_t>(rl)], sh_b[rl], delta);
                }
                X_out[x_off + static_cast<uint64_t>(i)] =
                    fmaf(dt, delta, X_out[x_off + static_cast<uint64_t>(i)]);
            }
            __syncthreads();
        }
    }

    if (has_diss) {
        for (int r0 = 0; r0 < r_diss; r0 += 64) {
            const int rem = r_diss - r0;
            const int r_tile = (rem < 64) ? rem : 64;
            for (int rl = 0; rl < r_tile; ++rl) {
                const int r = r0 + rl;
                float lc = 0.0f;
                for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                    const float g = h_diag[i] * X[x_off + static_cast<uint64_t>(i)];
                    const uint64_t idx =
                        static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                        + static_cast<uint64_t>(r);
                    lc = fmaf(L_r[idx], g, lc);
                }
                const float c_r = block_reduce_sum(lc, partial);
                if (tid == 0u) {
                    sh_c[rl] = c_r;
                }
            }
            __syncthreads();

            for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
                float delta = 0.0f;
                const uint64_t row =
                    static_cast<uint64_t>(i) * static_cast<uint64_t>(r_diss)
                    + static_cast<uint64_t>(r0);
                for (int rl = 0; rl < r_tile; ++rl) {
                    delta = fmaf(-L_r[row + static_cast<uint64_t>(rl)], sh_c[rl], delta);
                }
                X_out[x_off + static_cast<uint64_t>(i)] =
                    fmaf(dt, delta, X_out[x_off + static_cast<uint64_t>(i)]);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 6. Batched Potter Square-Root Cholesky Scalar-Observation Kalman Update
//    - S:     [B, D, D] square-root covariance factor (P = S * S^T), updated in-place
//    - mean:  [B, D]    state mean vector, updated in-place
//    - h_row: [D]       scalar observation row vector (y_obs = h^T x + noise)
//    - Potter equations (exact PSD preservation for all r_var >= 0):
//        f     = S^T * h_row
//        alpha = f^T f + r_var,    a = 1 / alpha
//        gamma = 1 / (1 + sqrt(r_var * a))
//        k_vec = S * f
//        mean <- mean + a * (y_obs - h_row^T mean) * k_vec
//        S    <- S - (a * gamma) * k_vec * f^T
//    - Supports any state dimension 1 <= D <= 2048.
//    Grid:  (B, 1, 1)  — one workgroup per batch item b in 0..B
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void kalman_rank1_update_f32(
    float* S,
    float* mean,
    const float* h_row,
    float y_obs,
    float r_var,
    int B,
    int D
) {
    const int b = static_cast<int>(blockIdx.x);
    if (B <= 0 || D <= 0 || D > 2048 || b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t d_u64 = static_cast<uint64_t>(D);
    const uint64_t dd = d_u64 * d_u64;
    float* S_b = S + static_cast<uint64_t>(b) * dd;
    float* mu_b = mean + static_cast<uint64_t>(b) * d_u64;

    __shared__ float partial[32];
    __shared__ float sh_f[2048];
    __shared__ float sh_k[2048];

    // 1. f = S^T * h_row, ff = ||f||^2, hmu = h_row^T * mean
    float local_ff = 0.0f;
    float local_hmu = 0.0f;
    for (int j = static_cast<int>(tid); j < D; j += static_cast<int>(tpg)) {
        float fj = 0.0f;
        for (int i = 0; i < D; ++i) {
            fj = fmaf(S_b[static_cast<uint64_t>(i) * d_u64 + static_cast<uint64_t>(j)], h_row[i], fj);
        }
        sh_f[j] = fj;
        local_ff = fmaf(fj, fj, local_ff);
        local_hmu = fmaf(h_row[j], mu_b[j], local_hmu);
    }
    const float ff = block_reduce_sum(local_ff, partial);
    const float hmu = block_reduce_sum(local_hmu, partial);

    const float r_safe = fmaxf(r_var, 0.0f);
    const float alpha_innov = fmaxf(ff + r_safe, 1e-12f);
    const float a = 1.0f / alpha_innov;
    const float gamma = 1.0f / (1.0f + sqrtf(r_safe * a));
    const float mean_scale = a * (y_obs - hmu);
    const float s_scale = a * gamma;

    // 2. k_vec = S * f and in-place mean update
    for (int i = static_cast<int>(tid); i < D; i += static_cast<int>(tpg)) {
        float ki = 0.0f;
        const uint64_t row = static_cast<uint64_t>(i) * d_u64;
        for (int j = 0; j < D; ++j) {
            ki = fmaf(S_b[row + static_cast<uint64_t>(j)], sh_f[j], ki);
        }
        sh_k[i] = ki;
        mu_b[i] = fmaf(mean_scale, ki, mu_b[i]);
    }
    __syncthreads();

    // 3. In-place rank-1 Potter update S <- S - (a * gamma) * k_vec * f^T
    for (uint64_t ij = static_cast<uint64_t>(tid); ij < dd; ij += static_cast<uint64_t>(tpg)) {
        const uint64_t i = ij / d_u64;
        const uint64_t j = ij - i * d_u64;
        S_b[ij] = fmaf(-s_scale * sh_k[i], sh_f[j], S_b[ij]);
    }
}
