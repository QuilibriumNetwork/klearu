// ============================================================================
// Klearu Systems W–AF Exotic Math AMD HIP / ROCm Kernels (`waf_kernels.hip`)
//   - True dual-wavefront support:
//       * AMD CDNA (Wave64: MI100 / MI210 / MI250X / MI300X / MI325X)
//       * AMD RDNA (Wave32: RX 6000 / 7000 / 9000)
//   - 6 `extern "C" __global__ __launch_bounds__(256)` kernels with exact
//     1-to-1 C ABI, symbol names, parameter order, and math parity with
//     `cuda/waf_kernels.cu`:
//       1. birkhoff_sinkhorn_log_f32      (Log-domain Birkhoff Sinkhorn-Knopp doubly stochastic projection)
//       2. hodge_laplacian_1form_2d_f32   (Discrete Exterior Calculus 2D 1-form Hodge Laplacian d0*d0^T + d1^T*d1)
//       3. rpcholesky_residual_update_f32 (Randomly Pivoted Cholesky Schur column & diagonal residual update)
//       4. fractional_soe_step_f32        (Sum-of-Exponentials Caputo fractional SSM pole recurrence + readout)
//       5. bregman_mirror_geodesic_f32    (Dual-flat Bregman mirror geodesic across 5 Legendre generators)
//       6. mmd_imq_grad_flow_f32          (Tiled heavy-tailed Inverse-Multiquadric MMD particle gradient flow)
//   - Zero external SDK includes under HIPRTC (`__HIPCC_RTC__`).
// ============================================================================

#if !defined(KLEARU_EXOTIC_INLINE_COMMON) && !defined(KLEARU_EXOTIC_HIP_COMMON_HPP)
#include "exotic_common.hpp"
#endif

__device__ __forceinline__ float waf_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

__device__ __forceinline__ float waf_sigmoidf(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    } else {
        const float e = expf(x);
        return e / (1.0f + e);
    }
}

__device__ __forceinline__ float waf_signed_powf(float x, float exponent) {
    const float ax = fabsf(x);
    if (ax == 0.0f) {
        return 0.0f;
    }
    const float mag = powf(ax, exponent);
    return (x < 0.0f) ? -mag : mag;
}

__device__ __forceinline__ int waf_wrap_mod(int idx, int n) {
    int r = idx % n;
    return (r < 0) ? (r + n) : r;
}

__device__ __forceinline__ float waf_load_grid_edge(
    const float* plane,
    int H,
    int W,
    int y,
    int x,
    int periodic
) {
    if (periodic != 0) {
        const int wy = waf_wrap_mod(y, H);
        const int wx = waf_wrap_mod(x, W);
        return plane[static_cast<uint64_t>(wy) * static_cast<uint64_t>(W) + static_cast<uint64_t>(wx)];
    }
    if (y < 0 || y >= H || x < 0 || x >= W) {
        return 0.0f;
    }
    return plane[static_cast<uint64_t>(y) * static_cast<uint64_t>(W) + static_cast<uint64_t>(x)];
}

// Discrete codifferential delta_1 = d_0^T at vertex (y, x):
//   (delta_1 e)(y, x) = (h(y, x-1) - h(y, x)) + (v(y-1, x) - v(y, x))
__device__ __forceinline__ float waf_hodge_div(
    const float* h_plane,
    const float* v_plane,
    int H,
    int W,
    int y,
    int x,
    int periodic
) {
    const float h_l = waf_load_grid_edge(h_plane, H, W, y, x - 1, periodic);
    const float h_r = waf_load_grid_edge(h_plane, H, W, y, x, periodic);
    const float v_u = waf_load_grid_edge(v_plane, H, W, y - 1, x, periodic);
    const float v_d = waf_load_grid_edge(v_plane, H, W, y, x, periodic);
    return (h_l - h_r) + (v_u - v_d);
}

// Discrete exterior curl d_1 on plaquette (y, x):
//   (d_1 e)(y, x) = h(y, x) + v(y, x+1) - h(y+1, x) - v(y, x)
__device__ __forceinline__ float waf_hodge_curl(
    const float* h_plane,
    const float* v_plane,
    int H,
    int W,
    int y,
    int x,
    int periodic
) {
    const float h_top = waf_load_grid_edge(h_plane, H, W, y, x, periodic);
    const float v_rhs = waf_load_grid_edge(v_plane, H, W, y, x + 1, periodic);
    const float h_bot = waf_load_grid_edge(h_plane, H, W, y + 1, x, periodic);
    const float v_lhs = waf_load_grid_edge(v_plane, H, W, y, x, periodic);
    return h_top + v_rhs - h_bot - v_lhs;
}

// ============================================================================
// 1. Log-Domain Birkhoff Sinkhorn-Knopp Doubly Stochastic Projection
//    - S:     [B, N, N] raw score / log-kernel matrices
//    - P:     [B, N, N] output doubly stochastic matrices on Birkhoff polytope
//    - log_u: [B, N]    output row dual log-potentials
//    - log_v: [B, N]    output column dual log-potentials
//    - Overflow-free log-domain alternating projections:
//        u_i <- -logsumexp_j(S_{ij} / tau + v_j)
//        v_j <- -logsumexp_i(S_{ij} / tau + u_i)
//        P_{ij} = exp(S_{ij} / tau + u_i + v_j)
//    - Uses fast LDS dual cache for N <= 1024 with seamless global memory
//      fallback for arbitrary N > 1024; Wave32 (RDNA) & Wave64 (CDNA) safe.
//    Grid:  (B, 1, 1)  — one workgroup per batch matrix b in 0..B
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void birkhoff_sinkhorn_log_f32(
    const float* S,
    float* P,
    float* log_u,
    float* log_v,
    int B,
    int N,
    float tau,
    int max_iters
) {
    const int b = static_cast<int>(blockIdx.x);
    if (B <= 0 || N <= 0 || b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t n_u64 = static_cast<uint64_t>(N);
    const uint64_t nn = n_u64 * n_u64;

    const float* S_b = S + static_cast<uint64_t>(b) * nn;
    float* P_b = P + static_cast<uint64_t>(b) * nn;
    float* lu_g = log_u + static_cast<uint64_t>(b) * n_u64;
    float* lv_g = log_v + static_cast<uint64_t>(b) * n_u64;

    const float inv_tau = 1.0f / fmaxf(tau, 1e-6f);
    const int iters = (max_iters > 0) ? max_iters : 0;

    __shared__ float sh_u[1024];
    __shared__ float sh_v[1024];

    const bool use_shared = (N <= 1024);
    float* u_buf = use_shared ? sh_u : lu_g;
    float* v_buf = use_shared ? sh_v : lv_g;

    for (int i = static_cast<int>(tid); i < N; i += static_cast<int>(tpg)) {
        u_buf[i] = 0.0f;
        v_buf[i] = 0.0f;
    }
    __syncthreads();

    for (int it = 0; it < iters; ++it) {
        // Row log-sum-exp projection: u_i = -logsumexp_j(S[i, j] / tau + v_j)
        for (int i = static_cast<int>(tid); i < N; i += static_cast<int>(tpg)) {
            const float* row = S_b + static_cast<uint64_t>(i) * n_u64;
            float row_max = klearu_neg_inf();
            for (int j = 0; j < N; ++j) {
                const float val = fmaf(row[j], inv_tau, v_buf[j]);
                row_max = fmaxf(row_max, val);
            }
            float sum_exp = 0.0f;
            for (int j = 0; j < N; ++j) {
                const float val = fmaf(row[j], inv_tau, v_buf[j]);
                sum_exp += expf(val - row_max);
            }
            u_buf[i] = -(row_max + logf(fmaxf(sum_exp, 1e-30f)));
        }
        __syncthreads();

        // Column log-sum-exp projection: v_j = -logsumexp_i(S[i, j] / tau + u_i)
        for (int j = static_cast<int>(tid); j < N; j += static_cast<int>(tpg)) {
            float col_max = klearu_neg_inf();
            for (int i = 0; i < N; ++i) {
                const float val = fmaf(
                    S_b[static_cast<uint64_t>(i) * n_u64 + static_cast<uint64_t>(j)],
                    inv_tau,
                    u_buf[i]
                );
                col_max = fmaxf(col_max, val);
            }
            float sum_exp = 0.0f;
            for (int i = 0; i < N; ++i) {
                const float val = fmaf(
                    S_b[static_cast<uint64_t>(i) * n_u64 + static_cast<uint64_t>(j)],
                    inv_tau,
                    u_buf[i]
                );
                sum_exp += expf(val - col_max);
            }
            v_buf[j] = -(col_max + logf(fmaxf(sum_exp, 1e-30f)));
        }
        __syncthreads();
    }

    if (use_shared) {
        for (int i = static_cast<int>(tid); i < N; i += static_cast<int>(tpg)) {
            lu_g[i] = u_buf[i];
            lv_g[i] = v_buf[i];
        }
    }

    for (uint64_t ij = static_cast<uint64_t>(tid); ij < nn; ij += static_cast<uint64_t>(tpg)) {
        const uint64_t i = ij / n_u64;
        const uint64_t j = ij - i * n_u64;
        const float log_p = fmaf(S_b[ij], inv_tau, u_buf[i] + v_buf[j]);
        P_b[ij] = expf(fminf(log_p, 80.0f));
    }
}

// ============================================================================
// 2. Discrete Exterior Calculus 2D 1-Form Hodge Laplacian
//    - in_h, out_h: [C, H, W] horizontal 1-form edge cochains (y, x) -> (y, x+1)
//    - in_v, out_v: [C, H, W] vertical   1-form edge cochains (y, x) -> (y+1, x)
//    - Exact symmetric PSD Hodge operator: Delta_1 = d_0 * delta_1 + delta_2 * d_1
//        out_h(y, x) = (div(y, x+1) - div(y, x)) + (curl(y, x) - curl(y-1, x))
//        out_v(y, x) = (div(y+1, x) - div(y, x)) + (curl(y, x-1) - curl(y, x))
//    - Supports both periodic 2-torus (periodic != 0) and zero-padded bounded
//      2D cell complex (periodic == 0).
//    Grid:  (((C * H * W) + 255) / 256, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void hodge_laplacian_1form_2d_f32(
    const float* in_h,
    const float* in_v,
    float* out_h,
    float* out_v,
    int C,
    int H,
    int W,
    int periodic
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

    const float* h_plane = in_h + c * hw;
    const float* v_plane = in_v + c * hw;

    const float div_c = waf_hodge_div(h_plane, v_plane, H, W, y, x, periodic);
    const float div_r = waf_hodge_div(h_plane, v_plane, H, W, y, x + 1, periodic);
    const float div_d = waf_hodge_div(h_plane, v_plane, H, W, y + 1, x, periodic);

    const float curl_c = waf_hodge_curl(h_plane, v_plane, H, W, y, x, periodic);
    const float curl_u = waf_hodge_curl(h_plane, v_plane, H, W, y - 1, x, periodic);
    const float curl_l = waf_hodge_curl(h_plane, v_plane, H, W, y, x - 1, periodic);

    out_h[idx] = (div_r - div_c) + (curl_c - curl_u);
    out_v[idx] = (div_d - div_c) + (curl_l - curl_c);
}

// ============================================================================
// 3. Randomly Pivoted Cholesky (RPCholesky) Schur Column & Diagonal Residual Update
//    - col_a:          [N]         pivot column A[:, pivot] of PSD kernel matrix
//    - F:              [r_curr, N] existing Cholesky columns (column k at F + k*N, coalesced)
//    - F_new_col:      [N]         output new column f_{r_curr}
//    - diag_res:       [N]         in-place updated Schur complement diagonal (>= 0)
//    - Formula:
//        g_i          = col_a[i] - sum_{k=0}^{r_curr-1} F[k, i] * F[k, pivot]
//        F_new_col[i] = g_i * inv_sqrt_pivot
//        diag_res[i]  = max(diag_res[i] - F_new_col[i]^2, 0.0f)
//    Grid:  ((N + 255) / 256, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void rpcholesky_residual_update_f32(
    const float* col_a,
    const float* F,
    float* F_new_col,
    float* diag_res,
    int N,
    int r_curr,
    int pivot,
    float inv_sqrt_pivot
) {
    if (N <= 0 || pivot < 0 || pivot >= N) return;

    const int i = static_cast<int>(
        static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
        + static_cast<uint64_t>(threadIdx.x)
    );
    if (i >= N) return;

    const uint64_t n_u64 = static_cast<uint64_t>(N);
    float g = col_a[i];
    for (int k = 0; k < r_curr; ++k) {
        const uint64_t col_off = static_cast<uint64_t>(k) * n_u64;
        g = fmaf(
            -F[col_off + static_cast<uint64_t>(i)],
            F[col_off + static_cast<uint64_t>(pivot)],
            g
        );
    }

    const float f_val = g * inv_sqrt_pivot;
    F_new_col[i] = f_val;
    const float next_d = fmaf(-f_val, f_val, diag_res[i]);
    diag_res[i] = (i == pivot) ? 0.0f : fmaxf(next_d, 0.0f);
}

// ============================================================================
// 4. Fractional Caputo Sum-of-Exponentials (SOE) SSM Pole Step & History Readout
//    - H_poles:     [B, D, M] in-place auxiliary exponential history poles
//    - x_drive:     [B, D]    driving input at current timestep
//    - exp_s_dt:    [M]       per-pole exponential decay factors exp(-s_m * dt)
//    - weights:     [M]       SOE quadrature weights w_m
//    - history_out: [B, D]    fractional memory readout sum_{m=0}^{M-1} w_m * H_{b,d,m}
//    - Recurrence:
//        H[b, d, m]       <- exp_s_dt[m] * H[b, d, m] + x_drive[b, d]
//        history_out[b,d]  = sum_{m=0}^{M-1} weights[m] * H[b, d, m]
//    Grid:  (((B * D) + 255) / 256, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void fractional_soe_step_f32(
    float* H_poles,
    const float* x_drive,
    const float* exp_s_dt,
    const float* weights,
    float* history_out,
    int B,
    int D,
    int M
) {
    if (B <= 0 || D <= 0 || M <= 0) return;

    __shared__ float sh_decay[256];
    __shared__ float sh_weights[256];

    const bool cache_poles = (M <= 256);
    if (cache_poles) {
        for (int m = static_cast<int>(threadIdx.x); m < M; m += static_cast<int>(blockDim.x)) {
            sh_decay[m] = exp_s_dt[m];
            sh_weights[m] = weights[m];
        }
        __syncthreads();
    }

    const uint64_t total_bd = static_cast<uint64_t>(B) * static_cast<uint64_t>(D);
    const uint64_t bd =
        static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x)
        + static_cast<uint64_t>(threadIdx.x);
    if (bd >= total_bd) return;

    const float x_val = x_drive[bd];
    float* h_row = H_poles + bd * static_cast<uint64_t>(M);
    float acc = 0.0f;

    if (cache_poles) {
        for (int m = 0; m < M; ++m) {
            const float h_next = fmaf(sh_decay[m], h_row[m], x_val);
            h_row[m] = h_next;
            acc = fmaf(sh_weights[m], h_next, acc);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            const float h_next = fmaf(exp_s_dt[m], h_row[m], x_val);
            h_row[m] = h_next;
            acc = fmaf(weights[m], h_next, acc);
        }
    }

    history_out[bd] = acc;
}

// ============================================================================
// 5. Dual-Flat Bregman Mirror Geodesic Interpolation
//    - x0, x1, xt: [B, D] primal endpoints and geodesic point at time t in [0, 1]
//    - Formula: xt = grad phi^*((1 - t) * grad phi(x0) + t * grad phi(x1))
//    - Generator selector `gen_kind` (aligned 1-to-1 with `klearu_accel::bregman::BregmanGenerator`):
//        0: SquaredEuclidean            phi(x) = 0.5 * ||x||^2
//        1: NegEntropy (Simplex KL)     phi(x) = sum_i x_i ln x_i  -> softmax((1-t) ln x0 + t ln x1)
//        2: BurgLogBarrier (Itakura-S.) phi(x) = -sum_i ln x_i     -> weighted harmonic mean
//        3: PowerNorm (Signed L_p)      phi(x) = ||x||_p^p / p     (p = max(p_or_eps, 1.01))
//        4: Fermi-Dirac / Logistic      phi(x) = sum_i [x_i ln x_i + (1-x_i)ln(1-x_i)] on (0, 1)
//    - Uses dual-wavefront `block_reduce_max` / `block_reduce_sum` (Wave32 & Wave64 safe).
//    Grid:  (B, 1, 1)  — one workgroup per batch row b in 0..B
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void bregman_mirror_geodesic_f32(
    const float* x0,
    const float* x1,
    float* xt,
    int B,
    int D,
    float t,
    int gen_kind,
    float p_or_eps
) {
    const int b = static_cast<int>(blockIdx.x);
    if (B <= 0 || D <= 0 || b >= B) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t row_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(D);
    const float* r0 = x0 + row_off;
    const float* r1 = x1 + row_off;
    float* rout = xt + row_off;
    const float omt = 1.0f - t;

    if (gen_kind == 1) {
        // Negative entropy / KL on the probability simplex:
        //   eta_d = (1 - t) * ln(max(x0_d, eps)) + t * ln(max(x1_d, eps))
        //   xt_d  = softmax(eta)_d
        __shared__ float partial[32];
        const float eps = fmaxf(p_or_eps, 1e-7f);

        float local_max = klearu_neg_inf();
        for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
            const float eta0 = logf(fmaxf(r0[d], eps));
            const float eta1 = logf(fmaxf(r1[d], eps));
            const float eta_t = fmaf(t, eta1, omt * eta0);
            rout[d] = eta_t;
            local_max = fmaxf(local_max, eta_t);
        }
        const float row_max = block_reduce_max(local_max, partial);

        float local_sum = 0.0f;
        for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
            const float w = expf(rout[d] - row_max);
            rout[d] = w;
            local_sum += w;
        }
        const float row_sum = block_reduce_sum(local_sum, partial);
        const float inv_sum = 1.0f / fmaxf(row_sum, 1e-30f);

        for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
            rout[d] *= inv_sum;
        }
        return;
    }

    for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
        const float a = r0[d];
        const float bv = r1[d];
        float out = 0.0f;

        if (gen_kind == 0) {
            // SquaredEuclidean linear geodesic.
            out = fmaf(t, bv, omt * a);
        } else if (gen_kind == 2) {
            // BurgLogBarrier / Itakura-Saito (weighted harmonic mean).
            const float eps = fmaxf(p_or_eps, 1e-7f);
            const float eta0 = -1.0f / fmaxf(a, eps);
            const float eta1 = -1.0f / fmaxf(bv, eps);
            const float eta_t = fmaf(t, eta1, omt * eta0);
            out = -1.0f / fminf(eta_t, -1e-12f);
        } else if (gen_kind == 3) {
            // PowerNorm (signed L_p): grad phi(x) = sign(x) * |x|^(p - 1).
            const float p = fmaxf(p_or_eps, 1.01f);
            const float pm1 = p - 1.0f;
            const float inv_pm1 = 1.0f / pm1;
            const float eta0 = waf_signed_powf(a, pm1);
            const float eta1 = waf_signed_powf(bv, pm1);
            const float eta_t = fmaf(t, eta1, omt * eta0);
            out = waf_signed_powf(eta_t, inv_pm1);
        } else {
            // Fermi-Dirac / Logistic entropy on (0, 1).
            const float eps = klearu_clamp_f32(p_or_eps, 1e-7f, 0.25f);
            const float ca = klearu_clamp_f32(a, eps, 1.0f - eps);
            const float cb = klearu_clamp_f32(bv, eps, 1.0f - eps);
            const float eta0 = logf(ca / (1.0f - ca));
            const float eta1 = logf(cb / (1.0f - cb));
            const float eta_t = fmaf(t, eta1, omt * eta0);
            out = waf_sigmoidf(eta_t);
        }

        rout[d] = out;
    }
}

// ============================================================================
// 6. Inverse-Multiquadric (IMQ) MMD Particle Gradient Flow
//    - X:      [N_x, D] source particles
//    - Y:      [N_y, D] target distribution particles
//    - grad_X: [N_x, D] particle gradient flow field:
//        k(u, v)    = (1 + ||u - v||^2 / c^2)^(-1/2),    c^2 = max(scale_sq, 1e-6)
//        grad_1 k   = -(1 / c^2) * (1 + ||u - v||^2 / c^2)^(-3/2) * (u - v)
//        grad_X[i]  = (1 / N_x) * sum_j grad_1 k(x_i, x_j)
//                   - (1 / N_y) * sum_j grad_1 k(x_i, y_j)
//      so descent step `x_i <- x_i - eta * grad_X[i]` attracts X toward Y
//      while repelling overlapping source particles with heavy IMQ tails.
//    Grid:  (N_x, 1, 1)  — one workgroup per source particle i in 0..N_x
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void mmd_imq_grad_flow_f32(
    const float* X,
    const float* Y,
    float* grad_X,
    int N_x,
    int N_y,
    int D,
    float scale_sq
) {
    const int xi = static_cast<int>(blockIdx.x);
    if (N_x <= 0 || N_y <= 0 || D <= 0 || xi >= N_x) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const uint64_t d_u64 = static_cast<uint64_t>(D);

    const float* x_row = X + static_cast<uint64_t>(xi) * d_u64;
    float* g_row = grad_X + static_cast<uint64_t>(xi) * d_u64;

    __shared__ float sh_xi[1024];
    __shared__ float sh_w[256];

    const bool cache_x = (D <= 1024);
    if (cache_x) {
        for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
            sh_xi[d] = x_row[d];
        }
    }
    for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
        g_row[d] = 0.0f;
    }
    __syncthreads();

    const float inv_c2 = 1.0f / fmaxf(scale_sq, 1e-6f);
    const float rep_scale = -inv_c2 / static_cast<float>(N_x);
    const float att_scale = inv_c2 / static_cast<float>(N_y);
    const int tile_cap = (tpg < 256u) ? static_cast<int>(tpg) : 256;

    // Pass 1: Repulsive self-interaction within X -> adds -(1 / (N_x * c^2)) * r^-3 * (x_i - x_j)
    for (int j0 = 0; j0 < N_x; j0 += tile_cap) {
        const int rem = N_x - j0;
        const int tile_n = (rem < tile_cap) ? rem : tile_cap;

        if (static_cast<int>(tid) < tile_n) {
            const float* xj_row = X + static_cast<uint64_t>(j0 + static_cast<int>(tid)) * d_u64;
            float dist_sq = 0.0f;
            if (cache_x) {
                for (int d = 0; d < D; ++d) {
                    const float diff = sh_xi[d] - xj_row[d];
                    dist_sq = fmaf(diff, diff, dist_sq);
                }
            } else {
                for (int d = 0; d < D; ++d) {
                    const float diff = x_row[d] - xj_row[d];
                    dist_sq = fmaf(diff, diff, dist_sq);
                }
            }
            const float inv_r = waf_rsqrtf(fmaf(dist_sq, inv_c2, 1.0f));
            sh_w[tid] = rep_scale * inv_r * inv_r * inv_r;
        }
        __syncthreads();

        for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
            const float xi_d = cache_x ? sh_xi[d] : x_row[d];
            float acc = g_row[d];
            for (int l = 0; l < tile_n; ++l) {
                const float xj_d =
                    X[static_cast<uint64_t>(j0 + l) * d_u64 + static_cast<uint64_t>(d)];
                acc = fmaf(sh_w[l], xi_d - xj_d, acc);
            }
            g_row[d] = acc;
        }
        __syncthreads();
    }

    // Pass 2: Attractive cross-interaction with target Y -> adds +(1 / (N_y * c^2)) * r^-3 * (x_i - y_j)
    for (int j0 = 0; j0 < N_y; j0 += tile_cap) {
        const int rem = N_y - j0;
        const int tile_n = (rem < tile_cap) ? rem : tile_cap;

        if (static_cast<int>(tid) < tile_n) {
            const float* yj_row = Y + static_cast<uint64_t>(j0 + static_cast<int>(tid)) * d_u64;
            float dist_sq = 0.0f;
            if (cache_x) {
                for (int d = 0; d < D; ++d) {
                    const float diff = sh_xi[d] - yj_row[d];
                    dist_sq = fmaf(diff, diff, dist_sq);
                }
            } else {
                for (int d = 0; d < D; ++d) {
                    const float diff = x_row[d] - yj_row[d];
                    dist_sq = fmaf(diff, diff, dist_sq);
                }
            }
            const float inv_r = waf_rsqrtf(fmaf(dist_sq, inv_c2, 1.0f));
            sh_w[tid] = att_scale * inv_r * inv_r * inv_r;
        }
        __syncthreads();

        for (int d = static_cast<int>(tid); d < D; d += static_cast<int>(tpg)) {
            const float xi_d = cache_x ? sh_xi[d] : x_row[d];
            float acc = g_row[d];
            for (int l = 0; l < tile_n; ++l) {
                const float yj_d =
                    Y[static_cast<uint64_t>(j0 + l) * d_u64 + static_cast<uint64_t>(d)];
                acc = fmaf(sh_w[l], xi_d - yj_d, acc);
            }
            g_row[d] = acc;
        }
        __syncthreads();
    }
}
