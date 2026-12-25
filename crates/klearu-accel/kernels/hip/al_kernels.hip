// ============================================================================
// Klearu Systems A–L Exotic Math AMD HIP / ROCm Kernels (`al_kernels.hip`)
//   - True dual-wavefront support:
//       * AMD CDNA (Wave64: MI100 / MI210 / MI250X / MI300X / MI325X)
//       * AMD RDNA (Wave32: RX 6000 / 7000 / 9000)
//   - 6 `extern "C" __global__ __launch_bounds__(256)` kernels with exact
//     1-to-1 C ABI, symbol names, parameter order, flags, and bit-for-bit math
//     parity with `cuda/al_kernels.cu` and Metal (`metal_backend.rs`):
//       1. sigreg_epps_pulley_f32       (Epps-Pulley ECF loss & projection grad)
//       2. log_sinkhorn_row_f32         (Stabilized log-domain Sinkhorn-Knopp step)
//       3. pga_sandwich_f32             (Exact 16-component Cl(3,0,1) M x ~M)
//       4. schur_ssm_scan_f32           (Banded non-normal Real-Schur 2x2 SSM scan)
//       5. zolotarev_axpy_combine_f32   (Fused Zolotarev partial-fraction combine)
//       6. aaa_barycentric_combine_bf16 (Fused AAA/Loewner/TaylorSeer bf16 combine)
//   - Zero external SDK includes under HIPRTC (`__HIPCC_RTC__`).
// ============================================================================

#if !defined(KLEARU_EXOTIC_INLINE_COMMON) && !defined(KLEARU_EXOTIC_HIP_COMMON_HPP)
#include "exotic_common.hpp"
#endif

// ============================================================================
// 1. SIGReg Epps-Pulley Empirical Characteristic Function Loss & Gradient
//    Grid:  (M, 1, 1)  — one workgroup per ETF projection slice m in 0..M
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sigreg_epps_pulley_f32(
    const float* proj,
    const float* t_nodes,
    const float* w_nodes,
    float* slice_losses,
    float* grad_proj,
    uint32_t B,
    uint32_t M,
    uint32_t Q,
    float grad_scale
) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    if (B == 0u || Q == 0u) {
        if (tid == 0u) {
            slice_losses[m] = 0.0f;
        }
        return;
    }

    __shared__ float partial[32];
    __shared__ float sh_t[64];
    __shared__ float sh_dc[64];
    __shared__ float sh_ds[64];

    const float inv_B = 1.0f / static_cast<float>(B);
    float loss_m = 0.0f;

    for (uint32_t q0 = 0u; q0 < Q; q0 += 64u) {
        const uint32_t tile_len = klearu_min_u32(64u, Q - q0);

        for (uint32_t ql = 0u; ql < tile_len; ++ql) {
            const float tq = t_nodes[q0 + ql];
            const float wq = w_nodes[q0 + ql];

            float lc = 0.0f;
            float ls = 0.0f;
            for (uint32_t b = tid; b < B; b += tpg) {
                const float arg = tq * proj[static_cast<uint64_t>(b) * static_cast<uint64_t>(M) + m];
                lc += cosf(arg);
                ls += sinf(arg);
            }

            const float c_mean = block_reduce_sum(lc, partial) * inv_B;
            const float s_mean = block_reduce_sum(ls, partial) * inv_B;

            if (tid == 0u) {
                const float phi0 = expf(-0.5f * tq * tq);
                const float dc = c_mean - phi0;
                const float ds = s_mean;
                loss_m += wq * (dc * dc + ds * ds);
                const float coeff = (2.0f * inv_B) * grad_scale * wq * tq;
                sh_t[ql]  = tq;
                sh_dc[ql] = dc * coeff;
                sh_ds[ql] = ds * coeff;
            }
        }
        __syncthreads();

        if (grad_proj != nullptr) {
            for (uint32_t b = tid; b < B; b += tpg) {
                const uint64_t idx = static_cast<uint64_t>(b) * static_cast<uint64_t>(M) + m;
                const float p = proj[idx];
                float g = (q0 == 0u) ? 0.0f : grad_proj[idx];
                for (uint32_t ql = 0u; ql < tile_len; ++ql) {
                    const float arg = sh_t[ql] * p;
                    g += sh_ds[ql] * cosf(arg) - sh_dc[ql] * sinf(arg);
                }
                grad_proj[idx] = g;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        slice_losses[m] = loss_m;
    }
}

// ============================================================================
// 2. Stabilized Log-Domain Sinkhorn-Knopp Row / Column Dual Update
//    u_i <- eps * (log_a_i - log(sum_j exp((-C_{i,j} + v_j) / eps)))
//    flags: bit0 = transpose (0=row update over M, 1=col update over N)
//           bit1 = has_marginal (add eps * log_marginal[idx])
//    Grid:  (transpose ? M : N, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void log_sinkhorn_row_f32(
    const float* C,
    const float* dual_in,
    const float* log_marginal,
    float* dual_out,
    uint32_t N,
    uint32_t M,
    float eps,
    uint32_t flags
) {
    const uint32_t transpose    = flags & 1u;
    const uint32_t has_marginal = (flags >> 1u) & 1u;
    const uint32_t outer = (transpose != 0u) ? M : N;
    const uint32_t inner = (transpose != 0u) ? N : M;
    const uint32_t idx = blockIdx.x;
    if (idx >= outer || inner == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const float inv_eps = 1.0f / eps;

    __shared__ float partial[32];

    float lmax = klearu_neg_inf();
    for (uint32_t k = tid; k < inner; k += tpg) {
        const uint64_t c_idx = (transpose != 0u)
            ? (static_cast<uint64_t>(k) * static_cast<uint64_t>(M) + static_cast<uint64_t>(idx))
            : (static_cast<uint64_t>(idx) * static_cast<uint64_t>(M) + static_cast<uint64_t>(k));
        const float val = (-C[c_idx] + dual_in[k]) * inv_eps;
        lmax = fmaxf(lmax, val);
    }
    float row_max = block_reduce_max(lmax, partial);
    if (!klearu_isfinite(row_max)) {
        row_max = 0.0f;
    }

    float lsum = 0.0f;
    for (uint32_t k = tid; k < inner; k += tpg) {
        const uint64_t c_idx = (transpose != 0u)
            ? (static_cast<uint64_t>(k) * static_cast<uint64_t>(M) + static_cast<uint64_t>(idx))
            : (static_cast<uint64_t>(idx) * static_cast<uint64_t>(M) + static_cast<uint64_t>(k));
        const float val  = (-C[c_idx] + dual_in[k]) * inv_eps;
        const float diff = val - row_max;
        lsum += klearu_isfinite(diff) ? expf(diff) : 0.0f;
    }
    const float total = block_reduce_sum(lsum, partial);

    if (tid == 0u) {
        const float lse  = row_max + logf(fmaxf(total, 1e-38f));
        const float marg = (has_marginal != 0u && log_marginal != nullptr) ? log_marginal[idx] : 0.0f;
        dual_out[idx] = eps * (marg - lse);
    }
}

// ============================================================================
// 3. Exact 16-Component Cl(3, 0, 1) PGA Motor Sandwich Product (y = M x ~M)
//    Canonical grade-ordered basis matching `klearu_accel::pga::BASIS_MASKS`
//    (bit0=e0 with e0^2=0, bit1=e1, bit2=e2, bit3=e3 with ei^2=+1):
//      0:1, 1:e0, 2:e1, 3:e2, 4:e3,
//      5:e01, 6:e02, 7:e03, 8:e12, 9:e13, 10:e23,
//      11:e012, 12:e013, 13:e023, 14:e123, 15:e0123.
//    Grid:  (ceil(batch / 256), 1, 1)
//    Block: (256, 1, 1)
// ============================================================================

static __constant__ uint32_t PGA_BASIS_MASKS[16] = {
    0u, 1u, 2u, 4u, 8u, 3u, 5u, 9u, 6u, 10u, 12u, 7u, 11u, 13u, 14u, 15u
};

__device__ __forceinline__ float pga_blade_sign(uint32_t a, uint32_t b) {
    uint32_t flips = 0u;
    if ((b & 1u) != 0u) flips += klearu_popc(a >> 1u);
    if ((b & 2u) != 0u) flips += klearu_popc(a >> 2u);
    if ((b & 4u) != 0u) flips += klearu_popc(a >> 3u);
    return ((flips & 1u) != 0u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void pga_gp_cl301(
    const float a[16],
    const float b[16],
    float c[16]
) {
    #pragma unroll
    for (uint32_t k = 0u; k < 16u; ++k) {
        c[k] = 0.0f;
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float ai = a[i];
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            if (((i & j) & 1u) != 0u) continue;
            const uint32_t k = i ^ j;
            c[k] = fmaf(pga_blade_sign(i, j) * ai, b[j], c[k]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void pga_sandwich_f32(
    const float* motors,
    const float* x,
    float* out,
    uint32_t batch,
    uint32_t broadcast_motor
) {
    const uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= batch) return;

    const uint64_t m_off = (broadcast_motor != 0u) ? 0ull : (static_cast<uint64_t>(item) * 16ull);
    const uint64_t x_off = static_cast<uint64_t>(item) * 16ull;

    float m[16];
    float mrev[16];
    float xv[16];
    float tmp[16];
    float yv[16];

    #pragma unroll
    for (uint32_t s = 0u; s < 16u; ++s) {
        const uint32_t mask  = PGA_BASIS_MASKS[s];
        const float mk       = motors[m_off + s];
        const uint32_t grade = klearu_popc(mask);
        m[mask]    = mk;
        mrev[mask] = (((grade >> 1u) & 1u) != 0u) ? -mk : mk;
        xv[mask]   = x[x_off + s];
    }

    pga_gp_cl301(m, xv, tmp);
    pga_gp_cl301(tmp, mrev, yv);

    #pragma unroll
    for (uint32_t s = 0u; s < 16u; ++s) {
        out[x_off + s] = yv[PGA_BASIS_MASKS[s]];
    }
}

// ============================================================================
// 4. Banded Non-Normal Real-Schur 2x2 Oscillatory + Upper-Triangular SSM Scan
//    h_t = (D_2x2 + U_band) h_{t-1} + x_{b, t}
//    Grid:  (batch, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void schur_ssm_scan_f32(
    const float* x,
    const float* diag_a,
    const float* diag_b,
    const float* upper,
    const float* h_init,
    float* out,
    uint32_t batch,
    uint32_t seq,
    uint32_t dim,
    uint32_t bandwidth,
    uint32_t has_init
) {
    const uint32_t b = blockIdx.x;
    if (b >= batch || seq == 0u || dim == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t tpg = blockDim.x;
    const bool use_upper = (bandwidth > 0u) && (upper != nullptr);
    const bool use_init  = (has_init != 0u) && (h_init != nullptr);

    __shared__ float sh_h[2048];

    if (dim <= 2048u && tpg == 256u) {
        const uint64_t init_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(dim);
        for (uint32_t i = tid; i < dim; i += 256u) {
            sh_h[i] = use_init ? h_init[init_off + i] : 0.0f;
        }
        __syncthreads();

        for (uint32_t t = 0u; t < seq; ++t) {
            const uint64_t step_off =
                (static_cast<uint64_t>(b) * static_cast<uint64_t>(seq) + static_cast<uint64_t>(t))
                * static_cast<uint64_t>(dim);
            float next_vals[8];

            #pragma unroll
            for (uint32_t slot = 0u; slot < 8u; ++slot) {
                const uint32_t i = tid + slot * 256u;
                if (i < dim) {
                    const uint32_t p = i >> 1u;
                    const float ap = diag_a[p];
                    const float bp = diag_b[p];
                    float acc;
                    if ((i & 1u) == 0u) {
                        acc = ap * sh_h[i];
                        if (i + 1u < dim) {
                            acc = fmaf(-bp, sh_h[i + 1u], acc);
                        }
                    } else {
                        acc = fmaf(bp, sh_h[i - 1u], ap * sh_h[i]);
                    }
                    if (use_upper) {
                        const uint32_t k_lim = klearu_min_u32(bandwidth, dim - 1u - i);
                        const uint64_t u_row = static_cast<uint64_t>(i) * static_cast<uint64_t>(bandwidth);
                        for (uint32_t k = 0u; k < k_lim; ++k) {
                            acc = fmaf(upper[u_row + k], sh_h[i + 1u + k], acc);
                        }
                    }
                    next_vals[slot] = acc + x[step_off + i];
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t slot = 0u; slot < 8u; ++slot) {
                const uint32_t i = tid + slot * 256u;
                if (i < dim) {
                    const float v = next_vals[slot];
                    sh_h[i] = v;
                    out[step_off + i] = v;
                }
            }
            __syncthreads();
        }
        return;
    }

    // Arbitrary-dim fallback reading h_{t-1} directly from h_init / previous out slice.
    for (uint32_t t = 0u; t < seq; ++t) {
        const uint64_t cur_off =
            (static_cast<uint64_t>(b) * static_cast<uint64_t>(seq) + static_cast<uint64_t>(t))
            * static_cast<uint64_t>(dim);
        const float* h_prev = nullptr;
        if (t == 0u) {
            h_prev = use_init ? (h_init + static_cast<uint64_t>(b) * static_cast<uint64_t>(dim)) : nullptr;
        } else {
            h_prev = out
                + (static_cast<uint64_t>(b) * static_cast<uint64_t>(seq) + static_cast<uint64_t>(t - 1u))
                * static_cast<uint64_t>(dim);
        }

        for (uint32_t i = tid; i < dim; i += tpg) {
            float acc = 0.0f;
            if (h_prev != nullptr) {
                const uint32_t p = i >> 1u;
                const float ap = diag_a[p];
                const float bp = diag_b[p];
                if ((i & 1u) == 0u) {
                    acc = ap * h_prev[i];
                    if (i + 1u < dim) {
                        acc = fmaf(-bp, h_prev[i + 1u], acc);
                    }
                } else {
                    acc = fmaf(bp, h_prev[i - 1u], ap * h_prev[i]);
                }
                if (use_upper) {
                    const uint32_t k_lim = klearu_min_u32(bandwidth, dim - 1u - i);
                    const uint64_t u_row = static_cast<uint64_t>(i) * static_cast<uint64_t>(bandwidth);
                    for (uint32_t k = 0u; k < k_lim; ++k) {
                        acc = fmaf(upper[u_row + k], h_prev[i + 1u + k], acc);
                    }
                }
            }
            out[cur_off + i] = acc + x[cur_off + i];
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Fused Multi-Term Zolotarev Partial-Fraction Accumulation
//    Y[i] = scale_M * sum_{j=0}^{num_terms-1} coeffs[j] * Z_stack[j, i]
//    Grid:  (ceil(num_elems / 256), 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void zolotarev_axpy_combine_f32(
    const float* Z_stack,
    const float* coeffs,
    float* Y,
    float scale_M,
    uint32_t num_terms,
    uint32_t num_elems
) {
    __shared__ float sh_a[64];
    const bool cached = (num_terms <= 64u);
    if (cached) {
        if (threadIdx.x < num_terms) {
            sh_a[threadIdx.x] = coeffs[threadIdx.x];
        }
        __syncthreads();
    }

    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elems) return;

    float acc = 0.0f;
    const uint64_t stride = static_cast<uint64_t>(num_elems);
    if (cached) {
        for (uint32_t j = 0u; j < num_terms; ++j) {
            acc = fmaf(sh_a[j], Z_stack[static_cast<uint64_t>(j) * stride + idx], acc);
        }
    } else {
        for (uint32_t j = 0u; j < num_terms; ++j) {
            acc = fmaf(coeffs[j], Z_stack[static_cast<uint64_t>(j) * stride + idx], acc);
        }
    }
    Y[idx] = scale_M * acc;
}

// ============================================================================
// 6. Fused Multi-Snapshot AAA / Loewner / TaylorSeer Barycentric Combine (BF16)
//    Y[i] = bf16(sum_{k=0}^{num_snaps-1} weights[k] * f32(H_stack[k, i]))
//    Grid:  (ceil(num_elems / 256), 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void aaa_barycentric_combine_bf16(
    const uint16_t* H_stack,
    const float* weights,
    uint16_t* Y,
    uint32_t num_snaps,
    uint32_t num_elems
) {
    __shared__ float sh_w[64];
    const bool cached = (num_snaps <= 64u);
    if (cached) {
        if (threadIdx.x < num_snaps) {
            sh_w[threadIdx.x] = weights[threadIdx.x];
        }
        __syncthreads();
    }

    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elems) return;

    float acc = 0.0f;
    const uint64_t stride = static_cast<uint64_t>(num_elems);
    if (cached) {
        for (uint32_t k = 0u; k < num_snaps; ++k) {
            const float h = klearu_bf16_to_f32(H_stack[static_cast<uint64_t>(k) * stride + idx]);
            acc = fmaf(sh_w[k], h, acc);
        }
    } else {
        for (uint32_t k = 0u; k < num_snaps; ++k) {
            const float h = klearu_bf16_to_f32(H_stack[static_cast<uint64_t>(k) * stride + idx]);
            acc = fmaf(weights[k], h, acc);
        }
    }
    Y[idx] = klearu_f32_to_bf16(acc);
}
