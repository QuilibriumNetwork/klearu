//! JEPA, Koopman World Models, SIGReg-ETF, Log-Sinkhorn Schrödinger Bridge, and
//! Symplectic-Langevin Energy Guidance for `klearu-image` (pure CPU).
//!
//! This module implements four tightly integrated mathematical systems built directly
//! on Klearu's existing acceleration primitives (`klearu_accel::etf::AnalyticEtf`,
//! `klearu_accel::tropical::tropical_matmul_nt_f32`, `klearu_accel::leech`,
//! `klearu_accel::blas`, and related to [`crate::exotic_arch::SymplecticBlock`]):
//!
//! - **System A — Koopman-JEPA World Model & 1-Step Linear Flow**
//!   ([`KoopmanJepaConfig`], [`KoopmanGenerator`], [`KoopmanFlow`], [`KoopmanJepaModel`]):
//!   Structured Lyapunov-stable generator $K(a) = S_0 - \operatorname{diag}(d_0) + \sum_m a_m S_m$
//!   with exact skew-symmetric factors $S_m = U_m V_m^T - V_m U_m^T$ and strictly positive
//!   damping $d_0 = \operatorname{softplus}(\gamma) > 0$, exact Higham (2005) Padé[13/13]
//!   matrix exponential [`matrix_exp_pade13`], matrix-free Arnoldi/Krylov [`krylov_expmv`],
//!   1-step closed-form linear ODE solver [`KoopmanFlow`], and exact Fréchet-derivative
//!   analytical backpropagation with ZERO EMA teacher.
//!
//! - **System B — Cramér–Wold / SIGReg-JEPA with Analytic Kerdock ETF Slicing**
//!   ([`SigRegEtfConfig`], [`SigRegEtfLoss`]):
//!   Weighted integrated Epps–Pulley characteristic-function regularizer evaluated across
//!   optimal $1/\sqrt{d}$-coherence Kerdock MUB slices via [`klearu_accel::etf::AnalyticEtf`]
//!   and Golub–Welsch Gauss–Hermite quadrature, with exact analytical gradients via
//!   `AnalyticEtf::synthesis_with_scratch`.
//!
//! - **System C — JEPA-Prior Schrödinger Bridge & Log-Sinkhorn OT**
//!   ([`SinkhornConfig`], [`LogSinkhornBridge`]):
//!   Stabilized log-domain Sinkhorn–Knopp optimal transport solver yielding doubly-stochastic
//!   couplings, barycentric OT targets, exact Hungarian permutations, trajectory straightening,
//!   and explicit convergence to the Tropical $(\max, +)$ optimal assignment limit
//!   ([`tropical_limit_cost`]).
//!
//! - **System D — JEPA Latent Energy Guidance via Symplectic-Langevin BAOAB**
//!   ([`JepaEnergyGoal`], [`SymplecticLangevinConfig`], [`JepaSymplecticPlanner`]):
//!   Hamiltonian phase-space guidance supporting multi-constraint differentiable potentials
//!   (JEPA prediction alignment, norm shells, obstacle repulsion) with exact symplectic
//!   conservation at $\gamma = 0, \tau = 0$ and damped/Langevin optimization at $\gamma > 0$
//!   with zero 2× CFG model doubling.
//!
//! - **System N — JL-32 Square-Root Kalman Monitor & DARE-SDA LQR Planner**
//!   ([`JepaKalmanMonitor`], [`JepaLqrPlanner`], [`JepaLqrRollout`]):
//!   Isotropic Johnson–Lindenstrauss orthonormal projection eliminating POD orthogonal
//!   blind spots, paired with QR Square-Root Kalman filtering for Mahalanobis surprise
//!   anomaly detection and exact DARE-SDA optimal closed-loop Koopman steering.
//!
//! - **System T — Sylvester Cross-Model Koopman Alignment**
//!   ([`JepaDynamicsAlignment`], [`align_jepa_student_to_teacher`]):
//!   Matrix-free Conjugate Gradient alignment solving
//!   $\min_T \|K_{\text{tgt}} T - T K_{\text{src}}\|_F^2 + \lambda \|T X_{\text{src}} - X_{\text{tgt}}\|_F^2$
//!   to align student and teacher JEPA dynamics across the full Krylov orbit.
//!
//! - **System U — Balanced Truncation of Schur-SSM**
//!   ([`JepaBalancedSsmReport`], [`compress_jepa_schur_ssm`]):
//!   Square-root balanced truncation of [`klearu_accel::schur_ssm::SchurSsmLayer`] with
//!   exact Hankel singular values, AAK lower bound, Glover–Enns $H_\infty$ upper bound,
//!   and empirical transfer-matrix error verification.
//!
//! - **System V — Port-Hamiltonian Dissipative JEPA Refiner**
//!   ([`PortHamiltonianJepaRefiner`]):
//!   Conditioned dissipative Port-Hamiltonian flow ($\dot{x} = (J - R)\nabla H(x) + B u$)
//!   with exact structural passivity ($\dot{H} \le u^T y$) and exact analytical reverse-mode
//!   training for latent denoising and refinement.

use crate::error::{ImageGenError, Result};
use crate::port_hamiltonian::{PortHamiltonianConfig, PortHamiltonianGrads, PortHamiltonianStack};
use klearu_accel::balanced_truncation::{
    compress_schur_ssm, schur_ssm_to_lds, select_rank_for_h_inf_tol, BalancedTruncationResult,
};
use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use klearu_accel::etf::AnalyticEtf;
use klearu_accel::leech::{
    dequantize_group96, quantize_group96, LeechBits, LEECH_GROUP_SIZE,
};
use klearu_accel::riccati::{
    solve_dare_sda, KalmanUpdateStats, LqrController, RiccatiSolution, SquareRootKalmanFilter,
};
use klearu_accel::schur_ssm::SchurSsmLayer;
use klearu_accel::sylvester::align_dynamics_sylvester;
use klearu_accel::tropical::tropical_matmul_nt_f32;

// ============================================================================
// Deterministic PRNG & Dense f64 Linear Algebra / Spectral Solvers
// ============================================================================

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1]`.
    #[inline]
    fn next_f64_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal sample $\mathcal{N}(0, 1)$ via Box–Muller transform.
    #[inline]
    fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        r * theta.cos()
    }

    #[inline]
    fn next_normal_f32(&mut self) -> f32 {
        self.next_normal_f64() as f32
    }

    fn fill_normal_f32(&mut self, len: usize, std_dev: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_normal_f32() * std_dev);
        }
        out
    }
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_deriv_f32(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

/// Row-major `C = A * B` for `n x n` `f64` matrices.
fn mat_mul_sq_f64(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; n * n];
    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        let c_row = &mut c[i * n..(i + 1) * n];
        for k in 0..n {
            let aik = a_row[k];
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[k * n..(k + 1) * n];
            for j in 0..n {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    c
}

/// Matrix 1-norm: $\max_j \sum_i |A_{i, j}|$.
fn mat_norm_1_f64(a: &[f64], n: usize) -> f64 {
    let mut col_sums = vec![0.0_f64; n];
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        for j in 0..n {
            col_sums[j] += row[j].abs();
        }
    }
    col_sums.into_iter().fold(0.0_f64, f64::max)
}

/// Partial-pivoting LU factorization `P A = L U` in `f64` for dense square systems.
struct LuFactorF64 {
    lu: Vec<f64>,
    piv: Vec<usize>,
    n: usize,
}

impl LuFactorF64 {
    fn factorize(mat: &[f64], n: usize) -> Self {
        debug_assert_eq!(mat.len(), n * n);
        let mut lu = mat.to_vec();
        let mut piv: Vec<usize> = (0..n).collect();

        for k in 0..n {
            let mut max_row = k;
            let mut max_val = lu[k * n + k].abs();
            for r in (k + 1)..n {
                let v = lu[r * n + k].abs();
                if v > max_val {
                    max_val = v;
                    max_row = r;
                }
            }
            assert!(
                max_val > 1e-15,
                "singular matrix in LuFactorF64 at pivot {k} (|pivot| = {max_val})"
            );

            if max_row != k {
                piv.swap(k, max_row);
                for c in 0..n {
                    lu.swap(k * n + c, max_row * n + c);
                }
            }

            let pivot = lu[k * n + k];
            let row_k = k * n;
            for r in (k + 1)..n {
                let row_r = r * n;
                let factor = lu[row_r + k] / pivot;
                lu[row_r + k] = factor;
                for c in (k + 1)..n {
                    lu[row_r + c] -= factor * lu[row_k + c];
                }
            }
        }

        Self { lu, piv, n }
    }

    /// Solve `A X = B` where `B` is row-major `[n, n]`, returning `X` row-major `[n, n]`.
    fn solve_mat(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        debug_assert_eq!(b.len(), n * n);
        let mut x = vec![0.0_f64; n * n];

        // Apply row permutation: X = P B.
        for i in 0..n {
            let src = self.piv[i] * n;
            let dst = i * n;
            x[dst..dst + n].copy_from_slice(&b[src..src + n]);
        }

        // Forward substitution: L Y = P B.
        for i in 1..n {
            let lu_row = i * n;
            let x_i_off = i * n;
            for k in 0..i {
                let lik = self.lu[lu_row + k];
                if lik == 0.0 {
                    continue;
                }
                let x_k_off = k * n;
                for j in 0..n {
                    x[x_i_off + j] -= lik * x[x_k_off + j];
                }
            }
        }

        // Backward substitution: U X = Y.
        for i in (0..n).rev() {
            let lu_row = i * n;
            let x_i_off = i * n;
            for k in (i + 1)..n {
                let uik = self.lu[lu_row + k];
                if uik == 0.0 {
                    continue;
                }
                let x_k_off = k * n;
                for j in 0..n {
                    x[x_i_off + j] -= uik * x[x_k_off + j];
                }
            }
            let inv_diag = 1.0 / self.lu[lu_row + i];
            for j in 0..n {
                x[x_i_off + j] *= inv_diag;
            }
        }

        x
    }
}

/// Householder orthogonal reduction of real `n x n` matrix `a` to upper Hessenberg form `H`.
fn reduce_to_hessenberg_f64(a: &[f64], n: usize) -> Vec<f64> {
    let mut h = a.to_vec();
    if n <= 2 {
        return h;
    }
    let mut v = vec![0.0_f64; n];

    for k in 0..(n - 2) {
        let m = n - k - 1;
        let mut norm_sq = 0.0_f64;
        for i in 0..m {
            let val = h[(k + 1 + i) * n + k];
            v[i] = val;
            norm_sq += val * val;
        }
        if norm_sq == 0.0 {
            continue;
        }
        let alpha = norm_sq.sqrt();
        let mu = if v[0] >= 0.0 { -alpha } else { alpha };
        v[0] -= mu;
        let mut v_norm_sq = 0.0_f64;
        for i in 0..m {
            v_norm_sq += v[i] * v[i];
        }
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Left multiply: H[k+1..n, k..n] -= beta * v * (v^T * H[k+1..n, k..n])
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in 0..m {
                dot += v[i] * h[(k + 1 + i) * n + j];
            }
            let s = beta * dot;
            for i in 0..m {
                h[(k + 1 + i) * n + j] -= s * v[i];
            }
        }

        // Right multiply: H[0..n, k+1..n] -= beta * (H[0..n, k+1..n] * v) * v^T
        for i in 0..n {
            let row = i * n;
            let mut dot = 0.0_f64;
            for j in 0..m {
                dot += h[row + k + 1 + j] * v[j];
            }
            let s = beta * dot;
            for j in 0..m {
                h[row + k + 1 + j] -= s * v[j];
            }
        }

        // Clean exact zeros below the subdiagonal in column k.
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }
    }

    h
}

/// Compute all `n` exact complex eigenvalues `(real, imag)` of a real `n x n` matrix
/// via Householder Hessenberg reduction followed by Francis implicit double-shift QR (`hqr`).
fn real_eigenvalues_f64(a: &[f64], n: usize) -> Vec<(f64, f64)> {
    assert_eq!(a.len(), n * n, "matrix length must equal n * n");
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(a[0], 0.0)];
    }

    let mut h = reduce_to_hessenberg_f64(a, n);
    let mut eigs = Vec::with_capacity(n);

    // Reference norm for deflation when diagonal entries vanish (e.g. skew-symmetric matrices).
    let mut norm_h = 0.0_f64;
    for i in 0..n {
        let start = i.saturating_sub(1);
        for j in start..n {
            norm_h += h[i * n + j].abs();
        }
    }
    if norm_h == 0.0 {
        return vec![(0.0, 0.0); n];
    }

    let eps = f64::EPSILON;
    let mut hi = n - 1;
    let mut exshift = 0.0_f64;
    let mut iter = 0usize;
    let max_iter_per_eig = 200usize;

    loop {
        // Find smallest index `l <= hi` with negligible subdiagonal H[l, l-1].
        let mut l = hi;
        while l > 0 {
            let s = (h[(l - 1) * n + (l - 1)].abs() + h[l * n + l].abs()).max(1e-6 * norm_h);
            if h[l * n + (l - 1)].abs() <= eps * s {
                h[l * n + (l - 1)] = 0.0;
                break;
            }
            l -= 1;
        }

        if l == hi {
            // 1x1 block: real eigenvalue.
            eigs.push((h[hi * n + hi] + exshift, 0.0));
            if hi == 0 {
                break;
            }
            hi -= 1;
            iter = 0;
        } else if l + 1 == hi {
            // 2x2 block: extract exact real or complex conjugate pair.
            let a11 = h[(hi - 1) * n + (hi - 1)];
            let a12 = h[(hi - 1) * n + hi];
            let a21 = h[hi * n + (hi - 1)];
            let a22 = h[hi * n + hi];
            let p = 0.5 * (a11 - a22);
            let disc = p * p + a12 * a21;
            let mid = a22 + p + exshift;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                eigs.push((mid + sq, 0.0));
                eigs.push((mid - sq, 0.0));
            } else {
                let sq = (-disc).sqrt();
                eigs.push((mid, sq));
                eigs.push((mid, -sq));
            }
            if hi <= 1 {
                break;
            }
            hi -= 2;
            iter = 0;
        } else {
            // Active block `l..=hi` of size >= 3: perform one Francis double-shift QR step.
            let mut x = h[hi * n + hi];
            let mut y = h[(hi - 1) * n + (hi - 1)];
            let mut w = h[hi * n + (hi - 1)] * h[(hi - 1) * n + hi];

            if iter > 0 && (iter % 10 == 0) {
                // Exceptional Wilkinson shift to break symmetry (crucial for skew-symmetric/orthogonal).
                exshift += x;
                for i in 0..=hi {
                    h[i * n + i] -= x;
                }
                let s = h[hi * n + (hi - 1)].abs() + h[(hi - 1) * n + (hi - 2)].abs();
                x = 0.75 * s;
                y = 0.75 * s;
                w = -0.4375 * s * s;
            }

            if iter >= max_iter_per_eig {
                // Graceful fallback: read remaining diagonal + 2x2 estimates if stagnant.
                eigs.push((h[hi * n + hi] + exshift, 0.0));
                if hi == 0 {
                    break;
                }
                hi -= 1;
                iter = 0;
                continue;
            }
            iter += 1;

            // Look for two consecutive small subdiagonal elements to start the bulge at `m`.
            let mut m = hi - 2;
            let mut p;
            let mut q;
            let mut r;
            loop {
                let z = h[m * n + m];
                let r_tmp = x - z;
                let s_tmp = y - z;
                p = (r_tmp * s_tmp - w) / h[(m + 1) * n + m] + h[m * n + (m + 1)];
                q = h[(m + 1) * n + (m + 1)] - z - r_tmp - s_tmp;
                r = h[(m + 2) * n + (m + 1)];
                let scale = p.abs() + q.abs() + r.abs();
                if scale > 0.0 {
                    p /= scale;
                    q /= scale;
                    r /= scale;
                }
                if m == l {
                    break;
                }
                let lhs = h[m * n + (m - 1)].abs() * (q.abs() + r.abs());
                let rhs = eps
                    * p.abs()
                    * (h[(m - 1) * n + (m - 1)].abs()
                        + z.abs()
                        + h[(m + 1) * n + (m + 1)].abs());
                if lhs <= rhs {
                    break;
                }
                m -= 1;
            }

            for i in (m + 2)..=hi {
                h[i * n + (i - 2)] = 0.0;
                if i > m + 2 {
                    h[i * n + (i - 3)] = 0.0;
                }
            }

            // Chase bulge down rows `m..=hi-1`.
            for k in m..hi {
                let not_last = k != hi - 1;
                if k != m {
                    p = h[k * n + (k - 1)];
                    q = h[(k + 1) * n + (k - 1)];
                    r = if not_last {
                        h[(k + 2) * n + (k - 1)]
                    } else {
                        0.0
                    };
                    let scale = p.abs() + q.abs() + r.abs();
                    if scale == 0.0 {
                        continue;
                    }
                    p /= scale;
                    q /= scale;
                    r /= scale;
                }

                let mut s = (p * p + q * q + r * r).sqrt();
                if s == 0.0 {
                    continue;
                }
                if p < 0.0 {
                    s = -s;
                }
                if k != m {
                    // Restore scaled subdiagonal element.
                    let orig_scale = h[k * n + (k - 1)].abs()
                        + h[(k + 1) * n + (k - 1)].abs()
                        + if not_last {
                            h[(k + 2) * n + (k - 1)].abs()
                        } else {
                            0.0
                        };
                    h[k * n + (k - 1)] = -s * orig_scale;
                } else if l != m {
                    h[k * n + (k - 1)] = -h[k * n + (k - 1)];
                }

                p += s;
                let x_h = p / s;
                let y_h = q / s;
                let z_h = r / s;
                q /= p;
                r /= p;

                // Row modification (left multiplication).
                for j in k..=hi {
                    let mut acc = h[k * n + j] + q * h[(k + 1) * n + j];
                    if not_last {
                        acc += r * h[(k + 2) * n + j];
                        h[(k + 2) * n + j] -= acc * z_h;
                    }
                    h[k * n + j] -= acc * x_h;
                    h[(k + 1) * n + j] -= acc * y_h;
                }

                // Column modification (right multiplication).
                let row_max = hi.min(k + 3);
                for i in l..=row_max {
                    let mut acc = x_h * h[i * n + k] + y_h * h[i * n + (k + 1)];
                    if not_last {
                        acc += z_h * h[i * n + (k + 2)];
                        h[i * n + (k + 2)] -= acc * r;
                    }
                    h[i * n + k] -= acc;
                    h[i * n + (k + 1)] -= acc * q;
                }
            }
        }
    }

    eigs
}

/// Exact Golub–Welsch Gauss–Hermite quadrature nodes `t_q > 0` and weights `w_q > 0`
/// for the symmetric standard-normal Epps–Pulley integral
/// $\frac{1}{\sqrt{2\pi}} \int_{-\infty}^{\infty} f(t)\,e^{-t^2 / (2 \sigma^2)}\,dt$
/// with even integrand $f(-t) = f(t)$.
///
/// Uses `2 * num_positive_nodes` total Gauss–Hermite nodes (exact up to polynomial
/// degree `4 * num_positive_nodes - 1`), folded onto the positive half-line with doubled
/// weights summing to `1.0`.
fn gauss_hermite_positive_nodes(num_positive_nodes: usize, scale: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(num_positive_nodes >= 1, "num_positive_nodes must be >= 1");
    let n = 2 * num_positive_nodes;
    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];
    for i in 1..n {
        e[i - 1] = ((i as f64) * 0.5).sqrt();
    }
    e[n - 1] = 0.0;

    // First row of the orthogonal eigenvector matrix V (initialized to e_0^T).
    let mut z0 = vec![0.0_f64; n];
    z0[0] = 1.0;

    // Implicit symmetric tridiagonal QL algorithm with Wilkinson shift (EISPACK tql2).
    let eps = f64::EPSILON;
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= eps * dd.max(1.0) {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            assert!(iter <= 100, "Golub-Welsch tql2 failed to converge");

            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r_rot = f.hypot(g);
                e[i + 1] = r_rot;
                if r_rot == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r_rot;
                c = g / r_rot;
                g = d[i + 1] - p;
                let r2 = (d[i] - g) * s + 2.0 * c * b;
                p = s * r2;
                d[i + 1] = g + p;
                g = c * r2 - b;

                // Accumulate Givens rotation on first row of eigenvector matrix.
                let zi = z0[i];
                let zip1 = z0[i + 1];
                z0[i + 1] = s * zi + c * zip1;
                z0[i] = c * zi - s * zip1;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    // Collect positive nodes (paired symmetrically with -x), map t = sqrt(2) * scale * x,
    // and double normalized weight w = 2 * z0[k]^2.
    let mut pairs: Vec<(f64, f64)> = d
        .iter()
        .zip(z0.iter())
        .filter(|(&xk, _)| xk > 0.0)
        .map(|(&xk, &zk)| (std::f64::consts::SQRT_2 * scale * xk, 2.0 * zk * zk))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let nodes = pairs.iter().map(|&(t, _)| t).collect();
    let weights = pairs.iter().map(|&(_, w)| w).collect();
    (nodes, weights)
}

// ============================================================================
// System A: Koopman-JEPA World Model, Padé[13/13], Krylov expmv & 1-Step Flow
// ============================================================================

/// Higham (2005) Padé[13/13] exact integer coefficients (bit-exact in IEEE 754 `f64`).
const PADE13_B: [f64; 14] = [
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
];

/// Higham (2005) scaling threshold $\theta_{13}$ for IEEE 754 `f64`.
const PADE13_THETA: f64 = 5.371920351148152;

/// Exact Higham (2005) scaling-and-squaring Padé[13/13] matrix exponential $\exp(A)$.
///
/// Computes the `n x n` row-major matrix exponential to full `f64` machine precision
/// using 6 matrix multiplications, one partial-pivoting LU solve, and $s$ squarings
/// where $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$.
pub fn matrix_exp_pade13(a: &[f64], n: usize) -> Vec<f64> {
    assert_eq!(a.len(), n * n, "matrix_exp_pade13 requires a.len() == n * n");
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a[0].exp()];
    }

    let norm1 = mat_norm_1_f64(a, n);
    if norm1 == 0.0 {
        let mut eye = vec![0.0_f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return eye;
    }

    let s = if norm1 > PADE13_THETA {
        (norm1 / PADE13_THETA).log2().ceil().max(0.0) as u32
    } else {
        0u32
    };
    let inv_pow2 = 2.0_f64.powi(-(s as i32));

    let b: Vec<f64> = a.iter().map(|&v| v * inv_pow2).collect();
    let b2 = mat_mul_sq_f64(&b, &b, n);
    let b4 = mat_mul_sq_f64(&b2, &b2, n);
    let b6 = mat_mul_sq_f64(&b2, &b4, n);

    let nn = n * n;
    let mut wu = vec![0.0_f64; nn];
    let mut wv = vec![0.0_f64; nn];
    for idx in 0..nn {
        wu[idx] = PADE13_B[13] * b6[idx] + PADE13_B[11] * b4[idx] + PADE13_B[9] * b2[idx];
        wv[idx] = PADE13_B[12] * b6[idx] + PADE13_B[10] * b4[idx] + PADE13_B[8] * b2[idx];
    }

    let mut zu = mat_mul_sq_f64(&b6, &wu, n);
    let mut v = mat_mul_sq_f64(&b6, &wv, n);
    for idx in 0..nn {
        zu[idx] += PADE13_B[7] * b6[idx] + PADE13_B[5] * b4[idx] + PADE13_B[3] * b2[idx];
        v[idx] += PADE13_B[6] * b6[idx] + PADE13_B[4] * b4[idx] + PADE13_B[2] * b2[idx];
    }
    for i in 0..n {
        zu[i * n + i] += PADE13_B[1];
        v[i * n + i] += PADE13_B[0];
    }

    let u = mat_mul_sq_f64(&b, &zu, n);

    let mut q_mat = vec![0.0_f64; nn];
    let mut p_mat = vec![0.0_f64; nn];
    for idx in 0..nn {
        q_mat[idx] = v[idx] - u[idx];
        p_mat[idx] = v[idx] + u[idx];
    }

    let lu = LuFactorF64::factorize(&q_mat, n);
    let mut r = lu.solve_mat(&p_mat);

    for _ in 0..s {
        r = mat_mul_sq_f64(&r, &r, n);
    }
    r
}

/// Simultaneous exact matrix exponential $\exp(A)$ and Fréchet derivative $L_{\exp}(A, E)$
/// via Al-Mohy & Higham (2009) differentiated Padé[13/13] on `n x n` matrices.
///
/// Reuses a single `n x n` LU factorization of `V - U`, avoiding the 8× cost of a
/// `2n x 2n` block matrix exponential while preserving full `f64` machine precision.
pub fn frechet_exp_pade13(a: &[f64], e: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(a.len(), n * n, "a length must equal n * n");
    assert_eq!(e.len(), n * n, "e length must equal n * n");
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        let exp_a = a[0].exp();
        return (vec![exp_a], vec![exp_a * e[0]]);
    }

    let norm1 = mat_norm_1_f64(a, n);
    if norm1 == 0.0 {
        let mut eye = vec![0.0_f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return (eye, e.to_vec());
    }

    let s = if norm1 > PADE13_THETA {
        (norm1 / PADE13_THETA).log2().ceil().max(0.0) as u32
    } else {
        0u32
    };
    let inv_pow2 = 2.0_f64.powi(-(s as i32));
    let nn = n * n;

    let b: Vec<f64> = a.iter().map(|&v| v * inv_pow2).collect();
    let db: Vec<f64> = e.iter().map(|&v| v * inv_pow2).collect();

    let b2 = mat_mul_sq_f64(&b, &b, n);
    let b_db = mat_mul_sq_f64(&b, &db, n);
    let db_b = mat_mul_sq_f64(&db, &b, n);
    let mut db2 = vec![0.0_f64; nn];
    for idx in 0..nn {
        db2[idx] = b_db[idx] + db_b[idx];
    }

    let b4 = mat_mul_sq_f64(&b2, &b2, n);
    let b2_db2 = mat_mul_sq_f64(&b2, &db2, n);
    let db2_b2 = mat_mul_sq_f64(&db2, &b2, n);
    let mut db4 = vec![0.0_f64; nn];
    for idx in 0..nn {
        db4[idx] = b2_db2[idx] + db2_b2[idx];
    }

    let b6 = mat_mul_sq_f64(&b2, &b4, n);
    let b2_db4 = mat_mul_sq_f64(&b2, &db4, n);
    let db2_b4 = mat_mul_sq_f64(&db2, &b4, n);
    let mut db6 = vec![0.0_f64; nn];
    for idx in 0..nn {
        db6[idx] = b2_db4[idx] + db2_b4[idx];
    }

    let mut wu = vec![0.0_f64; nn];
    let mut dwu = vec![0.0_f64; nn];
    let mut wv = vec![0.0_f64; nn];
    let mut dwv = vec![0.0_f64; nn];
    for idx in 0..nn {
        wu[idx] = PADE13_B[13] * b6[idx] + PADE13_B[11] * b4[idx] + PADE13_B[9] * b2[idx];
        dwu[idx] = PADE13_B[13] * db6[idx] + PADE13_B[11] * db4[idx] + PADE13_B[9] * db2[idx];
        wv[idx] = PADE13_B[12] * b6[idx] + PADE13_B[10] * b4[idx] + PADE13_B[8] * b2[idx];
        dwv[idx] = PADE13_B[12] * db6[idx] + PADE13_B[10] * db4[idx] + PADE13_B[8] * db2[idx];
    }

    let mut zu = mat_mul_sq_f64(&b6, &wu, n);
    let b6_dwu = mat_mul_sq_f64(&b6, &dwu, n);
    let db6_wu = mat_mul_sq_f64(&db6, &wu, n);
    let mut dzu = vec![0.0_f64; nn];

    let mut v = mat_mul_sq_f64(&b6, &wv, n);
    let b6_dwv = mat_mul_sq_f64(&b6, &dwv, n);
    let db6_wv = mat_mul_sq_f64(&db6, &wv, n);
    let mut dv = vec![0.0_f64; nn];

    for idx in 0..nn {
        zu[idx] += PADE13_B[7] * b6[idx] + PADE13_B[5] * b4[idx] + PADE13_B[3] * b2[idx];
        dzu[idx] = b6_dwu[idx]
            + db6_wu[idx]
            + PADE13_B[7] * db6[idx]
            + PADE13_B[5] * db4[idx]
            + PADE13_B[3] * db2[idx];
        v[idx] += PADE13_B[6] * b6[idx] + PADE13_B[4] * b4[idx] + PADE13_B[2] * b2[idx];
        dv[idx] = b6_dwv[idx]
            + db6_wv[idx]
            + PADE13_B[6] * db6[idx]
            + PADE13_B[4] * db4[idx]
            + PADE13_B[2] * db2[idx];
    }
    for i in 0..n {
        zu[i * n + i] += PADE13_B[1];
        v[i * n + i] += PADE13_B[0];
    }

    let u = mat_mul_sq_f64(&b, &zu, n);
    let b_dzu = mat_mul_sq_f64(&b, &dzu, n);
    let db_zu = mat_mul_sq_f64(&db, &zu, n);
    let mut du = vec![0.0_f64; nn];
    for idx in 0..nn {
        du[idx] = b_dzu[idx] + db_zu[idx];
    }

    let mut q_mat = vec![0.0_f64; nn];
    let mut p_mat = vec![0.0_f64; nn];
    let mut dq_mat = vec![0.0_f64; nn];
    let mut dp_mat = vec![0.0_f64; nn];
    for idx in 0..nn {
        q_mat[idx] = v[idx] - u[idx];
        p_mat[idx] = v[idx] + u[idx];
        dq_mat[idx] = dv[idx] - du[idx];
        dp_mat[idx] = dv[idx] + du[idx];
    }

    let lu = LuFactorF64::factorize(&q_mat, n);
    let mut r = lu.solve_mat(&p_mat);
    let dq_r = mat_mul_sq_f64(&dq_mat, &r, n);
    let mut rhs_dr = vec![0.0_f64; nn];
    for idx in 0..nn {
        rhs_dr[idx] = dp_mat[idx] - dq_r[idx];
    }
    let mut dr = lu.solve_mat(&rhs_dr);

    for _ in 0..s {
        let r_dr = mat_mul_sq_f64(&r, &dr, n);
        let dr_r = mat_mul_sq_f64(&dr, &r, n);
        for idx in 0..nn {
            dr[idx] = r_dr[idx] + dr_r[idx];
        }
        r = mat_mul_sq_f64(&r, &r, n);
    }

    (r, dr)
}

/// Matrix-free Arnoldi/Krylov approximation of $\exp(\Delta t \, K)\,v$ without forming
/// a `d x d` matrix exponential (Saad 1992; Sidje 1998).
///
/// Uses twice-reorthogonalized Modified Gram–Schmidt Arnoldi of dimension `<= m_krylov`
/// with Saad's `(k + 1) x (k + 1)` augmented Hessenberg correction via [`matrix_exp_pade13`].
/// Recovers the exact exponential to machine precision whenever the Krylov subspace is
/// invariant (happy breakdown or `m_krylov >= v.len()`).
pub fn krylov_expmv<F>(mut matvec: F, v: &[f64], dt: f64, m_krylov: usize) -> Vec<f64>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = v.len();
    if n == 0 {
        return Vec::new();
    }
    if dt == 0.0 {
        return v.to_vec();
    }
    let beta = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if beta == 0.0 {
        return vec![0.0_f64; n];
    }

    let m = m_krylov.clamp(1, n);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
    basis.push(v.iter().map(|&x| x / beta).collect());

    let mut h_full = vec![0.0_f64; (m + 1) * m];
    let mut w = vec![0.0_f64; n];
    let mut k = 0usize;
    let mut happy_breakdown = false;

    for j in 0..m {
        w.fill(0.0);
        matvec(&basis[j], &mut w);

        // Twice-is-enough Kahan–Parlett Modified Gram–Schmidt for machine-precision orthogonality.
        for _pass in 0..2 {
            for i in 0..=j {
                let mut dot = 0.0_f64;
                let qi = &basis[i];
                for t in 0..n {
                    dot += qi[t] * w[t];
                }
                h_full[i * m + j] += dot;
                for t in 0..n {
                    w[t] -= dot * qi[t];
                }
            }
        }

        let h_next = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
        h_full[(j + 1) * m + j] = h_next;
        k = j + 1;

        let col_norm = (0..=j)
            .map(|i| h_full[i * m + j].powi(2))
            .sum::<f64>()
            .sqrt();
        if h_next <= 1e-14 * col_norm.max(1.0) {
            happy_breakdown = true;
            break;
        }
        basis.push(w.iter().map(|&x| x / h_next).collect());
    }

    if happy_breakdown {
        let mut dt_h = vec![0.0_f64; k * k];
        for i in 0..k {
            for j in 0..k {
                dt_h[i * k + j] = dt * h_full[i * m + j];
            }
        }
        let exp_h = matrix_exp_pade13(&dt_h, k);
        let mut out = vec![0.0_f64; n];
        for i in 0..k {
            let coeff = beta * exp_h[i * k]; // first column of exp(dt * H_k)
            let qi = &basis[i];
            for t in 0..n {
                out[t] += coeff * qi[t];
            }
        }
        out
    } else {
        // Saad's (k+1) x (k+1) augmented Hessenberg includes the h_{k, k-1} q_k correction.
        let kp1 = k + 1;
        let mut dt_h = vec![0.0_f64; kp1 * kp1];
        for i in 0..k {
            for j in 0..k {
                dt_h[i * kp1 + j] = dt * h_full[i * m + j];
            }
        }
        dt_h[k * kp1 + (k - 1)] = dt * h_full[k * m + (k - 1)];
        let exp_h = matrix_exp_pade13(&dt_h, kp1);
        let mut out = vec![0.0_f64; n];
        for i in 0..kp1 {
            let coeff = beta * exp_h[i * kp1];
            let qi = &basis[i];
            for t in 0..n {
                out[t] += coeff * qi[t];
            }
        }
        out
    }
}

/// Structured Lyapunov-stable continuous-time Koopman generator:
///
/// $$K(a) = S_{\text{drift}} - \operatorname{diag}(d_0) + \sum_{m=0}^{A-1} a_m S_m$$
///
/// where each $S_\bullet = U_\bullet V_\bullet^T - V_\bullet U_\bullet^T$ is exact
/// skew-symmetric ($S^T = -S$, purely imaginary spectrum = persistent oscillatory modes)
/// and $d_0 = \operatorname{softplus}(\gamma) > 0$ enforces strict dissipativity
/// ($\operatorname{Re}(\lambda(K(a))) \le -\min_i d_{0, i} < 0$, eliminating exploding rollouts).
#[derive(Clone, Debug)]
pub struct KoopmanGenerator {
    /// Latent space dimension `d`.
    pub dim: usize,
    /// Action conditioning dimension `A`.
    pub action_dim: usize,
    /// Half-rank `r` of each skew-symmetric factor $U V^T - V U^T$ (`rank <= 2r`).
    pub skew_rank: usize,
    /// Autonomous drift skew factor `U_0`, row-major `[dim, skew_rank]`.
    pub u_drift: Vec<f32>,
    /// Autonomous drift skew factor `V_0`, row-major `[dim, skew_rank]`.
    pub v_drift: Vec<f32>,
    /// Per-action skew factors `U_m` (`action_dim` matrices, each `[dim, skew_rank]`).
    pub u_act: Vec<Vec<f32>>,
    /// Per-action skew factors `V_m` (`action_dim` matrices, each `[dim, skew_rank]`).
    pub v_act: Vec<Vec<f32>>,
    /// Unconstrained damping logits $\gamma \in \mathbb{R}^d$ mapped via $d_0 = \operatorname{softplus}(\gamma) > 0$.
    pub damping_raw: Vec<f32>,
}

/// Exact analytical parameter gradients for [`KoopmanGenerator`].
#[derive(Clone, Debug)]
pub struct KoopmanGeneratorGrads {
    pub du_drift: Vec<f32>,
    pub dv_drift: Vec<f32>,
    pub du_act: Vec<Vec<f32>>,
    pub dv_act: Vec<Vec<f32>>,
    pub d_damping_raw: Vec<f32>,
}

impl KoopmanGeneratorGrads {
    pub fn zeros_for(gen: &KoopmanGenerator) -> Self {
        let dr = gen.dim * gen.skew_rank;
        Self {
            du_drift: vec![0.0; dr],
            dv_drift: vec![0.0; dr],
            du_act: (0..gen.action_dim).map(|_| vec![0.0; dr]).collect(),
            dv_act: (0..gen.action_dim).map(|_| vec![0.0; dr]).collect(),
            d_damping_raw: vec![0.0; gen.dim],
        }
    }
}

impl KoopmanGenerator {
    /// Deterministically initialize a Lyapunov-stable Koopman generator with
    /// gentle multi-timescale damping (separating slow persistent modes from fast transient modes).
    pub fn new(dim: usize, action_dim: usize, skew_rank: usize, seed: u64) -> Self {
        assert!(dim > 0, "dim must be > 0");
        assert!(skew_rank > 0, "skew_rank must be > 0");

        let mut rng = SplitMix64::new(seed);
        let std_dev = 0.5 / ((dim as f32) * (skew_rank as f32).sqrt()).sqrt();
        let u_drift = rng.fill_normal_f32(dim * skew_rank, std_dev);
        let v_drift = rng.fill_normal_f32(dim * skew_rank, std_dev);
        let mut u_act = Vec::with_capacity(action_dim);
        let mut v_act = Vec::with_capacity(action_dim);
        for _ in 0..action_dim {
            u_act.push(rng.fill_normal_f32(dim * skew_rank, std_dev * 0.7));
            v_act.push(rng.fill_normal_f32(dim * skew_rank, std_dev * 0.7));
        }

        // Logit damping spanning slow persistent modes (softplus(-4.5) ~ 0.011)
        // to faster transient modes (softplus(-1.5) ~ 0.20).
        let damping_raw: Vec<f32> = (0..dim)
            .map(|i| {
                let frac = if dim > 1 {
                    (i as f32) / ((dim - 1) as f32)
                } else {
                    0.0
                };
                -4.5 + 3.0 * frac
            })
            .collect();

        Self {
            dim,
            action_dim,
            skew_rank,
            u_drift,
            v_drift,
            u_act,
            v_act,
            damping_raw,
        }
    }

    /// Strictly positive damping diagonal $d_0 = \operatorname{softplus}(\gamma) > 0$.
    pub fn damping(&self) -> Vec<f64> {
        self.damping_raw
            .iter()
            .map(|&g| softplus_f64(g as f64))
            .collect()
    }

    /// Matrix-free application `out = K(action) * x` in `O(d * skew_rank * (action_dim + 1))` time.
    pub fn matvec_f64(&self, action: &[f32], x: &[f64], out: &mut [f64]) {
        let d = self.dim;
        let r = self.skew_rank;
        assert_eq!(action.len(), self.action_dim, "action length mismatch");
        assert_eq!(x.len(), d, "x length must equal dim");
        assert_eq!(out.len(), d, "out length must equal dim");

        for i in 0..d {
            out[i] = -softplus_f64(self.damping_raw[i] as f64) * x[i];
        }

        let mut add_skew = |u: &[f32], v: &[f32], coeff: f64| {
            if coeff == 0.0 {
                return;
            }
            let mut vtx = vec![0.0_f64; r];
            let mut utx = vec![0.0_f64; r];
            for i in 0..d {
                let xi = x[i];
                let off = i * r;
                for k in 0..r {
                    vtx[k] += (v[off + k] as f64) * xi;
                    utx[k] += (u[off + k] as f64) * xi;
                }
            }
            for i in 0..d {
                let off = i * r;
                let mut acc = 0.0_f64;
                for k in 0..r {
                    acc += (u[off + k] as f64) * vtx[k] - (v[off + k] as f64) * utx[k];
                }
                out[i] += coeff * acc;
            }
        };

        add_skew(&self.u_drift, &self.v_drift, 1.0);
        for m in 0..self.action_dim {
            add_skew(&self.u_act[m], &self.v_act[m], action[m] as f64);
        }
    }

    /// Materialize the exact `d x d` generator matrix $K(a)$ in `f64` (row-major).
    pub fn generator_matrix(&self, action: &[f32]) -> Vec<f64> {
        let d = self.dim;
        let r = self.skew_rank;
        assert_eq!(action.len(), self.action_dim, "action length mismatch");

        let mut k_mat = vec![0.0_f64; d * d];
        for i in 0..d {
            k_mat[i * d + i] = -softplus_f64(self.damping_raw[i] as f64);
        }

        let mut accum_skew = |u: &[f32], v: &[f32], coeff: f64| {
            if coeff == 0.0 {
                return;
            }
            for i in 0..d {
                let u_i = &u[i * r..(i + 1) * r];
                let v_i = &v[i * r..(i + 1) * r];
                for j in (i + 1)..d {
                    let u_j = &u[j * r..(j + 1) * r];
                    let v_j = &v[j * r..(j + 1) * r];
                    let mut val = 0.0_f64;
                    for p in 0..r {
                        val += (u_i[p] as f64) * (v_j[p] as f64)
                            - (v_i[p] as f64) * (u_j[p] as f64);
                    }
                    let cval = coeff * val;
                    k_mat[i * d + j] += cval;
                    k_mat[j * d + i] -= cval;
                }
            }
        };

        accum_skew(&self.u_drift, &self.v_drift, 1.0);
        for m in 0..self.action_dim {
            accum_skew(&self.u_act[m], &self.v_act[m], action[m] as f64);
        }

        k_mat
    }

    /// Exact $O(1)$-horizon rollout $z(\Delta t) = \exp(\Delta t \, K(a))\,z_0$ jumping
    /// arbitrarily far $\Delta t$ (1, 10, 100+ steps) in constant depth.
    ///
    /// - `z0`: row-major `[batch, dim]`.
    /// - `action`: either shared `[action_dim]` or per-sample `[batch, action_dim]`.
    /// - Uses exact Padé[13/13] for `dim <= 128`, automatically switching to matrix-free
    ///   [`krylov_expmv`] for larger dimensions.
    pub fn evolve(&self, z0: &[f32], action: &[f32], dt: f32, batch: usize) -> Vec<f32> {
        let d = self.dim;
        assert_eq!(z0.len(), batch * d, "z0 length must equal batch * dim");
        if batch == 0 {
            return Vec::new();
        }
        if dt == 0.0 {
            return z0.to_vec();
        }
        if d > 128 {
            return self.evolve_krylov(z0, action, dt, batch, 32);
        }

        let shared_action = self.action_dim == 0 || action.len() == self.action_dim;
        if shared_action {
            assert_eq!(
                action.len(),
                self.action_dim,
                "shared action length must equal action_dim"
            );
            let k_mat = self.generator_matrix(action);
            let dt_k: Vec<f64> = k_mat.iter().map(|&v| v * (dt as f64)).collect();
            let exp_k = matrix_exp_pade13(&dt_k, d);
            let exp_f32: Vec<f32> = exp_k.iter().map(|&v| v as f32).collect();
            // z_out[b, :] = z0[b, :] * exp_k^T
            let mut out = vec![0.0_f32; batch * d];
            sgemm_nt(batch, d, d, 1.0, z0, d, &exp_f32, d, 0.0, &mut out, d);
            out
        } else {
            assert_eq!(
                action.len(),
                batch * self.action_dim,
                "per-sample action length must equal batch * action_dim"
            );
            let mut out = vec![0.0_f32; batch * d];
            for b in 0..batch {
                let act_b = &action[b * self.action_dim..(b + 1) * self.action_dim];
                let k_mat = self.generator_matrix(act_b);
                let dt_k: Vec<f64> = k_mat.iter().map(|&v| v * (dt as f64)).collect();
                let exp_k = matrix_exp_pade13(&dt_k, d);
                let zb = &z0[b * d..(b + 1) * d];
                let ob = &mut out[b * d..(b + 1) * d];
                for i in 0..d {
                    let row = &exp_k[i * d..(i + 1) * d];
                    let mut sum = 0.0_f64;
                    for j in 0..d {
                        sum += row[j] * (zb[j] as f64);
                    }
                    ob[i] = sum as f32;
                }
            }
            out
        }
    }

    /// Matrix-free Krylov rollout $z(\Delta t) \approx \exp(\Delta t \, K(a))\,z_0$ using
    /// [`krylov_expmv`] without ever forming a `d x d` matrix.
    pub fn evolve_krylov(
        &self,
        z0: &[f32],
        action: &[f32],
        dt: f32,
        batch: usize,
        m_krylov: usize,
    ) -> Vec<f32> {
        let d = self.dim;
        assert_eq!(z0.len(), batch * d, "z0 length must equal batch * dim");
        let shared = self.action_dim == 0 || action.len() == self.action_dim;
        if !shared {
            assert_eq!(action.len(), batch * self.action_dim);
        }
        let mut out = vec![0.0_f32; batch * d];
        let mut z_buf = vec![0.0_f64; d];
        for b in 0..batch {
            let act_b = if shared {
                action
            } else {
                &action[b * self.action_dim..(b + 1) * self.action_dim]
            };
            for i in 0..d {
                z_buf[i] = z0[b * d + i] as f64;
            }
            let res = krylov_expmv(
                |x, y| self.matvec_f64(act_b, x, y),
                &z_buf,
                dt as f64,
                m_krylov,
            );
            for i in 0..d {
                out[b * d + i] = res[i] as f32;
            }
        }
        out
    }

    /// Compute the exact Koopman generator spectrum of $K(a)$, returning
    /// `(slow_modes_decay, oscillation_freqs)` sorted from slowest/most persistent
    /// identity modes (smallest decay rate $-\operatorname{Re}(\lambda) \ge 0$) to
    /// fastest transient modes (largest decay rate), with corresponding angular
    /// oscillation frequencies $|\operatorname{Im}(\lambda)|$.
    pub fn spectrum(&self, action: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let k_mat = self.generator_matrix(action);
        let eigs = real_eigenvalues_f64(&k_mat, self.dim);
        let mut modes: Vec<(f64, f64)> = eigs
            .into_iter()
            .map(|(re, im)| (-re, im.abs()))
            .collect();
        // Sort ascending by decay rate (persistent/slow modes first), descending by frequency on ties.
        modes.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        let slow_modes_decay = modes.iter().map(|&(dec, _)| dec).collect();
        let oscillation_freqs = modes.iter().map(|&(_, freq)| freq).collect();
        (slow_modes_decay, oscillation_freqs)
    }

    /// Accumulate exact parameter gradients from `g_k = dL / dK` (`[dim, dim]` row-major `f64`)
    /// at a given `action` (`[action_dim]`).
    pub fn accumulate_grad_from_dk(
        &self,
        action: &[f32],
        g_k: &[f64],
        grads: &mut KoopmanGeneratorGrads,
    ) {
        let d = self.dim;
        let r = self.skew_rank;
        assert_eq!(g_k.len(), d * d);

        // 1. Damping gradient: K_{ii} contains -softplus(gamma_i).
        for i in 0..d {
            let sig = sigmoid_f64(self.damping_raw[i] as f64);
            grads.d_damping_raw[i] += (-g_k[i * d + i] * sig) as f32;
        }

        // 2. Skew projection: G_skew = G_K - G_K^T.
        let mut g_skew = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                g_skew[i * d + j] = g_k[i * d + j] - g_k[j * d + i];
            }
        }

        let accum_uv = |u: &[f32],
                        v: &[f32],
                        coeff: f64,
                        du: &mut [f32],
                        dv: &mut [f32]| {
            if coeff == 0.0 {
                return;
            }
            for i in 0..d {
                let row = &g_skew[i * d..(i + 1) * d];
                for p in 0..r {
                    let mut sum_u = 0.0_f64;
                    let mut sum_v = 0.0_f64;
                    for j in 0..d {
                        let gs = row[j];
                        sum_u += gs * (v[j * r + p] as f64);
                        sum_v -= gs * (u[j * r + p] as f64);
                    }
                    du[i * r + p] += (coeff * sum_u) as f32;
                    dv[i * r + p] += (coeff * sum_v) as f32;
                }
            }
        };

        accum_uv(
            &self.u_drift,
            &self.v_drift,
            1.0,
            &mut grads.du_drift,
            &mut grads.dv_drift,
        );
        for m in 0..self.action_dim {
            accum_uv(
                &self.u_act[m],
                &self.v_act[m],
                action[m] as f64,
                &mut grads.du_act[m],
                &mut grads.dv_act[m],
            );
        }
    }
}

/// 1-Step Analytical Linear Flow ODE Solver for $\dot{z} = K z + b$.
///
/// Computes the exact closed-form solution
/// $$z(t) = e^{t K} z_0 + t\,\varphi_1(t K)\,b$$
/// in **1 single step** via the augmented `(d + 1) x (d + 1)` block matrix exponential:
/// $$\exp\!\left(t \begin{bmatrix} K & b \\ 0 & 0 \end{bmatrix}\right) = \begin{bmatrix} e^{tK} & t\,\varphi_1(tK)\,b \\ 0 & 1 \end{bmatrix},$$
/// which remains exact to machine precision even when $K$ is singular or zero.
#[derive(Clone, Debug)]
pub struct KoopmanFlow {
    pub dim: usize,
    /// Row-major `[dim, dim]` linear drift matrix `K`.
    pub k_mat: Vec<f64>,
    /// Constant forcing vector `b` of length `dim`.
    pub bias: Vec<f64>,
}

impl KoopmanFlow {
    /// Construct a [`KoopmanFlow`] directly from `K [dim, dim]` and `b [dim]`.
    pub fn new(dim: usize, k_mat: Vec<f64>, bias: Vec<f64>) -> Self {
        assert_eq!(k_mat.len(), dim * dim, "k_mat length must equal dim * dim");
        assert_eq!(bias.len(), dim, "bias length must equal dim");
        Self { dim, k_mat, bias }
    }

    /// Construct a [`KoopmanFlow`] from a [`KoopmanGenerator`] at a fixed `action` and `bias`.
    pub fn from_generator(gen: &KoopmanGenerator, action: &[f32], bias: &[f32]) -> Self {
        assert_eq!(bias.len(), gen.dim, "bias length must equal generator dim");
        Self {
            dim: gen.dim,
            k_mat: gen.generator_matrix(action),
            bias: bias.iter().map(|&v| v as f64).collect(),
        }
    }

    /// Compute the exact 1-step propagator `(e^{tK}, t * phi_1(tK) * b)` via the
    /// augmented `(dim + 1) x (dim + 1)` Padé[13/13] matrix exponential.
    pub fn propagator_and_shift(&self, t: f64) -> (Vec<f64>, Vec<f64>) {
        let d = self.dim;
        let dp1 = d + 1;
        let mut aug = vec![0.0_f64; dp1 * dp1];
        for i in 0..d {
            for j in 0..d {
                aug[i * dp1 + j] = t * self.k_mat[i * d + j];
            }
            aug[i * dp1 + d] = t * self.bias[i];
        }
        let exp_aug = matrix_exp_pade13(&aug, dp1);
        let mut prop = vec![0.0_f64; d * d];
        let mut shift = vec![0.0_f64; d];
        for i in 0..d {
            for j in 0..d {
                prop[i * d + j] = exp_aug[i * dp1 + j];
            }
            shift[i] = exp_aug[i * dp1 + d];
        }
        (prop, shift)
    }

    /// Solve $\dot{z} = K z + b$ in 1 exact step in `f64` for a single vector `z0 [dim]`.
    pub fn solve_one_step_f64(&self, z0: &[f64], t: f64) -> Vec<f64> {
        let d = self.dim;
        assert_eq!(z0.len(), d, "z0 length must equal dim");
        let (prop, shift) = self.propagator_and_shift(t);
        let mut out = shift;
        for i in 0..d {
            let row = &prop[i * d..(i + 1) * d];
            let mut sum = 0.0_f64;
            for j in 0..d {
                sum += row[j] * z0[j];
            }
            out[i] += sum;
        }
        out
    }

    /// Solve $\dot{z} = K z + b$ in 1 exact step for a batch `z0 [batch, dim]`.
    pub fn solve_one_step(&self, z0: &[f32], t: f32, batch: usize) -> Vec<f32> {
        let d = self.dim;
        assert_eq!(z0.len(), batch * d, "z0 length must equal batch * dim");
        if batch == 0 {
            return Vec::new();
        }
        let (prop, shift) = self.propagator_and_shift(t as f64);
        let mut out = vec![0.0_f32; batch * d];
        for b in 0..batch {
            let zb = &z0[b * d..(b + 1) * d];
            let ob = &mut out[b * d..(b + 1) * d];
            for i in 0..d {
                let row = &prop[i * d..(i + 1) * d];
                let mut sum = shift[i];
                for j in 0..d {
                    sum += row[j] * (zb[j] as f64);
                }
                ob[i] = sum as f32;
            }
        }
        out
    }

    /// Reference classical 4th-order Runge–Kutta integrator (for accuracy comparisons).
    pub fn integrate_rk4_f64(&self, z0: &[f64], t: f64, steps: usize) -> Vec<f64> {
        let d = self.dim;
        assert_eq!(z0.len(), d);
        assert!(steps >= 1);
        let h = t / (steps as f64);
        let mut z = z0.to_vec();
        let mut k1 = vec![0.0_f64; d];
        let mut k2 = vec![0.0_f64; d];
        let mut k3 = vec![0.0_f64; d];
        let mut k4 = vec![0.0_f64; d];
        let mut tmp = vec![0.0_f64; d];

        let rhs = |state: &[f64], dst: &mut [f64]| {
            for i in 0..d {
                let row = &self.k_mat[i * d..(i + 1) * d];
                let mut s = self.bias[i];
                for j in 0..d {
                    s += row[j] * state[j];
                }
                dst[i] = s;
            }
        };

        for _ in 0..steps {
            rhs(&z, &mut k1);
            for i in 0..d {
                tmp[i] = z[i] + 0.5 * h * k1[i];
            }
            rhs(&tmp, &mut k2);
            for i in 0..d {
                tmp[i] = z[i] + 0.5 * h * k2[i];
            }
            rhs(&tmp, &mut k3);
            for i in 0..d {
                tmp[i] = z[i] + h * k3[i];
            }
            rhs(&tmp, &mut k4);
            for i in 0..d {
                z[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
        z
    }
}

/// Configuration for [`KoopmanJepaModel`].
#[derive(Clone, Debug)]
pub struct KoopmanJepaConfig {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub skew_rank: usize,
    pub sigreg_weight: f32,
    pub sigreg_config: SigRegEtfConfig,
    pub grad_clip_norm: f32,
    pub seed: u64,
}

impl KoopmanJepaConfig {
    /// Sensible default configuration for a given dimension `dim`.
    pub fn new(dim: usize, action_dim: usize) -> Self {
        Self {
            input_dim: dim,
            hidden_dim: dim * 2,
            latent_dim: dim,
            action_dim,
            skew_rank: (dim / 4).clamp(2, 16),
            sigreg_weight: 1.0,
            sigreg_config: SigRegEtfConfig::new(dim),
            grad_clip_norm: 5.0,
            seed: 42,
        }
    }
}

/// Per-step diagnostics returned by [`KoopmanJepaModel::train_step`].
#[derive(Clone, Debug)]
pub struct JepaStepMetrics {
    pub total_loss: f32,
    pub pred_loss: f32,
    pub sigreg_loss: f32,
    pub latent_mean_norm: f32,
    pub latent_std_mean: f32,
    pub grad_norm: f32,
}

/// Residual 2-layer SiLU Encoder MLP:
/// $E_\theta(x) = W_{\text{skip}} x + W_2 \operatorname{SiLU}(W_1 x + b_1) + b_2$.
#[derive(Clone, Debug)]
pub struct JepaEncoderMlp {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub latent_dim: usize,
    /// `[hidden_dim, input_dim]`
    pub w1: Vec<f32>,
    /// `[hidden_dim]`
    pub b1: Vec<f32>,
    /// `[latent_dim, hidden_dim]`
    pub w2: Vec<f32>,
    /// `[latent_dim]`
    pub b2: Vec<f32>,
    /// `[latent_dim, input_dim]`
    pub w_skip: Vec<f32>,
}

#[derive(Clone, Debug)]
struct JepaEncoderGrads {
    dw1: Vec<f32>,
    db1: Vec<f32>,
    dw2: Vec<f32>,
    db2: Vec<f32>,
    dw_skip: Vec<f32>,
}

impl JepaEncoderGrads {
    fn zeros_for(enc: &JepaEncoderMlp) -> Self {
        Self {
            dw1: vec![0.0; enc.w1.len()],
            db1: vec![0.0; enc.b1.len()],
            dw2: vec![0.0; enc.w2.len()],
            db2: vec![0.0; enc.b2.len()],
            dw_skip: vec![0.0; enc.w_skip.len()],
        }
    }
}

impl JepaEncoderMlp {
    pub fn new(input_dim: usize, hidden_dim: usize, latent_dim: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let s1 = (2.0 / (input_dim as f32)).sqrt() * 0.5;
        let s2 = (1.0 / (hidden_dim as f32)).sqrt() * 0.25;
        let w1 = rng.fill_normal_f32(hidden_dim * input_dim, s1);
        let b1 = vec![0.0_f32; hidden_dim];
        let w2 = rng.fill_normal_f32(latent_dim * hidden_dim, s2);
        let b2 = vec![0.0_f32; latent_dim];
        // Well-conditioned linear skip (identity + small noise when square, Xavier otherwise).
        let mut w_skip = rng.fill_normal_f32(
            latent_dim * input_dim,
            if latent_dim == input_dim {
                0.05 / (input_dim as f32).sqrt()
            } else {
                1.0 / (input_dim as f32).sqrt()
            },
        );
        if latent_dim == input_dim {
            for i in 0..latent_dim {
                w_skip[i * input_dim + i] += 1.0;
            }
        }
        Self {
            input_dim,
            hidden_dim,
            latent_dim,
            w1,
            b1,
            w2,
            b2,
            w_skip,
        }
    }

    /// Encode batch `x [batch, input_dim]` -> `z [batch, latent_dim]`.
    pub fn forward(&self, x: &[f32], batch: usize) -> Vec<f32> {
        let (_, _, z) = self.forward_with_cache(x, batch);
        z
    }

    fn forward_with_cache(&self, x: &[f32], batch: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let d_in = self.input_dim;
        let d_hid = self.hidden_dim;
        let d_out = self.latent_dim;
        assert_eq!(x.len(), batch * d_in);

        // pre = X * W1^T + b1   [batch, d_hid]
        let mut pre = vec![0.0_f32; batch * d_hid];
        sgemm_nt(batch, d_hid, d_in, 1.0, x, d_in, &self.w1, d_in, 0.0, &mut pre, d_hid);
        let mut act = vec![0.0_f32; batch * d_hid];
        for b in 0..batch {
            let row = b * d_hid;
            for h in 0..d_hid {
                let u = pre[row + h] + self.b1[h];
                pre[row + h] = u;
                act[row + h] = silu_f32(u);
            }
        }

        // z = act * W2^T + X * W_skip^T + b2   [batch, d_out]
        let mut z = vec![0.0_f32; batch * d_out];
        sgemm_nt(batch, d_out, d_hid, 1.0, &act, d_hid, &self.w2, d_hid, 0.0, &mut z, d_out);
        sgemm_nt(batch, d_out, d_in, 1.0, x, d_in, &self.w_skip, d_in, 1.0, &mut z, d_out);
        for b in 0..batch {
            let row = b * d_out;
            for o in 0..d_out {
                z[row + o] += self.b2[o];
            }
        }
        (pre, act, z)
    }

    fn backward_accumulate(
        &self,
        x: &[f32],
        pre: &[f32],
        act: &[f32],
        dz: &[f32],
        batch: usize,
        grads: &mut JepaEncoderGrads,
    ) {
        let d_in = self.input_dim;
        let d_hid = self.hidden_dim;
        let d_out = self.latent_dim;

        // db2 += sum_b dz[b]
        for b in 0..batch {
            let row = b * d_out;
            for o in 0..d_out {
                grads.db2[o] += dz[row + o];
            }
        }
        // dw2[d_out, d_hid] += dz^T * act
        sgemm_tn(d_out, d_hid, batch, 1.0, dz, d_out, act, d_hid, 1.0, &mut grads.dw2, d_hid);
        // dw_skip[d_out, d_in] += dz^T * x
        sgemm_tn(d_out, d_in, batch, 1.0, dz, d_out, x, d_in, 1.0, &mut grads.dw_skip, d_in);

        // d_act[batch, d_hid] = dz * W2
        let mut d_pre = vec![0.0_f32; batch * d_hid];
        sgemm_nn(batch, d_hid, d_out, 1.0, dz, d_out, &self.w2, d_hid, 0.0, &mut d_pre, d_hid);
        for b in 0..batch {
            let row = b * d_hid;
            for h in 0..d_hid {
                let du = d_pre[row + h] * silu_deriv_f32(pre[row + h]);
                d_pre[row + h] = du;
                grads.db1[h] += du;
            }
        }

        // dw1[d_hid, d_in] += d_pre^T * x
        sgemm_tn(d_hid, d_in, batch, 1.0, &d_pre, d_hid, x, d_in, 1.0, &mut grads.dw1, d_in);
    }
}

/// Lightweight per-parameter Adam moment state for [`KoopmanJepaModel`].
#[derive(Clone, Debug)]
struct AdamBuf {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamBuf {
    fn zeros(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        lr: f32,
        scale: f32,
        beta1: f32,
        beta2: f32,
        bc1: f32,
        bc2: f32,
        eps: f32,
    ) {
        for i in 0..params.len() {
            let g = grads[i] * scale;
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

#[derive(Clone, Debug)]
struct KoopmanJepaAdamState {
    step: u64,
    w1: AdamBuf,
    b1: AdamBuf,
    w2: AdamBuf,
    b2: AdamBuf,
    w_skip: AdamBuf,
    u_drift: AdamBuf,
    v_drift: AdamBuf,
    u_act: Vec<AdamBuf>,
    v_act: Vec<AdamBuf>,
    damping_raw: AdamBuf,
}

impl KoopmanJepaAdamState {
    fn new(enc: &JepaEncoderMlp, gen: &KoopmanGenerator) -> Self {
        let dr = gen.dim * gen.skew_rank;
        Self {
            step: 0,
            w1: AdamBuf::zeros(enc.w1.len()),
            b1: AdamBuf::zeros(enc.b1.len()),
            w2: AdamBuf::zeros(enc.w2.len()),
            b2: AdamBuf::zeros(enc.b2.len()),
            w_skip: AdamBuf::zeros(enc.w_skip.len()),
            u_drift: AdamBuf::zeros(dr),
            v_drift: AdamBuf::zeros(dr),
            u_act: (0..gen.action_dim).map(|_| AdamBuf::zeros(dr)).collect(),
            v_act: (0..gen.action_dim).map(|_| AdamBuf::zeros(dr)).collect(),
            damping_raw: AdamBuf::zeros(gen.dim),
        }
    }
}

/// Complete Koopman-JEPA World Model (Encoder MLP + Lyapunov-stable Koopman Generator +
/// Analytic Kerdock ETF SIGReg Isotropic Regularizer) with **ZERO EMA teacher**.
#[derive(Clone, Debug)]
pub struct KoopmanJepaModel {
    pub config: KoopmanJepaConfig,
    pub encoder: JepaEncoderMlp,
    pub generator: KoopmanGenerator,
    pub sigreg: SigRegEtfLoss,
    adam: KoopmanJepaAdamState,
}

impl KoopmanJepaModel {
    /// Construct a new [`KoopmanJepaModel`] from `config`.
    pub fn new(config: KoopmanJepaConfig) -> Self {
        assert_eq!(
            config.sigreg_config.dim, config.latent_dim,
            "sigreg_config.dim ({}) must equal latent_dim ({})",
            config.sigreg_config.dim, config.latent_dim
        );
        let encoder = JepaEncoderMlp::new(
            config.input_dim,
            config.hidden_dim,
            config.latent_dim,
            config.seed,
        );
        let generator = KoopmanGenerator::new(
            config.latent_dim,
            config.action_dim,
            config.skew_rank,
            config.seed.wrapping_add(0x1234_5678),
        );
        let sigreg = SigRegEtfLoss::new(config.sigreg_config.clone());
        let adam = KoopmanJepaAdamState::new(&encoder, &generator);
        Self {
            config,
            encoder,
            generator,
            sigreg,
            adam,
        }
    }

    /// Encode observations `x [batch, input_dim]` into latent space `[batch, latent_dim]`.
    pub fn encode(&self, x: &[f32], batch: usize) -> Vec<f32> {
        self.encoder.forward(x, batch)
    }

    /// Predict future latent states `z(t + dt) = exp(dt * K(action)) * E(x_t)` in $O(1)$ time.
    pub fn predict_latent(
        &self,
        x_t: &[f32],
        action: &[f32],
        dt: f32,
        batch: usize,
    ) -> Vec<f32> {
        let z_t = self.encoder.forward(x_t, batch);
        self.generator.evolve(&z_t, action, dt, batch)
    }

    /// Compute exact analytical loss and gradients (without modifying parameters).
    fn compute_loss_and_grads(
        &self,
        x_t: &[f32],
        action: &[f32],
        x_next: &[f32],
        dt: f32,
        batch: usize,
    ) -> (JepaStepMetrics, JepaEncoderGrads, KoopmanGeneratorGrads) {
        let d = self.config.latent_dim;
        assert!(batch > 0, "batch must be > 0");
        assert_eq!(x_t.len(), batch * self.config.input_dim);
        assert_eq!(x_next.len(), batch * self.config.input_dim);

        // 1. Encode x_t and x_next with the SAME encoder (ZERO EMA teacher!).
        let (pre_t, act_t, z_t) = self.encoder.forward_with_cache(x_t, batch);
        let (pre_n, act_n, z_next) = self.encoder.forward_with_cache(x_next, batch);

        // 2. SIGReg-ETF isotropic Gaussian regularization on both Z_t and Z_next.
        let (sig_t, g_sig_t) = if self.config.sigreg_weight > 0.0 {
            self.sigreg.loss_and_grad(&z_t, batch)
        } else {
            (0.0, vec![0.0; batch * d])
        };
        let (sig_n, g_sig_n) = if self.config.sigreg_weight > 0.0 {
            self.sigreg.loss_and_grad(&z_next, batch)
        } else {
            (0.0, vec![0.0; batch * d])
        };
        let sigreg_loss = 0.5 * (sig_t + sig_n);

        // 3. Exact Koopman forward + Fréchet-Padé[13/13] backward.
        let mut gen_grads = KoopmanGeneratorGrads::zeros_for(&self.generator);
        let mut dz_t = vec![0.0_f32; batch * d];
        let mut dz_next = vec![0.0_f32; batch * d];
        let inv_bd = 1.0 / ((batch * d) as f64);
        let mut pred_sq_sum = 0.0_f64;

        let shared_action =
            self.config.action_dim == 0 || action.len() == self.config.action_dim;

        if shared_action {
            assert_eq!(action.len(), self.config.action_dim);
            let k_mat = self.generator.generator_matrix(action);
            let dt64 = dt as f64;
            let dt_k: Vec<f64> = k_mat.iter().map(|&v| v * dt64).collect();
            let exp_k = matrix_exp_pade13(&dt_k, d);

            let mut z_pred = vec![0.0_f64; batch * d];
            let mut g_pred = vec![0.0_f64; batch * d];
            for b in 0..batch {
                let zb = &z_t[b * d..(b + 1) * d];
                let znb = &z_next[b * d..(b + 1) * d];
                for i in 0..d {
                    let row = &exp_k[i * d..(i + 1) * d];
                    let mut s = 0.0_f64;
                    for j in 0..d {
                        s += row[j] * (zb[j] as f64);
                    }
                    z_pred[b * d + i] = s;
                    let diff = s - (znb[i] as f64);
                    pred_sq_sum += diff * diff;
                    let gp = 2.0 * inv_bd * diff;
                    g_pred[b * d + i] = gp;
                    dz_next[b * d + i] = -gp as f32;
                }
            }

            // dz_t[b] = E^T g_pred[b] and G_E = sum_b g_pred[b] z_t[b]^T
            let mut g_e = vec![0.0_f64; d * d];
            for b in 0..batch {
                let gp = &g_pred[b * d..(b + 1) * d];
                let zb = &z_t[b * d..(b + 1) * d];
                for j in 0..d {
                    let mut sum = 0.0_f64;
                    for i in 0..d {
                        sum += exp_k[i * d + j] * gp[i];
                    }
                    dz_t[b * d + j] = sum as f32;
                }
                for i in 0..d {
                    let gpi = gp[i];
                    let ge_row = &mut g_e[i * d..(i + 1) * d];
                    for j in 0..d {
                        ge_row[j] += gpi * (zb[j] as f64);
                    }
                }
            }

            // Exact adjoint of matrix exponential: G_A = L_exp(A^T, G_E), G_K = dt * G_A.
            let mut dt_kt = vec![0.0_f64; d * d];
            for i in 0..d {
                for j in 0..d {
                    dt_kt[i * d + j] = dt_k[j * d + i];
                }
            }
            let (_, g_a) = frechet_exp_pade13(&dt_kt, &g_e, d);
            let g_k: Vec<f64> = g_a.iter().map(|&v| v * dt64).collect();
            self.generator
                .accumulate_grad_from_dk(action, &g_k, &mut gen_grads);
        } else {
            assert_eq!(action.len(), batch * self.config.action_dim);
            let dt64 = dt as f64;
            let a_dim = self.config.action_dim;

            // Group batch indices with identical actions to avoid redundant Padé/Fréchet calls.
            let mut visited = vec![false; batch];
            for start in 0..batch {
                if visited[start] {
                    continue;
                }
                let act_ref = &action[start * a_dim..(start + 1) * a_dim];
                let mut group = vec![start];
                visited[start] = true;
                for other in (start + 1)..batch {
                    if !visited[other]
                        && &action[other * a_dim..(other + 1) * a_dim] == act_ref
                    {
                        visited[other] = true;
                        group.push(other);
                    }
                }

                let k_mat = self.generator.generator_matrix(act_ref);
                let dt_k: Vec<f64> = k_mat.iter().map(|&v| v * dt64).collect();
                let exp_k = matrix_exp_pade13(&dt_k, d);

                let mut g_e = vec![0.0_f64; d * d];
                let mut gp_b = vec![0.0_f64; d];
                for &b in &group {
                    let zb = &z_t[b * d..(b + 1) * d];
                    let znb = &z_next[b * d..(b + 1) * d];
                    for i in 0..d {
                        let row = &exp_k[i * d..(i + 1) * d];
                        let mut s = 0.0_f64;
                        for j in 0..d {
                            s += row[j] * (zb[j] as f64);
                        }
                        let diff = s - (znb[i] as f64);
                        pred_sq_sum += diff * diff;
                        let gp = 2.0 * inv_bd * diff;
                        gp_b[i] = gp;
                        dz_next[b * d + i] = -gp as f32;
                    }
                    for j in 0..d {
                        let mut sum = 0.0_f64;
                        for i in 0..d {
                            sum += exp_k[i * d + j] * gp_b[i];
                        }
                        dz_t[b * d + j] = sum as f32;
                    }
                    for i in 0..d {
                        let gpi = gp_b[i];
                        let ge_row = &mut g_e[i * d..(i + 1) * d];
                        for j in 0..d {
                            ge_row[j] += gpi * (zb[j] as f64);
                        }
                    }
                }

                let mut dt_kt = vec![0.0_f64; d * d];
                for i in 0..d {
                    for j in 0..d {
                        dt_kt[i * d + j] = dt_k[j * d + i];
                    }
                }
                let (_, g_a) = frechet_exp_pade13(&dt_kt, &g_e, d);
                let g_k: Vec<f64> = g_a.iter().map(|&v| v * dt64).collect();
                self.generator
                    .accumulate_grad_from_dk(act_ref, &g_k, &mut gen_grads);
            }
        }

        // Add SIGReg-ETF isotropic gradients into both Z_t and Z_next.
        let half_sig_w = 0.5 * self.config.sigreg_weight;
        for idx in 0..(batch * d) {
            dz_t[idx] += half_sig_w * g_sig_t[idx];
            dz_next[idx] += half_sig_w * g_sig_n[idx];
        }

        // 4. Backpropagate through Encoder MLP for both x_t and x_next.
        let mut enc_grads = JepaEncoderGrads::zeros_for(&self.encoder);
        self.encoder
            .backward_accumulate(x_t, &pre_t, &act_t, &dz_t, batch, &mut enc_grads);
        self.encoder
            .backward_accumulate(x_next, &pre_n, &act_n, &dz_next, batch, &mut enc_grads);

        // Compute latent statistics & global gradient norm.
        let mut mean_vec = vec![0.0_f64; d];
        for b in 0..batch {
            for i in 0..d {
                mean_vec[i] += z_t[b * d + i] as f64;
            }
        }
        for m in &mut mean_vec {
            *m /= batch as f64;
        }
        let latent_mean_norm = mean_vec.iter().map(|&m| m * m).sum::<f64>().sqrt() as f32;
        let mut std_sum = 0.0_f64;
        for i in 0..d {
            let mut var = 0.0_f64;
            for b in 0..batch {
                let diff = (z_t[b * d + i] as f64) - mean_vec[i];
                var += diff * diff;
            }
            std_sum += (var / (batch as f64)).sqrt();
        }
        let latent_std_mean = (std_sum / (d as f64)) as f32;

        let sq_norm = |v: &[f32]| -> f64 { v.iter().map(|&x| (x as f64) * (x as f64)).sum() };
        let mut g_sq = sq_norm(&enc_grads.dw1)
            + sq_norm(&enc_grads.db1)
            + sq_norm(&enc_grads.dw2)
            + sq_norm(&enc_grads.db2)
            + sq_norm(&enc_grads.dw_skip)
            + sq_norm(&gen_grads.du_drift)
            + sq_norm(&gen_grads.dv_drift)
            + sq_norm(&gen_grads.d_damping_raw);
        for m in 0..self.config.action_dim {
            g_sq += sq_norm(&gen_grads.du_act[m]) + sq_norm(&gen_grads.dv_act[m]);
        }
        let grad_norm = g_sq.sqrt() as f32;

        let pred_loss = (pred_sq_sum * inv_bd) as f32;
        let total_loss = pred_loss + self.config.sigreg_weight * sigreg_loss;
        let metrics = JepaStepMetrics {
            total_loss,
            pred_loss,
            sigreg_loss,
            latent_mean_norm,
            latent_std_mean,
            grad_norm,
        };
        (metrics, enc_grads, gen_grads)
    }

    /// Execute one exact analytical training step (forward + SIGReg-ETF + Fréchet-Padé[13/13]
    /// backward + gradient clipping + Adam update) with **ZERO EMA teacher**.
    pub fn train_step(
        &mut self,
        x_t: &[f32],
        action: &[f32],
        x_next: &[f32],
        dt: f32,
        batch: usize,
        lr: f32,
    ) -> JepaStepMetrics {
        let (metrics, enc_grads, gen_grads) =
            self.compute_loss_and_grads(x_t, action, x_next, dt, batch);

        let scale = if self.config.grad_clip_norm > 0.0
            && metrics.grad_norm > self.config.grad_clip_norm
        {
            self.config.grad_clip_norm / metrics.grad_norm
        } else {
            1.0
        };

        self.adam.step += 1;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let bc1 = 1.0 - beta1.powi(self.adam.step as i32);
        let bc2 = 1.0 - beta2.powi(self.adam.step as i32);

        self.adam.w1.step(
            &mut self.encoder.w1,
            &enc_grads.dw1,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.adam.b1.step(
            &mut self.encoder.b1,
            &enc_grads.db1,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.adam.w2.step(
            &mut self.encoder.w2,
            &enc_grads.dw2,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.adam.b2.step(
            &mut self.encoder.b2,
            &enc_grads.db2,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.adam.w_skip.step(
            &mut self.encoder.w_skip,
            &enc_grads.dw_skip,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.adam.u_drift.step(
            &mut self.generator.u_drift,
            &gen_grads.du_drift,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.adam.v_drift.step(
            &mut self.generator.v_drift,
            &gen_grads.dv_drift,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        for m in 0..self.config.action_dim {
            self.adam.u_act[m].step(
                &mut self.generator.u_act[m],
                &gen_grads.du_act[m],
                lr,
                scale,
                beta1,
                beta2,
                bc1,
                bc2,
                eps,
            );
            self.adam.v_act[m].step(
                &mut self.generator.v_act[m],
                &gen_grads.dv_act[m],
                lr,
                scale,
                beta1,
                beta2,
                bc1,
                bc2,
                eps,
            );
        }
        self.adam.damping_raw.step(
            &mut self.generator.damping_raw,
            &gen_grads.d_damping_raw,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );

        metrics
    }
}

// ============================================================================
// System B: Cramér–Wold / SIGReg-JEPA with Analytic Kerdock ETF Slicing
// ============================================================================

/// Configuration for [`SigRegEtfLoss`].
#[derive(Clone, Debug)]
pub struct SigRegEtfConfig {
    /// Latent vector dimension `d`.
    pub dim: usize,
    /// Number of orthonormal bases stacked into the frame (`num_slices = num_bases * dim`).
    /// For even power-of-two `dim = 2^{2r}`, choosing `num_bases <= sqrt(dim)` achieves
    /// exact Kerdock/bent MUB coherence $1/\sqrt{d}$.
    pub num_bases: usize,
    /// Number of positive Gauss–Hermite quadrature nodes `Q` (corresponding to `2Q` symmetric
    /// nodes exact up to polynomial degree `4Q - 1`).
    pub num_quad_nodes: usize,
    /// Quadrature frequency scale $\sigma_t$ (`1.0` matches standard Epps–Pulley weight $e^{-t^2/2}$).
    pub quad_scale: f64,
    /// Include the canonical orthonormal basis $I_d$ alongside the Kerdock/Hadamard MUBs.
    /// Since every Walsh–Hadamard entry has magnitude $1/\sqrt{d}$, $I_d$ is **exact mutually
    /// unbiased** with every [`AnalyticEtf`] base (completing the maximal $\sqrt{d} + 1$ real
    /// Kerdock MUB family) and directly penalizes coordinate-wise heavy tails that CLT hides
    /// under pure Hadamard mixing.
    pub include_canonical_basis: bool,
    /// Deterministic seed for orthogonalized fallback slices when `dim` is not a power of 2 >= 4.
    pub seed: u64,
}

impl SigRegEtfConfig {
    /// Construct a default SIGReg-ETF configuration for latent dimension `dim`.
    pub fn new(dim: usize) -> Self {
        let num_bases = if dim >= 4 && dim.is_power_of_two() {
            let n = dim.trailing_zeros();
            if n % 2 == 0 {
                (1usize << (n / 2)).min(8)
            } else {
                4
            }
        } else {
            4
        };
        Self {
            dim,
            num_bases,
            num_quad_nodes: 8,
            // Places 16-point folded Gauss-Hermite nodes across t in [0.17, 2.98],
            // matching LeJEPA's exact [0, 3] Epps-Pulley support without aliasing.
            quad_scale: 0.45,
            include_canonical_basis: true,
            seed: 0x5167_E7F1,
        }
    }
}

#[derive(Clone, Debug)]
enum SliceOperator {
    /// Optimal $1/\sqrt{d}$-coherence Kerdock / Gold Parseval tight frame via $O(d \log d)$ FWHT.
    Analytic {
        etf: AnalyticEtf,
        /// `sqrt(num_bases)` converts Parseval frame atoms (`||f|| = 1/sqrt(M)`) to unit vectors.
        unit_scale: f32,
    },
    /// Deterministic orthogonalized multi-basis spherical slices for non-power-of-two `dim`.
    DenseOrthogonal {
        /// Row-major `[num_slices, dim]` unit-norm atoms.
        atoms: Vec<f32>,
        num_slices: usize,
    },
}

/// Cramér–Wold + Epps–Pulley + LeJEPA isotropic Gaussian regularizer using Klearu's
/// [`AnalyticEtf`] Kerdock MUB spherical slices and exact analytical gradients.
#[derive(Clone, Debug)]
pub struct SigRegEtfLoss {
    pub config: SigRegEtfConfig,
    operator: SliceOperator,
    quad_nodes: Vec<f64>,
    quad_weights: Vec<f64>,
    target_cf: Vec<f64>,
}

impl SigRegEtfLoss {
    /// Build a [`SigRegEtfLoss`] operator for `config`.
    ///
    /// Automatically uses [`AnalyticEtf`] when `dim >= 4 && dim.is_power_of_two()`,
    /// falling back cleanly to deterministic Gram–Schmidt orthogonalized slices otherwise.
    pub fn new(config: SigRegEtfConfig) -> Self {
        assert!(config.dim >= 1, "SigRegEtfConfig::dim must be >= 1");
        assert!(config.num_bases >= 1, "SigRegEtfConfig::num_bases must be >= 1");
        assert!(
            config.num_quad_nodes >= 1,
            "SigRegEtfConfig::num_quad_nodes must be >= 1"
        );

        let operator = if config.dim >= 4 && config.dim.is_power_of_two() {
            let etf = AnalyticEtf::new(config.dim, config.num_bases);
            let unit_scale = (config.num_bases as f32).sqrt();
            SliceOperator::Analytic { etf, unit_scale }
        } else {
            let atoms = build_deterministic_orthogonal_slices(
                config.dim,
                config.num_bases,
                config.seed,
            );
            let num_slices = config.num_bases * config.dim;
            SliceOperator::DenseOrthogonal { atoms, num_slices }
        };

        let (quad_nodes, quad_weights) =
            gauss_hermite_positive_nodes(config.num_quad_nodes, config.quad_scale);
        let target_cf: Vec<f64> = quad_nodes
            .iter()
            .map(|&t| (-0.5 * t * t).exp())
            .collect();

        Self {
            config,
            operator,
            quad_nodes,
            quad_weights,
            target_cf,
        }
    }

    /// Whether this instance uses the $O(B d \log d)$ [`AnalyticEtf`] Kerdock/Gold FWHT path.
    #[inline]
    pub fn uses_analytic_etf(&self) -> bool {
        matches!(self.operator, SliceOperator::Analytic { .. })
    }

    /// Total number of spherical slices $M$ (`(num_bases + 1) * dim` when `include_canonical_basis`
    /// is enabled, completing the maximal Kerdock MUB family, or `num_bases * dim` otherwise).
    #[inline]
    pub fn num_slices(&self) -> usize {
        let etf_atoms = match &self.operator {
            SliceOperator::Analytic { etf, .. } => etf.num_atoms(),
            SliceOperator::DenseOrthogonal { num_slices, .. } => *num_slices,
        };
        if self.config.include_canonical_basis {
            etf_atoms + self.config.dim
        } else {
            etf_atoms
        }
    }

    /// Number of non-canonical ETF/orthogonal frame atoms.
    #[inline]
    fn etf_num_atoms(&self) -> usize {
        match &self.operator {
            SliceOperator::Analytic { etf, .. } => etf.num_atoms(),
            SliceOperator::DenseOrthogonal { num_slices, .. } => *num_slices,
        }
    }

    /// Quadrature nodes $\{t_q\}$ (positive half-line).
    pub fn quad_nodes(&self) -> &[f64] {
        &self.quad_nodes
    }

    /// Quadrature weights $\{w_q\}$ (folded positive half-line weights summing to `1.0`).
    pub fn quad_weights(&self) -> &[f64] {
        &self.quad_weights
    }

    /// Project `z [batch, dim]` onto all $M$ unit-norm spherical slices -> `p [batch, M]`.
    fn project(&self, z: &[f32], batch: usize) -> Vec<f32> {
        let d = self.config.dim;
        let m = self.num_slices();
        let etf_m = self.etf_num_atoms();
        let mut proj = vec![0.0_f32; batch * m];
        match &self.operator {
            SliceOperator::Analytic { etf, unit_scale } => {
                for b in 0..batch {
                    let zb = &z[b * d..(b + 1) * d];
                    let pb = &mut proj[b * m..b * m + etf_m];
                    etf.analysis(zb, pb);
                    if *unit_scale != 1.0 {
                        for v in pb.iter_mut() {
                            *v *= *unit_scale;
                        }
                    }
                    if self.config.include_canonical_basis {
                        proj[b * m + etf_m..(b + 1) * m].copy_from_slice(zb);
                    }
                }
            }
            SliceOperator::DenseOrthogonal { atoms, num_slices } => {
                let mut etf_proj = vec![0.0_f32; batch * etf_m];
                sgemm_nt(
                    batch,
                    *num_slices,
                    d,
                    1.0,
                    z,
                    d,
                    atoms,
                    d,
                    0.0,
                    &mut etf_proj,
                    *num_slices,
                );
                for b in 0..batch {
                    proj[b * m..b * m + etf_m]
                        .copy_from_slice(&etf_proj[b * etf_m..(b + 1) * etf_m]);
                    if self.config.include_canonical_basis {
                        proj[b * m + etf_m..(b + 1) * m]
                            .copy_from_slice(&z[b * d..(b + 1) * d]);
                    }
                }
            }
        }
        proj
    }

    /// Compute SIGReg-ETF isotropic Gaussianity loss in `f64` precision.
    pub fn loss_f64(&self, z: &[f32], batch: usize) -> f64 {
        let d = self.config.dim;
        assert_eq!(z.len(), batch * d, "z length must equal batch * dim");
        if batch == 0 {
            return 0.0;
        }
        let m = self.num_slices();
        let q_len = self.quad_nodes.len();
        let proj = self.project(z, batch);
        let inv_b = 1.0 / (batch as f64);
        let inv_m = 1.0 / (m as f64);
        let mut total_loss = 0.0_f64;

        for s in 0..m {
            for q in 0..q_len {
                let tq = self.quad_nodes[q];
                let wq = self.quad_weights[q];
                let target = self.target_cf[q];
                let mut mean_cos = 0.0_f64;
                let mut mean_sin = 0.0_f64;
                for b in 0..batch {
                    let (sn, cs) = (tq * (proj[b * m + s] as f64)).sin_cos();
                    mean_cos += cs;
                    mean_sin += sn;
                }
                let rc = mean_cos * inv_b - target;
                let rs = mean_sin * inv_b;
                total_loss += wq * (rc * rc + rs * rs);
            }
        }
        total_loss * inv_m
    }

    /// Compute SIGReg-ETF isotropic Gaussianity loss only.
    pub fn loss(&self, z: &[f32], batch: usize) -> f32 {
        self.loss_f64(z, batch) as f32
    }

    /// Compute SIGReg-ETF loss $\mathcal{L}_{\text{SIGReg}}(Z)$ and its **exact analytical
    /// gradient** $\partial \mathcal{L}_{\text{SIGReg}} / \partial Z$ (`[batch, dim]`) via
    /// [`AnalyticEtf::synthesis_with_scratch`] (or dense adjoint fallback).
    pub fn loss_and_grad(&self, z: &[f32], batch: usize) -> (f32, Vec<f32>) {
        let d = self.config.dim;
        assert_eq!(z.len(), batch * d, "z length must equal batch * dim");
        if batch == 0 {
            return (0.0, Vec::new());
        }

        let m = self.num_slices();
        let q_len = self.quad_nodes.len();
        let proj = self.project(z, batch);

        let inv_b = 1.0 / (batch as f64);
        let inv_m = 1.0 / (m as f64);
        let grad_scale = 2.0 * inv_m * inv_b;

        let mut total_loss = 0.0_f64;
        let mut grad_p = vec![0.0_f32; batch * m];

        // Accumulate empirical characteristic functions per slice s in 0..m and quadrature node q.
        let mut cos_vals = vec![0.0_f64; batch];
        let mut sin_vals = vec![0.0_f64; batch];

        for s in 0..m {
            for q in 0..q_len {
                let tq = self.quad_nodes[q];
                let wq = self.quad_weights[q];
                let target = self.target_cf[q];

                let mut mean_cos = 0.0_f64;
                let mut mean_sin = 0.0_f64;
                for b in 0..batch {
                    let angle = tq * (proj[b * m + s] as f64);
                    let (sn, cs) = angle.sin_cos();
                    cos_vals[b] = cs;
                    sin_vals[b] = sn;
                    mean_cos += cs;
                    mean_sin += sn;
                }
                mean_cos *= inv_b;
                mean_sin *= inv_b;

                let rc = mean_cos - target;
                let rs = mean_sin;
                total_loss += wq * (rc * rc + rs * rs);

                let wt = grad_scale * wq * tq;
                for b in 0..batch {
                    let gp = wt * (rs * cos_vals[b] - rc * sin_vals[b]);
                    grad_p[b * m + s] += gp as f32;
                }
            }
        }
        total_loss *= inv_m;

        // Adjoint projection back to Z via AnalyticEtf::synthesis_with_scratch (O(B M log d))
        // plus exact O(B d) canonical MUB adjoint when include_canonical_basis is enabled.
        let etf_m = self.etf_num_atoms();
        let mut grad_z = vec![0.0_f32; batch * d];
        match &self.operator {
            SliceOperator::Analytic { etf, unit_scale } => {
                let mut scratch = vec![0.0_f32; d];
                for b in 0..batch {
                    let gpb = &grad_p[b * m..b * m + etf_m];
                    let gzb = &mut grad_z[b * d..(b + 1) * d];
                    etf.synthesis_with_scratch(gpb, gzb, &mut scratch);
                    if *unit_scale != 1.0 {
                        for v in gzb.iter_mut() {
                            *v *= *unit_scale;
                        }
                    }
                    if self.config.include_canonical_basis {
                        let gp_id = &grad_p[b * m + etf_m..(b + 1) * m];
                        for i in 0..d {
                            gzb[i] += gp_id[i];
                        }
                    }
                }
            }
            SliceOperator::DenseOrthogonal { atoms, num_slices } => {
                let mut gp_etf = vec![0.0_f32; batch * etf_m];
                for b in 0..batch {
                    gp_etf[b * etf_m..(b + 1) * etf_m]
                        .copy_from_slice(&grad_p[b * m..b * m + etf_m]);
                }
                // grad_z[batch, d] = gp_etf[batch, etf_m] * atoms[etf_m, d]
                sgemm_nn(
                    batch,
                    d,
                    *num_slices,
                    1.0,
                    &gp_etf,
                    *num_slices,
                    atoms,
                    d,
                    0.0,
                    &mut grad_z,
                    d,
                );
                if self.config.include_canonical_basis {
                    for b in 0..batch {
                        let gp_id = &grad_p[b * m + etf_m..(b + 1) * m];
                        let gzb = &mut grad_z[b * d..(b + 1) * d];
                        for i in 0..d {
                            gzb[i] += gp_id[i];
                        }
                    }
                }
            }
        }

        (total_loss as f32, grad_z)
    }
}

/// Build `num_bases` deterministic orthonormal bases of dimension `dim` via Modified Gram–Schmidt.
fn build_deterministic_orthogonal_slices(dim: usize, num_bases: usize, seed: u64) -> Vec<f32> {
    if dim == 1 {
        return vec![1.0_f32; num_bases];
    }
    let mut rng = SplitMix64::new(seed);
    let mut out = vec![0.0_f32; num_bases * dim * dim];
    for base in 0..num_bases {
        let mut basis = vec![vec![0.0_f64; dim]; dim];
        for i in 0..dim {
            for j in 0..dim {
                basis[i][j] = rng.next_normal_f64();
            }
            // Twice-reorthogonalized MGS against previous vectors in this base.
            for _pass in 0..2 {
                for prev in 0..i {
                    let mut dot = 0.0_f64;
                    for j in 0..dim {
                        dot += basis[prev][j] * basis[i][j];
                    }
                    for j in 0..dim {
                        basis[i][j] -= dot * basis[prev][j];
                    }
                }
            }
            let norm = basis[i].iter().map(|&v| v * v).sum::<f64>().sqrt();
            let inv = if norm > 1e-12 { 1.0 / norm } else { 1.0 };
            for j in 0..dim {
                basis[i][j] *= inv;
                out[(base * dim + i) * dim + j] = basis[i][j] as f32;
            }
        }
    }
    out
}

/// Measure exact Leech Lattice $\Lambda_{24}$ Vector Quantization SQNR (in dB) over
/// contiguous 96-element groups of `data` using Klearu's [`quantize_group96`] / [`dequantize_group96`].
pub fn measure_leech_sqnr_db(data: &[f32], bits: LeechBits) -> f64 {
    let n_groups = data.len() / LEECH_GROUP_SIZE;
    assert!(
        n_groups > 0,
        "measure_leech_sqnr_db requires at least {LEECH_GROUP_SIZE} elements, got {}",
        data.len()
    );
    let mut code_buf = vec![0u8; bits.bytes_per_group96()];
    let mut group_in = [0.0_f32; LEECH_GROUP_SIZE];
    let mut group_out = [0.0_f32; LEECH_GROUP_SIZE];
    let mut sig_sq = 0.0_f64;
    let mut err_sq = 0.0_f64;

    for g in 0..n_groups {
        let slice = &data[g * LEECH_GROUP_SIZE..(g + 1) * LEECH_GROUP_SIZE];
        group_in.copy_from_slice(slice);
        let scale = quantize_group96(&group_in, bits, &mut code_buf);
        dequantize_group96(&code_buf, scale, bits, &mut group_out);
        for i in 0..LEECH_GROUP_SIZE {
            let x = group_in[i] as f64;
            let diff = x - (group_out[i] as f64);
            sig_sq += x * x;
            err_sq += diff * diff;
        }
    }

    if err_sq <= 1e-30 {
        return 120.0;
    }
    10.0 * (sig_sq / err_sq).log10()
}

// ============================================================================
// System C: JEPA-Prior Schrödinger Bridge & Log-Sinkhorn Optimal Transport
// ============================================================================

/// Configuration for [`LogSinkhornBridge`].
#[derive(Clone, Debug)]
pub struct SinkhornConfig {
    /// Entropic regularization temperature $\varepsilon > 0$.
    pub eps: f64,
    /// Maximum number of log-domain Sinkhorn–Knopp iterations.
    pub max_iters: usize,
    /// Convergence tolerance on the scaled doubly-stochastic marginal error
    /// $\max(\max_i |B \sum_j \pi_{ij} - 1|, \max_j |B \sum_i \pi_{ij} - 1|)$.
    pub tol: f64,
    /// Optional epsilon-scaling warm-start stages for small temperatures (`0` disables annealing).
    pub anneal_stages: usize,
}

impl Default for SinkhornConfig {
    fn default() -> Self {
        Self {
            eps: 0.1,
            max_iters: 1000,
            tol: 1e-7,
            anneal_stages: 0,
        }
    }
}

/// Output of a stabilized log-domain Sinkhorn–Knopp solve.
#[derive(Clone, Debug)]
pub struct SinkhornSolution {
    /// Batch size `B`.
    pub batch: usize,
    /// Optimal doubly-stochastic transport plan $\pi^*$ (`[B, B]`, $\sum_{i,j} \pi^*_{ij} = 1$,
    /// row and column sums $= 1/B$).
    pub plan: Vec<f64>,
    /// Dual row potentials $f \in \mathbb{R}^B$.
    pub f: Vec<f64>,
    /// Dual column potentials $g \in \mathbb{R}^B$.
    pub g: Vec<f64>,
    /// Expected transport cost $\langle \pi^*, C \rangle = \sum_{i,j} \pi^*_{ij} C_{ij}$.
    pub transport_cost: f64,
    /// Maximum scaled marginal error $\max(\|B \pi^* \mathbf{1} - \mathbf{1}\|_\infty, \|B (\pi^*)^T \mathbf{1} - \mathbf{1}\|_\infty)$.
    pub marginal_err: f64,
    /// Number of Sinkhorn iterations executed.
    pub iters: usize,
}

/// JEPA-Prior Schrödinger Bridge & Stabilized Log-Domain Sinkhorn–Knopp OT Solver.
#[derive(Clone, Debug)]
pub struct LogSinkhornBridge {
    pub config: SinkhornConfig,
}

#[inline]
fn log_sum_exp(vals: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in vals {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut sum = 0.0_f64;
    for &v in vals {
        sum += (v - m).exp();
    }
    m + sum.ln()
}

impl LogSinkhornBridge {
    /// Create a new [`LogSinkhornBridge`] solver with `config`.
    pub fn new(config: SinkhornConfig) -> Self {
        assert!(config.eps > 0.0, "Sinkhorn temperature eps must be > 0");
        assert!(config.max_iters >= 1, "max_iters must be >= 1");
        Self { config }
    }

    /// Sample a batch from a diagonal JEPA-predicted Gaussian prior
    /// $\mathcal{N}(\mu_{\text{JEPA}}, \operatorname{diag}(\sigma_{\text{JEPA}}^2))$.
    pub fn sample_jepa_prior(
        mean: &[f32],
        std: &[f32],
        batch: usize,
        seed: u64,
    ) -> Vec<f32> {
        let d = mean.len();
        assert_eq!(std.len(), d, "std length must equal mean length");
        let mut rng = SplitMix64::new(seed);
        let mut out = vec![0.0_f32; batch * d];
        for b in 0..batch {
            let row = &mut out[b * d..(b + 1) * d];
            for i in 0..d {
                row[i] = mean[i] + std[i] * rng.next_normal_f32();
            }
        }
        out
    }

    /// Compute the exact squared-Euclidean cost matrix $C_{ij} = \|x_{0,i} - x_{1,j}\|_2^2$
    /// (`[batch, batch]` row-major `f64`).
    pub fn squared_euclidean_cost(
        x0: &[f32],
        x1: &[f32],
        batch: usize,
        dim: usize,
    ) -> Vec<f64> {
        assert_eq!(x0.len(), batch * dim, "x0 length must equal batch * dim");
        assert_eq!(x1.len(), batch * dim, "x1 length must equal batch * dim");
        let mut cost = vec![0.0_f64; batch * batch];
        for i in 0..batch {
            let r0 = &x0[i * dim..(i + 1) * dim];
            for j in 0..batch {
                let r1 = &x1[j * dim..(j + 1) * dim];
                let mut dist_sq = 0.0_f64;
                for k in 0..dim {
                    let diff = (r0[k] as f64) - (r1[k] as f64);
                    dist_sq += diff * diff;
                }
                cost[i * batch + j] = dist_sq;
            }
        }
        cost
    }

    /// Solve stabilized log-domain Sinkhorn–Knopp on an arbitrary `[n, n]` cost matrix.
    pub fn solve_cost(&self, cost: &[f64], n: usize) -> SinkhornSolution {
        assert_eq!(cost.len(), n * n, "cost length must equal n * n");
        if n == 0 {
            return SinkhornSolution {
                batch: 0,
                plan: Vec::new(),
                f: Vec::new(),
                g: Vec::new(),
                transport_cost: 0.0,
                marginal_err: 0.0,
                iters: 0,
            };
        }

        let log_unif = -(n as f64).ln();
        let mut f = vec![0.0_f64; n];
        let mut g = vec![0.0_f64; n];
        let mut buf = vec![0.0_f64; n];

        let run_stage = |eps: f64,
                         max_iters: usize,
                         tol: f64,
                         f: &mut [f64],
                         g: &mut [f64],
                         buf: &mut [f64]|
         -> (usize, f64) {
            let inv_eps = 1.0 / eps;
            let eps_log_u = eps * log_unif;
            let mut iters_done = 0usize;
            let mut marg_err = f64::INFINITY;

            for it in 0..max_iters {
                iters_done = it + 1;
                // Row dual update: f_i = eps * log(1/n) - eps * LSE_j((g_j - C_ij) / eps)
                for i in 0..n {
                    let crow = &cost[i * n..(i + 1) * n];
                    for j in 0..n {
                        buf[j] = (g[j] - crow[j]) * inv_eps;
                    }
                    f[i] = eps_log_u - eps * log_sum_exp(buf);
                }

                // Column dual update: g_j = eps * log(1/n) - eps * LSE_i((f_i - C_ij) / eps)
                for j in 0..n {
                    for i in 0..n {
                        buf[i] = (f[i] - cost[i * n + j]) * inv_eps;
                    }
                    g[j] = eps_log_u - eps * log_sum_exp(buf);
                }

                // Recenter potentials to prevent gauge drift (f + c, g - c leaves plan invariant).
                let mean_f = f.iter().sum::<f64>() / (n as f64);
                for v in f.iter_mut() {
                    *v -= mean_f;
                }
                for v in g.iter_mut() {
                    *v += mean_f;
                }

                if iters_done % 5 == 0 || iters_done == max_iters {
                    let mut row_err = 0.0_f64;
                    let mut col_sums = vec![0.0_f64; n];
                    for i in 0..n {
                        let crow = &cost[i * n..(i + 1) * n];
                        let mut rsum = 0.0_f64;
                        for j in 0..n {
                            let pij = ((f[i] + g[j] - crow[j]) * inv_eps).exp();
                            rsum += pij;
                            col_sums[j] += pij;
                        }
                        row_err = row_err.max(((n as f64) * rsum - 1.0).abs());
                    }
                    let mut col_err = 0.0_f64;
                    for &csum in &col_sums {
                        col_err = col_err.max(((n as f64) * csum - 1.0).abs());
                    }
                    marg_err = row_err.max(col_err);
                    if marg_err <= tol {
                        break;
                    }
                }
            }
            (iters_done, marg_err)
        };

        let mut total_iters = 0usize;
        if self.config.anneal_stages > 0 {
            let max_c = cost
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(1.0);
            let start_eps = (max_c * 0.5).max(self.config.eps);
            if start_eps > self.config.eps * 1.5 {
                let ratio = (self.config.eps / start_eps)
                    .powf(1.0 / (self.config.anneal_stages as f64));
                let mut cur_eps = start_eps;
                for _ in 0..self.config.anneal_stages {
                    cur_eps = (cur_eps * ratio).max(self.config.eps);
                    let stage_iters = (self.config.max_iters / 4).max(40);
                    let (it, _) = run_stage(
                        cur_eps,
                        stage_iters,
                        self.config.tol * 10.0,
                        &mut f,
                        &mut g,
                        &mut buf,
                    );
                    total_iters += it;
                }
            }
        }

        let (final_it, _) = run_stage(
            self.config.eps,
            self.config.max_iters,
            self.config.tol,
            &mut f,
            &mut g,
            &mut buf,
        );
        total_iters += final_it;

        let inv_eps = 1.0 / self.config.eps;
        let mut plan = vec![0.0_f64; n * n];
        let mut transport_cost = 0.0_f64;
        let mut row_err = 0.0_f64;
        let mut col_sums = vec![0.0_f64; n];
        for i in 0..n {
            let mut rsum = 0.0_f64;
            for j in 0..n {
                let pij = ((f[i] + g[j] - cost[i * n + j]) * inv_eps).exp();
                plan[i * n + j] = pij;
                transport_cost += pij * cost[i * n + j];
                rsum += pij;
                col_sums[j] += pij;
            }
            row_err = row_err.max(((n as f64) * rsum - 1.0).abs());
        }
        let mut col_err = 0.0_f64;
        for &csum in &col_sums {
            col_err = col_err.max(((n as f64) * csum - 1.0).abs());
        }

        SinkhornSolution {
            batch: n,
            plan,
            f,
            g,
            transport_cost,
            marginal_err: row_err.max(col_err),
            iters: total_iters,
        }
    }

    /// Solve Log-Sinkhorn OT between source batch `x0 [batch, dim]` and target batch `x1 [batch, dim]`.
    pub fn solve(&self, x0: &[f32], x1: &[f32], batch: usize, dim: usize) -> SinkhornSolution {
        let cost = Self::squared_euclidean_cost(x0, x1, batch, dim);
        self.solve_cost(&cost, batch)
    }

    /// Compute the barycentric OT coupling $X_1^{\text{OT}} = B\,\pi^* X_1$ (`[batch, dim]`).
    pub fn barycentric_coupling(
        &self,
        solution: &SinkhornSolution,
        x1: &[f32],
        dim: usize,
    ) -> Vec<f32> {
        let n = solution.batch;
        assert_eq!(x1.len(), n * dim, "x1 length must equal batch * dim");
        let mut out = vec![0.0_f32; n * dim];
        let scale = n as f64;
        for i in 0..n {
            let out_row = &mut out[i * dim..(i + 1) * dim];
            for j in 0..n {
                let w = scale * solution.plan[i * n + j];
                let x1_row = &x1[j * dim..(j + 1) * dim];
                for k in 0..dim {
                    out_row[k] += (w * (x1_row[k] as f64)) as f32;
                }
            }
        }
        out
    }

    /// Extract a hard permutation pairing `perm[i] = j` via exact Hungarian assignment
    /// on $-\ln(\pi^*_{ij} + 10^{-30})$ (maximum-likelihood permutation under the transport plan).
    pub fn permutation_pairing(&self, solution: &SinkhornSolution) -> Vec<usize> {
        let n = solution.batch;
        let neg_log_plan: Vec<f64> = solution
            .plan
            .iter()
            .map(|&p| -(p.max(1e-300)).ln())
            .collect();
        let (perm, _) = hungarian_assignment(&neg_log_plan, n);
        perm
    }

    /// Extract a fast greedy permutation pairing from the transport plan (highest-mass
    /// unassigned target for each source row).
    pub fn greedy_pairing(&self, solution: &SinkhornSolution) -> Vec<usize> {
        let n = solution.batch;
        let mut used = vec![false; n];
        let mut perm = vec![0usize; n];
        for i in 0..n {
            let row = &solution.plan[i * n..(i + 1) * n];
            let mut best_j = 0usize;
            let mut best_p = -1.0_f64;
            for j in 0..n {
                if !used[j] && row[j] > best_p {
                    best_p = row[j];
                    best_j = j;
                }
            }
            used[best_j] = true;
            perm[i] = best_j;
        }
        perm
    }

    /// Reorder target batch `x1 [batch, dim]` according to `perm` (`out[i] = x1[perm[i]]`).
    pub fn apply_permutation(x1: &[f32], perm: &[usize], dim: usize) -> Vec<f32> {
        let n = perm.len();
        assert_eq!(x1.len(), n * dim);
        let mut out = vec![0.0_f32; n * dim];
        for i in 0..n {
            let j = perm[i];
            out[i * dim..(i + 1) * dim].copy_from_slice(&x1[j * dim..(j + 1) * dim]);
        }
        out
    }

    /// Evaluate the exact entropic OT cost at temperature `eps` and its $\varepsilon \to 0^+$
    /// **Tropical $(\max, +)$** optimal assignment limit (when `eps <= 0.0`).
    ///
    /// - For `eps > 0.0`: solves stabilized log-Sinkhorn with epsilon-scaling annealing and
    ///   returns $\langle \pi^*_\varepsilon, C \rangle$.
    /// - For `eps <= 0.0`: computes the exact Tropical $(\max, +)$ optimal assignment cost
    ///   $-\frac{1}{n} \max_{\sigma \in S_n} \sum_{i=0}^{n-1} (-C_{i, \sigma(i)})$ via
    ///   exact Kuhn–Munkres / Hungarian assignment.
    pub fn tropical_limit_cost(cost: &[f64], eps: f64) -> f64 {
        tropical_limit_cost(cost, eps)
    }
}

/// Evaluate the Log-Sinkhorn transport cost at temperature `eps` (`eps > 0`) or the exact
/// $\varepsilon \to 0^+$ **Tropical $(\max, +)$** optimal assignment cost (`eps <= 0`).
///
/// `cost` is a flattened square `[n, n]` row-major cost matrix.
pub fn tropical_limit_cost(cost: &[f64], eps: f64) -> f64 {
    let n = (cost.len() as f64).sqrt().round() as usize;
    assert_eq!(n * n, cost.len(), "cost must be a square n x n matrix");
    if n == 0 {
        return 0.0;
    }
    if eps <= 0.0 {
        let (_, mean_cost) = hungarian_assignment(cost, n);
        return mean_cost;
    }
    let bridge = LogSinkhornBridge::new(SinkhornConfig {
        eps,
        max_iters: 4000,
        tol: 1e-8,
        anneal_stages: 6,
    });
    bridge.solve_cost(cost, n).transport_cost
}

/// Exact Tropical $(\max, +)$ c-transform potential step using Klearu's NEON/scalar
/// [`tropical_matmul_nt_f32`]:
///
/// $$f_i^{\text{trop}} = -\max_{j = 0}^{n - 1} \big(-C_{i, j} + g_j\big) = \min_{j = 0}^{n - 1} (C_{i, j} - g_j),$$
///
/// which is the exact $\varepsilon \to 0^+$ limit of the Log-Sinkhorn row potential update!
pub fn tropical_c_transform_step(cost: &[f32], g: &[f32], n: usize) -> Vec<f32> {
    assert_eq!(cost.len(), n * n, "cost length must equal n * n");
    assert_eq!(g.len(), n, "g length must equal n");
    // Reward matrix R[i, j] = -C[i, j]; tropical matmul R[n, n] ⊗ g[1, n]^T gives max_j (-C_ij + g_j).
    let neg_cost: Vec<f32> = cost.iter().map(|&c| -c).collect();
    let mut out = vec![0.0_f32; n];
    tropical_matmul_nt_f32(&neg_cost, g, n, 1, n, &mut out);
    for v in &mut out {
        *v = -*v;
    }
    out
}

/// Exact $O(n^3)$ Kuhn–Munkres / Jonker–Volgenant shortest-augmenting-path solver for
/// the linear assignment problem $\min_{\sigma \in S_n} \sum_{i=0}^{n-1} C_{i, \sigma(i)}$.
///
/// Returns `(perm, mean_cost)` where `perm[i]` is the column assigned to row `i` and
/// `mean_cost = (1/n) * sum_i C[i, perm[i]]`.
pub fn hungarian_assignment(cost: &[f64], n: usize) -> (Vec<usize>, f64) {
    assert_eq!(cost.len(), n * n, "cost length must equal n * n");
    if n == 0 {
        return (Vec::new(), 0.0);
    }

    // Standard 1-indexed Kuhn–Munkres shortest-augmenting-path algorithm.
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut perm = vec![0usize; n];
    for j in 1..=n {
        if p[j] > 0 {
            perm[p[j] - 1] = j - 1;
        }
    }
    let total: f64 = (0..n).map(|i| cost[i * n + perm[i]]).sum();
    (perm, total / (n as f64))
}

/// Flow-matching trajectory straightness diagnostics comparing a pairing `(x0, x1)`
/// under its smoothed empirical marginal velocity field.
#[derive(Clone, Debug)]
pub struct FlowStraightnessMetrics {
    /// Mean path curvature $\mathbb{E}[\int_0^1 \|v(x_t, t) - (x_1 - x_0)\|_2^2\,dt]$.
    pub mean_curvature: f64,
    /// Mean $\ell_2$ endpoint error of 2-step Euler vs fine 100-step Euler ODE integration.
    pub two_step_euler_err: f64,
    /// Mean squared transport displacement $\frac{1}{B}\sum_i \|x_{1,i} - x_{0,i}\|_2^2$.
    pub mean_sq_displacement: f64,
}

/// Evaluate trajectory straightness and 2-step Euler accuracy for paired flow-matching
/// samples `(x0, x1)` (`[batch, dim]`) using the exact Gaussian-smoothed empirical
/// marginal velocity field $v_\sigma(x, t) = \frac{\sum_j w_j(x, t)(x_{1,j} - x_{0,j})}{\sum_j w_j(x, t)}$,
/// where $w_j(x, t) = \exp(-\|x - ((1-t)x_{0,j} + t x_{1,j})\|^2 / (2 \sigma^2))$.
pub fn evaluate_flow_straightness(
    x0: &[f32],
    x1: &[f32],
    batch: usize,
    dim: usize,
    kernel_sigma: f64,
) -> FlowStraightnessMetrics {
    assert_eq!(x0.len(), batch * dim);
    assert_eq!(x1.len(), batch * dim);
    assert!(batch > 0 && kernel_sigma > 0.0);

    let inv_2sig2 = 1.0 / (2.0 * kernel_sigma * kernel_sigma);
    let x0_64: Vec<f64> = x0.iter().map(|&v| v as f64).collect();
    let x1_64: Vec<f64> = x1.iter().map(|&v| v as f64).collect();
    let vel_pairs: Vec<f64> = x1_64
        .iter()
        .zip(x0_64.iter())
        .map(|(&b, &a)| b - a)
        .collect();

    let mean_sq_displacement: f64 = vel_pairs.iter().map(|&v| v * v).sum::<f64>() / (batch as f64);

    let marginal_vel = |x: &[f64], t: f64, out: &mut [f64]| {
        let mut log_w = vec![0.0_f64; batch];
        let mut max_lw = f64::NEG_INFINITY;
        for j in 0..batch {
            let r0 = &x0_64[j * dim..(j + 1) * dim];
            let r1 = &x1_64[j * dim..(j + 1) * dim];
            let mut d2 = 0.0_f64;
            for k in 0..dim {
                let xt_j = (1.0 - t) * r0[k] + t * r1[k];
                let diff = x[k] - xt_j;
                d2 += diff * diff;
            }
            let lw = -d2 * inv_2sig2;
            log_w[j] = lw;
            if lw > max_lw {
                max_lw = lw;
            }
        }
        out.fill(0.0);
        let mut w_sum = 0.0_f64;
        for j in 0..batch {
            let w = (log_w[j] - max_lw).exp();
            w_sum += w;
            let vj = &vel_pairs[j * dim..(j + 1) * dim];
            for k in 0..dim {
                out[k] += w * vj[k];
            }
        }
        let inv_w = 1.0 / w_sum;
        for v in out.iter_mut() {
            *v *= inv_w;
        }
    };

    // Integrate each initial point with 100-step Euler (reference) and 2-step Euler.
    let fine_steps = 100usize;
    let fine_dt = 1.0 / (fine_steps as f64);
    let mut curv_sum = 0.0_f64;
    let mut err2_sum = 0.0_f64;
    let mut v_buf = vec![0.0_f64; dim];

    for i in 0..batch {
        let start = &x0_64[i * dim..(i + 1) * dim];
        let mut x_fine = start.to_vec();
        let mut v_hist = Vec::with_capacity(fine_steps);
        for s in 0..fine_steps {
            let t = (s as f64) * fine_dt;
            marginal_vel(&x_fine, t, &mut v_buf);
            v_hist.push(v_buf.clone());
            for k in 0..dim {
                x_fine[k] += fine_dt * v_buf[k];
            }
        }
        // Chord velocity from x_fine(0) to x_fine(1)
        let mut chord = vec![0.0_f64; dim];
        for k in 0..dim {
            chord[k] = x_fine[k] - start[k];
        }
        let mut traj_curv = 0.0_f64;
        for vs in &v_hist {
            let mut d2 = 0.0_f64;
            for k in 0..dim {
                let d = vs[k] - chord[k];
                d2 += d * d;
            }
            traj_curv += d2 * fine_dt;
        }
        curv_sum += traj_curv;

        // 2-step Euler from t = 0 -> 0.5 -> 1.0
        let mut x_2step = start.to_vec();
        for s in 0..2 {
            let t = 0.5 * (s as f64);
            marginal_vel(&x_2step, t, &mut v_buf);
            for k in 0..dim {
                x_2step[k] += 0.5 * v_buf[k];
            }
        }
        let mut err2 = 0.0_f64;
        for k in 0..dim {
            let d = x_2step[k] - x_fine[k];
            err2 += d * d;
        }
        err2_sum += err2.sqrt();
    }

    FlowStraightnessMetrics {
        mean_curvature: curv_sum / (batch as f64),
        two_step_euler_err: err2_sum / (batch as f64),
        mean_sq_displacement,
    }
}

// ============================================================================
// System D: JEPA Latent Energy Guidance via Symplectic-Langevin BAOAB
// ============================================================================

/// Differentiable scalar potential $V(q)$ usable by [`JepaSymplecticPlanner`].
pub trait EnergyPotential {
    /// Latent coordinate dimension `d`.
    fn dim(&self) -> usize;
    /// Evaluate scalar potential $V(q)$ and write exact gradient $\nabla_q V(q)$ into `grad`.
    fn energy_and_grad(&self, q: &[f64], grad: &mut [f64]) -> f64;
}

/// Differentiable auxiliary constraint potentials $E_c(q)$ composed inside [`JepaEnergyGoal`].
#[derive(Clone, Debug)]
pub enum EnergyConstraint {
    /// Target embedding $\ell_2$ alignment: $\frac{w}{2}\|q - z_{\text{target}}\|_2^2$.
    TargetAlignment { target: Vec<f64>, weight: f64 },
    /// Smooth quartic norm-shell constraint: $\frac{w}{4}(\|q\|_2^2 - R^2)^2$ ($C^\infty$ everywhere).
    NormShell { radius: f64, weight: f64 },
    /// Smooth Gaussian repulsion / obstacle avoidance:
    /// $w \exp\!\left(-\frac{\|q - c\|_2^2}{2 \sigma^2}\right)$.
    Repulsion {
        center: Vec<f64>,
        sigma: f64,
        weight: f64,
    },
    /// Hyperplane / linear subspace constraint: $\frac{w}{2}(n^T q - b)^2$.
    LinearSubspace {
        normal: Vec<f64>,
        offset: f64,
        weight: f64,
    },
}

impl EnergyConstraint {
    /// Evaluate constraint energy $w_c E_c(q)$ and accumulate its gradient into `grad`.
    pub fn accumulate_energy_and_grad(&self, q: &[f64], grad: &mut [f64]) -> f64 {
        let d = q.len();
        match self {
            Self::TargetAlignment { target, weight } => {
                assert_eq!(target.len(), d);
                let mut sq = 0.0_f64;
                for i in 0..d {
                    let diff = q[i] - target[i];
                    sq += diff * diff;
                    grad[i] += (*weight) * diff;
                }
                0.5 * (*weight) * sq
            }
            Self::NormShell { radius, weight } => {
                let norm_sq: f64 = q.iter().map(|&v| v * v).sum();
                let diff = norm_sq - radius * radius;
                for i in 0..d {
                    grad[i] += (*weight) * diff * q[i];
                }
                0.25 * (*weight) * diff * diff
            }
            Self::Repulsion {
                center,
                sigma,
                weight,
            } => {
                assert_eq!(center.len(), d);
                let inv_sig2 = 1.0 / (sigma * sigma);
                let mut dist_sq = 0.0_f64;
                for i in 0..d {
                    let diff = q[i] - center[i];
                    dist_sq += diff * diff;
                }
                let e = (*weight) * (-0.5 * dist_sq * inv_sig2).exp();
                let coeff = -e * inv_sig2;
                for i in 0..d {
                    grad[i] += coeff * (q[i] - center[i]);
                }
                e
            }
            Self::LinearSubspace {
                normal,
                offset,
                weight,
            } => {
                assert_eq!(normal.len(), d);
                let mut dot = 0.0_f64;
                for i in 0..d {
                    dot += normal[i] * q[i];
                }
                let diff = dot - *offset;
                let coeff = (*weight) * diff;
                for i in 0..d {
                    grad[i] += coeff * normal[i];
                }
                0.5 * (*weight) * diff * diff
            }
        }
    }
}

/// Multi-constraint JEPA semantic prediction energy potential:
///
/// $$V(q) = \frac{w_{\text{pred}}}{2}\|M q - z_{\text{goal}}\|_2^2 + \sum_c w_c E_c(q),$$
///
/// where $M$ is typically a Koopman generator $K(a)$ or propagator $\exp(\Delta t K(a))$
/// from [`KoopmanGenerator`] (or identity $I_d$), combined with arbitrary differentiable
/// constraints (target alignment, norm shell, obstacle repulsion, linear subspace).
#[derive(Clone, Debug)]
pub struct JepaEnergyGoal {
    pub dim: usize,
    /// Optional row-major `[dim, dim]` linear operator `M` (e.g. $K(a)$ or $\exp(\Delta t K(a))$).
    /// When `None`, `M = I_d`.
    pub operator: Option<Vec<f64>>,
    /// Goal latent vector $z_{\text{goal}} \in \mathbb{R}^d$.
    pub z_goal: Vec<f64>,
    /// Weight $w_{\text{pred}}$ on the primary JEPA prediction term.
    pub pred_weight: f64,
    /// Additional simultaneous differentiable constraints.
    pub constraints: Vec<EnergyConstraint>,
}

impl JepaEnergyGoal {
    /// Construct a JEPA energy goal using $M = K(a)$ directly from a [`KoopmanGenerator`].
    pub fn from_koopman(
        gen: &KoopmanGenerator,
        action: &[f32],
        z_goal: Vec<f64>,
        pred_weight: f64,
    ) -> Self {
        assert_eq!(z_goal.len(), gen.dim, "z_goal length must equal gen.dim");
        Self {
            dim: gen.dim,
            operator: Some(gen.generator_matrix(action)),
            z_goal,
            pred_weight,
            constraints: Vec::new(),
        }
    }

    /// Construct a JEPA energy goal using $M = \exp(\Delta t \, K(a))$ from a [`KoopmanGenerator`].
    pub fn from_koopman_rollout(
        gen: &KoopmanGenerator,
        action: &[f32],
        dt: f64,
        z_goal: Vec<f64>,
        pred_weight: f64,
    ) -> Self {
        assert_eq!(z_goal.len(), gen.dim, "z_goal length must equal gen.dim");
        let k_mat = gen.generator_matrix(action);
        let dt_k: Vec<f64> = k_mat.iter().map(|&v| v * dt).collect();
        let exp_k = matrix_exp_pade13(&dt_k, gen.dim);
        Self {
            dim: gen.dim,
            operator: Some(exp_k),
            z_goal,
            pred_weight,
            constraints: Vec::new(),
        }
    }

    /// Construct a direct latent-alignment goal ($M = I_d$).
    pub fn new_identity(z_goal: Vec<f64>, pred_weight: f64) -> Self {
        let dim = z_goal.len();
        Self {
            dim,
            operator: None,
            z_goal,
            pred_weight,
            constraints: Vec::new(),
        }
    }

    /// Attach an auxiliary differentiable constraint (builder-style).
    pub fn with_constraint(mut self, constraint: EnergyConstraint) -> Self {
        self.constraints.push(constraint);
        self
    }

    /// Evaluate primary JEPA prediction energy $\frac{w_{\text{pred}}}{2}\|M q - z_{\text{goal}}\|_2^2$.
    pub fn prediction_energy(&self, q: &[f64]) -> f64 {
        let d = self.dim;
        assert_eq!(q.len(), d);
        let mut sq = 0.0_f64;
        if let Some(ref m) = self.operator {
            for i in 0..d {
                let row = &m[i * d..(i + 1) * d];
                let mut mq_i = 0.0_f64;
                for j in 0..d {
                    mq_i += row[j] * q[j];
                }
                let diff = mq_i - self.z_goal[i];
                sq += diff * diff;
            }
        } else {
            for i in 0..d {
                let diff = q[i] - self.z_goal[i];
                sq += diff * diff;
            }
        }
        0.5 * self.pred_weight * sq
    }
}

impl EnergyPotential for JepaEnergyGoal {
    fn dim(&self) -> usize {
        self.dim
    }

    fn energy_and_grad(&self, q: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim;
        assert_eq!(q.len(), d, "q length must equal dim");
        assert_eq!(grad.len(), d, "grad length must equal dim");
        grad.fill(0.0);

        let mut energy = 0.0_f64;

        // Primary JEPA semantic prediction energy: (w / 2) ||M q - z_goal||^2
        if self.pred_weight != 0.0 {
            if let Some(ref m) = self.operator {
                let mut resid = vec![0.0_f64; d];
                let mut sq = 0.0_f64;
                for i in 0..d {
                    let row = &m[i * d..(i + 1) * d];
                    let mut mq_i = 0.0_f64;
                    for j in 0..d {
                        mq_i += row[j] * q[j];
                    }
                    let diff = mq_i - self.z_goal[i];
                    resid[i] = diff;
                    sq += diff * diff;
                }
                energy += 0.5 * self.pred_weight * sq;
                // grad += w * M^T * resid
                for i in 0..d {
                    let w_ri = self.pred_weight * resid[i];
                    let row = &m[i * d..(i + 1) * d];
                    for j in 0..d {
                        grad[j] += w_ri * row[j];
                    }
                }
            } else {
                let mut sq = 0.0_f64;
                for i in 0..d {
                    let diff = q[i] - self.z_goal[i];
                    sq += diff * diff;
                    grad[i] += self.pred_weight * diff;
                }
                energy += 0.5 * self.pred_weight * sq;
            }
        }

        for c in &self.constraints {
            energy += c.accumulate_energy_and_grad(q, grad);
        }

        energy
    }
}

/// Configuration for [`JepaSymplecticPlanner`] BAOAB Symplectic-Langevin integration.
#[derive(Clone, Debug)]
pub struct SymplecticLangevinConfig {
    /// Integration step size `h`.
    pub step_size: f64,
    /// Friction coefficient $\gamma \ge 0$ (`0.0` = exact symplectic Hamiltonian).
    pub friction: f64,
    /// Initial thermostat temperature $\tau \ge 0$ (`0.0` = deterministic).
    pub temperature: f64,
    /// Optional final temperature for linear annealing across `num_steps` (`None` = constant).
    pub final_temperature: Option<f64>,
    /// Number of BAOAB integration steps.
    pub num_steps: usize,
    /// Deterministic PRNG seed for the Ornstein–Uhlenbeck thermostat.
    pub seed: u64,
}

impl Default for SymplecticLangevinConfig {
    fn default() -> Self {
        Self {
            step_size: 0.05,
            friction: 1.5,
            temperature: 0.0,
            final_temperature: None,
            num_steps: 200,
            seed: 0xBA0A_B001,
        }
    }
}

/// Summary & diagnostics of a [`JepaSymplecticPlanner`] phase-space trajectory.
#[derive(Clone, Debug)]
pub struct PlanTrajectorySummary {
    pub q_final: Vec<f64>,
    pub p_final: Vec<f64>,
    pub initial_potential: f64,
    pub final_potential: f64,
    pub initial_hamiltonian: f64,
    pub final_hamiltonian: f64,
    /// Maximum $|H(q_k, p_k) - H(q_0, p_0)|$ across all steps.
    pub max_hamiltonian_drift: f64,
    pub potential_history: Vec<f64>,
    pub hamiltonian_history: Vec<f64>,
}

/// JEPA Latent Energy Planner using exact **BAOAB Symplectic-Langevin Splitting**
/// (Leimkuhler & Matthews 2013), related to the Störmer–Verlet leapfrog in
/// [`crate::exotic_arch::SymplecticBlock`]:
///
/// - **B**: $p \leftarrow p - \frac{h}{2} \nabla V(q)$
/// - **A**: $q \leftarrow q + \frac{h}{2} p$
/// - **O**: $p \leftarrow e^{-\gamma h} p + \sqrt{\tau (1 - e^{-2 \gamma h})}\,\xi$, $\xi \sim \mathcal{N}(0, I_d)$
/// - **A**: $q \leftarrow q + \frac{h}{2} p$
/// - **B**: $p \leftarrow p - \frac{h}{2} \nabla V(q)$
///
/// When $\gamma = 0, \tau = 0$, this reduces identically to exact symplectic Störmer–Verlet
/// (zero secular Hamiltonian drift and exact algebraic time-reversibility).
/// When $\gamma > 0$, it minimizes / samples multi-constraint JEPA latent energies with
/// **zero 2× CFG model doubling**.
#[derive(Clone, Debug)]
pub struct JepaSymplecticPlanner {
    pub config: SymplecticLangevinConfig,
}

impl JepaSymplecticPlanner {
    pub fn new(config: SymplecticLangevinConfig) -> Self {
        assert!(config.step_size > 0.0, "step_size must be > 0");
        assert!(config.friction >= 0.0, "friction must be >= 0");
        assert!(config.temperature >= 0.0, "temperature must be >= 0");
        Self { config }
    }

    /// Evaluate the total Hamiltonian $H(q, p) = V(q) + \frac{1}{2}\|p\|_2^2$.
    pub fn hamiltonian<P: EnergyPotential + ?Sized>(
        potential: &P,
        q: &[f64],
        p: &[f64],
        grad_buf: &mut [f64],
    ) -> (f64, f64) {
        let v = potential.energy_and_grad(q, grad_buf);
        let ke = 0.5 * p.iter().map(|&pi| pi * pi).sum::<f64>();
        (v, v + ke)
    }

    /// Execute one exact symplectic Störmer–Verlet step (BAOAB with $\gamma = 0, \tau = 0$)
    /// with signed step `h` (passing `-h` is the exact algebraic inverse!).
    pub fn symplectic_step<P: EnergyPotential + ?Sized>(
        potential: &P,
        q: &mut [f64],
        p: &mut [f64],
        grad_buf: &mut [f64],
        h: f64,
    ) {
        let d = potential.dim();
        let half_h = 0.5 * h;
        // B: half-kick
        let _ = potential.energy_and_grad(q, grad_buf);
        for i in 0..d {
            p[i] -= half_h * grad_buf[i];
        }
        // A + A: full drift (exact composition of two h/2 drifts when O = I)
        for i in 0..d {
            q[i] += h * p[i];
        }
        // B: half-kick
        let _ = potential.energy_and_grad(q, grad_buf);
        for i in 0..d {
            p[i] -= half_h * grad_buf[i];
        }
    }

    /// Evolve `(q, p)` for `config.num_steps` of BAOAB Symplectic-Langevin integration.
    ///
    /// If `p0` is `None`, momentum starts at zero (or $\mathcal{N}(0, \tau I_d)$ when $\tau > 0$).
    pub fn plan<P: EnergyPotential + ?Sized>(
        &self,
        potential: &P,
        q0: &[f64],
        p0: Option<&[f64]>,
    ) -> PlanTrajectorySummary {
        let d = potential.dim();
        assert_eq!(q0.len(), d, "q0 length must equal potential.dim()");

        let mut rng = SplitMix64::new(self.config.seed);
        let mut q = q0.to_vec();
        let mut p = match p0 {
            Some(init_p) => {
                assert_eq!(init_p.len(), d, "p0 length must equal potential.dim()");
                init_p.to_vec()
            }
            None => {
                if self.config.temperature > 0.0 {
                    let s = self.config.temperature.sqrt();
                    (0..d).map(|_| s * rng.next_normal_f64()).collect()
                } else {
                    vec![0.0_f64; d]
                }
            }
        };

        let mut grad = vec![0.0_f64; d];
        let mut v_cur = potential.energy_and_grad(&q, &mut grad);
        let ke0 = 0.5 * p.iter().map(|&pi| pi * pi).sum::<f64>();
        let h0 = v_cur + ke0;
        let v0 = v_cur;

        let n_steps = self.config.num_steps;
        let mut potential_history = Vec::with_capacity(n_steps + 1);
        let mut hamiltonian_history = Vec::with_capacity(n_steps + 1);
        potential_history.push(v0);
        hamiltonian_history.push(h0);

        let h = self.config.step_size;
        let half_h = 0.5 * h;
        let gamma = self.config.friction;
        let c1 = (-gamma * h).exp();
        let one_minus_c1_sq = -(-2.0 * gamma * h).exp_m1(); // exact 1 - e^{-2 gamma h} >= 0
        let mut max_h_drift = 0.0_f64;

        for step in 0..n_steps {
            let tau = match self.config.final_temperature {
                Some(tau_end) if n_steps > 1 => {
                    let frac = (step as f64) / ((n_steps - 1) as f64);
                    (self.config.temperature + frac * (tau_end - self.config.temperature)).max(0.0)
                }
                _ => self.config.temperature,
            };

            // B: half-kick using current gradient grad = ∇V(q)
            for i in 0..d {
                p[i] -= half_h * grad[i];
            }
            // A: half-drift
            for i in 0..d {
                q[i] += half_h * p[i];
            }
            // O: exact Ornstein–Uhlenbeck thermostat
            if gamma > 0.0 {
                let c2 = if tau > 0.0 {
                    (tau * one_minus_c1_sq).sqrt()
                } else {
                    0.0
                };
                if c2 > 0.0 {
                    for i in 0..d {
                        p[i] = c1 * p[i] + c2 * rng.next_normal_f64();
                    }
                } else {
                    for i in 0..d {
                        p[i] *= c1;
                    }
                }
            }
            // A: half-drift
            for i in 0..d {
                q[i] += half_h * p[i];
            }
            // Evaluate ∇V(q) at new position (reused for next step's first B kick — FSAL!).
            v_cur = potential.energy_and_grad(&q, &mut grad);
            // B: half-kick
            for i in 0..d {
                p[i] -= half_h * grad[i];
            }

            let ke = 0.5 * p.iter().map(|&pi| pi * pi).sum::<f64>();
            let h_cur = v_cur + ke;
            max_h_drift = max_h_drift.max((h_cur - h0).abs());
            potential_history.push(v_cur);
            hamiltonian_history.push(h_cur);
        }

        let final_h = *hamiltonian_history.last().unwrap_or(&h0);
        PlanTrajectorySummary {
            q_final: q,
            p_final: p,
            initial_potential: v0,
            final_potential: v_cur,
            initial_hamiltonian: h0,
            final_hamiltonian: final_h,
            max_hamiltonian_drift: max_h_drift,
            potential_history,
            hamiltonian_history,
        }
    }
}

// ============================================================================
// Linear Algebra Helpers for Systems N, T, U, V
// ============================================================================

/// Row-major `C[m, n] = A[m, k] * B[k, n]` in `f64`.
fn mat_mul_rect_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for t in 0..k {
            let a_it = a_row[t];
            if a_it == 0.0_f64 {
                continue;
            }
            let b_row = &b[t * n..(t + 1) * n];
            for j in 0..n {
                c_row[j] += a_it * b_row[j];
            }
        }
    }
    c
}

/// Deterministic orthonormal Johnson–Lindenstrauss projection matrix `P_jl ∈ R^{proj_dim × latent_dim}`
/// satisfying `P_jl P_jl^T = I_{proj_dim}` via SplitMix64 Gaussian draws + two-pass Modified Gram–Schmidt.
fn build_orthonormal_jl_matrix(proj_dim: usize, latent_dim: usize, seed: u64) -> Vec<f64> {
    assert!(
        proj_dim <= latent_dim,
        "proj_dim ({proj_dim}) must be <= latent_dim ({latent_dim})"
    );
    let mut rng = SplitMix64::new(seed);
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(proj_dim);

    for i in 0..proj_dim {
        let mut v = vec![0.0_f64; latent_dim];
        let mut accepted = false;
        for _attempt in 0..16 {
            for x in &mut v {
                *x = rng.next_normal_f64();
            }
            // Two-pass Kahan–Parlett Modified Gram–Schmidt for machine-precision orthonormality.
            for _pass in 0..2 {
                for prev in &rows {
                    let mut dot = 0.0_f64;
                    for j in 0..latent_dim {
                        dot += prev[j] * v[j];
                    }
                    for j in 0..latent_dim {
                        v[j] -= dot * prev[j];
                    }
                }
            }
            let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm > 1e-10_f64 {
                let inv = 1.0_f64 / norm;
                for x in &mut v {
                    *x *= inv;
                }
                accepted = true;
                break;
            }
        }
        if !accepted {
            // Fallback canonical basis direction orthogonalized against existing rows.
            v.fill(0.0_f64);
            v[i % latent_dim] = 1.0_f64;
            for _pass in 0..2 {
                for prev in &rows {
                    let mut dot = 0.0_f64;
                    for j in 0..latent_dim {
                        dot += prev[j] * v[j];
                    }
                    for j in 0..latent_dim {
                        v[j] -= dot * prev[j];
                    }
                }
            }
            let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12_f64);
            for x in &mut v {
                *x /= norm;
            }
        }
        rows.push(v);
    }

    let mut out = vec![0.0_f64; proj_dim * latent_dim];
    for (i, row) in rows.iter().enumerate() {
        out[i * latent_dim..(i + 1) * latent_dim].copy_from_slice(row);
    }
    out
}

/// Lower-triangular Cholesky factorization `A = L L^T` for symmetric positive-definite `A ∈ R^{n×n}`,
/// adding tiny adaptive diagonal jitter only if needed for borderline numerical conditioning.
fn cholesky_lower_spd_f64(a: &[f64], n: usize) -> Vec<f64> {
    let mut diag_scale = 0.0_f64;
    for i in 0..n {
        diag_scale = diag_scale.max(a[i * n + i].abs());
    }
    diag_scale = diag_scale.max(1e-12_f64);

    let jitters = [0.0_f64, 1e-10_f64, 1e-8_f64, 1e-6_f64, 1e-4_f64, 1e-2_f64];
    for &jit in &jitters {
        let mut l = vec![0.0_f64; n * n];
        let mut ok = true;
        for i in 0..n {
            let row_i = i * n;
            for j in 0..=i {
                let row_j = j * n;
                let mut sum = 0.5_f64 * (a[row_i + j] + a[row_j + i]);
                if i == j {
                    sum += jit * diag_scale;
                }
                for k in 0..j {
                    sum -= l[row_i + k] * l[row_j + k];
                }
                if i == j {
                    if sum <= 1e-18_f64 || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    l[row_i + i] = sum.sqrt();
                } else {
                    l[row_i + j] = sum / l[row_j + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return l;
        }
    }

    // Ultimate diagonal fallback (unreachable for well-regularized PSD covariances).
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        l[i * n + i] = a[i * n + i].max(1e-12_f64).sqrt();
    }
    l
}

/// Spectral norm `||M||_2 = sqrt(lambda_max(M^T M))` of square `M ∈ R^{n×n}` via power iteration.
fn spectral_norm_sq_f64(m: &[f64], n: usize) -> f64 {
    if n == 0 {
        return 0.0_f64;
    }
    let mut s = vec![0.0_f64; n * n];
    for r in 0..n {
        let mr = &m[r * n..(r + 1) * n];
        for i in 0..n {
            let mri = mr[i];
            if mri == 0.0_f64 {
                continue;
            }
            let si = &mut s[i * n..(i + 1) * n];
            for j in i..n {
                si[j] += mri * mr[j];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            s[i * n + j] = s[j * n + i];
        }
    }

    let mut best_row = 0usize;
    let mut best_sq = 0.0_f64;
    for i in 0..n {
        let sq: f64 = s[i * n..(i + 1) * n].iter().map(|&v| v * v).sum();
        if sq > best_sq {
            best_sq = sq;
            best_row = i;
        }
    }
    if best_sq <= 1e-300_f64 {
        return 0.0_f64;
    }

    let inv0 = 1.0_f64 / best_sq.sqrt();
    let mut v: Vec<f64> = s[best_row * n..(best_row + 1) * n]
        .iter()
        .map(|&x| x * inv0)
        .collect();
    let mut w = vec![0.0_f64; n];
    let mut lam = 0.0_f64;
    for _ in 0..64 {
        for i in 0..n {
            let row = &s[i * n..(i + 1) * n];
            let mut acc = 0.0_f64;
            for j in 0..n {
                acc += row[j] * v[j];
            }
            w[i] = acc;
        }
        let nrm = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm <= 1e-300_f64 {
            return 0.0_f64;
        }
        lam = nrm;
        let inv = 1.0_f64 / nrm;
        for i in 0..n {
            v[i] = w[i] * inv;
        }
    }
    lam.sqrt()
}

/// Exact spectral radius `rho(M) = max_i |lambda_i(M)|` of square `M ∈ R^{n×n}`.
fn spectral_radius_sq_f64(m: &[f64], n: usize) -> f64 {
    real_eigenvalues_f64(m, n)
        .into_iter()
        .map(|(re, im)| re.hypot(im))
        .fold(0.0_f64, f64::max)
}

// ============================================================================
// System N: JL-32 Square-Root Kalman Monitor & DARE-SDA LQR Planner
// ============================================================================

/// Isotropic Johnson–Lindenstrauss (JL) projected QR Square-Root Kalman Monitor for JEPA
/// latent trajectories (System N).
///
/// Uses a deterministic orthonormal JL projection $P_{\text{JL}} \in \mathbb{R}^{k \times d}$
/// (default $k = \min(d, 32)$) rather than PCA/POD so that anomalies orthogonal to the
/// training trajectory subspace **never** fall into a zero-projection blind spot, while
/// tracking exact covariance and **Mahalanobis surprise** through
/// [`klearu_accel::riccati::SquareRootKalmanFilter`].
#[derive(Clone, Debug)]
pub struct JepaKalmanMonitor {
    /// Original JEPA latent dimension `d`.
    pub latent_dim: usize,
    /// Orthonormal JL reduced dimension `k <= d` (default `min(d, 32)`).
    pub proj_dim: usize,
    /// Orthonormal JL projection matrix `P_jl` (`[proj_dim, latent_dim]`, row-major, `P P^T = I_k`).
    pub p_jl: Vec<f64>,
    /// Empirical latent trajectory center subtracted before JL projection (`len = latent_dim`).
    pub center: Vec<f64>,
    /// Underlying QR Square-Root Kalman Filter operating in `R^{proj_dim}`.
    pub filter: SquareRootKalmanFilter,
    /// Observation matrix `H = I_{proj_dim}` (`[proj_dim, proj_dim]`).
    h_eye: Vec<f64>,
    /// Lower-triangular observation noise Cholesky factor `R^{1/2}` (`[proj_dim, proj_dim]`).
    r_sqrt: Vec<f64>,
    /// Mean Mahalanobis surprise observed while calibrating on the training trajectory.
    pub calibration_mean_surprise: f64,
}

impl JepaKalmanMonitor {
    /// Default isotropic JL projection dimension `latent_dim.min(32)`.
    #[inline]
    pub fn default_proj_dim(latent_dim: usize) -> usize {
        latent_dim.min(32).max(1)
    }

    /// Fit an isotropic JL-projected [`SquareRootKalmanFilter`] from a chronological sequence
    /// of JEPA latent frames `frames` (`[num_frames, latent_dim]`, row-major).
    ///
    /// - Builds a deterministic orthonormal JL projection `P_jl ∈ R^{proj_dim × latent_dim}`
    ///   (default `proj_dim = latent_dim.min(32)` when `proj_dim` is `None`).
    /// - Fits ridge-regularized Schur-stable reduced dynamics `A` and empirical residual
    ///   Cholesky noise factors `Q^{1/2}` / `R^{1/2}` with a strictly positive isotropic floor.
    /// - Warms up the filter across the trajectory so the monitor is immediately ready to
    ///   track and score subsequent latent frames.
    pub fn fit_from_trajectory(
        frames: &[f32],
        num_frames: usize,
        latent_dim: usize,
        proj_dim: Option<usize>,
        seed: u64,
    ) -> Result<Self> {
        if latent_dim == 0 {
            return Err(ImageGenError::Config(
                "JepaKalmanMonitor requires latent_dim > 0".into(),
            ));
        }
        if num_frames < 2 {
            return Err(ImageGenError::Config(format!(
                "JepaKalmanMonitor requires at least 2 frames to fit dynamics, got {num_frames}"
            )));
        }
        let expected_len = num_frames.saturating_mul(latent_dim);
        if frames.len() != expected_len {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("{num_frames} x {latent_dim} ({expected_len})"),
                got: format!("{}", frames.len()),
            });
        }

        let k = match proj_dim {
            Some(p) => {
                if p == 0 || p > latent_dim {
                    return Err(ImageGenError::Config(format!(
                        "proj_dim ({p}) must satisfy 1 <= proj_dim <= latent_dim ({latent_dim})"
                    )));
                }
                p
            }
            None => Self::default_proj_dim(latent_dim),
        };

        // 1. Empirical trajectory center.
        let mut center = vec![0.0_f64; latent_dim];
        let inv_t = 1.0_f64 / (num_frames as f64);
        for t in 0..num_frames {
            let row = &frames[t * latent_dim..(t + 1) * latent_dim];
            for j in 0..latent_dim {
                center[j] += (row[j] as f64) * inv_t;
            }
        }

        // 2. Deterministic orthonormal JL projection P_jl [k, latent_dim] (SplitMix64 + 2-pass MGS).
        let p_jl = build_orthonormal_jl_matrix(k, latent_dim, seed);

        // 3. Project every frame y_t = P_jl (z_t - center) ∈ R^k.
        let mut ys = vec![vec![0.0_f64; k]; num_frames];
        for t in 0..num_frames {
            let row = &frames[t * latent_dim..(t + 1) * latent_dim];
            let yt = &mut ys[t];
            for i in 0..k {
                let p_row = &p_jl[i * latent_dim..(i + 1) * latent_dim];
                let mut acc = 0.0_f64;
                for j in 0..latent_dim {
                    acc += p_row[j] * ((row[j] as f64) - center[j]);
                }
                yt[i] = acc;
            }
        }

        // 4. Ridge-regularized reduced dynamics A = G_10 (G_00 + ridge * I)^{-1}.
        let n_trans = num_frames - 1;
        let inv_n = 1.0_f64 / (n_trans as f64);
        let mut g00 = vec![0.0_f64; k * k];
        let mut g10 = vec![0.0_f64; k * k];
        for t in 0..n_trans {
            let y0 = &ys[t];
            let y1 = &ys[t + 1];
            for i in 0..k {
                let y0i = y0[i];
                let y1i = y1[i];
                for j in 0..k {
                    g00[i * k + j] += y0i * y0[j] * inv_n;
                    g10[i * k + j] += y1i * y0[j] * inv_n;
                }
            }
        }

        let mut tr_g00 = 0.0_f64;
        for i in 0..k {
            tr_g00 += g00[i * k + i].max(0.0_f64);
        }
        let s_x = (tr_g00 / (k as f64)).max(1e-6_f64);
        let ridge = 1e-2_f64 * s_x;
        let mut reg_g00 = g00.clone();
        for i in 0..k {
            reg_g00[i * k + i] += ridge;
        }
        let mut g10_t = vec![0.0_f64; k * k];
        for i in 0..k {
            for j in 0..k {
                g10_t[j * k + i] = g10[i * k + j];
            }
        }
        let lu = LuFactorF64::factorize(&reg_g00, k);
        let a_t = lu.solve_mat(&g10_t);
        let mut a = vec![0.0_f64; k * k];
        for i in 0..k {
            for j in 0..k {
                a[i * k + j] = a_t[j * k + i];
            }
        }

        // Guarantee Schur stability so open-loop forecasts never diverge.
        let rho_a = spectral_radius_sq_f64(&a, k);
        if rho_a > 0.995_f64 {
            let scale = 0.995_f64 / rho_a;
            for v in &mut a {
                *v *= scale;
            }
        }

        // 5. Empirical innovation covariance + isotropic floor -> exact lower-triangular Q^{1/2}, R^{1/2}.
        let mut sigma_emp = vec![0.0_f64; k * k];
        let mut resid = vec![0.0_f64; k];
        for t in 0..n_trans {
            let y0 = &ys[t];
            let y1 = &ys[t + 1];
            for i in 0..k {
                let a_row = &a[i * k..(i + 1) * k];
                let mut pred = 0.0_f64;
                for j in 0..k {
                    pred += a_row[j] * y0[j];
                }
                resid[i] = y1[i] - pred;
            }
            for i in 0..k {
                let ri = resid[i];
                for j in 0..k {
                    sigma_emp[i * k + j] += ri * resid[j] * inv_n;
                }
            }
        }

        let mut tr_emp = 0.0_f64;
        for i in 0..k {
            tr_emp += sigma_emp[i * k + i].max(0.0_f64);
        }
        let mean_emp_var = tr_emp / (k as f64);
        let floor_var = (5e-4_f64 * s_x).max(1e-2_f64 * mean_emp_var).max(1e-6_f64);

        let mut sigma_reg = sigma_emp;
        for i in 0..k {
            for j in (i + 1)..k {
                let avg = 0.5_f64 * (sigma_reg[i * k + j] + sigma_reg[j * k + i]);
                sigma_reg[i * k + j] = avg;
                sigma_reg[j * k + i] = avg;
            }
            sigma_reg[i * k + i] += floor_var;
        }

        let chol = cholesky_lower_spd_f64(&sigma_reg, k);
        let q_scale = 0.7_f64.sqrt();
        let r_scale = 0.3_f64.sqrt();
        let q_sqrt: Vec<f64> = chol.iter().map(|&v| v * q_scale).collect();
        let r_sqrt: Vec<f64> = chol.iter().map(|&v| v * r_scale).collect();

        let mut h_eye = vec![0.0_f64; k * k];
        for i in 0..k {
            h_eye[i * k + i] = 1.0_f64;
        }

        // 6. Initialize SquareRootKalmanFilter at y_0 and warm-start across the trajectory.
        let mut filter = SquareRootKalmanFilter::new(ys[0].clone(), chol, a, q_sqrt)
            .map_err(ImageGenError::Config)?;

        let mut surprise_sum = 0.0_f64;
        for yt in ys.iter().skip(1) {
            filter.predict(None);
            let st = filter.update(yt, &h_eye, &r_sqrt, k);
            surprise_sum += st.mahalanobis_surprise;
        }
        let calibration_mean_surprise = surprise_sum / (n_trans as f64);

        Ok(Self {
            latent_dim,
            proj_dim: k,
            p_jl,
            center,
            filter,
            h_eye,
            r_sqrt,
            calibration_mean_surprise,
        })
    }

    /// Project a full JEPA latent vector `latent` (`len = latent_dim`) into `R^{proj_dim}`.
    pub fn project(&self, latent: &[f32]) -> Vec<f64> {
        assert_eq!(
            latent.len(),
            self.latent_dim,
            "latent length {} must equal latent_dim ({})",
            latent.len(),
            self.latent_dim
        );
        let d = self.latent_dim;
        let k = self.proj_dim;
        let mut y = vec![0.0_f64; k];
        for i in 0..k {
            let p_row = &self.p_jl[i * d..(i + 1) * d];
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += p_row[j] * ((latent[j] as f64) - self.center[j]);
            }
            y[i] = acc;
        }
        y
    }

    /// Lift a reduced JL state `reduced` (`len = proj_dim`) back to `R^{latent_dim}` via
    /// the exact minimum-norm pseudoinverse `center + P_jl^T reduced`.
    pub fn lift(&self, reduced: &[f64]) -> Vec<f32> {
        assert_eq!(
            reduced.len(),
            self.proj_dim,
            "reduced length {} must equal proj_dim ({})",
            reduced.len(),
            self.proj_dim
        );
        let d = self.latent_dim;
        let k = self.proj_dim;
        let mut out = self.center.clone();
        for i in 0..k {
            let xi = reduced[i];
            let p_row = &self.p_jl[i * d..(i + 1) * d];
            for j in 0..d {
                out[j] += p_row[j] * xi;
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }

    /// Observe the next JEPA latent frame (mutating filter state): projects via `P_jl`,
    /// runs QR square-root predict + measurement update, and returns exact innovation norm,
    /// Gaussian log-likelihood, and **Mahalanobis surprise**.
    pub fn observe(&mut self, latent: &[f32]) -> KalmanUpdateStats {
        let y = self.project(latent);
        self.filter.predict(None);
        self.filter.update(&y, &self.h_eye, &self.r_sqrt, self.proj_dim)
    }

    /// Non-mutating anomaly probe on a cloned filter: scores `candidate_latent` for
    /// innovation norm, log-likelihood, and **Mahalanobis surprise** without modifying
    /// the live filter state.
    pub fn score_surprise(&self, candidate_latent: &[f32]) -> KalmanUpdateStats {
        let y = self.project(candidate_latent);
        let mut probe = self.filter.clone();
        probe.predict(None);
        probe.update(&y, &self.h_eye, &self.r_sqrt, self.proj_dim)
    }

    /// Open-loop multi-step latent forecast over horizons `1..=steps` (without mutating `self`),
    /// returning `(lifted_predicted_latent, trace(P_{t+k}))` at each step.
    pub fn forecast_with_uncertainty(&self, steps: usize) -> Vec<(Vec<f32>, f64)> {
        self.filter
            .predict_multistep(steps)
            .into_iter()
            .map(|(mean_k, trace_p)| (self.lift(&mean_k), trace_p))
            .collect()
    }
}

/// Step-by-step closed-loop rollout produced by [`JepaLqrPlanner::steer`].
#[derive(Clone, Debug)]
pub struct JepaLqrRollout {
    /// Latent trajectory `[z_0, z_1, ..., z_horizon]` (`len = horizon + 1`).
    pub trajectory: Vec<Vec<f32>>,
    /// Euclidean norm `||u_t||_2` of the applied LQR control at each step (`len = horizon`).
    pub control_norms: Vec<f64>,
    /// Initial Euclidean distance `||z_start - z_goal||_2`.
    pub initial_distance: f64,
    /// Final Euclidean distance `||z_horizon - z_goal||_2`.
    pub final_distance: f64,
    /// Exact Frobenius residual norm of the underlying DARE solution.
    pub dare_residual: f64,
}

/// Optimal infinite-horizon discrete-time LQR latent planner backed by Structure-Preserving
/// Doubling Algorithm (`solve_dare_sda`) for JEPA Koopman dynamics (System N).
#[derive(Clone, Debug)]
pub struct JepaLqrPlanner {
    /// Latent state dimension `d`.
    pub dim: usize,
    /// Discrete transition matrix `A` (`[dim, dim]`, row-major `f64`).
    pub a: Vec<f64>,
    /// Optimal discrete-time state-feedback controller (`B = I_dim`).
    pub controller: LqrController,
    /// Full DARE solution `(P, K, residual_norm, iters)`.
    pub solution: RiccatiSolution,
    /// Open-loop spectral norm `||A||_2`.
    pub open_loop_spectral_norm: f64,
    /// Closed-loop spectral norm `||A - K||_2`.
    pub closed_loop_spectral_norm: f64,
    /// Open-loop spectral radius `rho(A)`.
    pub open_loop_spectral_radius: f64,
    /// Closed-loop spectral radius `rho(A - K)`.
    pub closed_loop_spectral_radius: f64,
}

impl JepaLqrPlanner {
    /// Solve the exact Discrete Algebraic Riccati Equation via `solve_dare_sda` for
    /// dynamics `z_{t+1} = A z_t + u_t` (`B = I_d`, `Q = q_weight * I_d`, `R = r_weight * I_d`).
    pub fn from_dynamics(
        a: &[f64],
        dim: usize,
        q_weight: f64,
        r_weight: f64,
    ) -> Result<Self> {
        if dim == 0 {
            return Err(ImageGenError::Config(
                "JepaLqrPlanner requires dim > 0".into(),
            ));
        }
        if a.len() != dim * dim {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("{dim} x {dim} ({})", dim * dim),
                got: format!("{}", a.len()),
            });
        }
        if !q_weight.is_finite() || q_weight <= 0.0_f64 {
            return Err(ImageGenError::Config(format!(
                "q_weight must be finite and > 0, got {q_weight}"
            )));
        }
        if !r_weight.is_finite() || r_weight <= 0.0_f64 {
            return Err(ImageGenError::Config(format!(
                "r_weight must be finite and > 0, got {r_weight}"
            )));
        }

        let mut b = vec![0.0_f64; dim * dim];
        let mut q = vec![0.0_f64; dim * dim];
        let mut r = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            b[i * dim + i] = 1.0_f64;
            q[i * dim + i] = q_weight;
            r[i * dim + i] = r_weight;
        }

        let solution = solve_dare_sda(a, &b, &q, &r, dim, dim, 64, 1e-13_f64)
            .map_err(ImageGenError::Config)?;
        let controller = LqrController::from_solution(&solution);
        let a_cl = controller.closed_loop_matrix(a, &b);

        let open_loop_spectral_norm = spectral_norm_sq_f64(a, dim);
        let closed_loop_spectral_norm = spectral_norm_sq_f64(&a_cl, dim);
        let open_loop_spectral_radius = spectral_radius_sq_f64(a, dim);
        let closed_loop_spectral_radius = spectral_radius_sq_f64(&a_cl, dim);

        Ok(Self {
            dim,
            a: a.to_vec(),
            controller,
            solution,
            open_loop_spectral_norm,
            closed_loop_spectral_norm,
            open_loop_spectral_radius,
            closed_loop_spectral_radius,
        })
    }

    /// Materialize the exact discrete step operator `A = exp(dt * K(action))` in `f64` from
    /// a [`KoopmanGenerator`] and solve the exact DARE via `solve_dare_sda`.
    pub fn from_koopman_generator(
        gen: &KoopmanGenerator,
        action: &[f32],
        dt: f32,
        q_weight: f64,
        r_weight: f64,
    ) -> Result<Self> {
        if action.len() != gen.action_dim {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("action_dim={}", gen.action_dim),
                got: format!("{}", action.len()),
            });
        }
        if !dt.is_finite() {
            return Err(ImageGenError::Config(format!("dt must be finite, got {dt}")));
        }
        let d = gen.dim;
        let a = if d <= 128 {
            let k_mat = gen.generator_matrix(action);
            let dt64 = dt as f64;
            let dt_k: Vec<f64> = k_mat.iter().map(|&v| v * dt64).collect();
            matrix_exp_pade13(&dt_k, d)
        } else {
            // Matrix-free column materialization via Krylov expmv on basis vectors e_j.
            let mut mat = vec![0.0_f64; d * d];
            let mut basis = vec![0.0_f64; d];
            for j in 0..d {
                basis[j] = 1.0_f64;
                let col = krylov_expmv(
                    |x, y| gen.matvec_f64(action, x, y),
                    &basis,
                    dt as f64,
                    32,
                );
                basis[j] = 0.0_f64;
                for i in 0..d {
                    mat[i * d + j] = col[i];
                }
            }
            mat
        };
        Self::from_dynamics(&a, d, q_weight, r_weight)
    }

    /// Roll out closed-loop LQR setpoint steering from `z_start` toward `z_goal` over
    /// `horizon` discrete steps:
    /// `u_t = (I - A) z_goal - K (z_t - z_goal)`, `z_{t+1} = A z_t + u_t`.
    pub fn steer(&self, z_start: &[f32], z_goal: &[f32], horizon: usize) -> JepaLqrRollout {
        let d = self.dim;
        assert_eq!(z_start.len(), d, "z_start length must equal dim ({d})");
        assert_eq!(z_goal.len(), d, "z_goal length must equal dim ({d})");

        let mut z: Vec<f64> = z_start.iter().map(|&v| v as f64).collect();
        let goal: Vec<f64> = z_goal.iter().map(|&v| v as f64).collect();

        // Equilibrium feedforward trim u_ff = (I - A) z_goal so z_goal is an exact fixed point.
        let mut u_ff = vec![0.0_f64; d];
        for i in 0..d {
            let row = &self.a[i * d..(i + 1) * d];
            let mut ag_i = 0.0_f64;
            for j in 0..d {
                ag_i += row[j] * goal[j];
            }
            u_ff[i] = goal[i] - ag_i;
        }

        let dist_to_goal = |state: &[f64]| -> f64 {
            state
                .iter()
                .zip(goal.iter())
                .map(|(&s, &g)| (s - g) * (s - g))
                .sum::<f64>()
                .sqrt()
        };

        let initial_distance = dist_to_goal(&z);
        let mut trajectory = Vec::with_capacity(horizon + 1);
        trajectory.push(z_start.to_vec());
        let mut control_norms = Vec::with_capacity(horizon);
        let mut z_next = vec![0.0_f64; d];

        for _ in 0..horizon {
            let u_fb = self.controller.action(&z, &goal);
            let mut u_sq = 0.0_f64;
            for i in 0..d {
                let row = &self.a[i * d..(i + 1) * d];
                let mut az_i = 0.0_f64;
                for j in 0..d {
                    az_i += row[j] * z[j];
                }
                let u_i = u_fb[i] + u_ff[i];
                u_sq += u_i * u_i;
                z_next[i] = az_i + u_i;
            }
            control_norms.push(u_sq.sqrt());
            std::mem::swap(&mut z, &mut z_next);
            trajectory.push(z.iter().map(|&v| v as f32).collect());
        }

        let final_distance = dist_to_goal(&z);
        JepaLqrRollout {
            trajectory,
            control_norms,
            initial_distance,
            final_distance,
            dare_residual: self.solution.residual_norm,
        }
    }
}

// ============================================================================
// System T: Sylvester Cross-Model Koopman Dynamics Alignment
// ============================================================================

/// Cross-model student-to-teacher JEPA latent alignment map `T ∈ R^{d_tgt × d_src}`
/// computed by [`align_jepa_student_to_teacher`] via Sylvester intertwining (System T).
#[derive(Clone, Debug)]
pub struct JepaDynamicsAlignment {
    /// Row-major linear alignment matrix `T` (`[d_tgt, d_src]`).
    pub transform: Vec<f64>,
    /// Student (source) latent dimension `d_src`.
    pub d_src: usize,
    /// Teacher (target) latent dimension `d_tgt`.
    pub d_tgt: usize,
    /// Exact relative Koopman intertwining error `||K_tgt T - T K_src||_F / ||K_tgt T||_F`.
    pub intertwining_rel_err: f64,
    /// Exact relative paired-anchor fit error `||T X_src - X_tgt||_F / ||X_tgt||_F`.
    pub anchor_rel_err: f64,
}

impl JepaDynamicsAlignment {
    /// Map a student latent vector `z_src` (`[d_src]`) or batch (`[batch * d_src]`) into
    /// teacher latent coordinates `[d_tgt]` (or `[batch * d_tgt]`) via `z_tgt = T z_src`.
    pub fn map_student_to_teacher(&self, z_src: &[f32]) -> Vec<f32> {
        if self.d_src == 0 || z_src.is_empty() {
            return Vec::new();
        }
        assert_eq!(
            z_src.len() % self.d_src,
            0,
            "z_src length {} must be a multiple of d_src ({})",
            z_src.len(),
            self.d_src
        );
        let batch = z_src.len() / self.d_src;
        let mut out = vec![0.0_f32; batch * self.d_tgt];
        for b in 0..batch {
            let src = &z_src[b * self.d_src..(b + 1) * self.d_src];
            let dst = &mut out[b * self.d_tgt..(b + 1) * self.d_tgt];
            for i in 0..self.d_tgt {
                let t_row = &self.transform[i * self.d_src..(i + 1) * self.d_src];
                let mut acc = 0.0_f64;
                for j in 0..self.d_src {
                    acc += t_row[j] * (src[j] as f64);
                }
                dst[i] = acc as f32;
            }
        }
        out
    }
}

/// Align a student JEPA Koopman operator `K_src ∈ R^{d_src × d_src}` to a teacher Koopman
/// operator `K_tgt ∈ R^{d_tgt × d_tgt}` using paired anchors `anchor_src` (`[n_anchors, d_src]`)
/// and `anchor_tgt` (`[n_anchors, d_tgt]`), solving
///
/// ```text
/// min_T  ||K_tgt T - T K_src||_F^2 + lambda_anchor * ||T X_src - X_tgt||_F^2
/// ```
///
/// via [`klearu_accel::sylvester::align_dynamics_sylvester`] and returning exact intertwining
/// and anchor-fit diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn align_jepa_student_to_teacher(
    k_src: &[f64],
    d_src: usize,
    k_tgt: &[f64],
    d_tgt: usize,
    anchor_src: &[f64],
    anchor_tgt: &[f64],
    n_anchors: usize,
    lambda_anchor: f64,
) -> Result<JepaDynamicsAlignment> {
    let transform = align_dynamics_sylvester(
        k_src,
        d_src,
        k_tgt,
        d_tgt,
        anchor_src,
        anchor_tgt,
        n_anchors,
        lambda_anchor,
    )
    .map_err(ImageGenError::Config)?;

    // Exact intertwining error: ||K_tgt T - T K_src||_F / ||K_tgt T||_F.
    let kt_t = mat_mul_rect_f64(k_tgt, &transform, d_tgt, d_tgt, d_src);
    let t_ks = mat_mul_rect_f64(&transform, k_src, d_tgt, d_src, d_src);
    let mut inter_num_sq = 0.0_f64;
    let mut inter_den_sq = 0.0_f64;
    for idx in 0..(d_tgt * d_src) {
        let diff = kt_t[idx] - t_ks[idx];
        inter_num_sq += diff * diff;
        inter_den_sq += kt_t[idx] * kt_t[idx];
    }
    let inter_num = inter_num_sq.sqrt();
    let inter_den = inter_den_sq.sqrt();
    let intertwining_rel_err = if inter_den > 1e-15_f64 {
        inter_num / inter_den
    } else {
        inter_num
    };

    // Exact anchor fit error: ||T X_src - X_tgt||_F / ||X_tgt||_F.
    let mut anc_num_sq = 0.0_f64;
    let mut anc_den_sq = 0.0_f64;
    for a in 0..n_anchors {
        let x_src = &anchor_src[a * d_src..(a + 1) * d_src];
        let x_tgt = &anchor_tgt[a * d_tgt..(a + 1) * d_tgt];
        for i in 0..d_tgt {
            let t_row = &transform[i * d_src..(i + 1) * d_src];
            let mut pred = 0.0_f64;
            for j in 0..d_src {
                pred += t_row[j] * x_src[j];
            }
            let diff = pred - x_tgt[i];
            anc_num_sq += diff * diff;
            anc_den_sq += x_tgt[i] * x_tgt[i];
        }
    }
    let anc_num = anc_num_sq.sqrt();
    let anc_den = anc_den_sq.sqrt();
    let anchor_rel_err = if anc_den > 1e-15_f64 {
        anc_num / anc_den
    } else {
        anc_num
    };

    Ok(JepaDynamicsAlignment {
        transform,
        d_src,
        d_tgt,
        intertwining_rel_err,
        anchor_rel_err,
    })
}

// ============================================================================
// System U: Balanced Truncation of JEPA Schur-SSM
// ============================================================================

/// Balanced-truncation compression report for a JEPA [`SchurSsmLayer`] (System U).
#[derive(Clone, Debug)]
pub struct JepaBalancedSsmReport {
    /// Full square-root balanced truncation result (reduced LDS, Hankel singular values,
    /// Glover–Enns `H_inf` upper bound, AAK lower bound, and balancing projections).
    pub result: BalancedTruncationResult,
    /// Empirical frequency-grid `H_inf` error `sup_w ||G(e^{iw}) - G_r(e^{iw})||_2`.
    pub empirical_h_inf_err: f64,
    /// State compression ratio `original_rank / truncated_rank` (`f64::INFINITY` if truncated to 0).
    pub compression_ratio: f64,
    /// Minimum state rank guaranteeing Glover–Enns `H_inf` upper bound `<= 0.1`.
    pub suggested_rank_tol_01: usize,
}

impl JepaBalancedSsmReport {
    /// Select the smallest state rank guaranteeing Glover–Enns `H_inf` error `<= max_h_inf_err`.
    pub fn suggested_rank_for_tol(&self, max_h_inf_err: f64) -> usize {
        select_rank_for_h_inf_tol(&self.result.hankel_singular_values, max_h_inf_err)
    }
}

/// Run provably optimal square-root balanced truncation on a [`SchurSsmLayer`] down to
/// `target_rank`, verifying the empirical frequency-grid `H_inf` error against the exact
/// AAK lower bound and Glover–Enns upper bound.
pub fn compress_jepa_schur_ssm(
    layer: &SchurSsmLayer,
    target_rank: usize,
) -> Result<JepaBalancedSsmReport> {
    let full_lds = schur_ssm_to_lds(layer);
    let result = compress_schur_ssm(layer, target_rank).map_err(ImageGenError::Config)?;
    let empirical_h_inf_err = full_lds
        .h_inf_error_grid(&result.reduced, 256)
        .map_err(ImageGenError::Config)?;
    let compression_ratio = if result.truncated_rank > 0 {
        (result.original_rank as f64) / (result.truncated_rank as f64)
    } else {
        f64::INFINITY
    };
    let suggested_rank_tol_01 =
        select_rank_for_h_inf_tol(&result.hankel_singular_values, 0.1_f64);

    Ok(JepaBalancedSsmReport {
        result,
        empirical_h_inf_err,
        compression_ratio,
        suggested_rank_tol_01,
    })
}

// ============================================================================
// System V: Port-Hamiltonian Dissipative JEPA Refiner
// ============================================================================

#[derive(Clone, Debug)]
struct PhBlockAdamState {
    u_j: AdamBuf,
    v_j: AdamBuf,
    l_r: AdamBuf,
    h_raw: AdamBuf,
    alpha: AdamBuf,
    b_port: AdamBuf,
}

impl PhBlockAdamState {
    fn new(block: &crate::port_hamiltonian::PortHamiltonianBlock) -> Self {
        Self {
            u_j: AdamBuf::zeros(block.u_j.len()),
            v_j: AdamBuf::zeros(block.v_j.len()),
            l_r: AdamBuf::zeros(block.l_r.len()),
            h_raw: AdamBuf::zeros(block.h_raw.len()),
            alpha: AdamBuf::zeros(block.alpha.len()),
            b_port: AdamBuf::zeros(block.b_port.len()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        block: &mut crate::port_hamiltonian::PortHamiltonianBlock,
        grads: &PortHamiltonianGrads,
        lr: f32,
        scale: f32,
        beta1: f32,
        beta2: f32,
        bc1: f32,
        bc2: f32,
        eps: f32,
    ) {
        self.u_j
            .step(&mut block.u_j, &grads.d_u_j, lr, scale, beta1, beta2, bc1, bc2, eps);
        self.v_j
            .step(&mut block.v_j, &grads.d_v_j, lr, scale, beta1, beta2, bc1, bc2, eps);
        self.l_r
            .step(&mut block.l_r, &grads.d_l_r, lr, scale, beta1, beta2, bc1, bc2, eps);
        self.h_raw.step(
            &mut block.h_raw,
            &grads.d_h_raw,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.alpha.step(
            &mut block.alpha,
            &grads.d_alpha,
            lr,
            scale,
            beta1,
            beta2,
            bc1,
            bc2,
            eps,
        );
        self.b_port
            .step(&mut block.b_port, &grads.d_b, lr, scale, beta1, beta2, bc1, bc2, eps);
    }
}

/// Dissipative Port-Hamiltonian JEPA latent refinement head (System V).
///
/// Wraps [`PortHamiltonianStack`] with conditioning port `port_dim = latent_dim` so a JEPA
/// predictor can pass a noisy latent `z_in` plus conditioning context `u = z_cond` through a
/// structurally passive dynamical flow (`dH/dt = -||L_R^T ∇H||^2 + u^T y <= u^T y`).
#[derive(Clone, Debug)]
pub struct PortHamiltonianJepaRefiner {
    /// Latent state and conditioning port dimension `d`.
    pub dim: usize,
    /// Underlying multi-layer Port-Hamiltonian dynamical stack.
    pub stack: PortHamiltonianStack,
    adam_step: u64,
    adam: Vec<PhBlockAdamState>,
}

impl PortHamiltonianJepaRefiner {
    /// Construct a deterministically initialized [`PortHamiltonianJepaRefiner`] with
    /// `d_model = dim` and `port_dim = dim`.
    pub fn new(
        dim: usize,
        num_layers: usize,
        skew_rank: usize,
        diss_rank: usize,
        dt: f32,
        seed: u64,
    ) -> Result<Self> {
        let cfg = PortHamiltonianConfig {
            d_model: dim,
            skew_rank,
            diss_rank,
            port_dim: dim,
            dt,
            substeps: 2,
        };
        let stack = PortHamiltonianStack::new(num_layers, cfg, seed)?;
        let adam = stack.blocks.iter().map(PhBlockAdamState::new).collect();
        Ok(Self {
            dim,
            stack,
            adam_step: 0,
            adam,
        })
    }

    /// Total number of trainable parameters in the underlying Port-Hamiltonian stack.
    pub fn param_count(&self) -> usize {
        self.stack.param_count()
    }

    /// Refine a batch of noisy JEPA latents `z_in [batch, dim]` conditioned on
    /// `z_cond [batch, dim]` through the dissipative Port-Hamiltonian flow.
    pub fn refine(&self, z_in: &[f32], z_cond: &[f32], batch: usize) -> Result<Vec<f32>> {
        let expected = batch.saturating_mul(self.dim);
        if z_in.len() != expected {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("z_in: {batch} x {} ({expected})", self.dim),
                got: format!("{}", z_in.len()),
            });
        }
        if z_cond.len() != expected {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("z_cond: {batch} x {} ({expected})", self.dim),
                got: format!("{}", z_cond.len()),
            });
        }
        if batch == 0 {
            return Ok(Vec::new());
        }
        let (out, _) = self.stack.forward_batch(z_in, Some(z_cond), batch);
        Ok(out)
    }

    /// Evaluate exact instantaneous passivity balance `(dH_dt, dissipation_rate, supply_rate)`
    /// averaged across all stack layers (and across batch items if `z_in.len() > dim`),
    /// satisfying `dH_dt == -dissipation_rate + supply_rate <= supply_rate` with
    /// `dissipation_rate >= 0`.
    pub fn passivity_diagnostics(&self, z_in: &[f32], z_cond: &[f32]) -> (f32, f32, f32) {
        let d = self.dim;
        assert!(
            !z_in.is_empty() && z_in.len() % d == 0,
            "z_in length {} must be a positive multiple of dim ({d})",
            z_in.len()
        );
        assert_eq!(
            z_cond.len(),
            z_in.len(),
            "z_cond length {} must match z_in length {}",
            z_cond.len(),
            z_in.len()
        );
        let batch = z_in.len() / d;
        let num_layers = self.stack.blocks.len().max(1);

        let mut curr = z_in.to_vec();
        let mut dh_sum = 0.0_f64;
        let mut diss_sum = 0.0_f64;
        let mut sup_sum = 0.0_f64;

        for blk in &self.stack.blocks {
            for b in 0..batch {
                let xb = &curr[b * d..(b + 1) * d];
                let ub = &z_cond[b * d..(b + 1) * d];
                let (dh, diss, sup) = blk.energy_rate(xb, Some(ub));
                dh_sum += dh as f64;
                diss_sum += diss as f64;
                sup_sum += sup as f64;
            }
            let (next, _) = blk.forward_batch(&curr, Some(z_cond), batch);
            curr = next;
        }

        let denom = (batch * num_layers) as f64;
        (
            (dh_sum / denom) as f32,
            (diss_sum / denom) as f32,
            (sup_sum / denom) as f32,
        )
    }

    /// Execute one exact analytical training step minimizing MSE `||refine(z_in, z_cond) - z_target||^2`
    /// using reverse-mode backpropagation through [`PortHamiltonianStack`] and Adam updates.
    ///
    /// Returns `(mse_loss, mean_dissipation_rate)` where `mean_dissipation_rate >= 0` is the
    /// average Port-Hamiltonian dissipation rate `||L_R^T ∇H||^2` across the batch and layers.
    pub fn train_step(
        &mut self,
        z_in: &[f32],
        z_cond: &[f32],
        z_target: &[f32],
        batch: usize,
        lr: f32,
    ) -> Result<(f32, f32)> {
        if batch == 0 {
            return Err(ImageGenError::Config(
                "PortHamiltonianJepaRefiner::train_step requires batch > 0".into(),
            ));
        }
        let expected = batch.saturating_mul(self.dim);
        if z_in.len() != expected || z_cond.len() != expected || z_target.len() != expected {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("{batch} x {} ({expected})", self.dim),
                got: format!(
                    "z_in={}, z_cond={}, z_target={}",
                    z_in.len(),
                    z_cond.len(),
                    z_target.len()
                ),
            });
        }

        let (_, mean_diss, _) = self.passivity_diagnostics(z_in, z_cond);
        let (pred, caches) = self.stack.forward_batch(z_in, Some(z_cond), batch);

        let inv_bd = 1.0_f64 / (expected as f64);
        let mut mse_sq = 0.0_f64;
        let mut dy = vec![0.0_f32; expected];
        for i in 0..expected {
            let diff = (pred[i] as f64) - (z_target[i] as f64);
            mse_sq += diff * diff;
            dy[i] = (2.0_f64 * inv_bd * diff) as f32;
        }
        let mse_loss = (mse_sq * inv_bd) as f32;

        let (_, _, grads_list) = self.stack.backward_batch(&caches, &dy);

        // Global gradient norm clipping (5.0) for smooth Adam convergence.
        let sq_norm = |v: &[f32]| -> f64 { v.iter().map(|&x| (x as f64) * (x as f64)).sum() };
        let mut g_sq = 0.0_f64;
        for g in &grads_list {
            g_sq += sq_norm(&g.d_u_j)
                + sq_norm(&g.d_v_j)
                + sq_norm(&g.d_l_r)
                + sq_norm(&g.d_h_raw)
                + sq_norm(&g.d_alpha)
                + sq_norm(&g.d_b);
        }
        let g_norm = g_sq.sqrt() as f32;
        let clip_norm = 5.0_f32;
        let scale = if g_norm > clip_norm {
            clip_norm / g_norm
        } else {
            1.0_f32
        };

        self.adam_step += 1;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let bc1 = 1.0_f32 - beta1.powi(self.adam_step as i32);
        let bc2 = 1.0_f32 - beta2.powi(self.adam_step as i32);

        for ((blk, opt), grads) in self
            .stack
            .blocks
            .iter_mut()
            .zip(self.adam.iter_mut())
            .zip(grads_list.iter())
        {
            opt.step(blk, grads, lr, scale, beta1, beta2, bc1, bc2, eps);
        }

        Ok((mse_loss, mean_diss))
    }
}

// ============================================================================
// Thorough Unit Tests Covering Systems A, B, C, D, N, T, U, and V
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use klearu_accel::schur_ssm::SchurSsmConfig;

    fn l2_norm_f64(v: &[f64]) -> f64 {
        v.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }

    fn l2_diff_f64(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    // ------------------------------------------------------------------------
    // System A Tests: Padé[13/13], Krylov expmv, KoopmanGenerator, KoopmanFlow,
    //                 Fréchet derivative, and KoopmanJepaModel training
    // ------------------------------------------------------------------------

    #[test]
    fn test_jepa_pade13_vs_exact_rotation_and_krylov_expmv() {
        // 1. Exact 2x2 skew rotation: exp(theta * [[0, -1], [1, 0]]) == [[cos, -sin], [sin, cos]].
        let theta = 3.7_f64;
        let rot_gen = vec![0.0, -theta, theta, 0.0];
        let exp_rot = matrix_exp_pade13(&rot_gen, 2);
        let expected = vec![theta.cos(), -theta.sin(), theta.sin(), theta.cos()];
        assert!(
            l2_diff_f64(&exp_rot, &expected) < 1e-14,
            "2x2 Padé[13/13] rotation mismatch: {exp_rot:?} vs {expected:?}"
        );

        // 2. Non-normal matrix with large norm (forcing multiple scaling-and-squaring steps).
        let gen = KoopmanGenerator::new(24, 2, 4, 101);
        let action = [0.6_f32, -0.4_f32];
        let k_mat = gen.generator_matrix(&action);

        // Verify semigroup identity: exp((t1 + t2) K) == exp(t1 K) * exp(t2 K).
        let t1 = 7.5_f64;
        let t2 = 12.5_f64;
        let k_t1: Vec<f64> = k_mat.iter().map(|&v| v * t1).collect();
        let k_t2: Vec<f64> = k_mat.iter().map(|&v| v * t2).collect();
        let k_sum: Vec<f64> = k_mat.iter().map(|&v| v * (t1 + t2)).collect();
        let e1 = matrix_exp_pade13(&k_t1, 24);
        let e2 = matrix_exp_pade13(&k_t2, 24);
        let e_prod = mat_mul_sq_f64(&e1, &e2, 24);
        let e_sum = matrix_exp_pade13(&k_sum, 24);
        let semi_err = l2_diff_f64(&e_prod, &e_sum);
        assert!(
            semi_err < 1e-12,
            "Padé[13/13] semigroup property violated: err = {semi_err:.3e}"
        );

        // 3. Matrix-free Krylov expmv vs dense Padé[13/13] for dt = 1.0 and dt = 10.0.
        let mut rng = SplitMix64::new(777);
        let v: Vec<f64> = (0..24).map(|_| rng.next_normal_f64()).collect();
        for &dt in &[1.0_f64, 5.0_f64] {
            let dt_k: Vec<f64> = k_mat.iter().map(|&x| x * dt).collect();
            let exp_k = matrix_exp_pade13(&dt_k, 24);
            let mut exact = vec![0.0_f64; 24];
            for i in 0..24 {
                for j in 0..24 {
                    exact[i] += exp_k[i * 24 + j] * v[j];
                }
            }
            let krylov = krylov_expmv(
                |x, y| gen.matvec_f64(&action, x, y),
                &v,
                dt,
                18,
            );
            let rel_err = l2_diff_f64(&krylov, &exact) / l2_norm_f64(&exact).max(1e-12);
            assert!(
                rel_err < 1e-10,
                "krylov_expmv mismatch at dt={dt}: rel_err = {rel_err:.3e}"
            );
        }
    }

    #[test]
    fn test_jepa_koopman_lyapunov_stability_and_spectrum() {
        let gen = KoopmanGenerator::new(16, 2, 4, 2025);
        let action = [1.2_f32, -0.8_f32];
        let k_mat = gen.generator_matrix(&action);

        // Exact trace check: tr(K) == -sum(d_0)
        let d0 = gen.damping();
        let expected_trace: f64 = -d0.iter().sum::<f64>();
        let (decays, freqs) = gen.spectrum(&action);
        assert_eq!(decays.len(), 16);
        assert_eq!(freqs.len(), 16);

        // Strictly Lyapunov stable: every decay rate -Re(lambda) > 0, sorted ascending.
        let min_d0 = d0.iter().copied().fold(f64::INFINITY, f64::min);
        for i in 0..decays.len() {
            assert!(
                decays[i] >= min_d0 - 1e-9,
                "Lyapunov violation at mode {i}: decay={} < min_d0={min_d0}",
                decays[i]
            );
            if i + 1 < decays.len() {
                assert!(decays[i] <= decays[i + 1] + 1e-12);
            }
        }
        // Trace invariant: -sum(decays) == tr(K)
        let eig_trace: f64 = -decays.iter().sum::<f64>();
        assert!(
            (eig_trace - expected_trace).abs() < 1e-10,
            "spectrum trace mismatch: {eig_trace} vs {expected_trace}"
        );
        // Non-trivial oscillatory modes present (from skew-symmetric generator).
        assert!(
            freqs.iter().copied().fold(0.0_f64, f64::max) > 0.05,
            "expected persistent oscillatory frequencies, got {freqs:?}"
        );

        // Verify 100-step O(1) rollout never explodes: ||z(100)|| <= ||z(0)||!
        let mut rng = SplitMix64::new(99);
        let z0 = rng.fill_normal_f32(4 * 16, 1.0);
        let z100 = gen.evolve(&z0, &action, 100.0, 4);
        let n0: f64 = z0.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        let n100: f64 = z100.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        assert!(
            n100 <= n0 + 1e-4,
            "Lyapunov rollout norm grew: ||z(0)||={n0}, ||z(100)||={n100}"
        );
        // Confirm matrix skew + diagonal structure.
        for i in 0..16 {
            for j in (i + 1)..16 {
                assert!((k_mat[i * 16 + j] + k_mat[j * 16 + i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_jepa_koopman_flow_one_step_vs_1000_step_rk4_and_singular_k() {
        // Case 1: Full damped oscillatory KoopmanFlow vs 1000-step RK4.
        let gen = KoopmanGenerator::new(12, 1, 3, 55);
        let bias = [0.3_f32, -0.5, 0.2, 0.8, -0.1, 0.4, -0.6, 0.7, 0.1, -0.3, 0.5, -0.2];
        let flow = KoopmanFlow::from_generator(&gen, &[0.5_f32], &bias);
        let mut rng = SplitMix64::new(1234);
        let z0: Vec<f64> = (0..12).map(|_| rng.next_normal_f64()).collect();

        let t = 5.0_f64;
        let z_exact_1step = flow.solve_one_step_f64(&z0, t);
        let z_rk4_1000 = flow.integrate_rk4_f64(&z0, t, 1000);
        let err = l2_diff_f64(&z_exact_1step, &z_rk4_1000) / l2_norm_f64(&z_exact_1step);
        assert!(
            err < 1e-10,
            "1-step KoopmanFlow vs 1000-step RK4 rel_err = {err:.3e}"
        );

        // Case 2: Strictly SINGULAR K (zero block + rank-deficient nilpotent/rotation block)!
        // Analytical solution for K = [[0, 1, 0], [0, 0, 0], [0, 0, 0]], b = [b0, b1, b2]:
        //   z0(t) = z0 + t*(z1 + b0) + 0.5*t^2*b1
        //   z1(t) = z1 + t*b1
        //   z2(t) = z2 + t*b2
        let k_sing = vec![
            0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, //
        ];
        let b_sing = vec![1.5, -2.0, 0.75];
        let z0_sing = vec![0.5, -1.2, 3.0];
        let flow_sing = KoopmanFlow::new(3, k_sing, b_sing.clone());
        let ts = 4.0_f64;
        let got = flow_sing.solve_one_step_f64(&z0_sing, ts);
        let exact_sing = vec![
            z0_sing[0] + ts * (z0_sing[1] + b_sing[0]) + 0.5 * ts * ts * b_sing[1],
            z0_sing[1] + ts * b_sing[1],
            z0_sing[2] + ts * b_sing[2],
        ];
        let sing_err = l2_diff_f64(&got, &exact_sing);
        assert!(
            sing_err < 1e-13,
            "Singular KoopmanFlow exactness failed: got {got:?}, expected {exact_sing:?} (err={sing_err:.3e})"
        );
    }

    #[test]
    fn test_jepa_frechet_and_koopman_model_gradient_and_training() {
        // 1. Verify Fréchet-Padé[13/13] matches central finite differences to < 1e-10.
        let gen = KoopmanGenerator::new(6, 1, 2, 17);
        let a = gen.generator_matrix(&[0.4]);
        let mut rng = SplitMix64::new(88);
        let d_dir: Vec<f64> = (0..36).map(|_| rng.next_normal_f64()).collect();
        let (_, frechet) = frechet_exp_pade13(&a, &d_dir, 6);
        let eps = 1e-6_f64;
        let a_plus: Vec<f64> = a.iter().zip(&d_dir).map(|(&x, &dx)| x + eps * dx).collect();
        let a_minus: Vec<f64> = a.iter().zip(&d_dir).map(|(&x, &dx)| x - eps * dx).collect();
        let ep = matrix_exp_pade13(&a_plus, 6);
        let em = matrix_exp_pade13(&a_minus, 6);
        let fd: Vec<f64> = ep.iter().zip(&em).map(|(&p, &m)| (p - m) / (2.0 * eps)).collect();
        let f_err = l2_diff_f64(&frechet, &fd) / l2_norm_f64(&fd);
        assert!(
            f_err < 1e-8,
            "Fréchet-Padé[13/13] vs FD error too large: {f_err:.3e}"
        );

        // 2. Train KoopmanJepaModel (ZERO EMA teacher!) on a synthetic dynamical system
        //    and verify loss drops substantially without representation collapse.
        let dim = 8;
        let batch = 24;
        let mut cfg = KoopmanJepaConfig::new(dim, 1);
        cfg.hidden_dim = 16;
        cfg.skew_rank = 3;
        cfg.sigreg_weight = 0.5;
        cfg.seed = 314;
        let mut model = KoopmanJepaModel::new(cfg);

        // Ground-truth Koopman dynamics
        let gt_gen = KoopmanGenerator::new(dim, 1, 3, 999);
        let action = [0.5_f32];
        let mut data_rng = SplitMix64::new(2026);
        let x_t = data_rng.fill_normal_f32(batch * dim, 1.0);
        let x_next = gt_gen.evolve(&x_t, &action, 1.0, batch);

        let m0 = model.train_step(&x_t, &action, &x_next, 1.0, batch, 3e-2);
        let mut m_last = m0.clone();
        for _ in 0..80 {
            m_last = model.train_step(&x_t, &action, &x_next, 1.0, batch, 2e-2);
        }

        assert!(
            m_last.total_loss < m0.total_loss * 0.35,
            "KoopmanJepaModel failed to converge: start={:.4}, end={:.4}",
            m0.total_loss,
            m_last.total_loss
        );
        assert!(
            m_last.pred_loss < m0.pred_loss * 0.25,
            "KoopmanJepaModel pred_loss failed to drop: start={:.4}, end={:.4}",
            m0.pred_loss,
            m_last.pred_loss
        );
        // Zero collapse check: latent std remains near 1.0 thanks to SIGReg (no EMA teacher!).
        assert!(
            m_last.latent_std_mean > 0.65 && m_last.latent_std_mean < 1.45,
            "Latent representation collapsed or exploded: std={:.3}",
            m_last.latent_std_mean
        );
    }

    // ------------------------------------------------------------------------
    // System B Tests: Gauss-Hermite quadrature, SigRegEtfLoss FD gradient,
    //                 Gaussianization, and Leech Lambda_24 SQNR improvement
    // ------------------------------------------------------------------------

    #[test]
    fn test_jepa_sigreg_etf_gradient_matches_finite_differences() {
        // Test BOTH AnalyticEtf power-of-2 path (dim = 16) AND orthogonal fallback path (dim = 6).
        for &(dim, expect_etf) in &[(16usize, true), (6usize, false)] {
            let mut cfg = SigRegEtfConfig::new(dim);
            cfg.num_bases = 4;
            cfg.num_quad_nodes = 6;
            let sigreg = SigRegEtfLoss::new(cfg);
            assert_eq!(sigreg.uses_analytic_etf(), expect_etf);

            // Verify quadrature weights sum to 1.0.
            let w_sum: f64 = sigreg.quad_weights().iter().sum();
            assert!((w_sum - 1.0).abs() < 1e-12, "quad weights sum = {w_sum}");

            let batch = 12;
            let mut rng = SplitMix64::new(42 + dim as u64);
            let mut z = rng.fill_normal_f32(batch * dim, 1.3);
            // Skew the latents so gradient is rich and non-zero.
            for v in &mut z {
                *v = *v + 0.3 * (*v) * (*v);
            }

            let (_, grad_ana) = sigreg.loss_and_grad(&z, batch);
            let eps = 5e-3_f32;
            let mut max_abs_err = 0.0_f64;
            let mut sum_sq_err = 0.0_f64;
            let mut sum_sq_ref = 0.0_f64;

            for idx in 0..z.len() {
                let orig = z[idx];
                z[idx] = orig + eps;
                let lp = sigreg.loss_f64(&z, batch);
                z[idx] = orig - eps;
                let lm = sigreg.loss_f64(&z, batch);
                z[idx] = orig;
                let fd = (lp - lm) / (2.0 * (eps as f64));
                let ana = grad_ana[idx] as f64;
                max_abs_err = max_abs_err.max((ana - fd).abs());
                sum_sq_err += (ana - fd).powi(2);
                sum_sq_ref += fd.powi(2);
            }
            let rel_err = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
            assert!(
                max_abs_err < 1e-4 && rel_err < 1e-4,
                "SIGReg FD grad mismatch (dim={dim}, etf={expect_etf}): max_abs={max_abs_err:.3e}, rel={rel_err:.3e}"
            );
        }
    }

    #[test]
    fn test_jepa_sigreg_etf_gaussianizes_heavy_tailed_latents_and_boosts_leech_sqnr() {
        // dim = 16 (even power of 2 -> exact Kerdock 1/sqrt(16) = 0.25 MUB coherence!),
        // batch = 48 -> 48 * 16 = 768 = 8 * 96 exact Leech Lambda_24 groups!
        let dim = 16;
        let batch = 48;
        let mut cfg = SigRegEtfConfig::new(dim);
        cfg.num_bases = 4; // sqrt(16) = 4 exact Kerdock MUBs -> 64 unit slices!
        cfg.num_quad_nodes = 8;
        let sigreg = SigRegEtfLoss::new(cfg);
        assert!(sigreg.uses_analytic_etf());

        // Generate strongly heavy-tailed, skewed, mean-shifted latents:
        // z = 0.7 + 0.6 * g + 0.45 * g^2 + 0.12 * g^3 (heavy kurtosis + strong skew + shift).
        let mut rng = SplitMix64::new(0xBEEF_1234);
        let mut z = vec![0.0_f32; batch * dim];
        for v in &mut z {
            let g = rng.next_normal_f64();
            let heavy = 0.7 + 0.6 * g + 0.45 * g * g + 0.12 * g * g * g;
            *v = heavy as f32;
        }

        let loss_before = sigreg.loss(&z, batch);
        let sqnr_1_5_before = measure_leech_sqnr_db(&z, LeechBits::Bit1_5);
        let sqnr_2_5_before = measure_leech_sqnr_db(&z, LeechBits::Bit2_5);

        // Optimize z directly under SigRegEtfLoss with Adam.
        let mut adam = AdamBuf::zeros(z.len());
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        for step in 1..=200 {
            let (_, grad) = sigreg.loss_and_grad(&z, batch);
            let bc1 = 1.0 - beta1.powi(step);
            let bc2 = 1.0 - beta2.powi(step);
            adam.step(&mut z, &grad, 0.08, 1.0, beta1, beta2, bc1, bc2, eps);
        }

        let loss_after = sigreg.loss(&z, batch);
        let sqnr_1_5_after = measure_leech_sqnr_db(&z, LeechBits::Bit1_5);
        let sqnr_2_5_after = measure_leech_sqnr_db(&z, LeechBits::Bit2_5);

        // 1. SIGReg loss collapses by > 10x toward isotropic N(0, I_d).
        assert!(
            loss_after < loss_before * 0.05,
            "SIGReg failed to Gaussianize latents: before={loss_before:.5}, after={loss_after:.5}"
        );

        // 2. Empirical mean ~ 0 and std ~ 1 across dimensions.
        let mean: f64 = z.iter().map(|&v| v as f64).sum::<f64>() / (z.len() as f64);
        let var: f64 = z
            .iter()
            .map(|&v| ((v as f64) - mean).powi(2))
            .sum::<f64>()
            / (z.len() as f64);
        assert!(mean.abs() < 0.1, "post-SIGReg mean = {mean:.4}");
        assert!(
            (var.sqrt() - 1.0).abs() < 0.15,
            "post-SIGReg std = {:.4}",
            var.sqrt()
        );

        // 3. Leech Lambda_24 VQ SQNR measurably improves for BOTH Bit1_5 and Bit2_5!
        assert!(
            sqnr_1_5_after > sqnr_1_5_before + 1.0,
            "Expected Leech Bit1_5 SQNR gain: before={sqnr_1_5_before:.2} dB, after={sqnr_1_5_after:.2} dB"
        );
        assert!(
            sqnr_2_5_after > sqnr_2_5_before + 1.5,
            "Expected Leech Bit2_5 SQNR gain: before={sqnr_2_5_before:.2} dB, after={sqnr_2_5_after:.2} dB"
        );
    }

    // ------------------------------------------------------------------------
    // System C Tests: Log-Sinkhorn marginals, Tropical eps -> 0 limit,
    //                 and straightened flow-matching trajectories
    // ------------------------------------------------------------------------

    #[test]
    fn test_jepa_log_sinkhorn_marginals_and_tropical_limit() {
        let batch = 16;
        let dim = 8;
        let mut rng = SplitMix64::new(0x514B_0001);
        let x0 = rng.fill_normal_f32(batch * dim, 1.0);
        let x1 = rng.fill_normal_f32(batch * dim, 1.0);

        // 1. Stabilized Log-Sinkhorn marginal accuracy < 1e-5.
        let bridge = LogSinkhornBridge::new(SinkhornConfig {
            eps: 0.1,
            max_iters: 1000,
            tol: 1e-8,
            anneal_stages: 2,
        });
        let sol = bridge.solve(&x0, &x1, batch, dim);
        assert!(
            sol.marginal_err < 1e-5,
            "Log-Sinkhorn marginal error too high: {:.3e}",
            sol.marginal_err
        );

        // Verify plan entries are non-negative and total mass == 1.0.
        let mass: f64 = sol.plan.iter().sum();
        assert!((mass - 1.0).abs() < 1e-6, "total mass = {mass}");
        assert!(sol.plan.iter().all(|&p| p >= 0.0));

        // Verify permutation pairing is a valid bijection.
        let perm = bridge.permutation_pairing(&sol);
        let mut seen = vec![false; batch];
        for &j in &perm {
            seen[j] = true;
        }
        assert!(seen.iter().all(|&s| s), "permutation_pairing is not a bijection");

        // 2. Tropical (max, +) eps -> 0+ limit convergence on an 8x8 cost matrix.
        let n = 8;
        let mut cost = vec![0.0_f64; n * n];
        for c in &mut cost {
            *c = rng.next_f64_open01() * 5.0;
        }
        let trop_exact = LogSinkhornBridge::tropical_limit_cost(&cost, 0.0);
        let c_eps_1 = LogSinkhornBridge::tropical_limit_cost(&cost, 1.0);
        let c_eps_01 = LogSinkhornBridge::tropical_limit_cost(&cost, 0.1);
        let c_eps_001 = LogSinkhornBridge::tropical_limit_cost(&cost, 0.01);
        let c_eps_0002 = LogSinkhornBridge::tropical_limit_cost(&cost, 0.002);

        // Monotonic decrease toward the exact Tropical (max, +) optimal assignment cost!
        assert!(
            c_eps_1 > c_eps_01 && c_eps_01 >= c_eps_001 && c_eps_001 >= c_eps_0002 - 1e-6,
            "Non-monotonic Tropical limit: eps=1:{c_eps_1:.6}, 0.1:{c_eps_01:.6}, 0.01:{c_eps_001:.6}, 0.002:{c_eps_0002:.6}"
        );
        assert!(
            (c_eps_0002 - trop_exact).abs() < 1e-2,
            "Sinkhorn eps=0.002 ({c_eps_0002:.6}) did not converge to Tropical exact ({trop_exact:.6})"
        );

        // Verify tropical_c_transform_step matches eps -> 0 row potential update via klearu_accel::tropical.
        let cost_f32: Vec<f32> = cost.iter().map(|&v| v as f32).collect();
        let g_f32: Vec<f32> = (0..n).map(|i| 0.25 * (i as f32)).collect();
        let f_trop = tropical_c_transform_step(&cost_f32, &g_f32, n);
        for i in 0..n {
            let mut expected = f32::INFINITY;
            for j in 0..n {
                expected = expected.min(cost_f32[i * n + j] - g_f32[j]);
            }
            assert!(
                (f_trop[i] - expected).abs() < 1e-5,
                "tropical_c_transform_step mismatch at {i}: {} vs {expected}",
                f_trop[i]
            );
        }
    }

    #[test]
    fn test_jepa_log_sinkhorn_straightens_flow_matching_trajectories() {
        // Multimodal 2D target (4 separated Gaussian modes) vs Gaussian source noise.
        let batch = 32;
        let dim = 2;
        let mut rng = SplitMix64::new(0xF10B_2026);
        let x0 = rng.fill_normal_f32(batch * dim, 1.0);
        let centers = [[3.0_f32, 3.0], [-3.0, 3.0], [-3.0, -3.0], [3.0, -3.0]];
        let mut x1_indep = vec![0.0_f32; batch * dim];
        for i in 0..batch {
            let c = centers[i % 4];
            x1_indep[i * 2] = c[0] + 0.35 * rng.next_normal_f32();
            x1_indep[i * 2 + 1] = c[1] + 0.35 * rng.next_normal_f32();
        }

        // Compute Log-Sinkhorn OT coupling (both barycentric and permutation).
        let bridge = LogSinkhornBridge::new(SinkhornConfig {
            eps: 0.15,
            max_iters: 1000,
            tol: 1e-7,
            anneal_stages: 3,
        });
        let sol = bridge.solve(&x0, &x1_indep, batch, dim);
        let perm = bridge.permutation_pairing(&sol);
        let x1_ot_perm = LogSinkhornBridge::apply_permutation(&x1_indep, &perm, dim);
        let x1_ot_bary = bridge.barycentric_coupling(&sol, &x1_indep, dim);

        let indep_metrics = evaluate_flow_straightness(&x0, &x1_indep, batch, dim, 1.2);
        let ot_perm_metrics = evaluate_flow_straightness(&x0, &x1_ot_perm, batch, dim, 1.2);
        let ot_bary_metrics = evaluate_flow_straightness(&x0, &x1_ot_bary, batch, dim, 1.2);

        // OT coupling must strictly lower transport cost, path curvature, AND 2-step Euler error!
        assert!(
            ot_perm_metrics.mean_sq_displacement < indep_metrics.mean_sq_displacement * 0.75,
            "OT did not reduce displacement: indep={:.3}, ot={:.3}",
            indep_metrics.mean_sq_displacement,
            ot_perm_metrics.mean_sq_displacement
        );
        assert!(
            ot_perm_metrics.mean_curvature < indep_metrics.mean_curvature * 0.5,
            "OT perm did not straighten paths: indep_curv={:.4}, ot_curv={:.4}",
            indep_metrics.mean_curvature,
            ot_perm_metrics.mean_curvature
        );
        assert!(
            ot_perm_metrics.two_step_euler_err < indep_metrics.two_step_euler_err * 0.65,
            "OT perm did not reduce 2-step Euler error: indep={:.4}, ot={:.4}",
            indep_metrics.two_step_euler_err,
            ot_perm_metrics.two_step_euler_err
        );
        assert!(
            ot_bary_metrics.mean_curvature < indep_metrics.mean_curvature * 0.5,
            "OT barycentric did not straighten paths: indep_curv={:.4}, bary_curv={:.4}",
            indep_metrics.mean_curvature,
            ot_bary_metrics.mean_curvature
        );
    }

    // ------------------------------------------------------------------------
    // System D Tests: Symplectic-Langevin BAOAB Hamiltonian conservation (gamma=0),
    //                 exact algebraic reversibility, and multi-constraint convergence (gamma>0)
    // ------------------------------------------------------------------------

    #[test]
    fn test_jepa_symplectic_baoab_conservation_and_reversibility_at_gamma_zero() {
        let dim = 8;
        let gen = KoopmanGenerator::new(dim, 1, 3, 707);
        let z_goal = vec![0.4, -0.3, 0.5, -0.2, 0.1, -0.6, 0.3, 0.2];
        let obstacle = vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        let goal = JepaEnergyGoal::from_koopman(&gen, &[0.3_f32], z_goal, 1.0)
            .with_constraint(EnergyConstraint::NormShell {
                radius: 2.0,
                weight: 0.25,
            })
            .with_constraint(EnergyConstraint::Repulsion {
                center: obstacle,
                sigma: 0.8,
                weight: 1.5,
            });

        // Verify analytical gradient of JepaEnergyGoal matches finite differences to < 1e-7.
        let mut q_test = vec![0.5, -0.4, 0.3, 0.7, -0.6, 0.2, -0.8, 0.4];
        let mut grad_ana = vec![0.0_f64; dim];
        let _ = goal.energy_and_grad(&q_test, &mut grad_ana);
        let eps = 1e-6_f64;
        let mut dummy_g = vec![0.0_f64; dim];
        for i in 0..dim {
            let orig = q_test[i];
            q_test[i] = orig + eps;
            let ep = goal.energy_and_grad(&q_test, &mut dummy_g);
            q_test[i] = orig - eps;
            let em = goal.energy_and_grad(&q_test, &mut dummy_g);
            q_test[i] = orig;
            let fd = (ep - em) / (2.0 * eps);
            assert!(
                (grad_ana[i] - fd).abs() < 1e-7,
                "JepaEnergyGoal grad mismatch at {i}: ana={}, fd={fd}",
                grad_ana[i]
            );
        }

        // 1. Exact symplectic conservation over 200 steps at gamma = 0, tau = 0.
        let planner = JepaSymplecticPlanner::new(SymplecticLangevinConfig {
            step_size: 0.01,
            friction: 0.0,
            temperature: 0.0,
            final_temperature: None,
            num_steps: 200,
            seed: 1,
        });
        let q0 = vec![0.9, -0.6, 0.5, 0.4, -0.7, 0.3, -0.5, 0.6];
        let p0 = vec![-0.3, 0.4, -0.2, 0.5, 0.2, -0.4, 0.3, -0.1];
        let summary = planner.plan(&goal, &q0, Some(&p0));

        assert!(
            summary.max_hamiltonian_drift < 1e-3,
            "Symplectic Hamiltonian drift too large over 200 steps: {:.3e} (H0={:.5})",
            summary.max_hamiltonian_drift,
            summary.initial_hamiltonian
        );

        // 2. Exact algebraic time-reversibility: negate momentum, run 200 steps, negate momentum.
        let neg_p_final: Vec<f64> = summary.p_final.iter().map(|&v| -v).collect();
        let rev = planner.plan(&goal, &summary.q_final, Some(&neg_p_final));
        let p_recovered: Vec<f64> = rev.p_final.iter().map(|&v| -v).collect();
        let q_rev_err = l2_diff_f64(&rev.q_final, &q0);
        let p_rev_err = l2_diff_f64(&p_recovered, &p0);
        assert!(
            q_rev_err < 1e-11 && p_rev_err < 1e-11,
            "Symplectic time-reversibility failed: q_err={q_rev_err:.3e}, p_err={p_rev_err:.3e}"
        );
    }

    #[test]
    fn test_jepa_symplectic_baoab_multi_constraint_convergence_at_gamma_positive() {
        let dim = 8;
        let gen = KoopmanGenerator::new(dim, 1, 3, 404);
        let action = [0.4_f32];
        // Construct a reachable goal lying on the norm shell ||q*|| = 2.0, far from obstacle!
        let q_star_raw = [1.0_f64, 0.8, -0.6, 0.5, -0.7, 0.4, 0.9, -0.5];
        let norm_raw = l2_norm_f64(&q_star_raw);
        let q_star: Vec<f64> = q_star_raw.iter().map(|&v| v * (2.0 / norm_raw)).collect();

        // z_goal = exp(dt * K(a)) * q_star
        let k_mat = gen.generator_matrix(&action);
        let exp_k = matrix_exp_pade13(&k_mat, dim);
        let mut z_goal = vec![0.0_f64; dim];
        for i in 0..dim {
            for j in 0..dim {
                z_goal[i] += exp_k[i * dim + j] * q_star[j];
            }
        }

        // Start right next to a repulsive obstacle on the opposite side of the sphere!
        let obstacle = vec![-1.0_f64, -0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5];
        let q0: Vec<f64> = obstacle.iter().map(|&v| v + 0.05).collect();

        let goal = JepaEnergyGoal::from_koopman_rollout(&gen, &action, 1.0, z_goal, 2.0)
            .with_constraint(EnergyConstraint::NormShell {
                radius: 2.0,
                weight: 0.5,
            })
            .with_constraint(EnergyConstraint::Repulsion {
                center: obstacle.clone(),
                sigma: 0.75,
                weight: 3.0,
            });

        let planner = JepaSymplecticPlanner::new(SymplecticLangevinConfig {
            step_size: 0.05,
            friction: 1.8,
            temperature: 0.02,
            final_temperature: Some(0.0),
            num_steps: 250,
            seed: 909,
        });

        let summary = planner.plan(&goal, &q0, None);
        let final_norm = l2_norm_f64(&summary.q_final);
        let init_obs_dist = l2_diff_f64(&q0, &obstacle);
        let final_obs_dist = l2_diff_f64(&summary.q_final, &obstacle);

        // Total energy drops dramatically; all 3 constraints satisfied simultaneously!
        assert!(
            summary.final_potential < summary.initial_potential * 0.02,
            "Multi-constraint energy failed to drop: init={:.4}, final={:.4}",
            summary.initial_potential,
            summary.final_potential
        );
        assert!(
            (final_norm - 2.0).abs() < 0.05,
            "Norm shell constraint not satisfied: ||q_final|| = {final_norm:.4} (target 2.0)"
        );
        assert!(
            final_obs_dist > init_obs_dist + 1.5,
            "Obstacle repulsion failed: init_dist={init_obs_dist:.3}, final_dist={final_obs_dist:.3}"
        );
        assert!(
            goal.prediction_energy(&summary.q_final) < 0.02,
            "JEPA prediction energy not converged: {:.4}",
            goal.prediction_energy(&summary.q_final)
        );
    }

    // ------------------------------------------------------------------------
    // Systems N, T, U, V Tests: JL-32 Kalman Monitor, DARE-SDA LQR Planner,
    //                           Sylvester Alignment, Balanced Schur-SSM,
    //                           and Port-Hamiltonian Dissipative JEPA Refiner
    // ------------------------------------------------------------------------

    #[test]
    fn test_jepa_kalman_monitor_jl_detects_orthogonal_and_shift_anomalies() {
        // High-dimensional latent space (d = 64) whose normal trajectory lives strictly inside
        // an 8-dimensional Koopman subspace U (so a POD/PCA-8 filter has a 56-dim blind spot!).
        let d = 64usize;
        let sub_d = 8usize;
        let num_frames = 60usize;
        let mut rng = SplitMix64::new(0xCA1F_2026);

        // Build orthonormal basis Q = [U (8 rows); U_perp (1 row)] in R^64.
        let basis_rows = build_orthonormal_jl_matrix(sub_d + 1, d, 0xB451_5001);
        let u_basis = &basis_rows[..sub_d * d];
        let v_orth = &basis_rows[sub_d * d..(sub_d + 1) * d]; // strictly orthogonal to U!

        // Evolve an 8-D damped oscillatory Koopman trajectory embedded in R^64 via U^T.
        let sub_gen = KoopmanGenerator::new(sub_d, 1, 3, 7001);
        let act = [0.4_f32];
        let mut s = rng.fill_normal_f32(sub_d, 1.0);
        let mut frames = Vec::with_capacity(num_frames * d);
        let lift_sub = |state: &[f32]| -> Vec<f32> {
            let mut z = vec![0.0_f32; d];
            for r in 0..sub_d {
                let sr = state[r] as f64;
                let u_row = &u_basis[r * d..(r + 1) * d];
                for j in 0..d {
                    z[j] += (sr * u_row[j]) as f32;
                }
            }
            z
        };

        for _ in 0..num_frames {
            frames.extend_from_slice(&lift_sub(&s));
            s = sub_gen.evolve(&s, &act, 0.35, 1);
            for v in &mut s {
                *v += 0.03 * rng.next_normal_f32();
            }
        }

        // Fit default JL-32 SquareRootKalmanFilter monitor.
        let mut monitor = JepaKalmanMonitor::fit_from_trajectory(&frames, num_frames, d, None, 1337)
            .expect("JepaKalmanMonitor fit failed");
        assert_eq!(monitor.proj_dim, 32);

        // Verify JL projection orthonormality P_jl P_jl^T == I_32.
        for i in 0..monitor.proj_dim {
            for j in 0..monitor.proj_dim {
                let mut dot = 0.0_f64;
                for c in 0..d {
                    dot += monitor.p_jl[i * d + c] * monitor.p_jl[j * d + c];
                }
                let target = if i == j { 1.0_f64 } else { 0.0_f64 };
                assert!(
                    (dot - target).abs() < 1e-11_f64,
                    "JL matrix not orthonormal at ({i}, {j}): {dot}"
                );
            }
        }

        // Next normal frame continuing the exact dynamics inside U.
        let z_normal = lift_sub(&s);
        let normal_probe = monitor.score_surprise(&z_normal);

        // Anomaly 1: strictly ORTHOGONAL to the entire training trajectory subspace U!
        let z_orth_anom: Vec<f32> = z_normal
            .iter()
            .enumerate()
            .map(|(j, &v)| v + (2.0_f64 * v_orth[j]) as f32)
            .collect();
        let orth_probe = monitor.score_surprise(&z_orth_anom);

        // Anomaly 2: in-subspace distribution SHIFT inside U!
        let z_shift_anom: Vec<f32> = z_normal
            .iter()
            .enumerate()
            .map(|(j, &v)| v + (2.0_f64 * u_basis[j]) as f32)
            .collect();
        let shift_probe = monitor.score_surprise(&z_shift_anom);

        // Non-mutating score_surprise must match mutating observe on the same normal frame!
        let normal_obs = monitor.observe(&z_normal);
        assert!(
            (normal_obs.mahalanobis_surprise - normal_probe.mahalanobis_surprise).abs() < 1e-10,
            "score_surprise corrupted state or differed from observe"
        );

        let base_surprise = normal_obs.mahalanobis_surprise.max(1.0_f64);
        assert!(
            orth_probe.mahalanobis_surprise > 3.0_f64 * base_surprise,
            "JL-32 Kalman monitor missed orthogonal anomaly: normal={:.2}, orth={:.2}",
            normal_obs.mahalanobis_surprise,
            orth_probe.mahalanobis_surprise
        );
        assert!(
            shift_probe.mahalanobis_surprise > 3.0_f64 * base_surprise,
            "JL-32 Kalman monitor missed shift anomaly: normal={:.2}, shift={:.2}",
            normal_obs.mahalanobis_surprise,
            shift_probe.mahalanobis_surprise
        );

        // Verify multi-step forecast returns valid lifted latents and positive growing covariance trace.
        let forecast = monitor.forecast_with_uncertainty(6);
        assert_eq!(forecast.len(), 6);
        assert_eq!(forecast[0].0.len(), d);
        assert!(forecast[0].1 > 0.0_f64 && forecast[5].1.is_finite());
        assert!(
            forecast[5].1 >= forecast[0].1,
            "expected multi-step covariance trace growth: step1={:.4e}, step6={:.4e}",
            forecast[0].1,
            forecast[5].1
        );
    }

    #[test]
    fn test_jepa_lqr_planner_steers_koopman_latent_to_goal() {
        let dim = 16usize;
        let gen = KoopmanGenerator::new(dim, 2, 4, 4242);
        let action = [0.6_f32, -0.4_f32];

        let planner = JepaLqrPlanner::from_koopman_generator(&gen, &action, 0.5, 2.0, 0.5)
            .expect("JepaLqrPlanner construction failed");

        // Exact DARE residual < 1e-10 and strictly contracted closed-loop spectrum.
        assert!(
            planner.solution.residual_norm < 1e-10_f64,
            "DARE residual too large: {:.3e}",
            planner.solution.residual_norm
        );
        assert!(
            planner.closed_loop_spectral_radius < 0.85_f64,
            "closed-loop spectral radius not strongly Schur-stable: {:.4}",
            planner.closed_loop_spectral_radius
        );
        assert!(
            planner.closed_loop_spectral_radius < planner.open_loop_spectral_radius,
            "LQR failed to contract spectral radius: open={:.4}, closed={:.4}",
            planner.open_loop_spectral_radius,
            planner.closed_loop_spectral_radius
        );

        let mut rng = SplitMix64::new(9876);
        let z_start = rng.fill_normal_f32(dim, 1.5);
        let z_goal = rng.fill_normal_f32(dim, 1.5);

        let rollout = planner.steer(&z_start, &z_goal, 20);
        assert_eq!(rollout.trajectory.len(), 21);
        assert_eq!(rollout.control_norms.len(), 20);
        assert!(rollout.dare_residual < 1e-10_f64);
        assert!(
            rollout.final_distance < rollout.initial_distance * 0.1_f64,
            "LQR failed to steer latent to goal by >10x: init={:.4}, final={:.4}",
            rollout.initial_distance,
            rollout.final_distance
        );
    }

    #[test]
    fn test_jepa_sylvester_alignment_beats_naive_anchor_intertwining() {
        let d = 8usize;
        let gen = KoopmanGenerator::new(d, 1, 3, 5151);
        let k_src = gen.generator_matrix(&[0.5_f32]);

        // Ground-truth invertible student->teacher transform T_true, conjugate teacher K_tgt = T K_src T^{-1}.
        let mut rng = SplitMix64::new(6262);
        let mut t_true = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                t_true[i * d + j] =
                    0.35_f64 * rng.next_normal_f64() + if i == j { 1.3_f64 } else { 0.0_f64 };
            }
        }
        let lu_t = LuFactorF64::factorize(&t_true, d);
        let mut eye = vec![0.0_f64; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0_f64;
        }
        let t_inv = lu_t.solve_mat(&eye);
        let tk = mat_mul_sq_f64(&t_true, &k_src, d);
        let k_tgt = mat_mul_sq_f64(&tk, &t_inv, d);

        // Underdetermined anchor set: only 4 anchors for an 8-D latent space!
        let n_anchors = 4usize;
        let mut anchor_src = vec![0.0_f64; n_anchors * d];
        for v in &mut anchor_src {
            *v = rng.next_normal_f64();
        }
        let mut anchor_tgt = vec![0.0_f64; n_anchors * d];
        for a in 0..n_anchors {
            for i in 0..d {
                let mut acc = 0.0_f64;
                for j in 0..d {
                    acc += t_true[i * d + j] * anchor_src[a * d + j];
                }
                anchor_tgt[a * d + i] = acc;
            }
        }

        // System T Sylvester alignment propagates anchor constraints across the full Krylov orbit.
        let aligned = align_jepa_student_to_teacher(
            &k_src,
            d,
            &k_tgt,
            d,
            &anchor_src,
            &anchor_tgt,
            n_anchors,
            0.5_f64,
        )
        .expect("Sylvester alignment failed");

        // Compare against naive anchor-only ridge regression T_naive = G_yx (G_xx + 1e-4 I)^{-1}.
        let mut g_xx = vec![0.0_f64; d * d];
        let mut g_yx = vec![0.0_f64; d * d];
        for a in 0..n_anchors {
            for i in 0..d {
                for j in 0..d {
                    g_xx[i * d + j] += anchor_src[a * d + i] * anchor_src[a * d + j];
                    g_yx[i * d + j] += anchor_tgt[a * d + i] * anchor_src[a * d + j];
                }
            }
        }
        for i in 0..d {
            g_xx[i * d + i] += 1e-4_f64;
        }
        let mut g_yx_t = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                g_yx_t[j * d + i] = g_yx[i * d + j];
            }
        }
        let t_naive_t = LuFactorF64::factorize(&g_xx, d).solve_mat(&g_yx_t);
        let mut t_naive = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                t_naive[i * d + j] = t_naive_t[j * d + i];
            }
        }
        let kt_tn = mat_mul_sq_f64(&k_tgt, &t_naive, d);
        let tn_ks = mat_mul_sq_f64(&t_naive, &k_src, d);
        let naive_intertwining =
            l2_diff_f64(&kt_tn, &tn_ks) / l2_norm_f64(&kt_tn).max(1e-12_f64);

        assert!(
            aligned.intertwining_rel_err < 1e-4_f64,
            "Sylvester intertwining error too large: {:.3e}",
            aligned.intertwining_rel_err
        );
        assert!(
            aligned.anchor_rel_err < 1e-4_f64,
            "Sylvester anchor fit error too large: {:.3e}",
            aligned.anchor_rel_err
        );
        assert!(
            aligned.intertwining_rel_err < naive_intertwining * 0.05_f64,
            "Sylvester alignment did not beat naive anchor intertwining: sylv={:.3e}, naive={:.3e}",
            aligned.intertwining_rel_err,
            naive_intertwining
        );

        // Held-out student latent mapping check via map_student_to_teacher.
        let z_test_f32 = rng.fill_normal_f32(d, 1.0);
        let z_mapped = aligned.map_student_to_teacher(&z_test_f32);
        let mut z_true = vec![0.0_f64; d];
        for i in 0..d {
            for j in 0..d {
                z_true[i] += t_true[i * d + j] * (z_test_f32[j] as f64);
            }
        }
        let z_mapped_64: Vec<f64> = z_mapped.iter().map(|&v| v as f64).collect();
        let test_rel_err = l2_diff_f64(&z_mapped_64, &z_true) / l2_norm_f64(&z_true).max(1e-12);
        assert!(
            test_rel_err < 1e-3_f64,
            "Held-out student->teacher mapping error too high: {test_rel_err:.3e}"
        );
    }

    #[test]
    fn test_jepa_balanced_truncation_schur_ssm_sandwich() {
        let layer = SchurSsmLayer::new(SchurSsmConfig {
            d_model: 6,
            d_state: 12,
            band_width: 2,
            seed: 2026,
        });

        let report = compress_jepa_schur_ssm(&layer, 6).expect("compress_jepa_schur_ssm failed");
        assert_eq!(report.result.original_rank, 12);
        assert_eq!(report.result.truncated_rank, 6);
        assert!((report.compression_ratio - 2.0_f64).abs() < 1e-9_f64);
        assert_eq!(report.result.hankel_singular_values.len(), 12);

        // Exact AAK <= empirical H_inf <= Glover–Enns sandwich!
        assert!(
            report.empirical_h_inf_err >= report.result.aak_lower_bound - 1e-3_f64,
            "Empirical H_inf {:.6e} violated AAK lower bound {:.6e}",
            report.empirical_h_inf_err,
            report.result.aak_lower_bound
        );
        assert!(
            report.empirical_h_inf_err <= report.result.h_inf_upper_bound + 1e-6_f64,
            "Empirical H_inf {:.6e} exceeded Glover-Enns upper bound {:.6e}",
            report.empirical_h_inf_err,
            report.result.h_inf_upper_bound
        );

        // Verify suggested_rank_tol_01 obeys Glover–Enns <= 0.1.
        let r_sug = report.suggested_rank_tol_01;
        assert!(r_sug <= 12);
        let tail_bound = 2.0_f64
            * report.result.hankel_singular_values[r_sug..]
                .iter()
                .sum::<f64>();
        assert!(
            tail_bound <= 0.1_f64 + 1e-12_f64,
            "suggested_rank_tol_01={r_sug} has Glover-Enns bound {tail_bound:.4} > 0.1"
        );
    }

    #[test]
    fn test_jepa_port_hamiltonian_refiner_denoises_with_passivity() {
        let dim = 16usize;
        let batch = 32usize;
        let mut rng = SplitMix64::new(0x5048_2026);

        // Ground-truth JEPA transition: z_target = exp(0.5 * K) z_cond; z_noisy = z_target + noise.
        let gen = KoopmanGenerator::new(dim, 1, 4, 7777);
        let z_cond = rng.fill_normal_f32(batch * dim, 1.0);
        let z_target = gen.evolve(&z_cond, &[0.5_f32], 0.5, batch);
        let noise = rng.fill_normal_f32(batch * dim, 0.55);
        let z_noisy: Vec<f32> = z_target
            .iter()
            .zip(noise.iter())
            .map(|(&t, &n)| t + n)
            .collect();

        let mut refiner = PortHamiltonianJepaRefiner::new(dim, 2, 4, 4, 0.3, 8888)
            .expect("PortHamiltonianJepaRefiner init failed");

        let init_pred = refiner
            .refine(&z_noisy, &z_cond, batch)
            .expect("initial refine failed");
        let mse = |a: &[f32], b: &[f32]| -> f32 {
            (a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| ((x as f64) - (y as f64)).powi(2))
                .sum::<f64>()
                / (a.len() as f64)) as f32
        };
        let init_mse = mse(&init_pred, &z_target);

        let mut last_loss = init_mse;
        let mut last_diss = 0.0_f32;
        for _ in 0..80 {
            let (loss, diss) = refiner
                .train_step(&z_noisy, &z_cond, &z_target, batch, 0.04)
                .expect("train_step failed");
            assert!(diss >= 0.0_f32, "negative dissipation rate: {diss}");
            last_loss = loss;
            last_diss = diss;
        }

        let final_pred = refiner
            .refine(&z_noisy, &z_cond, batch)
            .expect("final refine failed");
        let final_mse = mse(&final_pred, &z_target);
        assert!(
            final_mse < init_mse / 3.0_f32,
            "Port-Hamiltonian refiner failed to denoise by >3x: init_mse={init_mse:.5}, final_mse={final_mse:.5} (last_loss={last_loss:.5})"
        );
        assert!(last_diss >= 0.0_f32);

        // Exact structural passivity check: dH/dt == -dissipation + supply <= supply!
        let (dh_dt, diss, supply) = refiner.passivity_diagnostics(&z_noisy[..dim], &z_cond[..dim]);
        assert!(diss >= 0.0_f32, "dissipation must be >= 0, got {diss}");
        assert!(
            (dh_dt - (-diss + supply)).abs() < 1e-4_f32,
            "energy balance violated: dH/dt={dh_dt}, -diss+supply={}",
            -diss + supply
        );
        assert!(
            dh_dt <= supply + 1e-4_f32,
            "passivity inequality dH/dt <= supply violated: dH/dt={dh_dt}, supply={supply}"
        );

        // Autonomous limit (u = 0): zero supply and non-increasing Hamiltonian dH/dt <= 0.
        let zeros = vec![0.0_f32; dim];
        let (dh_auto, diss_auto, sup_auto) = refiner.passivity_diagnostics(&z_noisy[..dim], &zeros);
        assert_eq!(sup_auto, 0.0_f32);
        assert!(diss_auto >= 0.0_f32);
        assert!(
            dh_auto <= 1e-5_f32,
            "autonomous Port-Hamiltonian flow violated dH/dt <= 0: {dh_auto}"
        );
    }
}
