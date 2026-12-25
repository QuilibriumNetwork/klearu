//! Exotic ODE Solvers & Rational Trajectory Extrapolators (Systems E, F, G).
//!
//! Zero external dependencies beyond `rayon` (already in the workspace).
//!
//! - **System F — Loewner & AAA Rational Approximation** ([`AaaRational`], [`LoewnerSurrogate`]):
//!   Full Nakatsukasa–Sète–Trefethen (2018) greedy barycentric rational approximator
//!   and Mayo–Antoulas (2007) interlaced Loewner / Set-Valued AAA trajectory surrogate
//!   with one-sided Hestenes–Jacobi SVD in `f64` and pole-guarded extrapolation weights.
//! - **System E — Parareal / MGRIT Parallel-in-Time ODE Solver**
//!   ([`PararealConfig`], [`PararealResult`], [`parareal_solve`], [`parareal_solve_batched`]):
//!   Lions–Maday–Turinici (2001) exact predictor-corrector parallel-in-time integration
//!   over CPU threads (via Rayon) or single-GPU batched diffusion passes.
//! - **System G — Matrix-Free Krylov Exponential Integrators & Magnus Lie-Group Integrator**
//!   ([`krylov_phi_action`], [`exp_rosenbrock_euler_step`], [`etd_rk2_step`],
//!   [`ExpRosenbrock`], [`EtdRk2`], [`MagnusIntegrator`]):
//!   Arnoldi Hessenberg reduction + augmented Padé[13/13] matrix exponential for
//!   stiff ODEs (exact in 1 step on linear stiff flows) and 2nd/4th-order Gauss–Legendre
//!   Magnus integrators preserving exact $SO(d)$ orthogonality to `1e-12`.

use rayon::prelude::*;

// ============================================================================
// Internal Dense f64 Linear Algebra Primitives (Padé[13/13], LU, Jacobi SVD/Eig)
// ============================================================================

/// Dense square `n x n` row-major matrix multiplication `C = A * B`.
fn mat_mul_f64(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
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

/// Dense `n x n` matrix-vector product `y = A * x`.
fn mat_vec_f64(a: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut acc = 0.0_f64;
        for j in 0..n {
            acc += row[j] * x[j];
        }
        y[i] = acc;
    }
    y
}

/// Solve `A * X = B` for `A` (`n x n`) and `B` (`n x rhs_cols`, row-major) via
/// Gaussian elimination with partial pivoting in `f64`.
fn solve_linear_system_f64(a: &[f64], b: &[f64], n: usize, rhs_cols: usize) -> Vec<f64> {
    let mut lu = a.to_vec();
    let mut x = b.to_vec();

    for k in 0..n {
        // Partial pivoting on column k.
        let mut pivot_row = k;
        let mut pivot_abs = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = i;
            }
        }
        if pivot_row != k {
            for j in k..n {
                lu.swap(k * n + j, pivot_row * n + j);
            }
            for j in 0..rhs_cols {
                x.swap(k * rhs_cols + j, pivot_row * rhs_cols + j);
            }
        }

        let diag = lu[k * n + k];
        if diag.abs() < 1e-300 {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for i in (k + 1)..n {
            let factor = lu[i * n + k] * inv_diag;
            lu[i * n + k] = 0.0;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
            for j in 0..rhs_cols {
                x[i * rhs_cols + j] -= factor * x[k * rhs_cols + j];
            }
        }
    }

    // Back-substitution.
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        let inv_diag = if diag.abs() > 1e-300 { 1.0 / diag } else { 0.0 };
        for c in 0..rhs_cols {
            let mut sum = x[i * rhs_cols + c];
            for j in (i + 1)..n {
                sum -= lu[i * n + j] * x[j * rhs_cols + c];
            }
            x[i * rhs_cols + c] = sum * inv_diag;
        }
    }
    x
}

/// Exact scaling-and-squaring diagonal Padé[13/13] matrix exponential `exp(A)`
/// for a dense row-major `n x n` matrix `a` (Higham, SIAM J. Matrix Anal. Appl. 2005).
///
/// Preserves exact orthogonality (`R^T R = I`, `det R = +1`) to `~1e-15` when
/// `A` is skew-symmetric (`A^T = -A`).
pub fn expm_dense_f64(a: &[f64], n: usize) -> Vec<f64> {
    assert_eq!(a.len(), n * n, "expm_dense_f64: expected {} elements", n * n);
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a[0].exp()];
    }

    // Padé[13/13] numerator/denominator coefficients (Higham 2005).
    const B: [f64; 14] = [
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
    const THETA_13: f64 = 5.371920351148152;

    // Matrix 1-norm: max column sum.
    let mut norm1 = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0_f64;
        for i in 0..n {
            col_sum += a[i * n + j].abs();
        }
        if col_sum > norm1 {
            norm1 = col_sum;
        }
    }

    let s: u32 = if norm1 > THETA_13 {
        (norm1 / THETA_13).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 2.0_f64.powi(-(s as i32));

    let a1: Vec<f64> = a.iter().map(|&v| v * scale).collect();
    let a2 = mat_mul_f64(&a1, &a1, n);
    let a4 = mat_mul_f64(&a2, &a2, n);
    let a6 = mat_mul_f64(&a2, &a4, n);

    let nn = n * n;
    let mut u_inner = vec![0.0_f64; nn];
    let mut v_inner = vec![0.0_f64; nn];
    for idx in 0..nn {
        u_inner[idx] = B[13] * a6[idx] + B[11] * a4[idx] + B[9] * a2[idx];
        v_inner[idx] = B[12] * a6[idx] + B[10] * a4[idx] + B[8] * a2[idx];
    }

    let mut u_poly = mat_mul_f64(&a6, &u_inner, n);
    let mut v = mat_mul_f64(&a6, &v_inner, n);
    for idx in 0..nn {
        u_poly[idx] += B[7] * a6[idx] + B[5] * a4[idx] + B[3] * a2[idx];
        v[idx] += B[6] * a6[idx] + B[4] * a4[idx] + B[2] * a2[idx];
    }
    for i in 0..n {
        u_poly[i * n + i] += B[1];
        v[i * n + i] += B[0];
    }
    let u = mat_mul_f64(&a1, &u_poly, n);

    let mut p = vec![0.0_f64; nn];
    let mut q = vec![0.0_f64; nn];
    for idx in 0..nn {
        p[idx] = v[idx] + u[idx];
        q[idx] = v[idx] - u[idx];
    }

    let mut r = solve_linear_system_f64(&q, &p, n, n);
    for _ in 0..s {
        r = mat_mul_f64(&r, &r, n);
    }
    r
}

/// Exact cyclic Jacobi eigendecomposition of a real symmetric `n x n` matrix `a`.
///
/// Returns `(eigenvalues, eigenvectors_col_major)` sorted in **descending** eigenvalue order,
/// where column `k` (`eigvecs[k * n .. (k + 1) * n]`) is the unit eigenvector for `eigvals[k]`.
fn jacobi_sym_eig_desc_f64(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut d = a.to_vec();
    // Store eigenvectors row-major during rotations, then transpose to column-major at end.
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let off = d[p * n + q].abs();
                if off > max_off {
                    max_off = off;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() <= 1e-15 * (d[p * n + p].abs() + d[q * n + q].abs()).max(1e-30) {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d[p * n + p] = app - t * apq;
                d[q * n + q] = aqq + t * apq;
                d[p * n + q] = 0.0;
                d[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let drp = d[r * n + p];
                        let drq = d[r * n + q];
                        let nrp = c * drp - s * drq;
                        let nrq = s * drp + c * drq;
                        d[r * n + p] = nrp;
                        d[p * n + r] = nrp;
                        d[r * n + q] = nrq;
                        d[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        d[j * n + j]
            .partial_cmp(&d[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut eigvals = Vec::with_capacity(n);
    let mut eigvecs = vec![0.0_f64; n * n];
    for (new_k, &old_k) in order.iter().enumerate() {
        eigvals.push(d[old_k * n + old_k]);
        for r in 0..n {
            eigvecs[new_k * n + r] = v[r * n + old_k];
        }
    }
    (eigvals, eigvecs)
}

/// Exact smallest right singular value & vector `(sigma_min, v_min)` of a dense
/// row-major `rows x cols` matrix `a` via one-sided Hestenes–Jacobi SVD in `f64`.
///
/// Equivalent to Jacobi diagonalization of `A^T A` without squaring the condition
/// number, preserving full `f64` machine precision down to `sigma_min ~ 1e-15 * sigma_max`
/// and cleanly handling underdetermined (`rows < cols`), square, and tall matrices.
fn smallest_right_singular_vector_f64(a: &[f64], rows: usize, cols: usize) -> (f64, Vec<f64>) {
    assert_eq!(a.len(), rows * cols);
    if cols == 0 {
        return (0.0, Vec::new());
    }
    if cols == 1 {
        let mut s2 = 0.0_f64;
        for &x in a {
            s2 += x * x;
        }
        return (s2.sqrt(), vec![1.0]);
    }
    if rows == 0 {
        let u = 1.0 / (cols as f64).sqrt();
        return (0.0, vec![u; cols]);
    }

    // Store columns contiguously in `w` (`cols` vectors of length `rows`) for cache efficiency.
    let mut w = vec![0.0_f64; cols * rows];
    for r in 0..rows {
        for c in 0..cols {
            w[c * rows + r] = a[r * cols + c];
        }
    }
    // Right singular vectors `v` stored column-major (`cols` columns of length `cols`).
    let mut v = vec![0.0_f64; cols * cols];
    for c in 0..cols {
        v[c * cols + c] = 1.0;
    }

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut rotated = false;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                let wp_off = p * rows;
                let wq_off = q * rows;
                for r in 0..rows {
                    let xp = w[wp_off + r];
                    let xq = w[wq_off + r];
                    alpha += xp * xp;
                    beta += xq * xq;
                    gamma += xp * xq;
                }
                let prod = (alpha * beta).sqrt();
                if gamma.abs() <= 1e-15 * prod || prod == 0.0 {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..rows {
                    let xp = w[wp_off + r];
                    let xq = w[wq_off + r];
                    w[wp_off + r] = c * xp - s * xq;
                    w[wq_off + r] = s * xp + c * xq;
                }
                let vp_off = p * cols;
                let vq_off = q * cols;
                for r in 0..cols {
                    let yp = v[vp_off + r];
                    let yq = v[vq_off + r];
                    v[vp_off + r] = c * yp - s * yq;
                    v[vq_off + r] = s * yp + c * yq;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    // Find column with minimum Euclidean norm (smallest singular value).
    let mut best_c = 0usize;
    let mut best_sigma = f64::INFINITY;
    for c in 0..cols {
        let mut norm2 = 0.0_f64;
        let off = c * rows;
        for r in 0..rows {
            let x = w[off + r];
            norm2 += x * x;
        }
        let sigma = norm2.sqrt();
        if sigma < best_sigma {
            best_sigma = sigma;
            best_c = c;
        }
    }

    let mut vec_out = v[best_c * cols..(best_c + 1) * cols].to_vec();
    let mut n2 = 0.0_f64;
    for &x in &vec_out {
        n2 += x * x;
    }
    let inv = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 1.0 };
    for x in &mut vec_out {
        *x *= inv;
    }
    (best_sigma, vec_out)
}

// ============================================================================
// System F: Loewner & AAA Rational Approximation
// ============================================================================

/// Default maximum `|c_k|` bound for pole-guarded rational extrapolation weights.
pub const DEFAULT_RATIONAL_MAX_WEIGHT_ABS: f64 = 4.0;

/// Safe clamped Lagrange/Taylor fallback weights (`2nd -> 1st -> 0th`) on arbitrary
/// (possibly unsorted) `times`, choosing the points closest to `target_t`.
///
/// Always returns a `Vec<f64>` of length `times.len()` summing to `1.0` with every
/// entry finite and `|w_i| <= max_weight_abs` (when `times` is non-empty).
fn safe_taylor_fallback_weights(
    times: &[f64],
    target_t: f64,
    max_weight_abs: f64,
) -> Vec<f64> {
    let n = times.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f64; n];
    if n == 1 {
        out[0] = 1.0;
        return out;
    }

    // Sort indices by distance to target_t so we extrapolate from the nearest samples.
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        let da = (times[a] - target_t).abs();
        let db = (times[b] - target_t).abs();
        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Exact node hit check.
    let t_scale = times
        .iter()
        .fold(1.0_f64, |acc, &v| acc.max(v.abs()))
        .max(target_t.abs());
    if (times[idx[0]] - target_t).abs() <= 1e-12 * t_scale {
        out[idx[0]] = 1.0;
        return out;
    }

    // Try 2nd-order Lagrange on the 3 closest distinct nodes.
    if n >= 3 {
        let (i0, i1, i2) = (idx[0], idx[1], idx[2]);
        let (s0, s1, s2) = (times[i0], times[i1], times[i2]);
        let d0 = (s0 - s1) * (s0 - s2);
        let d1 = (s1 - s0) * (s1 - s2);
        let d2 = (s2 - s0) * (s2 - s1);
        if d0.abs() > 1e-24 && d1.abs() > 1e-24 && d2.abs() > 1e-24 {
            let w0 = ((target_t - s1) * (target_t - s2)) / d0;
            let w1 = ((target_t - s0) * (target_t - s2)) / d1;
            let w2 = ((target_t - s0) * (target_t - s1)) / d2;
            if w0.is_finite()
                && w1.is_finite()
                && w2.is_finite()
                && w0.abs() <= max_weight_abs
                && w1.abs() <= max_weight_abs
                && w2.abs() <= max_weight_abs
            {
                out[i0] = w0;
                out[i1] = w1;
                out[i2] = w2;
                return out;
            }
        }
    }

    // Try 1st-order linear extrapolation on the 2 closest distinct nodes.
    let (i0, i1) = (idx[0], idx[1]);
    let h = times[i0] - times[i1];
    if h.abs() > 1e-24 {
        let d = target_t - times[i0];
        let w0 = 1.0 + d / h;
        let w1 = -d / h;
        if w0.is_finite()
            && w1.is_finite()
            && w0.abs() <= max_weight_abs
            && w1.abs() <= max_weight_abs
        {
            out[i0] = w0;
            out[i1] = w1;
            return out;
        }
    }

    // 0th-order hold on the nearest node.
    out[idx[0]] = 1.0;
    out
}

/// Evaluate barycentric weights `c_k(target_t) = (w_k / (target_t - z_k)) / sum_j (w_j / (target_t - z_j))`
/// with strict pole-proximity guard. Returns `None` if a pole approaches `target_t` or any
/// `|c_k| > max_weight_abs`.
fn guarded_barycentric_weights(
    support_z: &[f64],
    bary_w: &[f64],
    target_t: f64,
    max_weight_abs: f64,
) -> Option<Vec<f64>> {
    let m = support_z.len();
    if m == 0 || m != bary_w.len() {
        return None;
    }
    if m == 1 {
        return Some(vec![1.0]);
    }

    let z_scale = support_z
        .iter()
        .fold(1.0_f64, |acc, &z| acc.max(z.abs()))
        .max(target_t.abs());

    // Exact support point check.
    for (k, &zk) in support_z.iter().enumerate() {
        if (target_t - zk).abs() <= 1e-12 * z_scale {
            let mut c = vec![0.0_f64; m];
            c[k] = 1.0;
            return Some(c);
        }
    }

    let mut terms = vec![0.0_f64; m];
    let mut denom = 0.0_f64;
    let mut denom_abs = 0.0_f64;
    for k in 0..m {
        let tk = bary_w[k] / (target_t - support_z[k]);
        if !tk.is_finite() {
            return None;
        }
        terms[k] = tk;
        denom += tk;
        denom_abs += tk.abs();
    }

    // Pole proximity check: denominator must not suffer near-total cancellation.
    if !denom.is_finite() || denom_abs <= 1e-30 || denom.abs() <= 1e-10 * denom_abs {
        return None;
    }

    let inv_d = 1.0 / denom;
    let mut c = vec![0.0_f64; m];
    for k in 0..m {
        let ck = terms[k] * inv_d;
        if !ck.is_finite() || ck.abs() > max_weight_abs {
            return None;
        }
        c[k] = ck;
    }
    Some(c)
}

/// Re-express a barycentric rational denominator $D(t) = \sum_{a=0}^{m-1} \frac{w_a}{t - z_a} = \frac{q(t)}{\prod_a (t - z_a)}$
/// on the `m` distinct nodes in `times` closest to `target_t`, preserving the EXACT pole
/// polynomial $q(t)$ while minimizing the Cauchy interpolation remainder $\prod_{j} (t^* - z'_j)$.
///
/// Algebraically yields $c'_j(t^*) = \frac{q(z'_j)}{q(t^*)} L_j(t^*)$ where $L_j$ are Lagrange
/// weights on the `m` nearest nodes: exact partition of unity ($\sum c'_j = 1$), exact on any
/// rational mode whose denominator divides $q(t)$, and strictly optimal extrapolation error across
/// all channels of a high-dimensional trajectory.
fn rebase_barycentric_to_nearest(
    support_z: &[f64],
    bary_w: &[f64],
    times: &[f64],
    target_t: f64,
) -> Option<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    let m = support_z.len();
    let n = times.len();
    if m < 2 || m != bary_w.len() || n < m {
        return None;
    }

    let t_scale = times
        .iter()
        .fold(1.0_f64, |acc, &v| acc.max(v.abs()))
        .max(target_t.abs());

    // Sort all indices by proximity to target_t and pick `m` distinct timestamps.
    let mut order: Vec<usize> = (0..n).filter(|&i| times[i].is_finite()).collect();
    order.sort_by(|&a, &b| {
        (times[a] - target_t)
            .abs()
            .partial_cmp(&(times[b] - target_t).abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut near_idx = Vec::with_capacity(m);
    let mut near_z = Vec::with_capacity(m);
    for idx in order {
        let z = times[idx];
        if !near_z.iter().any(|&ez: &f64| (ez - z).abs() <= 1e-12 * t_scale) {
            near_idx.push(idx);
            near_z.push(z);
            if near_idx.len() == m {
                break;
            }
        }
    }
    if near_idx.len() < m {
        return None;
    }

    // Evaluate pole polynomial q(t) = sum_a w_a * prod_{b != a} (t - support_z[b]).
    let eval_q = |t: f64| -> f64 {
        let mut q_val = 0.0_f64;
        for a in 0..m {
            let mut prod = bary_w[a];
            for b in 0..m {
                if b != a {
                    prod *= t - support_z[b];
                }
            }
            q_val += prod;
        }
        q_val
    };

    let mut w_prime = Vec::with_capacity(m);
    let mut w_norm2 = 0.0_f64;
    for j in 0..m {
        let zj = near_z[j];
        let mut denom = 1.0_f64;
        for k in 0..m {
            if k != j {
                denom *= zj - near_z[k];
            }
        }
        if denom.abs() <= 1e-30 {
            return None;
        }
        let wj = eval_q(zj) / denom;
        if !wj.is_finite() {
            return None;
        }
        w_norm2 += wj * wj;
        w_prime.push(wj);
    }
    if w_norm2 <= 1e-300 {
        return None;
    }
    let inv_norm = 1.0 / w_norm2.sqrt();
    for wj in &mut w_prime {
        *wj *= inv_norm;
    }
    Some((near_idx, near_z, w_prime))
}

/// Nakatsukasa–Sète–Trefethen (2018) AAA barycentric rational approximator.
///
/// Represents $r(t) = \frac{\sum_{j=0}^{m-1} w_j f_j / (t - z_j)}{\sum_{j=0}^{m-1} w_j / (t - z_j)}$
/// where support points $z_j$ are selected greedily by maximum residual and
/// barycentric weights $w_j$ come from the smallest right singular vector of the
/// Cauchy/Loewner matrix $A_{ij} = \frac{f_i - f_j}{z_i - z_j}$.
#[derive(Debug, Clone)]
pub struct AaaRational {
    /// Selected support points $z_{s_0}, \dots, z_{s_{m-1}}$.
    pub support_z: Vec<f64>,
    /// Function values at the support points.
    pub support_f: Vec<f64>,
    /// Indices of the selected support points inside the input `z` slice.
    pub support_indices: Vec<usize>,
    /// Unit-norm barycentric weights $w_0, \dots, w_{m-1}$.
    pub weights: Vec<f64>,
    /// Maximum absolute error across non-support sample points at termination.
    pub max_error: f64,
}

impl AaaRational {
    /// Fit a barycentric rational approximator to scalar data `(z, f)` via the
    /// Nakatsukasa–Sète–Trefethen (2018) AAA algorithm.
    ///
    /// - `tol`: relative stopping tolerance (e.g. `1e-12`).
    /// - `max_terms`: maximum number of barycentric support points $m$.
    pub fn fit(z: &[f64], f: &[f64], tol: f64, max_terms: usize) -> Self {
        assert_eq!(z.len(), f.len(), "AaaRational::fit: z and f length mismatch");
        let n = z.len();
        if n == 0 {
            return Self {
                support_z: Vec::new(),
                support_f: Vec::new(),
                support_indices: Vec::new(),
                weights: Vec::new(),
                max_error: 0.0,
            };
        }
        if n == 1 || max_terms <= 1 {
            return Self {
                support_z: vec![z[0]],
                support_f: vec![f[0]],
                support_indices: vec![0],
                weights: vec![1.0],
                max_error: 0.0,
            };
        }

        // Deduplicate near-identical sample abscissae while preserving original indices.
        let z_scale = z.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        let mut unique_idx: Vec<usize> = Vec::with_capacity(n);
        for i in 0..n {
            if !z[i].is_finite() || !f[i].is_finite() {
                continue;
            }
            if !unique_idx
                .iter()
                .any(|&u| (z[u] - z[i]).abs() <= 1e-13 * z_scale)
            {
                unique_idx.push(i);
            }
        }
        let nu = unique_idx.len();
        if nu == 0 {
            return Self {
                support_z: vec![z[0]],
                support_f: vec![0.0],
                support_indices: vec![0],
                weights: vec![1.0],
                max_error: 0.0,
            };
        }
        if nu == 1 {
            let u0 = unique_idx[0];
            return Self {
                support_z: vec![z[u0]],
                support_f: vec![f[u0]],
                support_indices: vec![u0],
                weights: vec![1.0],
                max_error: 0.0,
            };
        }

        let f_mean = unique_idx.iter().map(|&i| f[i]).sum::<f64>() / (nu as f64);
        let f_max_abs = unique_idx
            .iter()
            .fold(0.0_f64, |acc, &i| acc.max(f[i].abs()));
        let abs_tol = tol.max(0.0) * f_max_abs.max(1e-30);

        // Constant-function fast path.
        let spread = unique_idx
            .iter()
            .fold(0.0_f64, |acc, &i| acc.max((f[i] - f_mean).abs()));
        if spread <= abs_tol {
            let u0 = unique_idx[0];
            return Self {
                support_z: vec![z[u0]],
                support_f: vec![f[u0]],
                support_indices: vec![u0],
                weights: vec![1.0],
                max_error: spread,
            };
        }

        // Cap support count to `(nu + 1) / 2` so the Loewner matrix has at least `m - 1` rows
        // (unique 1D nullspace at `2m - 1 == nu`, overdetermined least squares for `2m - 1 < nu`).
        let m_limit = max_terms.min((nu + 1) / 2).max(1);

        let mut support: Vec<usize> = Vec::with_capacity(m_limit);
        let mut remaining: Vec<usize> = unique_idx.clone();
        let mut approx_rem = vec![f_mean; remaining.len()];

        let mut best: Option<Self> = None;

        for m in 1..=m_limit {
            if remaining.is_empty() {
                break;
            }
            // Greedy maximum-error support point selection.
            let mut worst_pos = 0usize;
            let mut worst_err = -1.0_f64;
            for (pos, &idx) in remaining.iter().enumerate() {
                let err = (f[idx] - approx_rem[pos]).abs();
                let score = if err.is_finite() { err } else { f64::MAX };
                if score > worst_err {
                    worst_err = score;
                    worst_pos = pos;
                }
            }
            let chosen = remaining.remove(worst_pos);
            support.push(chosen);

            let n_rem = remaining.len();
            if n_rem == 0 {
                // Degenerate: no remaining points left.
                if best.is_none() {
                    let sz: Vec<f64> = support.iter().map(|&i| z[i]).collect();
                    let sf: Vec<f64> = support.iter().map(|&i| f[i]).collect();
                    let w = vec![1.0 / (m as f64).sqrt(); m];
                    best = Some(Self {
                        support_z: sz,
                        support_f: sf,
                        support_indices: support.clone(),
                        weights: w,
                        max_error: 0.0,
                    });
                }
                break;
            }

            // Build Cauchy/Loewner matrix A (n_rem x m): A_{r, j} = (f_{J[r]} - f_{S[j]}) / (z_{J[r]} - z_{S[j]}).
            let mut loewner = vec![0.0_f64; n_rem * m];
            for (r, &ri) in remaining.iter().enumerate() {
                let zr = z[ri];
                let fr = f[ri];
                for (j, &sj) in support.iter().enumerate() {
                    loewner[r * m + j] = (fr - f[sj]) / (zr - z[sj]);
                }
            }

            let (_sigma_min, w) = smallest_right_singular_vector_f64(&loewner, n_rem, m);

            // Evaluate current barycentric rational approximation at all remaining nodes.
            approx_rem.resize(n_rem, 0.0);
            let mut max_err = 0.0_f64;
            let mut all_finite = true;
            for (r, &ri) in remaining.iter().enumerate() {
                let zr = z[ri];
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                let mut den_abs = 0.0_f64;
                for (j, &sj) in support.iter().enumerate() {
                    let c = w[j] / (zr - z[sj]);
                    num += c * f[sj];
                    den += c;
                    den_abs += c.abs();
                }
                if den.abs() <= 1e-30 * den_abs.max(1e-30) || !num.is_finite() || !den.is_finite() {
                    approx_rem[r] = f64::INFINITY;
                    max_err = f64::INFINITY;
                    all_finite = false;
                } else {
                    let val = num / den;
                    approx_rem[r] = val;
                    let err = (f[ri] - val).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }

            let should_update = match &best {
                None => true,
                Some(prev) => all_finite && max_err <= prev.max_error,
            };
            if should_update {
                best = Some(Self {
                    support_z: support.iter().map(|&i| z[i]).collect(),
                    support_f: support.iter().map(|&i| f[i]).collect(),
                    support_indices: support.clone(),
                    weights: w,
                    max_error: max_err,
                });
            }

            if all_finite && max_err <= abs_tol {
                break;
            }
        }

        best.unwrap_or_else(|| Self {
            support_z: vec![z[unique_idx[0]]],
            support_f: vec![f[unique_idx[0]]],
            support_indices: vec![unique_idx[0]],
            weights: vec![1.0],
            max_error: spread,
        })
    }

    /// Fit a barycentric rational approximator via Mayo–Antoulas (2007) interlaced
    /// Loewner partitioning (alternating right/support and left/test sets, always
    /// placing the newest/endpoint abscissa in the support set).
    pub fn fit_interlaced_loewner(z: &[f64], f: &[f64], max_terms: usize) -> Self {
        assert_eq!(z.len(), f.len());
        let n = z.len();
        if n <= 1 || max_terms <= 1 {
            return Self::fit(z, f, 1e-12, max_terms);
        }

        let z_scale = z.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        let mut sorted_idx: Vec<usize> = Vec::with_capacity(n);
        for i in 0..n {
            if z[i].is_finite()
                && f[i].is_finite()
                && !sorted_idx
                    .iter()
                    .any(|&u| (z[u] - z[i]).abs() <= 1e-13 * z_scale)
            {
                sorted_idx.push(i);
            }
        }
        sorted_idx.sort_by(|&a, &b| z[a].partial_cmp(&z[b]).unwrap_or(std::cmp::Ordering::Equal));
        let nu = sorted_idx.len();
        if nu <= 2 {
            return Self::fit(z, f, 1e-12, max_terms);
        }

        // Constant fast path.
        let f_mean = sorted_idx.iter().map(|&i| f[i]).sum::<f64>() / (nu as f64);
        let f_max_abs = sorted_idx
            .iter()
            .fold(0.0_f64, |acc, &i| acc.max(f[i].abs()));
        let spread = sorted_idx
            .iter()
            .fold(0.0_f64, |acc, &i| acc.max((f[i] - f_mean).abs()));
        if spread <= 1e-13 * f_max_abs.max(1e-30) {
            let last = *sorted_idx.last().unwrap();
            return Self {
                support_z: vec![z[last]],
                support_f: vec![f[last]],
                support_indices: vec![last],
                weights: vec![1.0],
                max_error: spread,
            };
        }

        // Interlace backwards from the newest (largest z) sample so the endpoint is ALWAYS
        // a support node: S = {nu-1, nu-3, ...}, J = {nu-2, nu-4, ...}.
        let m_limit = max_terms.min((nu + 1) / 2).max(2);
        let mut support = Vec::with_capacity(m_limit);
        let mut test = Vec::with_capacity(nu);
        for (rev_k, &orig_idx) in sorted_idx.iter().rev().enumerate() {
            if rev_k % 2 == 0 && support.len() < m_limit {
                support.push(orig_idx);
            } else {
                test.push(orig_idx);
            }
        }
        let m = support.len();
        let n_test = test.len();

        let mut loewner = vec![0.0_f64; n_test * m];
        for (r, &ri) in test.iter().enumerate() {
            for (j, &sj) in support.iter().enumerate() {
                loewner[r * m + j] = (f[ri] - f[sj]) / (z[ri] - z[sj]);
            }
        }
        let (_sigma_min, w) = smallest_right_singular_vector_f64(&loewner, n_test, m);

        let mut max_err = 0.0_f64;
        for &ri in &test {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (j, &sj) in support.iter().enumerate() {
                let c = w[j] / (z[ri] - z[sj]);
                num += c * f[sj];
                den += c;
            }
            if den.abs() > 1e-30 {
                max_err = max_err.max((f[ri] - num / den).abs());
            } else {
                max_err = f64::INFINITY;
            }
        }

        Self {
            support_z: support.iter().map(|&i| z[i]).collect(),
            support_f: support.iter().map(|&i| f[i]).collect(),
            support_indices: support,
            weights: w,
            max_error: max_err,
        }
    }

    /// Evaluate the rational approximator $r(t)$ with safe pole guard.
    ///
    /// If `t` coincides with a support node $z_j$, returns $f_j$ exactly.
    /// If a pole approaches `t` (near-vanishing denominator), falls back cleanly
    /// to clamped polynomial/Taylor interpolation over the support nodes.
    pub fn eval(&self, t: f64) -> f64 {
        let m = self.support_z.len();
        if m == 0 {
            return 0.0;
        }
        if m == 1 {
            return self.support_f[0];
        }

        let z_scale = self
            .support_z
            .iter()
            .fold(1.0_f64, |acc, &z| acc.max(z.abs()))
            .max(t.abs());
        for k in 0..m {
            if (t - self.support_z[k]).abs() <= 1e-12 * z_scale {
                return self.support_f[k];
            }
        }

        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        let mut den_abs = 0.0_f64;
        for k in 0..m {
            let term = self.weights[k] / (t - self.support_z[k]);
            num += term * self.support_f[k];
            den += term;
            den_abs += term.abs();
        }
        if den.is_finite() && num.is_finite() && den.abs() > 1e-12 * den_abs.max(1e-30) {
            num / den
        } else {
            // Smooth fallback if a spurious pole lands right on `t`.
            let w = safe_taylor_fallback_weights(&self.support_z, t, DEFAULT_RATIONAL_MAX_WEIGHT_ABS);
            w.iter()
                .zip(self.support_f.iter())
                .map(|(&wk, &fk)| wk * fk)
                .sum()
        }
    }

    /// Compute pole-guarded linear-combination weights `c` of length `times.len()`
    /// such that $\hat{y}(t^*) = \sum_k c_k y_k$ matches the barycentric rational
    /// extrapolation, with $\sum_k c_k = 1$.
    ///
    /// Falls back smoothly to clamped 2nd-order -> 1st-order -> 0th-order Taylor
    /// weights whenever a pole approaches `target_t` or any `|c_k| > max_weight_abs`.
    pub fn extrapolate_weights_capped(
        &self,
        times: &[f64],
        target_t: f64,
        max_weight_abs: f64,
    ) -> Vec<f64> {
        let n = times.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![1.0];
        }
        if n == 2 || self.support_z.len() < 2 {
            // With only 2 points or constant fit, linear/clamped Taylor is optimal.
            return safe_taylor_fallback_weights(times, target_t, max_weight_abs);
        }

        if let Some(c_supp) =
            guarded_barycentric_weights(&self.support_z, &self.weights, target_t, max_weight_abs)
        {
            let t_scale = times
                .iter()
                .fold(1.0_f64, |acc, &v| acc.max(v.abs()))
                .max(1.0);
            let mut out = vec![0.0_f64; n];
            let mut mapped_all = true;
            for (k, &sz) in self.support_z.iter().enumerate() {
                let target_idx = self
                    .support_indices
                    .get(k)
                    .copied()
                    .filter(|&idx| idx < n && (times[idx] - sz).abs() <= 1e-9 * t_scale)
                    .or_else(|| {
                        times
                            .iter()
                            .enumerate()
                            .min_by(|(_, a), (_, b)| {
                                (*a - sz)
                                    .abs()
                                    .partial_cmp(&(*b - sz).abs())
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .filter(|(_, &v)| (v - sz).abs() <= 1e-6 * t_scale)
                            .map(|(idx, _)| idx)
                    });
                if let Some(idx) = target_idx {
                    out[idx] += c_supp[k];
                } else {
                    mapped_all = false;
                    break;
                }
            }
            if mapped_all
                && out.iter().all(|v| v.is_finite() && v.abs() <= max_weight_abs)
                && (out.iter().sum::<f64>() - 1.0).abs() <= 1e-6
            {
                return out;
            }
        }

        safe_taylor_fallback_weights(times, target_t, max_weight_abs)
    }

    /// Compute pole-guarded rational extrapolation weights using
    /// [`DEFAULT_RATIONAL_MAX_WEIGHT_ABS`] (`4.0`).
    pub fn extrapolate_weights(&self, times: &[f64], target_t: f64) -> Vec<f64> {
        self.extrapolate_weights_capped(times, target_t, DEFAULT_RATIONAL_MAX_WEIGHT_ABS)
    }
}

/// Set-Valued AAA / Loewner vector trajectory surrogate for high-dimensional states.
///
/// Given $m$ trajectory snapshots $(t_0, y_0), \dots, (t_{m-1}, y_{m-1})$ with $y_k \in \mathbb{R}^D$,
/// constructs the exact $m \times m$ shifted Gram matrix in **one memory pass** ($O(m^2 D)$ FLOPs,
/// $O(m D)$ bandwidth), extracts the dominant orthonormal trajectory modes via $m \times m$ Jacobi
/// eigendecomposition, and solves the shared-denominator Set-Valued AAA or interlaced Loewner
/// problem in $O(m^4)$ time — microseconds even for $D = 16\text{M}$ diffusion latents!
#[derive(Debug, Clone)]
pub struct LoewnerSurrogate {
    /// Selected support timestamps $z_{s_0}, \dots, z_{s_{r-1}}$.
    pub support_z: Vec<f64>,
    /// Indices of the selected support snapshots inside the input `times` slice.
    pub support_indices: Vec<usize>,
    /// Shared barycentric weights $w_0, \dots, w_{r-1}$ across all $D$ channels.
    pub weights: Vec<f64>,
    /// Relative residual across non-support snapshots in the projected subspace.
    pub rel_error: f64,
}

impl LoewnerSurrogate {
    /// Extract principal scalar trajectory modes `modes[p][k] = sigma_p * V[k, p]`
    /// from the centered `m x m` Gram matrix of `m` high-dimensional vectors.
    fn extract_gram_modes(gram_raw: &[f64], m: usize) -> Vec<Vec<f64>> {
        if m <= 1 {
            return Vec::new();
        }
        // Double-center the shifted Gram matrix: G_c = H * G * H, H = I - (1/m) 1 1^T.
        let inv_m = 1.0 / (m as f64);
        let mut row_mean = vec![0.0_f64; m];
        let mut grand_mean = 0.0_f64;
        for i in 0..m {
            let mut s = 0.0_f64;
            for j in 0..m {
                s += gram_raw[i * m + j];
            }
            row_mean[i] = s * inv_m;
            grand_mean += row_mean[i];
        }
        grand_mean *= inv_m;

        let mut g_centered = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in 0..m {
                g_centered[i * m + j] =
                    gram_raw[i * m + j] - row_mean[i] - row_mean[j] + grand_mean;
            }
        }

        let (eigvals, eigvecs) = jacobi_sym_eig_desc_f64(&g_centered, m);
        let max_ev = eigvals.first().copied().unwrap_or(0.0);
        if max_ev <= 1e-28 {
            return Vec::new();
        }

        // Keep significant principal modes weighted by singular value `sigma_p`, so dominant
        // trajectory energy anchors the rational poles without spurious mode cancellation.
        let mut modes = Vec::new();
        for p in 0..m.min(4) {
            if eigvals[p] <= 1e-12 * max_ev {
                break;
            }
            let sigma = eigvals[p].sqrt();
            let mut mode = Vec::with_capacity(m);
            for k in 0..m {
                mode.push(sigma * eigvecs[p * m + k]);
            }
            modes.push(mode);
        }
        modes
    }

    /// Core shared-denominator Set-Valued AAA / interlaced Loewner fit on extracted modes.
    fn fit_from_modes(
        times: &[f64],
        modes: &[Vec<f64>],
        tol: f64,
        max_terms: usize,
        interlaced: bool,
    ) -> Self {
        let n = times.len();
        if n == 0 {
            return Self {
                support_z: Vec::new(),
                support_indices: Vec::new(),
                weights: Vec::new(),
                rel_error: 0.0,
            };
        }
        if n <= 2 || modes.is_empty() || max_terms <= 1 {
            return Self {
                support_z: vec![times[0]],
                support_indices: vec![0],
                weights: vec![1.0],
                rel_error: 0.0,
            };
        }

        // Single-mode trajectory reduces identically to scalar AAA / interlaced Loewner.
        if modes.len() == 1 {
            let aaa = if interlaced {
                AaaRational::fit_interlaced_loewner(times, &modes[0], max_terms)
            } else {
                AaaRational::fit(times, &modes[0], tol, max_terms)
            };
            let scale = modes[0]
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(1e-30);
            return Self {
                support_z: aaa.support_z,
                support_indices: aaa.support_indices,
                weights: aaa.weights,
                rel_error: aaa.max_error / scale,
            };
        }

        let z_scale = times.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        let mut unique_idx: Vec<usize> = Vec::with_capacity(n);
        for i in 0..n {
            if times[i].is_finite()
                && !unique_idx
                    .iter()
                    .any(|&u| (times[u] - times[i]).abs() <= 1e-13 * z_scale)
            {
                unique_idx.push(i);
            }
        }
        let nu = unique_idx.len();
        if nu <= 2 {
            return Self {
                support_z: vec![times[0]],
                support_indices: vec![0],
                weights: vec![1.0],
                rel_error: 0.0,
            };
        }

        let n_modes = modes.len();
        let energy_scale = unique_idx
            .iter()
            .map(|&i| {
                modes
                    .iter()
                    .map(|mode| mode[i] * mode[i])
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0_f64, f64::max)
            .max(1e-30);

        let m_limit = max_terms.min((nu + 1) / 2).max(2);

        if interlaced {
            let mut sorted = unique_idx.clone();
            sorted.sort_by(|&a, &b| {
                times[a]
                    .partial_cmp(&times[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut support = Vec::with_capacity(m_limit);
            let mut test = Vec::with_capacity(nu);
            for (rev_k, &orig_idx) in sorted.iter().rev().enumerate() {
                if rev_k % 2 == 0 && support.len() < m_limit {
                    support.push(orig_idx);
                } else {
                    test.push(orig_idx);
                }
            }
            let m = support.len();
            let n_test = test.len();
            let rows = n_test * n_modes;
            let mut loewner = vec![0.0_f64; rows * m];
            for p in 0..n_modes {
                for (r, &ri) in test.iter().enumerate() {
                    let row = p * n_test + r;
                    for (j, &sj) in support.iter().enumerate() {
                        loewner[row * m + j] =
                            (modes[p][ri] - modes[p][sj]) / (times[ri] - times[sj]);
                    }
                }
            }
            let (_sigma_min, w) = smallest_right_singular_vector_f64(&loewner, rows, m);

            let mut max_err = 0.0_f64;
            for &ri in &test {
                let mut den = 0.0_f64;
                for (j, &sj) in support.iter().enumerate() {
                    den += w[j] / (times[ri] - times[sj]);
                }
                if den.abs() <= 1e-30 {
                    max_err = f64::INFINITY;
                    break;
                }
                let mut err2 = 0.0_f64;
                for mode in modes {
                    let mut num = 0.0_f64;
                    for (j, &sj) in support.iter().enumerate() {
                        num += (w[j] / (times[ri] - times[sj])) * mode[sj];
                    }
                    let d = mode[ri] - num / den;
                    err2 += d * d;
                }
                max_err = max_err.max(err2.sqrt());
            }

            return Self {
                support_z: support.iter().map(|&i| times[i]).collect(),
                support_indices: support,
                weights: w,
                rel_error: max_err / energy_scale,
            };
        }

        // Set-Valued AAA (Lietaert–Meerbergen–Pérez–Vandereycken 2022) across principal modes.
        let abs_tol = tol.max(0.0) * energy_scale;
        let mut support: Vec<usize> = Vec::with_capacity(m_limit);
        let mut remaining: Vec<usize> = unique_idx;

        let mode_means: Vec<f64> = modes
            .iter()
            .map(|mode| remaining.iter().map(|&i| mode[i]).sum::<f64>() / (nu as f64))
            .collect();
        let mut rem_err: Vec<f64> = remaining
            .iter()
            .map(|&i| {
                modes
                    .iter()
                    .enumerate()
                    .map(|(p, mode)| {
                        let d = mode[i] - mode_means[p];
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();

        let mut best: Option<Self> = None;

        for m in 1..=m_limit {
            if remaining.is_empty() {
                break;
            }
            let mut worst_pos = 0usize;
            let mut worst_val = -1.0_f64;
            for (pos, &e) in rem_err.iter().enumerate() {
                let s = if e.is_finite() { e } else { f64::MAX };
                if s > worst_val {
                    worst_val = s;
                    worst_pos = pos;
                }
            }
            let chosen = remaining.remove(worst_pos);
            support.push(chosen);

            let n_rem = remaining.len();
            if n_rem == 0 {
                break;
            }

            let rows = n_rem * n_modes;
            let mut loewner = vec![0.0_f64; rows * m];
            for p in 0..n_modes {
                for (r, &ri) in remaining.iter().enumerate() {
                    let row = p * n_rem + r;
                    for (j, &sj) in support.iter().enumerate() {
                        loewner[row * m + j] =
                            (modes[p][ri] - modes[p][sj]) / (times[ri] - times[sj]);
                    }
                }
            }
            let (_sigma_min, w) = smallest_right_singular_vector_f64(&loewner, rows, m);

            rem_err.resize(n_rem, 0.0);
            let mut max_err = 0.0_f64;
            let mut all_finite = true;
            for (r, &ri) in remaining.iter().enumerate() {
                let mut den = 0.0_f64;
                let mut den_abs = 0.0_f64;
                for (j, &sj) in support.iter().enumerate() {
                    let c = w[j] / (times[ri] - times[sj]);
                    den += c;
                    den_abs += c.abs();
                }
                if den.abs() <= 1e-30 * den_abs.max(1e-30) || !den.is_finite() {
                    rem_err[r] = f64::INFINITY;
                    max_err = f64::INFINITY;
                    all_finite = false;
                } else {
                    let mut err2 = 0.0_f64;
                    for mode in modes {
                        let mut num = 0.0_f64;
                        for (j, &sj) in support.iter().enumerate() {
                            num += (w[j] / (times[ri] - times[sj])) * mode[sj];
                        }
                        let d = mode[ri] - num / den;
                        err2 += d * d;
                    }
                    let e = err2.sqrt();
                    rem_err[r] = e;
                    if e > max_err {
                        max_err = e;
                    }
                }
            }

            let rel_err = max_err / energy_scale;
            let should_update = match &best {
                None => true,
                Some(prev) => all_finite && rel_err <= prev.rel_error,
            };
            if should_update {
                best = Some(Self {
                    support_z: support.iter().map(|&i| times[i]).collect(),
                    support_indices: support.clone(),
                    weights: w,
                    rel_error: rel_err,
                });
            }

            if all_finite && max_err <= abs_tol {
                break;
            }
        }

        best.unwrap_or_else(|| Self {
            support_z: vec![times[0]],
            support_indices: vec![0],
            weights: vec![1.0],
            rel_error: 1.0,
        })
    }

    /// Build shifted `m x m` Gram matrix `G[i, j] = <y_i - y_0, y_j - y_0>` in one
    /// memory pass over `f32` snapshots ($O(m D)$ bandwidth).
    fn shifted_gram_f32(snapshots: &[&[f32]]) -> Vec<f64> {
        let m = snapshots.len();
        let d = snapshots[0].len();
        let mut gram = vec![0.0_f64; m * m];
        let y0 = snapshots[0];
        let mut delta = vec![0.0_f64; m];
        for idx in 0..d {
            let base = y0[idx] as f64;
            delta[0] = 0.0;
            for k in 1..m {
                delta[k] = (snapshots[k][idx] as f64) - base;
            }
            for i in 1..m {
                let di = delta[i];
                let row = i * m;
                for j in i..m {
                    gram[row + j] += di * delta[j];
                }
            }
        }
        for i in 1..m {
            for j in i..m {
                gram[j * m + i] = gram[i * m + j];
            }
        }
        gram
    }

    /// Fit a Set-Valued AAA rational trajectory surrogate to `m` `f32` vector snapshots
    /// `(times[k], snapshots[k])` of equal dimension `D`.
    ///
    /// Runs in a single memory pass over `snapshots` ($O(m D)$ bandwidth) + $O(m^3)$ small SVD.
    pub fn fit(times: &[f64], snapshots: &[&[f32]], tol: f64, max_terms: usize) -> Self {
        assert_eq!(times.len(), snapshots.len());
        let m = snapshots.len();
        if m <= 2 || snapshots[0].is_empty() {
            return Self::fit_from_modes(times, &[], tol, max_terms, false);
        }
        let d = snapshots[0].len();
        for s in snapshots {
            assert_eq!(s.len(), d, "LoewnerSurrogate::fit: inconsistent snapshot length");
        }
        let gram = Self::shifted_gram_f32(snapshots);
        let modes = Self::extract_gram_modes(&gram, m);
        Self::fit_from_modes(times, &modes, tol, max_terms, false)
    }

    /// Fit an interlaced Mayo–Antoulas Loewner rational trajectory surrogate to `f32` vector snapshots.
    pub fn fit_loewner(times: &[f64], snapshots: &[&[f32]], max_terms: usize) -> Self {
        assert_eq!(times.len(), snapshots.len());
        let m = snapshots.len();
        if m <= 2 || snapshots[0].is_empty() {
            return Self::fit_from_modes(times, &[], 1e-12, max_terms, true);
        }
        let d = snapshots[0].len();
        for s in snapshots {
            assert_eq!(
                s.len(),
                d,
                "LoewnerSurrogate::fit_loewner: inconsistent snapshot length"
            );
        }
        let gram = Self::shifted_gram_f32(snapshots);
        let modes = Self::extract_gram_modes(&gram, m);
        Self::fit_from_modes(times, &modes, 1e-12, max_terms, true)
    }

    /// Fit a Set-Valued AAA rational trajectory surrogate to `f64` vector snapshots.
    pub fn fit_f64(times: &[f64], snapshots: &[&[f64]], tol: f64, max_terms: usize) -> Self {
        assert_eq!(times.len(), snapshots.len());
        let m = snapshots.len();
        if m <= 2 || snapshots[0].is_empty() {
            return Self::fit_from_modes(times, &[], tol, max_terms, false);
        }
        let d = snapshots[0].len();
        for s in snapshots {
            assert_eq!(s.len(), d);
        }

        let mut gram = vec![0.0_f64; m * m];
        let y0 = snapshots[0];
        let mut delta = vec![0.0_f64; m];
        for idx in 0..d {
            let base = y0[idx];
            delta[0] = 0.0;
            for k in 1..m {
                delta[k] = snapshots[k][idx] - base;
            }
            for i in 1..m {
                let di = delta[i];
                let row = i * m;
                for j in i..m {
                    gram[row + j] += di * delta[j];
                }
            }
        }
        for i in 1..m {
            for j in i..m {
                gram[j * m + i] = gram[i * m + j];
            }
        }

        let modes = Self::extract_gram_modes(&gram, m);
        Self::fit_from_modes(times, &modes, tol, max_terms, false)
    }

    /// Compute pole-guarded scalar extrapolation weights `c` of length `times.len()`
    /// summing to `1.0` for rational vector extrapolation $\hat{y}(t^*) = \sum_k c_k y_k$.
    ///
    /// Re-bases the discovered pole polynomial $q(t)$ onto the `m` snapshots nearest to
    /// `target_t` so every channel benefits from both exact shared poles and minimal
    /// Cauchy extrapolation remainder $\prod (t^* - z'_j)$.
    pub fn extrapolate_weights(
        &self,
        times: &[f64],
        target_t: f64,
        max_weight_abs: f64,
    ) -> Vec<f64> {
        let n = times.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![1.0];
        }
        if n == 2 || self.support_z.len() < 2 {
            return safe_taylor_fallback_weights(times, target_t, max_weight_abs);
        }

        // First try pole-preserving re-basing onto the `m` snapshots nearest to `target_t`.
        if let Some((near_idx, near_z, near_w)) =
            rebase_barycentric_to_nearest(&self.support_z, &self.weights, times, target_t)
        {
            if let Some(c_near) =
                guarded_barycentric_weights(&near_z, &near_w, target_t, max_weight_abs)
            {
                let mut out = vec![0.0_f64; n];
                for (k, &idx) in near_idx.iter().enumerate() {
                    out[idx] += c_near[k];
                }
                if out.iter().all(|v| v.is_finite() && v.abs() <= max_weight_abs)
                    && (out.iter().sum::<f64>() - 1.0).abs() <= 1e-6
                {
                    return out;
                }
            }
        }

        // Fallback to original support nodes if re-basing hit a pole/weight bound.
        if let Some(c_supp) =
            guarded_barycentric_weights(&self.support_z, &self.weights, target_t, max_weight_abs)
        {
            let t_scale = times
                .iter()
                .fold(1.0_f64, |acc, &v| acc.max(v.abs()))
                .max(1.0);
            let mut out = vec![0.0_f64; n];
            let mut ok = true;
            for (k, &sz) in self.support_z.iter().enumerate() {
                let target_idx = self
                    .support_indices
                    .get(k)
                    .copied()
                    .filter(|&idx| idx < n && (times[idx] - sz).abs() <= 1e-9 * t_scale);
                if let Some(idx) = target_idx {
                    out[idx] += c_supp[k];
                } else {
                    ok = false;
                    break;
                }
            }
            if ok
                && out.iter().all(|v| v.is_finite() && v.abs() <= max_weight_abs)
                && (out.iter().sum::<f64>() - 1.0).abs() <= 1e-6
            {
                return out;
            }
        }

        safe_taylor_fallback_weights(times, target_t, max_weight_abs)
    }

    /// Evaluate the rational vector extrapolation $\hat{y}(t^*) = \sum_k c_k y_k$ in `f32`.
    pub fn extrapolate_f32(
        &self,
        times: &[f64],
        snapshots: &[&[f32]],
        target_t: f64,
        max_weight_abs: f64,
    ) -> Vec<f32> {
        assert_eq!(times.len(), snapshots.len());
        if snapshots.is_empty() {
            return Vec::new();
        }
        let d = snapshots[0].len();
        let w = self.extrapolate_weights(times, target_t, max_weight_abs);
        let mut out = vec![0.0_f32; d];
        for (k, &wk) in w.iter().enumerate() {
            if wk.abs() <= 1e-15 {
                continue;
            }
            let wf = wk as f32;
            let src = snapshots[k];
            for i in 0..d {
                out[i] += wf * src[i];
            }
        }
        out
    }

    /// Evaluate the rational vector extrapolation $\hat{y}(t^*) = \sum_k c_k y_k$ in `f64`.
    pub fn extrapolate_f64(
        &self,
        times: &[f64],
        snapshots: &[&[f64]],
        target_t: f64,
        max_weight_abs: f64,
    ) -> Vec<f64> {
        assert_eq!(times.len(), snapshots.len());
        if snapshots.is_empty() {
            return Vec::new();
        }
        let d = snapshots[0].len();
        let w = self.extrapolate_weights(times, target_t, max_weight_abs);
        let mut out = vec![0.0_f64; d];
        for (k, &wk) in w.iter().enumerate() {
            if wk.abs() <= 1e-15 {
                continue;
            }
            let src = snapshots[k];
            for i in 0..d {
                out[i] += wk * src[i];
            }
        }
        out
    }
}

// ============================================================================
// System E: Parareal / MGRIT Parallel-in-Time Diffusion Solver
// ============================================================================

/// Configuration for Lions–Maday–Turinici (2001) Parareal parallel-in-time ODE integration.
#[derive(Debug, Clone, Copy)]
pub struct PararealConfig {
    /// Relative L2 convergence tolerance across all time slices.
    pub tol: f64,
    /// Maximum Parareal iterations (internally hard-capped to `<= N` slices, where
    /// Parareal is mathematically guaranteed to reach the exact sequential fine trajectory).
    pub max_iters: usize,
}

impl Default for PararealConfig {
    fn default() -> Self {
        Self {
            tol: 1e-5,
            max_iters: 8,
        }
    }
}

/// Output of [`parareal_solve`] or [`parareal_solve_batched`].
#[derive(Debug, Clone)]
pub struct PararealResult {
    /// Converged trajectory `[x(t_0), x(t_1), ..., x(t_N)]` of length `times.len()`.
    pub trajectory: Vec<Vec<f32>>,
    /// Final state `x(t_N)`.
    pub final_state: Vec<f32>,
    /// Number of parallel Parareal correction iterations executed.
    pub iterations: usize,
    /// Whether relative trajectory change dropped below `config.tol` (or reached exactness).
    pub converged: bool,
    /// Max per-slice relative L2 update after each iteration.
    pub residual_history: Vec<f64>,
    /// Total fine slice evaluations executed across all parallel rounds.
    pub fine_evals: usize,
    /// Total coarse slice evaluations executed sequentially.
    pub coarse_evals: usize,
}

/// Exact Lions–Maday–Turinici (2001) Parareal parallel-in-time ODE solver.
///
/// Integrates over time grid `times = [t_0, t_1, ..., t_N]` (supports both forward
/// $t_0 < \dots < t_N$ and backward $\sigma_0 > \dots > \sigma_N$ diffusion schedules):
///
/// 1. Sequential coarse initialization $x_{k+1}^{(0)} = \mathcal{G}_k(x_k^{(0)})$.
/// 2. Parallel fine propagation across all non-exact slices via Rayon `into_par_iter()`.
/// 3. Exact sequential predictor-corrector update:
///    $$x_{k+1}^{(m+1)} = \mathcal{G}_k(x_k^{(m+1)}) + \mathcal{F}_k(x_k^{(m)}) - \mathcal{G}_k(x_k^{(m)})$$
///
/// Already-exact leading slices (`0..exact_prefix`) are locked so no redundant fine or
/// coarse evaluations are performed, and iteration count is hard-capped at `min(max_iters, N)`.
pub fn parareal_solve<G, F>(
    times: &[f32],
    x0: &[f32],
    coarse_step: G,
    fine_step: F,
    config: PararealConfig,
) -> PararealResult
where
    G: Fn(usize, f32, f32, &[f32]) -> Vec<f32>,
    F: Fn(usize, f32, f32, &[f32]) -> Vec<f32> + Sync,
{
    parareal_solve_batched(
        times,
        x0,
        coarse_step,
        |slices| {
            slices
                .into_par_iter()
                .map(|&(k, t0, t1, state)| fine_step(k, t0, t1, state))
                .collect()
        },
        config,
    )
}

/// Batched Parareal parallel-in-time ODE solver for single-GPU batched diffusion.
///
/// Identical mathematically to [`parareal_solve`], but invokes `fine_batch` ONCE per
/// Parareal iteration with all active `(slice_idx, t_start, t_end, state)` tuples so a
/// GPU denoiser loads model weights once across all parallel timesteps simultaneously.
pub fn parareal_solve_batched<G, FB>(
    times: &[f32],
    x0: &[f32],
    coarse_step: G,
    fine_batch: FB,
    config: PararealConfig,
) -> PararealResult
where
    G: Fn(usize, f32, f32, &[f32]) -> Vec<f32>,
    FB: Fn(&[(usize, f32, f32, &[f32])]) -> Vec<Vec<f32>>,
{
    if times.len() <= 1 {
        let state = x0.to_vec();
        return PararealResult {
            trajectory: vec![state.clone()],
            final_state: state,
            iterations: 0,
            converged: true,
            residual_history: Vec::new(),
            fine_evals: 0,
            coarse_evals: 0,
        };
    }

    let n = times.len() - 1;
    let d = x0.len();
    let max_iters = config.max_iters.clamp(1, n);

    // Iteration 0: sequential coarse predictor sweep G.
    let mut u: Vec<Vec<f32>> = Vec::with_capacity(n + 1);
    let mut g_prev: Vec<Vec<f32>> = Vec::with_capacity(n);
    u.push(x0.to_vec());
    let mut coarse_evals = 0usize;
    let mut fine_evals = 0usize;

    for k in 0..n {
        let gk = coarse_step(k, times[k], times[k + 1], &u[k]);
        assert_eq!(gk.len(), d, "parareal: coarse_step returned wrong state dim");
        coarse_evals += 1;
        u.push(gk.clone());
        g_prev.push(gk);
    }

    let mut exact_prefix = 0usize;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut residual_history = Vec::with_capacity(max_iters);

    for _iter in 0..max_iters {
        if exact_prefix >= n {
            converged = true;
            break;
        }
        iterations += 1;

        // Parallel / batched fine propagation on active slices `exact_prefix..n`.
        let batch_req: Vec<(usize, f32, f32, &[f32])> = (exact_prefix..n)
            .map(|k| (k, times[k], times[k + 1], u[k].as_slice()))
            .collect();
        let fine_out = fine_batch(&batch_req);
        assert_eq!(
            fine_out.len(),
            n - exact_prefix,
            "parareal: fine_batch returned wrong slice count"
        );
        fine_evals += fine_out.len();

        // Sequential coarse predictor-corrector update.
        let mut u_next = vec![Vec::new(); n + 1];
        for k in 0..=exact_prefix {
            u_next[k] = u[k].clone();
        }

        // First active slice `k = exact_prefix`: since `u_next[k] == u[k]`,
        // `G(u_next[k]) - G(u[k]) == 0`, so `u_next[k + 1] = F(u[k])` is exact.
        let f_first = &fine_out[0];
        assert_eq!(f_first.len(), d, "parareal: fine_step returned wrong state dim");
        u_next[exact_prefix + 1] = f_first.clone();

        for k in (exact_prefix + 1)..n {
            let fk = &fine_out[k - exact_prefix];
            assert_eq!(fk.len(), d, "parareal: fine_step returned wrong state dim");
            let g_new = coarse_step(k, times[k], times[k + 1], &u_next[k]);
            assert_eq!(g_new.len(), d, "parareal: coarse_step returned wrong state dim");
            coarse_evals += 1;

            let g_old = &g_prev[k];
            let mut next_state = vec![0.0_f32; d];
            for i in 0..d {
                next_state[i] = (g_new[i] as f64 + fk[i] as f64 - g_old[i] as f64) as f32;
            }
            g_prev[k] = g_new;
            u_next[k + 1] = next_state;
        }

        // Relative L2 convergence metric: max over slices k=1..=n.
        let mut max_rel_diff = 0.0_f64;
        for k in (exact_prefix + 1)..=n {
            let mut diff2 = 0.0_f64;
            let mut norm2 = 0.0_f64;
            for i in 0..d {
                let a = u_next[k][i] as f64;
                let b = u[k][i] as f64;
                let diff = a - b;
                diff2 += diff * diff;
                norm2 += a * a;
            }
            let rel = diff2.sqrt() / norm2.sqrt().max(1e-12);
            if rel > max_rel_diff {
                max_rel_diff = rel;
            }
        }
        residual_history.push(max_rel_diff);
        u = u_next;
        exact_prefix += 1;

        if max_rel_diff <= config.tol || exact_prefix >= n {
            converged = true;
            break;
        }
    }

    let final_state = u[n].clone();
    PararealResult {
        trajectory: u,
        final_state,
        iterations,
        converged,
        residual_history,
        fine_evals,
        coarse_evals,
    }
}

// ============================================================================
// System G: Matrix-Free Krylov Exponential Integrators & Magnus Integrator
// ============================================================================

/// Matrix-free Krylov / Arnoldi $\varphi$-function action $\varphi_k(\Delta t J) v$
/// for $k \in \{0, 1, 2, \dots\}$ via Arnoldi Hessenberg reduction + augmented
/// Padé[13/13] matrix exponential (Sidje 1998; Al-Mohy & Higham 2011).
///
/// - `order_k == 0`: $\varphi_0(\Delta t J) v = \exp(\Delta t J) v$
/// - `order_k == 1`: $\varphi_1(\Delta t J) v = (\Delta t J)^{-1}(\exp(\Delta t J) - I) v$
/// - `order_k == 2`: $\varphi_2(\Delta t J) v = (\Delta t J)^{-2}(\exp(\Delta t J) - I - \Delta t J) v$
///
/// Never materializes the dense Jacobian $J$; requires at most `m_krylov` calls to `matvec`.
pub fn krylov_phi_action<M>(
    matvec: M,
    v: &[f64],
    dt: f64,
    order_k: usize,
    m_krylov: usize,
) -> Vec<f64>
where
    M: Fn(&[f64]) -> Vec<f64>,
{
    let n = v.len();
    if n == 0 {
        return Vec::new();
    }

    let mut norm2 = 0.0_f64;
    for &x in v {
        norm2 += x * x;
    }
    let beta = norm2.sqrt();
    if beta <= 1e-300 {
        return vec![0.0_f64; n];
    }

    // phi_k(0) = 1 / k!
    if dt == 0.0 {
        let mut fact = 1.0_f64;
        for i in 2..=order_k {
            fact *= i as f64;
        }
        let inv_fact = 1.0 / fact;
        return v.iter().map(|&x| x * inv_fact).collect();
    }

    let m_max = m_krylov.min(n).max(1);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m_max);
    let inv_beta = 1.0 / beta;
    basis.push(v.iter().map(|&x| x * inv_beta).collect());

    // Upper Hessenberg matrix H of shape `m_max x m_max` (row-major).
    let mut h_mat = vec![0.0_f64; m_max * m_max];
    let mut m_actual = m_max;

    for j in 0..m_max {
        let mut w = matvec(&basis[j]);
        assert_eq!(w.len(), n, "krylov_phi_action: matvec returned wrong length");

        // Two-pass Modified Gram-Schmidt (DGKS) for machine-precision orthogonality.
        let mut col_norm2 = 0.0_f64;
        for _pass in 0..2 {
            for i in 0..=j {
                let mut dot = 0.0_f64;
                let qi = &basis[i];
                for r in 0..n {
                    dot += qi[r] * w[r];
                }
                h_mat[i * m_max + j] += dot;
                for r in 0..n {
                    w[r] -= dot * qi[r];
                }
            }
        }
        for i in 0..=j {
            let hij = h_mat[i * m_max + j];
            col_norm2 += hij * hij;
        }

        let mut wn2 = 0.0_f64;
        for &x in &w {
            wn2 += x * x;
        }
        let h_sub = wn2.sqrt();

        // Happy breakdown: invariant Krylov subspace reached (exact!).
        if h_sub <= 1e-14 * col_norm2.sqrt().max(1.0) {
            m_actual = j + 1;
            break;
        }

        if j + 1 < m_max {
            h_mat[(j + 1) * m_max + j] = h_sub;
            let inv_h = 1.0 / h_sub;
            for x in &mut w {
                *x *= inv_h;
            }
            basis.push(w);
        }
    }

    // Build augmented `(m_actual + order_k) x (m_actual + order_k)` matrix:
    //   [ dt * H_m   e_1   0  ...  0 ]
    //   [    0        0    1  ...  0 ]
    //   [   ...      ...  ... ...  1 ]
    //   [    0        0    0  ...  0 ]
    let aug = m_actual + order_k;
    let mut h_aug = vec![0.0_f64; aug * aug];
    for i in 0..m_actual {
        for j in 0..m_actual {
            h_aug[i * aug + j] = dt * h_mat[i * m_max + j];
        }
    }
    if order_k >= 1 {
        h_aug[m_actual] = 1.0; // row 0, col m_actual = e_1
        for p in 1..order_k {
            h_aug[(m_actual + p - 1) * aug + (m_actual + p)] = 1.0;
        }
    }

    let exp_aug = expm_dense_f64(&h_aug, aug);
    let target_col = if order_k == 0 { 0 } else { aug - 1 };

    let mut out = vec![0.0_f64; n];
    for j in 0..m_actual {
        let coeff = beta * exp_aug[j * aug + target_col];
        let qj = &basis[j];
        for r in 0..n {
            out[r] += coeff * qj[r];
        }
    }
    out
}

/// Finite-difference Jacobian-vector product `J(x, t) * u ≈ (F(x + eps*u, t) - F(x, t)) / eps`
/// using Knoll–Keyes adaptive step scaling.
fn fd_jvp<F>(rhs: &F, x: &[f64], f_x: &[f64], t: f64, u: &[f64]) -> Vec<f64>
where
    F: Fn(&[f64], f64) -> Vec<f64>,
{
    let n = x.len();
    let u_norm = u.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if u_norm <= 1e-300 {
        return vec![0.0_f64; n];
    }
    let x_norm = x.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let eps = 1.4901161193847656e-8 * x_norm.max(1.0) / u_norm;
    let x_pert: Vec<f64> = (0..n).map(|i| x[i] + eps * u[i]).collect();
    let f_pert = rhs(&x_pert, t);
    let inv_eps = 1.0 / eps;
    (0..n).map(|i| (f_pert[i] - f_x[i]) * inv_eps).collect()
}

/// Matrix-free Exponential Rosenbrock–Euler step for $\dot{x} = F(x, t)$:
///
/// $$x_{n+1} = x_n + h \, \varphi_1(h J_n) F(x_n, t_n) + h^2 \, \varphi_2(h J_n) \frac{\partial F}{\partial t}(x_n, t_n)$$
///
/// Exact in **1 single step** for arbitrarily stiff linear ODEs $\dot{x} = A x + b_0 + b_1 t$
/// regardless of stiffness ratio, and 2nd-order stiffly accurate on general nonlinear ODEs.
pub fn exp_rosenbrock_euler_step<F>(
    rhs: F,
    x: &[f64],
    t: f64,
    dt: f64,
    m_krylov: usize,
) -> Vec<f64>
where
    F: Fn(&[f64], f64) -> Vec<f64>,
{
    let n = x.len();
    if n == 0 || dt == 0.0 {
        return x.to_vec();
    }

    let f0 = rhs(x, t);
    let jvp = |u: &[f64]| fd_jvp(&rhs, x, &f0, t, u);

    // Term 1: h * phi_1(h J_n) F(x_n, t_n).
    let phi1_f = krylov_phi_action(jvp, &f0, dt, 1, m_krylov);

    // Time partial derivative v_n = dF/dt (zero for autonomous systems).
    let dt_eps = 1.4901161193847656e-8 * t.abs().max(dt.abs()).max(1.0);
    let f_t_pert = rhs(x, t + dt_eps);
    let inv_dt_eps = 1.0 / dt_eps;
    let mut v_n = vec![0.0_f64; n];
    let mut v_norm2 = 0.0_f64;
    for i in 0..n {
        let vi = (f_t_pert[i] - f0[i]) * inv_dt_eps;
        v_n[i] = vi;
        v_norm2 += vi * vi;
    }

    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        out[i] = x[i] + dt * phi1_f[i];
    }

    if v_norm2.sqrt() > 1e-14 {
        let phi2_v = krylov_phi_action(jvp, &v_n, dt, 2, m_krylov);
        let dt2 = dt * dt;
        for i in 0..n {
            out[i] += dt2 * phi2_v[i];
        }
    }
    out
}

/// Matrix-free Exponential Time Differencing RK2 (`ETD-RK2`) step for $\dot{x} = F(x, t)$:
///
/// 1. Predictor: $a_n = x_n + h \, \varphi_1(h J_n) F(x_n, t_n)$
/// 2. Nonlinear + non-autonomous defect: $d_n = F(a_n, t_n + h) - F(x_n, t_n) - J_n (a_n - x_n)$
/// 3. Corrector: $x_{n+1} = a_n + h \, \varphi_2(h J_n) d_n$
///
/// Exact in **1 single step** on arbitrarily stiff linear ODEs $\dot{x} = A x + b_0 + b_1 t$
/// and stiffly accurate 2nd-order on nonlinear stiff ODEs.
pub fn etd_rk2_step<F>(rhs: F, x: &[f64], t: f64, dt: f64, m_krylov: usize) -> Vec<f64>
where
    F: Fn(&[f64], f64) -> Vec<f64>,
{
    let n = x.len();
    if n == 0 || dt == 0.0 {
        return x.to_vec();
    }

    let f0 = rhs(x, t);
    let jvp = |u: &[f64]| fd_jvp(&rhs, x, &f0, t, u);

    // Stage 1: Exponential Euler predictor.
    let phi1_f = krylov_phi_action(jvp, &f0, dt, 1, m_krylov);
    let delta_a: Vec<f64> = phi1_f.iter().map(|&v| dt * v).collect();
    let a_n: Vec<f64> = (0..n).map(|i| x[i] + delta_a[i]).collect();

    // Stage 2: Defect d_n = F(a_n, t + dt) - F(x, t) - J(x, t) * (a_n - x).
    let f_a = rhs(&a_n, t + dt);
    let j_da = jvp(&delta_a);
    let mut d_n = vec![0.0_f64; n];
    let mut d_norm2 = 0.0_f64;
    for i in 0..n {
        let di = f_a[i] - f0[i] - j_da[i];
        d_n[i] = di;
        d_norm2 += di * di;
    }

    if d_norm2.sqrt() <= 1e-15 {
        return a_n;
    }

    let phi2_d = krylov_phi_action(jvp, &d_n, dt, 2, m_krylov);
    (0..n).map(|i| a_n[i] + dt * phi2_d[i]).collect()
}

/// Configurable matrix-free Exponential Rosenbrock–Euler integrator.
#[derive(Debug, Clone, Copy)]
pub struct ExpRosenbrock {
    pub m_krylov: usize,
}

impl ExpRosenbrock {
    pub const fn new(m_krylov: usize) -> Self {
        Self { m_krylov }
    }

    pub fn step<F>(&self, rhs: F, x: &[f64], t: f64, dt: f64) -> Vec<f64>
    where
        F: Fn(&[f64], f64) -> Vec<f64>,
    {
        exp_rosenbrock_euler_step(rhs, x, t, dt, self.m_krylov)
    }

    pub fn integrate<F>(&self, rhs: F, x0: &[f64], t0: f64, t1: f64, n_steps: usize) -> Vec<f64>
    where
        F: Fn(&[f64], f64) -> Vec<f64>,
    {
        assert!(n_steps > 0, "ExpRosenbrock::integrate requires n_steps > 0");
        let dt = (t1 - t0) / (n_steps as f64);
        let mut x = x0.to_vec();
        for k in 0..n_steps {
            let t = t0 + (k as f64) * dt;
            x = exp_rosenbrock_euler_step(&rhs, &x, t, dt, self.m_krylov);
        }
        x
    }
}

/// Configurable matrix-free ETD-RK2 exponential integrator.
#[derive(Debug, Clone, Copy)]
pub struct EtdRk2 {
    pub m_krylov: usize,
}

impl EtdRk2 {
    pub const fn new(m_krylov: usize) -> Self {
        Self { m_krylov }
    }

    pub fn step<F>(&self, rhs: F, x: &[f64], t: f64, dt: f64) -> Vec<f64>
    where
        F: Fn(&[f64], f64) -> Vec<f64>,
    {
        etd_rk2_step(rhs, x, t, dt, self.m_krylov)
    }

    pub fn integrate<F>(&self, rhs: F, x0: &[f64], t0: f64, t1: f64, n_steps: usize) -> Vec<f64>
    where
        F: Fn(&[f64], f64) -> Vec<f64>,
    {
        assert!(n_steps > 0, "EtdRk2::integrate requires n_steps > 0");
        let dt = (t1 - t0) / (n_steps as f64);
        let mut x = x0.to_vec();
        for k in 0..n_steps {
            let t = t0 + (k as f64) * dt;
            x = etd_rk2_step(&rhs, &x, t, dt, self.m_krylov);
        }
        x
    }
}

/// Order of the Magnus Lie-algebraic integrator (Wilhelm Magnus, 1954).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagnusOrder {
    /// 2nd-order midpoint Magnus: $\Omega_2 = h A(t + h/2)$.
    Second,
    /// 4th-order Gauss–Legendre Magnus with Lie commutator:
    /// $\Omega_4 = \frac{h}{2}(A_1 + A_2) + \frac{\sqrt{3}}{12} h^2 [A_2, A_1]$.
    Fourth,
}

/// Lie-algebraic Magnus integrator for non-autonomous linear matrix/vector ODEs
/// $\dot{Y}(t) = A(t) Y(t)$ on matrix Lie groups (e.g., $SO(d)$ for skew-symmetric
/// $A(t) \in \mathfrak{so}(d)$).
///
/// Because $\Omega_2, \Omega_4$ stay strictly inside the Lie algebra ($\mathfrak{so}(d)$
/// is closed under addition and Lie bracket $[A_2, A_1]$) and diagonal Padé[13/13] maps
/// $\mathfrak{so}(d) \to SO(d)$ to machine precision, exact orthogonality $Y^T Y = I$
/// and $\det Y = +1$ are preserved automatically!
#[derive(Debug, Clone, Copy)]
pub struct MagnusIntegrator {
    pub order: MagnusOrder,
}

impl MagnusIntegrator {
    pub const fn new(order: MagnusOrder) -> Self {
        Self { order }
    }

    /// Compute the single-step Lie-group propagator $\exp(\Omega(t, t + h)) \in \mathbb{R}^{d \times d}$.
    pub fn propagator_step<G>(&self, dim: usize, t: f64, dt: f64, gen_a: G) -> Vec<f64>
    where
        G: Fn(f64) -> Vec<f64>,
    {
        let nn = dim * dim;
        let omega = match self.order {
            MagnusOrder::Second => {
                let a_mid = gen_a(t + 0.5 * dt);
                assert_eq!(a_mid.len(), nn, "Magnus: generator returned wrong size");
                a_mid.into_iter().map(|v| dt * v).collect::<Vec<f64>>()
            }
            MagnusOrder::Fourth => {
                // 2-point Gauss–Legendre nodes: c_{1,2} = 1/2 ∓ sqrt(3)/6.
                let s3 = 3.0_f64.sqrt();
                let c1 = 0.5 - s3 / 6.0;
                let c2 = 0.5 + s3 / 6.0;
                let a1 = gen_a(t + c1 * dt);
                let a2 = gen_a(t + c2 * dt);
                assert_eq!(a1.len(), nn, "Magnus: A1 returned wrong size");
                assert_eq!(a2.len(), nn, "Magnus: A2 returned wrong size");

                // Commutator [A_2, A_1] = A_2 A_1 - A_1 A_2.
                let a2_a1 = mat_mul_f64(&a2, &a1, dim);
                let a1_a2 = mat_mul_f64(&a1, &a2, dim);
                let half_h = 0.5 * dt;
                let comm_coeff = (s3 / 12.0) * dt * dt;

                let mut om = vec![0.0_f64; nn];
                for i in 0..nn {
                    om[i] = half_h * (a1[i] + a2[i]) + comm_coeff * (a2_a1[i] - a1_a2[i]);
                }
                om
            }
        };
        expm_dense_f64(&omega, dim)
    }

    /// Advance a matrix state $Y \in \mathbb{R}^{d \times d}$ by one step: $Y_{n+1} = \exp(\Omega) Y_n$.
    pub fn step_matrix<G>(&self, dim: usize, t: f64, dt: f64, y: &[f64], gen_a: G) -> Vec<f64>
    where
        G: Fn(f64) -> Vec<f64>,
    {
        assert_eq!(y.len(), dim * dim);
        let prop = self.propagator_step(dim, t, dt, gen_a);
        mat_mul_f64(&prop, y, dim)
    }

    /// Advance a vector state $y \in \mathbb{R}^d$ by one step: $y_{n+1} = \exp(\Omega) y_n$.
    pub fn step_vector<G>(&self, dim: usize, t: f64, dt: f64, y: &[f64], gen_a: G) -> Vec<f64>
    where
        G: Fn(f64) -> Vec<f64>,
    {
        assert_eq!(y.len(), dim);
        let prop = self.propagator_step(dim, t, dt, gen_a);
        mat_vec_f64(&prop, y, dim)
    }

    /// Integrate $\dot{Y} = A(t) Y$ from `t0` to `t1` in `n_steps` uniform Magnus steps.
    pub fn integrate_matrix<G>(
        &self,
        dim: usize,
        t0: f64,
        t1: f64,
        n_steps: usize,
        y0: &[f64],
        gen_a: G,
    ) -> Vec<f64>
    where
        G: Fn(f64) -> Vec<f64>,
    {
        assert!(n_steps > 0, "MagnusIntegrator::integrate_matrix requires n_steps > 0");
        assert_eq!(y0.len(), dim * dim);
        let dt = (t1 - t0) / (n_steps as f64);
        let mut y = y0.to_vec();
        for k in 0..n_steps {
            let t = t0 + (k as f64) * dt;
            y = self.step_matrix(dim, t, dt, &y, &gen_a);
        }
        y
    }

    /// Integrate $\dot{y} = A(t) y$ from `t0` to `t1` in `n_steps` uniform Magnus steps.
    pub fn integrate_vector<G>(
        &self,
        dim: usize,
        t0: f64,
        t1: f64,
        n_steps: usize,
        y0: &[f64],
        gen_a: G,
    ) -> Vec<f64>
    where
        G: Fn(f64) -> Vec<f64>,
    {
        assert!(n_steps > 0, "MagnusIntegrator::integrate_vector requires n_steps > 0");
        assert_eq!(y0.len(), dim);
        let dt = (t1 - t0) / (n_steps as f64);
        let mut y = y0.to_vec();
        for k in 0..n_steps {
            let t = t0 + (k as f64) * dt;
            y = self.step_vector(dim, t, dt, &y, &gen_a);
        }
        y
    }
}

// ============================================================================
// Unit Tests (Pure CPU, Deterministic)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn l2_rel_err_f64(got: &[f64], exact: &[f64]) -> f64 {
        assert_eq!(got.len(), exact.len());
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&g, &e) in got.iter().zip(exact) {
            let d = g - e;
            num += d * d;
            den += e * e;
        }
        num.sqrt() / den.sqrt().max(1e-15)
    }

    fn l2_rel_err_f32(got: &[f32], exact: &[f32]) -> f64 {
        assert_eq!(got.len(), exact.len());
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&g, &e) in got.iter().zip(exact) {
            let d = g as f64 - e as f64;
            num += d * d;
            den += (e as f64) * (e as f64);
        }
        num.sqrt() / den.sqrt().max(1e-15)
    }

    fn det_3x3(m: &[f64]) -> f64 {
        m[0] * (m[4] * m[8] - m[5] * m[7])
            - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }

    // ------------------------------------------------------------------------
    // System F Tests: AAA & Loewner Rational Approximation
    // ------------------------------------------------------------------------

    #[test]
    fn aaa_exact_rational_and_pole_guard() {
        // Exact degree-(2,2) rational function: f(t) = (t + 2) / (t^2 + 0.5*t + 1).
        let f_fn = |t: f64| (t + 2.0) / (t * t + 0.5 * t + 1.0);
        let z: Vec<f64> = (0..15).map(|i| i as f64 * 0.25).collect();
        let f: Vec<f64> = z.iter().map(|&t| f_fn(t)).collect();

        let aaa = AaaRational::fit(&z, &f, 1e-13, 8);
        assert!(
            aaa.support_z.len() <= 4,
            "degree-(2,2) rational should converge in <= 4 support points, got {}",
            aaa.support_z.len()
        );
        // Extrapolate well beyond the training grid [0, 3.5] -> t = 4.5, 6.0!
        for &t_ext in &[4.0, 4.5, 6.0] {
            let pred = aaa.eval(t_ext);
            let truth = f_fn(t_ext);
            assert!(
                (pred - truth).abs() < 1e-10,
                "AAA exact rational extrapolation failed at t={t_ext}: pred={pred}, truth={truth}"
            );
        }

        // Pole guard: rational with a real pole right at target_t = 3.0: f(t) = 1 / (3 - t).
        let z_pole = [0.0, 1.0, 2.0, 2.5];
        let f_pole: Vec<f64> = z_pole.iter().map(|&t| 1.0 / (3.0 - t)).collect();
        let aaa_pole = AaaRational::fit(&z_pole, &f_pole, 1e-12, 4);
        let w_at_pole = aaa_pole.extrapolate_weights(&z_pole, 3.0);
        assert_eq!(w_at_pole.len(), z_pole.len());
        assert!(w_at_pole.iter().all(|v| v.is_finite()));
        assert!(
            w_at_pole
                .iter()
                .all(|v| v.abs() <= DEFAULT_RATIONAL_MAX_WEIGHT_ABS + 1e-9),
            "Pole guard must clamp weights when pole hits target_t: {w_at_pole:?}"
        );
        assert!(
            (w_at_pole.iter().sum::<f64>() - 1.0).abs() < 1e-12,
            "Fallback weights must preserve partition of unity"
        );
    }

    #[test]
    fn aaa_and_loewner_beat_taylor2_by_over_5x_on_stiff_and_flow_curves() {
        // Helper for 2nd-order Lagrange/TaylorSeer extrapolation from the 3 newest points.
        let taylor2_extrap = |times: &[f64], vals: &[f64], target_t: f64| -> f64 {
            let n = times.len();
            let (t0, t1, t2) = (times[n - 1], times[n - 2], times[n - 3]);
            let (y0, y1, y2) = (vals[n - 1], vals[n - 2], vals[n - 3]);
            let w0 = ((target_t - t1) * (target_t - t2)) / ((t0 - t1) * (t0 - t2));
            let w1 = ((target_t - t0) * (target_t - t2)) / ((t1 - t0) * (t1 - t2));
            let w2 = ((target_t - t0) * (target_t - t1)) / ((t2 - t0) * (t2 - t1));
            w0 * y0 + w1 * y1 + w2 * y2
        };

        // 1. Stiff exponential decay: f(t) = exp(-1.2 t) + 0.3 exp(-3.5 t).
        let stiff_exp = |t: f64| (-1.2 * t).exp() + 0.3 * (-3.5 * t).exp();
        let times = [0.0, 0.5, 1.0, 1.5, 2.0];
        let vals: Vec<f64> = times.iter().map(|&t| stiff_exp(t)).collect();
        let target = 2.5;
        let truth = stiff_exp(target);

        let err_taylor2 = (taylor2_extrap(&times, &vals, target) - truth).abs();
        let aaa = AaaRational::fit(&times, &vals, 1e-13, 5);
        let w_aaa = aaa.extrapolate_weights(&times, target);
        let pred_aaa: f64 = w_aaa.iter().zip(&vals).map(|(w, v)| w * v).sum();
        let err_aaa = (pred_aaa - truth).abs();

        let loewner = AaaRational::fit_interlaced_loewner(&times, &vals, 5);
        let w_loew = loewner.extrapolate_weights(&times, target);
        let pred_loew: f64 = w_loew.iter().zip(&vals).map(|(w, v)| w * v).sum();
        let err_loew = (pred_loew - truth).abs();

        let ratio_aaa = err_taylor2 / err_aaa.max(1e-16);
        let ratio_loew = err_taylor2 / err_loew.max(1e-16);
        println!(
            "[AAA/Loewner vs Taylor2 | stiff exp] Taylor2={err_taylor2:.3e}, AAA={err_aaa:.3e} ({ratio_aaa:.1}x better), Loewner={err_loew:.3e} ({ratio_loew:.1}x better)"
        );
        assert!(
            ratio_aaa > 5.0,
            "AAA should beat Taylor2 by >5x on stiff exponential: err_t2={err_taylor2:.3e}, err_aaa={err_aaa:.3e} ({ratio_aaa:.1}x)"
        );
        assert!(
            ratio_loew > 5.0,
            "Loewner should beat Taylor2 by >5x on stiff exponential: err_t2={err_taylor2:.3e}, err_loew={err_loew:.3e} ({ratio_loew:.1}x)"
        );

        // 2. Rectified-flow / EDM endpoint singularity curve: v(t) = (1.5) / (0.35 + (1 - t)) + 0.2/(1 + 4*(1-t)).
        // As t -> 1 (clean data endpoint), velocity curves sharply like a rational pole near t = 1.35.
        let flow_curve = |t: f64| 1.5 / (1.35 - t) + 0.25 * (-2.5 * (1.0 - t)).exp();
        let ft = [0.20, 0.35, 0.50, 0.65, 0.80];
        let fv: Vec<f64> = ft.iter().map(|&t| flow_curve(t)).collect();
        let f_target = 0.95;
        let f_truth = flow_curve(f_target);

        let ferr_t2 = (taylor2_extrap(&ft, &fv, f_target) - f_truth).abs();
        let f_aaa = AaaRational::fit(&ft, &fv, 1e-13, 5);
        let fw_aaa = f_aaa.extrapolate_weights_capped(&ft, f_target, 8.0);
        let fpred_aaa: f64 = fw_aaa.iter().zip(&fv).map(|(w, v)| w * v).sum();
        let ferr_aaa = (fpred_aaa - f_truth).abs();
        let f_ratio = ferr_t2 / ferr_aaa.max(1e-16);
        println!(
            "[AAA vs Taylor2 | flow endpoint] Taylor2={ferr_t2:.3e}, AAA={ferr_aaa:.3e} ({f_ratio:.1}x better)"
        );
        assert!(
            f_ratio > 5.0,
            "AAA should beat Taylor2 by >5x on flow-matching endpoint curve: err_t2={ferr_t2:.3e}, err_aaa={ferr_aaa:.3e} ({f_ratio:.1}x)"
        );

        // 3. High-dimensional vector LoewnerSurrogate (D = 4096 multi-mode latent trajectory).
        let dim = 4096usize;
        let mode1: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.013).sin()).collect();
        let mode2: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.029).cos()).collect();
        let latent_fn = |t: f64| -> Vec<f32> {
            let c1 = (-1.4 * t).exp() as f32;
            let c2 = (1.0 / (0.4 + t)) as f32;
            (0..dim).map(|i| c1 * mode1[i] + c2 * mode2[i]).collect()
        };
        let snaps: Vec<Vec<f32>> = times.iter().map(|&t| latent_fn(t)).collect();
        let snap_refs: Vec<&[f32]> = snaps.iter().map(|v| v.as_slice()).collect();
        let truth_vec = latent_fn(target);

        let surr = LoewnerSurrogate::fit(&times, &snap_refs, 1e-12, 5);
        let pred_vec = surr.extrapolate_f32(&times, &snap_refs, target, 8.0);
        let rel_loew_vec = l2_rel_err_f32(&pred_vec, &truth_vec);

        // Taylor2 baseline on the same 4096-D latent vector (newest 3 snapshots: indices 4, 3, 2).
        let (t0, t1, t2) = (times[4], times[3], times[2]);
        let w0 = (((target - t1) * (target - t2)) / ((t0 - t1) * (t0 - t2))) as f32;
        let w1 = (((target - t0) * (target - t2)) / ((t1 - t0) * (t1 - t2))) as f32;
        let w2 = (((target - t0) * (target - t1)) / ((t2 - t0) * (t2 - t1))) as f32;
        let pred_t2_vec: Vec<f32> = (0..dim)
            .map(|i| w0 * snaps[4][i] + w1 * snaps[3][i] + w2 * snaps[2][i])
            .collect();
        let rel_t2_vec = l2_rel_err_f32(&pred_t2_vec, &truth_vec);

        let vec_ratio = rel_t2_vec / rel_loew_vec.max(1e-12);
        println!(
            "[LoewnerSurrogate vs Taylor2 | D={dim}] Taylor2_rel={rel_t2_vec:.3e}, Loewner_rel={rel_loew_vec:.3e} ({vec_ratio:.1}x better)"
        );
        assert!(
            vec_ratio > 5.0,
            "LoewnerSurrogate (D={dim}) should beat Taylor2 by >5x: t2={rel_t2_vec:.3e}, loewner={rel_loew_vec:.3e} ({vec_ratio:.1}x)"
        );
    }

    // ------------------------------------------------------------------------
    // System E Tests: Parareal Parallel-in-Time ODE Solver
    // ------------------------------------------------------------------------

    #[test]
    fn parareal_converges_on_16_slice_nonlinear_ode_in_le_4_iters() {
        // Coupled nonlinear damped oscillator / flow ODE in R^8 over t in [0, 2.0], N = 16 slices.
        let dim = 8usize;
        let rhs = |x: &[f32], t: f32| -> Vec<f32> {
            let mut dx = vec![0.0_f32; dim];
            for i in 0..dim {
                let next = x[(i + 1) % dim];
                let prev = x[(i + dim - 1) % dim];
                let decay = -0.35 * (1.0 + 0.1 * (i as f32)) * x[i];
                let coup = 0.15 * (next - prev);
                let nonlin = -0.12 * (x[i] * x[i]).tanh() * x[i] + 0.08 * (t + i as f32).sin();
                dx[i] = decay + coup + nonlin;
            }
            dx
        };

        // Coarse propagator G: single Euler step per slice.
        let coarse = |_k: usize, t0: f32, t1: f32, x: &[f32]| -> Vec<f32> {
            let h = t1 - t0;
            let k1 = rhs(x, t0);
            (0..dim).map(|i| x[i] + h * k1[i]).collect()
        };

        // Fine propagator F: 8-substep classic RK4 per slice.
        let fine = |_k: usize, t0: f32, t1: f32, x: &[f32]| -> Vec<f32> {
            let sub = 8usize;
            let h = (t1 - t0) / (sub as f32);
            let mut y = x.to_vec();
            for s in 0..sub {
                let ts = t0 + (s as f32) * h;
                let k1 = rhs(&y, ts);
                let y2: Vec<f32> = (0..dim).map(|i| y[i] + 0.5 * h * k1[i]).collect();
                let k2 = rhs(&y2, ts + 0.5 * h);
                let y3: Vec<f32> = (0..dim).map(|i| y[i] + 0.5 * h * k2[i]).collect();
                let k3 = rhs(&y3, ts + 0.5 * h);
                let y4: Vec<f32> = (0..dim).map(|i| y[i] + h * k3[i]).collect();
                let k4 = rhs(&y4, ts + h);
                for i in 0..dim {
                    y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                }
            }
            y
        };

        let n_slices = 16usize;
        let times: Vec<f32> = (0..=n_slices).map(|k| 2.0 * (k as f32) / (n_slices as f32)).collect();
        let x0: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.7 + 0.3).cos()).collect();

        // Exact sequential fine reference trajectory.
        let mut exact_traj = vec![x0.clone()];
        for k in 0..n_slices {
            let nxt = fine(k, times[k], times[k + 1], exact_traj.last().unwrap());
            exact_traj.push(nxt);
        }

        let res = parareal_solve(
            &times,
            &x0,
            coarse,
            fine,
            PararealConfig {
                tol: 1e-6,
                max_iters: 8,
            },
        );
        let rel_err = l2_rel_err_f32(&res.final_state, exact_traj.last().unwrap());
        println!(
            "[Parareal | 16-slice nonlinear ODE] iters={}, rel_err={rel_err:.3e}, fine_evals={}, coarse_evals={}",
            res.iterations, res.fine_evals, res.coarse_evals
        );
        assert!(res.converged, "Parareal did not converge: {res:?}");
        assert!(
            res.iterations <= 4,
            "Parareal should converge in <= 4 iterations, took {}",
            res.iterations
        );
        assert!(
            rel_err < 1e-5,
            "Parareal final state rel_err={rel_err:.3e} >= 1e-5"
        );
    }

    #[test]
    fn parareal_leech_1_5bit_coarse_recovers_fp32_fine_neural_velocity() {
        use klearu_accel::e8::HadamardMode;
        use klearu_accel::leech::{ContiguousLeechWeightStore, LeechBits};

        // 2-layer nonlinear neural velocity model in R^96 (exact 96-dim Leech Lambda_24 group).
        let dim = 96usize;
        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        };

        let scale = 0.55 / (dim as f32).sqrt();
        let w1_fp32: Vec<f32> = (0..dim * dim).map(|_| next_f32() * scale).collect();
        let w2_fp32: Vec<f32> = (0..dim * dim).map(|_| next_f32() * scale).collect();
        let b1: Vec<f32> = (0..dim).map(|_| next_f32() * 0.08).collect();
        let b2: Vec<f32> = (0..dim).map(|_| next_f32() * 0.05).collect();

        // Quantize both weight matrices to zero-LUT Leech Lambda_24 1.5-bit (1.667 bpw)!
        let w1_leech = ContiguousLeechWeightStore::from_f32_row_major(
            dim,
            dim,
            &w1_fp32,
            LeechBits::Bit1_5,
            HadamardMode::Right,
        );
        let w2_leech = ContiguousLeechWeightStore::from_f32_row_major(
            dim,
            dim,
            &w2_fp32,
            LeechBits::Bit1_5,
            HadamardMode::Right,
        );

        let silu = |v: f32| v / (1.0 + (-v).exp());

        let vel_fp32 = |x: &[f32], t: f32| -> Vec<f32> {
            let mut h = vec![0.0_f32; dim];
            let tf = 0.1 * (t * 3.0).sin();
            for r in 0..dim {
                let row = &w1_fp32[r * dim..(r + 1) * dim];
                let mut acc = b1[r] + tf;
                for c in 0..dim {
                    acc += row[c] * x[c];
                }
                h[r] = silu(acc);
            }
            let mut y = vec![0.0_f32; dim];
            for r in 0..dim {
                let row = &w2_fp32[r * dim..(r + 1) * dim];
                let mut acc = b2[r] - 0.35 * x[r];
                for c in 0..dim {
                    acc += row[c] * h[c];
                }
                y[r] = acc;
            }
            y
        };

        let vel_leech_1_5 = |x: &[f32], t: f32| -> Vec<f32> {
            let mut x_rot = x.to_vec();
            w1_leech.rotate_input_inplace(&mut x_rot);
            let mut h = vec![0.0_f32; dim];
            let tf = 0.1 * (t * 3.0).sin();
            for r in 0..dim {
                h[r] = silu(w1_leech.dot_rotated_row(r, &x_rot) + b1[r] + tf);
            }
            w2_leech.rotate_input_inplace(&mut h);
            let mut y = vec![0.0_f32; dim];
            for r in 0..dim {
                y[r] = w2_leech.dot_rotated_row(r, &h) + b2[r] - 0.35 * x[r];
            }
            y
        };

        // Coarse propagator G: 1 Euler step with Leech 1.5-bit neural velocity!
        let coarse_leech = |_k: usize, t0: f32, t1: f32, x: &[f32]| -> Vec<f32> {
            let h = t1 - t0;
            let v = vel_leech_1_5(x, t0);
            (0..dim).map(|i| x[i] + h * v[i]).collect()
        };

        // Fine propagator F: 4-substep RK4 with full-precision FP32 neural velocity!
        let fine_fp32 = |_k: usize, t0: f32, t1: f32, x: &[f32]| -> Vec<f32> {
            let sub = 4usize;
            let h = (t1 - t0) / (sub as f32);
            let mut y = x.to_vec();
            for s in 0..sub {
                let ts = t0 + (s as f32) * h;
                let k1 = vel_fp32(&y, ts);
                let y2: Vec<f32> = (0..dim).map(|i| y[i] + 0.5 * h * k1[i]).collect();
                let k2 = vel_fp32(&y2, ts + 0.5 * h);
                let y3: Vec<f32> = (0..dim).map(|i| y[i] + 0.5 * h * k2[i]).collect();
                let k3 = vel_fp32(&y3, ts + 0.5 * h);
                let y4: Vec<f32> = (0..dim).map(|i| y[i] + h * k3[i]).collect();
                let k4 = vel_fp32(&y4, ts + h);
                for i in 0..dim {
                    y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                }
            }
            y
        };

        let n_slices = 12usize;
        let times: Vec<f32> = (0..=n_slices).map(|k| 1.0 * (k as f32) / (n_slices as f32)).collect();
        let x0: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.21).sin()).collect();

        // Exact sequential FP32 fine trajectory & standalone Leech coarse trajectory.
        let mut exact_end = x0.clone();
        let mut coarse_only_end = x0.clone();
        for k in 0..n_slices {
            exact_end = fine_fp32(k, times[k], times[k + 1], &exact_end);
            coarse_only_end = coarse_leech(k, times[k], times[k + 1], &coarse_only_end);
        }
        let coarse_err = l2_rel_err_f32(&coarse_only_end, &exact_end);
        assert!(
            coarse_err > 1e-2,
            "Leech 1.5-bit coarse model should have non-trivial quantization error ({coarse_err:.3e})"
        );

        // Parareal (parallel Rayon) AND batched Parareal recover exact FP32 trajectory in <= 4 iters!
        let res = parareal_solve(
            &times,
            &x0,
            coarse_leech,
            fine_fp32,
            PararealConfig {
                tol: 1e-5,
                max_iters: 6,
            },
        );
        let parareal_err = l2_rel_err_f32(&res.final_state, &exact_end);
        println!(
            "[Parareal | Leech 1.5-bit coarse -> FP32 fine] iters={}, coarse_only_err={coarse_err:.3e}, parareal_err={parareal_err:.3e}",
            res.iterations
        );
        assert!(res.converged);
        assert!(
            res.iterations <= 4,
            "Leech 1.5-bit Parareal should converge in <= 4 iters, took {} (coarse_err={coarse_err:.3e}, err={parareal_err:.3e})",
            res.iterations
        );
        assert!(
            parareal_err < 1e-5,
            "Leech 1.5-bit Parareal final error {parareal_err:.3e} >= 1e-5"
        );

        // Also verify `parareal_solve_batched` produces identical result.
        let res_batched = parareal_solve_batched(
            &times,
            &x0,
            coarse_leech,
            |batch| {
                batch
                    .iter()
                    .map(|&(k, t0, t1, s)| fine_fp32(k, t0, t1, s))
                    .collect()
            },
            PararealConfig {
                tol: 1e-5,
                max_iters: 6,
            },
        );
        assert_eq!(res_batched.iterations, res.iterations);
        assert!(l2_rel_err_f32(&res_batched.final_state, &exact_end) < 1e-5);
    }

    // ------------------------------------------------------------------------
    // System G Tests: Krylov Exponential Integrators & 4th-Order Magnus
    // ------------------------------------------------------------------------

    #[test]
    fn krylov_phi_and_exp_integrators_exact_in_1_step_on_stiff_linear_flow() {
        // Very stiff 12-D linear system: eigenvalues from -1 to -5000 plus oscillatory coupling!
        let n = 12usize;
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            // Stiff diagonal spectrum spanning 3.5 orders of magnitude.
            let lambda = -1.0 * 5000.0_f64.powf((i as f64) / ((n - 1) as f64));
            a[i * n + i] = lambda;
            if i + 1 < n {
                a[i * n + (i + 1)] = 2.5;
                a[(i + 1) * n + i] = -2.5;
            }
        }
        let b: Vec<f64> = (0..n).map(|i| ((i as f64) + 1.0).sin()).collect();
        let x0: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.4 + 0.2).cos()).collect();
        let dt = 0.5_f64; // dt * |lambda_max| = 2500 >> explicit RK4 stability limit (2.78)!

        // Exact analytic solution via augmented exponential of [dt*A, dt*b; 0, 0]:
        let mut aug = vec![0.0_f64; (n + 1) * (n + 1)];
        for i in 0..n {
            for j in 0..n {
                aug[i * (n + 1) + j] = dt * a[i * n + j];
            }
            aug[i * (n + 1) + n] = dt * b[i];
        }
        let exp_aug = expm_dense_f64(&aug, n + 1);
        let mut x_exact = vec![0.0_f64; n];
        for i in 0..n {
            let mut s = exp_aug[i * (n + 1) + n];
            for j in 0..n {
                s += exp_aug[i * (n + 1) + j] * x0[j];
            }
            x_exact[i] = s;
        }

        // Verify Krylov phi_0, phi_1, phi_2 on the stiff operator directly.
        let matvec_a = |u: &[f64]| mat_vec_f64(&a, u, n);
        let phi0_got = krylov_phi_action(matvec_a, &x0, dt, 0, n);
        let exp_dt_a = expm_dense_f64(&a.iter().map(|&v| v * dt).collect::<Vec<_>>(), n);
        let phi0_ref = mat_vec_f64(&exp_dt_a, &x0, n);
        assert!(
            l2_rel_err_f64(&phi0_got, &phi0_ref) < 1e-11,
            "krylov phi_0 error too high"
        );

        let rhs_stiff = |x: &[f64], _t: f64| -> Vec<f64> {
            let mut y = mat_vec_f64(&a, x, n);
            for i in 0..n {
                y[i] += b[i];
            }
            y
        };

        // BOTH ExpRosenbrock and ETD-RK2 must integrate this stiffness-2500 ODE in ONE SINGLE STEP!
        let x_ros = exp_rosenbrock_euler_step(rhs_stiff, &x0, 0.0, dt, n);
        let x_etd = etd_rk2_step(rhs_stiff, &x0, 0.0, dt, n);
        let err_ros = l2_rel_err_f64(&x_ros, &x_exact);
        let err_etd = l2_rel_err_f64(&x_etd, &x_exact);
        println!(
            "[Krylov Exp | 1-step stiff dt*|lambda|=2500] ExpRosenbrock_err={err_ros:.3e}, ETD-RK2_err={err_etd:.3e}"
        );
        assert!(
            err_ros < 1e-7,
            "ExpRosenbrock 1-step stiff linear error={err_ros:.3e} (expected < 1e-7)"
        );
        assert!(
            err_etd < 1e-7,
            "ETD-RK2 1-step stiff linear error={err_etd:.3e} (expected < 1e-7)"
        );

        // Also test 2nd-order convergence on a stiff NONLINEAR ODE: x' = -50 x + 2 sin(x) + cos(t).
        let rhs_nl = |x: &[f64], t: f64| -> Vec<f64> {
            vec![
                -50.0 * x[0] + 2.0 * x[1].sin() + t.cos(),
                -5.0 * x[1] + 0.5 * x[0] * x[1] + (2.0 * t).sin(),
            ]
        };
        let x0_nl = [0.8_f64, -0.4];
        let etd = EtdRk2::new(2);
        let ref_nl = etd.integrate(rhs_nl, &x0_nl, 0.0, 0.4, 256);
        let e16 = l2_rel_err_f64(&etd.integrate(rhs_nl, &x0_nl, 0.0, 0.4, 16), &ref_nl);
        let e32 = l2_rel_err_f64(&etd.integrate(rhs_nl, &x0_nl, 0.0, 0.4, 32), &ref_nl);
        assert!(
            e16 / e32 > 3.5,
            "ETD-RK2 should exhibit O(h^2) (~4x) error reduction on stiff nonlinear ODE: e16={e16:.3e}, e32={e32:.3e}"
        );
    }

    #[test]
    fn magnus_4th_order_convergence_orthogonality_and_noncommuting_win() {
        // Non-commuting time-dependent skew-symmetric generator A(t) in so(3):
        //   A(t) = [  0,        -w_z(t),  w_y(t) ]
        //          [  w_z(t),    0,      -w_x(t) ]
        //          [ -w_y(t),   w_x(t),   0      ]
        // with non-collinear rotating axis w(t) = (cos(t), sin(2t), 0.7 + 0.5 cos(3t))
        // so [A(t1), A(t2)] != 0 strongly!
        let gen_a = |t: f64| -> Vec<f64> {
            let wx = (1.3 * t).cos() + 0.4;
            let wy = (2.1 * t).sin();
            let wz = 0.7 + 0.6 * (2.7 * t).cos();
            vec![
                0.0, -wz, wy,
                wz, 0.0, -wx,
                -wy, wx, 0.0,
            ]
        };

        let y0 = vec![
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        let (t0, t1) = (0.0_f64, 1.6_f64);

        let mag4 = MagnusIntegrator::new(MagnusOrder::Fourth);
        let mag2 = MagnusIntegrator::new(MagnusOrder::Second);

        // High-resolution reference solution (2048 Magnus-4 steps -> error < 1e-14).
        let y_ref = mag4.integrate_matrix(3, t0, t1, 2048, &y0, gen_a);

        // (a) True O(h^4) convergence: halving h cuts error by ~16x!
        let y_16 = mag4.integrate_matrix(3, t0, t1, 16, &y0, gen_a);
        let y_32 = mag4.integrate_matrix(3, t0, t1, 32, &y0, gen_a);
        let y_64 = mag4.integrate_matrix(3, t0, t1, 64, &y0, gen_a);
        let err_16 = l2_rel_err_f64(&y_16, &y_ref);
        let err_32 = l2_rel_err_f64(&y_32, &y_ref);
        let err_64 = l2_rel_err_f64(&y_64, &y_ref);

        let ratio_16_32 = err_16 / err_32;
        let ratio_32_64 = err_32 / err_64;
        println!(
            "[Magnus-4 O(h^4)] e16={err_16:.3e}, e32={err_32:.3e} ({ratio_16_32:.2}x), e64={err_64:.3e} ({ratio_32_64:.2}x)"
        );
        assert!(
            ratio_16_32 > 14.5 && ratio_16_32 < 17.5,
            "Magnus-4 must show ~16x O(h^4) error drop (16->32): ratio={ratio_16_32:.2} (e16={err_16:.3e}, e32={err_32:.3e})"
        );
        assert!(
            ratio_32_64 > 14.5 && ratio_32_64 < 17.5,
            "Magnus-4 must show ~16x O(h^4) error drop (32->64): ratio={ratio_32_64:.2} (e32={err_32:.3e}, e64={err_64:.3e})"
        );

        // (b) Exact orthogonality: Y^T Y = I and det(Y) = 1 to < 1e-12!
        let mut yty = vec![0.0_f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                let mut s = 0.0_f64;
                for k in 0..3 {
                    s += y_32[k * 3 + i] * y_32[k * 3 + j];
                }
                yty[i * 3 + j] = s;
            }
        }
        let mut ortho_err = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                ortho_err = ortho_err.max((yty[i * 3 + j] - target).abs());
            }
        }
        let det = det_3x3(&y_32);
        assert!(
            ortho_err < 1e-12,
            "Magnus-4 must preserve Y^T Y = I to 1e-12, got max_err={ortho_err:.3e}"
        );
        assert!(
            (det - 1.0).abs() < 1e-12,
            "Magnus-4 must preserve det(Y) = +1 to 1e-12, got det={det:.15}"
        );

        // (c) Dramatic accuracy win over naive commuting exp(integral A(t) dt) AND Magnus-2!
        // Naive commuting approximation ignores the Lie bracket [A(t2), A(t1)] completely:
        // exp(integral_{t0}^{t1} A(t) dt) evaluated via high-precision 256-panel midpoint quadrature.
        let mut int_a = vec![0.0_f64; 9];
        let qn = 256usize;
        let qh = (t1 - t0) / (qn as f64);
        for k in 0..qn {
            let ak = gen_a(t0 + (k as f64 + 0.5) * qh);
            for i in 0..9 {
                int_a[i] += qh * ak[i];
            }
        }
        let y_naive_commuting = expm_dense_f64(&int_a, 3);
        let err_commuting = l2_rel_err_f64(&y_naive_commuting, &y_ref);

        let y_mag2_16 = mag2.integrate_matrix(3, t0, t1, 16, &y0, gen_a);
        let err_mag2_16 = l2_rel_err_f64(&y_mag2_16, &y_ref);
        println!(
            "[Magnus-4 vs Commuting & Magnus-2] ortho_err={ortho_err:.3e}, det={det:.15}, commuting_err={err_commuting:.3e} ({:.1}x worse), mag2_err={err_mag2_16:.3e} ({:.1}x worse)",
            err_commuting / err_16,
            err_mag2_16 / err_16
        );
        assert!(
            err_commuting / err_16 > 100.0,
            "Magnus-4 ({err_16:.3e}) should dramatically beat naive commuting exp(int A) ({err_commuting:.3e})"
        );
        assert!(
            err_mag2_16 / err_16 > 20.0,
            "Magnus-4 ({err_16:.3e}) should dramatically beat Magnus-2 ({err_mag2_16:.3e}) at same step count"
        );
    }
}
