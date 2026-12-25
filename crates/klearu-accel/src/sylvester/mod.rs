//! System T: Sylvester & Lyapunov Matrix Equations.
//!
//! Solves continuous-time and discrete-time linear matrix equations in `f64`:
//! - Continuous Sylvester equation: `A X + X B = C` (`A ∈ R^{m×m}`, `B ∈ R^{n×n}`, `C, X ∈ R^{m×n}`),
//!   via exact **Bartels–Stewart (1972)** Real-Schur decomposition (`Q^T M Q = T` with `1×1` and `2×2`
//!   blocks) + block backward substitution, as well as the **Roberts (1980) / Zolotarev rational
//!   matrix sign** iteration for Hurwitz/anti-Hurwitz spectra.
//! - Continuous Lyapunov equation: `A P + P A^T + Q = 0` via Bartels–Stewart with exact symmetry
//!   enforcement.
//! - Discrete Lyapunov equation: `A P A^T - P + Q = 0` via **Smith (1968) squared doubling**
//!   (`P_{k+1} = P_k + A_k P_k A_k^T`, `A_{k+1} = A_k^2`), achieving quadratic convergence for
//!   strictly Schur-stable `A` (`rho(A) < 1`).
//! - Matrix-free **Koopman dynamics alignment** ([`align_dynamics_sylvester`]), finding the optimal
//!   linear map `T ∈ R^{d_tgt × d_src}` minimizing
//!   `||K_tgt T - T K_src||_F^2 + lambda ||T X_src - X_tgt||_F^2` via Conjugate Gradient on the
//!   Sylvester normal operator without forming the `(d_tgt * d_src)^2` Kronecker matrix.

/// Configuration for iterative matrix-sign Sylvester solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SylvesterConfig {
    /// Maximum number of matrix-sign iterations.
    pub max_iters: usize,
    /// Relative convergence tolerance on the matrix-sign iterate.
    pub tol: f64,
    /// Whether to apply determinantal scaling `gamma = |det(Z_k)|^{-1/(m+n)}` during early steps.
    pub use_scaling: bool,
}

impl Default for SylvesterConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            tol: 1e-12_f64,
            use_scaling: true,
        }
    }
}

/// Solution and diagnostics returned by Sylvester and Lyapunov solvers.
#[derive(Debug, Clone)]
pub struct SylvesterSolution {
    /// Row-major solution matrix `X` (`rows × cols`).
    pub x: Vec<f64>,
    /// Number of rows `m`.
    pub rows: usize,
    /// Number of columns `n`.
    pub cols: usize,
    /// Exact Frobenius residual norm (`||A X + X B - C||_F` or Lyapunov equivalent).
    pub residual_norm: f64,
    /// Number of iterations performed (Schur QR iterations or sign/doubling steps).
    pub iters: usize,
}

// ---------------------------------------------------------------------------
// Dense f64 linear algebra helpers
// ---------------------------------------------------------------------------

/// Dense matrix multiply `C[m, n] = A[m, k] * B[k, n]` (row-major).
fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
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

/// Dense matrix multiply `C[m, n] = A^T[m, k] * B[k, n]` where `A` is `[k, m]` and `B` is `[k, n]`.
fn matmul_at_b(a: &[f64], b: &[f64], k: usize, m: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for t in 0..k {
        let a_row = &a[t * m..(t + 1) * m];
        let b_row = &b[t * n..(t + 1) * n];
        for i in 0..m {
            let a_ti = a_row[i];
            if a_ti == 0.0_f64 {
                continue;
            }
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] += a_ti * b_row[j];
            }
        }
    }
    c
}

/// Dense matrix multiply `C[m, n] = A[m, k] * B^T[k, n]` where `A` is `[m, k]` and `B` is `[n, k]`.
fn matmul_a_bt(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0_f64;
            for t in 0..k {
                acc += a_row[t] * b_row[t];
            }
            c_row[j] = acc;
        }
    }
    c
}

/// Transpose a row-major `rows × cols` matrix into `cols × rows`.
fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// Frobenius norm `||A||_F`.
#[inline]
fn frob_norm(a: &[f64]) -> f64 {
    a.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

/// Enforce exact symmetry `A <- 0.5 * (A + A^T)` in-place.
fn symmetrize_in_place(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5_f64 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
}

/// Partial-pivoted `PA = LU` factorization in `f64`.
struct LuFactor {
    lu: Vec<f64>,
    perm: Vec<usize>,
    n: usize,
    log_abs_det: f64,
}

impl LuFactor {
    fn factorize(a: &[f64], n: usize) -> Result<Self, String> {
        if a.len() != n * n {
            return Err(format!(
                "LU factorization expects {} entries for {n}x{n}, got {}",
                n * n,
                a.len()
            ));
        }
        if n == 0 {
            return Ok(Self {
                lu: Vec::new(),
                perm: Vec::new(),
                n: 0,
                log_abs_det: 0.0_f64,
            });
        }
        if a.iter().any(|v| !v.is_finite()) {
            return Err("matrix contains non-finite values".to_string());
        }
        let max_a = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if max_a == 0.0_f64 {
            return Err("matrix is identically zero".to_string());
        }

        let mut lu = a.to_vec();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut log_abs_det = 0.0_f64;

        for k in 0..n {
            let mut piv = k;
            let mut piv_val = lu[k * n + k].abs();
            for i in (k + 1)..n {
                let v = lu[i * n + k].abs();
                if v > piv_val {
                    piv_val = v;
                    piv = i;
                }
            }
            if piv_val <= 1e-14_f64 * max_a || !piv_val.is_finite() {
                return Err(format!(
                    "singular or near-singular matrix at pivot {k} (|piv|={piv_val:.3e})"
                ));
            }
            if piv != k {
                for j in 0..n {
                    lu.swap(k * n + j, piv * n + j);
                }
                perm.swap(k, piv);
            }
            let diag = lu[k * n + k];
            log_abs_det += diag.abs().ln();
            let inv_diag = 1.0_f64 / diag;
            for i in (k + 1)..n {
                let mult = lu[i * n + k] * inv_diag;
                lu[i * n + k] = mult;
                for j in (k + 1)..n {
                    lu[i * n + j] -= mult * lu[k * n + j];
                }
            }
        }

        Ok(Self {
            lu,
            perm,
            n,
            log_abs_det,
        })
    }

    fn solve_vec(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = b[self.perm[i]];
        }
        for i in 0..n {
            let row = i * n;
            let mut s = y[i];
            for j in 0..i {
                s -= self.lu[row + j] * y[j];
            }
            y[i] = s;
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let row = i * n;
            let mut s = y[i];
            for j in (i + 1)..n {
                s -= self.lu[row + j] * x[j];
            }
            x[i] = s / self.lu[row + i];
        }
        x
    }

    fn inverse(&self) -> Vec<f64> {
        let n = self.n;
        let mut inv = vec![0.0_f64; n * n];
        let mut y = vec![0.0_f64; n];
        let mut x = vec![0.0_f64; n];
        for col in 0..n {
            for i in 0..n {
                y[i] = if self.perm[i] == col { 1.0_f64 } else { 0.0_f64 };
            }
            for i in 0..n {
                let row = i * n;
                let mut s = y[i];
                for j in 0..i {
                    s -= self.lu[row + j] * y[j];
                }
                y[i] = s;
            }
            for i in (0..n).rev() {
                let row = i * n;
                let mut s = y[i];
                for j in (i + 1)..n {
                    s -= self.lu[row + j] * x[j];
                }
                x[i] = s / self.lu[row + i];
                inv[i * n + col] = x[i];
            }
        }
        inv
    }
}

/// Solve a dense square linear system `A x = b` (`A ∈ R^{n×n}`, `b ∈ R^n`) via partial-pivoted
/// Gaussian elimination (`PA = LU`).
pub fn solve_linear_system(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if a.len() != n * n {
        return Err(format!(
            "expected a.len() == {}, got {}",
            n * n,
            a.len()
        ));
    }
    if b.len() != n {
        return Err(format!("expected b.len() == {n}, got {}", b.len()));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let lu = LuFactor::factorize(a, n)?;
    Ok(lu.solve_vec(b))
}

// ---------------------------------------------------------------------------
// Real Schur Decomposition (Householder Hessenberg + Francis Implicit QR)
// ---------------------------------------------------------------------------

/// Reduce real `A ∈ R^{n×n}` to upper Hessenberg form `Q^T A Q = H` via Householder reflectors.
fn hessenberg_reduce(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut h = a.to_vec();
    let mut q = vec![0.0_f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0_f64;
    }
    if n <= 2 {
        return (q, h);
    }

    let mut v = vec![0.0_f64; n];
    for k in 0..(n - 2) {
        let len = n - k - 1;
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let val = h[(k + 1 + i) * n + k];
            norm_sq += val * val;
        }
        if norm_sq <= 1e-300_f64 {
            continue;
        }
        let norm = norm_sq.sqrt();
        let x0 = h[(k + 1) * n + k];
        let alpha = if x0 >= 0.0_f64 { -norm } else { norm };
        v[0] = x0 - alpha;
        for i in 1..len {
            v[i] = h[(k + 1 + i) * n + k];
        }
        let mut v_nsq = 0.0_f64;
        for i in 0..len {
            v_nsq += v[i] * v[i];
        }
        if v_nsq <= 1e-300_f64 {
            continue;
        }
        let beta = 2.0_f64 / v_nsq;

        // Left-apply (I - beta v v^T) to rows (k+1)..n, cols k..n
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in 0..len {
                dot += v[i] * h[(k + 1 + i) * n + j];
            }
            let scale = beta * dot;
            for i in 0..len {
                h[(k + 1 + i) * n + j] -= scale * v[i];
            }
        }
        for i in (k + 2)..n {
            h[i * n + k] = 0.0_f64;
        }

        // Right-apply (I - beta v v^T) to cols (k+1)..n, rows 0..n
        for i in 0..n {
            let row = i * n;
            let mut dot = 0.0_f64;
            for j in 0..len {
                dot += h[row + (k + 1 + j)] * v[j];
            }
            let scale = beta * dot;
            for j in 0..len {
                h[row + (k + 1 + j)] -= scale * v[j];
            }
        }

        // Accumulate Q <- Q (I - beta v v^T)
        for i in 0..n {
            let row = i * n;
            let mut dot = 0.0_f64;
            for j in 0..len {
                dot += q[row + (k + 1 + j)] * v[j];
            }
            let scale = beta * dot;
            for j in 0..len {
                q[row + (k + 1 + j)] -= scale * v[j];
            }
        }
    }

    (q, h)
}

/// If the deflated `2×2` block at `(p, p+1)` has real eigenvalues, triangularize it via a Givens
/// similarity transformation and accumulate into `Q`. Complex-conjugate blocks are left intact.
fn canonicalize_2x2_schur(h: &mut [f64], q: &mut [f64], n: usize, p: usize) {
    let a = h[p * n + p];
    let b = h[p * n + (p + 1)];
    let c = h[(p + 1) * n + p];
    let d = h[(p + 1) * n + (p + 1)];
    if c == 0.0_f64 {
        return;
    }
    let half_diff = 0.5_f64 * (a - d);
    let disc = half_diff * half_diff + b * c;
    if disc < 0.0_f64 {
        // Complex conjugate eigenvalue pair: keep canonical 2x2 real Schur block.
        return;
    }
    let sqrt_disc = disc.sqrt();
    let tau = if half_diff >= 0.0_f64 {
        half_diff + sqrt_disc
    } else {
        half_diff - sqrt_disc
    };
    let norm = tau.hypot(c);
    if norm == 0.0_f64 {
        return;
    }
    let cs = tau / norm;
    let sn = c / norm;

    // Left-apply G^T = [[cs, sn], [-sn, cs]] to rows (p, p+1), cols p..n
    for j in p..n {
        let r0 = h[p * n + j];
        let r1 = h[(p + 1) * n + j];
        h[p * n + j] = cs * r0 + sn * r1;
        h[(p + 1) * n + j] = -sn * r0 + cs * r1;
    }
    // Right-apply G = [[cs, -sn], [sn, cs]] to cols (p, p+1), rows 0..=(p+1)
    for i in 0..=(p + 1) {
        let c0 = h[i * n + p];
        let c1 = h[i * n + (p + 1)];
        h[i * n + p] = cs * c0 + sn * c1;
        h[i * n + (p + 1)] = -sn * c0 + cs * c1;
    }
    h[(p + 1) * n + p] = 0.0_f64;

    // Accumulate Q <- Q G
    for i in 0..n {
        let q0 = q[i * n + p];
        let q1 = q[i * n + (p + 1)];
        q[i * n + p] = cs * q0 + sn * q1;
        q[i * n + (p + 1)] = -sn * q0 + cs * q1;
    }
}

/// Internal Real-Schur decomposition returning `(Q, T, total_qr_iters)` such that
/// `Q^T Q = I`, `Q^T A Q = T`, and `T` is upper quasi-triangular (`1×1` real and `2×2` complex
/// conjugate diagonal blocks).
fn real_schur_with_iters(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
    if a.len() != n * n {
        return Err(format!(
            "expected a.len() == {}, got {}",
            n * n,
            a.len()
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    if n == 1 {
        return Ok((vec![1.0_f64], vec![a[0]], 0));
    }

    let (mut q, mut h) = hessenberg_reduce(a, n);
    let h_norm = frob_norm(&h);
    if !h_norm.is_finite() {
        return Err("input matrix contains non-finite values".to_string());
    }
    if h_norm == 0.0_f64 {
        return Ok((q, h, 0));
    }

    let mut hi = n - 1;
    let mut iter_block = 0usize;
    let mut total_iters = 0usize;
    let max_block_iters = 60 * n.max(10);

    while hi > 0 {
        // Scan upward from hi to find the bottom-most active unreduced Hessenberg block lo..=hi.
        let mut lo = hi;
        while lo > 0 {
            let diag_sum = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let tol_sub = f64::EPSILON * if diag_sum > 0.0_f64 { diag_sum } else { h_norm };
            if h[lo * n + (lo - 1)].abs() <= tol_sub {
                h[lo * n + (lo - 1)] = 0.0_f64;
                break;
            }
            lo -= 1;
        }

        if lo == hi {
            // 1x1 block deflated at index hi.
            hi -= 1;
            iter_block = 0;
            continue;
        }
        if lo + 1 == hi {
            // 2x2 block deflated at indices (lo, hi).
            canonicalize_2x2_schur(&mut h, &mut q, n, lo);
            if lo == 0 {
                break;
            }
            hi = lo - 1;
            iter_block = 0;
            continue;
        }

        // Active unreduced Hessenberg block of size >= 3: perform Francis double-shift QR step.
        iter_block += 1;
        total_iters += 1;
        if iter_block > max_block_iters {
            return Err(format!(
                "Francis QR failed to converge on block {lo}..={hi} after {iter_block} iterations"
            ));
        }

        let (s, t) = if iter_block % 20 == 0 {
            let w = h[(lo + 1) * n + lo].abs() + h[(lo + 2) * n + (lo + 1)].abs();
            let d1 = 0.75_f64 * w + h[lo * n + lo];
            (2.0_f64 * d1, d1 * d1 + 0.4375_f64 * w * w)
        } else if iter_block % 10 == 0 {
            let w = h[hi * n + (hi - 1)].abs() + h[(hi - 1) * n + (hi - 2)].abs();
            let d1 = 0.75_f64 * w + h[hi * n + hi];
            (2.0_f64 * d1, d1 * d1 + 0.4375_f64 * w * w)
        } else {
            let a11 = h[(hi - 1) * n + (hi - 1)];
            let a12 = h[(hi - 1) * n + hi];
            let a21 = h[hi * n + (hi - 1)];
            let a22 = h[hi * n + hi];
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];

        let mut x = h00 * h00 + h01 * h10 - s * h00 + t;
        let mut y = h10 * (h00 + h11 - s);
        let mut z = h10 * h21;
        if x.abs() + y.abs() + z.abs() == 0.0_f64 {
            let w = h[hi * n + (hi - 1)].abs()
                + h[(hi - 1) * n + (hi - 2)].abs()
                + 1e-12_f64 * h_norm;
            let d1 = 0.75_f64 * w + h[hi * n + hi];
            let s_fb = 2.0_f64 * d1;
            let t_fb = d1 * d1 + 0.4375_f64 * w * w;
            x = h00 * h00 + h01 * h10 - s_fb * h00 + t_fb;
            y = h10 * (h00 + h11 - s_fb);
            z = h10 * h21;
        }

        // Chase the 3x3 bulge down from k = lo to k = hi - 2.
        for k in lo..=(hi - 2) {
            let scale = x.abs() + y.abs() + z.abs();
            if scale > 0.0_f64 {
                let xs = x / scale;
                let ys = y / scale;
                let zs = z / scale;
                let norm = (xs * xs + ys * ys + zs * zs).sqrt();
                let alpha = if xs >= 0.0_f64 { -norm } else { norm };
                let v0 = xs - alpha;
                let v1 = ys;
                let v2 = zs;
                let v_nsq = v0 * v0 + v1 * v1 + v2 * v2;
                if v_nsq > 1e-300_f64 {
                    let beta = 2.0_f64 / v_nsq;
                    let col_start = if k > lo { k - 1 } else { lo };
                    for j in col_start..n {
                        let dot = v0 * h[k * n + j]
                            + v1 * h[(k + 1) * n + j]
                            + v2 * h[(k + 2) * n + j];
                        let sc = beta * dot;
                        h[k * n + j] -= sc * v0;
                        h[(k + 1) * n + j] -= sc * v1;
                        h[(k + 2) * n + j] -= sc * v2;
                    }
                    if k > lo {
                        h[(k + 1) * n + (k - 1)] = 0.0_f64;
                        h[(k + 2) * n + (k - 1)] = 0.0_f64;
                    }

                    let row_end = (k + 3).min(hi);
                    for i in 0..=row_end {
                        let row = i * n;
                        let dot =
                            h[row + k] * v0 + h[row + (k + 1)] * v1 + h[row + (k + 2)] * v2;
                        let sc = beta * dot;
                        h[row + k] -= sc * v0;
                        h[row + (k + 1)] -= sc * v1;
                        h[row + (k + 2)] -= sc * v2;
                    }

                    for i in 0..n {
                        let row = i * n;
                        let dot =
                            q[row + k] * v0 + q[row + (k + 1)] * v1 + q[row + (k + 2)] * v2;
                        let sc = beta * dot;
                        q[row + k] -= sc * v0;
                        q[row + (k + 1)] -= sc * v1;
                        q[row + (k + 2)] -= sc * v2;
                    }
                }
            }

            x = h[(k + 1) * n + k];
            y = h[(k + 2) * n + k];
            z = if k + 3 <= hi {
                h[(k + 3) * n + k]
            } else {
                0.0_f64
            };
        }

        // Final 2x2 Givens rotation eliminating h[hi, hi - 2].
        let r = x.hypot(y);
        if r > 0.0_f64 {
            let cs = x / r;
            let sn = y / r;
            for j in (hi - 2)..n {
                let r0 = h[(hi - 1) * n + j];
                let r1 = h[hi * n + j];
                h[(hi - 1) * n + j] = cs * r0 + sn * r1;
                h[hi * n + j] = -sn * r0 + cs * r1;
            }
            h[hi * n + (hi - 2)] = 0.0_f64;

            for i in 0..=hi {
                let c0 = h[i * n + (hi - 1)];
                let c1 = h[i * n + hi];
                h[i * n + (hi - 1)] = cs * c0 + sn * c1;
                h[i * n + hi] = -sn * c0 + cs * c1;
            }

            for i in 0..n {
                let q0 = q[i * n + (hi - 1)];
                let q1 = q[i * n + hi];
                q[i * n + (hi - 1)] = cs * q0 + sn * q1;
                q[i * n + hi] = -sn * q0 + cs * q1;
            }
        }
    }

    // Zero any strictly sub-subdiagonal entries cleanly.
    for i in 2..n {
        for j in 0..(i - 1) {
            h[i * n + j] = 0.0_f64;
        }
    }

    Ok((q, h, total_iters))
}

/// Compute the Real-Schur decomposition `Q^T A Q = T` of a real square matrix `A ∈ R^{n×n}`,
/// returning `(Q, T)` where `Q` is orthogonal and `T` is upper quasi-triangular.
pub fn real_schur_decomposition(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (q, t, _) = real_schur_with_iters(a, n)?;
    Ok((q, t))
}

/// Partition an upper quasi-triangular Real-Schur matrix `T ∈ R^{n×n}` into `(start, size)` blocks
/// with `size ∈ {1, 2}`.
fn extract_schur_blocks(t: &[f64], n: usize) -> Vec<(usize, usize)> {
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && t[(i + 1) * n + i] != 0.0_f64 {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }
    blocks
}

/// Compute exact Frobenius residual `||A X + X B - C||_F`.
fn sylvester_residual(a: &[f64], m: usize, b: &[f64], n: usize, c: &[f64], x: &[f64]) -> f64 {
    let ax = matmul(a, x, m, m, n);
    let xb = matmul(x, b, m, n, n);
    let mut sum_sq = 0.0_f64;
    for idx in 0..(m * n) {
        let diff = ax[idx] + xb[idx] - c[idx];
        sum_sq += diff * diff;
    }
    sum_sq.sqrt()
}

// ---------------------------------------------------------------------------
// 1. Bartels–Stewart (1972) Exact Sylvester Solver
// ---------------------------------------------------------------------------

/// Solve the continuous Sylvester equation `A X + X B = C` (`A: m×m`, `B: n×n`, `C, X: m×n`)
/// exactly via the **Bartels–Stewart (1972)** algorithm:
///
/// 1. Real-Schur factorizations `U^T A U = R` and `V^T B V = S` (upper quasi-triangular),
/// 2. Transform `F = U^T C V`,
/// 3. Block backward substitution solving `1×1`, `1×2`, `2×1`, and `2×2` Sylvester blocks of
///    `R Y + Y S = F`,
/// 4. Back-transform `X = U Y V^T`.
pub fn solve_sylvester_bartels_stewart(
    a: &[f64],
    m: usize,
    b: &[f64],
    n: usize,
    c: &[f64],
) -> Result<SylvesterSolution, String> {
    if a.len() != m * m {
        return Err(format!("expected a.len() == {}, got {}", m * m, a.len()));
    }
    if b.len() != n * n {
        return Err(format!("expected b.len() == {}, got {}", n * n, b.len()));
    }
    if c.len() != m * n {
        return Err(format!("expected c.len() == {}, got {}", m * n, c.len()));
    }
    if m == 0 || n == 0 {
        return Ok(SylvesterSolution {
            x: Vec::new(),
            rows: m,
            cols: n,
            residual_norm: 0.0_f64,
            iters: 0,
        });
    }

    let (u, r, iters_a) = real_schur_with_iters(a, m)?;
    let (v, s, iters_b) = real_schur_with_iters(b, n)?;

    // F = U^T C V
    let utc = matmul_at_b(&u, c, m, m, n);
    let f = matmul(&utc, &v, m, n, n);

    let r_blocks = extract_schur_blocks(&r, m);
    let s_blocks = extract_schur_blocks(&s, n);

    let mut y = vec![0.0_f64; m * n];
    let mut small_mat = [0.0_f64; 16];
    let mut small_rhs = [0.0_f64; 4];

    // Sweep columns J left-to-right and rows I bottom-to-top so all dependencies are resolved.
    for &(j0, q_len) in &s_blocks {
        for &(i0, p_len) in r_blocks.iter().rev() {
            let k_dim = p_len * q_len;
            for entry in &mut small_mat[..k_dim * k_dim] {
                *entry = 0.0_f64;
            }

            // Build modified RHS block G = F_{IJ} - sum_{k >= i0 + p_len} R_{I,k} Y_{k,J}
            //                                     - sum_{l < j0} Y_{I,l} S_{l,J}
            for ii in 0..p_len {
                let row_idx = i0 + ii;
                for jj in 0..q_len {
                    let col_idx = j0 + jj;
                    let mut val = f[row_idx * n + col_idx];
                    for k in (i0 + p_len)..m {
                        val -= r[row_idx * m + k] * y[k * n + col_idx];
                    }
                    for l in 0..j0 {
                        val -= y[row_idx * n + l] * s[l * n + col_idx];
                    }
                    small_rhs[ii * q_len + jj] = val;
                }
            }

            // Assemble Kronecker linear system for R_{II} Y_{IJ} + Y_{IJ} S_{JJ} = G.
            for ii in 0..p_len {
                for jj in 0..q_len {
                    let eq_row = ii * q_len + jj;
                    for aa in 0..p_len {
                        let eq_col = aa * q_len + jj;
                        small_mat[eq_row * k_dim + eq_col] += r[(i0 + ii) * m + (i0 + aa)];
                    }
                    for bb in 0..q_len {
                        let eq_col = ii * q_len + bb;
                        small_mat[eq_row * k_dim + eq_col] += s[(j0 + bb) * n + (j0 + jj)];
                    }
                }
            }

            let block_sol = solve_linear_system(
                &small_mat[..k_dim * k_dim],
                &small_rhs[..k_dim],
                k_dim,
            )
            .map_err(|e| {
                format!(
                    "Sylvester operator singular (resonant spectra lambda(A) + lambda(B) == 0) at block ({i0}, {j0}): {e}"
                )
            })?;

            for ii in 0..p_len {
                for jj in 0..q_len {
                    y[(i0 + ii) * n + (j0 + jj)] = block_sol[ii * q_len + jj];
                }
            }
        }
    }

    // X = U Y V^T
    let uy = matmul(&u, &y, m, m, n);
    let x = matmul_a_bt(&uy, &v, m, n, n);
    let residual_norm = sylvester_residual(a, m, b, n, c, &x);

    Ok(SylvesterSolution {
        x,
        rows: m,
        cols: n,
        residual_norm,
        iters: iters_a + iters_b,
    })
}

// ---------------------------------------------------------------------------
// 2. Zolotarev / Roberts Matrix Sign Sylvester Solver
// ---------------------------------------------------------------------------

/// Solve `A X + X B = C` via the block **matrix sign** iteration (Roberts 1980 / Nakatsukasa–Freund
/// Zolotarev rational sign) when `A` and `B` both have spectra in the open left half-plane
/// (Hurwitz) or both in the open right half-plane.
///
/// Exploits the exact block-upper-triangular structure of `Z = [[A', -C'], [0, -B']]`:
/// - Uses determinantal-scaled Newton steps `Z_{k+1} = 0.5 * (gamma Z_k + (1/gamma) Z_k^{-1})`
///   for rapid global contraction, and
/// - Switches to the cubic degree-3 Zolotarev–Padé partial-fraction step
///   `Z_{k+1} = (1/3) Z_k + (8/9) (Z_k + (1/3) Z_k^{-1})^{-1}` inside the local basin without
///   ever squaring the condition number.
pub fn solve_sylvester_zolotarev(
    a: &[f64],
    m: usize,
    b: &[f64],
    n: usize,
    c: &[f64],
    cfg: &SylvesterConfig,
) -> Result<SylvesterSolution, String> {
    if a.len() != m * m {
        return Err(format!("expected a.len() == {}, got {}", m * m, a.len()));
    }
    if b.len() != n * n {
        return Err(format!("expected b.len() == {}, got {}", n * n, b.len()));
    }
    if c.len() != m * n {
        return Err(format!("expected c.len() == {}, got {}", m * n, c.len()));
    }
    if m == 0 || n == 0 {
        return Ok(SylvesterSolution {
            x: Vec::new(),
            rows: m,
            cols: n,
            residual_norm: 0.0_f64,
            iters: 0,
        });
    }

    // Detect Hurwitz (open LHP) vs open RHP via traces and orient into open RHP:
    // (-A) X + X (-B) = -C  =>  Z_0 = [[A', -C'], [0, -B']].
    let mut tr_a = 0.0_f64;
    for i in 0..m {
        tr_a += a[i * m + i];
    }
    let mut tr_b = 0.0_f64;
    for j in 0..n {
        tr_b += b[j * n + j];
    }
    let flip_sign = (tr_a + tr_b) < 0.0_f64;
    let sgn = if flip_sign { -1.0_f64 } else { 1.0_f64 };

    // Maintain block upper-triangular Z_k = [[ak, ck], [0, bk]] with invariant ak X - X bk + ck = 0.
    let mut ak: Vec<f64> = a.iter().map(|&v| sgn * v).collect();
    let mut bk: Vec<f64> = b.iter().map(|&v| -sgn * v).collect();
    let mut ck: Vec<f64> = c.iter().map(|&v| -sgn * v).collect();

    let total_dim = (m + n) as f64;
    let mut prev_rel = f64::INFINITY;
    let mut iters = 0usize;

    for it in 1..=cfg.max_iters {
        iters = it;
        let lu_a = LuFactor::factorize(&ak, m)
            .map_err(|e| format!("Zolotarev sign iteration failed inverting A block: {e}"))?;
        let lu_b = LuFactor::factorize(&bk, n)
            .map_err(|e| format!("Zolotarev sign iteration failed inverting B block: {e}"))?;
        let a_inv = lu_a.inverse();
        let b_inv = lu_b.inverse();

        // Off-diagonal block of Z_k^{-1} is -A_k^{-1} C_k B_k^{-1}.
        let a_inv_c = matmul(&a_inv, &ck, m, m, n);
        let a_inv_c_b_inv = matmul(&a_inv_c, &b_inv, m, n, n);

        let mut a_next = vec![0.0_f64; m * m];
        let mut b_next = vec![0.0_f64; n * n];
        let mut c_next = vec![0.0_f64; m * n];

        if prev_rel <= 0.35_f64 {
            // Cubic degree-3 Zolotarev-Pade step:
            // Z_{k+1} = (1/3) Z_k + (8/9) (Z_k + (1/3) Z_k^{-1})^{-1}
            let one_third = 1.0_f64 / 3.0_f64;
            let eight_ninths = 8.0_f64 / 9.0_f64;

            let mut ma = vec![0.0_f64; m * m];
            for idx in 0..(m * m) {
                ma[idx] = ak[idx] + one_third * a_inv[idx];
            }
            let mut mb = vec![0.0_f64; n * n];
            for idx in 0..(n * n) {
                mb[idx] = bk[idx] + one_third * b_inv[idx];
            }
            let mut mc = vec![0.0_f64; m * n];
            for idx in 0..(m * n) {
                mc[idx] = ck[idx] - one_third * a_inv_c_b_inv[idx];
            }

            let lu_ma = LuFactor::factorize(&ma, m)
                .map_err(|e| format!("Zolotarev degree-3 step failed inverting M_A: {e}"))?;
            let lu_mb = LuFactor::factorize(&mb, n)
                .map_err(|e| format!("Zolotarev degree-3 step failed inverting M_B: {e}"))?;
            let ma_inv = lu_ma.inverse();
            let mb_inv = lu_mb.inverse();
            let ma_inv_mc = matmul(&ma_inv, &mc, m, m, n);
            let ma_inv_mc_mb_inv = matmul(&ma_inv_mc, &mb_inv, m, n, n);

            for idx in 0..(m * m) {
                a_next[idx] = one_third * ak[idx] + eight_ninths * ma_inv[idx];
            }
            for idx in 0..(n * n) {
                b_next[idx] = one_third * bk[idx] + eight_ninths * mb_inv[idx];
            }
            for idx in 0..(m * n) {
                c_next[idx] = one_third * ck[idx] - eight_ninths * ma_inv_mc_mb_inv[idx];
            }
        } else {
            // Determinantal-scaled Newton step:
            // Z_{k+1} = 0.5 * (gamma * Z_k + (1/gamma) * Z_k^{-1})
            let gamma = if cfg.use_scaling {
                let log_det = lu_a.log_abs_det + lu_b.log_abs_det;
                (-log_det / total_dim).exp().clamp(1e-6_f64, 1e6_f64)
            } else {
                1.0_f64
            };
            let inv_gamma = 1.0_f64 / gamma;

            for idx in 0..(m * m) {
                a_next[idx] = 0.5_f64 * (gamma * ak[idx] + inv_gamma * a_inv[idx]);
            }
            for idx in 0..(n * n) {
                b_next[idx] = 0.5_f64 * (gamma * bk[idx] + inv_gamma * b_inv[idx]);
            }
            for idx in 0..(m * n) {
                c_next[idx] = 0.5_f64 * (gamma * ck[idx] - inv_gamma * a_inv_c_b_inv[idx]);
            }
        }

        let mut diff_a_sq = 0.0_f64;
        let mut norm_a_sq = 0.0_f64;
        for idx in 0..(m * m) {
            let d = a_next[idx] - ak[idx];
            diff_a_sq += d * d;
            norm_a_sq += a_next[idx] * a_next[idx];
        }
        let mut diff_b_sq = 0.0_f64;
        let mut norm_b_sq = 0.0_f64;
        for idx in 0..(n * n) {
            let d = b_next[idx] - bk[idx];
            diff_b_sq += d * d;
            norm_b_sq += b_next[idx] * b_next[idx];
        }
        let mut diff_c_sq = 0.0_f64;
        let mut norm_c_sq = 0.0_f64;
        for idx in 0..(m * n) {
            let d = c_next[idx] - ck[idx];
            diff_c_sq += d * d;
            norm_c_sq += c_next[idx] * c_next[idx];
        }

        ak = a_next;
        bk = b_next;
        ck = c_next;

        let rel_a = diff_a_sq.sqrt() / norm_a_sq.sqrt().max(1.0_f64);
        let rel_b = diff_b_sq.sqrt() / norm_b_sq.sqrt().max(1.0_f64);
        let rel_c = diff_c_sq.sqrt() / norm_c_sq.sqrt().max(1.0_f64);
        let rel = rel_a.max(rel_b).max(rel_c);
        if !rel.is_finite() {
            return Err("Zolotarev matrix-sign iteration diverged (non-finite state)".to_string());
        }
        prev_rel = rel;
        if rel <= cfg.tol {
            break;
        }
    }

    // Verify that diagonal blocks converged to (+I, -I) or (-I, +I).
    let mut err_pos = 0.0_f64;
    let mut err_neg = 0.0_f64;
    for i in 0..m {
        for j in 0..m {
            let id = if i == j { 1.0_f64 } else { 0.0_f64 };
            let v = ak[i * m + j];
            err_pos += (v - id) * (v - id);
            err_neg += (v + id) * (v + id);
        }
    }
    for i in 0..n {
        for j in 0..n {
            let id = if i == j { 1.0_f64 } else { 0.0_f64 };
            let v = bk[i * n + j];
            err_pos += (v + id) * (v + id);
            err_neg += (v - id) * (v - id);
        }
    }

    let extract_scale = if err_pos.sqrt() <= 1e-3_f64 * total_dim.sqrt() {
        -0.5_f64
    } else if err_neg.sqrt() <= 1e-3_f64 * total_dim.sqrt() {
        0.5_f64
    } else {
        return Err(
            "matrix-sign solver requires A and B to share the same open half-plane spectrum"
                .to_string(),
        );
    };

    let x: Vec<f64> = ck.iter().map(|&v| extract_scale * v).collect();
    let residual_norm = sylvester_residual(a, m, b, n, c, &x);

    Ok(SylvesterSolution {
        x,
        rows: m,
        cols: n,
        residual_norm,
        iters,
    })
}

// ---------------------------------------------------------------------------
// 3. Continuous & Discrete Lyapunov Solvers
// ---------------------------------------------------------------------------

/// Solve the continuous-time Lyapunov equation `A P + P A^T + Q = 0` (`A, Q, P ∈ R^{n×n}`)
/// via Bartels–Stewart and enforce exact symmetry `P = 0.5 * (P + P^T)`.
pub fn solve_lyapunov_continuous(
    a: &[f64],
    n: usize,
    q: &[f64],
) -> Result<SylvesterSolution, String> {
    if a.len() != n * n {
        return Err(format!("expected a.len() == {}, got {}", n * n, a.len()));
    }
    if q.len() != n * n {
        return Err(format!("expected q.len() == {}, got {}", n * n, q.len()));
    }
    if n == 0 {
        return Ok(SylvesterSolution {
            x: Vec::new(),
            rows: 0,
            cols: 0,
            residual_norm: 0.0_f64,
            iters: 0,
        });
    }

    let a_t = transpose(a, n, n);
    let neg_q: Vec<f64> = q.iter().map(|&v| -v).collect();
    let mut sol = solve_sylvester_bartels_stewart(a, n, &a_t, n, &neg_q)?;
    symmetrize_in_place(&mut sol.x, n);

    // Exact residual ||A P + P A^T + Q||_F on symmetrized P.
    let ap = matmul(a, &sol.x, n, n, n);
    let pat = matmul_a_bt(&sol.x, a, n, n, n);
    let mut sum_sq = 0.0_f64;
    for idx in 0..(n * n) {
        let r = ap[idx] + pat[idx] + q[idx];
        sum_sq += r * r;
    }
    sol.residual_norm = sum_sq.sqrt();
    Ok(sol)
}

/// Solve the discrete-time Lyapunov (Stein) equation `A P A^T - P + Q = 0` (`A, Q, P ∈ R^{n×n}`)
/// via **Smith (1968) squared doubling**:
///
/// ```text
/// P_{k+1} = P_k + A_k P_k A_k^T,    A_{k+1} = A_k^2
/// ```
///
/// Converges quadratically (`2^k` effective power terms after `k` steps) for any Schur-stable `A`
/// (`rho(A) < 1`). Enforces symmetry at each step and returns the exact Stein residual norm.
pub fn solve_lyapunov_discrete(
    a: &[f64],
    n: usize,
    q: &[f64],
    max_iters: usize,
    tol: f64,
) -> Result<SylvesterSolution, String> {
    if a.len() != n * n {
        return Err(format!("expected a.len() == {}, got {}", n * n, a.len()));
    }
    if q.len() != n * n {
        return Err(format!("expected q.len() == {}, got {}", n * n, q.len()));
    }
    if n == 0 {
        return Ok(SylvesterSolution {
            x: Vec::new(),
            rows: 0,
            cols: 0,
            residual_norm: 0.0_f64,
            iters: 0,
        });
    }

    let mut ak = a.to_vec();
    let mut pk = q.to_vec();
    symmetrize_in_place(&mut pk, n);

    let mut iters = 0usize;
    for it in 1..=max_iters {
        iters = it;
        let ak_pk = matmul(&ak, &pk, n, n, n);
        let delta = matmul_a_bt(&ak_pk, &ak, n, n, n);

        let delta_norm = frob_norm(&delta);
        if !delta_norm.is_finite() {
            return Err(
                "discrete Lyapunov Smith doubling diverged (check rho(A) < 1)".to_string(),
            );
        }

        for idx in 0..(n * n) {
            pk[idx] += delta[idx];
        }
        symmetrize_in_place(&mut pk, n);

        let ak_next = matmul(&ak, &ak, n, n, n);
        let ak_norm = frob_norm(&ak_next);
        if !ak_norm.is_finite() || ak_norm > 1e150_f64 {
            return Err(
                "discrete Lyapunov Smith doubling diverged (spectral radius >= 1)".to_string(),
            );
        }
        ak = ak_next;

        let p_norm = frob_norm(&pk).max(1.0_f64);
        if delta_norm <= tol * p_norm && (ak_norm < 1.0_f64 || delta_norm == 0.0_f64) {
            break;
        }
    }

    symmetrize_in_place(&mut pk, n);

    // Exact residual ||A P A^T - P + Q||_F.
    let ap = matmul(a, &pk, n, n, n);
    let apat = matmul_a_bt(&ap, a, n, n, n);
    let mut res_sq = 0.0_f64;
    for idx in 0..(n * n) {
        let r = apat[idx] - pk[idx] + q[idx];
        res_sq += r * r;
    }

    Ok(SylvesterSolution {
        x: pk,
        rows: n,
        cols: n,
        residual_norm: res_sq.sqrt(),
        iters,
    })
}

// ---------------------------------------------------------------------------
// 4. Matrix-Free Koopman Cross-Model Dynamics Alignment
// ---------------------------------------------------------------------------

/// Find the optimal linear alignment map `T ∈ R^{d_tgt × d_src}` (row-major) aligning a source
/// Koopman operator `K_src ∈ R^{d_src × d_src}` to a frozen target Koopman operator
/// `K_tgt ∈ R^{d_tgt × d_tgt}` using paired latent anchors:
///
/// ```text
/// min_T  ||K_tgt T - T K_src||_F^2 + lambda_anchor * ||T X_src - X_tgt||_F^2
/// ```
///
/// where `anchor_src` (`[n_anchors, d_src]`, row-major) holds the columns of `X_src` and
/// `anchor_tgt` (`[n_anchors, d_tgt]`, row-major) holds the columns of `X_tgt`.
///
/// Solved via matrix-free Conjugate Gradient on the symmetric PSD Sylvester normal operator
/// `H(T) = L^*(L(T)) + lambda_anchor * T (X_src X_src^T)` where `L(T) = K_tgt T - T K_src`,
/// never materializing the `(d_tgt * d_src)^2` dense Kronecker matrix.
pub fn align_dynamics_sylvester(
    k_src: &[f64],
    d_src: usize,
    k_tgt: &[f64],
    d_tgt: usize,
    anchor_src: &[f64],
    anchor_tgt: &[f64],
    n_anchors: usize,
    lambda_anchor: f64,
) -> Result<Vec<f64>, String> {
    if k_src.len() != d_src * d_src {
        return Err(format!(
            "expected k_src.len() == {}, got {}",
            d_src * d_src,
            k_src.len()
        ));
    }
    if k_tgt.len() != d_tgt * d_tgt {
        return Err(format!(
            "expected k_tgt.len() == {}, got {}",
            d_tgt * d_tgt,
            k_tgt.len()
        ));
    }
    if anchor_src.len() != n_anchors * d_src {
        return Err(format!(
            "expected anchor_src.len() == {}, got {}",
            n_anchors * d_src,
            anchor_src.len()
        ));
    }
    if anchor_tgt.len() != n_anchors * d_tgt {
        return Err(format!(
            "expected anchor_tgt.len() == {}, got {}",
            n_anchors * d_tgt,
            anchor_tgt.len()
        ));
    }
    if !lambda_anchor.is_finite() || lambda_anchor < 0.0_f64 {
        return Err("lambda_anchor must be finite and non-negative".to_string());
    }
    let n_vars = d_tgt * d_src;
    if n_vars == 0 {
        return Ok(Vec::new());
    }
    if n_anchors == 0 || lambda_anchor == 0.0_f64 {
        return Ok(vec![0.0_f64; n_vars]);
    }

    // Precompute small Gram matrices:
    // G_xx = X_src X_src^T = anchor_src^T * anchor_src  [d_src × d_src]
    // G_yx = X_tgt X_src^T = anchor_tgt^T * anchor_src  [d_tgt × d_src]
    let g_xx = matmul_at_b(anchor_src, anchor_src, n_anchors, d_src, d_src);
    let g_yx = matmul_at_b(anchor_tgt, anchor_src, n_anchors, d_tgt, d_src);

    // Right-hand side B = lambda_anchor * G_yx  [d_tgt × d_src]
    let rhs: Vec<f64> = g_yx.iter().map(|&v| lambda_anchor * v).collect();
    let rhs_norm = frob_norm(&rhs);
    if rhs_norm == 0.0_f64 {
        return Ok(vec![0.0_f64; n_vars]);
    }

    // Matrix-free application of symmetric PSD operator:
    // H(T) = K_tgt^T (K_tgt T - T K_src) - (K_tgt T - T K_src) K_src^T + lambda_anchor * T G_xx
    let apply_normal = |t_mat: &[f64]| -> Vec<f64> {
        let kt_t = matmul(k_tgt, t_mat, d_tgt, d_tgt, d_src);
        let t_ks = matmul(t_mat, k_src, d_tgt, d_src, d_src);
        let mut l_t = vec![0.0_f64; n_vars];
        for idx in 0..n_vars {
            l_t[idx] = kt_t[idx] - t_ks[idx];
        }
        let adj1 = matmul_at_b(k_tgt, &l_t, d_tgt, d_tgt, d_src);
        let adj2 = matmul_a_bt(&l_t, k_src, d_tgt, d_src, d_src);
        let anch = matmul(t_mat, &g_xx, d_tgt, d_src, d_src);

        let mut out = vec![0.0_f64; n_vars];
        for idx in 0..n_vars {
            out[idx] = adj1[idx] - adj2[idx] + lambda_anchor * anch[idx];
        }
        out
    };

    // Conjugate Gradient starting at T = 0.
    let mut t_sol = vec![0.0_f64; n_vars];
    let mut r = rhs;
    let mut p = r.clone();
    let mut rs_old: f64 = r.iter().map(|&v| v * v).sum();

    let max_cg_iters = (6 * n_vars).max(200);
    let tol_sq = (1e-13_f64 * rhs_norm) * (1e-13_f64 * rhs_norm);

    for _ in 0..max_cg_iters {
        if rs_old <= tol_sq {
            break;
        }
        let ap = apply_normal(&p);
        let p_ap: f64 = p.iter().zip(ap.iter()).map(|(&a_v, &b_v)| a_v * b_v).sum();
        if p_ap <= 1e-30_f64 * rs_old {
            break;
        }
        let alpha = rs_old / p_ap;
        for idx in 0..n_vars {
            t_sol[idx] += alpha * p[idx];
            r[idx] -= alpha * ap[idx];
        }
        let rs_new: f64 = r.iter().map(|&v| v * v).sum();
        if rs_new <= tol_sq {
            break;
        }
        let beta = rs_new / rs_old;
        for idx in 0..n_vars {
            p[idx] = r[idx] + beta * p[idx];
        }
        rs_old = rs_new;
    }

    Ok(t_sol)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_sym(&mut self) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0_f64 / ((1u64 << 53) as f64));
            2.0_f64 * u - 1.0_f64
        }
    }

    /// Build a non-symmetric matrix with prescribed complex conjugate pairs & real eigenvalues
    /// rotated by a random orthogonal similarity transform.
    fn make_complex_spectrum_matrix(n: usize, seed: u64, shift: f64) -> Vec<f64> {
        let mut rng = SplitMix64::new(seed);
        // Build block-upper-triangular matrix with 2x2 complex blocks + random upper coupling.
        let mut t = vec![0.0_f64; n * n];
        let mut i = 0usize;
        while i < n {
            if i + 1 < n {
                let re = shift - 0.3_f64 * (i as f64 + 1.0_f64);
                let im = 0.7_f64 + 0.5_f64 * (i as f64);
                t[i * n + i] = re;
                t[i * n + (i + 1)] = -im;
                t[(i + 1) * n + i] = im;
                t[(i + 1) * n + (i + 1)] = re;
                i += 2;
            } else {
                t[i * n + i] = shift - 0.4_f64 * (i as f64 + 1.0_f64);
                i += 1;
            }
        }
        for r in 0..n {
            for c in (r + 2)..n {
                t[r * n + c] = 0.6_f64 * rng.next_sym();
            }
        }

        // Random orthogonal Q via modified Gram-Schmidt.
        let mut q = vec![0.0_f64; n * n];
        for col in 0..n {
            for row in 0..n {
                q[row * n + col] = rng.next_sym();
            }
            for _ in 0..2 {
                for prev in 0..col {
                    let mut dot = 0.0_f64;
                    for row in 0..n {
                        dot += q[row * n + col] * q[row * n + prev];
                    }
                    for row in 0..n {
                        q[row * n + col] -= dot * q[row * n + prev];
                    }
                }
            }
            let mut nsq = 0.0_f64;
            for row in 0..n {
                nsq += q[row * n + col] * q[row * n + col];
            }
            let inv = 1.0_f64 / nsq.sqrt();
            for row in 0..n {
                q[row * n + col] *= inv;
            }
        }

        // A = Q T Q^T
        let qt = matmul(&q, &t, n, n, n);
        matmul_a_bt(&qt, &q, n, n, n)
    }

    #[test]
    fn test_real_schur_decomposition_complex_blocks() {
        let n = 6usize;
        let a = make_complex_spectrum_matrix(n, 101, -0.5_f64);
        let (q, t) = real_schur_decomposition(&a, n).expect("Schur decomposition failed");

        // Verify Q^T Q == I
        let qtq = matmul_at_b(&q, &q, n, n, n);
        let mut orth_err = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let id = if i == j { 1.0_f64 } else { 0.0_f64 };
                orth_err += (qtq[i * n + j] - id).powi(2);
            }
        }
        assert!(
            orth_err.sqrt() < 1e-12_f64,
            "Q orthogonality error too large: {}",
            orth_err.sqrt()
        );

        // Verify Q T Q^T == A
        let qt = matmul(&q, &t, n, n, n);
        let recon = matmul_a_bt(&qt, &q, n, n, n);
        let mut recon_err = 0.0_f64;
        for idx in 0..(n * n) {
            recon_err += (recon[idx] - a[idx]).powi(2);
        }
        assert!(
            recon_err.sqrt() < 1e-11_f64,
            "Schur reconstruction error too large: {}",
            recon_err.sqrt()
        );

        // Verify quasi-triangular structure with actual 2x2 blocks present.
        let blocks = extract_schur_blocks(&t, n);
        let total: usize = blocks.iter().map(|&(_, sz)| sz).sum();
        assert_eq!(total, n);
        assert!(
            blocks.iter().any(|&(_, sz)| sz == 2),
            "expected at least one 2x2 complex conjugate Schur block"
        );
    }

    #[test]
    fn test_bartels_stewart_nonsymmetric_complex_eigenvalues() {
        let m = 5usize;
        let n = 4usize;
        let a = make_complex_spectrum_matrix(m, 7, -0.4_f64);
        let b = make_complex_spectrum_matrix(n, 19, -0.3_f64);
        let mut rng = SplitMix64::new(33);
        let x_true: Vec<f64> = (0..(m * n)).map(|_| rng.next_sym()).collect();
        let ax = matmul(&a, &x_true, m, m, n);
        let xb = matmul(&x_true, &b, m, n, n);
        let c: Vec<f64> = (0..(m * n)).map(|i| ax[i] + xb[i]).collect();

        let sol = solve_sylvester_bartels_stewart(&a, m, &b, n, &c)
            .expect("Bartels-Stewart solve failed");
        assert!(
            sol.residual_norm < 1e-9_f64,
            "Bartels-Stewart residual too high: {:.3e}",
            sol.residual_norm
        );
        let mut x_err = 0.0_f64;
        for i in 0..(m * n) {
            x_err += (sol.x[i] - x_true[i]).powi(2);
        }
        assert!(
            x_err.sqrt() < 1e-9_f64,
            "Bartels-Stewart solution mismatch: {:.3e}",
            x_err.sqrt()
        );
    }

    #[test]
    fn test_zolotarev_sign_sylvester_hurwitz_and_rhp() {
        let m = 4usize;
        let n = 3usize;
        let a = make_complex_spectrum_matrix(m, 55, -0.5_f64);
        let b = make_complex_spectrum_matrix(n, 77, -0.6_f64);
        let mut rng = SplitMix64::new(99);
        let c: Vec<f64> = (0..(m * n)).map(|_| rng.next_sym()).collect();

        let sol_z = solve_sylvester_zolotarev(&a, m, &b, n, &c, &SylvesterConfig::default())
            .expect("Zolotarev sign Sylvester failed on Hurwitz system");
        let sol_bs = solve_sylvester_bartels_stewart(&a, m, &b, n, &c)
            .expect("Bartels-Stewart reference failed");

        assert!(
            sol_z.residual_norm < 1e-9_f64,
            "Zolotarev Hurwitz residual too high: {:.3e}",
            sol_z.residual_norm
        );
        let diff: f64 = sol_z
            .x
            .iter()
            .zip(sol_bs.x.iter())
            .map(|(&u, &v)| (u - v).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            diff < 1e-9_f64,
            "Zolotarev vs Bartels-Stewart mismatch: {:.3e}",
            diff
        );

        // Test open right half-plane directly (-A, -B).
        let a_rhp: Vec<f64> = a.iter().map(|&v| -v).collect();
        let b_rhp: Vec<f64> = b.iter().map(|&v| -v).collect();
        let sol_rhp =
            solve_sylvester_zolotarev(&a_rhp, m, &b_rhp, n, &c, &SylvesterConfig::default())
                .expect("Zolotarev sign Sylvester failed on RHP system");
        assert!(
            sol_rhp.residual_norm < 1e-9_f64,
            "Zolotarev RHP residual too high: {:.3e}",
            sol_rhp.residual_norm
        );
    }

    #[test]
    fn test_lyapunov_continuous_and_discrete_symmetry_psd_residual() {
        let n = 4usize;
        // Continuous Hurwitz A with complex eigenvalues.
        let a_cont = make_complex_spectrum_matrix(n, 202, -0.6_f64);
        let mut rng = SplitMix64::new(303);
        let g: Vec<f64> = (0..(n * n)).map(|_| rng.next_sym()).collect();
        let mut q = matmul_a_bt(&g, &g, n, n, n);
        for i in 0..n {
            q[i * n + i] += 0.25_f64;
        }

        let sol_c =
            solve_lyapunov_continuous(&a_cont, n, &q).expect("continuous Lyapunov failed");
        assert!(
            sol_c.residual_norm < 1e-10_f64,
            "continuous Lyapunov residual too high: {:.3e}",
            sol_c.residual_norm
        );
        // Check exact symmetry and PSD quadratic form v^T P v >= 0.
        for i in 0..n {
            for j in 0..n {
                assert_eq!(sol_c.x[i * n + j], sol_c.x[j * n + i]);
            }
        }
        for _ in 0..16 {
            let v: Vec<f64> = (0..n).map(|_| rng.next_sym()).collect();
            let mut qf = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    qf += v[i] * sol_c.x[i * n + j] * v[j];
                }
            }
            assert!(qf > 0.0_f64, "continuous Lyapunov solution not PD: v^T P v = {qf}");
        }

        // Discrete Schur-stable A (spectral radius < 0.85).
        let mut a_disc = vec![0.0_f64; n * n];
        let (s1, c1) = 0.6_f64.sin_cos();
        let (s2, c2) = 1.3_f64.sin_cos();
        a_disc[0] = 0.75_f64 * c1;
        a_disc[1] = -0.75_f64 * s1;
        a_disc[n] = 0.75_f64 * s1;
        a_disc[n + 1] = 0.75_f64 * c1;
        a_disc[2 * n + 2] = 0.80_f64 * c2;
        a_disc[2 * n + 3] = -0.80_f64 * s2;
        a_disc[3 * n + 2] = 0.80_f64 * s2;
        a_disc[3 * n + 3] = 0.80_f64 * c2;
        a_disc[2] = 0.4_f64;
        a_disc[n + 3] = -0.3_f64;

        let sol_d = solve_lyapunov_discrete(&a_disc, n, &q, 64, 1e-13_f64)
            .expect("discrete Lyapunov failed");
        assert!(
            sol_d.residual_norm < 1e-10_f64,
            "discrete Lyapunov residual too high: {:.3e}",
            sol_d.residual_norm
        );
        for i in 0..n {
            for j in 0..n {
                assert_eq!(sol_d.x[i * n + j], sol_d.x[j * n + i]);
            }
        }
        for _ in 0..16 {
            let v: Vec<f64> = (0..n).map(|_| rng.next_sym()).collect();
            let mut qf = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    qf += v[i] * sol_d.x[i * n + j] * v[j];
                }
            }
            assert!(qf > 0.0_f64, "discrete Lyapunov solution not PD: v^T P v = {qf}");
        }
    }

    #[test]
    fn test_align_dynamics_sylvester_koopman_recovery() {
        let d_src = 4usize;
        let d_tgt = 4usize;
        let k_src = make_complex_spectrum_matrix(d_src, 404, -0.2_f64);

        // Ground-truth invertible alignment T_true, defining conjugate target Koopman K_tgt = T K_src T^{-1}.
        let mut rng = SplitMix64::new(505);
        let mut t_true = vec![0.0_f64; d_tgt * d_src];
        for i in 0..d_tgt {
            for j in 0..d_src {
                t_true[i * d_src + j] = 0.4_f64 * rng.next_sym() + if i == j { 1.2_f64 } else { 0.0_f64 };
            }
        }
        let lu_t = LuFactor::factorize(&t_true, d_src).expect("T_true must be invertible");
        let t_inv = lu_t.inverse();
        let tk = matmul(&t_true, &k_src, d_tgt, d_src, d_src);
        let k_tgt = matmul(&tk, &t_inv, d_tgt, d_src, d_tgt);

        // Provide ONLY 2 paired anchor points (< d_src = 4!); dynamics K_tgt T = T K_src
        // propagates alignment across the full Krylov orbit!
        let n_anchors = 2usize;
        let anchor_src: Vec<f64> = (0..(n_anchors * d_src)).map(|_| rng.next_sym()).collect();
        let anchor_tgt = matmul_a_bt(&anchor_src, &t_true, n_anchors, d_src, d_tgt);

        let t_est = align_dynamics_sylvester(
            &k_src,
            d_src,
            &k_tgt,
            d_tgt,
            &anchor_src,
            &anchor_tgt,
            n_anchors,
            1.0_f64,
        )
        .expect("Koopman alignment failed");

        let err: f64 = t_est
            .iter()
            .zip(t_true.iter())
            .map(|(&u, &v)| (u - v).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            err < 1e-8_f64,
            "Koopman alignment failed to recover T_true from sparse anchors: err={err:.3e}"
        );
    }
}
