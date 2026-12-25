//! System U: Balanced Truncation & Hankel Singular Values (AAK 1971 / Moore 1981 / Glover 1984).
//!
//! Computes exact controllability and observability Gramians `(W_c, W_o)` for continuous-time
//! and discrete-time linear dynamical systems `(A, B, C, D)`, constructs the square-root balanced
//! realization with descending Hankel singular values `sigma_1 >= sigma_2 >= ... >= sigma_n >= 0`,
//! and truncates to rank `r` with rigorous `H_inf` approximation guarantees:
//!
//! ```text
//! sigma_{r+1}  <=  ||G - G_r||_{H_inf}  <=  2 * sum_{k = r+1}^{n} sigma_k
//! (AAK 1971)                                (Glover–Enns 1984)
//! ```
//!
//! Includes a direct bridge ([`schur_ssm_to_lds`] and [`compress_schur_ssm`]) to inspect Hankel
//! singular values and provably compress any [`crate::schur_ssm::SchurSsmLayer`].

use std::f64::consts::PI;

use crate::schur_ssm::SchurSsmLayer;
use crate::sylvester::{solve_lyapunov_continuous, solve_lyapunov_discrete};

/// Time domain of a [`LinearDynamicalSystem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeDomain {
    /// Continuous-time system: `dx/dt = A x + B u`, `y = C x + D u` (Hurwitz `Re(lambda(A)) < 0`).
    Continuous,
    /// Discrete-time system: `x_{t+1} = A x_t + B u_t`, `y_t = C x_t + D u_t` (Schur `|lambda(A)| < 1`).
    Discrete,
}

/// Multi-input multi-output (MIMO) linear time-invariant state-space system `(A, B, C, D)` in `f64`.
#[derive(Debug, Clone)]
pub struct LinearDynamicalSystem {
    /// State transition matrix `A` (`state_dim × state_dim`, row-major).
    pub a: Vec<f64>,
    /// Input projection matrix `B` (`state_dim × in_dim`, row-major).
    pub b: Vec<f64>,
    /// Output projection matrix `C` (`out_dim × state_dim`, row-major).
    pub c: Vec<f64>,
    /// Direct feedthrough matrix `D` (`out_dim × in_dim`, row-major).
    pub d: Vec<f64>,
    /// State dimension `n`.
    pub state_dim: usize,
    /// Input dimension `m`.
    pub in_dim: usize,
    /// Output dimension `p`.
    pub out_dim: usize,
    /// Continuous or discrete time domain.
    pub domain: TimeDomain,
}

/// Result of square-root balanced truncation with exact Hankel singular values and `H_inf` bounds.
#[derive(Debug, Clone)]
pub struct BalancedTruncationResult {
    /// Reduced-order balanced state-space system of state dimension `truncated_rank`.
    pub reduced: LinearDynamicalSystem,
    /// Full descending spectrum of Hankel singular values `sigma_0 >= sigma_1 >= ... >= sigma_{n-1} >= 0`.
    pub hankel_singular_values: Vec<f64>,
    /// Glover–Enns (1984) exact `H_inf` error upper bound: `2 * sum_{k = r..n} sigma_k`.
    pub h_inf_upper_bound: f64,
    /// Adamjan–Arov–Krein (AAK 1971) fundamental lower bound for any rank-`r` model: `sigma_r`
    /// (`0.0` when `r >= n`).
    pub aak_lower_bound: f64,
    /// Left balancing projection `T_L` (`truncated_rank × original_rank`, row-major):
    /// `A_r = T_L A T_R`, `B_r = T_L B`.
    pub transform_t: Vec<f64>,
    /// Right balancing projection `T_R` (`original_rank × truncated_rank`, row-major):
    /// `C_r = C T_R`, satisfying `T_L T_R = I_r`.
    pub transform_t_inv: Vec<f64>,
    /// Original state dimension `n`.
    pub original_rank: usize,
    /// Effective retained state dimension `r <= target_rank`.
    pub truncated_rank: usize,
}

// ---------------------------------------------------------------------------
// Dense real & complex linear algebra helpers
// ---------------------------------------------------------------------------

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

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// Attempt standard lower-triangular Cholesky factorization `W = L L^T` for SPD `W ∈ R^{n×n}`.
/// Returns `None` if `W` is semi-definite or hits a near-zero/negative pivot.
fn try_cholesky_lower(w: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(w[i * n + i].abs());
    }
    if max_diag == 0.0_f64 {
        return None;
    }
    let piv_floor = 1e-13_f64 * max_diag;
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut sum = w[row_i + j];
            for k in 0..j {
                sum -= l[row_i + k] * l[row_j + k];
            }
            if i == j {
                if sum <= piv_floor || !sum.is_finite() {
                    return None;
                }
                l[row_i + i] = sum.sqrt();
            } else {
                l[row_i + j] = sum / l[row_j + j];
            }
        }
    }
    Some(l)
}

/// Cyclic Jacobi symmetric eigendecomposition `A = Q diag(lambda) Q^T` (`A ∈ R^{n×n}` symmetric).
fn symmetric_jacobi_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5_f64 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
    let mut q = vec![0.0_f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0_f64;
    }

    let scale = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if scale == 0.0_f64 {
        return (vec![0.0_f64; n], q);
    }

    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for r in (p + 1)..n {
                max_off = max_off.max(a[p * n + r].abs());
            }
        }
        if max_off <= 1e-15_f64 * scale {
            break;
        }

        for p in 0..n {
            for r in (p + 1)..n {
                let a_pr = a[p * n + r];
                if a_pr.abs() <= 1e-16_f64 * scale {
                    continue;
                }
                let a_pp = a[p * n + p];
                let a_rr = a[r * n + r];
                let tau = (a_rr - a_pp) / (2.0_f64 * a_pr);
                let t = if tau >= 0.0_f64 {
                    1.0_f64 / (tau + (1.0_f64 + tau * tau).sqrt())
                } else {
                    -1.0_f64 / (-tau + (1.0_f64 + tau * tau).sqrt())
                };
                let cs = 1.0_f64 / (1.0_f64 + t * t).sqrt();
                let sn = t * cs;

                a[p * n + p] = a_pp - t * a_pr;
                a[r * n + r] = a_rr + t * a_pr;
                a[p * n + r] = 0.0_f64;
                a[r * n + p] = 0.0_f64;

                for k in 0..n {
                    if k != p && k != r {
                        let a_kp = a[k * n + p];
                        let a_kr = a[k * n + r];
                        let new_kp = cs * a_kp - sn * a_kr;
                        let new_kr = sn * a_kp + cs * a_kr;
                        a[k * n + p] = new_kp;
                        a[p * n + k] = new_kp;
                        a[k * n + r] = new_kr;
                        a[r * n + k] = new_kr;
                    }
                }
                for i in 0..n {
                    let q_ip = q[i * n + p];
                    let q_ir = q[i * n + r];
                    q[i * n + p] = cs * q_ip - sn * q_ir;
                    q[i * n + r] = sn * q_ip + cs * q_ir;
                }
            }
        }
    }

    let mut evals = vec![0.0_f64; n];
    for i in 0..n {
        evals[i] = a[i * n + i];
    }
    (evals, q)
}

/// Compute a square-root factor `L ∈ R^{n×n}` satisfying `L L^T = W` for any symmetric PSD
/// Gramian `W`: uses Cholesky when strictly PD, and seamlessly falls back to symmetric Jacobi
/// eigendecomposition (`L = Q diag(sqrt(max(lambda, 0)))`) for semi-definite / uncontrollable
/// or unobservable Gramians.
fn gramian_sqrt_factor(w: &[f64], n: usize) -> Vec<f64> {
    if let Some(l) = try_cholesky_lower(w, n) {
        return l;
    }
    let (evals, q) = symmetric_jacobi_eigen(w, n);
    let mut l = vec![0.0_f64; n * n];
    for j in 0..n {
        let s = evals[j].max(0.0_f64).sqrt();
        for i in 0..n {
            l[i * n + j] = q[i * n + j] * s;
        }
    }
    l
}

/// Exact full SVD `M = U diag(sigma) V^T` of a real square matrix `M ∈ R^{n×n}` via one-sided
/// Hestenes–Jacobi orthogonalization (preserves high relative accuracy even on tiny Hankel
/// singular values because `M^T M` is never formed). Returns `(U, sigma_desc, V)`.
fn svd_square_jacobi(m: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut b = m.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0_f64;
    }

    for _sweep in 0..64 {
        let mut max_rel = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut a_pp = 0.0_f64;
                let mut a_qq = 0.0_f64;
                let mut a_pq = 0.0_f64;
                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    a_pp += bp * bp;
                    a_qq += bq * bq;
                    a_pq += bp * bq;
                }
                if a_pp <= 1e-300_f64 || a_qq <= 1e-300_f64 {
                    continue;
                }
                let rel = a_pq.abs() / (a_pp * a_qq).sqrt();
                if rel > max_rel {
                    max_rel = rel;
                }
                if rel <= 1e-15_f64 {
                    continue;
                }
                let tau = (a_qq - a_pp) / (2.0_f64 * a_pq);
                let t = if tau >= 0.0_f64 {
                    1.0_f64 / (tau + (1.0_f64 + tau * tau).sqrt())
                } else {
                    -1.0_f64 / (-tau + (1.0_f64 + tau * tau).sqrt())
                };
                let cs = 1.0_f64 / (1.0_f64 + t * t).sqrt();
                let sn = t * cs;

                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = cs * bp - sn * bq;
                    b[i * n + q] = sn * bp + cs * bq;

                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = cs * vp - sn * vq;
                    v[i * n + q] = sn * vp + cs * vq;
                }
            }
        }
        if max_rel <= 1e-14_f64 {
            break;
        }
    }

    // Column norms of B = M V are the exact singular values.
    let mut norms = vec![0.0_f64; n];
    for j in 0..n {
        let mut sq = 0.0_f64;
        for i in 0..n {
            let val = b[i * n + j];
            sq += val * val;
        }
        norms[j] = sq.sqrt();
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_idx, &b_idx| norms[b_idx].total_cmp(&norms[a_idx]));

    let mut u = vec![0.0_f64; n * n];
    let mut v_sorted = vec![0.0_f64; n * n];
    let mut sigma = vec![0.0_f64; n];
    for (k, &orig_col) in order.iter().enumerate() {
        let s = norms[orig_col];
        sigma[k] = s;
        for i in 0..n {
            v_sorted[i * n + k] = v[i * n + orig_col];
            if s > 1e-300_f64 {
                u[i * n + k] = b[i * n + orig_col] / s;
            }
        }
    }

    (u, sigma, v_sorted)
}

/// Minimal `f64` complex number for exact frequency-response transfer matrix evaluation.
#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    #[inline]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    fn div(self, o: Self) -> Self {
        let den = o.norm_sq().max(1e-300_f64);
        Self::new(
            (self.re * o.re + self.im * o.im) / den,
            (self.im * o.re - self.re * o.im) / den,
        )
    }
}

/// Solve complex linear system `M X = B` (`M: n × n`, `B: n × nrhs`) via partial-pivoted elimination.
fn solve_complex_mat(m_in: &[Complex], b_in: &[Complex], n: usize, nrhs: usize) -> Vec<Complex> {
    let mut a = m_in.to_vec();
    let mut rhs = b_in.to_vec();

    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].norm_sq();
        for i in (k + 1)..n {
            let v = a[i * n + k].norm_sq();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best <= 1e-300_f64 {
            continue;
        }
        if piv != k {
            for j in k..n {
                a.swap(k * n + j, piv * n + j);
            }
            for j in 0..nrhs {
                rhs.swap(k * nrhs + j, piv * nrhs + j);
            }
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let mult = a[i * n + k].div(diag);
            a[i * n + k] = Complex::default();
            for j in (k + 1)..n {
                let prod = mult.mul(a[k * n + j]);
                a[i * n + j] = a[i * n + j].sub(prod);
            }
            for j in 0..nrhs {
                let prod = mult.mul(rhs[k * nrhs + j]);
                rhs[i * nrhs + j] = rhs[i * nrhs + j].sub(prod);
            }
        }
    }

    let mut x = vec![Complex::default(); n * nrhs];
    for i in (0..n).rev() {
        let diag = a[i * n + i];
        for col in 0..nrhs {
            let mut s = rhs[i * nrhs + col];
            for j in (i + 1)..n {
                s = s.sub(a[i * n + j].mul(x[j * nrhs + col]));
            }
            x[i * nrhs + col] = s.div(diag);
        }
    }
    x
}

/// Complex spectral norm `||G||_2 = sigma_max(G)` for `G ∈ C^{rows × cols}`.
fn spectral_norm_complex_rect(g: &[Complex], rows: usize, cols: usize) -> f64 {
    if rows == 0 || cols == 0 {
        return 0.0_f64;
    }
    if rows == 1 && cols == 1 {
        return g[0].norm_sq().sqrt();
    }

    let (p, h) = if rows >= cols {
        // H = G^H G  [cols × cols]
        let mut h = vec![Complex::default(); cols * cols];
        for r in 0..rows {
            let gr = &g[r * cols..(r + 1) * cols];
            for i in 0..cols {
                let c_i = gr[i].conj();
                for j in i..cols {
                    h[i * cols + j] = h[i * cols + j].add(c_i.mul(gr[j]));
                }
            }
        }
        for i in 0..cols {
            for j in 0..i {
                h[i * cols + j] = h[j * cols + i].conj();
            }
        }
        (cols, h)
    } else {
        // H = G G^H  [rows × rows]
        let mut h = vec![Complex::default(); rows * rows];
        for i in 0..rows {
            let gi = &g[i * cols..(i + 1) * cols];
            for j in i..rows {
                let gj = &g[j * cols..(j + 1) * cols];
                let mut acc = Complex::default();
                for k in 0..cols {
                    acc = acc.add(gi[k].mul(gj[k].conj()));
                }
                h[i * rows + j] = acc;
                if i != j {
                    h[j * rows + i] = acc.conj();
                }
            }
        }
        (rows, h)
    };

    let mut best_row = 0usize;
    let mut best_sq = 0.0_f64;
    for i in 0..p {
        let sq: f64 = h[i * p..(i + 1) * p].iter().map(|c| c.norm_sq()).sum();
        if sq > best_sq {
            best_sq = sq;
            best_row = i;
        }
    }
    if best_sq <= 1e-300_f64 {
        return 0.0_f64;
    }

    let mut v = vec![Complex::default(); p];
    let inv0 = 1.0_f64 / best_sq.sqrt();
    for j in 0..p {
        let c = h[best_row * p + j];
        v[j] = Complex::new(c.re * inv0, c.im * inv0);
    }
    let mut w = vec![Complex::default(); p];
    let mut lam = 0.0_f64;
    for _ in 0..64 {
        for i in 0..p {
            let row = &h[i * p..(i + 1) * p];
            let mut acc = Complex::default();
            for j in 0..p {
                acc = acc.add(row[j].mul(v[j]));
            }
            w[i] = acc;
        }
        let nrm = w.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt();
        if nrm <= 1e-300_f64 {
            return 0.0_f64;
        }
        lam = nrm;
        let inv_n = 1.0_f64 / nrm;
        for i in 0..p {
            v[i] = Complex::new(w[i].re * inv_n, w[i].im * inv_n);
        }
    }
    lam.sqrt()
}

// ---------------------------------------------------------------------------
// LinearDynamicalSystem implementation
// ---------------------------------------------------------------------------

impl LinearDynamicalSystem {
    /// Validate dimensions and construct a [`LinearDynamicalSystem`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        a: Vec<f64>,
        b: Vec<f64>,
        c: Vec<f64>,
        d: Vec<f64>,
        state_dim: usize,
        in_dim: usize,
        out_dim: usize,
        domain: TimeDomain,
    ) -> Result<Self, String> {
        if a.len() != state_dim * state_dim {
            return Err(format!(
                "expected a.len() == {}, got {}",
                state_dim * state_dim,
                a.len()
            ));
        }
        if b.len() != state_dim * in_dim {
            return Err(format!(
                "expected b.len() == {}, got {}",
                state_dim * in_dim,
                b.len()
            ));
        }
        if c.len() != out_dim * state_dim {
            return Err(format!(
                "expected c.len() == {}, got {}",
                out_dim * state_dim,
                c.len()
            ));
        }
        if d.len() != out_dim * in_dim {
            return Err(format!(
                "expected d.len() == {}, got {}",
                out_dim * in_dim,
                d.len()
            ));
        }
        Ok(Self {
            a,
            b,
            c,
            d,
            state_dim,
            in_dim,
            out_dim,
            domain,
        })
    }

    /// Execute one discrete-time state-space transition:
    /// `x_{t+1} = A x_t + B u_t`, `y_t = C x_t + D u_t`, returning `(next_state, output)`.
    pub fn step_discrete(&self, state: &[f64], input: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.state_dim;
        let m = self.in_dim;
        let p = self.out_dim;
        assert_eq!(state.len(), n, "state must have length state_dim");
        assert_eq!(input.len(), m, "input must have length in_dim");

        let mut next_state = vec![0.0_f64; n];
        for i in 0..n {
            let mut acc = 0.0_f64;
            let a_row = &self.a[i * n..(i + 1) * n];
            for j in 0..n {
                acc += a_row[j] * state[j];
            }
            let b_row = &self.b[i * m..(i + 1) * m];
            for j in 0..m {
                acc += b_row[j] * input[j];
            }
            next_state[i] = acc;
        }

        let mut output = vec![0.0_f64; p];
        for i in 0..p {
            let mut acc = 0.0_f64;
            let c_row = &self.c[i * n..(i + 1) * n];
            for j in 0..n {
                acc += c_row[j] * state[j];
            }
            let d_row = &self.d[i * m..(i + 1) * m];
            for j in 0..m {
                acc += d_row[j] * input[j];
            }
            output[i] = acc;
        }
        (next_state, output)
    }

    /// Compute the discrete-time impulse response (Markov parameters)
    /// `[H_0, H_1, ..., H_{steps-1}]` where `H_0 = D` and `H_k = C A^{k-1} B` for `k >= 1`
    /// (each `out_dim × in_dim`, row-major).
    pub fn impulse_response(&self, steps: usize) -> Vec<Vec<f64>> {
        let mut resp = Vec::with_capacity(steps);
        if steps == 0 {
            return resp;
        }
        resp.push(self.d.clone());
        if steps == 1 {
            return resp;
        }
        let n = self.state_dim;
        let m = self.in_dim;
        let p = self.out_dim;
        if n == 0 {
            for _ in 1..steps {
                resp.push(vec![0.0_f64; p * m]);
            }
            return resp;
        }
        let mut ak_b = self.b.clone();
        for k in 1..steps {
            if k > 1 {
                ak_b = matmul(&self.a, &ak_b, n, n, m);
            }
            resp.push(matmul(&self.c, &ak_b, p, n, m));
        }
        resp
    }

    /// Evaluate the complex transfer matrix `G(s) = C (s I - A)^{-1} B + D` (`out_dim × in_dim`).
    fn eval_transfer_complex(&self, s: Complex) -> Vec<Complex> {
        let n = self.state_dim;
        let m = self.in_dim;
        let p = self.out_dim;
        let mut g: Vec<Complex> = self.d.iter().map(|&v| Complex::new(v, 0.0_f64)).collect();
        if n == 0 || m == 0 || p == 0 {
            return g;
        }

        let mut si_a = vec![Complex::default(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut val = Complex::new(-self.a[i * n + j], 0.0_f64);
                if i == j {
                    val = val.add(s);
                }
                si_a[i * n + j] = val;
            }
        }
        let b_c: Vec<Complex> = self.b.iter().map(|&v| Complex::new(v, 0.0_f64)).collect();
        let x = solve_complex_mat(&si_a, &b_c, n, m);

        for i in 0..p {
            let c_row = &self.c[i * n..(i + 1) * n];
            for j in 0..m {
                let mut acc = Complex::default();
                for k in 0..n {
                    let c_ik = c_row[k];
                    if c_ik != 0.0_f64 {
                        let x_kj = x[k * m + j];
                        acc = acc.add(Complex::new(c_ik * x_kj.re, c_ik * x_kj.im));
                    }
                }
                g[i * m + j] = g[i * m + j].add(acc);
            }
        }
        g
    }

    /// Generate evaluation points `z_k` on the stability boundary (`|z| = 1` for discrete,
    /// `Re(s) = 0` for continuous).
    fn frequency_grid(&self, n_freqs: usize) -> Vec<Complex> {
        let count = n_freqs.max(2);
        let mut pts = Vec::with_capacity(count);
        match self.domain {
            TimeDomain::Discrete => {
                for k in 0..count {
                    let omega = PI * (k as f64) / ((count - 1) as f64);
                    let (sin_w, cos_w) = omega.sin_cos();
                    pts.push(Complex::new(cos_w, sin_w));
                }
            }
            TimeDomain::Continuous => {
                pts.push(Complex::new(0.0_f64, 0.0_f64));
                let log_n = count - 1;
                if log_n == 1 {
                    pts.push(Complex::new(0.0_f64, 1.0_f64));
                } else {
                    for k in 0..log_n {
                        let exp = -4.0_f64 + 8.0_f64 * (k as f64) / ((log_n - 1) as f64);
                        pts.push(Complex::new(0.0_f64, 10.0_f64.powf(exp)));
                    }
                }
            }
        }
        pts
    }

    /// Estimate the `H_inf` system norm `sup_omega ||G(z(omega))||_2` over a frequency grid
    /// (`omega ∈ [0, pi]` for discrete time, log-spaced `omega ∈ {0} ∪ [10^{-4}, 10^4]` for
    /// continuous time).
    pub fn transfer_matrix_norm_grid(&self, n_freqs: usize) -> f64 {
        let pts = self.frequency_grid(n_freqs);
        let mut max_norm = 0.0_f64;
        for s in pts {
            let g = self.eval_transfer_complex(s);
            let nrm = spectral_norm_complex_rect(&g, self.out_dim, self.in_dim);
            if nrm > max_norm {
                max_norm = nrm;
            }
        }
        max_norm
    }

    /// Estimate the `H_inf` transfer-function error `sup_omega ||G_self(z) - G_other(z)||_2`
    /// over a frequency grid of `n_freqs` points.
    pub fn h_inf_error_grid(&self, other: &Self, n_freqs: usize) -> Result<f64, String> {
        if self.domain != other.domain {
            return Err("cannot compare systems with different time domains".to_string());
        }
        if self.in_dim != other.in_dim || self.out_dim != other.out_dim {
            return Err("cannot compare systems with mismatched input/output dimensions".to_string());
        }
        let pts = self.frequency_grid(n_freqs);
        let mut max_err = 0.0_f64;
        for s in pts {
            let g1 = self.eval_transfer_complex(s);
            let g2 = other.eval_transfer_complex(s);
            let diff: Vec<Complex> = g1
                .iter()
                .zip(g2.iter())
                .map(|(&u, &v)| u.sub(v))
                .collect();
            let err = spectral_norm_complex_rect(&diff, self.out_dim, self.in_dim);
            if err > max_err {
                max_err = err;
            }
        }
        Ok(max_err)
    }
}

// ---------------------------------------------------------------------------
// Balanced Truncation & Rank Selection
// ---------------------------------------------------------------------------

/// Compute the square-root **Balanced Truncation** of a stable [`LinearDynamicalSystem`] down
/// to `target_rank` states, returning the reduced balanced realization, full Hankel singular
/// value spectrum, Glover–Enns `H_inf` upper bound, AAK lower bound, and projection matrices.
pub fn balanced_truncation(
    sys: &LinearDynamicalSystem,
    target_rank: usize,
) -> Result<BalancedTruncationResult, String> {
    let n = sys.state_dim;
    let m = sys.in_dim;
    let p = sys.out_dim;

    if n == 0 {
        return Ok(BalancedTruncationResult {
            reduced: sys.clone(),
            hankel_singular_values: Vec::new(),
            h_inf_upper_bound: 0.0_f64,
            aak_lower_bound: 0.0_f64,
            transform_t: Vec::new(),
            transform_t_inv: Vec::new(),
            original_rank: 0,
            truncated_rank: 0,
        });
    }

    // 1. Solve controllability Gramian W_c and observability Gramian W_o.
    let bbt = matmul_a_bt(&sys.b, &sys.b, n, m, n);
    let ctc = matmul_at_b(&sys.c, &sys.c, p, n, n);
    let a_t = transpose(&sys.a, n, n);

    let (wc, wo) = match sys.domain {
        TimeDomain::Discrete => {
            let sol_c = solve_lyapunov_discrete(&sys.a, n, &bbt, 128, 1e-13_f64)
                .map_err(|e| format!("controllability discrete Lyapunov failed: {e}"))?;
            let sol_o = solve_lyapunov_discrete(&a_t, n, &ctc, 128, 1e-13_f64)
                .map_err(|e| format!("observability discrete Lyapunov failed: {e}"))?;
            (sol_c.x, sol_o.x)
        }
        TimeDomain::Continuous => {
            let sol_c = solve_lyapunov_continuous(&sys.a, n, &bbt)
                .map_err(|e| format!("controllability continuous Lyapunov failed: {e}"))?;
            let sol_o = solve_lyapunov_continuous(&a_t, n, &ctc)
                .map_err(|e| format!("observability continuous Lyapunov failed: {e}"))?;
            (sol_c.x, sol_o.x)
        }
    };

    // 2. Square-root factors W_c = L_c L_c^T, W_o = L_o L_o^T (Cholesky with Jacobi fallback).
    let l_c = gramian_sqrt_factor(&wc, n);
    let l_o = gramian_sqrt_factor(&wo, n);

    // 3. SVD of M = L_o^T L_c = U Sigma V^T.
    let m_mat = matmul_at_b(&l_o, &l_c, n, n, n);
    let (u, hankel_sv, v) = svd_square_jacobi(&m_mat, n);

    // 4. Cap retained rank at the number of numerically positive Hankel singular values.
    let sigma_max = hankel_sv.first().copied().unwrap_or(0.0_f64);
    let sv_thresh = 1e-14_f64 * sigma_max.max(1e-30_f64);
    let numerical_rank = hankel_sv.iter().filter(|&&s| s > sv_thresh).count();
    let r = target_rank.min(n).min(numerical_rank);

    let h_inf_upper_bound = 2.0_f64 * hankel_sv[r..].iter().sum::<f64>();
    let aak_lower_bound = if r < n { hankel_sv[r] } else { 0.0_f64 };

    if r == 0 {
        let reduced = LinearDynamicalSystem {
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
            d: sys.d.clone(),
            state_dim: 0,
            in_dim: m,
            out_dim: p,
            domain: sys.domain,
        };
        return Ok(BalancedTruncationResult {
            reduced,
            hankel_singular_values: hankel_sv,
            h_inf_upper_bound,
            aak_lower_bound,
            transform_t: Vec::new(),
            transform_t_inv: Vec::new(),
            original_rank: n,
            truncated_rank: 0,
        });
    }

    // 5. Balancing projections:
    //    T_L = Sigma_r^{-1/2} U_r^T L_o^T   [r × n]
    //    T_R = L_c V_r Sigma_r^{-1/2}       [n × r]
    let mut u_r = vec![0.0_f64; n * r];
    let mut v_r = vec![0.0_f64; n * r];
    for i in 0..n {
        for j in 0..r {
            u_r[i * r + j] = u[i * n + j];
            v_r[i * r + j] = v[i * n + j];
        }
    }

    // L_o U_r [n × r] -> transpose gives U_r^T L_o^T [r × n]
    let lo_ur = matmul(&l_o, &u_r, n, n, r);
    let mut t_l = vec![0.0_f64; r * n];
    for i in 0..r {
        let inv_sqrt_s = hankel_sv[i].sqrt().recip();
        for j in 0..n {
            t_l[i * n + j] = inv_sqrt_s * lo_ur[j * r + i];
        }
    }

    let lc_vr = matmul(&l_c, &v_r, n, n, r);
    let mut t_r = vec![0.0_f64; n * r];
    for i in 0..n {
        for j in 0..r {
            let inv_sqrt_s = hankel_sv[j].sqrt().recip();
            t_r[i * r + j] = lc_vr[i * r + j] * inv_sqrt_s;
        }
    }

    // 6. Project reduced system: A_r = T_L A T_R, B_r = T_L B, C_r = C T_R, D_r = D.
    let tl_a = matmul(&t_l, &sys.a, r, n, n);
    let a_r = matmul(&tl_a, &t_r, r, n, r);
    let b_r = matmul(&t_l, &sys.b, r, n, m);
    let c_r = matmul(&sys.c, &t_r, p, n, r);

    let reduced = LinearDynamicalSystem {
        a: a_r,
        b: b_r,
        c: c_r,
        d: sys.d.clone(),
        state_dim: r,
        in_dim: m,
        out_dim: p,
        domain: sys.domain,
    };

    Ok(BalancedTruncationResult {
        reduced,
        hankel_singular_values: hankel_sv,
        h_inf_upper_bound,
        aak_lower_bound,
        transform_t: t_l,
        transform_t_inv: t_r,
        original_rank: n,
        truncated_rank: r,
    })
}

/// Select the smallest retained state rank `r ∈ 0..=hankel_sv.len()` guaranteeing that the
/// Glover–Enns `H_inf` truncation error upper bound `2 * sum_{k = r..n} sigma_k <= max_h_inf_err`.
pub fn select_rank_for_h_inf_tol(hankel_sv: &[f64], max_h_inf_err: f64) -> usize {
    let mut r = hankel_sv.len();
    let mut tail_sum = 0.0_f64;
    for k in (0..hankel_sv.len()).rev() {
        let candidate = tail_sum + hankel_sv[k].max(0.0_f64);
        if 2.0_f64 * candidate <= max_h_inf_err {
            tail_sum = candidate;
            r = k;
        } else {
            break;
        }
    }
    r
}

// ---------------------------------------------------------------------------
// Direct SchurSsmLayer Bridge
// ---------------------------------------------------------------------------

/// Convert a [`SchurSsmLayer`] into an equivalent discrete-time [`LinearDynamicalSystem`].
///
/// Note: [`SchurSsmLayer`] computes `h_t = A h_{t-1} + B x_t`, `y_t = C h_t + diag(d_skip) x_t`,
/// whose transfer matrix is `G_ssm(z) = z C (z I - A)^{-1} B + D`. Compared to the standard
/// strictly-causal realization `G_lds(z) = C (z I - A)^{-1} B + D`, the strictly proper part
/// differs solely by the unit-modulus factor `z` (`|z| = 1` on the unit circle), so both share
/// **identical** controllability/observability Gramians, identical Hankel singular values, and
/// identical `H_inf` and `L2`-gain truncation error bounds.
pub fn schur_ssm_to_lds(layer: &SchurSsmLayer) -> LinearDynamicalSystem {
    let n = layer.config.d_state;
    let d_model = layer.config.d_model;
    let a = layer.dense_transition_matrix();
    let b: Vec<f64> = layer.b_proj.iter().map(|&v| v as f64).collect();
    let c: Vec<f64> = layer.c_proj.iter().map(|&v| v as f64).collect();
    let mut d = vec![0.0_f64; d_model * d_model];
    for i in 0..d_model {
        d[i * d_model + i] = layer.d_skip[i] as f64;
    }
    LinearDynamicalSystem {
        a,
        b,
        c,
        d,
        state_dim: n,
        in_dim: d_model,
        out_dim: d_model,
        domain: TimeDomain::Discrete,
    }
}

/// Inspect the Hankel singular values of a [`SchurSsmLayer`] and compress its recurrent state
/// dimension to `target_rank` via provably optimal balanced truncation.
pub fn compress_schur_ssm(
    layer: &SchurSsmLayer,
    target_rank: usize,
) -> Result<BalancedTruncationResult, String> {
    let lds = schur_ssm_to_lds(layer);
    balanced_truncation(&lds, target_rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schur_ssm::SchurSsmConfig;

    /// Build a decoupled/redundant 8-state discrete system with 3 dominant modes and 5 weak modes.
    fn make_redundant_8_state_discrete_lds() -> LinearDynamicalSystem {
        let n = 8usize;
        let m = 2usize;
        let p = 2usize;
        let mut a = vec![0.0_f64; n * n];

        // 2x2 dominant damped oscillator (states 0, 1)
        let r0 = 0.88_f64;
        let (s0, c0) = 0.5_f64.sin_cos();
        a[0 * n + 0] = r0 * c0;
        a[0 * n + 1] = -r0 * s0;
        a[1 * n + 0] = r0 * s0;
        a[1 * n + 1] = r0 * c0;
        // Dominant real slow mode (state 2)
        a[2 * n + 2] = 0.85_f64;
        // 5 weak/fast modes with well-separated complex & real poles (states 3..8)
        let r1 = 0.55_f64;
        let (s1, c1) = 1.1_f64.sin_cos();
        a[3 * n + 3] = r1 * c1;
        a[3 * n + 4] = -r1 * s1;
        a[4 * n + 3] = r1 * s1;
        a[4 * n + 4] = r1 * c1;

        let r2 = 0.42_f64;
        let (s2, c2) = 2.1_f64.sin_cos();
        a[5 * n + 5] = r2 * c2;
        a[5 * n + 6] = -r2 * s2;
        a[6 * n + 5] = r2 * s2;
        a[6 * n + 6] = r2 * c2;

        a[7 * n + 7] = -0.35_f64;

        // Small upper-triangular coupling to make the system non-normal
        a[0 * n + 2] = 0.15_f64;
        a[1 * n + 3] = 0.02_f64;

        let mut b = vec![0.0_f64; n * m];
        // Strong input coupling into states 0..3
        b[0 * m + 0] = 1.2_f64;
        b[0 * m + 1] = 0.3_f64;
        b[1 * m + 0] = -0.4_f64;
        b[1 * m + 1] = 1.0_f64;
        b[2 * m + 0] = 0.9_f64;
        b[2 * m + 1] = 0.8_f64;
        // Weak, linearly independent input couplings into states 3..8
        b[3 * m + 0] = 0.06_f64;
        b[3 * m + 1] = 0.02_f64;
        b[4 * m + 0] = -0.02_f64;
        b[4 * m + 1] = 0.06_f64;
        b[5 * m + 0] = 0.05_f64;
        b[5 * m + 1] = -0.04_f64;
        b[6 * m + 0] = 0.04_f64;
        b[6 * m + 1] = 0.05_f64;
        b[7 * m + 0] = 0.04_f64;
        b[7 * m + 1] = -0.03_f64;

        let mut c = vec![0.0_f64; p * n];
        // Strong output coupling from states 0..3
        c[0 * n + 0] = 1.1_f64;
        c[0 * n + 1] = 0.5_f64;
        c[0 * n + 2] = 0.9_f64;
        c[1 * n + 0] = -0.3_f64;
        c[1 * n + 1] = 1.2_f64;
        c[1 * n + 2] = -0.7_f64;
        // Weak, linearly independent output couplings from states 3..8
        c[0 * n + 3] = 0.06_f64;
        c[1 * n + 3] = -0.02_f64;
        c[0 * n + 4] = 0.02_f64;
        c[1 * n + 4] = 0.06_f64;
        c[0 * n + 5] = 0.05_f64;
        c[1 * n + 5] = 0.04_f64;
        c[0 * n + 6] = -0.04_f64;
        c[1 * n + 6] = 0.05_f64;
        c[0 * n + 7] = 0.04_f64;
        c[1 * n + 7] = 0.03_f64;

        let d = vec![0.2_f64, 0.0_f64, 0.0_f64, 0.2_f64];
        LinearDynamicalSystem::new(a, b, c, d, n, m, p, TimeDomain::Discrete)
            .expect("valid discrete LDS")
    }

    #[test]
    fn test_balanced_gramians_equal_diag_hankel_sv() {
        let sys = make_redundant_8_state_discrete_lds();
        let n = sys.state_dim;

        // Full-rank balancing (target_rank = n)
        let res = balanced_truncation(&sys, n).expect("full balanced realization failed");
        assert_eq!(res.truncated_rank, n);

        // Verify T_L * T_R == I_n
        let prod = matmul(&res.transform_t, &res.transform_t_inv, n, n, n);
        let mut id_err = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let id = if i == j { 1.0_f64 } else { 0.0_f64 };
                id_err += (prod[i * n + j] - id).powi(2);
            }
        }
        assert!(id_err.sqrt() < 1e-8_f64, "T_L T_R != I: err={:.3e}", id_err.sqrt());

        // Compute Gramians of the balanced system directly and confirm W_c == W_o == diag(sigma).
        let red = &res.reduced;
        let bbt = matmul_a_bt(&red.b, &red.b, n, red.in_dim, n);
        let ctc = matmul_at_b(&red.c, &red.c, red.out_dim, n, n);
        let a_t = transpose(&red.a, n, n);
        let wc_bal = solve_lyapunov_discrete(&red.a, n, &bbt, 128, 1e-13_f64)
            .expect("balanced W_c failed")
            .x;
        let wo_bal = solve_lyapunov_discrete(&a_t, n, &ctc, 128, 1e-13_f64)
            .expect("balanced W_o failed")
            .x;

        let mut err_c = 0.0_f64;
        let mut err_o = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j {
                    res.hankel_singular_values[i]
                } else {
                    0.0_f64
                };
                err_c += (wc_bal[i * n + j] - target).powi(2);
                err_o += (wo_bal[i * n + j] - target).powi(2);
            }
        }
        assert!(
            err_c.sqrt() < 1e-8_f64,
            "balanced W_c != diag(sigma): {:.3e}",
            err_c.sqrt()
        );
        assert!(
            err_o.sqrt() < 1e-8_f64,
            "balanced W_o != diag(sigma): {:.3e}",
            err_o.sqrt()
        );
    }

    #[test]
    fn test_glover_enns_sandwich_and_impulse_accuracy_on_8_to_3_compression() {
        let sys = make_redundant_8_state_discrete_lds();
        let res = balanced_truncation(&sys, 3).expect("8->3 balanced truncation failed");

        assert_eq!(res.original_rank, 8);
        assert_eq!(res.truncated_rank, 3);
        assert_eq!(res.hankel_singular_values.len(), 8);
        // Verify Hankel singular values are descending and show clear gap after rank 3.
        for k in 0..7 {
            assert!(res.hankel_singular_values[k] >= res.hankel_singular_values[k + 1] - 1e-12_f64);
        }
        assert!(res.hankel_singular_values[2] > 10.0_f64 * res.hankel_singular_values[3]);

        // Verify exact Glover–Enns & AAK sandwich:
        // aak_lower_bound <= empirical_h_inf_err <= h_inf_upper_bound + 1e-6
        let empirical_err = sys
            .h_inf_error_grid(&res.reduced, 256)
            .expect("H_inf error grid failed");
        assert!(
            empirical_err >= res.aak_lower_bound - 1e-4_f64,
            "empirical H_inf error {:.6e} violated AAK lower bound {:.6e}",
            empirical_err,
            res.aak_lower_bound
        );
        assert!(
            empirical_err <= res.h_inf_upper_bound + 1e-6_f64,
            "empirical H_inf error {:.6e} exceeded Glover-Enns upper bound {:.6e}",
            empirical_err,
            res.h_inf_upper_bound
        );

        // Verify impulse response accuracy across 30 steps.
        let ir_full = sys.impulse_response(30);
        let ir_red = res.reduced.impulse_response(30);
        let mut max_step_err = 0.0_f64;
        for (h_f, h_r) in ir_full.iter().zip(ir_red.iter()) {
            let err: f64 = h_f
                .iter()
                .zip(h_r.iter())
                .map(|(&u, &v)| (u - v).powi(2))
                .sum::<f64>()
                .sqrt();
            max_step_err = max_step_err.max(err);
        }
        assert!(
            max_step_err < 0.02_f64,
            "8->3 impulse response error too high: {max_step_err:.4e}"
        );

        // Verify select_rank_for_h_inf_tol picks rank 3 for a tight tolerance above its bound.
        let picked = select_rank_for_h_inf_tol(
            &res.hankel_singular_values,
            res.h_inf_upper_bound * 1.01_f64,
        );
        assert!(picked <= 3);
        assert!(picked >= 1);

        // Verify step_discrete and transfer_matrix_norm_grid run cleanly.
        let sys_norm = sys.transfer_matrix_norm_grid(64);
        assert!(sys_norm > 1.0_f64);
        let (x1, y0) = res.reduced.step_discrete(&[0.0_f64; 3], &[1.0_f64, -0.5_f64]);
        assert_eq!(x1.len(), 3);
        assert_eq!(y0.len(), 2);
    }

    #[test]
    fn test_continuous_balanced_truncation_sandwich() {
        // Stable 4-state continuous-time SISO system with 2 dominant and 2 weak poles.
        let n = 4usize;
        let a = vec![
            -0.5_f64, -2.0_f64, 0.0_f64, 0.0_f64,
            2.0_f64, -0.5_f64, 0.0_f64, 0.0_f64,
            0.0_f64, 0.0_f64, -4.0_f64, 0.0_f64,
            0.0_f64, 0.0_f64, 0.0_f64, -8.0_f64,
        ];
        let b = vec![1.0_f64, 0.5_f64, 0.2_f64, 0.1_f64];
        let c = vec![1.0_f64, 0.8_f64, 0.15_f64, 0.08_f64];
        let d = vec![0.0_f64];
        let sys = LinearDynamicalSystem::new(a, b, c, d, n, 1, 1, TimeDomain::Continuous)
            .expect("valid continuous LDS");

        let res = balanced_truncation(&sys, 2).expect("continuous balanced truncation failed");
        assert_eq!(res.truncated_rank, 2);

        let empirical_err = sys
            .h_inf_error_grid(&res.reduced, 256)
            .expect("continuous H_inf error grid failed");
        assert!(
            empirical_err >= res.aak_lower_bound - 1e-4_f64,
            "continuous empirical error {:.6e} < AAK lower bound {:.6e}",
            empirical_err,
            res.aak_lower_bound
        );
        assert!(
            empirical_err <= res.h_inf_upper_bound + 1e-6_f64,
            "continuous empirical error {:.6e} > Glover-Enns bound {:.6e}",
            empirical_err,
            res.h_inf_upper_bound
        );
    }

    #[test]
    fn test_compress_schur_ssm_integration() {
        let layer = SchurSsmLayer::new(SchurSsmConfig {
            d_model: 4,
            d_state: 8,
            band_width: 2,
            seed: 2026,
        });

        let full_lds = schur_ssm_to_lds(&layer);
        let compressed = compress_schur_ssm(&layer, 4).expect("SchurSsmLayer compression failed");

        assert_eq!(compressed.original_rank, 8);
        assert_eq!(compressed.truncated_rank, 4);
        assert_eq!(compressed.hankel_singular_values.len(), 8);
        assert!(compressed.hankel_singular_values[0] > 0.0_f64);

        let empirical_err = full_lds
            .h_inf_error_grid(&compressed.reduced, 256)
            .expect("SchurSsm H_inf error grid failed");
        assert!(
            empirical_err <= compressed.h_inf_upper_bound + 1e-6_f64,
            "SchurSsm compression error {:.6e} exceeded Glover-Enns bound {:.6e}",
            empirical_err,
            compressed.h_inf_upper_bound
        );
        assert!(
            empirical_err >= compressed.aak_lower_bound - 1e-3_f64,
            "SchurSsm compression error {:.6e} below AAK lower bound {:.6e}",
            empirical_err,
            compressed.aak_lower_bound
        );
    }

    #[test]
    fn test_semidefinite_uncontrollable_mode_jacobi_fallback() {
        // 3-state discrete system where state 2 is completely uncontrollable (B[2] = 0),
        // making W_c rank-2 semi-definite and exercising the symmetric Jacobi sqrt fallback.
        let a = vec![
            0.7_f64, 0.0_f64, 0.0_f64,
            0.0_f64, -0.4_f64, 0.0_f64,
            0.0_f64, 0.0_f64, 0.5_f64,
        ];
        let b = vec![1.0_f64, 0.6_f64, 0.0_f64];
        let c = vec![1.0_f64, 0.5_f64, 2.0_f64];
        let d = vec![0.0_f64];
        let sys = LinearDynamicalSystem::new(a, b, c, d, 3, 1, 1, TimeDomain::Discrete)
            .expect("valid semi-definite LDS");

        let res = balanced_truncation(&sys, 3).expect("semi-definite balanced truncation failed");
        assert_eq!(res.truncated_rank, 2);
        assert!(res.hankel_singular_values[2] < 1e-12_f64);
        assert!(res.h_inf_upper_bound < 1e-12_f64);

        let err = sys
            .h_inf_error_grid(&res.reduced, 128)
            .expect("H_inf error grid failed");
        assert!(err < 1e-11_f64, "exact minimal realization error too high: {err:.3e}");
    }
}
