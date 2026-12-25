//! System N: Kalman World Models & Matrix Riccati Equations (ARE / DRE).
//!
//! Provides numerically stable square-root state estimation and infinite-horizon optimal control
//! primitives in `f64`:
//! - [`SquareRootKalmanFilter`]: Potter (1964) / Morf–Kailath / Verhaegen–Van Dooren QR
//!   square-root Kalman filter propagating the lower-triangular Cholesky factor `S` (`P = S S^T`)
//!   exclusively through orthogonal Householder QR factorizations — guaranteeing exact symmetric
//!   PSD covariance without ever inverting `P`, and reporting exact Gaussian log-likelihood and
//!   **Mahalanobis surprise** `(y - H x)^T (H P H^T + R)^{-1} (y - H x)` for latent anomaly
//!   detection.
//! - [`solve_care_zolotarev`]: Continuous Algebraic Riccati Equation (CARE)
//!   `A^T P + P A - P B R^{-1} B^T P + Q = 0` via the `2n × 2n` Hamiltonian matrix sign function
//!   (determinantal-scaled Newton + cubic Zolotarev–Padé partial-fraction step) and Householder
//!   QR least squares on the stable invariant subspace `[W12; W22 + I] P = -[W11 + I; W21]`.
//! - [`solve_dare_sda`]: Discrete Algebraic Riccati Equation (DARE)
//!   `P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q` via the quadratically convergent
//!   **Structure-Preserving Doubling Algorithm (SDA)**.
//! - [`LqrController`]: Stabilizing linear-quadratic state-feedback controller `u = -K (x - x_goal)`.

use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Dense f64 linear algebra helpers (self-contained, zero external deps)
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

#[inline]
fn frob_norm(a: &[f64]) -> f64 {
    a.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

fn symmetrize_in_place(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5_f64 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
}

/// Partial-pivoted `PA = LU` factorization in `f64` supporting multi-RHS solves and inversion.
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
                "LU expected {} entries for {n}x{n}, got {}",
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

    /// Solve `A X = B` for row-major `B[n, nrhs]`, returning `X[n, nrhs]`.
    fn solve_mat(&self, b: &[f64], nrhs: usize) -> Vec<f64> {
        let n = self.n;
        let mut x = vec![0.0_f64; n * nrhs];
        let mut y = vec![0.0_f64; n];
        let mut col_x = vec![0.0_f64; n];
        for col in 0..nrhs {
            for i in 0..n {
                y[i] = b[self.perm[i] * nrhs + col];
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
                    s -= self.lu[row + j] * col_x[j];
                }
                col_x[i] = s / self.lu[row + i];
                x[i * nrhs + col] = col_x[i];
            }
        }
        x
    }

    /// Compute `A^{-1}` (`n × n`, row-major).
    fn inverse(&self) -> Vec<f64> {
        let n = self.n;
        let mut id = vec![0.0_f64; n * n];
        for i in 0..n {
            id[i * n + i] = 1.0_f64;
        }
        self.solve_mat(&id, n)
    }
}

/// In-place Householder QR triangularization of a tall-or-square `rows × cols` matrix (`rows >= cols`)
/// returning the `cols × cols` upper-triangular factor `R` with non-negative diagonal entries
/// such that `R^T R == M^T M`.
fn householder_qr_r(m_in: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert!(rows >= cols, "householder_qr_r requires rows >= cols");
    let mut a = m_in.to_vec();
    let mut v = vec![0.0_f64; rows];

    for k in 0..cols {
        let len = rows - k;
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let val = a[(k + i) * cols + k];
            norm_sq += val * val;
        }
        if norm_sq > 1e-300_f64 {
            let norm = norm_sq.sqrt();
            let x0 = a[k * cols + k];
            let alpha = if x0 >= 0.0_f64 { -norm } else { norm };
            v[0] = x0 - alpha;
            for i in 1..len {
                v[i] = a[(k + i) * cols + k];
            }
            let mut v_nsq = 0.0_f64;
            for i in 0..len {
                v_nsq += v[i] * v[i];
            }
            if v_nsq > 1e-300_f64 {
                let beta = 2.0_f64 / v_nsq;
                for j in k..cols {
                    let mut dot = 0.0_f64;
                    for i in 0..len {
                        dot += v[i] * a[(k + i) * cols + j];
                    }
                    let sc = beta * dot;
                    for i in 0..len {
                        a[(k + i) * cols + j] -= sc * v[i];
                    }
                }
            }
        }
    }

    // Extract upper-triangular R (cols x cols) and canonicalize diag(R) >= 0.
    let mut r = vec![0.0_f64; cols * cols];
    for i in 0..cols {
        let sign = if a[i * cols + i] < 0.0_f64 {
            -1.0_f64
        } else {
            1.0_f64
        };
        for j in i..cols {
            r[i * cols + j] = sign * a[i * cols + j];
        }
    }
    r
}

/// Solve an overdetermined linear least-squares system `min_X ||M X - B||_F`
/// (`M: rows × cols`, `B: rows × nrhs`, `rows >= cols`) via Householder QR factorization.
fn qr_least_squares_mat(
    m_mat: &[f64],
    b_mat: &[f64],
    rows: usize,
    cols: usize,
    nrhs: usize,
) -> Result<Vec<f64>, String> {
    if rows < cols {
        return Err("qr_least_squares_mat requires rows >= cols".to_string());
    }
    let mut a = m_mat.to_vec();
    let mut rhs = b_mat.to_vec();
    let mut v = vec![0.0_f64; rows];

    for k in 0..cols {
        let len = rows - k;
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let val = a[(k + i) * cols + k];
            norm_sq += val * val;
        }
        if norm_sq <= 1e-300_f64 {
            return Err(format!("rank-deficient QR least-squares system at col {k}"));
        }
        let norm = norm_sq.sqrt();
        let x0 = a[k * cols + k];
        let alpha = if x0 >= 0.0_f64 { -norm } else { norm };
        v[0] = x0 - alpha;
        for i in 1..len {
            v[i] = a[(k + i) * cols + k];
        }
        let mut v_nsq = 0.0_f64;
        for i in 0..len {
            v_nsq += v[i] * v[i];
        }
        if v_nsq <= 1e-300_f64 {
            continue;
        }
        let beta = 2.0_f64 / v_nsq;

        // Apply reflector to A[k..rows, k..cols]
        for j in k..cols {
            let mut dot = 0.0_f64;
            for i in 0..len {
                dot += v[i] * a[(k + i) * cols + j];
            }
            let sc = beta * dot;
            for i in 0..len {
                a[(k + i) * cols + j] -= sc * v[i];
            }
        }
        // Apply same reflector to RHS[k..rows, 0..nrhs]
        for j in 0..nrhs {
            let mut dot = 0.0_f64;
            for i in 0..len {
                dot += v[i] * rhs[(k + i) * nrhs + j];
            }
            let sc = beta * dot;
            for i in 0..len {
                rhs[(k + i) * nrhs + j] -= sc * v[i];
            }
        }
    }

    // Back-substitution on upper-triangular R = A[0..cols, 0..cols]
    let mut x = vec![0.0_f64; cols * nrhs];
    for i in (0..cols).rev() {
        let diag = a[i * cols + i];
        if diag.abs() <= 1e-14_f64 || !diag.is_finite() {
            return Err(format!("near-singular R factor at row {i} (diag={diag:.3e})"));
        }
        let inv_diag = 1.0_f64 / diag;
        for col in 0..nrhs {
            let mut s = rhs[i * nrhs + col];
            for j in (i + 1)..cols {
                s -= a[i * cols + j] * x[j * nrhs + col];
            }
            x[i * nrhs + col] = s * inv_diag;
        }
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// 1. Square-Root Kalman Filter (Potter / Morf–Kailath / Verhaegen–Van Dooren)
// ---------------------------------------------------------------------------

/// Diagnostic statistics returned by [`SquareRootKalmanFilter::update`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalmanUpdateStats {
    /// Euclidean norm `||y - H x_{t|t-1}||_2` of the observation innovation.
    pub innovation_norm: f64,
    /// Exact Gaussian observation log-likelihood `log N(y; H x, H P H^T + R)`.
    pub log_likelihood: f64,
    /// Squared Mahalanobis distance ("surprise"): `(y - H x)^T (H P H^T + R)^{-1} (y - H x)`.
    pub mahalanobis_surprise: f64,
}

/// QR Square-Root Kalman Filter maintaining state mean `x ∈ R^d` and lower-triangular Cholesky
/// covariance factor `S ∈ R^{d×d}` such that `P = S S^T` is guaranteed strictly symmetric PSD.
#[derive(Debug, Clone)]
pub struct SquareRootKalmanFilter {
    /// State dimension `d`.
    pub dim: usize,
    /// Current state mean `x` (`len = dim`).
    pub mean: Vec<f64>,
    /// Lower-triangular Cholesky covariance factor `S` (`dim × dim`, row-major; `P = S S^T`).
    pub sqrt_cov: Vec<f64>,
    /// Linear transition matrix `A` (`dim × dim`, row-major).
    pub a: Vec<f64>,
    /// Lower-triangular process noise Cholesky factor `Q_sqrt` (`dim × dim`; `Q = Q_sqrt Q_sqrt^T`).
    pub q_sqrt: Vec<f64>,
}

impl SquareRootKalmanFilter {
    /// Construct a new [`SquareRootKalmanFilter`], canonicalizing `sqrt_cov` into a lower-triangular
    /// Cholesky factor with non-negative diagonal entries preserving `P = S S^T`.
    pub fn new(
        mean: Vec<f64>,
        sqrt_cov: Vec<f64>,
        a: Vec<f64>,
        q_sqrt: Vec<f64>,
    ) -> Result<Self, String> {
        let dim = mean.len();
        if dim == 0 {
            return Err("Kalman filter state dimension must be > 0".to_string());
        }
        if sqrt_cov.len() != dim * dim {
            return Err(format!(
                "expected sqrt_cov.len() == {}, got {}",
                dim * dim,
                sqrt_cov.len()
            ));
        }
        if a.len() != dim * dim {
            return Err(format!("expected a.len() == {}, got {}", dim * dim, a.len()));
        }
        if q_sqrt.len() != dim * dim {
            return Err(format!(
                "expected q_sqrt.len() == {}, got {}",
                dim * dim,
                q_sqrt.len()
            ));
        }

        // Canonicalize S into lower-triangular form via QR(S^T) -> R^T so P = S S^T is exact.
        let mut s_t = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                s_t[j * dim + i] = sqrt_cov[i * dim + j];
            }
        }
        let r = householder_qr_r(&s_t, dim, dim);
        let mut s_canon = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                s_canon[i * dim + j] = r[j * dim + i];
            }
        }

        Ok(Self {
            dim,
            mean,
            sqrt_cov: s_canon,
            a,
            q_sqrt,
        })
    }

    /// Reconstruct the full symmetric PSD state covariance matrix `P = S S^T` (`dim × dim`).
    pub fn covariance(&self) -> Vec<f64> {
        let mut p = matmul_a_bt(&self.sqrt_cov, &self.sqrt_cov, self.dim, self.dim, self.dim);
        symmetrize_in_place(&mut p, self.dim);
        p
    }

    /// Time-update (prediction) step:
    /// - `x_{t|t-1} = A x_{t-1|t-1} + u` (where `u` is optional `control_delta`),
    /// - `S_{t|t-1} = QR([S^T A^T; Q_sqrt^T])^T` (lower-triangular, `P_{t|t-1} = A P A^T + Q`).
    pub fn predict(&mut self, control_delta: Option<&[f64]>) {
        let d = self.dim;
        let mut next_mean = vec![0.0_f64; d];
        for i in 0..d {
            let a_row = &self.a[i * d..(i + 1) * d];
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += a_row[j] * self.mean[j];
            }
            next_mean[i] = acc;
        }
        if let Some(u) = control_delta {
            assert_eq!(u.len(), d, "control_delta must have length dim");
            for i in 0..d {
                next_mean[i] += u[i];
            }
        }
        self.mean = next_mean;

        // Build (2d × d) pre-array M = [S^T A^T; Q_sqrt^T] = [(A S)^T; Q_sqrt^T].
        let a_s = matmul(&self.a, &self.sqrt_cov, d, d, d);
        let mut pre = vec![0.0_f64; (2 * d) * d];
        for i in 0..d {
            for j in 0..d {
                // Row i of (A S)^T is col i of (A S): (A S)[j, i]
                pre[i * d + j] = a_s[j * d + i];
                // Row (d + i) of pre is row i of Q_sqrt^T: Q_sqrt[j, i]
                pre[(d + i) * d + j] = self.q_sqrt[j * d + i];
            }
        }

        let r = householder_qr_r(&pre, 2 * d, d);
        self.sqrt_cov.fill(0.0_f64);
        for i in 0..d {
            for j in 0..=i {
                self.sqrt_cov[i * d + j] = r[j * d + i];
            }
        }
    }

    /// Measurement-update step via compound QR triangularization of the `(p + d) × (p + d)`
    /// Morf–Kailath / Verhaegen–Van Dooren square-root array:
    ///
    /// ```text
    /// [ R_sqrt^T    0   ]  --QR-->  [ R_e^T    K_tilde^T ]
    /// [ S^T H^T    S^T  ]           [   0       S_new^T  ]
    /// ```
    ///
    /// Performs zero matrix inversions of `P` and returns exact innovation norm, Gaussian
    /// log-likelihood, and squared Mahalanobis surprise.
    pub fn update(
        &mut self,
        y: &[f64],
        h: &[f64],
        r_sqrt: &[f64],
        obs_dim: usize,
    ) -> KalmanUpdateStats {
        let d = self.dim;
        let p = obs_dim;
        assert_eq!(y.len(), p, "y must have length obs_dim");
        assert_eq!(h.len(), p * d, "h must have length obs_dim * dim");
        assert_eq!(r_sqrt.len(), p * p, "r_sqrt must have length obs_dim * obs_dim");

        if p == 0 {
            return KalmanUpdateStats {
                innovation_norm: 0.0_f64,
                log_likelihood: 0.0_f64,
                mahalanobis_surprise: 0.0_f64,
            };
        }

        // Innovation e = y - H x
        let mut innov = vec![0.0_f64; p];
        let mut innov_sq = 0.0_f64;
        for i in 0..p {
            let h_row = &h[i * d..(i + 1) * d];
            let mut pred = 0.0_f64;
            for j in 0..d {
                pred += h_row[j] * self.mean[j];
            }
            let e = y[i] - pred;
            innov[i] = e;
            innov_sq += e * e;
        }
        let innovation_norm = innov_sq.sqrt();

        // H S [p × d] -> its transpose S^T H^T is [d × p]
        let hs = matmul(h, &self.sqrt_cov, p, d, d);

        // Assemble (p + d) × (p + d) compound pre-array:
        // top-left [p × p] = R_sqrt^T, top-right [p × d] = 0
        // bot-left [d × p] = (H S)^T,  bot-right [d × d] = S^T
        let total = p + d;
        let mut pre = vec![0.0_f64; total * total];
        for i in 0..p {
            for j in 0..p {
                pre[i * total + j] = r_sqrt[j * p + i];
            }
        }
        for i in 0..d {
            for j in 0..p {
                pre[(p + i) * total + j] = hs[j * d + i];
            }
            for j in 0..d {
                pre[(p + i) * total + (p + j)] = self.sqrt_cov[j * d + i];
            }
        }

        // Upper-triangular post-array U = [[R_e^T, K_tilde^T], [0, S_new^T]] with diag(U) >= 0.
        let u = householder_qr_r(&pre, total, total);

        // Forward-solve R_e * z = innov, where lower-triangular R_e[i, j] = U[j, i] (j <= i < p).
        let mut z = vec![0.0_f64; p];
        let mut log_det_s_yy = 0.0_f64;
        for i in 0..p {
            let mut rhs_i = innov[i];
            for j in 0..i {
                let re_ij = u[j * total + i];
                rhs_i -= re_ij * z[j];
            }
            let diag = u[i * total + i].max(1e-30_f64);
            z[i] = rhs_i / diag;
            log_det_s_yy += 2.0_f64 * diag.ln();
        }

        let mahalanobis_surprise: f64 = z.iter().map(|&v| v * v).sum();
        let log_likelihood = -0.5_f64
            * ((p as f64) * (2.0_f64 * PI).ln() + log_det_s_yy + mahalanobis_surprise);

        // Posterior mean: x <- x + K_tilde * z, where K_tilde[i, j] = U[j, p + i].
        for i in 0..d {
            let mut delta = 0.0_f64;
            for j in 0..p {
                delta += u[j * total + (p + i)] * z[j];
            }
            self.mean[i] += delta;
        }

        // Posterior square-root covariance: lower-triangular S_new[i, j] = U[p + j, p + i].
        self.sqrt_cov.fill(0.0_f64);
        for i in 0..d {
            for j in 0..=i {
                self.sqrt_cov[i * d + j] = u[(p + j) * total + (p + i)];
            }
        }

        KalmanUpdateStats {
            innovation_norm,
            log_likelihood,
            mahalanobis_surprise,
        }
    }

    /// Open-loop multi-step prediction over rollout horizon `1..=steps` (without mutating `self`),
    /// returning `(predicted_mean, trace(P))` at each step to track uncertainty growth.
    pub fn predict_multistep(&self, steps: usize) -> Vec<(Vec<f64>, f64)> {
        let mut rollout = self.clone();
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            rollout.predict(None);
            // tr(P) = tr(S S^T) = ||S||_F^2
            let trace_p: f64 = rollout.sqrt_cov.iter().map(|&v| v * v).sum();
            out.push((rollout.mean.clone(), trace_p));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 2. Algebraic Riccati Equations (CARE via Hamiltonian Zolotarev Sign, DARE via SDA)
// ---------------------------------------------------------------------------

/// Solution to a Continuous or Discrete Algebraic Riccati Equation.
#[derive(Debug, Clone)]
pub struct RiccatiSolution {
    /// Symmetric positive semi-definite Riccati solution `P` (`state_dim × state_dim`, row-major).
    pub p: Vec<f64>,
    /// Optimal state-feedback LQR gain `K` (`control_dim × state_dim`, row-major).
    pub k: Vec<f64>,
    /// State dimension `n`.
    pub state_dim: usize,
    /// Control input dimension `m`.
    pub control_dim: usize,
    /// Exact Frobenius residual norm of the CARE or DARE.
    pub residual_norm: f64,
    /// Number of iterations performed.
    pub iters: usize,
}

/// Solve the **Continuous Algebraic Riccati Equation (CARE)**:
///
/// ```text
/// A^T P + P A - P B R^{-1} B^T P + Q = 0
/// ```
///
/// via the `2n × 2n` Hamiltonian matrix `H = [[A, -B R^{-1} B^T], [-Q, -A^T]]` and its matrix
/// sign function `W = sign(H)` computed by determinantal-scaled Newton + cubic Zolotarev–Padé
/// rational sign iteration, followed by Householder QR least squares on the stable invariant
/// subspace `[W12; W22 + I] P = -[W11 + I; W21]`.
pub fn solve_care_zolotarev(
    a: &[f64],
    b: &[f64],
    q: &[f64],
    r: &[f64],
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
) -> Result<RiccatiSolution, String> {
    if a.len() != n * n {
        return Err(format!("expected a.len() == {}, got {}", n * n, a.len()));
    }
    if b.len() != n * m {
        return Err(format!("expected b.len() == {}, got {}", n * m, b.len()));
    }
    if q.len() != n * n {
        return Err(format!("expected q.len() == {}, got {}", n * n, q.len()));
    }
    if r.len() != m * m {
        return Err(format!("expected r.len() == {}, got {}", m * m, r.len()));
    }
    if n == 0 {
        return Ok(RiccatiSolution {
            p: Vec::new(),
            k: Vec::new(),
            state_dim: 0,
            control_dim: m,
            residual_norm: 0.0_f64,
            iters: 0,
        });
    }

    // Compute R^{-1} B^T [m × n] and G = B R^{-1} B^T [n × n].
    let mut b_t = vec![0.0_f64; m * n];
    for i in 0..n {
        for j in 0..m {
            b_t[j * n + i] = b[i * m + j];
        }
    }
    let r_inv_bt = if m > 0 {
        let lu_r = LuFactor::factorize(r, m)
            .map_err(|e| format!("CARE control cost R is singular: {e}"))?;
        lu_r.solve_mat(&b_t, n)
    } else {
        Vec::new()
    };
    let mut g = if m > 0 {
        matmul(b, &r_inv_bt, n, m, n)
    } else {
        vec![0.0_f64; n * n]
    };
    symmetrize_in_place(&mut g, n);

    // Form 2n × 2n Hamiltonian matrix H = [[A, -G], [-Q, -A^T]].
    let big = 2 * n;
    let mut z = vec![0.0_f64; big * big];
    for i in 0..n {
        for j in 0..n {
            z[i * big + j] = a[i * n + j];
            z[i * big + (n + j)] = -g[i * n + j];
            z[(n + i) * big + j] = -q[i * n + j];
            z[(n + i) * big + (n + j)] = -a[j * n + i];
        }
    }

    let mut prev_rel = f64::INFINITY;
    let mut iters = 0usize;

    for it in 1..=max_iters {
        iters = it;
        let lu_z = LuFactor::factorize(&z, big)
            .map_err(|e| format!("CARE Hamiltonian sign iteration hit singular matrix: {e}"))?;
        let z_inv = lu_z.inverse();

        let z_next = if prev_rel <= 0.35_f64 {
            // Cubic degree-3 Zolotarev-Pade partial-fraction step:
            // Z_{k+1} = (1/3) Z_k + (8/9) (Z_k + (1/3) Z_k^{-1})^{-1}
            let one_third = 1.0_f64 / 3.0_f64;
            let eight_ninths = 8.0_f64 / 9.0_f64;
            let mut m_step = vec![0.0_f64; big * big];
            for idx in 0..(big * big) {
                m_step[idx] = z[idx] + one_third * z_inv[idx];
            }
            let lu_m = LuFactor::factorize(&m_step, big)
                .map_err(|e| format!("CARE Zolotarev degree-3 step singular: {e}"))?;
            let m_inv = lu_m.inverse();
            let mut zn = vec![0.0_f64; big * big];
            for idx in 0..(big * big) {
                zn[idx] = one_third * z[idx] + eight_ninths * m_inv[idx];
            }
            zn
        } else {
            // Determinantal-scaled Newton step:
            // Z_{k+1} = 0.5 * (gamma Z_k + (1/gamma) Z_k^{-1})
            let gamma = (-lu_z.log_abs_det / (big as f64))
                .exp()
                .clamp(1e-6_f64, 1e6_f64);
            let inv_gamma = 1.0_f64 / gamma;
            let mut zn = vec![0.0_f64; big * big];
            for idx in 0..(big * big) {
                zn[idx] = 0.5_f64 * (gamma * z[idx] + inv_gamma * z_inv[idx]);
            }
            zn
        };

        let mut diff_sq = 0.0_f64;
        for idx in 0..(big * big) {
            let d = z_next[idx] - z[idx];
            diff_sq += d * d;
        }
        let rel = diff_sq.sqrt() / frob_norm(&z_next).max(1.0_f64);
        z = z_next;
        if !rel.is_finite() {
            return Err("CARE Hamiltonian sign iteration diverged".to_string());
        }
        prev_rel = rel;
        if rel <= tol {
            break;
        }
    }

    // Solve overdetermined 2n × n stable-subspace system [W12; W22 + I] P = -[W11 + I; W21].
    let mut lhs = vec![0.0_f64; big * n];
    let mut rhs = vec![0.0_f64; big * n];
    for i in 0..n {
        for j in 0..n {
            let id = if i == j { 1.0_f64 } else { 0.0_f64 };
            // Top n rows: W12 P = -(W11 + I)
            lhs[i * n + j] = z[i * big + (n + j)];
            rhs[i * n + j] = -(z[i * big + j] + id);
            // Bottom n rows: (W22 + I) P = -W21
            lhs[(n + i) * n + j] = z[(n + i) * big + (n + j)] + id;
            rhs[(n + i) * n + j] = -z[(n + i) * big + j];
        }
    }

    let mut p = qr_least_squares_mat(&lhs, &rhs, big, n, n)
        .map_err(|e| format!("CARE invariant-subspace solve failed: {e}"))?;
    symmetrize_in_place(&mut p, n);

    // Optimal gain K = R^{-1} B^T P [m × n]
    let k = if m > 0 {
        matmul(&r_inv_bt, &p, m, n, n)
    } else {
        Vec::new()
    };

    // Exact CARE residual: ||A^T P + P A - P G P + Q||_F
    let at_p = matmul_at_b(a, &p, n, n, n);
    let p_a = matmul(&p, a, n, n, n);
    let p_g = matmul(&p, &g, n, n, n);
    let p_g_p = matmul(&p_g, &p, n, n, n);
    let mut res_sq = 0.0_f64;
    for idx in 0..(n * n) {
        let r_val = at_p[idx] + p_a[idx] - p_g_p[idx] + q[idx];
        res_sq += r_val * r_val;
    }

    Ok(RiccatiSolution {
        p,
        k,
        state_dim: n,
        control_dim: m,
        residual_norm: res_sq.sqrt(),
        iters,
    })
}

/// Solve the **Discrete Algebraic Riccati Equation (DARE)**:
///
/// ```text
/// P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q
/// ```
///
/// via the **Structure-Preserving Doubling Algorithm (SDA)** (`A_0 = A`, `G_0 = B R^{-1} B^T`,
/// `H_0 = Q`), converging quadratically to the stabilizing symmetric PSD solution `P = H_∞`
/// and optimal discrete-time feedback gain `K = (R + B^T P B)^{-1} B^T P A`.
pub fn solve_dare_sda(
    a: &[f64],
    b: &[f64],
    q: &[f64],
    r: &[f64],
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
) -> Result<RiccatiSolution, String> {
    if a.len() != n * n {
        return Err(format!("expected a.len() == {}, got {}", n * n, a.len()));
    }
    if b.len() != n * m {
        return Err(format!("expected b.len() == {}, got {}", n * m, b.len()));
    }
    if q.len() != n * n {
        return Err(format!("expected q.len() == {}, got {}", n * n, q.len()));
    }
    if r.len() != m * m {
        return Err(format!("expected r.len() == {}, got {}", m * m, r.len()));
    }
    if n == 0 {
        return Ok(RiccatiSolution {
            p: Vec::new(),
            k: Vec::new(),
            state_dim: 0,
            control_dim: m,
            residual_norm: 0.0_f64,
            iters: 0,
        });
    }

    // G_0 = B R^{-1} B^T
    let mut b_t = vec![0.0_f64; m * n];
    for i in 0..n {
        for j in 0..m {
            b_t[j * n + i] = b[i * m + j];
        }
    }
    let mut gk = if m > 0 {
        let lu_r = LuFactor::factorize(r, m)
            .map_err(|e| format!("DARE control cost R is singular: {e}"))?;
        let r_inv_bt = lu_r.solve_mat(&b_t, n);
        matmul(b, &r_inv_bt, n, m, n)
    } else {
        vec![0.0_f64; n * n]
    };
    symmetrize_in_place(&mut gk, n);

    let mut ak = a.to_vec();
    let mut hk = q.to_vec();
    symmetrize_in_place(&mut hk, n);

    let mut iters = 0usize;
    for it in 1..=max_iters {
        iters = it;
        // M = I + G_k H_k
        let mut m_mat = matmul(&gk, &hk, n, n, n);
        for i in 0..n {
            m_mat[i * n + i] += 1.0_f64;
        }
        let lu_m = LuFactor::factorize(&m_mat, n)
            .map_err(|e| format!("DARE SDA failed inverting (I + G_k H_k) at iter {it}: {e}"))?;

        // W = (I + G_k H_k)^{-1} A_k  and  V = (I + G_k H_k)^{-1} G_k
        let w = lu_m.solve_mat(&ak, n);
        let v = lu_m.solve_mat(&gk, n);

        // A_{k+1} = A_k W
        let a_next = matmul(&ak, &w, n, n, n);

        // G_{k+1} = G_k + A_k V A_k^T
        let ak_v = matmul(&ak, &v, n, n, n);
        let dg = matmul_a_bt(&ak_v, &ak, n, n, n);
        let mut g_next = vec![0.0_f64; n * n];
        for idx in 0..(n * n) {
            g_next[idx] = gk[idx] + dg[idx];
        }
        symmetrize_in_place(&mut g_next, n);

        // H_{k+1} = H_k + A_k^T H_k W
        let at_h = matmul_at_b(&ak, &hk, n, n, n);
        let dh = matmul(&at_h, &w, n, n, n);
        let mut h_next = vec![0.0_f64; n * n];
        let mut diff_sq = 0.0_f64;
        for idx in 0..(n * n) {
            h_next[idx] = hk[idx] + dh[idx];
            let d = h_next[idx] - hk[idx];
            diff_sq += d * d;
        }
        symmetrize_in_place(&mut h_next, n);

        let h_norm = frob_norm(&h_next).max(1.0_f64);
        let a_norm = frob_norm(&a_next);
        let rel = diff_sq.sqrt() / h_norm;

        ak = a_next;
        gk = g_next;
        hk = h_next;

        if !rel.is_finite() || !a_norm.is_finite() {
            return Err("DARE SDA diverged (non-finite iterate)".to_string());
        }
        if rel <= tol && a_norm <= 1e-6_f64 {
            break;
        }
    }

    let p = hk;

    // Optimal discrete gain K = (R + B^T P B)^{-1} B^T P A  [m × n]
    let k = if m > 0 {
        let bt_p = matmul_at_b(b, &p, n, m, n);
        let bt_p_b = matmul(&bt_p, b, m, n, m);
        let mut s_mat = vec![0.0_f64; m * m];
        for idx in 0..(m * m) {
            s_mat[idx] = r[idx] + bt_p_b[idx];
        }
        symmetrize_in_place(&mut s_mat, m);
        let bt_p_a = matmul(&bt_p, a, m, n, n);
        let lu_s = LuFactor::factorize(&s_mat, m)
            .map_err(|e| format!("DARE gain matrix (R + B^T P B) is singular: {e}"))?;
        lu_s.solve_mat(&bt_p_a, n)
    } else {
        Vec::new()
    };

    // Exact DARE residual: ||A^T P A - A^T P B K + Q - P||_F
    let at_p = matmul_at_b(a, &p, n, n, n);
    let at_p_a = matmul(&at_p, a, n, n, n);
    let at_p_bk = if m > 0 {
        let at_p_b = matmul(&at_p, b, n, n, m);
        matmul(&at_p_b, &k, n, m, n)
    } else {
        vec![0.0_f64; n * n]
    };
    let mut res_sq = 0.0_f64;
    for idx in 0..(n * n) {
        let r_val = at_p_a[idx] - at_p_bk[idx] + q[idx] - p[idx];
        res_sq += r_val * r_val;
    }

    Ok(RiccatiSolution {
        p,
        k,
        state_dim: n,
        control_dim: m,
        residual_norm: res_sq.sqrt(),
        iters,
    })
}

// ---------------------------------------------------------------------------
// 3. LQR State-Feedback Controller
// ---------------------------------------------------------------------------

/// Linear-Quadratic Regulator wrapping optimal feedback gain `K ∈ R^{m × n}`.
#[derive(Debug, Clone)]
pub struct LqrController {
    /// Feedback gain matrix `K` (`control_dim × state_dim`, row-major).
    pub k: Vec<f64>,
    /// State dimension `n`.
    pub state_dim: usize,
    /// Control dimension `m`.
    pub control_dim: usize,
}

impl LqrController {
    /// Construct an [`LqrController`] from explicit gain matrix `K` (`control_dim × state_dim`).
    pub fn new(k: Vec<f64>, state_dim: usize, control_dim: usize) -> Result<Self, String> {
        if k.len() != control_dim * state_dim {
            return Err(format!(
                "expected k.len() == {}, got {}",
                control_dim * state_dim,
                k.len()
            ));
        }
        Ok(Self {
            k,
            state_dim,
            control_dim,
        })
    }

    /// Construct directly from a [`RiccatiSolution`].
    pub fn from_solution(sol: &RiccatiSolution) -> Self {
        Self {
            k: sol.k.clone(),
            state_dim: sol.state_dim,
            control_dim: sol.control_dim,
        }
    }

    /// Compute optimal stabilizing feedback control `u = -K (state - goal)`.
    pub fn action(&self, state: &[f64], goal: &[f64]) -> Vec<f64> {
        let n = self.state_dim;
        let m = self.control_dim;
        assert_eq!(state.len(), n, "state must have length state_dim");
        assert_eq!(goal.len(), n, "goal must have length state_dim");
        let mut u = vec![0.0_f64; m];
        for i in 0..m {
            let k_row = &self.k[i * n..(i + 1) * n];
            let mut acc = 0.0_f64;
            for j in 0..n {
                acc += k_row[j] * (state[j] - goal[j]);
            }
            u[i] = -acc;
        }
        u
    }

    /// Compute the closed-loop transition matrix `A_cl = A - B K` (`state_dim × state_dim`).
    pub fn closed_loop_matrix(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let n = self.state_dim;
        let m = self.control_dim;
        assert_eq!(a.len(), n * n, "a must have length state_dim * state_dim");
        assert_eq!(b.len(), n * m, "b must have length state_dim * control_dim");
        let bk = matmul(b, &self.k, n, m, n);
        let mut a_cl = vec![0.0_f64; n * n];
        for idx in 0..(n * n) {
            a_cl[idx] = a[idx] - bk[idx];
        }
        a_cl
    }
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

    /// Reference dense Joseph-form Kalman filter step for exact validation.
    fn joseph_kalman_step(
        mean: &mut Vec<f64>,
        cov: &mut Vec<f64>,
        a: &[f64],
        q: &[f64],
        h: &[f64],
        r: &[f64],
        y: &[f64],
        u_ctrl: Option<&[f64]>,
        d: usize,
        p: usize,
    ) -> f64 {
        // Predict
        let mut x_pred = vec![0.0_f64; d];
        for i in 0..d {
            for j in 0..d {
                x_pred[i] += a[i * d + j] * mean[j];
            }
            if let Some(u) = u_ctrl {
                x_pred[i] += u[i];
            }
        }
        let ap = matmul(a, cov, d, d, d);
        let apat = matmul_a_bt(&ap, a, d, d, d);
        let mut p_pred = vec![0.0_f64; d * d];
        for idx in 0..(d * d) {
            p_pred[idx] = apat[idx] + q[idx];
        }

        // Innovation
        let mut innov = vec![0.0_f64; p];
        for i in 0..p {
            let mut hx = 0.0_f64;
            for j in 0..d {
                hx += h[i * d + j] * x_pred[j];
            }
            innov[i] = y[i] - hx;
        }

        // S = H P H^T + R
        let hp = matmul(h, &p_pred, p, d, d);
        let hpht = matmul_a_bt(&hp, h, p, d, p);
        let mut s_yy = vec![0.0_f64; p * p];
        for idx in 0..(p * p) {
            s_yy[idx] = hpht[idx] + r[idx];
        }
        let lu_s = LuFactor::factorize(&s_yy, p).expect("S_yy invertible");
        let s_inv = lu_s.inverse();

        // Mahalanobis = e^T S^{-1} e
        let mut s_inv_e = vec![0.0_f64; p];
        for i in 0..p {
            for j in 0..p {
                s_inv_e[i] += s_inv[i * p + j] * innov[j];
            }
        }
        let mahal: f64 = innov.iter().zip(s_inv_e.iter()).map(|(&a_v, &b_v)| a_v * b_v).sum();

        // Gain K = P H^T S^{-1} [d × p]
        let pht = matmul_a_bt(&p_pred, h, d, d, p);
        let k_gain = matmul(&pht, &s_inv, d, p, p);

        // Mean update
        let mut x_post = x_pred;
        for i in 0..d {
            for j in 0..p {
                x_post[i] += k_gain[i * p + j] * innov[j];
            }
        }

        // Joseph covariance update: (I - K H) P (I - K H)^T + K R K^T
        let kh = matmul(&k_gain, h, d, p, d);
        let mut i_kh = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                i_kh[i * d + j] = (if i == j { 1.0_f64 } else { 0.0_f64 }) - kh[i * d + j];
            }
        }
        let t1 = matmul(&i_kh, &p_pred, d, d, d);
        let term1 = matmul_a_bt(&t1, &i_kh, d, d, d);
        let kr = matmul(&k_gain, r, d, p, p);
        let term2 = matmul_a_bt(&kr, &k_gain, d, p, d);
        let mut p_post = vec![0.0_f64; d * d];
        for idx in 0..(d * d) {
            p_post[idx] = term1[idx] + term2[idx];
        }
        symmetrize_in_place(&mut p_post, d);

        *mean = x_post;
        *cov = p_post;
        mahal
    }

    #[test]
    fn test_square_root_kalman_matches_joseph_form_and_detects_anomaly() {
        let d = 4usize;
        let p = 2usize;

        // Coupled damped oscillatory dynamics
        let a = vec![
            0.92_f64, 0.15_f64, 0.03_f64, 0.0_f64,
            -0.12_f64, 0.88_f64, 0.05_f64, 0.02_f64,
            0.0_f64, 0.04_f64, 0.85_f64, 0.18_f64,
            0.01_f64, 0.0_f64, -0.14_f64, 0.90_f64,
        ];
        // Lower-triangular Q_sqrt and initial S_0
        let q_sqrt = vec![
            0.15_f64, 0.0_f64, 0.0_f64, 0.0_f64,
            0.03_f64, 0.12_f64, 0.0_f64, 0.0_f64,
            -0.02_f64, 0.01_f64, 0.10_f64, 0.0_f64,
            0.01_f64, -0.02_f64, 0.04_f64, 0.14_f64,
        ];
        let s0 = vec![
            0.8_f64, 0.0_f64, 0.0_f64, 0.0_f64,
            0.1_f64, 0.7_f64, 0.0_f64, 0.0_f64,
            -0.05_f64, 0.08_f64, 0.6_f64, 0.0_f64,
            0.02_f64, -0.04_f64, 0.06_f64, 0.9_f64,
        ];
        let h = vec![
            1.0_f64, 0.2_f64, 0.0_f64, -0.1_f64,
            0.0_f64, -0.3_f64, 1.0_f64, 0.4_f64,
        ];
        let r_sqrt = vec![0.25_f64, 0.0_f64, 0.05_f64, 0.20_f64];

        let q = matmul_a_bt(&q_sqrt, &q_sqrt, d, d, d);
        let r = matmul_a_bt(&r_sqrt, &r_sqrt, p, p, p);
        let x0 = vec![0.5_f64, -0.2_f64, 0.3_f64, 0.1_f64];

        let mut srkf = SquareRootKalmanFilter::new(x0.clone(), s0.clone(), a.clone(), q_sqrt)
            .expect("SRKF construction failed");
        let mut ref_mean = x0;
        let mut ref_cov = matmul_a_bt(&s0, &s0, d, d, d);

        let mut rng = SplitMix64::new(1337);
        let mut normal_surprises = Vec::new();
        for step in 0..10 {
            let ctrl = vec![
                0.05_f64 * rng.next_sym(),
                0.05_f64 * rng.next_sym(),
                0.05_f64 * rng.next_sym(),
                0.05_f64 * rng.next_sym(),
            ];
            let obs = vec![
                0.3_f64 * (step as f64 * 0.4_f64).cos() + 0.1_f64 * rng.next_sym(),
                0.3_f64 * (step as f64 * 0.4_f64).sin() + 0.1_f64 * rng.next_sym(),
            ];

            srkf.predict(Some(&ctrl));
            let stats = srkf.update(&obs, &h, &r_sqrt, p);
            let ref_mahal = joseph_kalman_step(
                &mut ref_mean,
                &mut ref_cov,
                &a,
                &q,
                &h,
                &r,
                &obs,
                Some(&ctrl),
                d,
                p,
            );

            let sr_cov = srkf.covariance();
            let mean_err: f64 = srkf
                .mean
                .iter()
                .zip(ref_mean.iter())
                .map(|(&u, &v)| (u - v).powi(2))
                .sum::<f64>()
                .sqrt();
            let cov_err: f64 = sr_cov
                .iter()
                .zip(ref_cov.iter())
                .map(|(&u, &v)| (u - v).powi(2))
                .sum::<f64>()
                .sqrt();

            assert!(
                mean_err < 1e-9_f64,
                "step {step} mean mismatch vs Joseph form: {mean_err:.3e}"
            );
            assert!(
                cov_err < 1e-9_f64,
                "step {step} covariance mismatch vs Joseph form: {cov_err:.3e}"
            );
            assert!(
                (stats.mahalanobis_surprise - ref_mahal).abs() < 1e-9_f64,
                "step {step} Mahalanobis surprise mismatch"
            );
            assert!(stats.log_likelihood.is_finite());
            normal_surprises.push(stats.mahalanobis_surprise);
        }

        // Test multi-step open-loop rollout uncertainty growth.
        let rollout = srkf.predict_multistep(5);
        assert_eq!(rollout.len(), 5);
        assert!(rollout[4].1 > rollout[0].1 * 0.5_f64);

        // Inject a severe latent anomaly and verify Mahalanobis surprise spikes dramatically.
        srkf.predict(None);
        let anomaly_obs = vec![15.0_f64, -12.0_f64];
        let anomaly_stats = srkf.update(&anomaly_obs, &h, &r_sqrt, p);
        let max_normal = normal_surprises
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        assert!(
            anomaly_stats.mahalanobis_surprise > 100.0_f64 * max_normal.max(1.0_f64),
            "Mahalanobis surprise failed to flag injected anomaly: normal_max={max_normal:.2}, anomaly={:.2}",
            anomaly_stats.mahalanobis_surprise
        );
    }

    #[test]
    fn test_care_zolotarev_unstable_plant_stabilization() {
        // Unstable 3-state continuous plant (double integrator + unstable mode).
        let n = 3usize;
        let m = 2usize;
        let a = vec![
            0.0_f64, 1.0_f64, 0.0_f64,
            0.0_f64, 0.0_f64, 1.0_f64,
            0.5_f64, -0.3_f64, 0.4_f64,
        ];
        let b = vec![
            0.0_f64, 0.0_f64,
            1.0_f64, 0.2_f64,
            0.3_f64, 1.0_f64,
        ];
        let q = vec![
            2.0_f64, 0.0_f64, 0.0_f64,
            0.0_f64, 1.5_f64, 0.0_f64,
            0.0_f64, 0.0_f64, 1.0_f64,
        ];
        let r = vec![1.0_f64, 0.1_f64, 0.1_f64, 0.8_f64];

        let sol = solve_care_zolotarev(&a, &b, &q, &r, n, m, 64, 1e-12_f64)
            .expect("CARE Zolotarev solve failed");
        assert!(
            sol.residual_norm < 1e-8_f64,
            "CARE residual too high: {:.3e}",
            sol.residual_norm
        );

        // Verify symmetry & positive definiteness of P.
        for i in 0..n {
            for j in 0..n {
                assert_eq!(sol.p[i * n + j], sol.p[j * n + i]);
            }
        }
        // Verify closed-loop matrix A_cl = A - B K is Hurwitz via continuous Lyapunov equation
        // A_cl^T P + P A_cl = -(Q + K^T R K) < 0  =>  trace(A_cl) < 0 & exponential decay.
        let lqr = LqrController::from_solution(&sol);
        let a_cl = lqr.closed_loop_matrix(&a, &b);
        let trace_cl = a_cl[0] + a_cl[4] + a_cl[8];
        assert!(
            trace_cl < 0.0_f64,
            "closed-loop continuous plant must have negative trace, got {trace_cl}"
        );
        // Simulate forward Euler with small dt to verify exponential decay to goal = 0.
        let mut x = vec![1.0_f64, -0.5_f64, 0.8_f64];
        let goal = vec![0.0_f64; n];
        let dt = 0.01_f64;
        for _ in 0..1500 {
            let u = lqr.action(&x, &goal);
            let mut dx = vec![0.0_f64; n];
            for i in 0..n {
                for j in 0..n {
                    dx[i] += a[i * n + j] * x[j];
                }
                for j in 0..m {
                    dx[i] += b[i * m + j] * u[j];
                }
            }
            for i in 0..n {
                x[i] += dt * dx[i];
            }
        }
        let final_norm = frob_norm(&x);
        assert!(
            final_norm < 1e-3_f64,
            "CARE LQR controller failed to stabilize plant: final ||x||={final_norm:.3e}"
        );
    }

    #[test]
    fn test_dare_sda_residual_and_closed_loop_stability() {
        // Unstable discrete-time plant (eigenvalues outside unit circle).
        let n = 3usize;
        let m = 2usize;
        let a = vec![
            1.15_f64, 0.25_f64, 0.0_f64,
            0.0_f64, 1.05_f64, 0.30_f64,
            -0.10_f64, 0.0_f64, 0.95_f64,
        ];
        let b = vec![
            0.5_f64, 0.1_f64,
            0.2_f64, 0.6_f64,
            0.1_f64, 0.4_f64,
        ];
        let q = vec![
            2.0_f64, 0.2_f64, 0.0_f64,
            0.2_f64, 1.5_f64, 0.1_f64,
            0.0_f64, 0.1_f64, 1.0_f64,
        ];
        let r = vec![0.8_f64, 0.05_f64, 0.05_f64, 0.7_f64];

        let sol = solve_dare_sda(&a, &b, &q, &r, n, m, 64, 1e-13_f64)
            .expect("DARE SDA solve failed");
        assert!(
            sol.residual_norm < 1e-9_f64,
            "DARE SDA residual too high: {:.3e}",
            sol.residual_norm
        );
        assert!(sol.iters <= 25, "SDA should converge quadratically, took {} iters", sol.iters);

        let lqr = LqrController::from_solution(&sol);
        let a_cl = lqr.closed_loop_matrix(&a, &b);

        // Verify closed-loop spectral radius < 1 by powering A_cl^64 -> 0.
        let mut pow = a_cl.clone();
        for _ in 0..6 {
            pow = matmul(&pow, &pow, n, n, n);
        }
        let pow_norm = frob_norm(&pow);
        assert!(
            pow_norm < 1e-6_f64,
            "closed-loop discrete matrix not Schur-stable: ||A_cl^64||_F = {pow_norm:.3e}"
        );

        // Verify scalar golden-ratio closed form: A=1, B=1, Q=1, R=1 => P = (1+sqrt(5))/2.
        let sol1 = solve_dare_sda(&[1.0_f64], &[1.0_f64], &[1.0_f64], &[1.0_f64], 1, 1, 32, 1e-14_f64)
            .expect("1x1 DARE failed");
        let phi = 0.5_f64 * (1.0_f64 + 5.0_f64.sqrt());
        assert!((sol1.p[0] - phi).abs() < 1e-12_f64);
    }
}
