//! System AA: RKHS Kernel Conditional Mean Embeddings (`CME-JEPA`) &
//! Noise-Injected MMD Gradient Flows.
//!
//! Generalizes linear Koopman/ridge latent world models to arbitrary nonlinear transitions in
//! a Reproducing Kernel Hilbert Space (RKHS) without iterative gradient descent, and provides
//! characteristic-kernel Maximum Mean Discrepancy (MMD) gradient flows for matching non-Gaussian
//! multimodal target distributions:
//!
//! - [`KernelKind`]: Gaussian RBF, characteristic Multi-Scale Inverse Multi-Quadric (IMQ)
//!   `k(u, v) = ∑_s (1 + ||u - v||^2 / s^2)^{-1/2}`, and Laplacian kernels, plus
//!   [`median_heuristic_gamma`].
//! - [`KernelCmePredictor`]: Closed-form conditional mean embedding operator
//!   `W_CME = Y^T (K_{XX} + λ I)^{-1}` with exact Cholesky solve for small sample counts
//!   (`N <= 256`) and self-contained pivoted-Cholesky Nyström Woodbury solve in
//!   `O(N k^2 + k^3)` for larger datasets or explicit `max_nystrom_rank`.
//! - [`MmdGradientFlow`], [`mmd_squared_and_grad`], [`mmd_flow_step`]: Exact empirical
//!   `MMD_k^2(μ_X, μ_Y)` with analytical particle gradients and Arbel et al. (2019)
//!   noise-injected Wasserstein–MMD gradient flow.

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (zero external runtime dependencies)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal `N(0, 1)` via Box–Muller transform.
    #[inline]
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Kernels & Median Heuristic
// ---------------------------------------------------------------------------

/// Positive-definite reproducing kernel family.
#[derive(Debug, Clone, PartialEq)]
pub enum KernelKind {
    /// Gaussian Radial Basis Function: `k(u, v) = exp(-gamma * ||u - v||^2)`.
    Rbf { gamma: f64 },
    /// Characteristic Multi-Scale Inverse Multi-Quadric (IMQ) kernel:
    /// `k(u, v) = sum_s (1 + ||u - v||^2 / s^2)^{-1/2}`.
    MultiScaleImq { scales: Vec<f64> },
    /// Exponential / Laplacian radial kernel: `k(u, v) = exp(-gamma * ||u - v||_2)`.
    Laplacian { gamma: f64 },
}

impl KernelKind {
    /// Validate kernel hyperparameters.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            KernelKind::Rbf { gamma } => {
                if !gamma.is_finite() || *gamma <= 0.0 {
                    return Err(format!("RBF gamma must be finite and > 0, got {gamma}"));
                }
            }
            KernelKind::MultiScaleImq { scales } => {
                if scales.is_empty() {
                    return Err("MultiScaleImq scales must be non-empty".to_string());
                }
                for (i, &s) in scales.iter().enumerate() {
                    if !s.is_finite() || s <= 0.0 {
                        return Err(format!(
                            "MultiScaleImq scale[{i}] must be finite and > 0, got {s}"
                        ));
                    }
                }
            }
            KernelKind::Laplacian { gamma } => {
                if !gamma.is_finite() || *gamma <= 0.0 {
                    return Err(format!("Laplacian gamma must be finite and > 0, got {gamma}"));
                }
            }
        }
        Ok(())
    }

    /// Evaluate kernel `k(u, v)` from squared Euclidean distance `r2 = ||u - v||^2`.
    #[inline]
    pub fn eval_from_r2(&self, r2: f64) -> f64 {
        match self {
            KernelKind::Rbf { gamma } => (-gamma * r2).exp(),
            KernelKind::MultiScaleImq { scales } => {
                let mut sum = 0.0_f64;
                for &s in scales {
                    let inv_s2 = 1.0 / (s * s);
                    sum += (1.0 + r2 * inv_s2).powf(-0.5);
                }
                sum
            }
            KernelKind::Laplacian { gamma } => (-gamma * r2.sqrt()).exp(),
        }
    }

    /// Evaluate `k(u, v)` and the scalar factor `c = 2 * dk/d(r^2)` such that
    /// `∇_u k(u, v) = c * (u - v)`.
    #[inline]
    pub fn eval_and_radial_deriv(&self, r2: f64) -> (f64, f64) {
        match self {
            KernelKind::Rbf { gamma } => {
                let k = (-gamma * r2).exp();
                (k, -2.0 * gamma * k)
            }
            KernelKind::MultiScaleImq { scales } => {
                let mut k = 0.0_f64;
                let mut c = 0.0_f64;
                for &s in scales {
                    let inv_s2 = 1.0 / (s * s);
                    let base = 1.0 + r2 * inv_s2;
                    let inv_sqrt = base.powf(-0.5);
                    k += inv_sqrt;
                    // dk/d(r^2) = -0.5 * inv_s2 * base^{-3/2}, so 2 * dk/d(r^2) = -inv_s2 * base^{-3/2}
                    c -= inv_s2 * inv_sqrt / base;
                }
                (k, c)
            }
            KernelKind::Laplacian { gamma } => {
                let r = r2.sqrt();
                let k = (-gamma * r).exp();
                let c = if r > 1e-15 { -gamma * k / r } else { 0.0 };
                (k, c)
            }
        }
    }

    /// Evaluate `k(u, v)`.
    #[inline]
    pub fn eval(&self, u: &[f64], v: &[f64]) -> f64 {
        self.eval_from_r2(sq_dist(u, v))
    }

    /// Diagonal self-similarity `k(u, u)`.
    #[inline]
    pub fn diag_value(&self) -> f64 {
        match self {
            KernelKind::Rbf { .. } | KernelKind::Laplacian { .. } => 1.0,
            KernelKind::MultiScaleImq { scales } => scales.len() as f64,
        }
    }
}

#[inline]
fn sq_dist(u: &[f64], v: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&a, &b) in u.iter().zip(v.iter()) {
        let diff = a - b;
        s += diff * diff;
    }
    s
}

/// Compute the Gretton et al. median-heuristic RBF bandwidth `gamma = 1 / (2 * median(||x_i - x_j||^2))`.
///
/// Deterministically subsamples up to 256 evenly spaced points when `n > 256`.
/// Falls back to `1.0` if fewer than 2 distinct points exist.
pub fn median_heuristic_gamma(points: &[f64], n: usize, d: usize) -> f64 {
    assert_eq!(points.len(), n * d, "points must have length n * d");
    if n < 2 || d == 0 {
        return 1.0;
    }

    let max_sub = 256usize;
    let indices: Vec<usize> = if n <= max_sub {
        (0..n).collect()
    } else {
        (0..max_sub).map(|i| (i * (n - 1)) / (max_sub - 1)).collect()
    };

    let m = indices.len();
    let mut dists = Vec::with_capacity((m * (m - 1)) / 2);
    for a in 0..m {
        let pa = &points[indices[a] * d..(indices[a] + 1) * d];
        for b in (a + 1)..m {
            let pb = &points[indices[b] * d..(indices[b] + 1) * d];
            let r2 = sq_dist(pa, pb);
            if r2 > 0.0 {
                dists.push(r2);
            }
        }
    }
    if dists.is_empty() {
        return 1.0;
    }
    dists.sort_by(|a, b| a.total_cmp(b));
    let mid = dists.len() / 2;
    let med = if dists.len() % 2 == 1 {
        dists[mid]
    } else {
        0.5 * (dists[mid - 1] + dists[mid])
    };
    if med > 1e-18 {
        1.0 / (2.0 * med)
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// Self-contained SPD Cholesky & Pivoted-Cholesky Nyström helpers
// ---------------------------------------------------------------------------

/// Compute lower-triangular Cholesky factor `L` (`L L^T = A`) of an `n × n` SPD matrix `A`.
fn cholesky_factor(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(format!(
                        "Cholesky factorization failed at diagonal {i} (val={sum:.3e})"
                    ));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve `L L^T X = B` for `X ∈ R^{n × m}` given lower-triangular `L ∈ R^{n × n}`
/// and right-hand side `B ∈ R^{n × m}` (row-major).
fn cholesky_solve_multi(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut y = vec![0.0_f64; n * m];
    // Forward substitution: L Y = B
    for i in 0..n {
        let inv_d = 1.0 / l[i * n + i];
        for col in 0..m {
            let mut s = b[i * m + col];
            for k in 0..i {
                s -= l[i * n + k] * y[k * m + col];
            }
            y[i * m + col] = s * inv_d;
        }
    }
    // Backward substitution: L^T X = Y
    let mut x = vec![0.0_f64; n * m];
    for i in (0..n).rev() {
        let inv_d = 1.0 / l[i * n + i];
        for col in 0..m {
            let mut s = y[i * m + col];
            for k in (i + 1)..n {
                s -= l[k * n + i] * x[k * m + col];
            }
            x[i * m + col] = s * inv_d;
        }
    }
    x
}

/// Solve upper-triangular `L^T X = U` for `X ∈ R^{n × m}` given lower-triangular `L ∈ R^{n × n}`.
fn solve_lt_multi(l: &[f64], u: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut x = vec![0.0_f64; n * m];
    for i in (0..n).rev() {
        let inv_d = 1.0 / l[i * n + i];
        for col in 0..m {
            let mut s = u[i * m + col];
            for k in (i + 1)..n {
                s -= l[k * n + i] * x[k * m + col];
            }
            x[i * m + col] = s * inv_d;
        }
    }
    x
}

/// Greedy Pivoted Cholesky approximation of the `n × n` kernel matrix `K_{XX}` up to `max_rank`:
///
/// Computes pivot indices `S = [p_0, ..., p_{r-1}]` and low-rank factor `F ∈ R^{n × r}`
/// (stored row-major `[n × r]`) such that `F F^T = K_{NS} K_{SS}^{-1} K_{SN} ≈ K_{XX}` and
/// the pivot submatrix `(L_S)_{a, b} = F[p_a, b]` is exact lower-triangular Cholesky of `K_{SS}`.
fn pivoted_cholesky_kernel(
    x_src: &[f64],
    n: usize,
    d_x: usize,
    kernel: &KernelKind,
    max_rank: usize,
) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let r_cap = max_rank.min(n);
    let diag0 = kernel.diag_value();
    let tol = 1e-10 * diag0;

    let mut diag = vec![diag0; n];
    let mut pivots: Vec<usize> = Vec::with_capacity(r_cap);
    // Store columns of F first for cache-friendly inner loops, then transpose to row-major [n × r]
    let mut f_cols: Vec<Vec<f64>> = Vec::with_capacity(r_cap);

    for _ in 0..r_cap {
        let mut best_i = 0;
        let mut best_d = -1.0_f64;
        for (i, &di) in diag.iter().enumerate() {
            if di > best_d {
                best_d = di;
                best_i = i;
            }
        }
        if best_d <= tol {
            break;
        }

        let xp = &x_src[best_i * d_x..(best_i + 1) * d_x];
        let inv_sqrt = 1.0 / best_d.sqrt();
        let cur_r = f_cols.len();
        let mut col = vec![0.0_f64; n];

        for i in 0..n {
            let xi = &x_src[i * d_x..(i + 1) * d_x];
            let mut val = kernel.eval(xi, xp);
            for q in 0..cur_r {
                val -= f_cols[q][i] * f_cols[q][best_i];
            }
            let f_ir = val * inv_sqrt;
            col[i] = f_ir;
            diag[i] = (diag[i] - f_ir * f_ir).max(0.0);
        }
        // Pivot's own remaining Schur diagonal is identically 0
        diag[best_i] = 0.0;
        pivots.push(best_i);
        f_cols.push(col);
    }

    let r = pivots.len();
    let mut f = vec![0.0_f64; n * r];
    for i in 0..n {
        for q in 0..r {
            f[i * r + q] = f_cols[q][i];
        }
    }

    // Extract lower-triangular L_S ∈ R^{r × r} directly from pivot rows of F
    let mut l_s = vec![0.0_f64; r * r];
    for a in 0..r {
        let pa = pivots[a];
        for b in 0..=a {
            l_s[a * r + b] = f_cols[b][pa];
        }
    }

    (pivots, f, l_s)
}

// ---------------------------------------------------------------------------
// KernelCmePredictor: Closed-Form Nonlinear RKHS World Model Predictor
// ---------------------------------------------------------------------------

/// Closed-form nonlinear RKHS Conditional Mean Embedding predictor (`CME-JEPA`):
///
/// ```text
/// y_hat(z) = W_CME k(X, z) = Y^T (K_{XX} + λ I)^{-1} k(X, z)
/// ```
///
/// Uses exact Cholesky solve for small datasets (`N <= 256` when `max_nystrom_rank` is `None`)
/// and fast pivoted-Cholesky Nyström Woodbury solve (`O(N k^2 + k^3)`) for larger datasets or
/// explicit `max_nystrom_rank`, compressing storage and query cost to `O(k (d_x + d_y))`.
#[derive(Debug, Clone)]
pub struct KernelCmePredictor {
    d_x: usize,
    d_y: usize,
    num_centers: usize,
    is_nystrom: bool,
    kernel: KernelKind,
    ridge: f64,
    /// Landmark / support centers `X_S`, row-major `[num_centers × d_x]`.
    centers: Vec<f64>,
    /// Dual RKHS weight matrix `W`, row-major `[num_centers × d_y]` such that
    /// `y_hat(z)[j] = sum_a k(centers[a], z) * weights[a, j]`.
    weights: Vec<f64>,
}

impl KernelCmePredictor {
    /// Fit a closed-form RKHS Conditional Mean Embedding predictor from paired `(X, Y)` samples.
    ///
    /// - `x_src`: row-major `[n × d_x]` source states
    /// - `y_tgt`: row-major `[n × d_y]` target states
    /// - `kernel`: positive-definite kernel (`Rbf`, `MultiScaleImq`, or `Laplacian`)
    /// - `ridge`: positive Tikhonov regularization `λ > 0`
    /// - `max_nystrom_rank`: optional Nyström rank cap `k`; if `None`, uses exact Cholesky for
    ///   `n <= 256` and Nyström Woodbury with rank `256` for `n > 256`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        x_src: &[f64],
        y_tgt: &[f64],
        n: usize,
        d_x: usize,
        d_y: usize,
        kernel: KernelKind,
        ridge: f64,
        max_nystrom_rank: Option<usize>,
    ) -> Result<Self, String> {
        if n == 0 || d_x == 0 || d_y == 0 {
            return Err("n, d_x, and d_y must all be > 0".to_string());
        }
        if x_src.len() != n * d_x {
            return Err(format!(
                "x_src length {} != n * d_x ({})",
                x_src.len(),
                n * d_x
            ));
        }
        if y_tgt.len() != n * d_y {
            return Err(format!(
                "y_tgt length {} != n * d_y ({})",
                y_tgt.len(),
                n * d_y
            ));
        }
        if !ridge.is_finite() || ridge <= 0.0 {
            return Err(format!("ridge lambda must be finite and > 0, got {ridge}"));
        }
        kernel.validate()?;

        let use_nystrom = match max_nystrom_rank {
            Some(0) => return Err("max_nystrom_rank must be >= 1 when specified".to_string()),
            Some(r) => r < n,
            None => n > 256,
        };

        if !use_nystrom {
            // Exact full Cholesky solve: (K_{XX} + λ I_N) W = Y
            let mut k_mat = vec![0.0_f64; n * n];
            let diag_val = kernel.diag_value() + ridge;
            for i in 0..n {
                k_mat[i * n + i] = diag_val;
                let xi = &x_src[i * d_x..(i + 1) * d_x];
                for j in (i + 1)..n {
                    let xj = &x_src[j * d_x..(j + 1) * d_x];
                    let kij = kernel.eval(xi, xj);
                    k_mat[i * n + j] = kij;
                    k_mat[j * n + i] = kij;
                }
            }
            let l = cholesky_factor(&k_mat, n)?;
            let weights = cholesky_solve_multi(&l, y_tgt, n, d_y);

            return Ok(Self {
                d_x,
                d_y,
                num_centers: n,
                is_nystrom: false,
                kernel,
                ridge,
                centers: x_src.to_vec(),
                weights,
            });
        }

        // Fast Pivoted-Cholesky Nyström Woodbury solve in O(N k^2 + k^3):
        // K_{XX} ≈ F F^T with F = K_{NS} L_S^{-T}, and feature map φ(z) = L_S^{-1} k(X_S, z).
        // By the push-through identity:
        //   Y^T (F F^T + λ I_N)^{-1} F φ(z) = Y^T F (F^T F + λ I_r)^{-1} L_S^{-1} k(X_S, z)
        //   => W_nys = L_S^{-T} (F^T F + λ I_r)^{-1} F^T Y   ([r × d_y])
        let rank_cap = max_nystrom_rank.unwrap_or(256).min(n);
        let (pivots, f, l_s) = pivoted_cholesky_kernel(x_src, n, d_x, &kernel, rank_cap);
        let r = pivots.len();
        if r == 0 {
            return Err("pivoted Cholesky produced zero rank on kernel matrix".to_string());
        }

        // Form G = F^T F + λ I_r ([r × r])
        let mut g = vec![0.0_f64; r * r];
        for i in 0..n {
            let fi = &f[i * r..(i + 1) * r];
            for a in 0..r {
                let fa = fi[a];
                for b in a..r {
                    g[a * r + b] += fa * fi[b];
                }
            }
        }
        for a in 0..r {
            g[a * r + a] += ridge;
            for b in (a + 1)..r {
                g[b * r + a] = g[a * r + b];
            }
        }

        // Form B = F^T Y ([r × d_y])
        let mut b_rhs = vec![0.0_f64; r * d_y];
        for i in 0..n {
            let fi = &f[i * r..(i + 1) * r];
            let yi = &y_tgt[i * d_y..(i + 1) * d_y];
            for a in 0..r {
                let fa = fi[a];
                let row = &mut b_rhs[a * d_y..(a + 1) * d_y];
                for col in 0..d_y {
                    row[col] += fa * yi[col];
                }
            }
        }

        // Solve G U = B via Cholesky, then L_S^T W = U
        let l_g = cholesky_factor(&g, r)?;
        let u = cholesky_solve_multi(&l_g, &b_rhs, r, d_y);
        let weights = solve_lt_multi(&l_s, &u, r, d_y);

        // Extract landmark centers X_S ([r × d_x])
        let mut centers = Vec::with_capacity(r * d_x);
        for &p in &pivots {
            centers.extend_from_slice(&x_src[p * d_x..(p + 1) * d_x]);
        }

        Ok(Self {
            d_x,
            d_y,
            num_centers: r,
            is_nystrom: true,
            kernel,
            ridge,
            centers,
            weights,
        })
    }

    /// Input state dimension `d_x`.
    #[inline]
    pub fn d_x(&self) -> usize {
        self.d_x
    }

    /// Output state dimension `d_y`.
    #[inline]
    pub fn d_y(&self) -> usize {
        self.d_y
    }

    /// Number of stored kernel centers (equals `N` for exact CME, `k <= max_nystrom_rank` for Nyström).
    #[inline]
    pub fn num_centers(&self) -> usize {
        self.num_centers
    }

    /// True if fitted using the Nyström Woodbury low-rank solver.
    #[inline]
    pub fn is_nystrom(&self) -> bool {
        self.is_nystrom
    }

    /// Kernel used by this predictor.
    #[inline]
    pub fn kernel(&self) -> &KernelKind {
        &self.kernel
    }

    /// Ridge regularization parameter `λ`.
    #[inline]
    pub fn ridge(&self) -> f64 {
        self.ridge
    }

    /// Predict the conditional mean next state `y_hat = W_CME k(X, z)` for a single input `z`.
    pub fn predict(&self, z: &[f64]) -> Vec<f64> {
        assert_eq!(z.len(), self.d_x, "input z must have length d_x");
        let mut out = vec![0.0_f64; self.d_y];
        for a in 0..self.num_centers {
            let ca = &self.centers[a * self.d_x..(a + 1) * self.d_x];
            let k_val = self.kernel.eval(ca, z);
            let wa = &self.weights[a * self.d_y..(a + 1) * self.d_y];
            for j in 0..self.d_y {
                out[j] += k_val * wa[j];
            }
        }
        out
    }

    /// Predict conditional mean outputs for a flattened batch `zs` of shape `[batch × d_x]`,
    /// returning flattened `[batch × d_y]`.
    pub fn predict_batch(&self, zs: &[f64], batch: usize) -> Vec<f64> {
        assert_eq!(zs.len(), batch * self.d_x, "zs must have length batch * d_x");
        let mut out = vec![0.0_f64; batch * self.d_y];
        for b in 0..batch {
            let z = &zs[b * self.d_x..(b + 1) * self.d_x];
            let dst = &mut out[b * self.d_y..(b + 1) * self.d_y];
            for a in 0..self.num_centers {
                let ca = &self.centers[a * self.d_x..(a + 1) * self.d_x];
                let k_val = self.kernel.eval(ca, z);
                let wa = &self.weights[a * self.d_y..(a + 1) * self.d_y];
                for j in 0..self.d_y {
                    dst[j] += k_val * wa[j];
                }
            }
        }
        out
    }

    /// Autoregressively roll out the closed-form RKHS world model for `steps` transitions
    /// starting from `z0`, returning `[z_1, z_2, ..., z_steps]` (requires `d_x == d_y`).
    pub fn rollout(&self, z0: &[f64], steps: usize) -> Vec<Vec<f64>> {
        assert_eq!(
            self.d_x, self.d_y,
            "rollout requires d_x == d_y (got {} vs {})",
            self.d_x, self.d_y
        );
        assert_eq!(z0.len(), self.d_x, "z0 must have length d_x");
        let mut traj = Vec::with_capacity(steps);
        let mut cur = z0.to_vec();
        for _ in 0..steps {
            cur = self.predict(&cur);
            traj.push(cur.clone());
        }
        traj
    }
}

// ---------------------------------------------------------------------------
// MMD^2, Analytical Particle Gradients & Noise-Injected MMD Gradient Flow
// ---------------------------------------------------------------------------

/// Compute the exact empirical squared Maximum Mean Discrepancy `MMD_k^2(μ_X, μ_Y)` and its
/// analytical gradient `∇_X MMD_k^2` with respect to the `n_x` source particles `x` (`[n_x × d]`).
///
/// Uses the strictly non-negative V-statistic estimator:
/// ```text
/// MMD_k^2 = (1/n_x^2) ∑_{i,j} k(x_i, x_j)
///         - (2/(n_x n_y)) ∑_{i,l} k(x_i, y_l)
///         + (1/n_y^2) ∑_{l,m} k(y_l, y_m)
/// ```
/// with exact particle gradient:
/// ```text
/// ∇_{x_i} MMD_k^2 = (2/n_x^2) ∑_j ∇_1 k(x_i, x_j) - (2/(n_x n_y)) ∑_l ∇_1 k(x_i, y_l)
/// ```
pub fn mmd_squared_and_grad(
    x: &[f64],
    n_x: usize,
    y: &[f64],
    n_y: usize,
    d: usize,
    kernel: &KernelKind,
) -> (f64, Vec<f64>) {
    assert_eq!(x.len(), n_x * d, "x must have length n_x * d");
    assert_eq!(y.len(), n_y * d, "y must have length n_y * d");
    assert!(n_x > 0 && n_y > 0 && d > 0, "n_x, n_y, d must be > 0");

    let inv_nx = 1.0 / (n_x as f64);
    let inv_ny = 1.0 / (n_y as f64);
    let diag_k = kernel.diag_value();

    let mut grad = vec![0.0_f64; n_x * d];

    // 1. X-X term: sum_{i, j} k(x_i, x_j) and grad contribution (2 / n_x^2) sum_j grad_1 k(x_i, x_j)
    let mut sum_xx = (n_x as f64) * diag_k;
    let coeff_xx = 2.0 * inv_nx * inv_nx;
    for i in 0..n_x {
        let xi = &x[i * d..(i + 1) * d];
        for j in (i + 1)..n_x {
            let xj = &x[j * d..(j + 1) * d];
            let r2 = sq_dist(xi, xj);
            let (k_val, c) = kernel.eval_and_radial_deriv(r2);
            sum_xx += 2.0 * k_val;
            let scale = coeff_xx * c;
            for dim in 0..d {
                let diff = xi[dim] - xj[dim];
                let g = scale * diff;
                grad[i * d + dim] += g;
                grad[j * d + dim] -= g;
            }
        }
    }

    // 2. X-Y term: -2/(n_x n_y) sum_{i, l} k(x_i, y_l)
    let mut sum_xy = 0.0_f64;
    let coeff_xy = -2.0 * inv_nx * inv_ny;
    for i in 0..n_x {
        let xi = &x[i * d..(i + 1) * d];
        let gi = &mut grad[i * d..(i + 1) * d];
        for l in 0..n_y {
            let yl = &y[l * d..(l + 1) * d];
            let r2 = sq_dist(xi, yl);
            let (k_val, c) = kernel.eval_and_radial_deriv(r2);
            sum_xy += k_val;
            let scale = coeff_xy * c;
            for dim in 0..d {
                gi[dim] += scale * (xi[dim] - yl[dim]);
            }
        }
    }

    // 3. Y-Y term: (1/n_y^2) sum_{l, m} k(y_l, y_m)
    let mut sum_yy = (n_y as f64) * diag_k;
    for l in 0..n_y {
        let yl = &y[l * d..(l + 1) * d];
        for m in (l + 1)..n_y {
            let ym = &y[m * d..(m + 1) * d];
            sum_yy += 2.0 * kernel.eval(yl, ym);
        }
    }

    let mmd2 = (sum_xx * inv_nx * inv_nx - 2.0 * sum_xy * inv_nx * inv_ny + sum_yy * inv_ny * inv_ny)
        .max(0.0);
    (mmd2, grad)
}

/// Perform one Arbel et al. (2019) noise-injected Wasserstein–MMD gradient flow step,
/// transporting `particles` (`[n_x × d]`) toward `target` (`[n_y × d]`), and return the updated
/// empirical `MMD_k^2`.
///
/// The Wasserstein velocity of particle `i` is `v_i = -(n_x / 2) ∇_{x_i} MMD_k^2(μ_tilde, μ_Y)`
/// evaluated at noise-injected particles `x_tilde_i = x_i + noise_std * ε_i` (`ε_i ~ N(0, I)`),
/// which is scale-invariant in batch size `n_x` and escapes non-convex saddle points on
/// multimodal / non-Gaussian targets.
#[allow(clippy::too_many_arguments)]
pub fn mmd_flow_step(
    particles: &mut [f64],
    n_x: usize,
    target: &[f64],
    n_y: usize,
    d: usize,
    kernel: &KernelKind,
    lr: f64,
    noise_std: f64,
    seed: u64,
) -> f64 {
    assert_eq!(particles.len(), n_x * d, "particles must have length n_x * d");
    assert_eq!(target.len(), n_y * d, "target must have length n_y * d");

    // Arbel et al. (2019) Eq. (8): evaluate witness gradient at Gaussian-perturbed positions
    let grad = if noise_std > 0.0 {
        let mut rng = SplitMix64::new(seed);
        let mut noisy = Vec::with_capacity(particles.len());
        for &val in particles.iter() {
            noisy.push(val + noise_std * rng.next_normal());
        }
        let (_, g) = mmd_squared_and_grad(&noisy, n_x, target, n_y, d, kernel);
        g
    } else {
        let (_, g) = mmd_squared_and_grad(particles, n_x, target, n_y, d, kernel);
        g
    };

    // Scale Euclidean particle gradient by n_x / 2 to obtain exact Wasserstein gradient flow velocity
    let step_scale = lr * 0.5 * (n_x as f64);
    for (p, g) in particles.iter_mut().zip(grad.iter()) {
        *p -= step_scale * g;
    }

    let (mmd2_after, _) = mmd_squared_and_grad(particles, n_x, target, n_y, d, kernel);
    mmd2_after
}

/// Stateful driver for Arbel et al. (2019) noise-injected RKHS MMD gradient flows (`MMD-JEPA`).
#[derive(Debug, Clone)]
pub struct MmdGradientFlow {
    pub kernel: KernelKind,
    pub lr: f64,
    pub noise_std: f64,
    pub seed: u64,
    step_index: u64,
}

impl MmdGradientFlow {
    /// Construct a new [`MmdGradientFlow`] optimizer.
    pub fn new(kernel: KernelKind, lr: f64, noise_std: f64, seed: u64) -> Result<Self, String> {
        kernel.validate()?;
        if !lr.is_finite() || lr <= 0.0 {
            return Err(format!("lr must be finite and > 0, got {lr}"));
        }
        if !noise_std.is_finite() || noise_std < 0.0 {
            return Err(format!("noise_std must be finite and >= 0, got {noise_std}"));
        }
        Ok(Self {
            kernel,
            lr,
            noise_std,
            seed,
            step_index: 0,
        })
    }

    /// Convenience wrapper around [`mmd_squared_and_grad`].
    pub fn mmd_squared_and_grad(
        x: &[f64],
        n_x: usize,
        y: &[f64],
        n_y: usize,
        d: usize,
        kernel: &KernelKind,
    ) -> (f64, Vec<f64>) {
        mmd_squared_and_grad(x, n_x, y, n_y, d, kernel)
    }

    /// Convenience wrapper around [`mmd_flow_step`].
    #[allow(clippy::too_many_arguments)]
    pub fn mmd_flow_step(
        particles: &mut [f64],
        n_x: usize,
        target: &[f64],
        n_y: usize,
        d: usize,
        kernel: &KernelKind,
        lr: f64,
        noise_std: f64,
        seed: u64,
    ) -> f64 {
        mmd_flow_step(particles, n_x, target, n_y, d, kernel, lr, noise_std, seed)
    }

    /// Execute one flow step (advancing internal deterministic noise seed) and return updated `MMD^2`.
    pub fn step(
        &mut self,
        particles: &mut [f64],
        n_x: usize,
        target: &[f64],
        n_y: usize,
        d: usize,
    ) -> f64 {
        let step_seed = self
            .seed
            .wrapping_add(self.step_index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        self.step_index = self.step_index.wrapping_add(1);
        mmd_flow_step(
            particles,
            n_x,
            target,
            n_y,
            d,
            &self.kernel,
            self.lr,
            self.noise_std,
            step_seed,
        )
    }

    /// Run `steps` iterations of noise-injected MMD gradient flow, returning the `MMD^2` history.
    pub fn run(
        &mut self,
        particles: &mut [f64],
        n_x: usize,
        target: &[f64],
        n_y: usize,
        d: usize,
        steps: usize,
    ) -> Vec<f64> {
        let mut history = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mmd2 = self.step(particles, n_x, target, n_y, d);
            history.push(mmd2);
        }
        history
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Fit an ordinary linear ridge regression baseline `y_hat = W x + b` for comparison.
    fn fit_linear_ridge_baseline(
        x_src: &[f64],
        y_tgt: &[f64],
        n: usize,
        d_x: usize,
        d_y: usize,
        ridge: f64,
    ) -> Vec<f64> {
        let p = d_x + 1; // augmented with bias 1.0
        let mut xtx = vec![0.0_f64; p * p];
        let mut xty = vec![0.0_f64; p * d_y];
        let mut feat = vec![0.0_f64; p];
        for i in 0..n {
            feat[..d_x].copy_from_slice(&x_src[i * d_x..(i + 1) * d_x]);
            feat[d_x] = 1.0;
            let yi = &y_tgt[i * d_y..(i + 1) * d_y];
            for a in 0..p {
                for b in 0..p {
                    xtx[a * p + b] += feat[a] * feat[b];
                }
                for c in 0..d_y {
                    xty[a * d_y + c] += feat[a] * yi[c];
                }
            }
        }
        for a in 0..p {
            xtx[a * p + a] += ridge;
        }
        let l = cholesky_factor(&xtx, p).unwrap();
        cholesky_solve_multi(&l, &xty, p, d_y) // [p × d_y]
    }

    fn eval_linear_ridge(w: &[f64], x: &[f64], d_x: usize, d_y: usize) -> Vec<f64> {
        let mut out = vec![0.0_f64; d_y];
        for j in 0..d_y {
            let mut s = w[d_x * d_y + j]; // bias
            for a in 0..d_x {
                s += x[a] * w[a * d_y + j];
            }
            out[j] = s;
        }
        out
    }

    /// Strongly nonlinear damped pendulum transition map (RK4 step).
    fn pendulum_step(state: [f64; 2], dt: f64) -> [f64; 2] {
        let deriv = |s: [f64; 2]| -> [f64; 2] {
            let theta = s[0];
            let omega = s[1];
            [omega, -2.5 * theta.sin() - 0.15 * omega]
        };
        let k1 = deriv(state);
        let s2 = [state[0] + 0.5 * dt * k1[0], state[1] + 0.5 * dt * k1[1]];
        let k2 = deriv(s2);
        let s3 = [state[0] + 0.5 * dt * k2[0], state[1] + 0.5 * dt * k2[1]];
        let k3 = deriv(s3);
        let s4 = [state[0] + dt * k3[0], state[1] + dt * k3[1]];
        let k4 = deriv(s4);
        [
            state[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            state[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        ]
    }

    #[test]
    fn test_kernel_cme_beats_linear_ridge_on_nonlinear_pendulum() {
        let mut rng = SplitMix64::new(101);
        let n_train = 180;
        let n_test = 60;
        let dt = 0.45; // large step so sin(theta) nonlinearity is strong across [-pi, pi]

        let mut x_train = Vec::with_capacity(n_train * 2);
        let mut y_train = Vec::with_capacity(n_train * 2);
        for _ in 0..n_train {
            let th = (2.0 * rng.next_f64() - 1.0) * std::f64::consts::PI;
            let om = (2.0 * rng.next_f64() - 1.0) * 2.5;
            let nxt = pendulum_step([th, om], dt);
            x_train.extend_from_slice(&[th, om]);
            y_train.extend_from_slice(&nxt);
        }

        let mut x_test = Vec::with_capacity(n_test * 2);
        let mut y_test = Vec::with_capacity(n_test * 2);
        for _ in 0..n_test {
            let th = (2.0 * rng.next_f64() - 1.0) * (0.9 * std::f64::consts::PI);
            let om = (2.0 * rng.next_f64() - 1.0) * 2.0;
            let nxt = pendulum_step([th, om], dt);
            x_test.extend_from_slice(&[th, om]);
            y_test.extend_from_slice(&nxt);
        }

        let gamma = median_heuristic_gamma(&x_train, n_train, 2);
        assert!(gamma > 0.0 && gamma.is_finite());

        let cme = KernelCmePredictor::fit(
            &x_train,
            &y_train,
            n_train,
            2,
            2,
            KernelKind::Rbf { gamma },
            1e-5,
            None,
        )
        .unwrap();
        assert!(!cme.is_nystrom());
        assert_eq!(cme.num_centers(), n_train);

        let w_lin = fit_linear_ridge_baseline(&x_train, &y_train, n_train, 2, 2, 1e-5);

        let cme_preds = cme.predict_batch(&x_test, n_test);
        let mut mse_cme = 0.0_f64;
        let mut mse_lin = 0.0_f64;
        for i in 0..n_test {
            let xi = &x_test[i * 2..(i + 1) * 2];
            let yi = &y_test[i * 2..(i + 1) * 2];
            let pc = &cme_preds[i * 2..(i + 1) * 2];
            let pl = eval_linear_ridge(&w_lin, xi, 2, 2);
            mse_cme += sq_dist(pc, yi);
            mse_lin += sq_dist(&pl, yi);
        }
        mse_cme /= (n_test * 2) as f64;
        mse_lin /= (n_test * 2) as f64;

        assert!(
            mse_cme * 20.0 < mse_lin,
            "CME MSE ({mse_cme:.3e}) should beat linear ridge ({mse_lin:.3e}) by >20x"
        );

        // Verify rollout tracks multi-step nonlinear pendulum dynamics
        let z0 = [1.8_f64, 0.2_f64];
        let rollout = cme.rollout(&z0, 5);
        assert_eq!(rollout.len(), 5);
        let mut truth = z0;
        for (step, pred) in rollout.iter().enumerate() {
            truth = pendulum_step(truth, dt);
            let err = sq_dist(pred, &truth).sqrt();
            assert!(
                err < 0.15,
                "rollout step {step} error = {err:.4} (pred={pred:?}, truth={truth:?})"
            );
        }
    }

    #[test]
    fn test_nystrom_woodbury_matches_exact_cme_on_smooth_kernel() {
        let mut rng = SplitMix64::new(303);
        let n = 140;
        let d_x = 2;
        let d_y = 2;

        let mut x = Vec::with_capacity(n * d_x);
        let mut y = Vec::with_capacity(n * d_y);
        for _ in 0..n {
            let a = (2.0 * rng.next_f64() - 1.0) * 1.2;
            let b = (2.0 * rng.next_f64() - 1.0) * 1.2;
            x.extend_from_slice(&[a, b]);
            y.push((a * b).sin() + 0.5 * b.cos());
            y.push(a * a - 0.7 * b + 0.3 * (a + b).sin());
        }

        // Smooth 2D RBF kernel whose 140×140 Gram matrix has rapidly decaying spectrum
        // (numerical rank << 48), so rank-48 pivoted-Cholesky Nyström Woodbury matches exact CME
        let kernel = KernelKind::Rbf { gamma: 0.25 };
        let ridge = 1e-3;

        let exact =
            KernelCmePredictor::fit(&x, &y, n, d_x, d_y, kernel.clone(), ridge, None).unwrap();
        let nystrom =
            KernelCmePredictor::fit(&x, &y, n, d_x, d_y, kernel, ridge, Some(48)).unwrap();
        assert!(!exact.is_nystrom());
        assert!(nystrom.is_nystrom());
        assert!(nystrom.num_centers() <= 48);

        let mut max_diff = 0.0_f64;
        for _ in 0..30 {
            let q = [
                (2.0 * rng.next_f64() - 1.0) * 1.1,
                (2.0 * rng.next_f64() - 1.0) * 1.1,
            ];
            let pe = exact.predict(&q);
            let pn = nystrom.predict(&q);
            for (u, v) in pe.iter().zip(pn.iter()) {
                max_diff = max_diff.max((u - v).abs());
            }
        }
        assert!(
            max_diff < 1e-6,
            "Nystrom Woodbury vs exact CME max discrepancy = {max_diff:.3e}"
        );

        // Also test automatic Nyström trigger for N > 256 (max_nystrom_rank = None)
        let n_large = 280;
        let mut xl = Vec::with_capacity(n_large * 2);
        let mut yl = Vec::with_capacity(n_large);
        for _ in 0..n_large {
            let a = (2.0 * rng.next_f64() - 1.0) * 1.5;
            let b = (2.0 * rng.next_f64() - 1.0) * 1.5;
            xl.extend_from_slice(&[a, b]);
            yl.push((a + b).cos() * (-0.2 * (a * a + b * b)).exp());
        }
        let auto_nys = KernelCmePredictor::fit(
            &xl,
            &yl,
            n_large,
            2,
            1,
            KernelKind::Rbf { gamma: 0.3 },
            1e-4,
            None,
        )
        .unwrap();
        assert!(auto_nys.is_nystrom());
        assert!(auto_nys.num_centers() <= 256);
        let pred = auto_nys.predict(&[0.3, -0.4])[0];
        let truth = (0.3_f64 - 0.4).cos() * (-0.2_f64 * (0.09 + 0.16)).exp();
        assert!(
            (pred - truth).abs() < 1e-3,
            "auto Nystrom prediction {pred} vs truth {truth}"
        );
    }

    #[test]
    fn test_mmd_squared_grad_finite_difference_rbf_and_imq() {
        let mut rng = SplitMix64::new(777);
        let n_x = 7;
        let n_y = 9;
        let d = 3;
        let x: Vec<f64> = (0..n_x * d).map(|_| rng.next_normal()).collect();
        let y: Vec<f64> = (0..n_y * d).map(|_| 0.8 * rng.next_normal() + 0.5).collect();

        let kernels = [
            KernelKind::Rbf { gamma: 0.6 },
            KernelKind::MultiScaleImq {
                scales: vec![0.5, 1.0, 2.5],
            },
        ];

        let eps = 1e-6;
        for kernel in &kernels {
            let (mmd2, grad) = mmd_squared_and_grad(&x, n_x, &y, n_y, d, kernel);
            assert!(mmd2 >= 0.0 && mmd2.is_finite());
            assert_eq!(grad.len(), n_x * d);

            let mut max_err = 0.0_f64;
            let mut x_pert = x.clone();
            for idx in 0..(n_x * d) {
                let orig = x_pert[idx];
                x_pert[idx] = orig + eps;
                let (fp, _) = mmd_squared_and_grad(&x_pert, n_x, &y, n_y, d, kernel);
                x_pert[idx] = orig - eps;
                let (fm, _) = mmd_squared_and_grad(&x_pert, n_x, &y, n_y, d, kernel);
                x_pert[idx] = orig;

                let fd = (fp - fm) / (2.0 * eps);
                let err = (grad[idx] - fd).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 1e-6,
                "MMD gradient finite-difference error for {kernel:?} = {max_err:.3e}"
            );
        }

        // Identical distributions must have exact MMD^2 == 0 and zero gradient
        let (mmd_zero, grad_zero) = mmd_squared_and_grad(&x, n_x, &x, n_x, d, &kernels[1]);
        assert!(mmd_zero < 1e-13, "self MMD^2 = {mmd_zero:.3e}");
        let max_g = grad_zero
            .iter()
            .map(|g| g.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_g < 1e-13, "self MMD grad max = {max_g:.3e}");
    }

    #[test]
    fn test_mmd_gradient_flow_transports_gaussian_to_circular_ring() {
        let mut rng = SplitMix64::new(4242);
        let n_x = 48;
        let n_y = 64;
        let d = 2;

        // Initial particles: isotropic Gaussian centered at origin (std = 0.4)
        let mut particles = Vec::with_capacity(n_x * d);
        for _ in 0..n_x {
            particles.push(0.4 * rng.next_normal());
            particles.push(0.4 * rng.next_normal());
        }

        // Non-Gaussian target: circular ring of radius R = 2.0
        let radius = 2.0_f64;
        let mut target = Vec::with_capacity(n_y * d);
        for i in 0..n_y {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n_y as f64);
            target.push(radius * theta.cos());
            target.push(radius * theta.sin());
        }

        let kernel = KernelKind::MultiScaleImq {
            scales: vec![0.5, 1.0, 2.0, 4.0],
        };

        let (mmd_init, _) = mmd_squared_and_grad(&particles, n_x, &target, n_y, d, &kernel);
        assert!(mmd_init > 0.1, "initial MMD^2 = {mmd_init}");

        let mut flow = MmdGradientFlow::new(kernel.clone(), 0.35, 0.05, 99).unwrap();
        // Phase 1: noise-injected transport to expand out of origin onto ring
        flow.run(&mut particles, n_x, &target, n_y, d, 120);
        // Phase 2: anneal noise to settle sharply on the ring
        flow.noise_std = 0.0;
        let tail = flow.run(&mut particles, n_x, &target, n_y, d, 80);
        let mmd_final = *tail.last().unwrap();

        let reduction = mmd_init / mmd_final.max(1e-15);
        assert!(
            reduction > 20.0,
            "MMD^2 reduction = {reduction:.1}x (init={mmd_init:.4e}, final={mmd_final:.4e}), expected > 20x"
        );

        // Verify particles actually moved onto the ring of radius ~2.0
        let mean_radius: f64 = (0..n_x)
            .map(|i| particles[i * 2].hypot(particles[i * 2 + 1]))
            .sum::<f64>()
            / (n_x as f64);
        assert!(
            (mean_radius - radius).abs() < 0.25,
            "mean particle radius = {mean_radius:.3}, expected ~{radius}"
        );
    }
}
