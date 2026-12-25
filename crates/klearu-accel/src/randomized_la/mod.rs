//! System AC: Randomly Pivoted Cholesky (`RPCholesky`, Chen–Epperly–Tropp–Webber 2023/2025)
//! & Single-Pass Streaming `SketchySVD` (Tropp–Yurtsever–Udell–Cevher 2019).
//!
//! Provides two foundational randomized numerical linear algebra engines without external crates:
//!
//! 1. **Matrix-free `RPCholesky`**: constructs a rank-$k$ PSD Nyström approximation
//!    $A \approx F F^T$ ($F \in \mathbb{R}^{n \times k}$) by evaluating only the initial diagonal
//!    and $k$ adaptively sampled columns, paired with an exact $O(n k^2 + k^3)$ Woodbury kernel
//!    ridge solver ([`nystrom_solve_rpcholesky`]).
//! 2. **Single-pass streaming `SketchySVD`**: maintains three linear sketches
//!    $(Y = A\Omega_R,\; W = A^T\Omega_L,\; Z = \Phi_L A \Phi_R^T)$ under arbitrary rank-1,
//!    row-by-row, or dense additive updates without ever materializing $A$, supporting Gaussian,
//!    Rademacher, and FWHT-based Subsampled Randomized Hadamard Transform (`SRHT`) test maps.

use serde::{Deserialize, Serialize};

/// Deterministic SplitMix64 PRNG for reproducible randomized linear algebra.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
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
    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_f64_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) + 1) as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos()
    }

    #[inline]
    fn next_rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }
}

// ===========================================================================
// Part 1: Randomly Pivoted Cholesky (RPCholesky) & Woodbury Nyström Solver
// ===========================================================================

/// Low-rank PSD approximation $A \approx F F^T$ produced by Randomly Pivoted Cholesky.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpCholeskyResult {
    /// Low-rank factor $F \in \mathbb{R}^{n \times \text{rank}}$ stored in row-major order.
    pub factor_f: Vec<f64>,
    /// Matrix dimension $n$.
    pub n: usize,
    /// Achieved approximation rank $k \le \text{max\_rank}$.
    pub rank: usize,
    /// Ordered sequence of sampled pivot indices $s_0, \dots, s_{k-1}$.
    pub pivots: Vec<usize>,
    /// Remaining Schur-complement residual trace $\operatorname{tr}(A - F F^T)$.
    pub residual_trace: f64,
    /// Original matrix trace $\operatorname{tr}(A)$.
    pub initial_trace: f64,
}

/// Matrix-free Randomly Pivoted Cholesky (`RPCholesky`, Chen–Epperly–Tropp–Webber 2023/2025).
///
/// Never materializes the full $n \times n$ PSD matrix $A$: queries `diag_fn(i)` once per index
/// ($n$ calls) and `col_fn(s)` only for the $k \le \text{max\_rank}$ adaptively sampled pivots,
/// sampling pivot $s$ with probability proportional to the current Schur-complement diagonal
/// $d_i / \sum_j d_j$.
pub fn rp_cholesky_matrix_free<FDiag, FCol>(
    n: usize,
    max_rank: usize,
    rel_trace_tol: f64,
    seed: u64,
    diag_fn: FDiag,
    col_fn: FCol,
) -> RpCholeskyResult
where
    FDiag: Fn(usize) -> f64,
    FCol: Fn(usize) -> Vec<f64>,
{
    let mut d: Vec<f64> = (0..n).map(|i| diag_fn(i).max(0.0)).collect();
    let initial_trace: f64 = d.iter().sum();
    if n == 0 || max_rank == 0 || initial_trace <= 0.0 {
        return RpCholeskyResult {
            factor_f: Vec::new(),
            n,
            rank: 0,
            pivots: Vec::new(),
            residual_trace: initial_trace,
            initial_trace,
        };
    }

    let mut rng = SplitMix64::new(seed);
    let cap = max_rank.min(n);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(cap);
    let mut pivots: Vec<usize> = Vec::with_capacity(cap);
    let trace_stop = (rel_trace_tol.max(0.0) * initial_trace).max(1e-15 * initial_trace);

    for _ in 0..cap {
        let cur_trace: f64 = d.iter().sum();
        if cur_trace <= trace_stop {
            break;
        }

        // Sample pivot s with probability d[s] / cur_trace
        let threshold = rng.next_f64_unit() * cur_trace;
        let mut accum = 0.0_f64;
        let mut pivot = n;
        let mut last_pos = n;
        for (i, &di) in d.iter().enumerate() {
            if di > 0.0 {
                last_pos = i;
                accum += di;
                if accum >= threshold {
                    pivot = i;
                    break;
                }
            }
        }
        if pivot == n {
            if last_pos == n {
                break;
            }
            pivot = last_pos;
        }
        if d[pivot] <= 0.0 {
            break;
        }

        // Evaluate column A[:, pivot] and subtract previous rank-1 projections
        let mut g = col_fn(pivot);
        assert_eq!(g.len(), n, "col_fn must return a vector of length n");
        for prev_col in &cols {
            let f_sp = prev_col[pivot];
            if f_sp != 0.0 {
                for i in 0..n {
                    g[i] -= prev_col[i] * f_sp;
                }
            }
        }

        let pivot_val = g[pivot];
        if pivot_val <= 1e-15 * (initial_trace / (n as f64)) {
            d[pivot] = 0.0;
            continue;
        }

        let inv_sqrt = 1.0 / pivot_val.sqrt();
        for i in 0..n {
            g[i] *= inv_sqrt;
            d[i] = (d[i] - g[i] * g[i]).max(0.0);
        }
        d[pivot] = 0.0;

        cols.push(g);
        pivots.push(pivot);
    }

    let rank = cols.len();
    let residual_trace: f64 = d.iter().sum();

    // Pack column list into row-major [n, rank]
    let mut factor_f = vec![0.0_f64; n * rank];
    for r in 0..rank {
        let col = &cols[r];
        for i in 0..n {
            factor_f[i * rank + r] = col[i];
        }
    }

    RpCholeskyResult {
        factor_f,
        n,
        rank,
        pivots,
        residual_trace,
        initial_trace,
    }
}

/// Dense convenience wrapper for [`rp_cholesky_matrix_free`] on a symmetric PSD matrix `a`
/// (row-major `[n, n]`).
pub fn rp_cholesky_dense(
    a: &[f64],
    n: usize,
    max_rank: usize,
    rel_trace_tol: f64,
    seed: u64,
) -> RpCholeskyResult {
    assert_eq!(a.len(), n * n, "dense PSD matrix must have length n * n");
    rp_cholesky_matrix_free(
        n,
        max_rank,
        rel_trace_tol,
        seed,
        |i| a[i * n + i],
        |s| (0..n).map(|i| a[i * n + s]).collect(),
    )
}

/// Matrix-free RBF kernel `RPCholesky` for $K_{ij} = \exp(-\gamma \|x_i - x_j\|_2^2)$ over `n`
/// points in $\mathbb{R}^d$ (`points` row-major `[n, d]`).
pub fn rp_cholesky_rbf_kernel(
    points: &[f64],
    n: usize,
    d: usize,
    gamma: f64,
    max_rank: usize,
    rel_trace_tol: f64,
    seed: u64,
) -> RpCholeskyResult {
    assert_eq!(points.len(), n * d, "points length must equal n * d");
    assert!(gamma >= 0.0 && gamma.is_finite(), "gamma must be non-negative");
    rp_cholesky_matrix_free(
        n,
        max_rank,
        rel_trace_tol,
        seed,
        |_| 1.0,
        |s| {
            let xs = &points[s * d..(s + 1) * d];
            let mut col = vec![0.0_f64; n];
            for i in 0..n {
                let xi = &points[i * d..(i + 1) * d];
                let mut dist_sq = 0.0_f64;
                for c in 0..d {
                    let diff = xi[c] - xs[c];
                    dist_sq += diff * diff;
                }
                col[i] = (-gamma * dist_sq).exp();
            }
            col
        },
    )
}

/// Exact $O(n k^2 + k^3)$ Woodbury kernel ridge solve $(F F^T + \lambda I_n)^{-1} y$
/// using the RPCholesky factor $F \in \mathbb{R}^{n \times k}$ (row-major):
///
/// $$(F F^T + \lambda I_n)^{-1} y = \frac{1}{\lambda} \left(y - F (\lambda I_k + F^T F)^{-1} F^T y\right)$$
pub fn nystrom_solve_rpcholesky(
    f: &[f64],
    n: usize,
    k: usize,
    lambda: f64,
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    if f.len() != n * k {
        return Err("factor f length must equal n * k".into());
    }
    if rhs.len() != n {
        return Err("rhs length must equal n".into());
    }
    if lambda <= 0.0 || !lambda.is_finite() {
        return Err("lambda must be strictly positive and finite".into());
    }

    let inv_lambda = 1.0 / lambda;
    if k == 0 {
        return Ok(rhs.iter().map(|&y| y * inv_lambda).collect());
    }

    // M = lambda * I_k + F^T F  (k x k SPD)
    let mut m = vec![0.0_f64; k * k];
    for r in 0..k {
        m[r * k + r] = lambda;
    }
    let mut fty = vec![0.0_f64; k];

    for i in 0..n {
        let f_row = &f[i * k..(i + 1) * k];
        let yi = rhs[i];
        for r in 0..k {
            let fir = f_row[r];
            fty[r] += fir * yi;
            let m_row = &mut m[r * k..(r + 1) * k];
            for c in r..k {
                m_row[c] += fir * f_row[c];
            }
        }
    }
    for r in 0..k {
        for c in (r + 1)..k {
            m[c * k + r] = m[r * k + c];
        }
    }

    // Cholesky factorization M = L L^T
    let mut l = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = m[i * k + j];
            for t in 0..j {
                sum -= l[i * k + t] * l[j * k + t];
            }
            if i == j {
                if sum <= 0.0 {
                    return Err("Woodbury inner matrix not positive definite".into());
                }
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }

    // Forward substitution L z = fty
    let mut z = vec![0.0_f64; k];
    for i in 0..k {
        let mut sum = fty[i];
        for t in 0..i {
            sum -= l[i * k + t] * z[t];
        }
        z[i] = sum / l[i * k + i];
    }

    // Backward substitution L^T w = z
    let mut w = vec![0.0_f64; k];
    for i in (0..k).rev() {
        let mut sum = z[i];
        for t in (i + 1)..k {
            sum -= l[t * k + i] * w[t];
        }
        w[i] = sum / l[i * k + i];
    }

    // x = (y - F w) / lambda
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        let f_row = &f[i * k..(i + 1) * k];
        let mut fw = 0.0_f64;
        for r in 0..k {
            fw += f_row[r] * w[r];
        }
        x[i] = (rhs[i] - fw) * inv_lambda;
    }
    Ok(x)
}

// ===========================================================================
// Part 2: FWHT / SRHT & Single-Pass Streaming SketchySVD (Tropp et al. 2019)
// ===========================================================================

/// In-place orthonormal Fast Walsh–Hadamard Transform ($x \leftarrow H x / \sqrt{N}$) in
/// $O(N \log N)$ time for power-of-two length `x.len()`.
pub fn fwht_inplace(x: &mut [f64]) {
    let n = x.len();
    assert!(
        n > 0 && n.is_power_of_two(),
        "fwht_inplace requires a power-of-two non-zero length, got {n}"
    );
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        let mut i = 0;
        while i < n {
            for j in i..(i + h) {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let scale = 1.0 / (n as f64).sqrt();
    for val in x.iter_mut() {
        *val *= scale;
    }
}

/// Family of randomized test matrices used by [`SketchySvdState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SketchMapKind {
    /// Scaled i.i.d. standard Gaussian entries $\mathcal{N}(0, 1 / \sqrt{d_{\text{sketch}}})$.
    Gaussian,
    /// Scaled i.i.d. Rademacher entries $\pm 1 / \sqrt{d_{\text{sketch}}}$.
    Rademacher,
    /// Subsampled Randomized Hadamard Transform (`SRHT`) constructed via [`fwht_inplace`].
    Srht,
}

/// Reconstructed thin SVD $A \approx U \operatorname{diag}(s) V^T$ produced by
/// [`SketchySvdState::reconstruct_svd`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchySvdResult {
    /// Left singular vectors $U \in \mathbb{R}^{m \times \text{rank}}$ (row-major).
    pub u: Vec<f64>,
    /// Descending singular values $s_0 \ge s_1 \ge \dots \ge s_{\text{rank}-1} \ge 0$.
    pub s: Vec<f64>,
    /// Right singular vectors transposed $V^T \in \mathbb{R}^{\text{rank} \times n}$ (row-major).
    pub vt: Vec<f64>,
    /// Matrix row count $m$.
    pub m: usize,
    /// Matrix column count $n$.
    pub n: usize,
    /// Effective reconstructed rank $r \le \text{target\_rank}$.
    pub rank: usize,
}

impl SketchySvdResult {
    /// Materializes the dense low-rank approximation $\hat{A} = U \operatorname{diag}(s) V^T$
    /// (row-major `[m, n]`).
    pub fn reconstruct_dense(&self) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.m * self.n];
        for i in 0..self.m {
            let u_row = &self.u[i * self.rank..(i + 1) * self.rank];
            let out_row = &mut out[i * self.n..(i + 1) * self.n];
            for r in 0..self.rank {
                let us = u_row[r] * self.s[r];
                if us == 0.0 {
                    continue;
                }
                let vt_row = &self.vt[r * self.n..(r + 1) * self.n];
                for j in 0..self.n {
                    out_row[j] += us * vt_row[j];
                }
            }
        }
        out
    }
}

/// Single-pass streaming `SketchySVD` state (Tropp, Yurtsever, Udell & Cevher 2019).
///
/// Maintains the three linear sketches:
/// - Range sketch $Y = A \Omega_R \in \mathbb{R}^{m \times k}$
/// - Co-range sketch $W = A^T \Omega_L \in \mathbb{R}^{n \times k}$
/// - Core sketch $Z = \Phi_L A \Phi_R^T \in \mathbb{R}^{s \times s}$
///
/// under arbitrary linear streaming updates without storing $A$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchySvdState {
    /// Number of rows $m$.
    pub m: usize,
    /// Number of columns $n$.
    pub n: usize,
    /// Target output rank $r$.
    pub rank: usize,
    /// Range / co-range sketch width $k \ge r$.
    pub k_range: usize,
    /// Core sketch width $s \ge k$.
    pub s_core: usize,
    /// Right range test matrix $\Omega_R \in \mathbb{R}^{n \times k}$ (row-major).
    pub omega_r: Vec<f64>,
    /// Left co-range test matrix $\Omega_L \in \mathbb{R}^{m \times k}$ (row-major).
    pub omega_l: Vec<f64>,
    /// Left core test matrix $\Phi_L \in \mathbb{R}^{s \times m}$ (row-major).
    pub phi_l: Vec<f64>,
    /// Right core test matrix $\Phi_R \in \mathbb{R}^{s \times n}$ (row-major).
    pub phi_r: Vec<f64>,
    /// Range sketch $Y = A \Omega_R \in \mathbb{R}^{m \times k}$ (row-major).
    pub y_sketch: Vec<f64>,
    /// Co-range sketch $W = A^T \Omega_L \in \mathbb{R}^{n \times k}$ (row-major).
    pub w_sketch: Vec<f64>,
    /// Core sketch $Z = \Phi_L A \Phi_R^T \in \mathbb{R}^{s \times s}$ (row-major).
    pub z_sketch: Vec<f64>,
}

/// Generates a sketch map matrix of shape `[out_dim, in_dim]` (row-major) for the requested family.
fn build_sketch_matrix(
    out_dim: usize,
    in_dim: usize,
    kind: SketchMapKind,
    rng: &mut SplitMix64,
) -> Vec<f64> {
    let mut mat = vec![0.0_f64; out_dim * in_dim];
    match kind {
        SketchMapKind::Gaussian => {
            let scale = 1.0 / (out_dim as f64).sqrt();
            for v in &mut mat {
                *v = rng.next_normal() * scale;
            }
        }
        SketchMapKind::Rademacher => {
            let scale = 1.0 / (out_dim as f64).sqrt();
            for v in &mut mat {
                *v = rng.next_rademacher() * scale;
            }
        }
        SketchMapKind::Srht => {
            let dim_pad = in_dim.next_power_of_two();
            let signs: Vec<f64> = (0..dim_pad).map(|_| rng.next_rademacher()).collect();
            let mut perm: Vec<usize> = (0..dim_pad).collect();
            for i in (1..dim_pad).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let scale = ((dim_pad as f64) / (out_dim as f64)).sqrt();
            let mut basis = vec![0.0_f64; dim_pad];
            for r in 0..out_dim {
                if r < dim_pad {
                    basis.fill(0.0);
                    basis[perm[r]] = 1.0;
                    fwht_inplace(&mut basis);
                    let row = &mut mat[r * in_dim..(r + 1) * in_dim];
                    for j in 0..in_dim {
                        row[j] = scale * basis[j] * signs[j];
                    }
                } else {
                    // If out_dim exceeds dim_pad, fill extra rows with scaled Rademacher
                    let r_scale = 1.0 / (out_dim as f64).sqrt();
                    let row = &mut mat[r * in_dim..(r + 1) * in_dim];
                    for v in row.iter_mut() {
                        *v = rng.next_rademacher() * r_scale;
                    }
                }
            }
        }
    }
    mat
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut t = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = a[r * cols + c];
        }
    }
    t
}

impl SketchySvdState {
    /// Creates a new streaming `SketchySVD` state using deterministic Gaussian test matrices.
    pub fn new(
        m: usize,
        n: usize,
        rank: usize,
        k_range: usize,
        s_core: usize,
        seed: u64,
    ) -> Self {
        Self::new_with_kind(m, n, rank, k_range, s_core, SketchMapKind::Gaussian, seed)
    }

    /// Creates a new streaming `SketchySVD` state with an explicit [`SketchMapKind`]
    /// (`Gaussian`, `Rademacher`, or `Srht`).
    pub fn new_with_kind(
        m: usize,
        n: usize,
        rank: usize,
        k_range: usize,
        s_core: usize,
        kind: SketchMapKind,
        seed: u64,
    ) -> Self {
        assert!(m > 0 && n > 0, "matrix dimensions must be positive");
        assert!(rank > 0, "target rank must be positive");
        let k_eff = k_range.max(rank).min(m.min(n));
        let s_eff = s_core.max(k_eff);

        let mut rng = SplitMix64::new(seed);
        // Build [k, n] then transpose -> Omega_R [n, k]
        let omega_r_t = build_sketch_matrix(k_eff, n, kind, &mut rng);
        let omega_r = transpose(&omega_r_t, k_eff, n);
        // Build [k, m] then transpose -> Omega_L [m, k]
        let omega_l_t = build_sketch_matrix(k_eff, m, kind, &mut rng);
        let omega_l = transpose(&omega_l_t, k_eff, m);
        // Core maps: Phi_L [s, m], Phi_R [s, n]
        let phi_l = build_sketch_matrix(s_eff, m, kind, &mut rng);
        let phi_r = build_sketch_matrix(s_eff, n, kind, &mut rng);

        Self {
            m,
            n,
            rank: rank.min(m.min(n)),
            k_range: k_eff,
            s_core: s_eff,
            omega_r,
            omega_l,
            phi_l,
            phi_r,
            y_sketch: vec![0.0_f64; m * k_eff],
            w_sketch: vec![0.0_f64; n * k_eff],
            z_sketch: vec![0.0_f64; s_eff * s_eff],
        }
    }

    /// Applies an additive rank-1 linear update $A \leftarrow A + \alpha u v^T$ directly to all
    /// three sketches without materializing $A$.
    pub fn update_rank1(&mut self, u: &[f64], v: &[f64], alpha: f64) {
        assert_eq!(u.len(), self.m, "u length must equal m");
        assert_eq!(v.len(), self.n, "v length must equal n");
        if alpha == 0.0 {
            return;
        }
        let k = self.k_range;
        let s = self.s_core;

        // vt_omega_r = v^T * Omega_R  (length k)
        let mut vt_or = vec![0.0_f64; k];
        for j in 0..self.n {
            let vj = v[j];
            if vj == 0.0 {
                continue;
            }
            let row = &self.omega_r[j * k..(j + 1) * k];
            for c in 0..k {
                vt_or[c] += vj * row[c];
            }
        }
        // Y += alpha * u * vt_or^T
        for i in 0..self.m {
            let aui = alpha * u[i];
            if aui == 0.0 {
                continue;
            }
            let y_row = &mut self.y_sketch[i * k..(i + 1) * k];
            for c in 0..k {
                y_row[c] += aui * vt_or[c];
            }
        }

        // ut_omega_l = u^T * Omega_L  (length k)
        let mut ut_ol = vec![0.0_f64; k];
        for i in 0..self.m {
            let ui = u[i];
            if ui == 0.0 {
                continue;
            }
            let row = &self.omega_l[i * k..(i + 1) * k];
            for c in 0..k {
                ut_ol[c] += ui * row[c];
            }
        }
        // W += alpha * v * ut_ol^T
        for j in 0..self.n {
            let avj = alpha * v[j];
            if avj == 0.0 {
                continue;
            }
            let w_row = &mut self.w_sketch[j * k..(j + 1) * k];
            for c in 0..k {
                w_row[c] += avj * ut_ol[c];
            }
        }

        // a_vec = Phi_L * u (len s),  b_vec = Phi_R * v (len s)
        let mut a_vec = vec![0.0_f64; s];
        for p in 0..s {
            let pl_row = &self.phi_l[p * self.m..(p + 1) * self.m];
            let mut acc = 0.0_f64;
            for i in 0..self.m {
                acc += pl_row[i] * u[i];
            }
            a_vec[p] = alpha * acc;
        }
        let mut b_vec = vec![0.0_f64; s];
        for q in 0..s {
            let pr_row = &self.phi_r[q * self.n..(q + 1) * self.n];
            let mut acc = 0.0_f64;
            for j in 0..self.n {
                acc += pr_row[j] * v[j];
            }
            b_vec[q] = acc;
        }
        // Z += a_vec * b_vec^T
        for p in 0..s {
            let ap = a_vec[p];
            if ap == 0.0 {
                continue;
            }
            let z_row = &mut self.z_sketch[p * s..(p + 1) * s];
            for q in 0..s {
                z_row[q] += ap * b_vec[q];
            }
        }
    }

    /// Streams a single additive row update $A[\text{row\_idx}, :] \mathrel{+}= \text{row\_vals}$
    /// in $O(n(k + s) + s^2)$ time.
    pub fn update_row(&mut self, row_idx: usize, row_vals: &[f64]) {
        assert!(row_idx < self.m, "row_idx out of bounds");
        assert_eq!(row_vals.len(), self.n, "row_vals length must equal n");
        let k = self.k_range;
        let s = self.s_core;

        // Y[row_idx, :] += row_vals^T * Omega_R
        let y_row = &mut self.y_sketch[row_idx * k..(row_idx + 1) * k];
        for j in 0..self.n {
            let rv = row_vals[j];
            if rv == 0.0 {
                continue;
            }
            let or_row = &self.omega_r[j * k..(j + 1) * k];
            for c in 0..k {
                y_row[c] += rv * or_row[c];
            }
        }

        // W[j, :] += row_vals[j] * Omega_L[row_idx, :]
        let ol_row = &self.omega_l[row_idx * k..(row_idx + 1) * k];
        for j in 0..self.n {
            let rv = row_vals[j];
            if rv == 0.0 {
                continue;
            }
            let w_row = &mut self.w_sketch[j * k..(j + 1) * k];
            for c in 0..k {
                w_row[c] += rv * ol_row[c];
            }
        }

        // b_vec = Phi_R * row_vals (len s)
        let mut b_vec = vec![0.0_f64; s];
        for q in 0..s {
            let pr_row = &self.phi_r[q * self.n..(q + 1) * self.n];
            let mut acc = 0.0_f64;
            for j in 0..self.n {
                acc += pr_row[j] * row_vals[j];
            }
            b_vec[q] = acc;
        }

        // Z[p, q] += Phi_L[p, row_idx] * b_vec[q]
        for p in 0..s {
            let phi_pr = self.phi_l[p * self.m + row_idx];
            if phi_pr == 0.0 {
                continue;
            }
            let z_row = &mut self.z_sketch[p * s..(p + 1) * s];
            for q in 0..s {
                z_row[q] += phi_pr * b_vec[q];
            }
        }
    }

    /// Streams an entire dense matrix `a` (row-major `[m, n]`) into the sketches.
    pub fn update_dense(&mut self, a: &[f64]) {
        assert_eq!(a.len(), self.m * self.n, "dense matrix length must equal m * n");
        for i in 0..self.m {
            self.update_row(i, &a[i * self.n..(i + 1) * self.n]);
        }
    }

    /// Reconstructs the truncated thin SVD $A \approx U \operatorname{diag}(s) V^T$ from the
    /// three sketches $(Y, W, Z)$ via Tropp et al. (2019) Section 4.3:
    ///
    /// 1. Orthonormal bases $Q = \operatorname{orth}(Y) \in \mathbb{R}^{m \times k_q}$,
    ///    $P = \operatorname{orth}(W) \in \mathbb{R}^{n \times k_p}$.
    /// 2. Core solve $C = (\Phi_L Q)^+ Z ((\Phi_R P)^+)^T \in \mathbb{R}^{k_q \times k_p}$.
    /// 3. Small thin SVD $C = U_c \operatorname{diag}(s_c) V_c^T$, truncated to `rank`,
    ///    returning $U = Q U_c$, $s = s_c$, $V^T = (P V_c)^T$.
    pub fn reconstruct_svd(&self) -> SketchySvdResult {
        let (q_mat, kq) = thin_orth_mgs2(&self.y_sketch, self.m, self.k_range);
        let (p_mat, kp) = thin_orth_mgs2(&self.w_sketch, self.n, self.k_range);

        if kq == 0 || kp == 0 {
            return SketchySvdResult {
                u: Vec::new(),
                s: Vec::new(),
                vt: Vec::new(),
                m: self.m,
                n: self.n,
                rank: 0,
            };
        }

        // B_L = Phi_L * Q  (s x kq),  B_R = Phi_R * P  (s x kp)
        let b_l = matmul(&self.phi_l, &q_mat, self.s_core, self.m, kq);
        let b_r = matmul(&self.phi_r, &p_mat, self.s_core, self.n, kp);

        // Compute pseudoinverses via thin SVD for optimal conditioning:
        // B_L^+  (kq x s),   (B_R^+)^T  (s x kp)
        let bl_pinv = pseudoinverse(&b_l, self.s_core, kq, 1e-12);
        let br_pinv = pseudoinverse(&b_r, self.s_core, kp, 1e-12);
        let br_pinv_t = transpose(&br_pinv, kp, self.s_core);

        // Core C = B_L^+ * Z * (B_R^+)^T  (kq x kp)
        let tmp = matmul(&bl_pinv, &self.z_sketch, kq, self.s_core, self.s_core);
        let core = matmul(&tmp, &br_pinv_t, kq, self.s_core, kp);

        // Thin SVD of core C (kq x kp)
        let (uc, sc, vc) = thin_svd(&core, kq, kp);
        let c_rank = sc.len();
        let r_eff = self.rank.min(c_rank);

        // Slice top r_eff columns of Uc (kq x r_eff) and Vc (kp x r_eff)
        let mut uc_r = vec![0.0_f64; kq * r_eff];
        for i in 0..kq {
            for r in 0..r_eff {
                uc_r[i * r_eff + r] = uc[i * c_rank + r];
            }
        }
        let mut vc_r = vec![0.0_f64; kp * r_eff];
        for i in 0..kp {
            for r in 0..r_eff {
                vc_r[i * r_eff + r] = vc[i * c_rank + r];
            }
        }

        // U = Q * Uc_r  (m x r_eff),   V = P * Vc_r  (n x r_eff) -> Vt (r_eff x n)
        let u = matmul(&q_mat, &uc_r, self.m, kq, r_eff);
        let v = matmul(&p_mat, &vc_r, self.n, kp, r_eff);
        let vt = transpose(&v, self.n, r_eff);
        let s = sc[..r_eff].to_vec();

        SketchySvdResult {
            u,
            s,
            vt,
            m: self.m,
            n: self.n,
            rank: r_eff,
        }
    }
}

// ===========================================================================
// Self-contained dense linear algebra helpers (QR, Jacobi thin SVD, pinv)
// ===========================================================================

fn matmul(a: &[f64], b: &[f64], m: usize, p: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * p..(i + 1) * p];
        let c_row = &mut c[i * n..(i + 1) * n];
        for k in 0..p {
            let av = a_row[k];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[k * n..(k + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
    c
}

/// Two-pass Modified Gram–Schmidt with column-norm rank detection.
/// Returns `(Q [rows, eff_cols], eff_cols)` where $Q^T Q = I$.
fn thin_orth_mgs2(a: &[f64], rows: usize, cols: usize) -> (Vec<f64>, usize) {
    let mut col_norms = vec![0.0_f64; cols];
    let mut max_norm = 0.0_f64;
    for c in 0..cols {
        let mut sq = 0.0_f64;
        for r in 0..rows {
            let v = a[r * cols + c];
            sq += v * v;
        }
        let nrm = sq.sqrt();
        col_norms[c] = nrm;
        if nrm > max_norm {
            max_norm = nrm;
        }
    }
    if max_norm <= 1e-15 {
        return (Vec::new(), 0);
    }

    // Pivot order: descending column norms for numerical stability
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&i, &j| {
        col_norms[j]
            .partial_cmp(&col_norms[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let tol = 1e-13 * max_norm;
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(cols.min(rows));

    for &c in &order {
        if q_cols.len() == rows {
            break;
        }
        let mut v: Vec<f64> = (0..rows).map(|r| a[r * cols + c]).collect();
        // Two passes of MGS for near-machine-precision orthogonality
        for _ in 0..2 {
            for q in &q_cols {
                let mut dot = 0.0_f64;
                for r in 0..rows {
                    dot += q[r] * v[r];
                }
                for r in 0..rows {
                    v[r] -= dot * q[r];
                }
            }
        }
        let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > tol {
            let inv = 1.0 / nrm;
            for x in &mut v {
                *x *= inv;
            }
            q_cols.push(v);
        }
    }

    let k = q_cols.len();
    let mut q_mat = vec![0.0_f64; rows * k];
    for c in 0..k {
        let qc = &q_cols[c];
        for r in 0..rows {
            q_mat[r * k + c] = qc[r];
        }
    }
    (q_mat, k)
}

/// Thin SVD of an arbitrary rectangular matrix $A \in \mathbb{R}^{m \times n}$ (row-major).
///
/// Returns `(U [m, k], S [k], V [n, k])` where $k = \min(m, n)$, $A = U \operatorname{diag}(S) V^T$,
/// and $S$ is sorted descending.
fn thin_svd(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m < n {
        let at = transpose(a, m, n);
        let (ut, s, vt) = thin_svd_tall(&at, n, m);
        // A^T = Ut * S * Vt^T  =>  A = Vt * S * Ut^T
        (vt, s, ut)
    } else {
        thin_svd_tall(a, m, n)
    }
}

/// One-sided Jacobi thin SVD for tall or square matrices ($m \ge n \ge 1$).
fn thin_svd_tall(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Store columns of B = A and V = I_n for cache-friendly Givens rotations
    let mut b_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..m).map(|r| a[r * n + c]).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| {
            let mut col = vec![0.0_f64; n];
            col[c] = 1.0;
            col
        })
        .collect();

    for _sweep in 0..80 {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut aa = 0.0_f64;
                let mut bb = 0.0_f64;
                let mut dd = 0.0_f64;
                for r in 0..m {
                    let bp = b_cols[p][r];
                    let bq = b_cols[q][r];
                    aa += bp * bp;
                    bb += bq * bq;
                    dd += bp * bq;
                }
                let scale = (aa * bb).sqrt();
                if scale == 0.0 || dd.abs() <= 1e-15 * scale {
                    continue;
                }
                converged = false;

                let zeta = (bb - aa) / (2.0 * dd);
                let sign_z = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign_z / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..m {
                    let bp = b_cols[p][r];
                    let bq = b_cols[q][r];
                    b_cols[p][r] = c * bp - s * bq;
                    b_cols[q][r] = s * bp + c * bq;
                }
                for r in 0..n {
                    let vp = v_cols[p][r];
                    let vq = v_cols[q][r];
                    v_cols[p][r] = c * vp - s * vq;
                    v_cols[q][r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut norms: Vec<(usize, f64)> = (0..n)
        .map(|c| {
            let nrm = b_cols[c].iter().map(|&x| x * x).sum::<f64>().sqrt();
            (c, nrm)
        })
        .collect();
    norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let max_s = norms.first().map(|x| x.1).unwrap_or(0.0);
    let mut s_out = vec![0.0_f64; n];
    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut v_sorted: Vec<Vec<f64>> = Vec::with_capacity(n);

    for (out_idx, &(orig_c, sigma)) in norms.iter().enumerate() {
        s_out[out_idx] = sigma;
        v_sorted.push(v_cols[orig_c].clone());
        if sigma > 1e-15 * max_s.max(1e-300) {
            let inv = 1.0 / sigma;
            let mut u_col: Vec<f64> = b_cols[orig_c].iter().map(|&x| x * inv).collect();
            // Extra orthogonalization pass for tiny singular values
            for prev in &u_cols {
                let dot: f64 = prev.iter().zip(u_col.iter()).map(|(a, b)| a * b).sum();
                for r in 0..m {
                    u_col[r] -= dot * prev[r];
                }
            }
            let nrm = u_col.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-14 {
                for x in &mut u_col {
                    *x /= nrm;
                }
                u_cols.push(u_col);
                continue;
            }
        }
        // Complete orthonormal basis for zero singular value
        let mut basis = vec![0.0_f64; m];
        for cand in 0..m {
            basis.fill(0.0);
            basis[cand] = 1.0;
            for _ in 0..2 {
                for prev in &u_cols {
                    let dot: f64 = prev.iter().zip(basis.iter()).map(|(a, b)| a * b).sum();
                    for r in 0..m {
                        basis[r] -= dot * prev[r];
                    }
                }
            }
            let nrm = basis.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-8 {
                for x in &mut basis {
                    *x /= nrm;
                }
                break;
            }
        }
        u_cols.push(basis);
    }

    let mut u_mat = vec![0.0_f64; m * n];
    let mut v_mat = vec![0.0_f64; n * n];
    for c in 0..n {
        for r in 0..m {
            u_mat[r * n + c] = u_cols[c][r];
        }
        for r in 0..n {
            v_mat[r * n + c] = v_sorted[c][r];
        }
    }
    (u_mat, s_out, v_mat)
}

/// Computes the Moore–Penrose pseudoinverse $A^+ \in \mathbb{R}^{n \times m}$ of
/// $A \in \mathbb{R}^{m \times n}$ via thin SVD with relative singular value cutoff `rcond`.
fn pseudoinverse(a: &[f64], m: usize, n: usize, rcond: f64) -> Vec<f64> {
    let (u, s, v) = thin_svd(a, m, n);
    let k = s.len();
    let max_s = s.first().copied().unwrap_or(0.0);
    let cutoff = rcond * max_s;

    // A^+ = V * Sigma^+ * U^T  (n x m)
    let mut pinv = vec![0.0_f64; n * m];
    for r in 0..k {
        if s[r] <= cutoff {
            continue;
        }
        let inv_s = 1.0 / s[r];
        for i in 0..n {
            let v_ir = v[i * k + r] * inv_s;
            let row = &mut pinv[i * m..(i + 1) * m];
            for j in 0..m {
                row[j] += v_ir * u[j * k + r];
            }
        }
    }
    pinv
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_solve(a: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
        let mut m = a.to_vec();
        let mut b = rhs.to_vec();
        for col in 0..n {
            let mut piv_row = col;
            let mut piv_abs = m[col * n + col].abs();
            for r in (col + 1)..n {
                let v = m[r * n + col].abs();
                if v > piv_abs {
                    piv_abs = v;
                    piv_row = r;
                }
            }
            if piv_row != col {
                for j in col..n {
                    m.swap(col * n + j, piv_row * n + j);
                }
                b.swap(col, piv_row);
            }
            let piv = m[col * n + col];
            for r in (col + 1)..n {
                let f = m[r * n + col] / piv;
                m[r * n + col] = 0.0;
                for j in (col + 1)..n {
                    m[r * n + j] -= f * m[col * n + j];
                }
                b[r] -= f * b[col];
            }
        }
        let mut x = vec![0.0; n];
        for r in (0..n).rev() {
            let mut sum = b[r];
            for c in (r + 1)..n {
                sum -= m[r * n + c] * x[c];
            }
            x[r] = sum / m[r * n + r];
        }
        x
    }

    #[test]
    fn rp_cholesky_recovers_exact_low_rank_psd_matrix() {
        let mut rng = SplitMix64::new(0x89C0_1E57_0001);
        let n = 40;
        let true_rank = 6;
        let b: Vec<f64> = (0..n * true_rank).map(|_| rng.next_normal()).collect();

        // A = B * B^T (exact rank 6 PSD)
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for r in 0..true_rank {
                    acc += b[i * true_rank + r] * b[j * true_rank + r];
                }
                a[i * n + j] = acc;
            }
        }

        let res = rp_cholesky_dense(&a, n, 12, 1e-14, 42);
        assert_eq!(res.rank, true_rank);
        assert!(
            res.residual_trace < 1e-12,
            "residual trace too large for exact rank-{true_rank} matrix: {}",
            res.residual_trace
        );

        // Verify ||A - F F^T||_F < 1e-11
        let mut frob_sq = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let mut approx = 0.0;
                for r in 0..res.rank {
                    approx += res.factor_f[i * res.rank + r] * res.factor_f[j * res.rank + r];
                }
                let diff = a[i * n + j] - approx;
                frob_sq += diff * diff;
            }
        }
        assert!(
            frob_sq.sqrt() < 1e-11,
            "Frobenius reconstruction error too large: {}",
            frob_sq.sqrt()
        );
    }

    #[test]
    fn rp_cholesky_beats_uniform_nystrom_by_over_5x_on_clustered_multiscale_kernel() {
        // Construct a heavily imbalanced clustered dataset:
        // 1 huge dense cluster of 160 points near the origin + 8 small distant clusters of 5 points each!
        // Uniform Nystrom oversamples the big cluster and misses distant clusters; RPCholesky
        // adaptively discovers every cluster via residual-diagonal sampling!
        let mut rng = SplitMix64::new(0xC105_7E80_0002);
        let d = 4;
        let mut pts: Vec<f64> = Vec::new();

        // Big cluster: 160 points tightly concentrated around 0
        for _ in 0..160 {
            for _ in 0..d {
                pts.push(0.05 * rng.next_normal());
            }
        }
        // 8 distinct well-separated outlier clusters of 5 points each (40 points total -> n = 200)
        for cluster in 0..8 {
            let mut center = [0.0_f64; 4];
            center[cluster % 4] = if cluster < 4 { 6.0 } else { -6.0 };
            center[(cluster + 1) % 4] = 3.5;
            for _ in 0..5 {
                for c in 0..d {
                    pts.push(center[c] + 0.05 * rng.next_normal());
                }
            }
        }

        let n = pts.len() / d;
        assert_eq!(n, 200);
        let gamma = 0.5;
        let k = 12;

        // Average trace error over 5 seeds for RPCholesky vs Uniform-Pivot Cholesky
        let mut rp_trace_err = 0.0_f64;
        let mut unif_trace_err = 0.0_f64;
        let trials = 5;

        // Helper to evaluate RBF column
        let rbf_col = |s: usize| -> Vec<f64> {
            let xs = &pts[s * d..(s + 1) * d];
            (0..n)
                .map(|i| {
                    let xi = &pts[i * d..(i + 1) * d];
                    let dist_sq: f64 = (0..d).map(|c| (xi[c] - xs[c]).powi(2)).sum();
                    (-gamma * dist_sq).exp()
                })
                .collect()
        };

        for trial in 0..trials {
            let seed = 1000 + trial as u64;
            let rp = rp_cholesky_rbf_kernel(&pts, n, d, gamma, k, 0.0, seed);
            rp_trace_err += rp.residual_trace;

            // Uniform Nyström (exact Cholesky on k uniformly sampled pivots without replacement)
            let mut ur = SplitMix64::new(seed ^ 0x5555_AAAA);
            let mut perm: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = i + (ur.next_u64() as usize) % (n - i);
                perm.swap(i, j);
            }
            let mut diag = vec![1.0_f64; n];
            let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
            for &piv in &perm[..k] {
                let mut g = rbf_col(piv);
                for prev in &cols {
                    let fsp = prev[piv];
                    for i in 0..n {
                        g[i] -= prev[i] * fsp;
                    }
                }
                if g[piv] > 1e-14 {
                    let inv_s = 1.0 / g[piv].sqrt();
                    for i in 0..n {
                        g[i] *= inv_s;
                        diag[i] = (diag[i] - g[i] * g[i]).max(0.0);
                    }
                    cols.push(g);
                }
            }
            unif_trace_err += diag.iter().sum::<f64>();
        }

        rp_trace_err /= trials as f64;
        unif_trace_err /= trials as f64;

        assert!(
            unif_trace_err > 5.0 * rp_trace_err,
            "expected RPCholesky to beat uniform Nyström by >5x: rp={rp_trace_err:.4}, unif={unif_trace_err:.4}"
        );
    }

    #[test]
    fn nystrom_woodbury_solve_matches_exact_dense_solve() {
        let mut rng = SplitMix64::new(0x700D_B084_0003);
        let n = 32;
        let k = 7;
        let lambda = 0.15;

        let f: Vec<f64> = (0..n * k).map(|_| rng.next_normal()).collect();
        let rhs: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();

        let x_fast = nystrom_solve_rpcholesky(&f, n, k, lambda, &rhs).unwrap();

        // Form dense A = F F^T + lambda * I
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            a[i * n + i] = lambda;
            for j in 0..n {
                let mut acc = 0.0;
                for r in 0..k {
                    acc += f[i * k + r] * f[j * k + r];
                }
                a[i * n + j] += acc;
            }
        }
        let x_exact = dense_solve(&a, &rhs, n);

        let max_err = x_fast
            .iter()
            .zip(x_exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-10,
            "Woodbury solve mismatch vs exact dense solve: max_err={max_err}"
        );
    }

    #[test]
    fn fwht_is_exact_involution_and_orthogonal() {
        let mut rng = SplitMix64::new(0xF747_0004);
        let n = 64;
        let x0: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();
        let norm0 = x0.iter().map(|v| v * v).sum::<f64>().sqrt();

        let mut x = x0.clone();
        fwht_inplace(&mut x);
        let norm1 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm0 - norm1).abs() < 1e-12);

        // H^2 = I
        fwht_inplace(&mut x);
        for (a, b) in x0.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn sketchy_svd_row_stream_and_rank1_stream_match_exact_svd() {
        let mut rng = SplitMix64::new(0x5CE7_C470_0005);
        let m = 64;
        let n = 48;
        let target_rank = 6;

        // Build exact rank-6 signal + small isotropic noise
        let mut u_sig = vec![0.0_f64; m * target_rank];
        let mut v_sig = vec![0.0_f64; n * target_rank];
        for v in &mut u_sig {
            *v = rng.next_normal();
        }
        for v in &mut v_sig {
            *v = rng.next_normal();
        }
        let (u_orth, _) = thin_orth_mgs2(&u_sig, m, target_rank);
        let (v_orth, _) = thin_orth_mgs2(&v_sig, n, target_rank);
        let true_s = [20.0, 14.0, 9.5, 6.0, 3.8, 2.2];

        // Pure rank-6 matrix (for exact rank-1 streaming test)
        let mut a_clean = vec![0.0_f64; m * n];
        for r in 0..target_rank {
            for i in 0..m {
                for j in 0..n {
                    a_clean[i * n + j] +=
                        true_s[r] * u_orth[i * target_rank + r] * v_orth[j * target_rank + r];
                }
            }
        }

        // Noisy matrix A = A_clean + noise
        let mut a_noisy = a_clean.clone();
        let noise_scale = 0.04;
        for val in &mut a_noisy {
            *val += noise_scale * rng.next_normal();
        }

        // Exact full thin SVD of A_noisy for Eckart–Young baseline
        let (_, exact_s, _) = thin_svd(&a_noisy, m, n);
        let opt_err: f64 = exact_s[target_rank..]
            .iter()
            .map(|&s| s * s)
            .sum::<f64>()
            .sqrt();

        // 1. Stream clean matrix rank-1-by-rank-1 -> exact machine-precision recovery!
        let mut st_r1 = SketchySvdState::new(m, n, target_rank, 14, 28, 777);
        for r in 0..target_rank {
            let u_col: Vec<f64> = (0..m).map(|i| u_orth[i * target_rank + r]).collect();
            let v_col: Vec<f64> = (0..n).map(|j| v_orth[j * target_rank + r]).collect();
            st_r1.update_rank1(&u_col, &v_col, true_s[r]);
        }
        let rec_r1 = st_r1.reconstruct_svd();
        let a_hat_r1 = rec_r1.reconstruct_dense();
        let err_r1 = a_clean
            .iter()
            .zip(a_hat_r1.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            err_r1 < 1e-10,
            "rank-1 streamed SketchySVD failed exact low-rank recovery: err={err_r1}"
        );

        // 2. Stream noisy matrix row-by-row with Gaussian, Rademacher, and SRHT maps
        //    (choosing s_core >= 2 * k_range + 1 per Tropp et al. 2019 Section 7.3)
        for kind in [
            SketchMapKind::Gaussian,
            SketchMapKind::Rademacher,
            SketchMapKind::Srht,
        ] {
            let mut st_row = SketchySvdState::new_with_kind(m, n, target_rank, 16, 40, kind, 999);
            for i in 0..m {
                st_row.update_row(i, &a_noisy[i * n..(i + 1) * n]);
            }
            let rec = st_row.reconstruct_svd();
            assert_eq!(rec.rank, target_rank);

            // Verify U^T U = I_r and V^T V = I_r to machine precision
            for a in 0..target_rank {
                for b in 0..target_rank {
                    let dot_u: f64 = (0..m)
                        .map(|i| rec.u[i * target_rank + a] * rec.u[i * target_rank + b])
                        .sum();
                    let dot_v: f64 = (0..n)
                        .map(|j| rec.vt[a * n + j] * rec.vt[b * n + j])
                        .sum();
                    let expected = if a == b { 1.0 } else { 0.0 };
                    assert!((dot_u - expected).abs() < 1e-12);
                    assert!((dot_v - expected).abs() < 1e-12);
                }
            }

            // Check singular values closely track exact top singular values (within 12% relative)
            for r in 0..target_rank {
                let rel_err = (rec.s[r] - exact_s[r]).abs() / exact_s[r];
                assert!(
                    rel_err < 0.12,
                    "{kind:?} singular value {r} mismatch: got {}, exact {} (rel={rel_err:.4})",
                    rec.s[r],
                    exact_s[r]
                );
            }

            // Check reconstruction error satisfies Tropp et al. (2019) Theorem 5.1
            // theoretical Eckart–Young bound:
            //   sqrt( ((s - 1)/(s - k - 1)) * (1 + 2r / (k - r - 1)) ) * ||A - A_r||_F
            // For r = 6, k = 16, s = 40, this theoretical factor is ~1.99x.
            let k = 16usize;
            let s = 40usize;
            let tropp_factor = (((s - 1) as f64 / (s - k - 1) as f64)
                * (1.0 + 2.0 * (target_rank as f64) / ((k - target_rank - 1) as f64)))
            .sqrt();
            let a_hat = rec.reconstruct_dense();
            let frob_err = a_noisy
                .iter()
                .zip(a_hat.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                frob_err <= tropp_factor * opt_err,
                "{kind:?} SketchySVD Frobenius error {frob_err:.4} exceeded Tropp Theorem 5.1 bound {:.4} ({tropp_factor:.2}x opt {opt_err:.4})",
                tropp_factor * opt_err
            );
        }

        // 3. Verify row-by-row streaming produces bit-close identical sketches to dense streaming
        let mut st_a = SketchySvdState::new(m, n, target_rank, 16, 32, 12345);
        for i in 0..m {
            st_a.update_row(i, &a_noisy[i * n..(i + 1) * n]);
        }
        let mut st_b = SketchySvdState::new(m, n, target_rank, 16, 32, 12345);
        st_b.update_dense(&a_noisy);
        for (x, y) in st_a.z_sketch.iter().zip(st_b.z_sketch.iter()) {
            assert!((x - y).abs() < 1e-13);
        }
    }
}
