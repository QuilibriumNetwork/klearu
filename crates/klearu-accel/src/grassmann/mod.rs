//! System R: Grassmannian Subspace Flows $\operatorname{Gr}(k, d)$
//! (Grassmann 1844; Edelman, Arias & Smith 1998).
//!
//! Represents $k$-dimensional linear subspaces $\mathcal{U} = \operatorname{span}(U) \subset \mathbb{R}^d$
//! ($1 \le k \le d$) by column-orthonormal representatives $U \in \mathbb{R}^{d \times k}$
//! ($U^T U = I_k$), modulo the right orthogonal group $O(k)$.
//!
//! Provides:
//! - [`GrassmannSubspace`] constructed via two-pass re-orthogonalized Modified Gram-Schmidt with
//!   explicit rank-deficiency detection.
//! - Machine-precision [`GrassmannSubspace::principal_angles`] via SVD of $U^T V$ with
//!   Björck–Golub small-angle sine refinement ($\cos\theta > 1/\sqrt{2}$).
//! - Basis-invariant Grassmannian metrics: [`GrassmannSubspace::geodesic_distance`],
//!   [`GrassmannSubspace::chordal_distance`], [`GrassmannSubspace::binet_cauchy_distance`], and
//!   orthogonal projector [`GrassmannSubspace::projection_matrix`] ($U U^T$).
//! - Exact Edelman–Arias–Smith Riemannian geometry: horizontal tangent projection
//!   [`GrassmannSubspace::project_tangent`], compact-SVD [`GrassmannSubspace::exp_map`],
//!   inversion-free SVD [`GrassmannSubspace::log_map`] accurate all the way to the cut locus,
//!   [`GrassmannSubspace::geodesic`] interpolation/extrapolation, exact Eq. (2.68)
//!   [`GrassmannSubspace::parallel_transport`], and intrinsic [`karcher_mean`].
//! - [`GrassmannGeodesicPredictor`] for online subspace trajectory tracking and horizon
//!   extrapolation (e.g., top-$k$ spatial token subspaces of `V-JEPA 2` frames).

use serde::{Deserialize, Serialize};

/// Deterministic SplitMix64 PRNG for reproducible random subspace sampling without external crates.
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
    fn next_f64_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) + 1;
        (bits as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos()
    }
}

/// Row-major matrix multiply `C = A * B`, where `A` is `[m, p]` and `B` is `[p, n]`.
fn mat_mul(a: &[f64], b: &[f64], m: usize, p: usize, n: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * p);
    debug_assert_eq!(b.len(), p * n);
    let mut c = vec![0.0_f64; m * n];
    for r in 0..m {
        let a_row = r * p;
        let c_row = r * n;
        for k in 0..p {
            let av = a[a_row + k];
            let b_row = k * n;
            for col in 0..n {
                c[c_row + col] += av * b[b_row + col];
            }
        }
    }
    c
}

/// Row-major matrix multiply `C = A^T * B`, where `A` is `[m, p]` and `B` is `[m, n]`,
/// returning `[p, n]`.
fn mat_t_mul(a: &[f64], b: &[f64], m: usize, p: usize, n: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * p);
    debug_assert_eq!(b.len(), m * n);
    let mut c = vec![0.0_f64; p * n];
    for row in 0..m {
        let a_row = row * p;
        let b_row = row * n;
        for i in 0..p {
            let av = a[a_row + i];
            let c_row = i * n;
            for j in 0..n {
                c[c_row + j] += av * b[b_row + j];
            }
        }
    }
    c
}

/// Row-major matrix multiply `C = A * B^T`, where `A` is `[m, p]` and `B` is `[n, p]`,
/// returning `[m, n]`.
fn mat_mul_t(a: &[f64], b: &[f64], m: usize, p: usize, n: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * p);
    debug_assert_eq!(b.len(), n * p);
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = i * p;
        let c_row = i * n;
        for j in 0..n {
            let b_row = j * p;
            let mut acc = 0.0_f64;
            for k in 0..p {
                acc += a[a_row + k] * b[b_row + k];
            }
            c[c_row + j] = acc;
        }
    }
    c
}

/// Thin one-sided Jacobi SVD of a tall or square matrix `A` (`m >= n >= 1`) in `f64`.
///
/// Returns `(u, s, v)` where `u` is row-major `[m, n]` (`U^T U = I_n`), `s` has length `n`
/// sorted descending (`>= 0`), and `v` is row-major `[n, n]` (`V^T V = V V^T = I_n`), satisfying
/// `U * diag(S) * V^T == A`.
fn svd_tall_f64(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    debug_assert!(m >= n && n >= 1);
    debug_assert_eq!(a.len(), m * n);

    let scale = a.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if scale == 0.0_f64 {
        let mut u = vec![0.0_f64; m * n];
        let mut v = vec![0.0_f64; n * n];
        for j in 0..n {
            u[j * n + j] = 1.0_f64;
            v[j * n + j] = 1.0_f64;
        }
        return (u, vec![0.0_f64; n], v);
    }

    let mut w_cols = vec![0.0_f64; n * m];
    for r in 0..m {
        for c in 0..n {
            w_cols[c * m + r] = a[r * n + c] / scale;
        }
    }

    let mut v_cols = vec![0.0_f64; n * n];
    for c in 0..n {
        v_cols[c * n + c] = 1.0_f64;
    }

    let max_sweeps = 64usize;
    for _sweep in 0..max_sweeps {
        let mut max_rel_off = 0.0_f64;

        for p in 0..n {
            let p_off = p * m;
            let vp_off = p * n;
            for q in (p + 1)..n {
                let q_off = q * m;
                let vq_off = q * n;

                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for r in 0..m {
                    let wp = w_cols[p_off + r];
                    let wq = w_cols[q_off + r];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }

                let denom = (alpha * beta).sqrt();
                if denom == 0.0_f64 {
                    continue;
                }
                let rel_off = gamma.abs() / denom;
                if rel_off <= 1e-15_f64 {
                    continue;
                }
                if rel_off > max_rel_off {
                    max_rel_off = rel_off;
                }

                let zeta = (beta - alpha) / (2.0_f64 * gamma);
                let t = if zeta >= 0.0_f64 {
                    1.0_f64 / (zeta + zeta.hypot(1.0_f64))
                } else {
                    -1.0_f64 / (-zeta + zeta.hypot(1.0_f64))
                };
                let c = 1.0_f64 / t.hypot(1.0_f64);
                let s = t * c;

                for r in 0..m {
                    let wp = w_cols[p_off + r];
                    let wq = w_cols[q_off + r];
                    w_cols[p_off + r] = c * wp - s * wq;
                    w_cols[q_off + r] = s * wp + c * wq;
                }
                for r in 0..n {
                    let vp = v_cols[vp_off + r];
                    let vq = v_cols[vq_off + r];
                    v_cols[vp_off + r] = c * vp - s * vq;
                    v_cols[vq_off + r] = s * vp + c * vq;
                }
            }
        }

        if max_rel_off <= 1e-14_f64 {
            break;
        }
    }

    let mut norms = vec![0.0_f64; n];
    for c in 0..n {
        let off = c * m;
        let mut sq = 0.0_f64;
        for r in 0..m {
            let val = w_cols[off + r];
            sq += val * val;
        }
        norms[c] = sq.sqrt();
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));

    let sigma_max = norms[order[0]];
    let mut s = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n * n];
    let mut u_cols = vec![0.0_f64; n * m];

    for k in 0..n {
        let orig = order[k];
        let sig = norms[orig];
        s[k] = sig * scale;

        let v_orig_off = orig * n;
        for r in 0..n {
            v[r * n + k] = v_cols[v_orig_off + r];
        }

        let u_dst_off = k * m;
        if sig > 1e-14_f64 * sigma_max {
            let inv_sig = 1.0_f64 / sig;
            let w_orig_off = orig * m;
            for r in 0..m {
                u_cols[u_dst_off + r] = w_cols[w_orig_off + r] * inv_sig;
            }
        } else {
            let mut best_idx = 0usize;
            let mut min_proj_sq = f64::INFINITY;
            for idx in 0..m {
                let mut proj_sq = 0.0_f64;
                for prev in 0..k {
                    let val = u_cols[prev * m + idx];
                    proj_sq += val * val;
                }
                if proj_sq < min_proj_sq {
                    min_proj_sq = proj_sq;
                    best_idx = idx;
                }
            }
            for r in 0..m {
                u_cols[u_dst_off + r] = if r == best_idx { 1.0_f64 } else { 0.0_f64 };
            }
            for _pass in 0..2 {
                for prev in 0..k {
                    let prev_off = prev * m;
                    let mut dot = 0.0_f64;
                    for r in 0..m {
                        dot += u_cols[prev_off + r] * u_cols[u_dst_off + r];
                    }
                    for r in 0..m {
                        u_cols[u_dst_off + r] -= dot * u_cols[prev_off + r];
                    }
                }
            }
            let mut norm_sq = 0.0_f64;
            for r in 0..m {
                let val = u_cols[u_dst_off + r];
                norm_sq += val * val;
            }
            let norm = norm_sq.sqrt();
            if norm > 0.0_f64 {
                let inv_norm = 1.0_f64 / norm;
                for r in 0..m {
                    u_cols[u_dst_off + r] *= inv_norm;
                }
            }
        }
    }

    let mut u = vec![0.0_f64; m * n];
    for r in 0..m {
        for k in 0..n {
            u[r * n + k] = u_cols[k * m + r];
        }
    }

    (u, s, v)
}

/// Point on the Grassmann manifold $\operatorname{Gr}(k, d)$ represented by a row-major
/// column-orthonormal basis matrix $U \in \mathbb{R}^{d \times k}$ ($U^T U = I_k$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrassmannSubspace {
    /// Ambient dimension $d \ge k$.
    pub d: usize,
    /// Subspace dimension $1 \le k \le d$.
    pub k: usize,
    /// Row-major `[d, k]` orthonormal basis matrix $U$.
    pub basis: Vec<f64>,
}

impl GrassmannSubspace {
    /// Orthonormalize an arbitrary full-rank `d × k` row-major matrix via two-pass Modified
    /// Gram-Schmidt (DGKS re-orthogonalization).
    ///
    /// Returns an error if dimensions are invalid or if the input matrix is rank-deficient.
    pub fn from_matrix(mat: &[f64], d: usize, k: usize) -> Result<Self, String> {
        if k == 0 || d == 0 || k > d {
            return Err(format!(
                "GrassmannSubspace requires 1 <= k <= d, got k={k}, d={d}"
            ));
        }
        if mat.len() != d * k {
            return Err(format!(
                "matrix length {} does not match d * k = {} * {} = {}",
                mat.len(),
                d,
                k,
                d * k
            ));
        }

        // Copy columns into column-major buffer for clean cache-friendly MGS.
        let mut cols = vec![0.0_f64; k * d];
        let mut max_col_norm = 0.0_f64;
        for c in 0..k {
            let mut sq = 0.0_f64;
            for r in 0..d {
                let v = mat[r * k + c];
                if !v.is_finite() {
                    return Err(format!("non-finite entry at ({r}, {c})"));
                }
                cols[c * d + r] = v;
                sq += v * v;
            }
            let nrm = sq.sqrt();
            if nrm > max_col_norm {
                max_col_norm = nrm;
            }
        }

        if max_col_norm <= 1e-12_f64 {
            return Err("rank-deficient matrix: zero or near-zero columns".to_string());
        }
        let rank_tol = (1e-12_f64 * max_col_norm).max(1e-12_f64);

        for c in 0..k {
            let c_off = c * d;
            // Two passes of Modified Gram-Schmidt guarantee ||U^T U - I||_F < 1e-14.
            for _pass in 0..2 {
                for prev in 0..c {
                    let prev_off = prev * d;
                    let mut dot = 0.0_f64;
                    for r in 0..d {
                        dot += cols[prev_off + r] * cols[c_off + r];
                    }
                    for r in 0..d {
                        cols[c_off + r] -= dot * cols[prev_off + r];
                    }
                }
            }
            let mut sq = 0.0_f64;
            for r in 0..d {
                let v = cols[c_off + r];
                sq += v * v;
            }
            let norm = sq.sqrt();
            if norm <= rank_tol {
                return Err(format!(
                    "rank-deficient matrix at column {c} (residual norm {norm:.3e} <= {rank_tol:.3e})"
                ));
            }
            let inv_norm = 1.0_f64 / norm;
            for r in 0..d {
                cols[c_off + r] *= inv_norm;
            }
        }

        let mut basis = vec![0.0_f64; d * k];
        for r in 0..d {
            for c in 0..k {
                basis[r * k + c] = cols[c * d + r];
            }
        }

        Ok(Self { d, k, basis })
    }

    /// Canonical coordinate subspace spanned by the first `k` standard basis vectors of $\mathbb{R}^d$.
    pub fn standard(d: usize, k: usize) -> Result<Self, String> {
        if k == 0 || d == 0 || k > d {
            return Err(format!(
                "GrassmannSubspace requires 1 <= k <= d, got k={k}, d={d}"
            ));
        }
        let mut basis = vec![0.0_f64; d * k];
        for i in 0..k {
            basis[i * k + i] = 1.0_f64;
        }
        Ok(Self { d, k, basis })
    }

    /// Deterministically sample a Haar-uniform random subspace on $\operatorname{Gr}(k, d)$.
    pub fn random(d: usize, k: usize, seed: u64) -> Result<Self, String> {
        if k == 0 || d == 0 || k > d {
            return Err(format!(
                "GrassmannSubspace requires 1 <= k <= d, got k={k}, d={d}"
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let mut mat = Vec::with_capacity(d * k);
        for _ in 0..(d * k) {
            mat.push(rng.next_normal_f64());
        }
        Self::from_matrix(&mat, d, k)
    }

    /// Validate that `other` lives on the same Grassmannian $\operatorname{Gr}(k, d)$.
    fn check_compatible(&self, other: &Self) -> Result<(), String> {
        if self.d != other.d || self.k != other.k {
            return Err(format!(
                "GrassmannSubspace mismatch: Gr({}, {}) vs Gr({}, {})",
                self.k, self.d, other.k, other.d
            ));
        }
        Ok(())
    }

    /// Compute the $k$ principal angles $0 \le \theta_0 \le \theta_1 \le \dots \le \theta_{k-1} \le \pi/2$
    /// between `self` and `other`.
    ///
    /// Uses SVD of $U^T V = Q_1 (\cos\Theta) Q_2^T$ with Björck–Golub (1973) sine refinement
    /// $\theta_i = \arcsin(\|(I - U U^T) V q_{2, i}\|_2)$ whenever $\cos\theta_i > 1/\sqrt{2}$
    /// for full machine-precision accuracy even down to $\theta \sim 10^{-8}$.
    pub fn principal_angles(&self, other: &Self) -> Result<Vec<f64>, String> {
        self.check_compatible(other)?;

        let m = mat_t_mul(&self.basis, &other.basis, self.d, self.k, self.k);
        let (_q1, cos_vals, q2) = svd_tall_f64(&m, self.k, self.k);

        let mut angles = Vec::with_capacity(self.k);
        let mut v_q2_col = vec![0.0_f64; self.d];
        let mut ut_w = vec![0.0_f64; self.k];

        for i in 0..self.k {
            let c = cos_vals[i].clamp(0.0_f64, 1.0_f64);
            if c > std::f64::consts::FRAC_1_SQRT_2 {
                // Compute w = V * q_{2, i}.
                for r in 0..self.d {
                    let v_row = r * self.k;
                    let mut acc = 0.0_f64;
                    for j in 0..self.k {
                        acc += other.basis[v_row + j] * q2[j * self.k + i];
                    }
                    v_q2_col[r] = acc;
                }
                // Project out span(U) twice: r = (I - U U^T) w.
                for _pass in 0..2 {
                    for j in 0..self.k {
                        let mut dot = 0.0_f64;
                        for r in 0..self.d {
                            dot += self.basis[r * self.k + j] * v_q2_col[r];
                        }
                        ut_w[j] = dot;
                    }
                    for r in 0..self.d {
                        let u_row = r * self.k;
                        let mut proj = 0.0_f64;
                        for j in 0..self.k {
                            proj += self.basis[u_row + j] * ut_w[j];
                        }
                        v_q2_col[r] -= proj;
                    }
                }
                let sin_norm = v_q2_col.iter().map(|&x| x * x).sum::<f64>().sqrt();
                angles.push(sin_norm.clamp(0.0_f64, 1.0_f64).asin());
            } else {
                angles.push(c.acos());
            }
        }

        angles.sort_by(|a, b| a.total_cmp(b));
        Ok(angles)
    }

    /// Geodesic (arc-length) distance $\|\Theta\|_2 = \sqrt{\sum_i \theta_i^2}$ on $\operatorname{Gr}(k, d)$.
    pub fn geodesic_distance(&self, other: &Self) -> Result<f64, String> {
        let angles = self.principal_angles(other)?;
        let sq: f64 = angles.iter().map(|&t| t * t).sum();
        Ok(sq.sqrt())
    }

    /// Chordal (projection Frobenius) distance $\|\sin(\Theta)\|_2 = \frac{1}{\sqrt{2}} \|U U^T - V V^T\|_F$.
    pub fn chordal_distance(&self, other: &Self) -> Result<f64, String> {
        let angles = self.principal_angles(other)?;
        let sq: f64 = angles
            .iter()
            .map(|&t| {
                let s = t.sin();
                s * s
            })
            .sum();
        Ok(sq.sqrt())
    }

    /// Binet–Cauchy distance $\sqrt{1 - \prod_i \cos^2(\theta_i)}$.
    pub fn binet_cauchy_distance(&self, other: &Self) -> Result<f64, String> {
        let angles = self.principal_angles(other)?;
        let mut prod = 1.0_f64;
        for &t in &angles {
            let c = t.cos();
            prod *= c * c;
        }
        Ok((1.0_f64 - prod).max(0.0_f64).sqrt())
    }

    /// Unique basis-invariant orthogonal projector $P = U U^T \in \mathbb{R}^{d \times d}$ (row-major).
    pub fn projection_matrix(&self) -> Vec<f64> {
        mat_mul_t(&self.basis, &self.basis, self.d, self.k, self.d)
    }

    /// Project an ambient `d × k` row-major matrix onto the horizontal tangent space
    /// $T_U \operatorname{Gr}(k, d) = \{ \Delta \in \mathbb{R}^{d \times k} : U^T \Delta = 0 \}$
    /// via two-pass $(I - U U^T) \text{ambient}$.
    ///
    /// # Panics
    /// Panics if `ambient.len() != self.d * self.k`.
    pub fn project_tangent(&self, ambient: &[f64]) -> Vec<f64> {
        assert_eq!(
            ambient.len(),
            self.d * self.k,
            "project_tangent expects ambient length d * k = {}",
            self.d * self.k
        );

        let mut delta = ambient.to_vec();
        for _pass in 0..2 {
            let ut_delta = mat_t_mul(&self.basis, &delta, self.d, self.k, self.k);
            let corr = mat_mul(&self.basis, &ut_delta, self.d, self.k, self.k);
            for i in 0..delta.len() {
                delta[i] -= corr[i];
            }
        }
        delta
    }

    /// Grassmannian exponential map $\exp_U(\Delta)$ (Edelman–Arias–Smith 1998, Theorem 2.3).
    ///
    /// Projects `delta` onto the horizontal space, computes its compact SVD
    /// $\Delta = W \Sigma Z^T$, and evaluates the horizontally aligned endpoint:
    /// $$U(1) = U Z \cos(\Sigma) Z^T + W \sin(\Sigma) Z^T,$$
    /// followed by a re-orthonormalization guard.
    pub fn exp_map(&self, delta: &[f64]) -> Result<Self, String> {
        if delta.len() != self.d * self.k {
            return Err(format!(
                "exp_map expects delta length d * k = {}, got {}",
                self.d * self.k,
                delta.len()
            ));
        }

        let h_delta = self.project_tangent(delta);
        let (w, sigma, z) = svd_tall_f64(&h_delta, self.d, self.k);
        let uz = mat_mul(&self.basis, &z, self.d, self.k, self.k);

        let sigma_max = sigma[0];
        let mut tmp = vec![0.0_f64; self.d * self.k];
        for r in 0..self.d {
            let row_off = r * self.k;
            for j in 0..self.k {
                let sig = sigma[j];
                if sigma_max > 0.0_f64 && sig > 1e-14_f64 * sigma_max {
                    tmp[row_off + j] = uz[row_off + j] * sig.cos() + w[row_off + j] * sig.sin();
                } else {
                    tmp[row_off + j] = uz[row_off + j];
                }
            }
        }

        let u_next = mat_mul_t(&tmp, &z, self.d, self.k, self.k);
        Self::from_matrix(&u_next, self.d, self.k)
    }

    /// Inversion-free Grassmannian logarithmic map $\log_U(V) \in T_U \operatorname{Gr}(k, d)$.
    ///
    /// Computes SVD $U^T V = Q_1 \operatorname{diag}(c) Q_2^T$, forms orthogonal residuals
    /// $r_i = (I - U U^T)(V q_{2,i})$ (which have exact norms $\sin\theta_i$), and assembles
    /// $\Delta = \left(\sum_i \frac{\theta_i}{\sin\theta_i} r_i q_{1, i}^T\right)$ without ever
    /// inverting $U^T V$ or evaluating $\tan(\theta)$.
    ///
    /// Returns an error if `target` lies on the cut locus of `self` (some principal angle $\pi/2$).
    pub fn log_map(&self, target: &Self) -> Result<Vec<f64>, String> {
        self.check_compatible(target)?;

        let m = mat_t_mul(&self.basis, &target.basis, self.d, self.k, self.k);
        let (q1, cos_vals, q2) = svd_tall_f64(&m, self.k, self.k);

        if cos_vals[self.k - 1] < 1e-12_f64 {
            return Err(
                "target subspace is on or numerically at the cut locus (principal angle pi/2)"
                    .to_string(),
            );
        }

        let v_tilde = mat_mul(&target.basis, &q2, self.d, self.k, self.k);
        let u_tilde = mat_mul(&self.basis, &q1, self.d, self.k, self.k);

        let mut scaled_r = vec![0.0_f64; self.d * self.k];
        let mut r_col = vec![0.0_f64; self.d];
        let mut ut_r = vec![0.0_f64; self.k];

        for i in 0..self.k {
            let ci = cos_vals[i].clamp(0.0_f64, 1.0_f64);
            for r in 0..self.d {
                r_col[r] = v_tilde[r * self.k + i] - ci * u_tilde[r * self.k + i];
            }

            // Two-pass projection orthogonal to U guarantees exact U^T Delta == 0.
            for _pass in 0..2 {
                for j in 0..self.k {
                    let mut dot = 0.0_f64;
                    for r in 0..self.d {
                        dot += self.basis[r * self.k + j] * r_col[r];
                    }
                    ut_r[j] = dot;
                }
                for r in 0..self.d {
                    let u_row = r * self.k;
                    let mut proj = 0.0_f64;
                    for j in 0..self.k {
                        proj += self.basis[u_row + j] * ut_r[j];
                    }
                    r_col[r] -= proj;
                }
            }

            let sin_norm = r_col.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let theta = if ci > std::f64::consts::FRAC_1_SQRT_2 {
                sin_norm.clamp(0.0_f64, 1.0_f64).asin()
            } else {
                ci.acos()
            };

            let scale = if sin_norm < 1e-12_f64 {
                1.0_f64
            } else {
                theta / sin_norm
            };

            for r in 0..self.d {
                scaled_r[r * self.k + i] = scale * r_col[r];
            }
        }

        // Delta = scaled_r * Q_1^T.
        Ok(mat_mul_t(&scaled_r, &q1, self.d, self.k, self.k))
    }

    /// Evaluate the unique geodesic $\gamma(t) = \exp_U(t \log_U(V))$ at parameter `t`.
    ///
    /// Supports both interpolation (`0.0 <= t <= 1.0`) and extrapolation (`t > 1.0` or `t < 0.0`).
    pub fn geodesic(&self, target: &Self, t: f64) -> Result<Self, String> {
        if !t.is_finite() {
            return Err(format!("geodesic parameter t must be finite, got {t}"));
        }
        let delta = self.log_map(target)?;
        let scaled: Vec<f64> = delta.into_iter().map(|v| v * t).collect();
        self.exp_map(&scaled)
    }

    /// Exact parallel transport of horizontal tangent vector `xi ∈ T_U Gr(k, d)` along the
    /// geodesic $\gamma(t) = \exp_U(t \Delta)$ from `t = 0` to `t = 1` (Edelman–Arias–Smith 1998,
    /// Eq. 2.68):
    ///
    /// $$\xi(1) = \xi + \left( -U Z \sin(\Sigma) + W (\cos(\Sigma) - I_k) \right) W^T \xi.$$
    ///
    /// Uses the cancellation-free identity $\cos(\sigma) - 1 = -2\sin^2(\sigma/2)$ and explicitly
    /// skips null singular components so rank-deficient $\Delta$ is handled exactly.
    pub fn parallel_transport(&self, delta: &[f64], xi: &[f64]) -> Result<Vec<f64>, String> {
        let expected = self.d * self.k;
        if delta.len() != expected {
            return Err(format!(
                "parallel_transport delta length {} != d * k = {expected}",
                delta.len()
            ));
        }
        if xi.len() != expected {
            return Err(format!(
                "parallel_transport xi length {} != d * k = {expected}",
                xi.len()
            ));
        }

        let h_delta = self.project_tangent(delta);
        let h_xi = self.project_tangent(xi);
        let (w, sigma, z) = svd_tall_f64(&h_delta, self.d, self.k);
        let sigma_max = sigma[0];
        if sigma_max == 0.0_f64 {
            return Ok(h_xi);
        }

        let mut wt_xi = mat_t_mul(&w, &h_xi, self.d, self.k, self.k);
        let uz = mat_mul(&self.basis, &z, self.d, self.k, self.k);

        let mut op = vec![0.0_f64; self.d * self.k];
        for j in 0..self.k {
            let sig = sigma[j];
            if sig <= 1e-14_f64 * sigma_max {
                // Zero out inactive singular modes so arbitrary nullspace W columns never contribute.
                for c in 0..self.k {
                    wt_xi[j * self.k + c] = 0.0_f64;
                }
                continue;
            }
            let sin_s = sig.sin();
            let half_sin = (0.5_f64 * sig).sin();
            let cos_minus_1 = -2.0_f64 * half_sin * half_sin;
            for r in 0..self.d {
                let idx = r * self.k + j;
                op[idx] = -sin_s * uz[idx] + cos_minus_1 * w[idx];
            }
        }

        let corr = mat_mul(&op, &wt_xi, self.d, self.k, self.k);
        let mut out = h_xi;
        for i in 0..out.len() {
            out[i] += corr[i];
        }
        Ok(out)
    }
}

/// Intrinsic Fréchet / Karcher mean of subspaces on $\operatorname{Gr}(k, d)$ via Riemannian
/// gradient descent:
/// $$M_{t+1} = \exp_{M_t}\!\left(\frac{1}{N} \sum_{i=1}^{N} \log_{M_t}(U_i)\right).$$
pub fn karcher_mean(
    subspaces: &[GrassmannSubspace],
    max_iters: usize,
    tol: f64,
) -> Result<GrassmannSubspace, String> {
    if subspaces.is_empty() {
        return Err("karcher_mean requires at least one subspace".to_string());
    }
    if !tol.is_finite() || tol < 0.0_f64 {
        return Err(format!("tol must be finite and >= 0, got {tol}"));
    }
    let d = subspaces[0].d;
    let k = subspaces[0].k;
    for (idx, sub) in subspaces.iter().enumerate().skip(1) {
        if sub.d != d || sub.k != k {
            return Err(format!(
                "subspace {idx} has shape Gr({}, {}), expected Gr({k}, {d})",
                sub.k, sub.d
            ));
        }
    }
    if subspaces.len() == 1 {
        return Ok(subspaces[0].clone());
    }

    let mut mean = subspaces[0].clone();
    let inv_n = 1.0_f64 / (subspaces.len() as f64);

    for _iter in 0..max_iters {
        let mut avg_tan = vec![0.0_f64; d * k];
        for sub in subspaces {
            let log_v = mean.log_map(sub)?;
            for i in 0..avg_tan.len() {
                avg_tan[i] += log_v[i] * inv_n;
            }
        }
        let grad_norm = avg_tan.iter().map(|&v| v * v).sum::<f64>().sqrt();
        mean = mean.exp_map(&avg_tan)?;
        if grad_norm <= tol {
            break;
        }
    }

    Ok(mean)
}

/// Online Grassmannian geodesic velocity tracker and predictor for streaming subspace sequences
/// $\{U_0, U_1, \dots, U_t\} \subset \operatorname{Gr}(k, d)$ (e.g., top-$k$ spatial token
/// subspaces across `V-JEPA 2` video frames).
///
/// Maintains an exponentially smoothed tangent velocity $\Delta_t \in T_{U_t} \operatorname{Gr}(k, d)$
/// updated via exact parallel transport and basis-invariant gauge alignment, and extrapolates
/// future subspaces along the geodesic $U_{t+h} = \exp_{U_t}(h \cdot \Delta_t)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrassmannGeodesicPredictor {
    d: usize,
    k: usize,
    alpha: f64,
    current: Option<GrassmannSubspace>,
    velocity: Option<Vec<f64>>,
    steps_observed: usize,
}

impl GrassmannGeodesicPredictor {
    /// Create a new predictor on $\operatorname{Gr}(k, d)$ with EMA velocity smoothing factor
    /// `alpha ∈ (0.0, 1.0]` (`1.0` uses the latest instantaneous geodesic step; smaller values
    /// smooth across past parallel-transported steps).
    pub fn new(d: usize, k: usize, alpha: f64) -> Result<Self, String> {
        if k == 0 || d == 0 || k > d {
            return Err(format!(
                "GrassmannGeodesicPredictor requires 1 <= k <= d, got k={k}, d={d}"
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0_f64 || alpha > 1.0_f64 {
            return Err(format!("alpha must be in (0.0, 1.0], got {alpha}"));
        }
        Ok(Self {
            d,
            k,
            alpha,
            current: None,
            velocity: None,
            steps_observed: 0,
        })
    }

    /// Observe the next subspace `next` at time step `t + 1` and update the parallel-transported
    /// tangent velocity estimate in $T_{\text{next}} \operatorname{Gr}(k, d)$.
    pub fn observe(&mut self, next: &GrassmannSubspace) -> Result<(), String> {
        if next.d != self.d || next.k != self.k {
            return Err(format!(
                "observed subspace Gr({}, {}) does not match predictor Gr({}, {})",
                next.k, next.d, self.k, self.d
            ));
        }

        let new_velocity = if let Some(prev) = self.current.as_ref() {
            // Step tangent vector in T_{prev} Gr(k, d).
            let step_delta = prev.log_map(next)?;

            // Blend with previous velocity inside T_{prev} before parallel transport.
            let blended_at_prev = match self.velocity.as_ref() {
                None => step_delta.clone(),
                Some(old_vel) => {
                    let one_minus_a = 1.0_f64 - self.alpha;
                    step_delta
                        .iter()
                        .zip(old_vel.iter())
                        .map(|(&s, &v)| self.alpha * s + one_minus_a * v)
                        .collect()
                }
            };

            // Parallel-transport blended velocity along `step_delta` to `u_exp = exp_{prev}(step_delta)`.
            let vel_at_exp = prev.parallel_transport(&step_delta, &blended_at_prev)?;
            let u_exp = prev.exp_map(&step_delta)?;

            // Basis gauge alignment Q = u_exp^T * next ∈ O(k) maps horizontal vectors from
            // `u_exp`'s basis to `next`'s exact basis, preserving basis invariance.
            let align_q = mat_t_mul(&u_exp.basis, &next.basis, self.d, self.k, self.k);
            let vel_at_next = mat_mul(&vel_at_exp, &align_q, self.d, self.k, self.k);
            Some(next.project_tangent(&vel_at_next))
        } else {
            None
        };

        self.current = Some(next.clone());
        self.velocity = new_velocity;
        self.steps_observed += 1;

        Ok(())
    }

    /// Extrapolate `horizon` steps ahead along the current geodesic:
    /// $U_{t + h} = \exp_{U_t}(h \cdot \Delta_t)$.
    ///
    /// If only one subspace has been observed so far (velocity not yet initialized), returns the
    /// current subspace unchanged.
    pub fn predict(&self, horizon: f64) -> Result<GrassmannSubspace, String> {
        if !horizon.is_finite() {
            return Err(format!("horizon must be finite, got {horizon}"));
        }
        let curr = self
            .current
            .as_ref()
            .ok_or_else(|| "cannot predict before observing at least one subspace".to_string())?;
        match &self.velocity {
            None => Ok(curr.clone()),
            Some(vel) => {
                let scaled: Vec<f64> = vel.iter().map(|&v| v * horizon).collect();
                curr.exp_map(&scaled)
            }
        }
    }

    /// Most recently observed subspace, if any.
    pub fn current(&self) -> Option<&GrassmannSubspace> {
        self.current.as_ref()
    }

    /// Current horizontal tangent velocity at `current()`, if at least 2 subspaces were observed.
    pub fn velocity(&self) -> Option<&[f64]> {
        self.velocity.as_deref()
    }

    /// Total number of subspaces observed so far.
    pub fn steps_observed(&self) -> usize {
        self.steps_observed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_orthogonal(k: usize, seed: u64) -> Vec<f64> {
        GrassmannSubspace::random(k, k, seed)
            .expect("random O(k)")
            .basis
    }

    #[test]
    fn test_exact_basis_invariance_under_orthogonal_rotations() {
        let u = GrassmannSubspace::random(9, 3, 17).expect("u");
        let v = GrassmannSubspace::random(9, 3, 29).expect("v");

        let r1 = random_orthogonal(3, 101);
        let r2 = random_orthogonal(3, 202);

        let u_rot_mat = mat_mul(&u.basis, &r1, 9, 3, 3);
        let v_rot_mat = mat_mul(&v.basis, &r2, 9, 3, 3);
        let u_rot = GrassmannSubspace::from_matrix(&u_rot_mat, 9, 3).expect("u_rot");
        let v_rot = GrassmannSubspace::from_matrix(&v_rot_mat, 9, 3).expect("v_rot");

        let d_geo_orig = u.geodesic_distance(&v).expect("geo orig");
        let d_geo_rot = u_rot.geodesic_distance(&v_rot).expect("geo rot");
        assert!((d_geo_orig - d_geo_rot).abs() < 1e-12_f64);

        let d_chord_orig = u.chordal_distance(&v).expect("chord orig");
        let d_chord_rot = u_rot.chordal_distance(&v_rot).expect("chord rot");
        assert!((d_chord_orig - d_chord_rot).abs() < 1e-12_f64);

        let d_bc_orig = u.binet_cauchy_distance(&v).expect("bc orig");
        let d_bc_rot = u_rot.binet_cauchy_distance(&v_rot).expect("bc rot");
        assert!((d_bc_orig - d_bc_rot).abs() < 1e-12_f64);

        // Projection matrix U U^T is strictly basis-invariant.
        let p1 = u.projection_matrix();
        let p2 = u_rot.projection_matrix();
        let max_p_diff = p1
            .iter()
            .zip(p2.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_p_diff < 1e-12_f64);
    }

    #[test]
    fn test_exp_log_roundtrip_and_small_angle_precision() {
        let u = GrassmannSubspace::random(10, 4, 33).expect("u");
        let v = GrassmannSubspace::random(10, 4, 44).expect("v");

        let delta = u.log_map(&v).expect("log_map");
        // Verify horizontal tangency U^T Delta == 0.
        let ut_delta = mat_t_mul(&u.basis, &delta, 10, 4, 4);
        let max_tan_err = ut_delta
            .iter()
            .map(|&x| x.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_tan_err < 1e-12_f64);

        // Verify ||Delta||_F == geodesic_distance(u, v).
        let delta_norm = delta.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let geo_dist = u.geodesic_distance(&v).expect("geo");
        assert!((delta_norm - geo_dist).abs() < 1e-11_f64);

        // Verify exp_map(u, log_map(u, v)) recovers v with chordal distance < 1e-10.
        let v_rec = u.exp_map(&delta).expect("exp_map");
        let chord = v_rec.chordal_distance(&v).expect("chordal");
        assert!(
            chord < 1e-10_f64,
            "exp(log(v)) chordal distance {chord} >= 1e-10"
        );

        // Tiny perturbation at angle ~1e-8 tests Björck-Golub sine refinement accuracy.
        let tiny_delta: Vec<f64> = delta
            .iter()
            .map(|&x| x * (1e-8_f64 / delta_norm))
            .collect();
        let v_tiny = u.exp_map(&tiny_delta).expect("tiny exp");
        let d_tiny = u.geodesic_distance(&v_tiny).expect("tiny dist");
        assert!(
            (d_tiny - 1e-8_f64).abs() < 1e-14_f64,
            "small-angle geodesic distance drift: got {d_tiny:.16e}"
        );
    }

    #[test]
    fn test_geodesic_midpoint_and_karcher_mean() {
        let u = GrassmannSubspace::random(8, 3, 55).expect("u");
        let v = GrassmannSubspace::random(8, 3, 66).expect("v");

        let d_uv = u.geodesic_distance(&v).expect("d_uv");
        let mid = u.geodesic(&v, 0.5_f64).expect("midpoint");
        let d_um = u.geodesic_distance(&mid).expect("d_um");
        let d_mv = mid.geodesic_distance(&v).expect("d_mv");

        assert!((d_um - 0.5_f64 * d_uv).abs() < 1e-10_f64);
        assert!((d_mv - 0.5_f64 * d_uv).abs() < 1e-10_f64);

        // Karcher mean of two subspaces must coincide with their exact geodesic midpoint.
        let km = karcher_mean(&[u.clone(), v.clone()], 32, 1e-12_f64).expect("karcher_mean");
        let chord_km_mid = km.chordal_distance(&mid).expect("km vs mid");
        assert!(
            chord_km_mid < 1e-10_f64,
            "karcher_mean(u, v) vs midpoint chordal error {chord_km_mid}"
        );
    }

    #[test]
    fn test_parallel_transport_preserves_inner_product_and_tangency() {
        let u = GrassmannSubspace::random(8, 3, 71).expect("u");
        let mut rng = SplitMix64::new(72);

        let raw_delta: Vec<f64> = (0..24).map(|_| rng.next_normal_f64() * 0.2_f64).collect();
        let raw_xi1: Vec<f64> = (0..24).map(|_| rng.next_normal_f64()).collect();
        let raw_xi2: Vec<f64> = (0..24).map(|_| rng.next_normal_f64()).collect();

        let delta = u.project_tangent(&raw_delta);
        let xi1 = u.project_tangent(&raw_xi1);
        let xi2 = u.project_tangent(&raw_xi2);

        let u1 = u.exp_map(&delta).expect("u1");
        let pt1 = u.parallel_transport(&delta, &xi1).expect("pt1");
        let pt2 = u.parallel_transport(&delta, &xi2).expect("pt2");

        // Tangency at u1: U1^T pt1 == 0.
        let u1t_pt1 = mat_t_mul(&u1.basis, &pt1, 8, 3, 3);
        let max_tan = u1t_pt1.iter().map(|&x| x.abs()).fold(0.0_f64, f64::max);
        assert!(max_tan < 1e-11_f64);

        // Exact Frobenius inner product preservation: tr(pt1^T pt2) == tr(xi1^T xi2).
        let ip_before: f64 = xi1.iter().zip(xi2.iter()).map(|(&a, &b)| a * b).sum();
        let ip_after: f64 = pt1.iter().zip(pt2.iter()).map(|(&a, &b)| a * b).sum();
        assert!((ip_before - ip_after).abs() < 1e-11_f64);
    }

    #[test]
    fn test_geodesic_predictor_recovers_constant_velocity_flow_on_gr_3_8() {
        let u0 = GrassmannSubspace::standard(8, 3).expect("u0");
        let mut rng = SplitMix64::new(888);
        let raw_vel: Vec<f64> = (0..24).map(|_| rng.next_normal_f64()).collect();
        let proj_vel = u0.project_tangent(&raw_vel);
        let vel_norm = proj_vel.iter().map(|&v| v * v).sum::<f64>().sqrt();
        // Normalize step velocity to ||vel0||_F = 0.25 so every single-step principal angle
        // stays strictly inside the injectivity radius (< pi / 2).
        let vel0: Vec<f64> = proj_vel
            .into_iter()
            .map(|v| v * (0.25_f64 / vel_norm))
            .collect();

        // Generate constant-velocity geodesic trajectory U_t = exp_{U_0}(t * vel0),
        // scrambling each observed basis by an independent orthogonal matrix R_t ∈ O(3)
        // to stress-test exact basis invariance!
        let make_frame = |t: usize| -> GrassmannSubspace {
            let scaled: Vec<f64> = vel0.iter().map(|&v| v * (t as f64)).collect();
            let exact = u0.exp_map(&scaled).expect("geodesic frame");
            let rot = random_orthogonal(3, 500 + (t as u64));
            let scrambled = mat_mul(&exact.basis, &rot, 8, 3, 3);
            GrassmannSubspace::from_matrix(&scrambled, 8, 3).expect("scrambled frame")
        };

        let mut predictor = GrassmannGeodesicPredictor::new(8, 3, 0.5_f64).expect("predictor");
        for t in 0..=4 {
            let frame = make_frame(t);
            predictor.observe(&frame).expect("observe");
        }
        assert_eq!(predictor.steps_observed(), 5);

        // Extrapolate 1, 2, and 3 steps ahead and compare to exact ground-truth geodesic.
        for h in [1usize, 2, 3] {
            let pred = predictor.predict(h as f64).expect("predict");
            let truth = make_frame(4 + h);
            let err = pred.chordal_distance(&truth).expect("chordal err");
            assert!(
                err < 1e-8_f64,
                "horizon {h} geodesic extrapolation chordal error {err} >= 1e-8"
            );
        }
    }
}
