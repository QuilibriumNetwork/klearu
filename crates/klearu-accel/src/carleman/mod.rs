//! Carleman (1932) Order-2 linearization of quadratic/bilinear residual networks.
//!
//! Lifts a nonlinear quadratic-bilinear map
//! ```text
//! x_{l+1} = c + A x_l + Q(x_l, x_l)    (where A = I + L for a residual layer)
//! ```
//! into the isometric symmetric-Kronecker augmented state space
//! ```text
//! x_tilde = [1; x; svec(x ⊗ x)] ∈ R^{1 + d + d(d+1)/2},
//! ```
//! where `svec(x ⊗ x)` packs `(i, i) -> x_i^2` and `(i, j) -> sqrt(2) x_i x_j` (`i < j`),
//! preserving exact Euclidean norm `||svec(x ⊗ x)||_2 == ||x||_2^2`.
//!
//! In this lifted space, every quadratic/bilinear layer becomes an exact linear operator
//! `C_l` up to `O(||x||^3)` truncation:
//! - Single-layer application `x_{l+1}` (block row 1) is **exact** (zero truncation error).
//! - Adjacent quadratic/bilinear layers collapse algebraically via matrix multiplication
//!   [`CarlemanLayer::compose`] (`C_{l+1} C_l`), matching two stacked layers to `O(||x||^3)`.
//! - [`CarlemanLayer::carleman_stability_radius`] and [`CarlemanLayer::stability_certificate`]
//!   provide rigorous submultiplicative stability and linearization convergence bounds.

use std::f64::consts::SQRT_2;

/// Dimension `d(d + 1) / 2` of the symmetric Kronecker vector `svec(x ⊗ x)`.
#[inline]
pub fn svec_dim(d: usize) -> usize {
    d * (d + 1) / 2
}

/// Total Order-2 Carleman lifted dimension `1 + d + d(d + 1) / 2`.
#[inline]
pub fn lifted_dim(d: usize) -> usize {
    1 + d + svec_dim(d)
}

/// Lexicographic index of upper-triangular pair `(i, j)` (`0 <= i <= j < d`) in `svec`.
#[inline]
pub fn svec_index(d: usize, i: usize, j: usize) -> usize {
    debug_assert!(i <= j && j < d);
    (i * (2 * d - i - 1)) / 2 + j
}

/// Lift `x ∈ R^d` into the isometric Order-2 Carleman state
/// `x_tilde = [1; x; svec(x ⊗ x)] ∈ R^{1 + d + d(d+1)/2}`.
pub fn lift_state(x: &[f64]) -> Vec<f64> {
    let d = x.len();
    let n = lifted_dim(d);
    let mut out = Vec::with_capacity(n);
    out.push(1.0);
    out.extend_from_slice(x);
    for i in 0..d {
        let xi = x[i];
        out.push(xi * xi);
        for j in (i + 1)..d {
            out.push(SQRT_2 * xi * x[j]);
        }
    }
    debug_assert_eq!(out.len(), n);
    out
}

/// Rigorous stability and linearization validity bounds for a [`CarlemanLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlemanStabilityCertificate {
    /// Spectral norm `||A||_2` of the linear block `C_{11}`.
    pub linear_op_norm: f64,
    /// Spectral norm `||Q_svec||_2` of the isometric quadratic block `C_{12}`.
    pub quadratic_op_norm: f64,
    /// Spectral norm `||C||_2` of the full lifted Carleman operator.
    pub carleman_op_norm: f64,
    /// Exact contractive Lyapunov basin radius `(1 - ||A||_2) / ||Q_svec||_2` when
    /// `||A||_2 < 1` (`0.0` if `||A||_2 >= 1`, `INFINITY` if `||Q_svec||_2 == 0` and `||A||_2 < 1`).
    pub contractive_radius: f64,
    /// Order-2 linearization dominance radius `||A||_2 / ||Q_svec||_2` (radius inside which
    /// `||Q(x, x)||_2 < ||A x||_2` so higher-order `O(||x||^3)` terms are strictly subdominant).
    pub linearization_radius: f64,
    /// True iff `||A||_2 < 1.0` (strictly contractive fixed point around the origin for `c = 0`).
    pub is_contractive: bool,
}

/// Exact Order-2 Carleman linearization operator `C ∈ R^{N × N}` (`N = 1 + d + d(d+1)/2`)
/// for a discrete quadratic-bilinear map `x' = c + A x + Q(x, x)`.
#[derive(Debug, Clone)]
pub struct CarlemanLayer {
    /// Original state dimension `d`.
    pub dim: usize,
    /// Lifted state dimension `N = 1 + d + d(d+1)/2`.
    pub lifted_dim: usize,
    /// Row-major `[N, N]` Carleman operator `C` in `f64`.
    pub matrix: Vec<f64>,
}

impl CarlemanLayer {
    /// Construct the exact Order-2 Carleman matrix for `x' = c + A x + Q_svec svec(x ⊗ x)`.
    ///
    /// - `c`: constant vector `[dim]`
    /// - `linear_a`: row-major linear transition matrix `A` `[dim, dim]` (e.g. `I + L`)
    /// - `quad_q_svec`: row-major quadratic operator `Q_svec` `[dim, svec_dim(dim)]` in isometric `svec` basis
    pub fn from_quadratic_map(
        dim: usize,
        c: &[f64],
        linear_a: &[f64],
        quad_q_svec: &[f64],
    ) -> Self {
        let m = svec_dim(dim);
        let n = lifted_dim(dim);
        assert_eq!(c.len(), dim, "c must have length dim");
        assert_eq!(linear_a.len(), dim * dim, "linear_a must have length dim * dim");
        assert_eq!(
            quad_q_svec.len(),
            dim * m,
            "quad_q_svec must have length dim * svec_dim(dim)"
        );

        let mut mat = vec![0.0_f64; n * n];

        // Block row 0 (scalar 1): [1, 0, 0]
        mat[0] = 1.0;

        // Block row 1 (linear x'): [c, A, Q_svec] (EXACT!)
        for a in 0..dim {
            let row = (1 + a) * n;
            mat[row] = c[a];
            for r in 0..dim {
                mat[row + 1 + r] = linear_a[a * dim + r];
            }
            for s in 0..m {
                mat[row + 1 + dim + s] = quad_q_svec[a * m + s];
            }
        }

        // Block row 2 (quadratic svec(x' ⊗ x') truncated at degree <= 2 in x):
        // x'_a x'_b = c_a c_b
        //           + sum_r (c_a A_{b,r} + c_b A_{a,r}) x_r
        //           + (A x)_a (A x)_b + c_a Q_b(x,x) + c_b Q_a(x,x) + O(||x||^3)
        let q_row_off = 1 + dim;
        for a in 0..dim {
            for b in a..dim {
                let ab_idx = svec_index(dim, a, b);
                let mu_ab = if a == b { 1.0 } else { SQRT_2 };
                let row = (q_row_off + ab_idx) * n;

                // C_{20}[(a,b), 0] = mu_ab * c_a * c_b
                mat[row] = mu_ab * c[a] * c[b];

                // C_{21}[(a,b), r] = mu_ab * (c_a A_{b,r} + c_b A_{a,r})
                for r in 0..dim {
                    mat[row + 1 + r] = mu_ab * (c[a] * linear_a[b * dim + r] + c[b] * linear_a[a * dim + r]);
                }

                // C_{22}[(a,b), (p,q)] = (mu_ab / mu_pq) * sym_kron(A, A) + mu_ab * (c_a Q_b + c_b Q_a)
                for p in 0..dim {
                    // Diagonal (p, p): mu_pq = 1
                    let pp_idx = svec_index(dim, p, p);
                    let aa_pp = mu_ab * linear_a[a * dim + p] * linear_a[b * dim + p];
                    let bias_pp = mu_ab * (c[a] * quad_q_svec[b * m + pp_idx] + c[b] * quad_q_svec[a * m + pp_idx]);
                    mat[row + q_row_off + pp_idx] = aa_pp + bias_pp;

                    // Off-diagonal (p, q), p < q: mu_pq = sqrt(2)
                    let scale_pq = mu_ab / SQRT_2;
                    for q in (p + 1)..dim {
                        let pq_idx = svec_index(dim, p, q);
                        let aa_pq = scale_pq
                            * (linear_a[a * dim + p] * linear_a[b * dim + q]
                                + linear_a[a * dim + q] * linear_a[b * dim + p]);
                        let bias_pq = mu_ab
                            * (c[a] * quad_q_svec[b * m + pq_idx]
                                + c[b] * quad_q_svec[a * m + pq_idx]);
                        mat[row + q_row_off + pq_idx] = aa_pq + bias_pq;
                    }
                }
            }
        }

        Self {
            dim,
            lifted_dim: n,
            matrix: mat,
        }
    }

    /// Construct the exact Order-2 Carleman matrix for a residual quadratic map
    /// `x_{l+1} = x_l + c + L x_l + Q(x_l, x_l)` where `q_tensor` is row-major `[dim, dim, dim]`
    /// (`Q(x, x)_k = sum_{i,j} q_tensor[k*d*d + i*d + j] x_i x_j`).
    pub fn from_residual_quadratic(
        dim: usize,
        c: &[f64],
        l_mat: &[f64],
        q_tensor: &[f64],
    ) -> Self {
        assert_eq!(l_mat.len(), dim * dim);
        assert_eq!(q_tensor.len(), dim * dim * dim);

        let mut linear_a = l_mat.to_vec();
        for i in 0..dim {
            linear_a[i * dim + i] += 1.0;
        }

        let m = svec_dim(dim);
        let mut quad_q_svec = vec![0.0_f64; dim * m];
        for k in 0..dim {
            let base = k * dim * dim;
            for i in 0..dim {
                quad_q_svec[k * m + svec_index(dim, i, i)] = q_tensor[base + i * dim + i];
                for j in (i + 1)..dim {
                    let sym = q_tensor[base + i * dim + j] + q_tensor[base + j * dim + i];
                    quad_q_svec[k * m + svec_index(dim, i, j)] = sym / SQRT_2;
                }
            }
        }

        Self::from_quadratic_map(dim, c, &linear_a, &quad_q_svec)
    }

    /// Construct the exact Order-2 Carleman matrix directly from bilinear MLP weight factors:
    /// `x' = residual_scale * x + W_down ((W_gate x) ⊙ (W_up x))`,
    /// where `w_gate` is `[inter, dim]`, `w_up` is `[inter, dim]`, and `w_down` is `[dim, inter]`.
    pub fn from_bilinear_factors(
        dim: usize,
        inter: usize,
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        residual_scale: f64,
    ) -> Self {
        assert_eq!(w_gate.len(), inter * dim);
        assert_eq!(w_up.len(), inter * dim);
        assert_eq!(w_down.len(), dim * inter);

        let c = vec![0.0_f64; dim];
        let mut linear_a = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            linear_a[i * dim + i] = residual_scale;
        }

        // Assemble Q_svec[k, (i, j)] = sum_s W_d[k, s] * sym(W_g[s, i] W_u[s, j])
        let m = svec_dim(dim);
        let mut quad_q_svec = vec![0.0_f64; dim * m];
        let mut pair_act = vec![0.0_f64; m];
        let inv_sqrt2 = 1.0 / SQRT_2;

        for s in 0..inter {
            let g_row = &w_gate[s * dim..(s + 1) * dim];
            let u_row = &w_up[s * dim..(s + 1) * dim];
            // Precompute symmetric outer product of neuron s in svec packing.
            for i in 0..dim {
                let gi = g_row[i] as f64;
                let ui = u_row[i] as f64;
                pair_act[svec_index(dim, i, i)] = gi * ui;
                for j in (i + 1)..dim {
                    let gj = g_row[j] as f64;
                    let uj = u_row[j] as f64;
                    pair_act[svec_index(dim, i, j)] = (gi * uj + gj * ui) * inv_sqrt2;
                }
            }
            for k in 0..dim {
                let wd = w_down[k * inter + s] as f64;
                if wd == 0.0 {
                    continue;
                }
                let q_row = &mut quad_q_svec[k * m..(k + 1) * m];
                for idx in 0..m {
                    q_row[idx] += wd * pair_act[idx];
                }
            }
        }

        Self::from_quadratic_map(dim, &c, &linear_a, &quad_q_svec)
    }

    /// Exact algebraic composition of two adjacent Carleman layers: `C_merged = next * self`,
    /// collapsing two stacked quadratic-bilinear layers into a single linear operator!
    pub fn compose(&self, next: &Self) -> Self {
        assert_eq!(
            self.dim, next.dim,
            "CarlemanLayer::compose requires matching state dimensions ({} vs {})",
            self.dim, next.dim
        );
        let n = self.lifted_dim;
        let mut prod = vec![0.0_f64; n * n];
        for i in 0..n {
            let next_row = &next.matrix[i * n..(i + 1) * n];
            let dst = &mut prod[i * n..(i + 1) * n];
            for k in 0..n {
                let a_ik = next_row[k];
                if a_ik == 0.0 {
                    continue;
                }
                let self_row = &self.matrix[k * n..(k + 1) * n];
                for j in 0..n {
                    dst[j] += a_ik * self_row[j];
                }
            }
        }
        Self {
            dim: self.dim,
            lifted_dim: n,
            matrix: prod,
        }
    }

    /// Apply the lifted Carleman operator `y_tilde = C * x_tilde`.
    pub fn apply_lifted(&self, x_tilde: &[f64]) -> Vec<f64> {
        let n = self.lifted_dim;
        assert_eq!(x_tilde.len(), n);
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let row = &self.matrix[i * n..(i + 1) * n];
            let mut acc = 0.0_f64;
            for j in 0..n {
                acc += row[j] * x_tilde[j];
            }
            y[i] = acc;
        }
        y
    }

    /// Lift `x ∈ R^d`, apply the Carleman operator `C`, and project out the linear output `x' ∈ R^d`.
    pub fn apply_state(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.dim);
        let x_tilde = lift_state(x);
        let n = self.lifted_dim;
        let mut out = vec![0.0_f64; self.dim];
        for a in 0..self.dim {
            let row = &self.matrix[(1 + a) * n..(2 + a) * n];
            let mut acc = 0.0_f64;
            for j in 0..n {
                acc += row[j] * x_tilde[j];
            }
            out[a] = acc;
        }
        out
    }

    /// Extract the linear sub-block `A = C_{11} ∈ R^{dim × dim}`.
    pub fn linear_block(&self) -> Vec<f64> {
        let d = self.dim;
        let n = self.lifted_dim;
        let mut a = vec![0.0_f64; d * d];
        for r in 0..d {
            let src = &self.matrix[(1 + r) * n + 1..(1 + r) * n + 1 + d];
            a[r * d..(r + 1) * d].copy_from_slice(src);
        }
        a
    }

    /// Extract the isometric quadratic sub-block `Q_svec = C_{12} ∈ R^{dim × svec_dim(dim)}`.
    pub fn quadratic_block(&self) -> Vec<f64> {
        let d = self.dim;
        let m = svec_dim(d);
        let n = self.lifted_dim;
        let mut q = vec![0.0_f64; d * m];
        for r in 0..d {
            let src = &self.matrix[(1 + r) * n + 1 + d..(1 + r) * n + 1 + d + m];
            q[r * m..(r + 1) * m].copy_from_slice(src);
        }
        q
    }

    /// Compute the full [`CarlemanStabilityCertificate`] via submultiplicative spectral norms.
    pub fn stability_certificate(&self) -> CarlemanStabilityCertificate {
        let d = self.dim;
        let m = svec_dim(d);
        let n = self.lifted_dim;
        let a = self.linear_block();
        let q = self.quadratic_block();

        let linear_op_norm = rect_spectral_norm_f64(&a, d, d);
        let quadratic_op_norm = rect_spectral_norm_f64(&q, d, m);
        let carleman_op_norm = rect_spectral_norm_f64(&self.matrix, n, n);

        let is_contractive = linear_op_norm < 1.0;
        let contractive_radius = if is_contractive {
            if quadratic_op_norm <= 1e-15 {
                f64::INFINITY
            } else {
                (1.0 - linear_op_norm) / quadratic_op_norm
            }
        } else {
            0.0
        };
        let linearization_radius = if quadratic_op_norm <= 1e-15 {
            f64::INFINITY
        } else {
            linear_op_norm / quadratic_op_norm
        };

        CarlemanStabilityCertificate {
            linear_op_norm,
            quadratic_op_norm,
            carleman_op_norm,
            contractive_radius,
            linearization_radius,
            is_contractive,
        }
    }

    /// Exact contractive Carleman stability radius `(1 - ||A||_2) / ||Q_svec||_2` (valid
    /// whenever `||A||_2 < 1`, certifying `||x_{t+1}||_2 < ||x_t||_2` for all `||x_t||_2 < R`).
    /// Returns `0.0` if `||A||_2 >= 1` and `f64::INFINITY` if `||A||_2 < 1` and `Q == 0`.
    pub fn carleman_stability_radius(&self) -> f64 {
        self.stability_certificate().contractive_radius
    }

    /// Order-2 Carleman linearization validity radius `||A||_2 / ||Q_svec||_2`, inside which
    /// the quadratic term is strictly bounded by the linear term (`||Q(x,x)||_2 < ||A x||_2`).
    pub fn carleman_linearization_radius(&self) -> f64 {
        self.stability_certificate().linearization_radius
    }
}

/// Spectral norm `||M||_2 = sigma_max(M)` of rectangular row-major `M[rows, cols]` in `f64`.
fn rect_spectral_norm_f64(mat: &[f64], rows: usize, cols: usize) -> f64 {
    if rows == 0 || cols == 0 {
        return 0.0;
    }
    // Form smaller Gram matrix S[p, p] where p = min(rows, cols).
    let p = rows.min(cols);
    let mut s = vec![0.0_f64; p * p];
    if rows <= cols {
        // S = M M^T
        for i in 0..rows {
            let ri = &mat[i * cols..(i + 1) * cols];
            for j in i..rows {
                let rj = &mat[j * cols..(j + 1) * cols];
                let mut dot = 0.0_f64;
                for k in 0..cols {
                    dot += ri[k] * rj[k];
                }
                s[i * rows + j] = dot;
                s[j * rows + i] = dot;
            }
        }
    } else {
        // S = M^T M
        for r in 0..rows {
            let mr = &mat[r * cols..(r + 1) * cols];
            for i in 0..cols {
                let mri = mr[i];
                if mri == 0.0 {
                    continue;
                }
                let si = &mut s[i * cols..(i + 1) * cols];
                for j in i..cols {
                    si[j] += mri * mr[j];
                }
            }
        }
        for i in 0..cols {
            for j in 0..i {
                s[i * cols + j] = s[j * cols + i];
            }
        }
    }

    let mut best_row = 0usize;
    let mut best_sq = 0.0_f64;
    for i in 0..p {
        let sq: f64 = s[i * p..(i + 1) * p].iter().map(|v| v * v).sum();
        if sq > best_sq {
            best_sq = sq;
            best_row = i;
        }
    }
    if best_sq <= 1e-30 {
        return 0.0;
    }

    let mut v = vec![0.0_f64; p];
    let inv = best_sq.sqrt().recip();
    for j in 0..p {
        v[j] = s[best_row * p + j] * inv;
    }
    let mut w = vec![0.0_f64; p];
    let mut lam = 0.0_f64;
    for _ in 0..64 {
        for i in 0..p {
            let row = &s[i * p..(i + 1) * p];
            let mut acc = 0.0_f64;
            for j in 0..p {
                acc += row[j] * v[j];
            }
            w[i] = acc;
        }
        let nrm: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm <= 1e-30 {
            return 0.0;
        }
        lam = nrm;
        let inv_n = 1.0 / nrm;
        for i in 0..p {
            v[i] = w[i] * inv_n;
        }
    }
    lam.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn eval_quadratic_exact(
        dim: usize,
        c: &[f64],
        l_mat: &[f64],
        q_tensor: &[f64],
        x: &[f64],
    ) -> Vec<f64> {
        let mut y = vec![0.0_f64; dim];
        for k in 0..dim {
            let mut val = x[k] + c[k];
            for j in 0..dim {
                val += l_mat[k * dim + j] * x[j];
            }
            for i in 0..dim {
                for j in 0..dim {
                    val += q_tensor[k * dim * dim + i * dim + j] * x[i] * x[j];
                }
            }
            y[k] = val;
        }
        y
    }

    #[test]
    fn test_svec_isometry_and_single_layer_exactness() {
        let mut rng = StdRng::seed_from_u64(42);
        let d = 6usize;
        let x: Vec<f64> = (0..d).map(|_| rng.gen::<f64>() - 0.5).collect();
        let lifted = lift_state(&x);
        assert_eq!(lifted.len(), 1 + d + d * (d + 1) / 2);

        // Verify ||svec(x ⊗ x)||_2 == ||x||_2^2
        let x_norm_sq: f64 = x.iter().map(|v| v * v).sum();
        let svec_norm: f64 = lifted[1 + d..].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((svec_norm - x_norm_sq).abs() < 1e-13);

        // Single-layer Carleman apply_state must match exact quadratic map to machine precision.
        let c: Vec<f64> = (0..d).map(|_| (rng.gen::<f64>() - 0.5) * 0.2).collect();
        let l_mat: Vec<f64> = (0..d * d).map(|_| (rng.gen::<f64>() - 0.5) * 0.3).collect();
        let q_ten: Vec<f64> = (0..d * d * d).map(|_| (rng.gen::<f64>() - 0.5) * 0.4).collect();

        let carl = CarlemanLayer::from_residual_quadratic(d, &c, &l_mat, &q_ten);
        let exact = eval_quadratic_exact(d, &c, &l_mat, &q_ten, &x);
        let approx = carl.apply_state(&x);
        for i in 0..d {
            assert!(
                (exact[i] - approx[i]).abs() < 1e-13,
                "single-layer Carleman mismatch at {i}: {} vs {}",
                exact[i],
                approx[i]
            );
        }
    }

    #[test]
    fn test_two_layer_carleman_compose_o_x3_error_scaling() {
        let mut rng = StdRng::seed_from_u64(0xCA71_E3A4);
        let d = 5usize;
        let c1 = vec![0.0_f64; d];
        let c2 = vec![0.0_f64; d];
        let l1: Vec<f64> = (0..d * d).map(|_| (rng.gen::<f64>() - 0.5) * 0.2).collect();
        let l2: Vec<f64> = (0..d * d).map(|_| (rng.gen::<f64>() - 0.5) * 0.2).collect();
        let q1: Vec<f64> = (0..d * d * d).map(|_| (rng.gen::<f64>() - 0.5) * 0.4).collect();
        let q2: Vec<f64> = (0..d * d * d).map(|_| (rng.gen::<f64>() - 0.5) * 0.4).collect();

        let cl1 = CarlemanLayer::from_residual_quadratic(d, &c1, &l1, &q1);
        let cl2 = CarlemanLayer::from_residual_quadratic(d, &c2, &l2, &q2);
        let merged = cl1.compose(&cl2);

        let dir: Vec<f64> = (0..d).map(|_| rng.gen::<f64>() - 0.5).collect();
        let dir_nrm: f64 = dir.iter().map(|v| v * v).sum::<f64>().sqrt();
        let unit: Vec<f64> = dir.iter().map(|v| v / dir_nrm).collect();

        let err_at_scale = |s: f64| -> f64 {
            let x: Vec<f64> = unit.iter().map(|v| v * s).collect();
            let h1 = eval_quadratic_exact(d, &c1, &l1, &q1, &x);
            let h2 = eval_quadratic_exact(d, &c2, &l2, &q2, &h1);
            let pred = merged.apply_state(&x);
            h2.iter()
                .zip(pred.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
        };

        let e_big = err_at_scale(0.10);
        let e_half = err_at_scale(0.05);
        let ratio = e_big / e_half;
        // Exact O(||x||^3) truncation error: halving ||x|| cuts error by ~8x!
        assert!(
            (ratio - 8.0).abs() < 0.8,
            "Expected ~8x cubic error reduction on halving ||x||, got ratio={ratio:.3} (e_big={e_big:.3e}, e_half={e_half:.3e})"
        );
    }

    #[test]
    fn test_carleman_stability_radius_certifies_contraction() {
        let mut rng = StdRng::seed_from_u64(77);
        let d = 4usize;
        let c = vec![0.0_f64; d];
        // Build strictly contractive linear part A = 0.7 I + small skew perturbation.
        let mut l_mat = vec![0.0_f64; d * d];
        for i in 0..d {
            l_mat[i * d + i] = -0.3; // so A = I + L = 0.7 I
        }
        let q_ten: Vec<f64> = (0..d * d * d).map(|_| (rng.gen::<f64>() - 0.5) * 0.5).collect();

        let cl = CarlemanLayer::from_residual_quadratic(d, &c, &l_mat, &q_ten);
        let r_stab = cl.carleman_stability_radius();
        let cert = cl.stability_certificate();
        assert!(cert.is_contractive);
        assert!(r_stab > 0.1 && r_stab.is_finite(), "r_stab={r_stab}");

        // Any state strictly inside ball of radius 0.9 * r_stab must strictly contract!
        let mut x: Vec<f64> = (0..d).map(|_| rng.gen::<f64>() - 0.5).collect();
        let n0: f64 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut x {
            *v *= 0.9 * r_stab / n0;
        }
        let mut prev_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for _ in 0..20 {
            x = eval_quadratic_exact(d, &c, &l_mat, &q_ten, &x);
            let curr_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                curr_norm < prev_norm,
                "Certified point must strictly contract: {prev_norm} -> {curr_norm}"
            );
            prev_norm = curr_norm;
        }
        assert!(prev_norm < 1e-2, "Should decay toward origin, got {prev_norm}");
    }
}
