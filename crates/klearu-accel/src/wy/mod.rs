//! Compact WY representation of Householder orthogonal chains
//! ($Q = H_0 H_1 \cdots H_{k-1} = I - Y T Y^T$, Bischof–Van Loan 1987 / Schreiber–Van Loan 1989).
//!
//! Storing $k$ Householder reflections in compact WY form requires only $O(d k)$ parameters
//! instead of $O(d^2)$ for a dense orthogonal matrix, executes forward and exact inverse
//! batched rotations in 3 small BLAS-3 `SGEMM` calls (`O(B d k + B k^2)`), and satisfies
//! $Q^T Q = Q Q^T = I_d$ analytically to floating-point precision.
//!
//! ## Layout & Convention
//!
//! - `y` has shape `[dim, k]` row-major: column `j` is the unit-normalized Householder
//!   vector $v_j \in \mathbb{R}^{\text{dim}}$ (or zero if degenerate).
//! - `t` has shape `[k, k]` row-major upper triangular such that
//!   $Q = H_0 H_1 \cdots H_{k-1} = I - Y T Y^T$ exactly.
//! - Batched inputs `x` have standard ML layout `[batch, dim]` row-major (each row `b` is
//!   a vector $x_b \in \mathbb{R}^{\text{dim}}$):
//!   - [`CompactWy::apply`] / [`CompactWy::apply_rows`] computes $y_b = Q x_b$, i.e.
//!     $\text{Out} = X Q^T = X - ((X Y) T^T) Y^T$.
//!   - [`CompactWy::apply_inverse`] / [`CompactWy::apply_right`] / [`CompactWy::backward_input`]
//!     computes $x_b = Q^T y_b$, i.e. $\text{Out} = Y_{\text{in}} Q = Y_{\text{in}} - ((Y_{\text{in}} Y) T) Y^T$.

use crate::blas::{sgemm_nn, sgemm_nt, sgemm_tn};

/// Compact WY orthogonal operator $Q = H_0 H_1 \cdots H_{k-1} = I - Y T Y^T$.
#[derive(Debug, Clone)]
pub struct CompactWy {
    /// Householder basis matrix `Y` of shape `[dim, k]` (row-major).
    /// Each nonzero column `j` is unit-normalized (`||v_j||_2 == 1`).
    pub y: Vec<f32>,
    /// Upper-triangular triangular factor `T` of shape `[k, k]` (row-major).
    pub t: Vec<f32>,
    /// Ambient vector dimension `d`.
    pub dim: usize,
    /// Number of Householder reflections `k`.
    pub k: usize,
}

impl CompactWy {
    /// Construct the `dim × dim` identity operator (`k = 0`).
    pub fn identity(dim: usize) -> Self {
        Self {
            y: Vec::new(),
            t: Vec::new(),
            dim,
            k: 0,
        }
    }

    /// Build a [`CompactWy`] operator representing $Q = H_0 H_1 \cdots H_{k-1}$ from a slice
    /// of Householder vectors `vectors`, where $H_j = I - \beta_j v_j v_j^T$ with
    /// $\beta_j = 2 / \|v_j\|_2^2$ (stored unit-normalized with $\beta_j = 2$, or $\beta_j = 0$
    /// if a vector has norm `< 1e-12`).
    ///
    /// Uses the exact Schreiber–Van Loan / Bischof–Van Loan recurrence for upper-triangular `T`:
    ///
    /// $$(I - Y_j T_j Y_j^T)(I - \beta_j v_j v_j^T) = I - [Y_j, v_j] \begin{bmatrix} T_j & -\beta_j T_j Y_j^T v_j \\ 0 & \beta_j \end{bmatrix} [Y_j, v_j]^T.$$
    pub fn from_householders(dim: usize, vectors: &[Vec<f32>]) -> Self {
        let k = vectors.len();
        if k == 0 || dim == 0 {
            for v in vectors {
                assert_eq!(v.len(), dim, "Householder vector length mismatch");
            }
            return Self::identity(dim);
        }

        let mut y = vec![0.0f32; dim * k];
        let mut t = vec![0.0f32; k * k];
        let mut dots = vec![0.0f32; k];

        for (j, vec_j) in vectors.iter().enumerate() {
            assert_eq!(
                vec_j.len(),
                dim,
                "Householder vector {j} has length {}, expected {dim}",
                vec_j.len()
            );

            let norm_sq: f64 = vec_j.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let norm = norm_sq.sqrt();
            if norm < 1e-12 {
                // Degenerate zero Householder -> identity factor H_j = I.
                continue;
            }

            let inv_norm = (1.0 / norm) as f32;
            let beta = 2.0f32;

            // Store unit-normalized v_j into column j of Y [dim, k].
            for r in 0..dim {
                y[r * k + j] = vec_j[r] * inv_norm;
            }

            // Compute w = Y[:, 0..j]^T v_j in f64 for high precision.
            for col in 0..j {
                let mut acc = 0.0f64;
                for r in 0..dim {
                    acc += (y[r * k + col] as f64) * (y[r * k + j] as f64);
                }
                dots[col] = acc as f32;
            }

            // T[0..j, j] = -beta * T[0..j, 0..j] @ w (T is upper triangular).
            for i in 0..j {
                let mut sum = 0.0f64;
                for col in i..j {
                    sum += (t[i * k + col] as f64) * (dots[col] as f64);
                }
                t[i * k + j] = (-(beta as f64) * sum) as f32;
            }
            t[j * k + j] = beta;
        }

        Self { y, t, dim, k }
    }

    /// Number of stored scalar parameters in `Y` (`dim * k`).
    #[inline]
    pub fn param_count(&self) -> usize {
        self.dim * self.k
    }

    /// Apply $Q$ to a batch of row vectors `x` of shape `[batch, dim]`:
    /// computes `out_b = Q x_b`, i.e., `Out = X Q^T = X - ((X Y) T^T) Y^T`,
    /// using 3 compact BLAS-3 `SGEMM` calls.
    pub fn apply(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        let expected = batch * self.dim;
        assert_eq!(x.len(), expected, "x length must equal batch * dim");
        assert_eq!(out.len(), expected, "out length must equal batch * dim");

        if batch == 0 || self.dim == 0 {
            return;
        }
        out.copy_from_slice(x);
        if self.k == 0 {
            return;
        }

        let k = self.k;
        let d = self.dim;

        // 1. W1[batch, k] = X[batch, d] @ Y[d, k]
        let mut w1 = vec![0.0f32; batch * k];
        sgemm_nn(batch, k, d, 1.0, x, d, &self.y, k, 0.0, &mut w1, k);

        // 2. W2[batch, k] = W1[batch, k] @ T[k, k]^T
        let mut w2 = vec![0.0f32; batch * k];
        sgemm_nt(batch, k, k, 1.0, &w1, k, &self.t, k, 0.0, &mut w2, k);

        // 3. Out[batch, d] = Out[batch, d] - W2[batch, k] @ Y[d, k]^T
        sgemm_nt(batch, d, k, -1.0, &w2, k, &self.y, k, 1.0, out, d);
    }

    /// Alias for [`CompactWy::apply`]: maps each row $x_b \mapsto Q x_b$ (`Out = X Q^T`).
    #[inline]
    pub fn apply_rows(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        self.apply(x, batch, out);
    }

    /// Apply the exact analytical inverse $Q^T = Q^{-1}$ to a batch of row vectors `y`
    /// of shape `[batch, dim]`: computes `out_b = Q^T y_b`, i.e.,
    /// `Out = Y_in Q = Y_in - ((Y_in Y) T) Y^T`.
    pub fn apply_inverse(&self, y: &[f32], batch: usize, out: &mut [f32]) {
        let expected = batch * self.dim;
        assert_eq!(y.len(), expected, "y length must equal batch * dim");
        assert_eq!(out.len(), expected, "out length must equal batch * dim");

        if batch == 0 || self.dim == 0 {
            return;
        }
        out.copy_from_slice(y);
        if self.k == 0 {
            return;
        }

        let k = self.k;
        let d = self.dim;

        // 1. W1[batch, k] = Y_in[batch, d] @ Y[d, k]
        let mut w1 = vec![0.0f32; batch * k];
        sgemm_nn(batch, k, d, 1.0, y, d, &self.y, k, 0.0, &mut w1, k);

        // 2. W2[batch, k] = W1[batch, k] @ T[k, k]
        let mut w2 = vec![0.0f32; batch * k];
        sgemm_nn(batch, k, k, 1.0, &w1, k, &self.t, k, 0.0, &mut w2, k);

        // 3. Out[batch, d] = Out[batch, d] - W2[batch, k] @ Y[d, k]^T
        sgemm_nt(batch, d, k, -1.0, &w2, k, &self.y, k, 1.0, out, d);
    }

    /// Right-multiply a row-major weight matrix `W[rows, dim]` by `Q`: computes `Out = W Q`.
    ///
    /// Since row `r` of `W Q` is $w_r^T Q = (Q^T w_r)^T$, this is identical to
    /// [`CompactWy::apply_inverse`].
    #[inline]
    pub fn apply_right(&self, w: &[f32], rows: usize, out: &mut [f32]) {
        self.apply_inverse(w, rows, out);
    }

    /// Exact backward pass with respect to the input of [`CompactWy::apply`]:
    /// given `dy` (`[batch, dim]`), computes `dx_b = Q^T dy_b` since $Q$ is orthogonal.
    #[inline]
    pub fn backward_input(&self, dy: &[f32], batch: usize, dx: &mut [f32]) {
        self.apply_inverse(dy, batch, dx);
    }

    /// Materialize the explicit `[dim, dim]` row-major orthogonal matrix `Q` (for diagnostics/tests).
    pub fn to_dense(&self) -> Vec<f32> {
        let d = self.dim;
        let mut eye = vec![0.0f32; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let mut q = vec![0.0f32; d * d];
        // apply_inverse computes I @ Q = Q.
        self.apply_inverse(&eye, d, &mut q);
        q
    }

    /// Fit a rank-`k` Householder WY rotation `Q` (`in_f × in_f`) that maps the top-`k`
    /// heavy-tail / principal right singular directions of `W[out_f, in_f]` onto maximally
    /// flat orthonormal Hadamard/DCT directions ($O(1/\sqrt{\text{in\_f}})$), slashing
    /// peak weight coherence $\max |W Q| / \operatorname{rms}(W)$.
    pub fn fit_outlier_alignment(w: &[f32], out_f: usize, in_f: usize, k: usize) -> Self {
        assert_eq!(w.len(), out_f * in_f, "w length must equal out_f * in_f");
        if k == 0 || out_f == 0 || in_f <= 1 {
            return Self::identity(in_f);
        }

        let k_eff = k.min(in_f).min(out_f);

        // 1. Extract top-k_eff right singular directions of W via subspace iteration on W^T W.
        let mut u = extract_top_right_singular_vectors(w, out_f, in_f, k_eff, 16);
        let r_actual = u.len();
        if r_actual == 0 {
            return Self::identity(in_f);
        }

        // 2. Construct r_actual orthonormal maximally-flat target vectors in R^{in_f}:
        //    exact Walsh–Hadamard rows (±1/sqrt(in_f)) when in_f is a power of 2,
        //    otherwise exact orthonormal DCT-II basis vectors (<= sqrt(2/in_f)).
        let targets = flat_orthonormal_targets(in_f, r_actual);

        // 3. Inductively construct r_actual Householder reflections H_0, ..., H_{r-1} so that
        //    Q^T u_j = (H_{r-1} ... H_1 H_0) u_j = ±t_j for every j = 0..r_actual,
        //    which implies u_j^T Q = ±t_j^T and spreads all top-r spikes uniformly across W Q.
        let mut householders: Vec<Vec<f32>> = Vec::with_capacity(r_actual);
        for j in 0..r_actual {
            let uj = &u[j];
            let tj = &targets[j];

            let dot: f64 = uj
                .iter()
                .zip(tj.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();

            // Choose target sign s_j in {-1, +1} to maximize ||u_j - s_j t_j||_2 >= sqrt(2),
            // completely avoiding catastrophic cancellation.
            let sign = if dot <= 0.0 { 1.0f32 } else { -1.0f32 };

            let mut vj = vec![0.0f32; in_f];
            let mut norm_sq = 0.0f64;
            for p in 0..in_f {
                let d = uj[p] - sign * tj[p];
                vj[p] = d;
                norm_sq += (d as f64) * (d as f64);
            }
            let norm = norm_sq.sqrt();
            if norm < 1e-10 {
                continue;
            }
            let inv_norm = (1.0 / norm) as f32;
            for x in vj.iter_mut() {
                *x *= inv_norm;
            }

            // Apply H_j = I - 2 v_j v_j^T to remaining source vectors u_{j+1..r_actual}
            // so each subsequent u_m stays orthogonal to span(t_0..t_j).
            for m in (j + 1)..r_actual {
                let proj: f64 = vj
                    .iter()
                    .zip(u[m].iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let scale = (2.0 * proj) as f32;
                for p in 0..in_f {
                    u[m][p] -= scale * vj[p];
                }
                // Re-orthogonalize against targets[0..=j] to eliminate floating-point drift.
                for prev in 0..=j {
                    let tp: f64 = targets[prev]
                        .iter()
                        .zip(u[m].iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum();
                    if tp.abs() > 1e-12 {
                        let s = tp as f32;
                        for p in 0..in_f {
                            u[m][p] -= s * targets[prev][p];
                        }
                    }
                }
                let n2: f64 = u[m].iter().map(|&x| (x as f64) * (x as f64)).sum();
                let n = n2.sqrt();
                if n > 1e-12 {
                    let inv = (1.0 / n) as f32;
                    for x in u[m].iter_mut() {
                        *x *= inv;
                    }
                }
            }

            householders.push(vj);
        }

        Self::from_householders(in_f, &householders)
    }
}

/// Peak coherence $\max_i |w_i| / \operatorname{rms}(w)$ of a weight tensor (`0.0` if all zero).
pub fn peak_coherence(w: &[f32]) -> f32 {
    if w.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for &v in w {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        sum_sq += (v as f64) * (v as f64);
    }
    let rms = (sum_sq / w.len() as f64).sqrt() as f32;
    if rms < 1e-12 {
        0.0
    } else {
        max_abs / rms
    }
}

/// Extract up to `k` orthonormal dominant right singular vectors of `W[out_f, in_f]`
/// via BLAS-3 subspace iteration on $W^T W$ with two-pass Modified Gram–Schmidt.
fn extract_top_right_singular_vectors(
    w: &[f32],
    out_f: usize,
    in_f: usize,
    k: usize,
    iters: usize,
) -> Vec<Vec<f32>> {
    // Rank columns by energy so axis-aligned outlier spikes converge immediately on iter 1,
    // blended with a deterministic dense perturbation so non-axis spikes are always captured.
    let mut col_energy: Vec<(usize, f64)> = (0..in_f)
        .map(|c| {
            let mut e = 0.0f64;
            for r in 0..out_f {
                let v = w[r * in_f + c] as f64;
                e += v * v;
            }
            (c, e)
        })
        .collect();
    col_energy.sort_by(|a, b| b.1.total_cmp(&a.1));

    // U is stored row-major [in_f, k].
    let mut u = vec![0.0f32; in_f * k];
    for j in 0..k {
        let top_c = col_energy[j].0;
        u[top_c * k + j] = 1.0;
        for r in 0..in_f {
            let seed = ((r as u64).wrapping_mul(6364136223846793005)
                ^ (j as u64).wrapping_mul(1442695040888963407)
                ^ 0x9E3779B97F4A7C15)
                .wrapping_mul(0xBF58476D1CE4E5B9);
            let frac = ((seed >> 40) as f32 / ((1u32 << 24) as f32)) - 0.5;
            u[r * k + j] += 0.1 * frac;
        }
    }
    orthonormalize_columns(&mut u, in_f, k);

    let mut z = vec![0.0f32; out_f * k];
    let mut g = vec![0.0f32; in_f * k];

    for _ in 0..iters {
        // Z[out_f, k] = W[out_f, in_f] @ U[in_f, k]
        sgemm_nn(out_f, k, in_f, 1.0, w, in_f, &u, k, 0.0, &mut z, k);
        // G[in_f, k] = W^T[in_f, out_f] @ Z[out_f, k]
        sgemm_tn(in_f, k, out_f, 1.0, w, in_f, &z, k, 0.0, &mut g, k);
        u.copy_from_slice(&g);
        let active = orthonormalize_columns(&mut u, in_f, k);
        if active == 0 {
            return Vec::new();
        }
    }

    // Final Z = W U to measure singular values ||W u_j||_2 and drop numerical zero directions.
    sgemm_nn(out_f, k, in_f, 1.0, w, in_f, &u, k, 0.0, &mut z, k);
    let mut cols: Vec<(f64, Vec<f32>)> = Vec::with_capacity(k);
    for j in 0..k {
        let mut u_norm_sq = 0.0f64;
        let mut col = vec![0.0f32; in_f];
        for r in 0..in_f {
            let v = u[r * k + j];
            col[r] = v;
            u_norm_sq += (v as f64) * (v as f64);
        }
        if u_norm_sq < 0.5 {
            continue;
        }
        let mut z_norm_sq = 0.0f64;
        for r in 0..out_f {
            let v = z[r * k + j] as f64;
            z_norm_sq += v * v;
        }
        if z_norm_sq > 1e-18 {
            cols.push((z_norm_sq, col));
        }
    }
    cols.sort_by(|a, b| b.0.total_cmp(&a.0));
    cols.into_iter().map(|(_, c)| c).collect()
}

/// Two-pass Modified Gram–Schmidt on the columns of a row-major `[rows, cols]` matrix.
/// Returns the number of linearly independent (nonzero) columns produced.
fn orthonormalize_columns(mat: &mut [f32], rows: usize, cols: usize) -> usize {
    let mut active = 0usize;
    for j in 0..cols {
        for _pass in 0..2 {
            for prev in 0..j {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += (mat[r * cols + prev] as f64) * (mat[r * cols + j] as f64);
                }
                let d = dot as f32;
                if d != 0.0 {
                    for r in 0..rows {
                        mat[r * cols + j] -= d * mat[r * cols + prev];
                    }
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let v = mat[r * cols + j] as f64;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-10 {
            let inv = (1.0 / norm) as f32;
            for r in 0..rows {
                mat[r * cols + j] *= inv;
            }
            active += 1;
        } else {
            for r in 0..rows {
                mat[r * cols + j] = 0.0;
            }
        }
    }
    active
}

/// Generate `k` orthonormal maximally-flat target vectors in $\mathbb{R}^{\text{dim}}$.
///
/// - When `dim` is a power of 2, returns normalized Walsh–Hadamard rows whose entries are
///   **everywhere** $\pm 1/\sqrt{\text{dim}}$ (attaining the absolute lower bound on $L_\infty$ norm).
/// - For arbitrary `dim`, returns orthonormal DCT-II basis vectors with $|t_j[c]| \le \sqrt{2/\text{dim}}$.
fn flat_orthonormal_targets(dim: usize, k: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(k);
    if dim.is_power_of_two() {
        let inv_sqrt = 1.0f32 / (dim as f32).sqrt();
        for j in 0..k {
            let mut v = vec![0.0f32; dim];
            for c in 0..dim {
                let parity = (j & c).count_ones() & 1;
                v[c] = if parity == 0 { inv_sqrt } else { -inv_sqrt };
            }
            out.push(v);
        }
    } else {
        let scale0 = 1.0f64 / (dim as f64).sqrt();
        let scale_k = (2.0f64 / dim as f64).sqrt();
        for j in 0..k {
            let mut v = vec![0.0f32; dim];
            if j == 0 {
                v.fill(scale0 as f32);
            } else {
                let freq = std::f64::consts::PI * (j as f64) / (dim as f64);
                for c in 0..dim {
                    v[c] = (scale_k * (freq * (c as f64 + 0.5)).cos()) as f32;
                }
            }
            out.push(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            // Uniform in [-1, 1]
            ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    fn sequential_householders(vectors: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
        // Computes H_0 H_1 ... H_{k-1} x by applying H_{k-1} first, ..., H_0 last.
        let mut cur = x.to_vec();
        for v in vectors.iter().rev() {
            let norm_sq: f64 = v.iter().map(|&a| (a as f64) * (a as f64)).sum();
            if norm_sq < 1e-24 {
                continue;
            }
            let dot: f64 = v
                .iter()
                .zip(cur.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let scale = (2.0 * dot / norm_sq) as f32;
            for (c, &vi) in cur.iter_mut().zip(v.iter()) {
                *c -= scale * vi;
            }
        }
        cur
    }

    #[test]
    fn test_compact_wy_matches_sequential_householders_exact() {
        let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
        let dim = 64;
        let k = 12;
        let batch = 7;

        let vectors: Vec<Vec<f32>> = (0..k)
            .map(|_| (0..dim).map(|_| rng.next_f32() * 3.0).collect())
            .collect();
        let wy = CompactWy::from_householders(dim, &vectors);

        let x: Vec<f32> = (0..batch * dim).map(|_| rng.next_f32() * 2.5).collect();
        let mut y_wy = vec![0.0f32; batch * dim];
        wy.apply(&x, batch, &mut y_wy);

        let mut max_err = 0.0f32;
        for b in 0..batch {
            let want = sequential_householders(&vectors, &x[b * dim..(b + 1) * dim]);
            let got = &y_wy[b * dim..(b + 1) * dim];
            for i in 0..dim {
                let err = (got[i] - want[i]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 1e-5,
            "CompactWy::apply diverged from sequential Householders: max_err={max_err}"
        );
    }

    #[test]
    fn test_compact_wy_exact_orthogonality_and_inverse() {
        let mut rng = XorShift64(0xDEAD_BEEF_9988_7766);
        let dim = 48;
        let k = 10;
        let batch = 5;

        let mut vectors: Vec<Vec<f32>> = (0..k)
            .map(|_| (0..dim).map(|_| rng.next_f32()).collect())
            .collect();
        // Include a zero Householder vector to verify degenerate handling.
        vectors[4] = vec![0.0f32; dim];

        let wy = CompactWy::from_householders(dim, &vectors);
        let x: Vec<f32> = (0..batch * dim).map(|_| rng.next_f32() * 4.0).collect();

        let mut y = vec![0.0f32; batch * dim];
        let mut x_rec = vec![0.0f32; batch * dim];
        let mut dx = vec![0.0f32; batch * dim];

        wy.apply_rows(&x, batch, &mut y);
        wy.apply_inverse(&y, batch, &mut x_rec);
        wy.backward_input(&y, batch, &mut dx);

        // 1. Exact inverse: apply_inverse(apply(x)) == x
        let max_rec_err = x
            .iter()
            .zip(x_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_rec_err < 1e-5, "max_rec_err={max_rec_err}");

        // 2. backward_input == apply_inverse
        assert_eq!(x_rec, dx);

        // 3. Norm preservation: ||Q x_b||_2 == ||x_b||_2
        for b in 0..batch {
            let nx: f32 = x[b * dim..(b + 1) * dim]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            let ny: f32 = y[b * dim..(b + 1) * dim]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            assert!(
                (nx - ny).abs() < 1e-5,
                "norm drift at batch {b}: ||x||={nx}, ||Qx||={ny}"
            );
        }

        // 4. Dense Q satisfies Q^T Q = I and (Q x_0) matches apply(x_0).
        let q = wy.to_dense();
        for i in 0..dim {
            for j in 0..dim {
                let dot: f32 = (0..dim).map(|r| q[r * dim + i] * q[r * dim + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - want).abs() < 1e-5,
                    "Q^T Q[{i},{j}] = {dot}, want {want}"
                );
            }
        }
        for i in 0..dim {
            let qx: f32 = (0..dim).map(|c| q[i * dim + c] * x[c]).sum();
            assert!((qx - y[i]).abs() < 1e-5, "dense Q*x mismatch at {i}");
        }
    }

    #[test]
    fn test_fit_outlier_alignment_slashes_spiked_coherence() {
        let mut rng = XorShift64(0x1357_2468_ABCD_EF01);
        let out_f = 64;
        let in_f = 64;

        // Build a heavy-tail spiked matrix: mild background + 3 strong column/rank-1 spikes.
        let mut w = vec![0.0f32; out_f * in_f];
        for v in w.iter_mut() {
            *v = rng.next_f32() * 0.15;
        }
        // Spike 0: massive channel outlier on column 7
        for r in 0..out_f {
            w[r * in_f + 7] += 18.0 * (0.5 + rng.next_f32().abs());
        }
        // Spike 1: massive channel outlier on column 41
        for r in 0..out_f {
            w[r * in_f + 41] -= 15.0 * (0.5 + rng.next_f32().abs());
        }
        // Spike 2: sparse 2-column correlated outlier on columns 19 & 20
        for r in 0..out_f {
            let amp = 12.0 * rng.next_f32();
            w[r * in_f + 19] += amp;
            w[r * in_f + 20] -= amp;
        }

        let coh_before = peak_coherence(&w);
        let wy = CompactWy::fit_outlier_alignment(&w, out_f, in_f, 4);

        let mut w_rot = vec![0.0f32; out_f * in_f];
        wy.apply_right(&w, out_f, &mut w_rot);
        let coh_after = peak_coherence(&w_rot);

        assert!(
            coh_after < coh_before * 0.4,
            "expected substantial coherence reduction: before={coh_before:.3}, after={coh_after:.3}"
        );

        // Verify exact Frobenius norm preservation ||W Q||_F == ||W||_F.
        let fro_before: f32 = w.iter().map(|v| v * v).sum::<f32>().sqrt();
        let fro_after: f32 = w_rot.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (fro_before - fro_after).abs() / fro_before < 1e-5,
            "Frobenius norm changed: {fro_before} vs {fro_after}"
        );
    }

    #[test]
    fn test_fit_outlier_alignment_non_power_of_two() {
        let mut rng = XorShift64(0x9876_5432_10FE_DCBA);
        let out_f = 45;
        let in_f = 50;

        let mut w: Vec<f32> = (0..out_f * in_f).map(|_| rng.next_f32() * 0.1).collect();
        for r in 0..out_f {
            w[r * in_f + 13] += 20.0 * rng.next_f32();
            w[r * in_f + 37] += 14.0 * rng.next_f32();
        }

        let coh_before = peak_coherence(&w);
        let wy = CompactWy::fit_outlier_alignment(&w, out_f, in_f, 3);
        let mut w_rot = vec![0.0f32; out_f * in_f];
        wy.apply_right(&w, out_f, &mut w_rot);
        let coh_after = peak_coherence(&w_rot);

        assert!(
            coh_after < coh_before * 0.5,
            "non-pow2 coherence reduction failed: before={coh_before:.3}, after={coh_after:.3}"
        );
    }

    #[test]
    fn test_compact_wy_collinear_cancel_and_zero_matrix() {
        let v = vec![1.0f32, -2.0, 0.5, 3.0, -1.5, 2.0, 0.25, -0.75];
        // H_v H_v == I exactly!
        let wy = CompactWy::from_householders(8, &[v.clone(), v]);
        let x = vec![1.0f32, 2.0, 3.0, 4.0, -5.0, 6.0, -7.0, 8.0];
        let mut y = vec![0.0f32; 8];
        wy.apply(&x, 1, &mut y);
        let max_err = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "H_v * H_v != I: max_err={max_err}");

        // Zero weight matrix safely produces identity WY.
        let zeros = vec![0.0f32; 16 * 16];
        let wy_zero = CompactWy::fit_outlier_alignment(&zeros, 16, 16, 4);
        assert_eq!(wy_zero.k, 0);
    }
}
