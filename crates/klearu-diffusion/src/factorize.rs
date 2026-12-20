//! Pure-CPU tensor & weight factorization for diffusion models:
//!
//! - **Randomized / Exact Thin SVD** (Halko–Martinsson–Tropp with deterministic
//!   xorshift64 Gaussian sketching, re-orthogonalized MGS QR, subspace power
//!   iterations, and exact `f64` symmetric Jacobi eigendecomposition).
//! - **Part A — Low-Rank Linear / AdaLN Factorization** ([`LowRankLinear`]) with
//!   optional activation-RMS whitening (`W diag(s)` SVD + unscaling).
//! - **Part B — Tucker-2 Conv2d Factorization** ([`Tucker2Conv2d`]) via Mode-1 /
//!   Mode-2 HOSVD with optional per-channel activation whitening + 2-stage
//!   per-layer distillation (exact `f64` Cholesky ridge refit of `proj_out` +
//!   optional BLAS-accelerated AdamW refinement with cosine LR decay and grad
//!   clipping).
//! - **Part C — Tucker-2 Causal Conv3d Factorization** ([`Tucker2Conv3d`]) for
//!   3D video VAEs (`vae3d::CausalConv3d`), preserving exact past-only temporal
//!   padding and asymmetric `pad_end_hw` spatial padding.

use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};
use rayon::prelude::*;

// ============================================================================
// Deterministic RNG & Linear Algebra Helpers
// ============================================================================

struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform in `(0, 1)` (strictly open interval, safe for `ln()`).
    #[inline]
    fn next_open01(&mut self) -> f64 {
        const INV_2P53: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64 + 0.5) * INV_2P53
    }

    /// Standard normal `N(0, 1)` via Box–Muller transform.
    #[inline]
    fn next_gaussian_f32(&mut self) -> f32 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos()) as f32
    }
}

#[inline]
fn l2_norm_f64(v: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for &x in v {
        let xf = x as f64;
        s += xf * xf;
    }
    s.sqrt()
}

#[inline]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += (x as f64) * (y as f64);
    }
    s
}

/// Relative Frobenius error `||pred - target||_F / ||target||_F`.
fn rel_frob_err(pred: &[f32], target: &[f32]) -> f32 {
    debug_assert_eq!(pred.len(), target.len());
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&p, &t) in pred.iter().zip(target.iter()) {
        let d = (p - t) as f64;
        err_sq += d * d;
        ref_sq += (t as f64) * (t as f64);
    }
    if ref_sq <= 1e-24 {
        if err_sq <= 1e-24 {
            0.0
        } else {
            err_sq.sqrt() as f32
        }
    } else {
        (err_sq / ref_sq).sqrt() as f32
    }
}

/// Re-orthogonalized Modified Gram–Schmidt QR on the columns of a row-major
/// `[m, k]` matrix in-place.
///
/// Transposes to contiguous `[k, m]` column buffers so dot products and updates
/// are cache-friendly, runs two passes of MGS in `f64` for full orthogonality,
/// and zeroes any rank-deficient column cleanly to avoid amplifying noise.
fn orthonormalize_columns_inplace(mat: &mut [f32], m: usize, k: usize) {
    debug_assert_eq!(mat.len(), m * k);
    if m == 0 || k == 0 {
        return;
    }

    // Transpose [m, k] -> [k, m] (column j is contiguous slice of length m)
    let mut cols = vec![0.0f32; k * m];
    for r in 0..m {
        let row = &mat[r * k..(r + 1) * k];
        for c in 0..k {
            cols[c * m + r] = row[c];
        }
    }

    for j in 0..k {
        let init_norm = l2_norm_f64(&cols[j * m..(j + 1) * m]);
        if init_norm <= 1e-12 {
            cols[j * m..(j + 1) * m].fill(0.0);
            continue;
        }
        // Two passes of Modified Gram–Schmidt for numerical orthogonality
        for _pass in 0..2 {
            for i in 0..j {
                let (left, right) = cols.split_at_mut(j * m);
                let qi = &left[i * m..(i + 1) * m];
                let qj = &mut right[..m];
                let proj = dot_f64(qi, qj) as f32;
                if proj != 0.0 {
                    for (dst, &src) in qj.iter_mut().zip(qi.iter()) {
                        *dst -= proj * src;
                    }
                }
            }
        }
        let qj = &mut cols[j * m..(j + 1) * m];
        let norm = l2_norm_f64(qj);
        if norm > 1e-12 && norm > 1e-7 * init_norm {
            let inv = (1.0 / norm) as f32;
            for v in qj.iter_mut() {
                *v *= inv;
            }
        } else {
            qj.fill(0.0);
        }
    }

    // Transpose back [k, m] -> [m, k]
    for r in 0..m {
        let row = &mut mat[r * k..(r + 1) * k];
        for c in 0..k {
            row[c] = cols[c * m + r];
        }
    }
}

/// Exact cyclic Jacobi eigendecomposition of a `k × k` symmetric matrix in `f64`.
///
/// Returns `(eigenvalues, eigenvectors)` where `eigenvalues` are sorted in
/// descending order and `eigenvectors` is `[k, k]` row-major whose `j`-th column
/// is the unit eigenvector corresponding to `eigenvalues[j]` (`A = V diag(d) V^T`).
fn symmetric_jacobi_eigen_f64(sym: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    debug_assert_eq!(sym.len(), k * k);
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    if k == 1 {
        return (vec![sym[0]], vec![1.0]);
    }

    let mut a = vec![0.0f64; k * k];
    let mut frob_sq = 0.0f64;
    for i in 0..k {
        a[i * k + i] = sym[i * k + i];
        frob_sq += sym[i * k + i] * sym[i * k + i];
        for j in (i + 1)..k {
            let v = 0.5 * (sym[i * k + j] + sym[j * k + i]);
            a[i * k + j] = v;
            a[j * k + i] = v;
            frob_sq += 2.0 * v * v;
        }
    }

    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }

    let frob = frob_sq.sqrt();
    if frob <= 1e-30 {
        return (vec![0.0; k], v);
    }

    let tol = 1e-14 * frob;
    const MAX_SWEEPS: usize = 100;

    for _sweep in 0..MAX_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..k {
            let row = p * k;
            for q in (p + 1)..k {
                let val = a[row + q].abs();
                if val > max_off {
                    max_off = val;
                }
            }
        }
        if max_off <= tol {
            break;
        }

        let skip_thresh = tol * 0.01;
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                if apq.abs() <= skip_thresh {
                    continue;
                }
                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;

                for r in 0..k {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * k + p];
                    let arq = a[r * k + q];
                    let new_p = c * arp - s * arq;
                    let new_q = s * arp + c * arq;
                    a[r * k + p] = new_p;
                    a[p * k + r] = new_p;
                    a[r * k + q] = new_q;
                    a[q * k + r] = new_q;
                }

                for r in 0..k {
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<(f64, usize)> = (0..k).map(|i| (a[i * k + i], i)).collect();
    order.sort_by(|x, y| y.0.total_cmp(&x.0));

    let eigenvalues: Vec<f64> = order.iter().map(|&(ev, _)| ev).collect();
    let mut eigvecs = vec![0.0f64; k * k];
    for r in 0..k {
        for (new_c, &(_, old_c)) in order.iter().enumerate() {
            eigvecs[r * k + new_c] = v[r * k + old_c];
        }
    }
    (eigenvalues, eigvecs)
}

/// Solve symmetric positive definite linear system `A X = B` in `f64` via
/// Cholesky factorization `A = L L^T`, where `A` is `[n, n]` row-major and
/// `B` is `[n, rhs]` row-major. Adds per-diagonal regularization `diag_ridge[i]`.
fn solve_spd_cholesky_f64(
    a: &[f64],
    b: &[f64],
    n: usize,
    rhs: usize,
    diag_ridge: &[f64],
) -> Vec<f64> {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(b.len(), n * rhs);
    debug_assert_eq!(diag_ridge.len(), n);

    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
            if i == j {
                sum += diag_ridge[i];
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L Y = B
    let mut y = b.to_vec();
    for i in 0..n {
        let yi = i * rhs;
        for k in 0..i {
            let lik = l[i * n + k];
            let yk = k * rhs;
            for r in 0..rhs {
                y[yi + r] -= lik * y[yk + r];
            }
        }
        let inv = 1.0 / l[i * n + i];
        for r in 0..rhs {
            y[yi + r] *= inv;
        }
    }

    // Backward substitution: L^T X = Y
    for i in (0..n).rev() {
        let yi = i * rhs;
        for k in (i + 1)..n {
            let lki = l[k * n + i];
            let yk = k * rhs;
            for r in 0..rhs {
                y[yi + r] -= lki * y[yk + r];
            }
        }
        let inv = 1.0 / l[i * n + i];
        for r in 0..rhs {
            y[yi + r] *= inv;
        }
    }

    y
}

/// Form `G [k, k] = B [k, n] @ B^T [n, k]` in `f64` (exact `f64` accumulation
/// for small/medium matrices, fast BLAS `sgemm_nt` + symmetrize for large ones).
fn gram_bbt_f64(b: &[f32], k: usize, n: usize) -> Vec<f64> {
    let mut g = vec![0.0f64; k * k];
    if k * k * n <= 16_000_000 {
        for i in 0..k {
            let bi = &b[i * n..(i + 1) * n];
            for j in i..k {
                let bj = &b[j * n..(j + 1) * n];
                let d = dot_f64(bi, bj);
                g[i * k + j] = d;
                g[j * k + i] = d;
            }
        }
    } else {
        let mut g_f32 = vec![0.0f32; k * k];
        sgemm_nt(k, k, n, 1.0, b, n, b, n, 0.0, &mut g_f32, k);
        for i in 0..k {
            g[i * k + i] = g_f32[i * k + i] as f64;
            for j in (i + 1)..k {
                let v = 0.5 * (g_f32[i * k + j] as f64 + g_f32[j * k + i] as f64);
                g[i * k + j] = v;
                g[j * k + i] = v;
            }
        }
    }
    g
}

/// Form `G [n, n] = A^T [n, m] @ A [m, n]` in `f64`.
fn gram_ata_f64(a: &[f32], m: usize, n: usize) -> Vec<f64> {
    let mut g = vec![0.0f64; n * n];
    if n * n * m <= 16_000_000 {
        for r in 0..m {
            let row = &a[r * n..(r + 1) * n];
            for i in 0..n {
                let ri = row[i] as f64;
                let gi = i * n;
                for j in i..n {
                    g[gi + j] += ri * (row[j] as f64);
                }
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                g[j * n + i] = g[i * n + j];
            }
        }
    } else {
        let mut g_f32 = vec![0.0f32; n * n];
        sgemm_tn(n, n, m, 1.0, a, n, a, n, 0.0, &mut g_f32, n);
        for i in 0..n {
            g[i * n + i] = g_f32[i * n + i] as f64;
            for j in (i + 1)..n {
                let v = 0.5 * (g_f32[i * n + j] as f64 + g_f32[j * n + i] as f64);
                g[i * n + j] = v;
                g[j * n + i] = v;
            }
        }
    }
    g
}

// ============================================================================
// Randomized / Exact Thin SVD
// ============================================================================

/// Result of a thin singular value decomposition `A ≈ U · diag(s) · V^T`.
#[derive(Debug, Clone)]
pub struct ThinSvd {
    /// Left singular vectors `[m, rank]`, row-major (orthonormal columns).
    pub u: Vec<f32>,
    /// Singular values `[rank]`, non-negative and sorted descending.
    pub s: Vec<f32>,
    /// Right singular vectors transposed `[rank, n]`, row-major (orthonormal rows).
    pub vt: Vec<f32>,
    pub m: usize,
    pub n: usize,
    pub rank: usize,
}

impl ThinSvd {
    /// Reconstruct the rank-`rank` approximation `U · diag(s) · V^T` (`[m, n]`).
    pub fn reconstruct(&self) -> Vec<f32> {
        if self.m == 0 || self.n == 0 || self.rank == 0 {
            return vec![0.0f32; self.m * self.n];
        }
        let mut us = vec![0.0f32; self.m * self.rank];
        for r in 0..self.m {
            let src = &self.u[r * self.rank..(r + 1) * self.rank];
            let dst = &mut us[r * self.rank..(r + 1) * self.rank];
            for k in 0..self.rank {
                dst[k] = src[k] * self.s[k];
            }
        }
        let mut out = vec![0.0f32; self.m * self.n];
        sgemm_nn(
            self.m, self.n, self.rank, 1.0, &us, self.rank, &self.vt, self.n, 0.0, &mut out, self.n,
        );
        out
    }
}

/// Halko–Martinsson–Tropp randomized thin SVD (automatically exact when
/// `target_rank + oversample >= min(m, n)`).
///
/// - `a`: row-major `[m, n]` matrix.
/// - `target_rank`: desired truncated rank (clamped to `min(m, n)`).
/// - `oversample`: extra sketch dimensions (typically `8`–`16`).
/// - `power_iters`: subspace iterations (`2` gives near-machine accuracy on
///   smooth diffusion weight spectra).
pub fn randomized_svd(
    a: &[f32],
    m: usize,
    n: usize,
    target_rank: usize,
    oversample: usize,
    power_iters: usize,
) -> ThinSvd {
    assert_eq!(a.len(), m * n, "randomized_svd: matrix length mismatch");
    let max_r = m.min(n);
    let r = target_rank.min(max_r);
    if m == 0 || n == 0 || r == 0 {
        return ThinSvd {
            u: Vec::new(),
            s: Vec::new(),
            vt: Vec::new(),
            m,
            n,
            rank: 0,
        };
    }

    let k = (r + oversample).min(max_r);

    // Exact thin SVD path when sketch spans the entire smaller dimension
    if k == max_r {
        if m <= n {
            // Exact G = A A^T [m, m]
            let g = gram_bbt_f64(a, m, n);
            let (_, ub_full) = symmetric_jacobi_eigen_f64(&g, m);
            let mut u = vec![0.0f32; m * r];
            for row in 0..m {
                for col in 0..r {
                    u[row * r + col] = ub_full[row * m + col] as f32;
                }
            }
            let mut w = vec![0.0f32; r * n];
            sgemm_tn(r, n, m, 1.0, &u, r, a, n, 0.0, &mut w, n);
            return finalize_svd_from_u_and_w(u, w, m, n, r);
        } else {
            // Exact G = A^T A [n, n]
            let g = gram_ata_f64(a, m, n);
            let (_, vb_full) = symmetric_jacobi_eigen_f64(&g, n);
            let mut vr = vec![0.0f32; n * r];
            for row in 0..n {
                for col in 0..r {
                    vr[row * r + col] = vb_full[row * n + col] as f32;
                }
            }
            let mut u_raw = vec![0.0f32; m * r];
            sgemm_nn(m, r, n, 1.0, a, n, &vr, r, 0.0, &mut u_raw, r);
            return finalize_svd_from_uraw_and_v(u_raw, vr, m, n, r);
        }
    }

    // Randomized range finder: deterministic Gaussian sketch Omega [n, k]
    let seed = 0xD1FF_0510_56D1_0001u64 ^ ((m as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (n as u64);
    let mut rng = Xorshift64::new(seed);
    let mut omega = vec![0.0f32; n * k];
    for v in &mut omega {
        *v = rng.next_gaussian_f32();
    }

    // Y = A @ Omega [m, k], orthonormalize -> Q [m, k]
    let mut q = vec![0.0f32; m * k];
    sgemm_nn(m, k, n, 1.0, a, n, &omega, k, 0.0, &mut q, k);
    orthonormalize_columns_inplace(&mut q, m, k);

    // Subspace power iterations: Z = QR(A^T Q), Q = QR(A Z)
    if power_iters > 0 {
        let mut z = vec![0.0f32; n * k];
        for _ in 0..power_iters {
            sgemm_tn(n, k, m, 1.0, a, n, &q, k, 0.0, &mut z, k);
            orthonormalize_columns_inplace(&mut z, n, k);
            sgemm_nn(m, k, n, 1.0, a, n, &z, k, 0.0, &mut q, k);
            orthonormalize_columns_inplace(&mut q, m, k);
        }
    }

    // Tiny core B = Q^T A [k, n]
    let mut b = vec![0.0f32; k * n];
    sgemm_tn(k, n, m, 1.0, &q, k, a, n, 0.0, &mut b, n);

    // Exact Jacobi eigendecomposition of symmetric B B^T [k, k] in f64
    let g = gram_bbt_f64(&b, k, n);
    let (_, ub_full) = symmetric_jacobi_eigen_f64(&g, k);

    // Truncate eigenvectors to first r columns: U_B_r [k, r]
    let mut ub_r = vec![0.0f32; k * r];
    for row in 0..k {
        for col in 0..r {
            ub_r[row * r + col] = ub_full[row * k + col] as f32;
        }
    }

    // U [m, r] = Q [m, k] @ U_B_r [k, r]
    let mut u = vec![0.0f32; m * r];
    sgemm_nn(m, r, k, 1.0, &q, k, &ub_r, r, 0.0, &mut u, r);

    // W [r, n] = U_B_r^T [r, k] @ B [k, n] (= diag(s) V^T)
    let mut w = vec![0.0f32; r * n];
    sgemm_tn(r, n, k, 1.0, &ub_r, r, &b, n, 0.0, &mut w, n);

    finalize_svd_from_u_and_w(u, w, m, n, r)
}

/// Normalize rows of `W = diag(s) V^T` in `f64` to recover full-precision
/// singular values `s` and orthonormal rows `V^T`, sorted descending.
fn finalize_svd_from_u_and_w(
    u_in: Vec<f32>,
    w_in: Vec<f32>,
    m: usize,
    n: usize,
    r: usize,
) -> ThinSvd {
    let mut norms: Vec<(f64, usize)> = (0..r)
        .map(|i| (l2_norm_f64(&w_in[i * n..(i + 1) * n]), i))
        .collect();
    norms.sort_by(|a, b| b.0.total_cmp(&a.0));

    let s_max = norms.first().map_or(0.0, |&(v, _)| v);
    let zero_thresh = (s_max * 1e-12).max(1e-30);

    let mut u = vec![0.0f32; m * r];
    let mut s = vec![0.0f32; r];
    let mut vt = vec![0.0f32; r * n];

    for (new_i, &(si, old_i)) in norms.iter().enumerate() {
        for row in 0..m {
            u[row * r + new_i] = u_in[row * r + old_i];
        }
        if si > zero_thresh {
            s[new_i] = si as f32;
            let inv = (1.0 / si) as f32;
            let src = &w_in[old_i * n..(old_i + 1) * n];
            let dst = &mut vt[new_i * n..(new_i + 1) * n];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v * inv;
            }
        }
    }

    ThinSvd {
        u,
        s,
        vt,
        m,
        n,
        rank: r,
    }
}

/// Normalize columns of `U_raw = A V_r = U diag(s)` in `f64` to recover
/// full-precision `U`, `s`, and `V^T`, sorted descending.
fn finalize_svd_from_uraw_and_v(
    u_raw: Vec<f32>,
    vr: Vec<f32>,
    m: usize,
    n: usize,
    r: usize,
) -> ThinSvd {
    let mut norms: Vec<(f64, usize)> = (0..r)
        .map(|col| {
            let mut sq = 0.0f64;
            for row in 0..m {
                let v = u_raw[row * r + col] as f64;
                sq += v * v;
            }
            (sq.sqrt(), col)
        })
        .collect();
    norms.sort_by(|a, b| b.0.total_cmp(&a.0));

    let s_max = norms.first().map_or(0.0, |&(v, _)| v);
    let zero_thresh = (s_max * 1e-12).max(1e-30);

    let mut u = vec![0.0f32; m * r];
    let mut s = vec![0.0f32; r];
    let mut vt = vec![0.0f32; r * n];

    for (new_i, &(si, old_i)) in norms.iter().enumerate() {
        for j in 0..n {
            vt[new_i * n + j] = vr[j * r + old_i];
        }
        if si > zero_thresh {
            s[new_i] = si as f32;
            let inv = (1.0 / si) as f32;
            for row in 0..m {
                u[row * r + new_i] = u_raw[row * r + old_i] * inv;
            }
        }
    }

    ThinSvd {
        u,
        s,
        vt,
        m,
        n,
        rank: r,
    }
}

/// Choose the smallest rank `<= max_rank` whose squared singular value energy
/// `sum_{i < r} s_i^2` reaches `energy_threshold * sum_i s_i^2`.
pub fn choose_energy_rank(
    singular_values: &[f32],
    energy_threshold: f32,
    max_rank: usize,
) -> usize {
    let cap = singular_values.len().min(max_rank);
    if cap == 0 {
        return 0;
    }
    let total: f64 = singular_values
        .iter()
        .map(|&v| {
            let vf = v as f64;
            vf * vf
        })
        .sum();
    if total <= 1e-30 {
        return 1.min(cap);
    }
    let target = (energy_threshold.clamp(0.0, 1.0) as f64) * total;
    let mut cum = 0.0f64;
    for (i, &sv) in singular_values.iter().take(cap).enumerate() {
        let vf = sv as f64;
        cum += vf * vf;
        if cum >= target {
            return i + 1;
        }
    }
    cap
}

// ============================================================================
// Part A — Low-Rank Linear / AdaLN Factorization
// ============================================================================

/// Factorized linear layer `W [out_features, in_features] ≈ U [out_features, rank] @ V [rank, in_features]`.
///
/// Ideal for AdaLN / timestep-modulation projections in Flux, Wan, and SDXL
/// whose weight spectra decay rapidly (`99%` energy in `10%–25%` of full rank).
#[derive(Debug, Clone)]
pub struct LowRankLinear {
    /// `[out_features, rank]`, row-major.
    pub u: Vec<f32>,
    /// `[rank, in_features]`, row-major.
    pub v: Vec<f32>,
    /// Optional `[out_features]` bias.
    pub bias: Option<Vec<f32>>,
    pub out_features: usize,
    pub in_features: usize,
    pub rank: usize,
}

impl LowRankLinear {
    /// Factorize a dense `[out_f, in_f]` weight matrix into rank `<= rank`
    /// (optionally trimmed further to meet `energy_threshold`).
    pub fn from_dense(
        weight: &[f32],
        bias: Option<&[f32]>,
        out_f: usize,
        in_f: usize,
        rank: usize,
        energy_threshold: Option<f32>,
    ) -> Self {
        Self::from_dense_whitened(weight, bias, out_f, in_f, rank, energy_threshold, None)
    }

    /// Activation-whitened factorization: weights columns of `W` by per-input
    /// activation RMS `act_scale[i]` before SVD (minimizing expected output
    /// error `E[||(W - U V) x||^2]`) and unscales `V` afterwards.
    pub fn from_dense_whitened(
        weight: &[f32],
        bias: Option<&[f32]>,
        out_f: usize,
        in_f: usize,
        rank: usize,
        energy_threshold: Option<f32>,
        act_scale: Option<&[f32]>,
    ) -> Self {
        assert_eq!(weight.len(), out_f * in_f, "LowRankLinear: weight size mismatch");
        if let Some(b) = bias {
            assert_eq!(b.len(), out_f, "LowRankLinear: bias size mismatch");
        }
        if let Some(s) = act_scale {
            assert_eq!(s.len(), in_f, "LowRankLinear: act_scale size mismatch");
        }

        let max_r = rank.min(out_f.min(in_f));
        if max_r == 0 || out_f == 0 || in_f == 0 {
            return Self {
                u: Vec::new(),
                v: Vec::new(),
                bias: bias.map(|b| b.to_vec()),
                out_features: out_f,
                in_features: in_f,
                rank: 0,
            };
        }

        // Apply optional column whitening W_w[:, i] = W[:, i] * act_scale[i]
        let clamped_scales: Option<Vec<f32>> =
            act_scale.map(|s| s.iter().map(|&v| v.abs().max(1e-6)).collect());
        let weighted_buf: Vec<f32>;
        let svd_input: &[f32] = if let Some(ref sc) = clamped_scales {
            weighted_buf = weight
                .par_chunks(in_f)
                .flat_map_iter(|row| row.iter().zip(sc.iter()).map(|(&w, &s)| w * s))
                .collect();
            &weighted_buf
        } else {
            weight
        };

        let svd = randomized_svd(svd_input, out_f, in_f, max_r, 8, 2);
        let eff_r = match energy_threshold {
            Some(thr) => choose_energy_rank(&svd.s, thr, max_r.min(svd.rank)),
            None => max_r.min(svd.rank),
        };

        // Balance sqrt(sigma) across U and V for clean fp32/fp16 dynamic range
        let mut u = vec![0.0f32; out_f * eff_r];
        let mut v = vec![0.0f32; eff_r * in_f];
        let sqrt_s: Vec<f32> = svd.s[..eff_r].iter().map(|&sv| sv.max(0.0).sqrt()).collect();

        for o in 0..out_f {
            let src = &svd.u[o * svd.rank..o * svd.rank + eff_r];
            let dst = &mut u[o * eff_r..(o + 1) * eff_r];
            for k in 0..eff_r {
                dst[k] = src[k] * sqrt_s[k];
            }
        }
        for k in 0..eff_r {
            let ss = sqrt_s[k];
            let src = &svd.vt[k * in_f..(k + 1) * in_f];
            let dst = &mut v[k * in_f..(k + 1) * in_f];
            if let Some(ref sc) = clamped_scales {
                for i in 0..in_f {
                    dst[i] = (src[i] * ss) / sc[i];
                }
            } else {
                for i in 0..in_f {
                    dst[i] = src[i] * ss;
                }
            }
        }

        Self {
            u,
            v,
            bias: bias.map(|b| b.to_vec()),
            out_features: out_f,
            in_features: in_f,
            rank: eff_r,
        }
    }

    /// Forward pass: `out[batch, out_features] = (x[batch, in_features] @ V^T) @ U^T + bias`.
    pub fn forward(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_features);
        assert_eq!(out.len(), batch * self.out_features);
        if batch == 0 || self.out_features == 0 {
            return;
        }
        if self.rank == 0 {
            out.fill(0.0);
        } else {
            let mut tmp = vec![0.0f32; batch * self.rank];
            sgemm_nt(
                batch,
                self.rank,
                self.in_features,
                1.0,
                x,
                self.in_features,
                &self.v,
                self.in_features,
                0.0,
                &mut tmp,
                self.rank,
            );
            sgemm_nt(
                batch,
                self.out_features,
                self.rank,
                1.0,
                &tmp,
                self.rank,
                &self.u,
                self.rank,
                0.0,
                out,
                self.out_features,
            );
        }
        if let Some(ref b) = self.bias {
            out.par_chunks_mut(self.out_features).for_each(|row| {
                for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                    *dst += bv;
                }
            });
        }
    }

    /// Reconstruct the dense `[out_features, in_features]` approximation `U @ V`.
    pub fn reconstruct_dense(&self) -> Vec<f32> {
        let mut w = vec![0.0f32; self.out_features * self.in_features];
        if self.rank == 0 || self.out_features == 0 || self.in_features == 0 {
            return w;
        }
        sgemm_nn(
            self.out_features,
            self.in_features,
            self.rank,
            1.0,
            &self.u,
            self.rank,
            &self.v,
            self.in_features,
            0.0,
            &mut w,
            self.in_features,
        );
        w
    }

    /// Total scalar parameters stored (`U + V + bias`).
    #[inline]
    pub fn param_count(&self) -> usize {
        self.u.len() + self.v.len() + self.bias.as_ref().map_or(0, Vec::len)
    }

    /// Parameter compression ratio `dense_params / factorized_params`.
    #[inline]
    pub fn compression_ratio(&self) -> f32 {
        let dense =
            self.out_features * self.in_features + self.bias.as_ref().map_or(0, Vec::len);
        dense as f32 / self.param_count().max(1) as f32
    }
}

// ============================================================================
// Shared Tucker-2 HOSVD Engine
// ============================================================================

/// Round `dim * rank_ratio` cleanly to a multiple of 8 (min 8, max `dim`) for
/// Metal/SIMD alignment. Dimensions `<= 8` are kept intact (`dim.max(1)`).
fn aligned_tucker_rank(dim: usize, rank_ratio: f32) -> usize {
    if dim <= 8 {
        return dim.max(1);
    }
    let raw = ((dim as f32) * rank_ratio.clamp(0.05, 1.0)).round() as usize;
    let rounded = ((raw + 4) / 8) * 8;
    if rounded >= dim {
        dim
    } else {
        let max_mult8 = (dim / 8) * 8;
        rounded.clamp(8, max_mult8.max(8).min(dim))
    }
}

/// Core Mode-1 + Mode-2 HOSVD across a `[out_c, in_c, k_spatial]` tensor with
/// optional per-input-channel activation RMS whitening.
///
/// Returns `(proj_in [r_in, in_c], core [r_out, r_in, k_spatial], proj_out [out_c, r_out], r_in, r_out)`.
fn tucker2_hosvd(
    weight: &[f32],
    out_c: usize,
    in_c: usize,
    k_spatial: usize,
    rank_ratio: f32,
    act_channel_rms: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize) {
    assert_eq!(
        weight.len(),
        out_c * in_c * k_spatial,
        "tucker2_hosvd: weight length mismatch"
    );
    if let Some(rms) = act_channel_rms {
        assert_eq!(rms.len(), in_c, "tucker2_hosvd: act_channel_rms length mismatch");
    }

    let target_r_out = aligned_tucker_rank(out_c, rank_ratio);
    let target_r_in = aligned_tucker_rank(in_c, rank_ratio);

    let clamped_rms: Option<Vec<f32>> =
        act_channel_rms.map(|r| r.iter().map(|&v| v.abs().max(1e-6)).collect());

    // Build whitened Mode-1 unfolding W_w [out_c, in_c * k_spatial]
    let w_mode1_owned: Vec<f32>;
    let w_mode1: &[f32] = if let Some(ref rms) = clamped_rms {
        let row_len = in_c * k_spatial;
        w_mode1_owned = weight
            .par_chunks(row_len)
            .flat_map_iter(|oc_slice| {
                (0..in_c).flat_map(move |ic| {
                    let sc = rms[ic];
                    let base = ic * k_spatial;
                    (0..k_spatial).map(move |p| oc_slice[base + p] * sc)
                })
            })
            .collect();
        &w_mode1_owned
    } else {
        weight
    };

    // Mode-1 SVD: W_(1) [out_c, in_c * k_spatial] -> U_out [out_c, r_out]
    let svd1 = randomized_svd(w_mode1, out_c, in_c * k_spatial, target_r_out, 8, 2);
    let r_out = svd1.rank;
    let u_out = svd1.u; // [out_c, r_out]

    // Mode-2 unfolding: W_(2) [in_c, out_c * k_spatial]
    let mode2_cols = out_c * k_spatial;
    let mut w_mode2 = vec![0.0f32; in_c * mode2_cols];
    w_mode2
        .par_chunks_mut(mode2_cols)
        .enumerate()
        .for_each(|(ic, dst_row)| {
            for oc in 0..out_c {
                let src = &w_mode1[(oc * in_c + ic) * k_spatial..(oc * in_c + ic + 1) * k_spatial];
                dst_row[oc * k_spatial..(oc + 1) * k_spatial].copy_from_slice(src);
            }
        });

    // Mode-2 SVD: W_(2) [in_c, out_c * k_spatial] -> U_in [in_c, r_in]
    let svd2 = randomized_svd(&w_mode2, in_c, mode2_cols, target_r_in, 8, 2);
    let r_in = svd2.rank;
    let u_in = svd2.u; // [in_c, r_in]

    // Exact core projection via two BLAS matmuls:
    // 1) T [r_out, in_c * k_spatial] = U_out^T [r_out, out_c] @ W_w [out_c, in_c * k_spatial]
    let mut tmp = vec![0.0f32; r_out * in_c * k_spatial];
    sgemm_tn(
        r_out,
        in_c * k_spatial,
        out_c,
        1.0,
        &u_out,
        r_out,
        w_mode1,
        in_c * k_spatial,
        0.0,
        &mut tmp,
        in_c * k_spatial,
    );

    // Permute T [r_out, in_c, k_spatial] -> T_perm [in_c, r_out * k_spatial]
    let rk_cols = r_out * k_spatial;
    let mut tmp_perm = vec![0.0f32; in_c * rk_cols];
    for ro in 0..r_out {
        for ic in 0..in_c {
            let src = &tmp[(ro * in_c + ic) * k_spatial..(ro * in_c + ic + 1) * k_spatial];
            let dst = &mut tmp_perm[ic * rk_cols + ro * k_spatial..ic * rk_cols + (ro + 1) * k_spatial];
            dst.copy_from_slice(src);
        }
    }

    // 2) G_perm [r_in, r_out * k_spatial] = U_in^T [r_in, in_c] @ T_perm [in_c, r_out * k_spatial]
    let mut g_perm = vec![0.0f32; r_in * rk_cols];
    sgemm_tn(
        r_in,
        rk_cols,
        in_c,
        1.0,
        &u_in,
        r_in,
        &tmp_perm,
        rk_cols,
        0.0,
        &mut g_perm,
        rk_cols,
    );

    // Permute G_perm [r_in, r_out, k_spatial] -> core [r_out, r_in, k_spatial]
    let mut core = vec![0.0f32; r_out * r_in * k_spatial];
    for ro in 0..r_out {
        for ri in 0..r_in {
            let src = &g_perm[ri * rk_cols + ro * k_spatial..ri * rk_cols + (ro + 1) * k_spatial];
            let dst = &mut core[(ro * r_in + ri) * k_spatial..(ro * r_in + ri + 1) * k_spatial];
            dst.copy_from_slice(src);
        }
    }

    // proj_in [r_in, in_c] = U_in^T / act_channel_rms (unscaling the whitening)
    let mut proj_in = vec![0.0f32; r_in * in_c];
    for ri in 0..r_in {
        for ic in 0..in_c {
            let v = u_in[ic * r_in + ri];
            proj_in[ri * in_c + ic] = match &clamped_rms {
                Some(rms) => v / rms[ic],
                None => v,
            };
        }
    }

    (proj_in, core, u_out, r_in, r_out)
}

/// Reconstruct `[out_c, in_c, k_spatial]` from Tucker-2 factors using two BLAS matmuls.
fn tucker2_reconstruct(
    proj_in: &[f32],
    core: &[f32],
    proj_out: &[f32],
    out_c: usize,
    in_c: usize,
    r_in: usize,
    r_out: usize,
    k_spatial: usize,
) -> Vec<f32> {
    let mut w = vec![0.0f32; out_c * in_c * k_spatial];
    if out_c == 0 || in_c == 0 || r_in == 0 || r_out == 0 || k_spatial == 0 {
        return w;
    }

    // 1) T1 [out_c, r_in * k_spatial] = proj_out [out_c, r_out] @ core [r_out, r_in * k_spatial]
    let rik = r_in * k_spatial;
    let mut t1 = vec![0.0f32; out_c * rik];
    sgemm_nn(
        out_c, rik, r_out, 1.0, proj_out, r_out, core, rik, 0.0, &mut t1, rik,
    );

    // Permute T1 [out_c, r_in, k_spatial] -> T1_perm [r_in, out_c * k_spatial]
    let ok = out_c * k_spatial;
    let mut t1_perm = vec![0.0f32; r_in * ok];
    for oc in 0..out_c {
        for ri in 0..r_in {
            let src = &t1[(oc * r_in + ri) * k_spatial..(oc * r_in + ri + 1) * k_spatial];
            let dst = &mut t1_perm[ri * ok + oc * k_spatial..ri * ok + (oc + 1) * k_spatial];
            dst.copy_from_slice(src);
        }
    }

    // 2) W_perm [in_c, out_c * k_spatial] = proj_in^T [in_c, r_in] @ T1_perm [r_in, out_c * k_spatial]
    let mut w_perm = vec![0.0f32; in_c * ok];
    sgemm_tn(
        in_c, ok, r_in, 1.0, proj_in, in_c, &t1_perm, ok, 0.0, &mut w_perm, ok,
    );

    // Permute W_perm [in_c, out_c, k_spatial] -> W [out_c, in_c, k_spatial]
    for oc in 0..out_c {
        for ic in 0..in_c {
            let src = &w_perm[ic * ok + oc * k_spatial..ic * ok + (oc + 1) * k_spatial];
            let dst = &mut w[(oc * in_c + ic) * k_spatial..(oc * in_c + ic + 1) * k_spatial];
            dst.copy_from_slice(src);
        }
    }
    w
}

// ============================================================================
// Part B — Tucker-2 Conv2d Factorization + Per-Layer Ridge/AdamW Distillation
// ============================================================================

/// Tucker-2 factorized 2D convolution:
/// `Conv2d(in_c → out_c, kh×kw)` ≈ `Conv1x1(in_c → r_in)` → `Conv(r_in → r_out, kh×kw)` → `Conv1x1(r_out → out_c)`.
#[derive(Debug, Clone)]
pub struct Tucker2Conv2d {
    /// `[r_in, in_c]` — 1×1 input projection.
    pub proj_in: Vec<f32>,
    /// `[r_out, r_in, kh, kw]` — compact `kh × kw` core convolution.
    pub core: Vec<f32>,
    /// `[out_c, r_out]` — 1×1 output projection.
    pub proj_out: Vec<f32>,
    /// Optional `[out_c]` bias.
    pub bias: Option<Vec<f32>>,
    pub in_c: usize,
    pub out_c: usize,
    pub r_in: usize,
    pub r_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: usize,
    pub pad: usize,
}

impl Tucker2Conv2d {
    /// Factorize a dense Conv2d weight tensor `[out_c, in_c, kh, kw]` via
    /// Mode-1 & Mode-2 HOSVD with optional per-channel activation RMS whitening.
    #[allow(clippy::too_many_arguments)]
    pub fn from_conv2d_weight(
        weight: &[f32],
        bias: Option<&[f32]>,
        out_c: usize,
        in_c: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad: usize,
        rank_ratio: f32,
        act_channel_rms: Option<&[f32]>,
    ) -> Self {
        if let Some(b) = bias {
            assert_eq!(b.len(), out_c, "Tucker2Conv2d: bias length mismatch");
        }
        let (proj_in, core, proj_out, r_in, r_out) =
            tucker2_hosvd(weight, out_c, in_c, kh * kw, rank_ratio, act_channel_rms);
        Self {
            proj_in,
            core,
            proj_out,
            bias: bias.map(|b| b.to_vec()),
            in_c,
            out_c,
            r_in,
            r_out,
            kh,
            kw,
            stride,
            pad,
        }
    }

    /// Output spatial dimensions `(h_out, w_out)` for input `(h, w)`.
    #[inline]
    pub fn output_dims(&self, h: usize, w: usize) -> (usize, usize) {
        let h_out = (h + 2 * self.pad).saturating_sub(self.kh) / self.stride + 1;
        let w_out = (w + 2 * self.pad).saturating_sub(self.kw) / self.stride + 1;
        (h_out, w_out)
    }

    fn im2col_2d(&self, z: &[f32], h: usize, w: usize, h_out: usize, w_out: usize, col: &mut [f32]) {
        let hw_in = h * w;
        let hw_out = h_out * w_out;
        let k2 = self.kh * self.kw;
        let pad = self.pad as isize;
        let stride = self.stride as isize;
        col.fill(0.0);

        for ri in 0..self.r_in {
            let z_c = &z[ri * hw_in..(ri + 1) * hw_in];
            for ki in 0..self.kh {
                for kj in 0..self.kw {
                    let row = ri * k2 + ki * self.kw + kj;
                    let dst_row = &mut col[row * hw_out..(row + 1) * hw_out];
                    for oh in 0..h_out {
                        let ih = oh as isize * stride - pad + ki as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let src_h = (ih as usize) * w;
                        let dst_h = oh * w_out;
                        for ow in 0..w_out {
                            let iw = ow as isize * stride - pad + kj as isize;
                            if iw < 0 || iw >= w as isize {
                                continue;
                            }
                            dst_row[dst_h + ow] = z_c[src_h + iw as usize];
                        }
                    }
                }
            }
        }
    }

    fn col2im_2d(&self, dcol: &[f32], h: usize, w: usize, h_out: usize, w_out: usize, dz: &mut [f32]) {
        let hw_in = h * w;
        let hw_out = h_out * w_out;
        let k2 = self.kh * self.kw;
        let pad = self.pad as isize;
        let stride = self.stride as isize;
        dz.fill(0.0);

        for ri in 0..self.r_in {
            let dz_c = &mut dz[ri * hw_in..(ri + 1) * hw_in];
            for ki in 0..self.kh {
                for kj in 0..self.kw {
                    let row = ri * k2 + ki * self.kw + kj;
                    let src_row = &dcol[row * hw_out..(row + 1) * hw_out];
                    for oh in 0..h_out {
                        let ih = oh as isize * stride - pad + ki as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let dst_h = (ih as usize) * w;
                        let src_h = oh * w_out;
                        for ow in 0..w_out {
                            let iw = ow as isize * stride - pad + kj as isize;
                            if iw < 0 || iw >= w as isize {
                                continue;
                            }
                            dz_c[dst_h + iw as usize] += src_row[src_h + ow];
                        }
                    }
                }
            }
        }
    }

    /// NCHW forward pass: 1×1 `proj_in` → `kh×kw` `core` (im2col + SGEMM) → 1×1 `proj_out` + bias.
    pub fn forward_nchw(&self, input: &[f32], n: usize, h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        assert_eq!(input.len(), n * self.in_c * h * w);
        let (h_out, w_out) = self.output_dims(h, w);
        let hw_in = h * w;
        let hw_out = h_out * w_out;
        let kk = self.r_in * self.kh * self.kw;

        let mut output = vec![0.0f32; n * self.out_c * hw_out];
        if n == 0 || self.out_c == 0 || hw_out == 0 {
            return (output, h_out, w_out);
        }

        let mut z = vec![0.0f32; self.r_in * hw_in];
        let mut col = vec![0.0f32; kk * hw_out];
        let mut h_mid = vec![0.0f32; self.r_out * hw_out];

        for ni in 0..n {
            let x_n = &input[ni * self.in_c * hw_in..(ni + 1) * self.in_c * hw_in];
            // 1. 1×1 proj_in: [r_in, in_c] @ [in_c, hw_in] -> [r_in, hw_in]
            sgemm_nn(
                self.r_in,
                hw_in,
                self.in_c,
                1.0,
                &self.proj_in,
                self.in_c,
                x_n,
                hw_in,
                0.0,
                &mut z,
                hw_in,
            );
            // 2. Core kh×kw conv via im2col + SGEMM
            self.im2col_2d(&z, h, w, h_out, w_out, &mut col);
            sgemm_nn(
                self.r_out,
                hw_out,
                kk,
                1.0,
                &self.core,
                kk,
                &col,
                hw_out,
                0.0,
                &mut h_mid,
                hw_out,
            );
            // 3. 1×1 proj_out: [out_c, r_out] @ [r_out, hw_out] -> [out_c, hw_out]
            let y_n = &mut output[ni * self.out_c * hw_out..(ni + 1) * self.out_c * hw_out];
            sgemm_nn(
                self.out_c,
                hw_out,
                self.r_out,
                1.0,
                &self.proj_out,
                self.r_out,
                &h_mid,
                hw_out,
                0.0,
                y_n,
                hw_out,
            );
            if let Some(ref b) = self.bias {
                for oc in 0..self.out_c {
                    let bv = b[oc];
                    let row = &mut y_n[oc * hw_out..(oc + 1) * hw_out];
                    for v in row.iter_mut() {
                        *v += bv;
                    }
                }
            }
        }

        (output, h_out, w_out)
    }

    /// Reconstruct the equivalent dense Conv2d weight tensor `[out_c, in_c, kh, kw]`.
    pub fn reconstruct_dense(&self) -> Vec<f32> {
        tucker2_reconstruct(
            &self.proj_in,
            &self.core,
            &self.proj_out,
            self.out_c,
            self.in_c,
            self.r_in,
            self.r_out,
            self.kh * self.kw,
        )
    }

    /// FLOP reduction factor `dense_macs / tucker_macs` (accounts for stride).
    #[inline]
    pub fn flop_reduction(&self) -> f32 {
        let dense = (self.out_c * self.in_c * self.kh * self.kw) as f64;
        let s2 = (self.stride * self.stride).max(1);
        let tucker = (self.r_in * self.in_c * s2
            + self.r_out * self.r_in * self.kh * self.kw
            + self.out_c * self.r_out) as f64;
        (dense / tucker.max(1.0)) as f32
    }

    /// Parameter reduction factor `dense_params / tucker_params`.
    #[inline]
    pub fn param_reduction(&self) -> f32 {
        let bias_len = self.bias.as_ref().map_or(0, Vec::len);
        let dense = (self.out_c * self.in_c * self.kh * self.kw + bias_len) as f64;
        let tucker = (self.proj_in.len() + self.core.len() + self.proj_out.len() + bias_len) as f64;
        (dense / tucker.max(1.0)) as f32
    }

    /// Per-layer 2-stage distillation on calibration activations `(x_nchw, y_teacher)`:
    ///
    /// 1. **Exact `f64` Cholesky ridge refit** of `proj_out` (and `bias` if present)
    ///    given frozen `proj_in` + `core` features `H [r_out, M]`:
    ///    solves `(H H^T + λI) P^T = H Y^T`.
    /// 2. **Optional BLAS-accelerated AdamW refinement** (`adamw_steps > 0`) jointly
    ///    tuning `proj_in`, `core`, `proj_out` (and `bias`) with cosine LR decay
    ///    and global L2 gradient clipping.
    ///
    /// Returns `(rel_err_before, rel_err_after)`.
    #[allow(clippy::too_many_arguments)]
    pub fn distill_tucker2_conv2d(
        &mut self,
        x_nchw: &[f32],
        n: usize,
        h: usize,
        w: usize,
        y_teacher: &[f32],
        ridge: f64,
        adamw_steps: usize,
        lr: f32,
    ) -> (f32, f32) {
        let (h_out, w_out) = self.output_dims(h, w);
        let hw_in = h * w;
        let hw_out = h_out * w_out;
        let m_total = n * hw_out;
        assert_eq!(x_nchw.len(), n * self.in_c * hw_in);
        assert_eq!(y_teacher.len(), n * self.out_c * hw_out);
        if m_total == 0 || self.r_out == 0 || self.r_in == 0 || self.out_c == 0 {
            return (0.0, 0.0);
        }

        let (y_before, _, _) = self.forward_nchw(x_nchw, n, h, w);
        let rel_err_before = rel_frob_err(&y_before, y_teacher);

        let kk = self.r_in * self.kh * self.kw;
        let has_bias = self.bias.is_some();

        // ------------------------------------------------------------------
        // Stage 1: Exact f64 Cholesky ridge refit of proj_out (and bias)
        // ------------------------------------------------------------------
        {
            let d = if has_bias { self.r_out + 1 } else { self.r_out };
            let mut h_aug = vec![0.0f32; d * m_total];
            let mut y_mat = vec![0.0f32; self.out_c * m_total];

            let mut z = vec![0.0f32; self.r_in * hw_in];
            let mut col = vec![0.0f32; kk * hw_out];
            let mut h_mid = vec![0.0f32; self.r_out * hw_out];

            for ni in 0..n {
                let x_n = &x_nchw[ni * self.in_c * hw_in..(ni + 1) * self.in_c * hw_in];
                sgemm_nn(
                    self.r_in,
                    hw_in,
                    self.in_c,
                    1.0,
                    &self.proj_in,
                    self.in_c,
                    x_n,
                    hw_in,
                    0.0,
                    &mut z,
                    hw_in,
                );
                self.im2col_2d(&z, h, w, h_out, w_out, &mut col);
                sgemm_nn(
                    self.r_out,
                    hw_out,
                    kk,
                    1.0,
                    &self.core,
                    kk,
                    &col,
                    hw_out,
                    0.0,
                    &mut h_mid,
                    hw_out,
                );

                let col_off = ni * hw_out;
                for ro in 0..self.r_out {
                    h_aug[ro * m_total + col_off..ro * m_total + col_off + hw_out]
                        .copy_from_slice(&h_mid[ro * hw_out..(ro + 1) * hw_out]);
                }
                let y_n = &y_teacher[ni * self.out_c * hw_out..(ni + 1) * self.out_c * hw_out];
                for oc in 0..self.out_c {
                    y_mat[oc * m_total + col_off..oc * m_total + col_off + hw_out]
                        .copy_from_slice(&y_n[oc * hw_out..(oc + 1) * hw_out]);
                }
            }
            if has_bias {
                h_aug[self.r_out * m_total..(self.r_out + 1) * m_total].fill(1.0);
            }

            // Gram G = H_aug H_aug^T [d, d] and RHS = H_aug Y^T [d, out_c]
            let g_f64 = gram_bbt_f64(&h_aug, d, m_total);
            let mut rhs_f32 = vec![0.0f32; d * self.out_c];
            sgemm_nt(
                d,
                self.out_c,
                m_total,
                1.0,
                &h_aug,
                m_total,
                &y_mat,
                m_total,
                0.0,
                &mut rhs_f32,
                self.out_c,
            );
            let rhs_f64: Vec<f64> = rhs_f32.iter().map(|&v| v as f64).collect();

            let mut diag_ridge = vec![ridge.max(1e-12); d];
            if has_bias {
                // Keep bias essentially unregularized
                diag_ridge[self.r_out] = 1e-12;
            }
            let sol = solve_spd_cholesky_f64(&g_f64, &rhs_f64, d, self.out_c, &diag_ridge);

            for oc in 0..self.out_c {
                for ro in 0..self.r_out {
                    self.proj_out[oc * self.r_out + ro] = sol[ro * self.out_c + oc] as f32;
                }
            }
            if let Some(ref mut b) = self.bias {
                for oc in 0..self.out_c {
                    b[oc] = sol[self.r_out * self.out_c + oc] as f32;
                }
            }
        }

        // ------------------------------------------------------------------
        // Stage 2: Optional BLAS-accelerated AdamW refinement
        // ------------------------------------------------------------------
        if adamw_steps > 0 && lr > 0.0 {
            let total_elems = (n * self.out_c * hw_out) as f32;
            let grad_scale = 2.0 / total_elems;
            let beta1 = 0.9f32;
            let beta2 = 0.999f32;
            let eps = 1e-8f32;
            let weight_decay = 1e-4f32;
            let grad_clip = 1.0f32;

            let mut m_in = vec![0.0f32; self.proj_in.len()];
            let mut v_in = vec![0.0f32; self.proj_in.len()];
            let mut m_core = vec![0.0f32; self.core.len()];
            let mut v_core = vec![0.0f32; self.core.len()];
            let mut m_out = vec![0.0f32; self.proj_out.len()];
            let mut v_out = vec![0.0f32; self.proj_out.len()];
            let mut m_bias = vec![0.0f32; if has_bias { self.out_c } else { 0 }];
            let mut v_bias = vec![0.0f32; if has_bias { self.out_c } else { 0 }];

            let mut d_proj_in = vec![0.0f32; self.proj_in.len()];
            let mut d_core = vec![0.0f32; self.core.len()];
            let mut d_proj_out = vec![0.0f32; self.proj_out.len()];
            let mut d_bias = vec![0.0f32; if has_bias { self.out_c } else { 0 }];

            let mut z = vec![0.0f32; self.r_in * hw_in];
            let mut col = vec![0.0f32; kk * hw_out];
            let mut h_mid = vec![0.0f32; self.r_out * hw_out];
            let mut dy = vec![0.0f32; self.out_c * hw_out];
            let mut dh = vec![0.0f32; self.r_out * hw_out];
            let mut dcol = vec![0.0f32; kk * hw_out];
            let mut dz = vec![0.0f32; self.r_in * hw_in];

            // Snapshot best parameters so aggressive lr can never regress beyond ridge
            let (y_ridge, _, _) = self.forward_nchw(x_nchw, n, h, w);
            let mut best_err = rel_frob_err(&y_ridge, y_teacher);
            let mut best_proj_in = self.proj_in.clone();
            let mut best_core = self.core.clone();
            let mut best_proj_out = self.proj_out.clone();
            let mut best_bias = self.bias.clone();

            for step in 1..=adamw_steps {
                d_proj_in.fill(0.0);
                d_core.fill(0.0);
                d_proj_out.fill(0.0);
                d_bias.fill(0.0);

                let mut step_err_sq = 0.0f64;
                let mut step_ref_sq = 0.0f64;

                for ni in 0..n {
                    let x_n = &x_nchw[ni * self.in_c * hw_in..(ni + 1) * self.in_c * hw_in];
                    let yt_n = &y_teacher[ni * self.out_c * hw_out..(ni + 1) * self.out_c * hw_out];

                    // Forward
                    sgemm_nn(
                        self.r_in,
                        hw_in,
                        self.in_c,
                        1.0,
                        &self.proj_in,
                        self.in_c,
                        x_n,
                        hw_in,
                        0.0,
                        &mut z,
                        hw_in,
                    );
                    self.im2col_2d(&z, h, w, h_out, w_out, &mut col);
                    sgemm_nn(
                        self.r_out,
                        hw_out,
                        kk,
                        1.0,
                        &self.core,
                        kk,
                        &col,
                        hw_out,
                        0.0,
                        &mut h_mid,
                        hw_out,
                    );
                    sgemm_nn(
                        self.out_c,
                        hw_out,
                        self.r_out,
                        1.0,
                        &self.proj_out,
                        self.r_out,
                        &h_mid,
                        hw_out,
                        0.0,
                        &mut dy,
                        hw_out,
                    );
                    if let Some(ref b) = self.bias {
                        for oc in 0..self.out_c {
                            let bv = b[oc];
                            let row = &mut dy[oc * hw_out..(oc + 1) * hw_out];
                            for v in row.iter_mut() {
                                *v += bv;
                            }
                        }
                    }

                    // Residual & MSE gradient
                    for i in 0..dy.len() {
                        let diff = dy[i] - yt_n[i];
                        step_err_sq += (diff as f64) * (diff as f64);
                        step_ref_sq += (yt_n[i] as f64) * (yt_n[i] as f64);
                        dy[i] = diff * grad_scale;
                    }

                    if has_bias {
                        for oc in 0..self.out_c {
                            let mut s = 0.0f32;
                            for &v in &dy[oc * hw_out..(oc + 1) * hw_out] {
                                s += v;
                            }
                            d_bias[oc] += s;
                        }
                    }

                    // Backward through proj_out: d_proj_out += dy @ h_mid^T, dh = proj_out^T @ dy
                    sgemm_nt(
                        self.out_c,
                        self.r_out,
                        hw_out,
                        1.0,
                        &dy,
                        hw_out,
                        &h_mid,
                        hw_out,
                        1.0,
                        &mut d_proj_out,
                        self.r_out,
                    );
                    sgemm_tn(
                        self.r_out,
                        hw_out,
                        self.out_c,
                        1.0,
                        &self.proj_out,
                        self.r_out,
                        &dy,
                        hw_out,
                        0.0,
                        &mut dh,
                        hw_out,
                    );

                    // Backward through core: d_core += dh @ col^T, dcol = core^T @ dh
                    sgemm_nt(
                        self.r_out,
                        kk,
                        hw_out,
                        1.0,
                        &dh,
                        hw_out,
                        &col,
                        hw_out,
                        1.0,
                        &mut d_core,
                        kk,
                    );
                    sgemm_tn(
                        kk,
                        hw_out,
                        self.r_out,
                        1.0,
                        &self.core,
                        kk,
                        &dh,
                        hw_out,
                        0.0,
                        &mut dcol,
                        hw_out,
                    );

                    // Backward through im2col + proj_in: dz = col2im(dcol), d_proj_in += dz @ x_n^T
                    self.col2im_2d(&dcol, h, w, h_out, w_out, &mut dz);
                    sgemm_nt(
                        self.r_in,
                        self.in_c,
                        hw_in,
                        1.0,
                        &dz,
                        hw_in,
                        x_n,
                        hw_in,
                        1.0,
                        &mut d_proj_in,
                        self.in_c,
                    );
                }

                let cur_err = if step_ref_sq > 1e-24 {
                    (step_err_sq / step_ref_sq).sqrt() as f32
                } else {
                    step_err_sq.sqrt() as f32
                };
                if cur_err < best_err {
                    best_err = cur_err;
                    best_proj_in.copy_from_slice(&self.proj_in);
                    best_core.copy_from_slice(&self.core);
                    best_proj_out.copy_from_slice(&self.proj_out);
                    best_bias = self.bias.clone();
                }

                // Global L2 gradient clipping
                let mut gnorm_sq = 0.0f64;
                for &v in d_proj_in
                    .iter()
                    .chain(d_core.iter())
                    .chain(d_proj_out.iter())
                    .chain(d_bias.iter())
                {
                    gnorm_sq += (v as f64) * (v as f64);
                }
                let gnorm = gnorm_sq.sqrt() as f32;
                let clip = if gnorm > grad_clip {
                    grad_clip / gnorm
                } else {
                    1.0
                };

                // Cosine LR decay from lr down to 0.05 * lr
                let progress = (step - 1) as f32 / (adamw_steps.max(1) as f32);
                let lr_t =
                    lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);
                let step_size = lr_t / bc1;
                let inv_bc2_sqrt = 1.0 / bc2.sqrt();
                let wd_factor = 1.0 - lr_t * weight_decay;

                let adamw_update =
                    |param: &mut [f32], grad: &[f32], m: &mut [f32], v: &mut [f32], decay: f32| {
                        for i in 0..param.len() {
                            let gi = grad[i] * clip;
                            let mi = beta1 * m[i] + (1.0 - beta1) * gi;
                            let vi = beta2 * v[i] + (1.0 - beta2) * gi * gi;
                            m[i] = mi;
                            v[i] = vi;
                            param[i] =
                                param[i] * decay - step_size * mi / (vi.sqrt() * inv_bc2_sqrt + eps);
                        }
                    };

                adamw_update(&mut self.proj_in, &d_proj_in, &mut m_in, &mut v_in, wd_factor);
                adamw_update(&mut self.core, &d_core, &mut m_core, &mut v_core, wd_factor);
                adamw_update(&mut self.proj_out, &d_proj_out, &mut m_out, &mut v_out, wd_factor);
                if let Some(ref mut b) = self.bias {
                    adamw_update(b, &d_bias, &mut m_bias, &mut v_bias, 1.0);
                }
            }

            // Restore best snapshot if final step slightly overshot
            let (y_final, _, _) = self.forward_nchw(x_nchw, n, h, w);
            let final_err = rel_frob_err(&y_final, y_teacher);
            if final_err > best_err {
                self.proj_in = best_proj_in;
                self.core = best_core;
                self.proj_out = best_proj_out;
                self.bias = best_bias;
                return (rel_err_before, best_err);
            }
            return (rel_err_before, final_err);
        }

        let (y_after, _, _) = self.forward_nchw(x_nchw, n, h, w);
        let rel_err_after = rel_frob_err(&y_after, y_teacher);
        (rel_err_before, rel_err_after)
    }
}

/// Top-level convenience wrapper for [`Tucker2Conv2d::distill_tucker2_conv2d`].
#[allow(clippy::too_many_arguments)]
pub fn distill_tucker2_conv2d(
    layer: &mut Tucker2Conv2d,
    x_nchw: &[f32],
    n: usize,
    h: usize,
    w: usize,
    y_teacher: &[f32],
    ridge: f64,
    adamw_steps: usize,
    lr: f32,
) -> (f32, f32) {
    layer.distill_tucker2_conv2d(x_nchw, n, h, w, y_teacher, ridge, adamw_steps, lr)
}

// ============================================================================
// Part C — Tucker-2 Causal Conv3d Factorization (`vae3d::CausalConv3d`)
// ============================================================================

/// Tucker-2 factorized causal 3D convolution matching `vae3d::CausalConv3d`
/// semantics (layout `[C, T, H, W]`, `2 * pt` past-only temporal padding,
/// symmetric `(ph, pw)` + far-edge `(pad_end_h, pad_end_w)` spatial padding).
#[derive(Debug, Clone)]
pub struct Tucker2Conv3d {
    /// `[r_in, in_c]` — 1×1×1 input projection.
    pub proj_in: Vec<f32>,
    /// `[r_out, r_in, kt, kh, kw]` — compact causal 3D core convolution.
    pub core: Vec<f32>,
    /// `[out_c, r_out]` — 1×1×1 output projection.
    pub proj_out: Vec<f32>,
    /// Optional `[out_c]` bias.
    pub bias: Option<Vec<f32>>,
    pub in_c: usize,
    pub out_c: usize,
    pub r_in: usize,
    pub r_out: usize,
    pub kt: usize,
    pub kh: usize,
    pub kw: usize,
    pub st: usize,
    pub sh: usize,
    pub sw: usize,
    pub pt: usize,
    pub ph: usize,
    pub pw: usize,
    pub pad_end_h: usize,
    pub pad_end_w: usize,
}

impl Tucker2Conv3d {
    /// Factorize a dense `[out_c, in_c, kt, kh, kw]` causal 3D conv weight tensor
    /// via exact Mode-1 + Mode-2 HOSVD with optional per-channel activation RMS whitening.
    #[allow(clippy::too_many_arguments)]
    pub fn from_conv3d_weight(
        weight: &[f32],
        bias: Option<&[f32]>,
        out_c: usize,
        in_c: usize,
        kernel: (usize, usize, usize),
        stride: (usize, usize, usize),
        pad: (usize, usize, usize),
        pad_end_hw: (usize, usize),
        rank_ratio: f32,
        act_channel_rms: Option<&[f32]>,
    ) -> Self {
        let (kt, kh, kw) = kernel;
        let (st, sh, sw) = stride;
        let (pt, ph, pw) = pad;
        let (pad_end_h, pad_end_w) = pad_end_hw;
        if let Some(b) = bias {
            assert_eq!(b.len(), out_c, "Tucker2Conv3d: bias length mismatch");
        }
        let (proj_in, core, proj_out, r_in, r_out) =
            tucker2_hosvd(weight, out_c, in_c, kt * kh * kw, rank_ratio, act_channel_rms);
        Self {
            proj_in,
            core,
            proj_out,
            bias: bias.map(|b| b.to_vec()),
            in_c,
            out_c,
            r_in,
            r_out,
            kt,
            kh,
            kw,
            st,
            sh,
            sw,
            pt,
            ph,
            pw,
            pad_end_h,
            pad_end_w,
        }
    }

    /// Output `[T, H, W]` dimensions for input `(t, h, w)` under causal temporal
    /// padding (`2 * pt` on the past side) and spatial padding `(ph, pw) + (pad_end_h, pad_end_w)`.
    #[inline]
    pub fn output_dims(&self, t: usize, h: usize, w: usize) -> (usize, usize, usize) {
        let out_t = (2 * self.pt + t).saturating_sub(self.kt) / self.st + 1;
        let out_h = (h + 2 * self.ph + self.pad_end_h).saturating_sub(self.kh) / self.sh + 1;
        let out_w = (w + 2 * self.pw + self.pad_end_w).saturating_sub(self.kw) / self.sw + 1;
        (out_t, out_h, out_w)
    }

    /// `[C, T, H, W]` forward pass: 1×1×1 `proj_in` (SGEMM) → compact causal 3D
    /// core convolution (im2col3d + SGEMM) → 1×1×1 `proj_out` (SGEMM) + bias.
    pub fn forward_cthw(
        &self,
        input: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        assert_eq!(input.len(), self.in_c * t * h * w);
        let (out_t, out_h, out_w) = self.output_dims(t, h, w);
        let plane_in = t * h * w;
        let plane_out = out_t * out_h * out_w;
        let k3 = self.kt * self.kh * self.kw;
        let kk = self.r_in * k3;

        let mut output = vec![0.0f32; self.out_c * plane_out];
        if self.out_c == 0 || plane_out == 0 {
            return (output, out_t, out_h, out_w);
        }

        // 1. 1×1×1 proj_in: [r_in, in_c] @ [in_c, T*H*W] -> [r_in, T*H*W]
        let mut z = vec![0.0f32; self.r_in * plane_in];
        sgemm_nn(
            self.r_in,
            plane_in,
            self.in_c,
            1.0,
            &self.proj_in,
            self.in_c,
            input,
            plane_in,
            0.0,
            &mut z,
            plane_in,
        );

        // 2. Causal 3D im2col on compressed channels z [r_in, T, H, W]
        let mut col = vec![0.0f32; kk * plane_out];
        let left_pad_t = (2 * self.pt) as isize;
        let ph = self.ph as isize;
        let pw = self.pw as isize;

        col.par_chunks_mut(k3 * plane_out)
            .enumerate()
            .for_each(|(ri, col_ri)| {
                let z_ri = &z[ri * plane_in..(ri + 1) * plane_in];
                for a in 0..self.kt {
                    for b in 0..self.kh {
                        for d in 0..self.kw {
                            let k_idx = (a * self.kh + b) * self.kw + d;
                            let dst_row = &mut col_ri[k_idx * plane_out..(k_idx + 1) * plane_out];
                            for ot in 0..out_t {
                                let te = (ot * self.st + a) as isize - left_pad_t;
                                if te < 0 || te >= t as isize {
                                    continue;
                                }
                                let z_t_off = (te as usize) * h * w;
                                let dst_t_off = ot * out_h * out_w;
                                for oh in 0..out_h {
                                    let he = (oh * self.sh + b) as isize - ph;
                                    if he < 0 || he >= h as isize {
                                        continue;
                                    }
                                    let z_h_off = z_t_off + (he as usize) * w;
                                    let dst_h_off = dst_t_off + oh * out_w;
                                    for ow in 0..out_w {
                                        let we = (ow * self.sw + d) as isize - pw;
                                        if we < 0 || we >= w as isize {
                                            continue;
                                        }
                                        dst_row[dst_h_off + ow] = z_ri[z_h_off + we as usize];
                                    }
                                }
                            }
                        }
                    }
                }
            });

        // Core SGEMM: [r_out, r_in * kt * kh * kw] @ [r_in * kt * kh * kw, out_t*out_h*out_w]
        let mut h_mid = vec![0.0f32; self.r_out * plane_out];
        sgemm_nn(
            self.r_out,
            plane_out,
            kk,
            1.0,
            &self.core,
            kk,
            &col,
            plane_out,
            0.0,
            &mut h_mid,
            plane_out,
        );

        // 3. 1×1×1 proj_out: [out_c, r_out] @ [r_out, plane_out] -> [out_c, plane_out]
        sgemm_nn(
            self.out_c,
            plane_out,
            self.r_out,
            1.0,
            &self.proj_out,
            self.r_out,
            &h_mid,
            plane_out,
            0.0,
            &mut output,
            plane_out,
        );

        if let Some(ref b) = self.bias {
            for oc in 0..self.out_c {
                let bv = b[oc];
                let row = &mut output[oc * plane_out..(oc + 1) * plane_out];
                for v in row.iter_mut() {
                    *v += bv;
                }
            }
        }

        (output, out_t, out_h, out_w)
    }

    /// Reconstruct the equivalent dense `[out_c, in_c, kt, kh, kw]` weight tensor.
    pub fn reconstruct_dense(&self) -> Vec<f32> {
        tucker2_reconstruct(
            &self.proj_in,
            &self.core,
            &self.proj_out,
            self.out_c,
            self.in_c,
            self.r_in,
            self.r_out,
            self.kt * self.kh * self.kw,
        )
    }

    /// FLOP reduction factor `dense_macs / tucker_macs` (accounts for 3D stride).
    #[inline]
    pub fn flop_reduction(&self) -> f32 {
        let dense = (self.out_c * self.in_c * self.kt * self.kh * self.kw) as f64;
        let stride_vol = (self.st * self.sh * self.sw).max(1);
        let tucker = (self.r_in * self.in_c * stride_vol
            + self.r_out * self.r_in * self.kt * self.kh * self.kw
            + self.out_c * self.r_out) as f64;
        (dense / tucker.max(1.0)) as f32
    }

    /// Parameter reduction factor `dense_params / tucker_params`.
    #[inline]
    pub fn param_reduction(&self) -> f32 {
        let bias_len = self.bias.as_ref().map_or(0, Vec::len);
        let dense = (self.out_c * self.in_c * self.kt * self.kh * self.kw + bias_len) as f64;
        let tucker = (self.proj_in.len() + self.core.len() + self.proj_out.len() + bias_len) as f64;
        (dense / tucker.max(1.0)) as f32
    }
}

// ============================================================================
// Pure-CPU Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Conv2d;
    use crate::vae3d::{CausalConv3d, Vol};

    fn make_random_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut rng = Xorshift64::new(seed);
        (0..len).map(|_| rng.next_gaussian_f32() * scale).collect()
    }

    #[test]
    fn test_randomized_svd_recovers_exact_low_rank_and_spectrum() {
        let (m, n, true_rank) = (96, 64, 10);
        // Build orthonormal U_true [m, r] and V_true [n, r]
        let mut u_true = make_random_vec(m * true_rank, 101, 1.0);
        orthonormalize_columns_inplace(&mut u_true, m, true_rank);
        let mut v_true = make_random_vec(n * true_rank, 202, 1.0);
        orthonormalize_columns_inplace(&mut v_true, n, true_rank);

        let true_s: Vec<f32> = (0..true_rank).map(|i| 15.0 * 0.72f32.powi(i as i32)).collect();

        // A = U_true @ diag(true_s) @ V_true^T
        let mut us = vec![0.0f32; m * true_rank];
        for r in 0..m {
            for k in 0..true_rank {
                us[r * true_rank + k] = u_true[r * true_rank + k] * true_s[k];
            }
        }
        let mut a = vec![0.0f32; m * n];
        sgemm_nt(m, n, true_rank, 1.0, &us, true_rank, &v_true, true_rank, 0.0, &mut a, n);

        // Randomized path: k = 10 + 8 = 18 < min(96, 64) = 64
        let svd = randomized_svd(&a, m, n, true_rank, 8, 2);
        assert_eq!(svd.rank, true_rank);
        for i in 0..true_rank {
            let rel_s = (svd.s[i] - true_s[i]).abs() / true_s[i];
            assert!(
                rel_s < 1e-4,
                "singular value {i} mismatch: got {}, expected {}, rel={rel_s}",
                svd.s[i],
                true_s[i]
            );
        }

        let recon = svd.reconstruct();
        let err = rel_frob_err(&recon, &a);
        assert!(err < 1e-4, "randomized SVD reconstruction err={err} >= 1e-4");

        // Energy rank selector
        let r90 = choose_energy_rank(&svd.s, 0.90, true_rank);
        assert!(r90 >= 1 && r90 < true_rank);
        let r100 = choose_energy_rank(&svd.s, 1.0, true_rank);
        assert_eq!(r100, true_rank);
    }

    #[test]
    fn test_low_rank_linear_matches_dense_adaln_and_whitened() {
        // AdaLN-shaped matrix [1024, 256] with true rank 24
        let (out_f, in_f, true_r) = (1024, 256, 24);
        let u_gen = make_random_vec(out_f * true_r, 303, 0.25);
        let v_gen = make_random_vec(true_r * in_f, 404, 0.25);
        let mut weight = vec![0.0f32; out_f * in_f];
        sgemm_nn(out_f, in_f, true_r, 1.0, &u_gen, true_r, &v_gen, in_f, 0.0, &mut weight, in_f);
        let bias = make_random_vec(out_f, 505, 0.1);

        let lr = LowRankLinear::from_dense(&weight, Some(&bias), out_f, in_f, true_r, None);
        assert_eq!(lr.rank, true_r);
        assert!(
            lr.compression_ratio() > 8.0,
            "expected >8x compression on [1024,256] rank 24, got {:.2}x",
            lr.compression_ratio()
        );

        let batch = 7;
        let x = make_random_vec(batch * in_f, 606, 1.0);
        let mut y_ref = vec![0.0f32; batch * out_f];
        sgemm_nt(batch, out_f, in_f, 1.0, &x, in_f, &weight, in_f, 0.0, &mut y_ref, out_f);
        for b in 0..batch {
            for o in 0..out_f {
                y_ref[b * out_f + o] += bias[o];
            }
        }

        let mut y_lr = vec![0.0f32; batch * out_f];
        lr.forward(&x, batch, &mut y_lr);
        let err = rel_frob_err(&y_lr, &y_ref);
        assert!(err < 1e-4, "LowRankLinear output error={err}");

        // Activation-whitened factorization improves weighted output error on anisotropic inputs
        let full_w = make_random_vec(256 * 128, 707, 0.1);
        let mut act_scale = vec![0.1f32; 128];
        for i in 0..16 {
            act_scale[i] = 20.0; // heavy outlier input channels
        }
        let mut x_aniso = make_random_vec(32 * 128, 808, 1.0);
        for b in 0..32 {
            for i in 0..128 {
                x_aniso[b * 128 + i] *= act_scale[i];
            }
        }
        let mut y_true = vec![0.0f32; 32 * 256];
        sgemm_nt(32, 256, 128, 1.0, &x_aniso, 128, &full_w, 128, 0.0, &mut y_true, 256);

        let lr_plain = LowRankLinear::from_dense(&full_w, None, 256, 128, 16, None);
        let lr_white =
            LowRankLinear::from_dense_whitened(&full_w, None, 256, 128, 16, None, Some(&act_scale));
        let mut y_plain = vec![0.0f32; 32 * 256];
        let mut y_white = vec![0.0f32; 32 * 256];
        lr_plain.forward(&x_aniso, 32, &mut y_plain);
        lr_white.forward(&x_aniso, 32, &mut y_white);
        let err_plain = rel_frob_err(&y_plain, &y_true);
        let err_white = rel_frob_err(&y_white, &y_true);
        assert!(
            err_white < err_plain * 0.25,
            "whitened SVD should crush plain SVD on anisotropic inputs: white={err_white} vs plain={err_plain}"
        );
    }

    #[test]
    fn test_tucker2_conv2d_exact_low_rank_and_distillation_reduces_error() {
        // 1. Exact low-rank Conv2d recovery (< 1e-4 vs Conv2d::forward)
        let (in_c, out_c, r_in, r_out, kh, kw) = (32, 32, 16, 16, 3, 3);
        let gt = Tucker2Conv2d {
            proj_in: make_random_vec(r_in * in_c, 11, 0.3),
            core: make_random_vec(r_out * r_in * kh * kw, 12, 0.2),
            proj_out: make_random_vec(out_c * r_out, 13, 0.3),
            bias: Some(make_random_vec(out_c, 14, 0.1)),
            in_c,
            out_c,
            r_in,
            r_out,
            kh,
            kw,
            stride: 1,
            pad: 1,
        };
        let dense_w = gt.reconstruct_dense();
        let mut dense_conv = Conv2d::new(in_c, out_c, 3, 1, 1, true);
        dense_conv.weight = dense_w.clone();
        dense_conv.bias = gt.bias.clone();

        let tucker = Tucker2Conv2d::from_conv2d_weight(
            &dense_w,
            gt.bias.as_deref(),
            out_c,
            in_c,
            kh,
            kw,
            1,
            1,
            0.5,
            None,
        );
        assert_eq!((tucker.r_in, tucker.r_out), (16, 16));
        assert!(tucker.flop_reduction() > 2.0, "expected >2x FLOP reduction");
        assert!(tucker.param_reduction() > 2.0, "expected >2x param reduction");

        let (n, h, w) = (2, 10, 12);
        let x = make_random_vec(n * in_c * h * w, 15, 1.0);
        let mut y_dense = Vec::new();
        let (oh_d, ow_d) = dense_conv.forward(&x, n, h, w, &mut y_dense);
        let (y_tucker, oh_t, ow_t) = tucker.forward_nchw(&x, n, h, w);
        assert_eq!((oh_t, ow_t), (oh_d, ow_d));
        let err = rel_frob_err(&y_tucker, &y_dense);
        assert!(err < 1e-4, "Tucker2Conv2d exact low-rank err={err} >= 1e-4");

        // 2. Full-rank random Conv2d: ridge + AdamW distillation strictly reduces error
        let (ic2, oc2) = (32, 32);
        let mut full_conv = Conv2d::new(ic2, oc2, 3, 1, 1, true);
        full_conv.weight = make_random_vec(oc2 * ic2 * 9, 21, 0.15);
        full_conv.bias = Some(make_random_vec(oc2, 22, 0.1));

        let x_cal = make_random_vec(2 * ic2 * 8 * 8, 23, 1.0);
        let mut y_teacher = Vec::new();
        full_conv.forward(&x_cal, 2, 8, 8, &mut y_teacher);

        let mut student = Tucker2Conv2d::from_conv2d_weight(
            &full_conv.weight,
            full_conv.bias.as_deref(),
            oc2,
            ic2,
            3,
            3,
            1,
            1,
            0.5,
            None,
        );
        // First check ridge-only reduction
        let mut student_ridge = student.clone();
        let (err_before, err_ridge) = student_ridge.distill_tucker2_conv2d(
            &x_cal, 2, 8, 8, &y_teacher, 1e-4, 0, 0.0,
        );
        assert!(
            err_ridge < err_before,
            "ridge refit should reduce error: before={err_before}, after_ridge={err_ridge}"
        );

        // Now check ridge + AdamW reduces even further
        let (err_before2, err_adamw) = student.distill_tucker2_conv2d(
            &x_cal, 2, 8, 8, &y_teacher, 1e-4, 30, 5e-3,
        );
        assert!((err_before2 - err_before).abs() < 1e-6);
        assert!(
            err_adamw < err_ridge,
            "AdamW should further reduce error beyond ridge: ridge={err_ridge}, adamw={err_adamw}"
        );
    }

    #[test]
    fn test_tucker2_conv3d_matches_causal_conv3d_exact_low_rank() {
        let (in_c, out_c, r_in, r_out) = (24, 24, 8, 8);
        let (kt, kh, kw) = (3, 3, 3);
        let (st, sh, sw) = (1, 1, 1);
        let (pt, ph, pw) = (1, 1, 1);

        let gt = Tucker2Conv3d {
            proj_in: make_random_vec(r_in * in_c, 31, 0.3),
            core: make_random_vec(r_out * r_in * kt * kh * kw, 32, 0.15),
            proj_out: make_random_vec(out_c * r_out, 33, 0.3),
            bias: Some(make_random_vec(out_c, 34, 0.1)),
            in_c,
            out_c,
            r_in,
            r_out,
            kt,
            kh,
            kw,
            st,
            sh,
            sw,
            pt,
            ph,
            pw,
            pad_end_h: 0,
            pad_end_w: 0,
        };
        let dense_w = gt.reconstruct_dense();

        let mut causal = CausalConv3d::new(in_c, out_c, (kt, kh, kw), (st, sh, sw), (pt, ph, pw), true);
        causal.weight = dense_w.clone();
        causal.bias = gt.bias.clone();

        let tucker = Tucker2Conv3d::from_conv3d_weight(
            &dense_w,
            gt.bias.as_deref(),
            out_c,
            in_c,
            (kt, kh, kw),
            (st, sh, sw),
            (pt, ph, pw),
            (0, 0),
            1.0 / 3.0,
            None,
        );
        assert_eq!((tucker.r_in, tucker.r_out), (8, 8));
        assert!(tucker.flop_reduction() > 5.0, "expected >5x 3D FLOP reduction");

        let (t, h, w) = (4, 5, 6);
        let x_data = make_random_vec(in_c * t * h * w, 35, 1.0);
        let vol_in = Vol::new(x_data.clone(), in_c, t, h, w);
        let vol_ref = causal.forward(&vol_in, None);
        let (y_tucker, ot, oh, ow) = tucker.forward_cthw(&x_data, t, h, w);
        assert_eq!((ot, oh, ow), (vol_ref.t, vol_ref.h, vol_ref.w));

        let err = rel_frob_err(&y_tucker, &vol_ref.data);
        assert!(err < 1e-4, "Tucker2Conv3d causal exact low-rank err={err} >= 1e-4");

        // Also test strided + asymmetric pad_end_hw (Wan downsample2d style)
        let mut causal_ds = CausalConv3d::new(in_c, out_c, (1, 3, 3), (1, 2, 2), (0, 0, 0), true);
        causal_ds.pad_end_hw = (1, 1);
        let gt_ds = Tucker2Conv3d {
            proj_in: make_random_vec(r_in * in_c, 41, 0.3),
            core: make_random_vec(r_out * r_in * 9, 42, 0.2),
            proj_out: make_random_vec(out_c * r_out, 43, 0.3),
            bias: Some(make_random_vec(out_c, 44, 0.1)),
            in_c,
            out_c,
            r_in,
            r_out,
            kt: 1,
            kh: 3,
            kw: 3,
            st: 1,
            sh: 2,
            sw: 2,
            pt: 0,
            ph: 0,
            pw: 0,
            pad_end_h: 1,
            pad_end_w: 1,
        };
        let ds_w = gt_ds.reconstruct_dense();
        causal_ds.weight = ds_w.clone();
        causal_ds.bias = gt_ds.bias.clone();
        let tucker_ds = Tucker2Conv3d::from_conv3d_weight(
            &ds_w,
            gt_ds.bias.as_deref(),
            out_c,
            in_c,
            (1, 3, 3),
            (1, 2, 2),
            (0, 0, 0),
            (1, 1),
            1.0 / 3.0,
            None,
        );
        let vol_ds_ref = causal_ds.forward(&vol_in, None);
        let (y_ds, dt, dh, dw) = tucker_ds.forward_cthw(&x_data, t, h, w);
        assert_eq!((dt, dh, dw), (vol_ds_ref.t, vol_ds_ref.h, vol_ds_ref.w));
        let err_ds = rel_frob_err(&y_ds, &vol_ds_ref.data);
        assert!(err_ds < 1e-4, "Tucker2Conv3d strided pad_end err={err_ds} >= 1e-4");
    }

    #[test]
    fn test_tucker2_conv2d_activation_whitened_and_wide_svd() {
        // Test wide SVD (m < n) + exact path (k == m) + rank-deficient matrix
        let (m, n, true_r) = (20, 64, 6);
        let a_u = make_random_vec(m * true_r, 51, 0.4);
        let a_v = make_random_vec(true_r * n, 52, 0.4);
        let mut a = vec![0.0f32; m * n];
        sgemm_nn(m, n, true_r, 1.0, &a_u, true_r, &a_v, n, 0.0, &mut a, n);
        let svd_over = randomized_svd(&a, m, n, 12, 8, 2); // k=20 == m exact path, rank > true_r
        assert!(rel_frob_err(&svd_over.reconstruct(), &a) < 1e-4);
        assert!(svd_over.s[true_r] < 1e-4, "tail singular value should be ~0");

        // Activation-whitened Tucker2Conv2d beats plain Tucker2Conv2d on anisotropic channel activations
        // Mode-2 compresses 32 -> 8 while 8 input channels carry >99.9% of activation energy
        let (in_c, out_c) = (32, 8);
        let mut conv = Conv2d::new(in_c, out_c, 3, 1, 1, false);
        conv.weight = make_random_vec(out_c * in_c * 9, 61, 0.15);

        let mut rms = vec![0.1f32; in_c];
        for c in 0..8 {
            rms[c] = 15.0;
        }
        let mut x = make_random_vec(2 * in_c * 8 * 8, 62, 1.0);
        for ni in 0..2 {
            for c in 0..in_c {
                for p in 0..64 {
                    x[(ni * in_c + c) * 64 + p] *= rms[c];
                }
            }
        }
        let mut y_ref = Vec::new();
        conv.forward(&x, 2, 8, 8, &mut y_ref);

        let t_plain = Tucker2Conv2d::from_conv2d_weight(
            &conv.weight, None, out_c, in_c, 3, 3, 1, 1, 0.25, None,
        );
        let t_white = Tucker2Conv2d::from_conv2d_weight(
            &conv.weight, None, out_c, in_c, 3, 3, 1, 1, 0.25, Some(&rms),
        );
        let (y_plain, _, _) = t_plain.forward_nchw(&x, 2, 8, 8);
        let (y_white, _, _) = t_white.forward_nchw(&x, 2, 8, 8);
        let err_plain = rel_frob_err(&y_plain, &y_ref);
        let err_white = rel_frob_err(&y_white, &y_ref);
        assert!(
            err_white < 0.05 && err_white < err_plain * 0.1,
            "whitened Tucker2Conv2d should crush plain on anisotropic channels: white={err_white} vs plain={err_plain}"
        );
    }
}
