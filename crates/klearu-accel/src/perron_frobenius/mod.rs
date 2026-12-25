//! System Y: Perron–Frobenius Transfer Operators, Ulam–Galerkin Discretization,
//! PCCA+ Metastable Clustering & Transition Path Theory Committors.
//!
//! Discretizes continuous latent trajectories into a finite-state Markov State Model (MSM)
//! via deterministic k-means++ Ulam cell partitioning and estimates the row-stochastic
//! Perron–Frobenius / Koopman transition matrix `P ∈ R^{M × M}`:
//!
//! - [`PerronFrobeniusModel::fit_from_trajectories`]: Ulam–Galerkin clustering, empirical
//!   transition counts with optional Laplace/Dirichlet smoothing, and exact stationary
//!   distribution `π` (`π^T P = π^T`, `∑ π_i = 1`).
//! - [`PerronFrobeniusModel::push_density`] & [`PerronFrobeniusModel::predict_multimodal`]:
//!   Exact forward density propagation `ρ_{t+k} = ρ_t P^k` capturing multimodal branching
//!   futures where unimodal mean regression collapses onto forbidden regions.
//! - [`PerronFrobeniusModel::leading_eigenpairs`]: Leading eigenvalues `1 = λ_1 ≥ |λ_2| ≥ ...`
//!   and right eigenvectors via symmetric similarity transform `D_π^{1/2} P D_π^{-1/2}` +
//!   Cyclic Jacobi when detailed balance holds, and full Hessenberg + Francis implicit
//!   double-shift Real Schur decomposition for general non-reversible Markov chains;
//!   computes exact spectral gap `1 - |λ_2|` and implied mixing timescale `-1 / ln(|λ_2|)`.
//! - [`PerronFrobeniusModel::pcca_plus`]: Perron Cluster Cluster Analysis (Deuflhard–Weber
//!   2005; Röblitz–Weber 2013) mapping the dominant `K`-dimensional invariant subspace `X`
//!   via an optimal inner-simplex transform `A` into fuzzy metastable memberships
//!   `χ = X A ∈ [0, 1]^{M × K}` (`∑_c χ_{ic} = 1`), crisp macrostate assignments, and
//!   row-stochastic coarse-grained macrostate transitions.
//! - [`PerronFrobeniusModel::committor_probabilities`]: Exact Transition Path Theory (TPT)
//!   forward committor solving `(I - P_{II}) q_I = P_{IB} 1_B` with boundary conditions
//!   `q_A = 0`, `q_B = 1`.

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

    /// Uniform in `[0.0, 1.0)`.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform integer in `0..bound`.
    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() % (bound as u64)) as usize
    }
}

// ---------------------------------------------------------------------------
// Dense f64 linear algebra helpers (self-contained, zero external deps)
// ---------------------------------------------------------------------------

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        s += d * d;
    }
    s
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for t in 0..k {
            let a_it = a_row[t];
            if a_it == 0.0 {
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

/// Partial-pivoted LU linear solver `A x = b` for `n × n` matrix `a` (row-major).
fn lu_solve(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut lu = a.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();

    for k in 0..n {
        let mut piv_row = k;
        let mut piv_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = i;
            }
        }
        if !piv_val.is_finite() || piv_val < 1e-14 {
            return Err(format!(
                "linear system is singular or ill-conditioned at pivot {k} (|piv|={piv_val:.3e})"
            ));
        }
        if piv_row != k {
            perm.swap(k, piv_row);
            for j in 0..n {
                lu.swap(k * n + j, piv_row * n + j);
            }
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            lu[i * n + k] = factor;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
        }
    }

    // Forward substitution: L y = P b
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = b[perm[i]];
        for j in 0..i {
            sum -= lu[i * n + j] * y[j];
        }
        y[i] = sum;
    }

    // Backward substitution: U x = y
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu[i * n + j] * x[j];
        }
        x[i] = sum / lu[i * n + i];
    }
    Ok(x)
}

/// Invert a small `n × n` matrix via partial-pivoted LU.
fn invert_matrix(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut inv = vec![0.0_f64; n * n];
    for col in 0..n {
        let mut e = vec![0.0_f64; n];
        e[col] = 1.0;
        let x = lu_solve(a, &e, n)?;
        for row in 0..n {
            inv[row * n + col] = x[row];
        }
    }
    Ok(inv)
}

/// Cyclic Jacobi symmetric eigendecomposition `A = V diag(evals) V^T`.
///
/// Returns `(evals, v_cols)` where `v_cols[k]` is the unit eigenvector for `evals[k]`.
fn jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 100;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let evals: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    let vecs: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..n).map(|i| v[i * n + j]).collect())
        .collect();
    (evals, vecs)
}

// ---------------------------------------------------------------------------
// General Real Schur Decomposition (Hessenberg + Francis double-shift QR)
// ---------------------------------------------------------------------------

/// Reduce general square `A` (`n × n`) to upper Hessenberg `H = Q^T A Q`.
fn hessenberg_reduce(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut h = a.to_vec();
    let mut q = vec![0.0_f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    if n <= 2 {
        return (h, q);
    }

    let mut v = vec![0.0_f64; n];
    for k in 0..(n - 2) {
        let m = n - (k + 1);
        let mut norm_sq = 0.0_f64;
        for r in 0..m {
            let val = h[(k + 1 + r) * n + k];
            v[r] = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-30 {
            continue;
        }
        let alpha = if v[0] >= 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let mut v_sq = 0.0_f64;
        for r in 0..m {
            v_sq += v[r] * v[r];
        }
        if v_sq < 1e-30 {
            continue;
        }
        let beta = 2.0 / v_sq;

        // Left update: H[k+1..n, k..n] -= beta * v * (v^T H[k+1..n, k..n])
        for j in k..n {
            let mut dot = 0.0_f64;
            for r in 0..m {
                dot += v[r] * h[(k + 1 + r) * n + j];
            }
            let scale = beta * dot;
            for r in 0..m {
                h[(k + 1 + r) * n + j] -= scale * v[r];
            }
        }
        // Clean sub-subdiagonal column k explicitly
        h[(k + 1) * n + k] = alpha;
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }

        // Right update: H[0..n, k+1..n] -= beta * (H[0..n, k+1..n] v) * v^T
        for i in 0..n {
            let mut dot = 0.0_f64;
            for r in 0..m {
                dot += h[i * n + (k + 1 + r)] * v[r];
            }
            let scale = beta * dot;
            for r in 0..m {
                h[i * n + (k + 1 + r)] -= scale * v[r];
            }
        }

        // Accumulate Q: Q[0..n, k+1..n] -= beta * (Q[0..n, k+1..n] v) * v^T
        for i in 0..n {
            let mut dot = 0.0_f64;
            for r in 0..m {
                dot += q[i * n + (k + 1 + r)] * v[r];
            }
            let scale = beta * dot;
            for r in 0..m {
                q[i * n + (k + 1 + r)] -= scale * v[r];
            }
        }
    }
    (h, q)
}

/// Apply a small Householder reflector of size `len` (`2` or `3`) defined by `vec[0..len]`
/// at offset `idx` to `H` (from left and right) and `Q` (from right).
fn apply_small_householder(
    h: &mut [f64],
    q: &mut [f64],
    n: usize,
    idx: usize,
    col_start: usize,
    len: usize,
    vec_in: &[f64],
) {
    let mut norm_sq = 0.0_f64;
    for r in 0..len {
        norm_sq += vec_in[r] * vec_in[r];
    }
    let norm = norm_sq.sqrt();
    if norm < 1e-30 {
        return;
    }
    let mut v = [0.0_f64; 3];
    for r in 0..len {
        v[r] = vec_in[r];
    }
    let alpha = if v[0] >= 0.0 { -norm } else { norm };
    v[0] -= alpha;
    let mut v_sq = 0.0_f64;
    for r in 0..len {
        v_sq += v[r] * v[r];
    }
    if v_sq < 1e-30 {
        return;
    }
    let beta = 2.0 / v_sq;

    // Left update on H[idx..idx+len, col_start..n]
    for j in col_start..n {
        let mut dot = 0.0_f64;
        for r in 0..len {
            dot += v[r] * h[(idx + r) * n + j];
        }
        let sc = beta * dot;
        for r in 0..len {
            h[(idx + r) * n + j] -= sc * v[r];
        }
    }

    // Right update on H[0..n, idx..idx+len]
    for i in 0..n {
        let mut dot = 0.0_f64;
        for r in 0..len {
            dot += h[i * n + (idx + r)] * v[r];
        }
        let sc = beta * dot;
        for r in 0..len {
            h[i * n + (idx + r)] -= sc * v[r];
        }
    }

    // Right update on Q[0..n, idx..idx+len]
    for i in 0..n {
        let mut dot = 0.0_f64;
        for r in 0..len {
            dot += q[i * n + (idx + r)] * v[r];
        }
        let sc = beta * dot;
        for r in 0..len {
            q[i * n + (idx + r)] -= sc * v[r];
        }
    }
}

/// Apply Givens similarity transformation to triangularize a 2×2 real-eigenvalue block
/// at `(idx, idx+1)` of `H` and accumulate into `Q`.
fn triangularize_2x2_real(h: &mut [f64], q: &mut [f64], n: usize, idx: usize) {
    let a = h[idx * n + idx];
    let b = h[idx * n + (idx + 1)];
    let c = h[(idx + 1) * n + idx];
    let d = h[(idx + 1) * n + (idx + 1)];

    if c.abs() < 1e-15 {
        h[(idx + 1) * n + idx] = 0.0;
        return;
    }

    let diff = a - d;
    let disc = diff * diff + 4.0 * b * c;
    if disc < 0.0 {
        return;
    }
    let sqrt_disc = disc.sqrt();
    // Choose eigenvalue closest to `a` (or larger magnitude) for stable eigenvector
    let lam1 = 0.5 * (a + d + if diff >= 0.0 { sqrt_disc } else { -sqrt_disc });

    // Right eigenvector [u, v]^T for lam1: (a - lam1) u + b v = 0, c u + (d - lam1) v = 0
    let (u, v) = if (a - lam1).abs() + b.abs() >= c.abs() + (d - lam1).abs() {
        (b, lam1 - a)
    } else {
        (lam1 - d, c)
    };
    let norm = (u * u + v * v).sqrt();
    if norm < 1e-30 {
        return;
    }
    let cs = u / norm;
    let sn = v / norm;

    // G = [[cs, -sn], [sn, cs]], H <- G^T H G, Q <- Q G
    // Left multiply by G^T on rows idx, idx+1 (columns idx..n)
    for j in idx..n {
        let r0 = h[idx * n + j];
        let r1 = h[(idx + 1) * n + j];
        h[idx * n + j] = cs * r0 + sn * r1;
        h[(idx + 1) * n + j] = -sn * r0 + cs * r1;
    }
    // Right multiply by G on cols idx, idx+1 (rows 0..n)
    for i in 0..n {
        let c0 = h[i * n + idx];
        let c1 = h[i * n + (idx + 1)];
        h[i * n + idx] = cs * c0 + sn * c1;
        h[i * n + (idx + 1)] = -sn * c0 + cs * c1;
    }
    // Clean exact zero subdiagonal
    h[(idx + 1) * n + idx] = 0.0;

    // Accumulate Q <- Q G
    for i in 0..n {
        let c0 = q[i * n + idx];
        let c1 = q[i * n + (idx + 1)];
        q[i * n + idx] = cs * c0 + sn * c1;
        q[i * n + (idx + 1)] = -sn * c0 + cs * c1;
    }
}

/// Real Schur decomposition `A = Q T Q^T` via Hessenberg reduction + Francis double-shift QR.
///
/// Returns `(T, Q)` where `T` is quasi-upper-triangular (`1×1` real blocks and `2×2` complex
/// conjugate blocks) and `Q` is orthogonal.
fn real_schur(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a[0]], vec![1.0]);
    }
    let (mut h, mut q) = hessenberg_reduce(a, n);

    let eps = 1e-13_f64;
    let max_iters_per_eig = 80;
    let mut hi = n - 1;
    let mut iter = 0usize;

    while hi > 0 {
        // Find active lower index `lo` via subdiagonal deflation
        let mut lo = hi;
        while lo > 0 {
            let sub = h[lo * n + (lo - 1)].abs();
            let scale = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let thresh = eps * if scale > 1e-30 { scale } else { 1.0 };
            if sub <= thresh {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        if lo == hi {
            // 1×1 block deflated
            hi = hi.saturating_sub(1);
            iter = 0;
            continue;
        }

        if lo + 1 == hi {
            // 2×2 block deflated
            let a00 = h[lo * n + lo];
            let a01 = h[lo * n + hi];
            let a10 = h[hi * n + lo];
            let a11 = h[hi * n + hi];
            let disc = (a00 - a11) * (a00 - a11) + 4.0 * a01 * a10;
            if disc >= 0.0 {
                triangularize_2x2_real(&mut h, &mut q, n, lo);
            }
            hi = lo.saturating_sub(1);
            iter = 0;
            continue;
        }

        iter += 1;
        if iter > max_iters_per_eig {
            // Force deflation on smallest subdiagonal in active range to prevent infinite loop
            let mut min_idx = hi;
            let mut min_val = h[hi * n + (hi - 1)].abs();
            for i in (lo + 1)..hi {
                let v = h[i * n + (i - 1)].abs();
                if v < min_val {
                    min_val = v;
                    min_idx = i;
                }
            }
            h[min_idx * n + (min_idx - 1)] = 0.0;
            iter = 0;
            continue;
        }

        // Compute double shift (s = trace, t = det)
        let (s, t) = if iter % 10 == 0 {
            // Ad-hoc exceptional shift to break cyclic/permutation stagnation
            let w = h[hi * n + (hi - 1)].abs() + h[(hi - 1) * n + (hi - 2)].abs();
            let shift_s = 1.5 * w;
            let shift_t = 0.4375 * w * w;
            (shift_s, shift_t)
        } else {
            let a11 = h[(hi - 1) * n + (hi - 1)];
            let a12 = h[(hi - 1) * n + hi];
            let a21 = h[hi * n + (hi - 1)];
            let a22 = h[hi * n + hi];
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        // First column of (H - l1 I)(H - l2 I) = H^2 - s H + t I
        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];

        let mut x = h00 * h00 + h01 * h10 - s * h00 + t;
        let mut y = h10 * (h00 + h11 - s);
        let mut z = h10 * h21;

        for k in lo..hi {
            let len = if k + 2 <= hi { 3 } else { 2 };
            let col_start = if k > lo { k - 1 } else { lo };
            let vec_in = [x, y, z];
            apply_small_householder(&mut h, &mut q, n, k, col_start, len, &vec_in[..len]);

            // Zero out exact sub-Hessenberg entries created in column k - 1
            if k > lo {
                h[(k + 1) * n + (k - 1)] = 0.0;
                if len == 3 {
                    h[(k + 2) * n + (k - 1)] = 0.0;
                }
            }

            if k + 1 < hi {
                x = h[(k + 1) * n + k];
                y = h[(k + 2) * n + k];
                z = if k + 3 <= hi { h[(k + 3) * n + k] } else { 0.0 };
            }
        }
    }

    (h, q)
}

/// Eigenvalue descriptor extracted from a Real Schur form `T`.
#[derive(Debug, Clone)]
struct SchurBlock {
    /// Start index in `T`.
    idx: usize,
    /// `1` for real eigenvalue, `2` for complex conjugate pair `re ± i im`.
    size: usize,
    re: f64,
    im: f64,
}

impl SchurBlock {
    #[inline]
    fn modulus(&self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// Extract block structure (1×1 real and 2×2 complex conjugate blocks) from Real Schur `T`.
fn extract_schur_blocks(t: &[f64], n: usize) -> Vec<SchurBlock> {
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < n {
        if i + 1 < n && t[(i + 1) * n + i].abs() > 1e-12 {
            let a = t[i * n + i];
            let b = t[i * n + (i + 1)];
            let c = t[(i + 1) * n + i];
            let d = t[(i + 1) * n + (i + 1)];
            let tr = 0.5 * (a + d);
            let disc = (a - d) * (a - d) + 4.0 * b * c;
            if disc < 0.0 {
                blocks.push(SchurBlock {
                    idx: i,
                    size: 2,
                    re: tr,
                    im: 0.5 * (-disc).sqrt(),
                });
            } else {
                // Rare nearly-real 2×2 block: emit real parts
                let sd = 0.5 * disc.sqrt();
                blocks.push(SchurBlock {
                    idx: i,
                    size: 1,
                    re: tr + sd,
                    im: 0.0,
                });
                blocks.push(SchurBlock {
                    idx: i + 1,
                    size: 1,
                    re: tr - sd,
                    im: 0.0,
                });
            }
            i += 2;
        } else {
            blocks.push(SchurBlock {
                idx: i,
                size: 1,
                re: t[i * n + i],
                im: 0.0,
            });
            i += 1;
        }
    }
    blocks
}

/// Compute exact right eigenvector of `P = Q T Q^T` for a real 1×1 Schur block at column `j`.
fn schur_real_eigenvector(t: &[f64], q: &[f64], n: usize, j: usize) -> Vec<f64> {
    let lam = t[j * n + j];
    let mut y = vec![0.0_f64; n];
    y[j] = 1.0;

    let mut i = j;
    while i > 0 {
        i -= 1;
        // Check if (i-1, i) is a 2×2 block
        if i > 0 && t[i * n + (i - 1)].abs() > 1e-12 {
            let r0 = i - 1;
            let r1 = i;
            let mut rhs0 = 0.0_f64;
            let mut rhs1 = 0.0_f64;
            for m in (r1 + 1)..=j {
                rhs0 -= t[r0 * n + m] * y[m];
                rhs1 -= t[r1 * n + m] * y[m];
            }
            let m00 = t[r0 * n + r0] - lam;
            let m01 = t[r0 * n + r1];
            let m10 = t[r1 * n + r0];
            let m11 = t[r1 * n + r1] - lam;
            let det = m00 * m11 - m01 * m10;
            if det.abs() > 1e-24 {
                y[r0] = (m11 * rhs0 - m01 * rhs1) / det;
                y[r1] = (-m10 * rhs0 + m00 * rhs1) / det;
            }
            i -= 1;
        } else {
            let mut rhs = 0.0_f64;
            for m in (i + 1)..=j {
                rhs -= t[i * n + m] * y[m];
            }
            let denom = t[i * n + i] - lam;
            if denom.abs() > 1e-14 {
                y[i] = rhs / denom;
            } else {
                // Perturb slightly for defective / repeated eigenvalue
                let sign = if denom >= 0.0 { 1.0 } else { -1.0 };
                y[i] = rhs / (sign * 1e-14);
            }
        }
    }

    // Transform back: v = Q y
    let mut v = vec![0.0_f64; n];
    for row in 0..n {
        let mut acc = 0.0_f64;
        for col in 0..=j {
            acc += q[row * n + col] * y[col];
        }
        v[row] = acc;
    }
    normalize_canonical(&mut v);
    v
}

/// Compute real & imaginary parts of a complex conjugate right eigenvector pair `(v_re, v_im)`
/// for a 2×2 Real Schur block at `(idx, idx+1)`.
fn schur_complex_eigenvector_pair(
    t: &[f64],
    q: &[f64],
    n: usize,
    idx: usize,
    re: f64,
    im: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut yr = vec![0.0_f64; n];
    let mut yi = vec![0.0_f64; n];

    // Solve 2×2 block (T_block - (re + i im) I) (yr + i yi) = 0
    let a = t[idx * n + idx];
    let b = t[idx * n + (idx + 1)];
    let c = t[(idx + 1) * n + idx];
    if b.abs() >= c.abs() {
        yr[idx] = b;
        yi[idx] = 0.0;
        yr[idx + 1] = re - a;
        yi[idx + 1] = im;
    } else {
        yr[idx] = re - t[(idx + 1) * n + (idx + 1)];
        yi[idx] = im;
        yr[idx + 1] = c;
        yi[idx + 1] = 0.0;
    }

    let j = idx + 1;
    let mut i = idx;
    while i > 0 {
        i -= 1;
        if i > 0 && t[i * n + (i - 1)].abs() > 1e-12 {
            // 4×4 real system for 2×2 complex block
            let r0 = i - 1;
            let r1 = i;
            let mut rhs = [0.0_f64; 4];
            for m in (r1 + 1)..=j {
                rhs[0] -= t[r0 * n + m] * yr[m];
                rhs[1] -= t[r0 * n + m] * yi[m];
                rhs[2] -= t[r1 * n + m] * yr[m];
                rhs[3] -= t[r1 * n + m] * yi[m];
            }
            let a00 = t[r0 * n + r0] - re;
            let a01 = t[r0 * n + r1];
            let a10 = t[r1 * n + r0];
            let a11 = t[r1 * n + r1] - re;
            let mat = [
                a00, im, a01, 0.0, -im, a00, 0.0, a01, a10, 0.0, a11, im, 0.0, a10, -im, a11,
            ];
            if let Ok(sol) = lu_solve(&mat, &rhs, 4) {
                yr[r0] = sol[0];
                yi[r0] = sol[1];
                yr[r1] = sol[2];
                yi[r1] = sol[3];
            }
            i -= 1;
        } else {
            let mut rhs_r = 0.0_f64;
            let mut rhs_i = 0.0_f64;
            for m in (i + 1)..=j {
                rhs_r -= t[i * n + m] * yr[m];
                rhs_i -= t[i * n + m] * yi[m];
            }
            let dr = t[i * n + i] - re;
            let di = -im;
            let denom = dr * dr + di * di;
            if denom > 1e-24 {
                yr[i] = (rhs_r * dr + rhs_i * di) / denom;
                yi[i] = (rhs_i * dr - rhs_r * di) / denom;
            }
        }
    }

    let mut vr = vec![0.0_f64; n];
    let mut vi = vec![0.0_f64; n];
    for row in 0..n {
        let mut ar = 0.0_f64;
        let mut ai = 0.0_f64;
        for col in 0..=j {
            let qrc = q[row * n + col];
            ar += qrc * yr[col];
            ai += qrc * yi[col];
        }
        vr[row] = ar;
        vi[row] = ai;
    }
    normalize_canonical(&mut vr);
    normalize_canonical(&mut vi);
    (vr, vi)
}

/// Normalize vector to unit Euclidean norm with deterministic sign (largest-abs entry positive).
fn normalize_canonical(v: &mut [f64]) {
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm < 1e-30 {
        return;
    }
    let mut max_idx = 0;
    let mut max_abs = 0.0_f64;
    for (i, &x) in v.iter().enumerate() {
        if x.abs() > max_abs {
            max_abs = x.abs();
            max_idx = i;
        }
    }
    let sign = if v[max_idx] < 0.0 { -1.0 } else { 1.0 };
    let inv = sign / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

// ---------------------------------------------------------------------------
// Public API types
// ---------------------------------------------------------------------------

/// Configuration for Ulam–Galerkin Markov State Model discretization.
#[derive(Debug, Clone, PartialEq)]
pub struct UlamConfig {
    /// Number of discrete Ulam cells (microstates) `M`.
    pub num_states: usize,
    /// Maximum Lloyd k-means refinement iterations after k-means++ seeding.
    pub kmeans_iters: usize,
    /// Additive Dirichlet/Laplace pseudocount per transition entry (`>= 0.0`).
    pub smoothing: f64,
    /// Deterministic PRNG seed for k-means++ initialization.
    pub seed: u64,
}

impl Default for UlamConfig {
    fn default() -> Self {
        Self {
            num_states: 16,
            kmeans_iters: 50,
            smoothing: 1e-6,
            seed: 42,
        }
    }
}

/// Output of PCCA+ (Perron Cluster Cluster Analysis) metastable decomposition.
#[derive(Debug, Clone)]
pub struct PccaResult {
    /// Fuzzy metastable memberships `χ ∈ [0, 1]^{M × K}` (row-major; each row sums to `1.0`).
    pub memberships: Vec<f64>,
    /// Linear inner-simplex transformation `A ∈ R^{K × K}` (row-major) such that `χ = X A`.
    pub transform_a: Vec<f64>,
    /// Crisp macrostate assignment `argmax_c χ[i, c]` for each microstate `i ∈ 0..M`.
    pub assignments: Vec<usize>,
    /// Row-stochastic coarse-grained macrostate transition matrix `P_c ∈ R^{K × K}` (row-major).
    pub coarse_transition: Vec<f64>,
    /// Stationary macrostate weights `π_c[c] = ∑_i π_i χ[i, c]` (length `K`).
    pub macro_weights: Vec<f64>,
    /// Number of metastable macrostates `K`.
    pub num_clusters: usize,
}

/// Discretized Perron–Frobenius / Markov State Model (MSM) over latent Ulam cells.
#[derive(Debug, Clone)]
pub struct PerronFrobeniusModel {
    /// Number of discrete Ulam microstates `M`.
    pub num_states: usize,
    /// Ambient latent vector dimension `D`.
    pub dim: usize,
    /// Ulam cell centroids, row-major `[M × D]`.
    pub centroids: Vec<f64>,
    /// Row-stochastic transition matrix `P`, row-major `[M × M]`.
    pub transition_p: Vec<f64>,
    /// Exact stationary probability vector `π` (`π^T P = π^T`, `∑ π_i = 1`), length `M`.
    pub stationary_pi: Vec<f64>,
}

impl PerronFrobeniusModel {
    /// Construct a [`PerronFrobeniusModel`] directly from centroids and a row-stochastic
    /// transition matrix `P` (`[M × M]`), computing its exact stationary distribution `π`.
    pub fn from_transition_matrix(
        centroids: Vec<f64>,
        dim: usize,
        transition_p: Vec<f64>,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("dim must be > 0".to_string());
        }
        if centroids.len() % dim != 0 || centroids.is_empty() {
            return Err("centroids length must be a positive multiple of dim".to_string());
        }
        let m = centroids.len() / dim;
        if transition_p.len() != m * m {
            return Err(format!(
                "transition_p length {} does not match M*M = {}",
                transition_p.len(),
                m * m
            ));
        }
        for i in 0..m {
            let mut row_sum = 0.0_f64;
            for j in 0..m {
                let p = transition_p[i * m + j];
                if !p.is_finite() || p < -1e-12 {
                    return Err(format!("invalid transition probability P[{i},{j}] = {p}"));
                }
                row_sum += p;
            }
            if (row_sum - 1.0).abs() > 1e-6 {
                return Err(format!("row {i} of transition_p sums to {row_sum}, expected 1.0"));
            }
        }
        let stationary_pi = compute_stationary_distribution(&transition_p, m, None);
        Ok(Self {
            num_states: m,
            dim,
            centroids,
            transition_p,
            stationary_pi,
        })
    }

    /// Fit an Ulam–Galerkin Markov State Model from flattened latent trajectories.
    ///
    /// Each slice in `trajectories` is a flattened sequence of `T_i` latent vectors of dimension
    /// `dim` (`slice.len() == T_i * dim`). Transitions are counted strictly within individual
    /// trajectories.
    pub fn fit_from_trajectories(
        trajectories: &[&[f64]],
        dim: usize,
        cfg: &UlamConfig,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("dim must be > 0".to_string());
        }
        if cfg.num_states == 0 {
            return Err("cfg.num_states must be > 0".to_string());
        }
        if !cfg.smoothing.is_finite() || cfg.smoothing < 0.0 {
            return Err("cfg.smoothing must be finite and >= 0".to_string());
        }
        if trajectories.is_empty() {
            return Err("trajectories must be non-empty".to_string());
        }

        let mut total_points = 0usize;
        let mut total_transitions = 0usize;
        let mut traj_lengths = Vec::with_capacity(trajectories.len());
        for (idx, traj) in trajectories.iter().enumerate() {
            if traj.len() % dim != 0 {
                return Err(format!(
                    "trajectory {idx} length {} is not divisible by dim {dim}",
                    traj.len()
                ));
            }
            let t = traj.len() / dim;
            total_points += t;
            if t >= 2 {
                total_transitions += t - 1;
            }
            traj_lengths.push(t);
        }
        if total_points < cfg.num_states {
            return Err(format!(
                "total trajectory points ({total_points}) < num_states ({})",
                cfg.num_states
            ));
        }
        if total_transitions == 0 {
            return Err("at least one trajectory must have >= 2 time steps".to_string());
        }

        let mut all_points = Vec::with_capacity(total_points * dim);
        for traj in trajectories {
            all_points.extend_from_slice(traj);
        }

        // Deterministic k-means++ Ulam cell clustering
        let m = cfg.num_states;
        let (centroids, assignments) =
            kmeans_plus_plus(&all_points, total_points, dim, m, cfg.kmeans_iters, cfg.seed);

        // Empirical transition counts C_{ij} and visitation counts
        let mut counts = vec![0.0_f64; m * m];
        let mut visit = vec![0.0_f64; m];
        let mut offset = 0usize;
        for &t in &traj_lengths {
            for step in 0..t {
                visit[assignments[offset + step]] += 1.0;
            }
            for step in 0..t.saturating_sub(1) {
                let s_from = assignments[offset + step];
                let s_to = assignments[offset + step + 1];
                counts[s_from * m + s_to] += 1.0;
            }
            offset += t;
        }

        // Row-stochastic transition matrix P_{ij} with optional Dirichlet smoothing
        let mut transition_p = vec![0.0_f64; m * m];
        for i in 0..m {
            let mut row_sum = 0.0_f64;
            for j in 0..m {
                let c = counts[i * m + j] + cfg.smoothing;
                transition_p[i * m + j] = c;
                row_sum += c;
            }
            if row_sum > 0.0 {
                let inv = 1.0 / row_sum;
                for j in 0..m {
                    transition_p[i * m + j] *= inv;
                }
            } else {
                // Terminal state with zero outgoing counts and zero smoothing: absorbing self-loop
                transition_p[i * m + i] = 1.0;
            }
        }

        // Initial guess from empirical visitation frequency
        let visit_sum: f64 = visit.iter().sum();
        let emp_init: Option<Vec<f64>> = if visit_sum > 0.0 {
            Some(visit.iter().map(|&v| v / visit_sum).collect())
        } else {
            None
        };

        let stationary_pi =
            compute_stationary_distribution(&transition_p, m, emp_init.as_deref());

        Ok(Self {
            num_states: m,
            dim,
            centroids,
            transition_p,
            stationary_pi,
        })
    }

    /// Return the index of the Ulam cell centroid closest to latent vector `z`.
    pub fn nearest_state(&self, z: &[f64]) -> usize {
        assert_eq!(z.len(), self.dim, "latent vector z must have length dim");
        let mut best_i = 0;
        let mut best_d = f64::INFINITY;
        for i in 0..self.num_states {
            let d = sq_dist(z, &self.centroids[i * self.dim..(i + 1) * self.dim]);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        best_i
    }

    /// Encode latent vector `z` into a soft Boltzmann probability distribution over Ulam cells:
    /// `ρ_i ∝ exp(-||z - c_i||^2 / temperature)`. Falls back to hard 1-hot assignment if
    /// `temperature <= 1e-15`.
    pub fn encode_soft(&self, z: &[f64], temperature: f64) -> Vec<f64> {
        assert_eq!(z.len(), self.dim, "latent vector z must have length dim");
        let m = self.num_states;
        let mut rho = vec![0.0_f64; m];
        if temperature <= 1e-15 {
            rho[self.nearest_state(z)] = 1.0;
            return rho;
        }
        let mut d2 = vec![0.0_f64; m];
        let mut min_d2 = f64::INFINITY;
        for i in 0..m {
            let dist = sq_dist(z, &self.centroids[i * self.dim..(i + 1) * self.dim]);
            d2[i] = dist;
            if dist < min_d2 {
                min_d2 = dist;
            }
        }
        let mut sum = 0.0_f64;
        for i in 0..m {
            let w = (-(d2[i] - min_d2) / temperature).exp();
            rho[i] = w;
            sum += w;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for x in &mut rho {
                *x *= inv;
            }
        } else {
            rho[self.nearest_state(z)] = 1.0;
        }
        rho
    }

    /// Propagate a state probability distribution `rho` forward `steps` steps via
    /// `ρ_{t+k} = ρ_t P^k`.
    pub fn push_density(&self, rho: &[f64], steps: usize) -> Vec<f64> {
        let m = self.num_states;
        assert_eq!(rho.len(), m, "rho must have length num_states");
        let mut cur = rho.to_vec();
        if steps == 0 {
            return cur;
        }

        // Use binary matrix exponentiation for large horizons on modest state spaces
        if steps > 2 * m && m <= 256 {
            let pk = matrix_power(&self.transition_p, m, steps);
            let mut out = vec![0.0_f64; m];
            for i in 0..m {
                let ci = cur[i];
                if ci == 0.0 {
                    continue;
                }
                let row = &pk[i * m..(i + 1) * m];
                for j in 0..m {
                    out[j] += ci * row[j];
                }
            }
            return out;
        }

        let mut next = vec![0.0_f64; m];
        for _ in 0..steps {
            next.fill(0.0);
            for i in 0..m {
                let ci = cur[i];
                if ci == 0.0 {
                    continue;
                }
                let row = &self.transition_p[i * m..(i + 1) * m];
                for j in 0..m {
                    next[j] += ci * row[j];
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur
    }

    /// Predict the multimodal future state density `ρ_{t+k}` and expected mean latent vector
    /// `E[z_{t+k}] = ∑_i ρ_{t+k}[i] c_i` from initial latent point `z`.
    ///
    /// Returns `(future_state_probs [M], expected_mean_latent [dim])`.
    pub fn predict_multimodal(
        &self,
        z: &[f64],
        steps: usize,
        temperature: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let rho0 = self.encode_soft(z, temperature);
        let rhok = self.push_density(&rho0, steps);
        let mut mean = vec![0.0_f64; self.dim];
        for i in 0..self.num_states {
            let p = rhok[i];
            if p == 0.0 {
                continue;
            }
            let c = &self.centroids[i * self.dim..(i + 1) * self.dim];
            for d in 0..self.dim {
                mean[d] += p * c[d];
            }
        }
        (rhok, mean)
    }

    /// Check detailed balance defect `max_{i,j} |π_i P_{ij} - π_j P_{ji}|`.
    pub fn detailed_balance_defect(&self) -> f64 {
        let m = self.num_states;
        let mut max_diff = 0.0_f64;
        for i in 0..m {
            for j in (i + 1)..m {
                let diff = (self.stationary_pi[i] * self.transition_p[i * m + j]
                    - self.stationary_pi[j] * self.transition_p[j * m + i])
                    .abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        max_diff
    }

    /// Compute the leading `num_eigs` real eigenvalues `λ_1 = 1 ≥ |λ_2| ≥ ...` and right
    /// eigenvectors of `P`.
    ///
    /// Uses the symmetric similarity transform `S = D_π^{1/2} P D_π^{-1/2}` with Cyclic Jacobi
    /// when detailed balance holds to `< 1e-10` (and `min π_i > 1e-14`), and exact Hessenberg
    /// + Francis implicit double-shift Real Schur decomposition for general non-reversible `P`.
    pub fn leading_eigenpairs(&self, num_eigs: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
        let m = self.num_states;
        let k = num_eigs.min(m);
        if k == 0 {
            return (Vec::new(), Vec::new());
        }

        let min_pi = self
            .stationary_pi
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let reversible = self.detailed_balance_defect() < 1e-10 && min_pi > 1e-14;

        if reversible {
            // Exact symmetric similarity transform: S_{ij} = sqrt(pi_i / pi_j) P_{ij}
            let sqrt_pi: Vec<f64> = self.stationary_pi.iter().map(|&p| p.sqrt()).collect();
            let mut s = vec![0.0_f64; m * m];
            for i in 0..m {
                for j in 0..m {
                    s[i * m + j] = (sqrt_pi[i] / sqrt_pi[j]) * self.transition_p[i * m + j];
                }
            }
            for i in 0..m {
                for j in (i + 1)..m {
                    let avg = 0.5 * (s[i * m + j] + s[j * m + i]);
                    s[i * m + j] = avg;
                    s[j * m + i] = avg;
                }
            }
            let (evals, u_vecs) = jacobi_symmetric_eigen(&s, m);
            let mut order: Vec<usize> = (0..m).collect();
            // Sort by descending |lambda|, breaking ties by descending lambda (so +1 precedes -1)
            order.sort_by(|&a, &b| {
                evals[b]
                    .abs()
                    .total_cmp(&evals[a].abs())
                    .then_with(|| evals[b].total_cmp(&evals[a]))
            });

            let mut out_vals = Vec::with_capacity(k);
            let mut out_vecs = Vec::with_capacity(k);
            for &idx in order.iter().take(k) {
                out_vals.push(evals[idx]);
                let mut v: Vec<f64> = (0..m).map(|i| u_vecs[idx][i] / sqrt_pi[i]).collect();
                normalize_canonical(&mut v);
                out_vecs.push(v);
            }
            return (out_vals, out_vecs);
        }

        // General non-reversible case: exact Real Schur decomposition P = Q T Q^T
        let (t, q) = real_schur(&self.transition_p, m);
        let blocks = extract_schur_blocks(&t, m);

        // Extract real eigenpairs sorted by descending |lambda| (ties broken by descending lambda)
        let mut real_blocks: Vec<&SchurBlock> = blocks.iter().filter(|b| b.size == 1).collect();
        real_blocks.sort_by(|a, b| {
            b.re.abs()
                .total_cmp(&a.re.abs())
                .then_with(|| b.re.total_cmp(&a.re))
        });

        let mut out_vals = Vec::with_capacity(k);
        let mut out_vecs = Vec::with_capacity(k);
        for blk in real_blocks.iter().take(k) {
            out_vals.push(blk.re);
            out_vecs.push(schur_real_eigenvector(&t, &q, m, blk.idx));
        }
        (out_vals, out_vecs)
    }

    /// Compute the exact spectral gap `1 - |λ_2|` across all (real and complex) eigenvalues of `P`.
    pub fn spectral_gap(&self) -> f64 {
        let m = self.num_states;
        if m <= 1 {
            return 1.0;
        }
        let mods = self.all_eigenvalue_moduli();
        if mods.len() < 2 {
            return 1.0;
        }
        (1.0 - mods[1]).clamp(0.0, 1.0)
    }

    /// Compute the implied mixing timescale `τ_mix = -1 / ln(|λ_2|)`.
    ///
    /// Returns `f64::INFINITY` if `|λ_2| >= 1.0` (reducible or periodic chain), and `0.0` if
    /// `|λ_2| <= 0.0` (instant one-step mixing).
    pub fn mixing_timescale(&self) -> f64 {
        let m = self.num_states;
        if m <= 1 {
            return 0.0;
        }
        let mods = self.all_eigenvalue_moduli();
        if mods.len() < 2 {
            return 0.0;
        }
        timescale_from_modulus(mods[1])
    }

    /// Compute implied relaxation timescales `τ_k = -1 / ln(|λ_k|)` for `k = 2..=num_eigs`.
    pub fn implied_timescales(&self, num_eigs: usize) -> Vec<f64> {
        let (vals, _) = self.leading_eigenpairs(num_eigs);
        vals.iter()
            .skip(1)
            .map(|&lam| timescale_from_modulus(lam.abs()))
            .collect()
    }

    /// Return all eigenvalue moduli `|λ_1| ≥ |λ_2| ≥ ... ≥ |λ_M|` (accounting for complex pairs).
    fn all_eigenvalue_moduli(&self) -> Vec<f64> {
        let m = self.num_states;
        let min_pi = self
            .stationary_pi
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if self.detailed_balance_defect() < 1e-10 && min_pi > 1e-14 {
            let (vals, _) = self.leading_eigenpairs(m);
            return vals.into_iter().map(|v| v.abs()).collect();
        }
        let (t, _) = real_schur(&self.transition_p, m);
        let blocks = extract_schur_blocks(&t, m);
        let mut mods = Vec::with_capacity(m);
        for b in blocks {
            let r = b.modulus();
            for _ in 0..b.size {
                mods.push(r);
            }
        }
        mods.sort_by(|a, b| b.total_cmp(a));
        mods
    }

    /// Perform PCCA+ (Perron Cluster Cluster Analysis, Deuflhard–Weber 2005 / Röblitz–Weber 2013)
    /// to decompose the `M` microstates into `num_clusters` metastable macrostates.
    ///
    /// Finds the optimal inner-simplex transform `A ∈ R^{K × K}` mapping the `π`-orthonormal
    /// dominant metastable invariant subspace `X ∈ R^{M × K}` to fuzzy memberships
    /// `χ = X A ∈ [0, 1]^{M × K}` with `∑_c χ_{ic} = 1`, maximizing the Röblitz–Weber crispness
    /// functional `I(A) = ∑_c <χ_c, χ_c>_π / <χ_c, 1>_π`.
    pub fn pcca_plus(&self, num_clusters: usize) -> Result<PccaResult, String> {
        let m = self.num_states;
        let k = num_clusters;
        if k == 0 || k > m {
            return Err(format!(
                "num_clusters ({k}) must satisfy 1 <= num_clusters <= num_states ({m})"
            ));
        }

        // Trivial K = 1 case
        if k == 1 {
            return Ok(PccaResult {
                memberships: vec![1.0; m],
                transform_a: vec![1.0],
                assignments: vec![0; m],
                coarse_transition: vec![1.0],
                macro_weights: vec![1.0],
                num_clusters: 1,
            });
        }

        // 1. Extract the K-dimensional dominant invariant subspace closest to +1 (largest Re(lambda))
        let basis_cols = self.dominant_metastable_subspace(k)?;

        // 2. Orthonormalize columns under pi-weighted inner product with X[:, 0] = 1
        let pi_eff = effective_weights(&self.stationary_pi);
        let x = pi_orthonormalize_with_constant(&basis_cols, &pi_eff, m, k)?;

        // 3. Inner Simplex Algorithm (ISA) to identify initial simplex corners
        let a_isa = inner_simplex_init(&x, m, k)?;

        // 4. Project to feasible simplex (chi >= 0, row sums == 1) and maximize crispness I(A)
        let a_opt = optimize_pcca_transform(&x, &a_isa, m, k);

        // 5. Compute fuzzy memberships chi = X * A
        let mut memberships = matmul(&x, &a_opt, m, k, k);
        // Clamp tiny floating-point rounding drift and renormalize rows cleanly
        for i in 0..m {
            let mut sum = 0.0_f64;
            for c in 0..k {
                let v = memberships[i * k + c].max(0.0);
                memberships[i * k + c] = v;
                sum += v;
            }
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for c in 0..k {
                    memberships[i * k + c] *= inv;
                }
            }
        }

        // 6. Crisp macrostate assignments
        let mut assignments = Vec::with_capacity(m);
        for i in 0..m {
            let mut best_c = 0;
            let mut best_v = -1.0_f64;
            for c in 0..k {
                let v = memberships[i * k + c];
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            assignments.push(best_c);
        }

        // 7. Coarse-grained fuzzy macrostate transition matrix & macrostate stationary weights
        //    pi_c[a] = sum_i pi[i] * chi[i, a]
        //    P_c[a, b] = (sum_{i, j} pi[i] * chi[i, a] * P[i, j] * chi[j, b]) / pi_c[a]
        let mut macro_weights = vec![0.0_f64; k];
        for i in 0..m {
            let pi_i = self.stationary_pi[i];
            for a in 0..k {
                macro_weights[a] += pi_i * memberships[i * k + a];
            }
        }

        // Compute P_chi = P * chi ([M × K])
        let p_chi = matmul(&self.transition_p, &memberships, m, m, k);
        let mut coarse_transition = vec![0.0_f64; k * k];
        for a in 0..k {
            if macro_weights[a] > 1e-15 {
                let inv_wa = 1.0 / macro_weights[a];
                for b in 0..k {
                    let mut flux = 0.0_f64;
                    for i in 0..m {
                        flux += self.stationary_pi[i]
                            * memberships[i * k + a]
                            * p_chi[i * k + b];
                    }
                    coarse_transition[a * k + b] = (flux * inv_wa).max(0.0);
                }
                // Normalize row to exact 1.0
                let row_sum: f64 = coarse_transition[a * k..(a + 1) * k].iter().sum();
                if row_sum > 0.0 {
                    for b in 0..k {
                        coarse_transition[a * k + b] /= row_sum;
                    }
                } else {
                    coarse_transition[a * k + a] = 1.0;
                }
            } else {
                coarse_transition[a * k + a] = 1.0;
            }
        }

        Ok(PccaResult {
            memberships,
            transform_a: a_opt,
            assignments,
            coarse_transition,
            macro_weights,
            num_clusters: k,
        })
    }

    /// Extract `k` basis vectors spanning the dominant metastable invariant subspace
    /// (eigenvalues with largest real part, closest to `+1`).
    fn dominant_metastable_subspace(&self, k: usize) -> Result<Vec<Vec<f64>>, String> {
        let m = self.num_states;
        let min_pi = self
            .stationary_pi
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let reversible = self.detailed_balance_defect() < 1e-10 && min_pi > 1e-14;

        if reversible {
            let sqrt_pi: Vec<f64> = self.stationary_pi.iter().map(|&p| p.sqrt()).collect();
            let mut s = vec![0.0_f64; m * m];
            for i in 0..m {
                for j in 0..m {
                    s[i * m + j] = (sqrt_pi[i] / sqrt_pi[j]) * self.transition_p[i * m + j];
                }
            }
            for i in 0..m {
                for j in (i + 1)..m {
                    let avg = 0.5 * (s[i * m + j] + s[j * m + i]);
                    s[i * m + j] = avg;
                    s[j * m + i] = avg;
                }
            }
            let (evals, u_vecs) = jacobi_symmetric_eigen(&s, m);
            let mut order: Vec<usize> = (0..m).collect();
            // Largest real eigenvalue (closest to +1) first
            order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
            let mut cols = Vec::with_capacity(k);
            for &idx in order.iter().take(k) {
                let mut v: Vec<f64> = (0..m).map(|i| u_vecs[idx][i] / sqrt_pi[i]).collect();
                normalize_canonical(&mut v);
                cols.push(v);
            }
            return Ok(cols);
        }

        // General non-reversible matrix: use Real Schur blocks ordered by descending Re(lambda)
        let (t, q) = real_schur(&self.transition_p, m);
        let mut blocks = extract_schur_blocks(&t, m);
        blocks.sort_by(|a, b| b.re.total_cmp(&a.re));

        let mut cols = Vec::with_capacity(k);
        for blk in blocks {
            if cols.len() >= k {
                break;
            }
            if blk.size == 1 {
                cols.push(schur_real_eigenvector(&t, &q, m, blk.idx));
            } else {
                let (vr, vi) = schur_complex_eigenvector_pair(&t, &q, m, blk.idx, blk.re, blk.im);
                cols.push(vr);
                if cols.len() < k {
                    cols.push(vi);
                }
            }
        }
        if cols.len() < k {
            return Err("failed to extract k basis vectors for metastable subspace".to_string());
        }
        Ok(cols)
    }

    /// Compute exact forward committor probabilities `q ∈ [0, 1]^M` from Transition Path Theory.
    ///
    /// Solves the exact discrete boundary-value problem:
    /// - `q_i = 0` for `i ∈ set_a` (reactant / source basin `A`),
    /// - `q_i = 1` for `i ∈ set_b` (product / target basin `B`),
    /// - `(I - P_{II}) q_I = P_{IB} 1_B` for intermediate states `I = {0..M} \ (A ∪ B)`.
    ///
    /// `q_i` is the exact probability that a trajectory starting in state `i` hits target basin `B`
    /// before hitting basin `A`.
    pub fn committor_probabilities(
        &self,
        set_a: &[usize],
        set_b: &[usize],
    ) -> Result<Vec<f64>, String> {
        let m = self.num_states;
        if set_a.is_empty() || set_b.is_empty() {
            return Err("set_a and set_b must both be non-empty".to_string());
        }

        let mut tag = vec![0u8; m]; // 0 = intermediate, 1 = A, 2 = B
        for &a in set_a {
            if a >= m {
                return Err(format!("state index {a} in set_a out of bounds (M={m})"));
            }
            tag[a] = 1;
        }
        for &b in set_b {
            if b >= m {
                return Err(format!("state index {b} in set_b out of bounds (M={m})"));
            }
            if tag[b] == 1 {
                return Err(format!("state {b} appears in both set_a and set_b"));
            }
            tag[b] = 2;
        }

        let mut q = vec![0.0_f64; m];
        let mut inter = Vec::new();
        for i in 0..m {
            match tag[i] {
                1 => q[i] = 0.0,
                2 => q[i] = 1.0,
                _ => inter.push(i),
            }
        }

        let ni = inter.len();
        if ni == 0 {
            return Ok(q);
        }

        // Build (I - P_{II}) and rhs = P_{IB} 1_B
        let mut lhs = vec![0.0_f64; ni * ni];
        let mut rhs = vec![0.0_f64; ni];
        for (ri, &si) in inter.iter().enumerate() {
            for (cj, &sj) in inter.iter().enumerate() {
                let val = -self.transition_p[si * m + sj];
                lhs[ri * ni + cj] = if ri == cj { 1.0 + val } else { val };
            }
            let mut b_sum = 0.0_f64;
            for j in 0..m {
                if tag[j] == 2 {
                    b_sum += self.transition_p[si * m + j];
                }
            }
            rhs[ri] = b_sum;
        }

        let q_inter = lu_solve(&lhs, &rhs, ni)?;
        for (ri, &si) in inter.iter().enumerate() {
            q[si] = q_inter[ri].clamp(0.0, 1.0);
        }
        Ok(q)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers: k-means++, stationary distribution, matrix power, PCCA+
// ---------------------------------------------------------------------------

fn timescale_from_modulus(r: f64) -> f64 {
    if r >= 1.0 - 1e-15 {
        f64::INFINITY
    } else if r <= 0.0 {
        0.0
    } else {
        -1.0 / r.ln()
    }
}

/// Deterministic k-means++ initialization + Lloyd iterations.
fn kmeans_plus_plus(
    points: &[f64],
    n: usize,
    dim: usize,
    k: usize,
    max_iters: usize,
    seed: u64,
) -> (Vec<f64>, Vec<usize>) {
    let mut rng = SplitMix64::new(seed);
    let mut centroids = vec![0.0_f64; k * dim];

    // Pick first centroid uniformly at random
    let first = rng.next_usize(n);
    centroids[0..dim].copy_from_slice(&points[first * dim..(first + 1) * dim]);

    let mut min_d2 = vec![f64::INFINITY; n];
    for c in 1..k {
        let prev = &centroids[(c - 1) * dim..c * dim];
        let mut total_d2 = 0.0_f64;
        for i in 0..n {
            let d = sq_dist(&points[i * dim..(i + 1) * dim], prev);
            if d < min_d2[i] {
                min_d2[i] = d;
            }
            total_d2 += min_d2[i];
        }
        let chosen = if total_d2 > 0.0 {
            let thresh = rng.next_f64() * total_d2;
            let mut acc = 0.0_f64;
            let mut idx = n - 1;
            for (i, &d) in min_d2.iter().enumerate() {
                acc += d;
                if acc >= thresh {
                    idx = i;
                    break;
                }
            }
            idx
        } else {
            rng.next_usize(n)
        };
        centroids[c * dim..(c + 1) * dim]
            .copy_from_slice(&points[chosen * dim..(chosen + 1) * dim]);
    }

    let mut assignments = vec![0usize; n];
    let mut point_d2 = vec![0.0_f64; n];

    // Initial assignment
    for i in 0..n {
        let p = &points[i * dim..(i + 1) * dim];
        let mut best_c = 0;
        let mut best_d = f64::INFINITY;
        for c in 0..k {
            let d = sq_dist(p, &centroids[c * dim..(c + 1) * dim]);
            if d < best_d {
                best_d = d;
                best_c = c;
            }
        }
        assignments[i] = best_c;
        point_d2[i] = best_d;
    }

    let mut sums = vec![0.0_f64; k * dim];
    let mut counts = vec![0usize; k];

    for _ in 0..max_iters {
        sums.fill(0.0);
        counts.fill(0);
        for i in 0..n {
            let c = assignments[i];
            counts[c] += 1;
            let p = &points[i * dim..(i + 1) * dim];
            let s = &mut sums[c * dim..(c + 1) * dim];
            for d in 0..dim {
                s[d] += p[d];
            }
        }

        // Update centroids; deterministically re-seed any empty cluster to farthest point
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                for d in 0..dim {
                    centroids[c * dim + d] = sums[c * dim + d] * inv;
                }
            } else {
                let mut far_i = 0;
                let mut far_d = -1.0_f64;
                for i in 0..n {
                    if point_d2[i] > far_d {
                        far_d = point_d2[i];
                        far_i = i;
                    }
                }
                centroids[c * dim..(c + 1) * dim]
                    .copy_from_slice(&points[far_i * dim..(far_i + 1) * dim]);
                point_d2[far_i] = 0.0;
            }
        }

        let mut changed = false;
        for i in 0..n {
            let p = &points[i * dim..(i + 1) * dim];
            let mut best_c = 0;
            let mut best_d = f64::INFINITY;
            for c in 0..k {
                let d = sq_dist(p, &centroids[c * dim..(c + 1) * dim]);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            if best_c != assignments[i] {
                assignments[i] = best_c;
                changed = true;
            }
            point_d2[i] = best_d;
        }
        if !changed {
            break;
        }
    }

    (centroids, assignments)
}

/// Compute exact stationary distribution `π` satisfying `π^T P = π^T`, `π_i >= 0`, `∑ π_i = 1`.
fn compute_stationary_distribution(p: &[f64], m: usize, init: Option<&[f64]>) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }

    // Step 1: Lazy power iteration on P_lazy = 0.5 * (I + P), eliminating periodicity
    let mut pi: Vec<f64> = match init {
        Some(v) if v.len() == m && v.iter().sum::<f64>() > 0.0 => {
            let s: f64 = v.iter().sum();
            v.iter().map(|&x| x.max(0.0) / s).collect()
        }
        _ => vec![1.0 / (m as f64); m],
    };

    let mut next = vec![0.0_f64; m];
    let mut residual = stationary_residual(p, &pi, m);

    for _ in 0..2500 {
        if residual < 1e-13 {
            break;
        }
        next.fill(0.0);
        for i in 0..m {
            let pi_i = pi[i];
            if pi_i == 0.0 {
                continue;
            }
            let row = &p[i * m..(i + 1) * m];
            for j in 0..m {
                next[j] += pi_i * row[j];
            }
        }
        // Lazy blend 0.5 * (pi + pi P)
        let mut sum = 0.0_f64;
        for j in 0..m {
            let v = (0.5 * (pi[j] + next[j])).max(0.0);
            pi[j] = v;
            sum += v;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for x in &mut pi {
                *x *= inv;
            }
        }
        residual = stationary_residual(p, &pi, m);
    }

    // Step 2: If strongly metastable (slow power convergence), polish with direct LU solve
    // of (P^T - I) pi = 0 with one row replaced by sum(pi) = 1.
    if residual > 1e-12 && m <= 512 {
        let mut pivot_row = 0;
        let mut max_pi = -1.0_f64;
        for (i, &v) in pi.iter().enumerate() {
            if v > max_pi {
                max_pi = v;
                pivot_row = i;
            }
        }

        let mut sys = vec![0.0_f64; m * m];
        for r in 0..m {
            if r == pivot_row {
                for c in 0..m {
                    sys[r * m + c] = 1.0;
                }
            } else {
                for c in 0..m {
                    // (P^T - I)[r, c] = P[c, r] - delta_{r, c}
                    sys[r * m + c] = p[c * m + r] - if r == c { 1.0 } else { 0.0 };
                }
            }
        }
        let mut rhs = vec![0.0_f64; m];
        rhs[pivot_row] = 1.0;

        if let Ok(mut cand) = lu_solve(&sys, &rhs, m) {
            let min_val = cand.iter().copied().fold(f64::INFINITY, f64::min);
            if cand.iter().all(|v| v.is_finite()) && min_val >= -1e-9 {
                let mut sum = 0.0_f64;
                for x in &mut cand {
                    *x = x.max(0.0);
                    sum += *x;
                }
                if sum > 0.0 {
                    for x in &mut cand {
                        *x /= sum;
                    }
                    let cand_res = stationary_residual(p, &cand, m);
                    if cand_res < residual {
                        pi = cand;
                    }
                }
            }
        }
    }

    pi
}

fn stationary_residual(p: &[f64], pi: &[f64], m: usize) -> f64 {
    let mut res = 0.0_f64;
    for j in 0..m {
        let mut acc = 0.0_f64;
        for i in 0..m {
            acc += pi[i] * p[i * m + j];
        }
        res += (acc - pi[j]).abs();
    }
    res
}

fn matrix_power(p: &[f64], m: usize, mut exp: usize) -> Vec<f64> {
    let mut res = vec![0.0_f64; m * m];
    for i in 0..m {
        res[i * m + i] = 1.0;
    }
    let mut base = p.to_vec();
    while exp > 0 {
        if exp & 1 == 1 {
            res = matmul(&res, &base, m, m, m);
        }
        exp >>= 1;
        if exp > 0 {
            base = matmul(&base, &base, m, m, m);
        }
    }
    res
}

/// Positive normalized weights for `π`-inner product (falls back cleanly if any `π_i == 0`).
fn effective_weights(pi: &[f64]) -> Vec<f64> {
    let m = pi.len();
    let eps = 1e-12 / (m as f64);
    let mut w: Vec<f64> = pi.iter().map(|&v| v.max(eps)).collect();
    let s: f64 = w.iter().sum();
    for x in &mut w {
        *x /= s;
    }
    w
}

/// Build `X ∈ R^{M × K}` (row-major) with `X[:, 0] = 1` and `X^T D_w X = I_K`.
fn pi_orthonormalize_with_constant(
    basis_cols: &[Vec<f64>],
    w: &[f64],
    m: usize,
    k: usize,
) -> Result<Vec<f64>, String> {
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    cols.push(vec![1.0_f64; m]);

    for candidate in basis_cols {
        if cols.len() == k {
            break;
        }
        let mut v = candidate.clone();
        // Modified Gram-Schmidt twice (re-orthogonalization) under w-inner product
        for _ in 0..2 {
            for prev in &cols {
                let mut dot = 0.0_f64;
                for i in 0..m {
                    dot += w[i] * prev[i] * v[i];
                }
                for i in 0..m {
                    v[i] -= dot * prev[i];
                }
            }
        }
        let norm_sq: f64 = (0..m).map(|i| w[i] * v[i] * v[i]).sum();
        if norm_sq > 1e-20 {
            let inv = 1.0 / norm_sq.sqrt();
            for x in &mut v {
                *x *= inv;
            }
            cols.push(v);
        }
    }

    // If any candidate was linearly dependent on constant 1 (e.g. basis_cols[0] was 1 itself),
    // continue scanning remaining basis_cols or fall back to canonical vectors if needed.
    if cols.len() < k {
        for j in 0..m {
            if cols.len() == k {
                break;
            }
            let mut v = vec![0.0_f64; m];
            v[j] = 1.0;
            for _ in 0..2 {
                for prev in &cols {
                    let dot: f64 = (0..m).map(|i| w[i] * prev[i] * v[i]).sum();
                    for i in 0..m {
                        v[i] -= dot * prev[i];
                    }
                }
            }
            let norm_sq: f64 = (0..m).map(|i| w[i] * v[i] * v[i]).sum();
            if norm_sq > 1e-16 {
                let inv = 1.0 / norm_sq.sqrt();
                for x in &mut v {
                    *x *= inv;
                }
                cols.push(v);
            }
        }
    }
    if cols.len() < k {
        return Err("insufficient linearly independent subspace vectors for PCCA+".to_string());
    }

    let mut x = vec![0.0_f64; m * k];
    for i in 0..m {
        for c in 0..k {
            x[i * k + c] = cols[c][i];
        }
    }
    Ok(x)
}

/// Inner Simplex Algorithm (Deuflhard & Weber 2005): find `K` extreme rows of `X` spanning the
/// largest-volume simplex, and invert the vertex matrix `S` to obtain `A_init = S^{-1}`.
fn inner_simplex_init(x: &[f64], m: usize, k: usize) -> Result<Vec<f64>, String> {
    let mut chosen = Vec::with_capacity(k);

    // First vertex: row with maximum Euclidean norm
    let mut p0 = 0;
    let mut max_n2 = -1.0_f64;
    for i in 0..m {
        let mut n2 = 0.0_f64;
        for c in 0..k {
            let v = x[i * k + c];
            n2 += v * v;
        }
        if n2 > max_n2 {
            max_n2 = n2;
            p0 = i;
        }
    }
    chosen.push(p0);

    // Shifted residual rows y[i] = x[i] - x[p0]
    let mut y = vec![0.0_f64; m * k];
    for i in 0..m {
        for c in 0..k {
            y[i * k + c] = x[i * k + c] - x[p0 * k + c];
        }
    }

    for _ in 1..k {
        let mut best_i = 0;
        let mut best_n2 = -1.0_f64;
        for i in 0..m {
            if chosen.contains(&i) {
                continue;
            }
            let mut n2 = 0.0_f64;
            for c in 0..k {
                let v = y[i * k + c];
                n2 += v * v;
            }
            if n2 > best_n2 {
                best_n2 = n2;
                best_i = i;
            }
        }
        chosen.push(best_i);

        let norm = best_n2.sqrt();
        if norm > 1e-14 {
            let mut u = vec![0.0_f64; k];
            for c in 0..k {
                u[c] = y[best_i * k + c] / norm;
            }
            for i in 0..m {
                let mut dot = 0.0_f64;
                for c in 0..k {
                    dot += y[i * k + c] * u[c];
                }
                for c in 0..k {
                    y[i * k + c] -= dot * u[c];
                }
            }
        }
    }

    // Build K × K simplex vertex matrix S from the chosen rows of X
    let mut s = vec![0.0_f64; k * k];
    for (r, &idx) in chosen.iter().enumerate() {
        for c in 0..k {
            s[r * k + c] = x[idx * k + c];
        }
    }
    invert_matrix(&s, k)
}

/// Complete the free `(K-1) × (K-1)` lower-right block `alpha` of `A` into a strictly feasible
/// PCCA+ transform `A` (`χ = X A >= 0`, `∑_c χ_{ic} = 1` for all `i`) following Röblitz–Weber
/// (2013) `fillA`.
fn fill_pcca_a(x: &[f64], alpha: &[f64], m: usize, k: usize) -> Option<Vec<f64>> {
    let km1 = k - 1;
    let mut a = vec![0.0_f64; k * k];

    // Copy free block A[1..k, 1..k] and enforce row sums = 0 for r >= 1
    for r in 1..k {
        let mut row_sum = 0.0_f64;
        for c in 1..k {
            let val = alpha[(r - 1) * km1 + (c - 1)];
            a[r * k + c] = val;
            row_sum += val;
        }
        a[r * k] = -row_sum;
    }

    // Compute exact minimal non-negative shifts A[0, c] = -min_i sum_{r=1..k} X[i, r] A[r, c]
    let mut sum_a0 = 0.0_f64;
    for c in 0..k {
        let mut min_val = f64::INFINITY;
        for i in 0..m {
            let mut dot = 0.0_f64;
            for r in 1..k {
                dot += x[i * k + r] * a[r * k + c];
            }
            if dot < min_val {
                min_val = dot;
            }
        }
        let shift = -min_val;
        if !shift.is_finite() || shift <= 1e-15 {
            return None;
        }
        a[c] = shift;
        sum_a0 += shift;
    }

    if !sum_a0.is_finite() || sum_a0 <= 1e-15 {
        return None;
    }

    // Rescale entire A so sum_c A[0, c] = 1 (preserving chi >= 0 and enforcing row sums = 1)
    let inv = 1.0 / sum_a0;
    for v in &mut a {
        *v *= inv;
    }
    Some(a)
}

/// Röblitz–Weber (2013) crispness objective `I(A) = ∑_{c=0}^{K-1} (∑_{r=0}^{K-1} A[r,c]^2) / A[0,c]`.
///
/// Since `X^T D_π X = I` and `X[:, 0] = 1`, `I(A) = ∑_c <χ_c, χ_c>_π / <χ_c, 1>_π ∈ [1, K]`,
/// attaining its maximum `K` iff `χ` is an exact crisp 0/1 indicator partition.
fn pcca_crispness(a: &[f64], k: usize) -> f64 {
    let mut score = 0.0_f64;
    for c in 0..k {
        let a0c = a[c];
        if a0c <= 1e-14 {
            return f64::NEG_INFINITY;
        }
        let mut col_sq = 0.0_f64;
        for r in 0..k {
            let v = a[r * k + c];
            col_sq += v * v;
        }
        score += col_sq / a0c;
    }
    score
}

/// Optimize the free `(K-1)^2` parameters of `A` via Nelder–Mead simplex maximization of crispness.
fn optimize_pcca_transform(x: &[f64], a_init: &[f64], m: usize, k: usize) -> Vec<f64> {
    let km1 = k - 1;
    let dim = km1 * km1;
    let mut alpha0 = vec![0.0_f64; dim];
    for r in 1..k {
        for c in 1..k {
            alpha0[(r - 1) * km1 + (c - 1)] = a_init[r * k + c];
        }
    }

    let eval_obj = |alpha: &[f64]| -> f64 {
        match fill_pcca_a(x, alpha, m, k) {
            Some(a) => -pcca_crispness(&a, k), // minimize negative crispness
            None => 1e12,
        }
    };

    // Build initial Nelder-Mead simplex around alpha0
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(dim + 1);
    let f0 = eval_obj(&alpha0);
    simplex.push((alpha0.clone(), f0));
    for d in 0..dim {
        let mut pt = alpha0.clone();
        let step = if pt[d].abs() > 1e-3 {
            0.05 * pt[d]
        } else {
            0.05
        };
        pt[d] += step;
        let fv = eval_obj(&pt);
        simplex.push((pt, fv));
    }

    let max_evals = (400 * dim).min(4000);
    let mut centroid = vec![0.0_f64; dim];
    let mut trial = vec![0.0_f64; dim];

    for _ in 0..max_evals {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        if (simplex[dim].1 - simplex[0].1).abs() < 1e-11 {
            break;
        }

        // Centroid of best `dim` points
        centroid.fill(0.0);
        for (pt, _) in simplex.iter().take(dim) {
            for d in 0..dim {
                centroid[d] += pt[d];
            }
        }
        let inv_d = 1.0 / (dim as f64);
        for v in &mut centroid {
            *v *= inv_d;
        }

        // Reflection
        for d in 0..dim {
            trial[d] = centroid[d] + (centroid[d] - simplex[dim].0[d]);
        }
        let fr = eval_obj(&trial);

        if fr < simplex[0].1 {
            // Expansion
            let mut exp_pt = vec![0.0_f64; dim];
            for d in 0..dim {
                exp_pt[d] = centroid[d] + 2.0 * (trial[d] - centroid[d]);
            }
            let fe = eval_obj(&exp_pt);
            if fe < fr {
                simplex[dim] = (exp_pt, fe);
            } else {
                simplex[dim] = (trial.clone(), fr);
            }
        } else if fr < simplex[dim - 1].1 {
            simplex[dim] = (trial.clone(), fr);
        } else {
            // Contraction
            let mut con_pt = vec![0.0_f64; dim];
            if fr < simplex[dim].1 {
                for d in 0..dim {
                    con_pt[d] = centroid[d] + 0.5 * (trial[d] - centroid[d]);
                }
            } else {
                for d in 0..dim {
                    con_pt[d] = centroid[d] + 0.5 * (simplex[dim].0[d] - centroid[d]);
                }
            }
            let fc = eval_obj(&con_pt);
            if fc < simplex[dim].1.min(fr) {
                simplex[dim] = (con_pt, fc);
            } else {
                // Shrink toward best vertex
                let best = simplex[0].0.clone();
                for s in simplex.iter_mut().skip(1) {
                    for d in 0..dim {
                        s.0[d] = best[d] + 0.5 * (s.0[d] - best[d]);
                    }
                    s.1 = eval_obj(&s.0);
                }
            }
        }
    }

    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    fill_pcca_a(x, &simplex[0].0, m, k)
        .or_else(|| fill_pcca_a(x, &alpha0, m, k))
        .unwrap_or_else(|| a_init.to_vec())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Box-Muller standard normal sample using SplitMix64.
    fn next_normal(rng: &mut SplitMix64) -> f64 {
        let u1 = rng.next_f64().max(1e-15);
        let u2 = rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn test_row_stochasticity_and_exact_stationary_invariance() {
        // Generate a 2D random walk inside a bounded harmonic well
        let mut rng = SplitMix64::new(12345);
        let dim = 2;
        let mut traj1 = Vec::with_capacity(400 * dim);
        let mut traj2 = Vec::with_capacity(400 * dim);
        for traj in [&mut traj1, &mut traj2] {
            let mut x = [0.0_f64, 0.0_f64];
            for _ in 0..400 {
                traj.push(x[0]);
                traj.push(x[1]);
                x[0] = 0.85 * x[0] + 0.35 * next_normal(&mut rng);
                x[1] = 0.85 * x[1] + 0.35 * next_normal(&mut rng);
            }
        }

        let cfg = UlamConfig {
            num_states: 12,
            kmeans_iters: 50,
            smoothing: 1e-4,
            seed: 7,
        };
        let model =
            PerronFrobeniusModel::fit_from_trajectories(&[&traj1, &traj2], dim, &cfg).unwrap();
        let m = model.num_states;

        // Check exact row-stochasticity
        for i in 0..m {
            let row_sum: f64 = model.transition_p[i * m..(i + 1) * m].iter().sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-12,
                "row {i} sum = {row_sum}"
            );
            for j in 0..m {
                assert!(model.transition_p[i * m + j] >= 0.0);
            }
        }

        // Check stationary invariance pi^T P = pi^T and sum(pi) = 1
        let pi_sum: f64 = model.stationary_pi.iter().sum();
        assert!((pi_sum - 1.0).abs() < 1e-12, "sum(pi) = {pi_sum}");
        let pi_next = model.push_density(&model.stationary_pi, 1);
        let max_err = model
            .stationary_pi
            .iter()
            .zip(pi_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-12,
            "stationary invariance error ||pi^T P - pi^T||_inf = {max_err:.3e}"
        );

        // Leading eigenvalue must be 1.0
        let (evals, evecs) = model.leading_eigenpairs(4);
        assert!((evals[0] - 1.0).abs() < 1e-10, "lambda_1 = {}", evals[0]);
        // Right eigenvector for lambda_1 must be constant
        let v0 = &evecs[0];
        let v_spread = v0.iter().map(|&x| (x - v0[0]).abs()).fold(0.0_f64, f64::max);
        assert!(
            v_spread < 1e-9,
            "first right eigenvector should be constant, spread = {v_spread:.3e}"
        );
    }

    #[test]
    fn test_three_well_metastable_spectrum_and_pcca_plus() {
        // 3 well centers on an equilateral triangle (well separation >> intra-well std)
        let well_centers = [
            [0.0_f64, 4.0_f64],
            [-3.4641016151377544_f64, -2.0_f64],
            [3.4641016151377544_f64, -2.0_f64],
        ];

        let mut rng = SplitMix64::new(987654);
        let dim = 2;
        let num_trajs = 6;
        let steps_per_traj = 600;
        let mut trajs = Vec::with_capacity(num_trajs);

        for tr in 0..num_trajs {
            let mut well = tr % 3;
            let mut x = well_centers[well];
            let mut buf = Vec::with_capacity(steps_per_traj * dim);
            for _ in 0..steps_per_traj {
                buf.push(x[0]);
                buf.push(x[1]);
                // Rare stochastic transition between wells (p_hop = 0.015)
                if rng.next_f64() < 0.015 {
                    let delta = if rng.next_f64() < 0.5 { 1 } else { 2 };
                    well = (well + delta) % 3;
                    x = [
                        well_centers[well][0] + 0.3 * next_normal(&mut rng),
                        well_centers[well][1] + 0.3 * next_normal(&mut rng),
                    ];
                } else {
                    // Ornstein-Uhlenbeck fluctuation inside current well
                    x[0] = well_centers[well][0]
                        + 0.65 * (x[0] - well_centers[well][0])
                        + 0.35 * next_normal(&mut rng);
                    x[1] = well_centers[well][1]
                        + 0.65 * (x[1] - well_centers[well][1])
                        + 0.35 * next_normal(&mut rng);
                }
            }
            trajs.push(buf);
        }

        let refs: Vec<&[f64]> = trajs.iter().map(|t| t.as_slice()).collect();
        let cfg = UlamConfig {
            num_states: 18,
            kmeans_iters: 60,
            smoothing: 1e-5,
            seed: 42,
        };
        let model = PerronFrobeniusModel::fit_from_trajectories(&refs, dim, &cfg).unwrap();

        // Check spectral gap: 3 eigenvalues near 1, clear gap to 4th eigenvalue
        let (evals, _) = model.leading_eigenpairs(6);
        assert!((evals[0] - 1.0).abs() < 1e-10, "lambda_1 = {}", evals[0]);
        assert!(
            evals[1] > 0.90 && evals[2] > 0.90,
            "expected 3 slow metastable eigenvalues near 1, got {:?}",
            &evals[..4]
        );
        assert!(
            evals[2] - evals[3].abs() > 0.25,
            "expected large spectral gap between lambda_3 ({}) and lambda_4 ({})",
            evals[2],
            evals[3]
        );

        let gap = model.spectral_gap();
        let tau_mix = model.mixing_timescale();
        assert!(gap > 0.0 && gap < 0.15, "spectral gap = {gap}");
        assert!(tau_mix > 10.0 && tau_mix.is_finite(), "tau_mix = {tau_mix}");
        let timescales = model.implied_timescales(4);
        assert_eq!(timescales.len(), 3);
        assert!(timescales[0] > 10.0 && timescales[1] > 10.0);

        // Run PCCA+ with K = 3 macrostates
        let pcca = model.pcca_plus(3).unwrap();
        let m = model.num_states;
        assert_eq!(pcca.num_clusters, 3);
        assert_eq!(pcca.memberships.len(), m * 3);
        assert_eq!(pcca.assignments.len(), m);

        // Verify fuzzy membership simplex constraints
        for i in 0..m {
            let mut s = 0.0;
            for c in 0..3 {
                let v = pcca.memberships[i * 3 + c];
                assert!(v >= -1e-12 && v <= 1.0 + 1e-12, "chi[{i},{c}] = {v}");
                s += v;
            }
            assert!((s - 1.0).abs() < 1e-10, "row {i} membership sum = {s}");
        }

        // Verify coarse transition matrix is row-stochastic and strongly metastable (diagonally dominant)
        for a in 0..3 {
            let row_sum: f64 = pcca.coarse_transition[a * 3..(a + 1) * 3].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-10);
            assert!(
                pcca.coarse_transition[a * 3 + a] > 0.90,
                "coarse diagonal P_c[{a},{a}] = {} too small",
                pcca.coarse_transition[a * 3 + a]
            );
        }

        // Verify >95% clustering purity against true geometric well of each centroid
        let true_well: Vec<usize> = (0..m)
            .map(|i| {
                let c = &model.centroids[i * dim..(i + 1) * dim];
                (0..3)
                    .min_by(|&a, &b| {
                        sq_dist(c, &well_centers[a]).total_cmp(&sq_dist(c, &well_centers[b]))
                    })
                    .unwrap()
            })
            .collect();

        // Find best permutation of cluster labels {0, 1, 2}
        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let best_matches = perms
            .iter()
            .map(|perm| {
                (0..m)
                    .filter(|&i| perm[pcca.assignments[i]] == true_well[i])
                    .count()
            })
            .max()
            .unwrap();
        let purity = (best_matches as f64) / (m as f64);
        assert!(
            purity > 0.95,
            "PCCA+ 3-well purity = {:.1}% ({best_matches}/{m}), expected > 95%",
            purity * 100.0
        );
    }

    #[test]
    fn test_exact_committor_probabilities_at_symmetric_saddle() {
        // 5-state symmetric 1D double-well chain: 0 <-> 1 <-> 2 (saddle) <-> 3 <-> 4
        let m = 5;
        let centroids: Vec<f64> = (0..m).map(|i| (i as f64) - 2.0).collect();
        #[rustfmt::skip]
        let p = vec![
            0.8, 0.2, 0.0, 0.0, 0.0, // Basin A (state 0)
            0.4, 0.4, 0.2, 0.0, 0.0, // Left slope (state 1)
            0.0, 0.3, 0.4, 0.3, 0.0, // Symmetric saddle (state 2)
            0.0, 0.0, 0.2, 0.4, 0.4, // Right slope (state 3)
            0.0, 0.0, 0.0, 0.2, 0.8, // Basin B (state 4)
        ];

        let model = PerronFrobeniusModel::from_transition_matrix(centroids, 1, p).unwrap();
        let q = model.committor_probabilities(&[0], &[4]).unwrap();

        assert!((q[0] - 0.0).abs() < 1e-13);
        assert!((q[4] - 1.0).abs() < 1e-13);
        assert!(
            (q[2] - 0.5).abs() < 1e-12,
            "symmetric saddle committor q[2] = {}, expected 0.5",
            q[2]
        );
        // Exact antisymmetry around saddle: q[1] + q[3] == 1.0
        assert!((q[1] + q[3] - 1.0).abs() < 1e-12);
        // Exact analytical solution: from state 1, 0.6*q1 = 0.2*q2 => q1 = q2/3 = 1/6
        assert!((q[1] - 1.0 / 6.0).abs() < 1e-12, "q[1] = {}", q[1]);
        assert!((q[3] - 5.0 / 6.0).abs() < 1e-12, "q[3] = {}", q[3]);
        // Monotonicity along reaction coordinate
        assert!(q[0] < q[1] && q[1] < q[2] && q[2] < q[3] && q[3] < q[4]);
    }

    #[test]
    fn test_multimodal_y_fork_beats_unimodal_average() {
        // Y-fork trajectories: start at stem (0, 0) -> junction (1, 0) ->
        // 50% fork to upper branch (2, +2) -> (3, +2), 50% to lower branch (2, -2) -> (3, -2).
        let mut rng = SplitMix64::new(2026);
        let dim = 2;
        let mut trajs = Vec::new();
        for i in 0..120 {
            let sign = if i % 2 == 0 { 1.0_f64 } else { -1.0_f64 };
            let waypoints = [
                [0.0, 0.0],
                [1.0, 0.0],
                [2.0, 2.0 * sign],
                [3.0, 2.0 * sign],
                [3.0, 2.0 * sign],
            ];
            let mut buf = Vec::with_capacity(waypoints.len() * dim);
            for wp in waypoints {
                buf.push(wp[0] + 0.05 * next_normal(&mut rng));
                buf.push(wp[1] + 0.05 * next_normal(&mut rng));
            }
            trajs.push(buf);
        }

        let refs: Vec<&[f64]> = trajs.iter().map(|t| t.as_slice()).collect();
        let cfg = UlamConfig {
            num_states: 6,
            kmeans_iters: 50,
            smoothing: 1e-6,
            seed: 11,
        };
        let model = PerronFrobeniusModel::fit_from_trajectories(&refs, dim, &cfg).unwrap();

        // Predict 3 steps ahead from stem (0, 0)
        let (future_probs, unimodal_mean) = model.predict_multimodal(&[0.0, 0.0], 3, 0.05);

        let prob_sum: f64 = future_probs.iter().sum();
        assert!((prob_sum - 1.0).abs() < 1e-10);

        // Unimodal mean lands in the forbidden empty middle near (3, 0)
        let upper_goal = [3.0, 2.0];
        let lower_goal = [3.0, -2.0];
        let unimodal_min_dist = sq_dist(&unimodal_mean, &upper_goal)
            .min(sq_dist(&unimodal_mean, &lower_goal))
            .sqrt();
        assert!(
            unimodal_min_dist > 1.5,
            "unimodal mean {:?} should collapse into forbidden middle (min_dist={unimodal_min_dist})",
            unimodal_mean
        );

        // Multimodal Perron-Frobenius density puts ~50% mass on upper branch and ~50% on lower branch
        let mut upper_mass = 0.0_f64;
        let mut lower_mass = 0.0_f64;
        let mut expected_nearest_branch_err = 0.0_f64;
        for s in 0..model.num_states {
            let c = &model.centroids[s * dim..(s + 1) * dim];
            let du = sq_dist(c, &upper_goal).sqrt();
            let dl = sq_dist(c, &lower_goal).sqrt();
            if du < 0.6 {
                upper_mass += future_probs[s];
            }
            if dl < 0.6 {
                lower_mass += future_probs[s];
            }
            expected_nearest_branch_err += future_probs[s] * du.min(dl);
        }

        assert!(
            upper_mass > 0.42 && upper_mass < 0.58,
            "upper_mass = {upper_mass}, expected ~0.5"
        );
        assert!(
            lower_mass > 0.42 && lower_mass < 0.58,
            "lower_mass = {lower_mass}, expected ~0.5"
        );
        assert!(
            expected_nearest_branch_err < 0.25 && expected_nearest_branch_err * 6.0 < unimodal_min_dist,
            "multimodal expected branch error ({expected_nearest_branch_err}) should decisively beat unimodal mean ({unimodal_min_dist})"
        );
    }

    #[test]
    fn test_non_reversible_cyclic_chain_real_schur_spectrum() {
        // Strongly non-reversible 4-state biased cycle: i -> (i+1)%4 with prob 0.7, stay with 0.3
        // Exact eigenvalues: 0.3 + 0.7 * {1, i, -1, -i} = {1.0, 0.3+0.7i, -0.4, 0.3-0.7i}
        // Moduli: 1.0, sqrt(0.09+0.49)=sqrt(0.58)≈0.761577, sqrt(0.58), 0.4
        let m = 4;
        let centroids: Vec<f64> = (0..m).map(|i| i as f64).collect();
        #[rustfmt::skip]
        let p = vec![
            0.3, 0.7, 0.0, 0.0,
            0.0, 0.3, 0.7, 0.0,
            0.0, 0.0, 0.3, 0.7,
            0.7, 0.0, 0.0, 0.3,
        ];
        let model = PerronFrobeniusModel::from_transition_matrix(centroids, 1, p).unwrap();
        assert!(model.detailed_balance_defect() > 0.1);

        // Stationary distribution must be uniform 0.25
        for &pi_i in &model.stationary_pi {
            assert!((pi_i - 0.25).abs() < 1e-12);
        }

        // Real eigenvalues must be 1.0 and -0.4
        let (evals, evecs) = model.leading_eigenpairs(2);
        assert_eq!(evals.len(), 2);
        assert!((evals[0] - 1.0).abs() < 1e-10, "eval[0] = {}", evals[0]);
        assert!((evals[1] - (-0.4)).abs() < 1e-10, "eval[1] = {}", evals[1]);

        // Verify exact right eigenvector equation P v = lambda v
        for (lam, v) in evals.iter().zip(evecs.iter()) {
            for i in 0..m {
                let pv: f64 = (0..m).map(|j| model.transition_p[i * m + j] * v[j]).sum();
                assert!(
                    (pv - lam * v[i]).abs() < 1e-10,
                    "eigenvector residual at row {i}: {pv} vs {}",
                    lam * v[i]
                );
            }
        }

        // Exact spectral gap accounts for complex pair modulus sqrt(0.58)
        let expected_gap = 1.0 - 0.58_f64.sqrt();
        assert!(
            (model.spectral_gap() - expected_gap).abs() < 1e-10,
            "spectral_gap = {}, expected {expected_gap}",
            model.spectral_gap()
        );
    }
}
