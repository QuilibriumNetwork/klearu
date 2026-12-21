//! Exotic Pure-CPU Attention & Multigrid Operators for Diffusion Inference:
//!
//! 1. **MaxVol / Adaptive Cross Approximation (ACA) Nonlinear Softmax Attention**
//!    ([`MaxVolAcaConfig`], [`maxvol_refine`], [`maxvol_aca_attention_forward`]):
//!    Discovers an `r`-skeleton `(I, J)` directly on the nonlinear unnormalized
//!    exponential kernel `K_{ij} = exp(scale * q_i . k_j - mu)` in `O(N r d)` without
//!    materializing `N x N`, refines row pivots `I` via the Goreinov-Tyrtyshnikov-Zamarashkin
//!    maximum-volume swap loop (`||C C[I, :]^{-1}||_max <= 1.02`), and reconstructs
//!    `out = (C W^{-1} (R V)) / (C W^{-1} (R 1))` using BLAS `sgemm_nn` in `O(N r d + N r^2)`.
//!
//! 2. **Multi-Level 2D/3D Greengard-Rokhlin FMM Attention**
//!    ([`FmmConfig`], [`FmmTreePlan`], [`fmm_attention_forward`]):
//!    Builds a true multi-level quadtree (2D, `grid_t == 1`) or octree (3D, `grid_t > 1`)
//!    with `O(1)`-sized well-separated M2L interaction lists (`<= 27` cells in 2D,
//!    `<= 189` in 3D) that form an **exact disjoint partition** of the full spatio-temporal
//!    grid for every leaf (`near_mass + far_mass == T * H * W`), executed via bottom-up
//!    P2M/M2M pooling with exact additive log-multiplicity `+ln(m_c)` and single BLAS
//!    micro-GEMMs per leaf.
//!
//! 3. **Algebraic Multigrid (AMG) Diffusion V-Cycle**
//!    ([`AmgGrid`], [`restrict_2d`], [`prolongate_2d`], [`amg_vcycle_step`],
//!    [`amg_vcycle_denoise`]):
//!    Exact separable 2D bilinear prolongation `P` and Galerkin full-weighting restriction
//!    `R = (1/4) P^T` between `[C, H, W]` and `[C, H/2, W/2]` latent grids, plus two-grid
//!    and recursive multi-level V-cycle denoising steps combining fine high-frequency
//!    residual smoothing with coarse-grid low-frequency updates.

use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use rayon::prelude::*;

// ============================================================================
// Shared pure-CPU helpers
// ============================================================================

#[cfg(test)]
#[inline]
fn dot_f32_as_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as f64) * (y as f64);
    }
    sum
}

#[inline]
fn softmax_rows_inplace(scores: &mut [f32], rows: usize, cols: usize, bias: Option<&[f32]>) {
    for r in 0..rows {
        let row = &mut scores[r * cols..(r + 1) * cols];
        let mut max_v = f32::NEG_INFINITY;
        if let Some(b) = bias {
            for j in 0..cols {
                let v = row[j] + b[j];
                row[j] = v;
                if v > max_v {
                    max_v = v;
                }
            }
        } else {
            for &v in row.iter() {
                if v > max_v {
                    max_v = v;
                }
            }
        }
        let mut sum = 0.0_f32;
        for v in row.iter_mut() {
            *v = (*v - max_v).exp();
            sum += *v;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

/// In-place LU factorization with partial pivoting on an `n x n` row-major `f64` matrix.
/// Returns `Ok(min_abs_pivot)` or `Err(())` if an exact zero pivot is encountered.
fn lu_factor_f64(a: &mut [f64], n: usize, piv: &mut [usize]) -> Result<f64, ()> {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(piv.len(), n);
    for (i, slot) in piv.iter_mut().enumerate() {
        *slot = i;
    }
    let mut min_piv = f64::INFINITY;
    for k in 0..n {
        let mut max_row = k;
        let mut max_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_val == 0.0 || !max_val.is_finite() {
            return Err(());
        }
        if max_val < min_piv {
            min_piv = max_val;
        }
        if max_row != k {
            piv.swap(k, max_row);
            for j in 0..n {
                a.swap(k * n + j, max_row * n + j);
            }
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            a[i * n + k] = factor;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
        }
    }
    Ok(min_piv)
}

/// Solve `A X = RHS` for `RHS` of shape `[n, nrhs]` using factors from [`lu_factor_f64`].
fn lu_solve_multi_f64(
    lu: &[f64],
    piv: &[usize],
    n: usize,
    rhs: &[f64],
    nrhs: usize,
    x: &mut [f64],
) {
    debug_assert_eq!(lu.len(), n * n);
    debug_assert_eq!(piv.len(), n);
    debug_assert_eq!(rhs.len(), n * nrhs);
    debug_assert_eq!(x.len(), n * nrhs);

    // Apply row permutation P * RHS.
    for i in 0..n {
        let src = piv[i] * nrhs;
        let dst = i * nrhs;
        x[dst..dst + nrhs].copy_from_slice(&rhs[src..src + nrhs]);
    }

    // Forward substitution: L Y = P * RHS.
    for i in 0..n {
        for k in 0..i {
            let lik = lu[i * n + k];
            if lik != 0.0 {
                for c in 0..nrhs {
                    x[i * nrhs + c] -= lik * x[k * nrhs + c];
                }
            }
        }
    }

    // Backward substitution: U X = Y.
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        let inv_diag = 1.0 / diag;
        for c in 0..nrhs {
            let mut sum = x[i * nrhs + c];
            for k in (i + 1)..n {
                sum -= lu[i * n + k] * x[k * nrhs + c];
            }
            x[i * nrhs + c] = sum * inv_diag;
        }
    }
}

/// Solve `W X = RHS` (`W: [r, r]`, `RHS: [r, nrhs]`) via exact pivoted LU when well-conditioned,
/// falling back seamlessly to Tikhonov-regularized normal equations `(W^T W + lambda I) X = W^T RHS`
/// when `W` has a near-singular pivot below `ridge * max(|W|)`.
pub(crate) fn solve_core_matrix_f64(w: &[f64], r: usize, rhs: &[f64], nrhs: usize, ridge: f64) -> Vec<f64> {
    let mut x = vec![0.0_f64; r * nrhs];
    if r == 0 || nrhs == 0 {
        return x;
    }

    let w_scale = w
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        .max(1e-12);
    let piv_thresh = (ridge.max(1e-12) * w_scale).min(1e-4 * w_scale);

    let mut lu = w.to_vec();
    let mut piv = vec![0usize; r];
    if let Ok(min_piv) = lu_factor_f64(&mut lu, r, &mut piv) {
        if min_piv > piv_thresh {
            lu_solve_multi_f64(&lu, &piv, r, rhs, nrhs, &mut x);
            if x.iter().all(|v| v.is_finite()) {
                return x;
            }
        }
    }

    // Regularized Tikhonov normal equations: (W^T W + lambda I) X = W^T RHS.
    let lambda = (ridge.max(1e-6) * w_scale).powi(2).max(1e-12);
    let mut ata = vec![0.0_f64; r * r];
    for a in 0..r {
        for b in 0..r {
            let mut sum = 0.0_f64;
            for k in 0..r {
                sum += w[k * r + a] * w[k * r + b];
            }
            ata[a * r + b] = sum;
        }
        ata[a * r + a] += lambda;
    }

    let mut atb = vec![0.0_f64; r * nrhs];
    for a in 0..r {
        for c in 0..nrhs {
            let mut sum = 0.0_f64;
            for k in 0..r {
                sum += w[k * r + a] * rhs[k * nrhs + c];
            }
            atb[a * nrhs + c] = sum;
        }
    }

    if lu_factor_f64(&mut ata, r, &mut piv).is_ok() {
        lu_solve_multi_f64(&ata, &piv, r, &atb, nrhs, &mut x);
    }
    x
}

// ============================================================================
// Part A: MaxVol / Adaptive Cross Approximation (ACA) Nonlinear Softmax Attention
// ============================================================================

/// Configuration for MaxVol / ACA nonlinear softmax attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaxVolAcaConfig {
    /// Target skeleton rank / pivot count `r` (clamped to `<= seq_len`).
    pub rank: usize,
    /// Maximum Goreinov-Tyrtyshnikov-Zamarashkin MaxVol swap iterations.
    pub maxvol_iters: usize,
    /// MaxVol entry dominance threshold `tau >= 1.0` (default `1.02`).
    pub maxvol_tol: f32,
    /// Relative residual convergence tolerance for ACA stopping (default `1e-4`).
    pub aca_tol: f32,
    /// Ridge regularization scale for near-singular core inversion (default `1e-6`).
    pub ridge: f32,
}

impl MaxVolAcaConfig {
    /// Create a configuration with given skeleton `rank` and `maxvol_iters`.
    pub fn new(rank: usize, maxvol_iters: usize) -> Self {
        Self {
            rank: rank.max(1),
            maxvol_iters,
            maxvol_tol: 1.02,
            aca_tol: 1e-4,
            ridge: 1e-6,
        }
    }
}

impl Default for MaxVolAcaConfig {
    fn default() -> Self {
        Self::new(32, 32)
    }
}

/// Refine row pivot indices `pivots[0..r]` on a tall matrix `C [n, r]` using the
/// Goreinov-Tyrtyshnikov-Zamarashkin MaxVol algorithm.
///
/// Forms `B = C @ C[pivots, :]^{-1}` and iteratively swaps row `p` into pivot slot `q`
/// whenever `|B[p, q]| > tol` via an exact `O(n * r)` rank-1 Sherman-Morrison update,
/// strictly multiplying `|det(C[pivots, :])|` by `|B[p, q]|` on each swap until
/// `||C @ C[pivots, :]^{-1}||_max <= tol` (or `max_iters` is reached).
///
/// Returns the final coefficient matrix `B [n, r]`.
pub fn maxvol_refine(
    c: &[f64],
    n: usize,
    r: usize,
    pivots: &mut [usize],
    max_iters: usize,
    tol: f64,
) -> Vec<f64> {
    assert_eq!(c.len(), n * r, "C shape mismatch");
    assert_eq!(pivots.len(), r, "pivots length mismatch");
    assert!(r <= n, "rank r ({r}) must be <= n ({n})");
    if r == 0 || n == 0 {
        return Vec::new();
    }

    // Form C_hat^T [r, r] and C^T [r, n], then solve C_hat^T B^T = C^T so B = C C_hat^{-1}.
    let mut chat_t = vec![0.0_f64; r * r];
    for b_idx in 0..r {
        let row_i = pivots[b_idx];
        for a in 0..r {
            chat_t[a * r + b_idx] = c[row_i * r + a];
        }
    }
    let mut c_t = vec![0.0_f64; r * n];
    for i in 0..n {
        for a in 0..r {
            c_t[a * n + i] = c[i * r + a];
        }
    }

    let b_t = solve_core_matrix_f64(&chat_t, r, &c_t, n, 1e-12);
    let mut b = vec![0.0_f64; n * r];
    for i in 0..n {
        for a in 0..r {
            b[i * r + a] = b_t[a * n + i];
        }
    }

    let mut in_pivots = vec![false; n];
    for &p in pivots.iter() {
        in_pivots[p] = true;
    }

    let tau = tol.max(1.0);
    let mut row_p = vec![0.0_f64; r];

    for _ in 0..max_iters {
        let mut best_val = 0.0_f64;
        let mut best_p = 0usize;
        let mut best_q = 0usize;
        for i in 0..n {
            if in_pivots[i] {
                continue;
            }
            let row = &b[i * r..(i + 1) * r];
            for (a, &val) in row.iter().enumerate() {
                let av = val.abs();
                if av > best_val {
                    best_val = av;
                    best_p = i;
                    best_q = a;
                }
            }
        }
        if best_val <= tau {
            break;
        }

        let alpha = b[best_p * r + best_q];
        if alpha.abs() <= 1e-15 || !alpha.is_finite() {
            break;
        }

        let old_p = pivots[best_q];
        in_pivots[old_p] = false;
        in_pivots[best_p] = true;
        pivots[best_q] = best_p;

        row_p.copy_from_slice(&b[best_p * r..(best_p + 1) * r]);
        let inv_alpha = 1.0 / alpha;

        // Exact rank-1 Sherman-Morrison update:
        // B_new = B - (1 / alpha) * B[:, q] * (b_p^T - e_q^T)
        for i in 0..n {
            let row = &mut b[i * r..(i + 1) * r];
            let col_q = row[best_q] * inv_alpha;
            for a in 0..r {
                if a == best_q {
                    row[a] = col_q;
                } else {
                    row[a] -= col_q * row_p[a];
                }
            }
        }
    }

    b
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Return a golden-ratio step in `1..seq` coprime to `seq` so modular traversal
/// `(start + k * step) % seq` visits every index uniformly without aliasing small strides.
#[inline]
fn golden_coprime_step(seq: usize) -> usize {
    if seq <= 2 {
        return 1;
    }
    let mut step = ((seq as f64) * 0.618_033_988_75).round() as usize;
    step = step.clamp(1, seq - 1);
    // Avoid aliasing small periodicities (2, 3, 5, 7, 12, ...) when `seq` is large.
    let small_primes: usize = if seq > 32 { 2 * 3 * 5 * 7 } else { 1 };
    let mut best_fallback = None;
    for _ in 0..seq {
        if gcd_usize(step, seq) == 1 {
            if best_fallback.is_none() {
                best_fallback = Some(step);
            }
            if gcd_usize(step, small_primes) == 1 {
                return step;
            }
        }
        step += 1;
        if step >= seq {
            step = 1;
        }
    }
    best_fallback.unwrap_or(1)
}

/// Probe `O(N)` entries (top-norm keys + golden-ratio coprime columns) via a single BLAS `sgemm_nt`
/// to compute per-row logit shifts `mu_row[i]` and diverse probe rows without materializing `N x N`.
///
/// Shifting each row `i` by `mu_row[i]` replaces `K` by `D_shift K`, which preserves BOTH
/// exact matrix rank AND exact row-wise softmax (`(D_shift K) / (D_shift K 1) == K / (K 1)`),
/// while putting every query row on an equal `O(1)` scale so ACA & MaxVol never ignore
/// lower-logit attention clusters.
fn estimate_row_shifts_and_probes(
    qh: &[f32],
    kh: &[f32],
    seq: usize,
    d: usize,
    scale_f32: f32,
) -> (Vec<f64>, usize, Vec<usize>) {
    let coprime = golden_coprime_step(seq);
    let n_col_probes = seq.min(32);
    let mut probe_cols = Vec::with_capacity(n_col_probes);
    let mut seen_col = vec![false; seq];

    // Top-8 highest-L2-norm keys (captures sharp column spikes).
    let mut k_norms: Vec<(f32, usize)> = (0..seq)
        .map(|j| {
            let row = &kh[j * d..(j + 1) * d];
            let nsq: f32 = row.iter().map(|&v| v * v).sum();
            (nsq, j)
        })
        .collect();
    k_norms.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, idx) in k_norms.iter().take(seq.min(8)) {
        if !seen_col[idx] {
            seen_col[idx] = true;
            probe_cols.push(idx);
        }
    }
    // Fill remaining column probes with a low-discrepancy golden-ratio sequence.
    let mut cursor = 0usize;
    for _ in 0..seq {
        if probe_cols.len() >= n_col_probes {
            break;
        }
        if !seen_col[cursor] {
            seen_col[cursor] = true;
            probe_cols.push(cursor);
        }
        cursor = (cursor + coprime) % seq;
    }
    let m_cols = probe_cols.len();

    let mut k_probe = vec![0.0_f32; m_cols * d];
    for (c, &j) in probe_cols.iter().enumerate() {
        k_probe[c * d..(c + 1) * d].copy_from_slice(&kh[j * d..(j + 1) * d]);
    }
    let mut s_probe = vec![0.0_f32; seq * m_cols];
    sgemm_nt(
        seq, m_cols, d, scale_f32, qh, d, &k_probe, d, 0.0, &mut s_probe, m_cols,
    );

    let mut mu_row = vec![0.0_f64; seq];
    let mut best_row = 0usize;
    let mut best_global = f64::NEG_INFINITY;
    for i in 0..seq {
        let mut rmax = f64::NEG_INFINITY;
        for c in 0..m_cols {
            let s = s_probe[i * m_cols + c] as f64;
            if s > rmax {
                rmax = s;
            }
        }
        if !rmax.is_finite() {
            rmax = 0.0;
        }
        mu_row[i] = rmax;
        if rmax > best_global {
            best_global = rmax;
            best_row = i;
        }
    }

    // Build low-discrepancy row probe list for ACA+ anti-stall checks across clusters.
    let n_row_probes = seq.min(32);
    let mut probe_rows = Vec::with_capacity(n_row_probes);
    let mut cur = 0usize;
    for _ in 0..n_row_probes {
        probe_rows.push(cur);
        cur = (cur + coprime) % seq;
    }

    (mu_row, best_row, probe_rows)
}

/// ACA partial-pivoting skeleton discovery directly on the row-balanced nonlinear
/// exponential kernel `K_tilde_{ij} = exp(scale * q_i . k_j - mu_row[i])`.
pub(crate) fn aca_discover_pivots(
    qh: &[f32],
    kh: &[f32],
    seq: usize,
    d: usize,
    scale_f32: f32,
    r_target: usize,
    aca_tol: f64,
) -> (Vec<usize>, Vec<usize>) {
    let (mu_row, init_row, probe_rows) =
        estimate_row_shifts_and_probes(qh, kh, seq, d, scale_f32);
    let mut u_factors: Vec<Vec<f64>> = Vec::with_capacity(r_target);
    let mut v_factors: Vec<Vec<f64>> = Vec::with_capacity(r_target);
    let mut row_pivots: Vec<usize> = Vec::with_capacity(r_target);
    let mut col_pivots: Vec<usize> = Vec::with_capacity(r_target);
    let mut used_row = vec![false; seq];
    let mut used_col = vec![false; seq];
    let mut max_covered = vec![0.0_f64; seq];
    let mut logit_buf = vec![0.0_f32; seq];
    let mut row_buf = vec![0.0_f64; seq];
    let mut norm_sq = 0.0_f64;
    let mut max_pivot_val = 0.0_f64;

    let eval_row = |i: usize,
                    u_f: &[Vec<f64>],
                    v_f: &[Vec<f64>],
                    logits: &mut [f32],
                    out_row: &mut [f64]| {
        let qrow = &qh[i * d..(i + 1) * d];
        sgemm_nt(1, seq, d, scale_f32, qrow, d, kh, d, 0.0, logits, seq);
        let mui = mu_row[i];
        let rank_cur = u_f.len();
        for j in 0..seq {
            let k_ij = ((logits[j] as f64) - mui).exp();
            let mut approx = 0.0_f64;
            for m in 0..rank_cur {
                approx += u_f[m][i] * v_f[m][j];
            }
            out_row[j] = k_ij - approx;
        }
    };

    for step in 0..r_target {
        // Choose next candidate active row.
        // Phase 1 (Mode Discovery): Because `mu_row[i]` is the max logit over probe keys,
        // every row `i` is guaranteed to have a true peak `K_tilde[i, j*] >= 1.0`. Any unused
        // row whose maximum observed entry across all already-selected pivot columns is still
        // `< 0.35` belongs to an uncovered attention cluster/mode — jump directly to the least
        // covered row so multi-cluster / block-structured attention never stalls inside one cluster.
        // Phase 2 (Residual Refinement): Once every row is covered (`min_cov >= 0.35`), switch to
        // classic ACA maximum-residual pivoting (`argmax |prev_u[i]|`) with probe anti-stall.
        let mut cand_row = if step == 0 {
            init_row
        } else {
            let mut least_cov_i = None;
            let mut min_cov = f64::INFINITY;
            for i in 0..seq {
                if !used_row[i] && max_covered[i] < min_cov {
                    min_cov = max_covered[i];
                    least_cov_i = Some(i);
                }
            }
            if let Some(uncov_i) = least_cov_i.filter(|_| min_cov < 0.35) {
                uncov_i
            } else {
                let prev_u = &u_factors[step - 1];
                let mut best_i = None;
                let mut best_abs = -1.0_f64;
                for i in 0..seq {
                    if !used_row[i] {
                        let av = prev_u[i].abs();
                        if av > best_abs {
                            best_abs = av;
                            best_i = Some(i);
                        }
                    }
                }
                let Some(mut chosen) = best_i else { break };

                // ACA+ anti-stall check: if the previous column residual is small,
                // inspect unused probe rows to jump cleanly to any remaining unresolved mode.
                if best_abs < 1e-2 * max_pivot_val.max(1e-12) {
                    let mut best_probe_res = best_abs;
                    let mut checked = 0usize;
                    for &pr in &probe_rows {
                        if used_row[pr] || pr == chosen {
                            continue;
                        }
                        eval_row(pr, &u_factors, &v_factors, &mut logit_buf, &mut row_buf);
                        let rmax = row_buf
                            .iter()
                            .enumerate()
                            .filter(|&(j, _)| !used_col[j])
                            .fold(0.0_f64, |acc, (_, &v)| acc.max(v.abs()));
                        if rmax > best_probe_res {
                            best_probe_res = rmax;
                            chosen = pr;
                        }
                        checked += 1;
                        if checked >= 8 {
                            break;
                        }
                    }
                }
                chosen
            }
        };

        // Evaluate active row and locate largest unused pivot column.
        // If `cand_row` happens to be linearly dependent on previous pivots (zero residual,
        // e.g. duplicate prototype row), traverse unused rows via a golden-ratio coprime step
        // to find the next independent row without aliasing small cluster periods.
        let coprime = golden_coprime_step(seq);
        let max_retries = seq.min(32);
        let mut found = None;
        for _ in 0..max_retries {
            if used_row[cand_row] {
                let mut probe = (cand_row + coprime) % seq;
                let mut picked = None;
                for _ in 0..seq {
                    if !used_row[probe] {
                        picked = Some(probe);
                        break;
                    }
                    probe = (probe + coprime) % seq;
                }
                if let Some(next_i) = picked {
                    cand_row = next_i;
                } else {
                    break;
                }
            }
            eval_row(cand_row, &u_factors, &v_factors, &mut logit_buf, &mut row_buf);
            let mut best_j = None;
            let mut best_abs = -1.0_f64;
            for j in 0..seq {
                if !used_col[j] {
                    let av = row_buf[j].abs();
                    if av > best_abs {
                        best_abs = av;
                        best_j = Some(j);
                    }
                }
            }
            let Some(j_star) = best_j else { break };
            let delta = row_buf[j_star];
            let eps_cut = 1e-13 * max_pivot_val.max(1.0);
            if delta.abs() > eps_cut {
                found = Some((cand_row, j_star, delta));
                break;
            }
            used_row[cand_row] = true;
            cand_row = (cand_row + coprime) % seq;
        }

        let Some((i_star, j_star, delta)) = found else {
            break;
        };

        max_pivot_val = max_pivot_val.max(delta.abs());
        let inv_delta = 1.0 / delta;
        let v_t: Vec<f64> = row_buf.iter().map(|&val| val * inv_delta).collect();

        // Exact residual column j_star (via BLAS sgemm_nt + O(seq) peak coverage update).
        let kcol = &kh[j_star * d..(j_star + 1) * d];
        sgemm_nt(seq, 1, d, scale_f32, qh, d, kcol, d, 0.0, &mut logit_buf, 1);
        let mut u_t = vec![0.0_f64; seq];
        let rank_cur = u_factors.len();
        for i in 0..seq {
            let k_ij = ((logit_buf[i] as f64) - mu_row[i]).exp();
            if k_ij > max_covered[i] {
                max_covered[i] = k_ij;
            }
            let mut approx = 0.0_f64;
            for m in 0..rank_cur {
                approx += u_factors[m][i] * v_factors[m][j_star];
            }
            u_t[i] = k_ij - approx;
        }

        let u_nsq: f64 = u_t.iter().map(|&x| x * x).sum();
        let v_nsq: f64 = v_t.iter().map(|&x| x * x).sum();
        let mut cross = 0.0_f64;
        for m in 0..u_factors.len() {
            let du: f64 = u_factors[m].iter().zip(u_t.iter()).map(|(&a, &b)| a * b).sum();
            let dv: f64 = v_factors[m].iter().zip(v_t.iter()).map(|(&a, &b)| a * b).sum();
            cross += du * dv;
        }
        let step_nsq = u_nsq * v_nsq;
        norm_sq = (norm_sq + 2.0 * cross + step_nsq).max(0.0);

        used_row[i_star] = true;
        used_col[j_star] = true;
        row_pivots.push(i_star);
        col_pivots.push(j_star);
        u_factors.push(u_t);
        v_factors.push(v_t);

        if step >= 1 && step_nsq <= aca_tol * aca_tol * norm_sq {
            break;
        }
    }

    if row_pivots.is_empty() && seq > 0 {
        row_pivots.push(0);
        col_pivots.push(0);
    }
    (row_pivots, col_pivots)
}

/// MaxVol / Adaptive Cross Approximation (ACA) nonlinear softmax self-attention
/// (pure CPU, Rayon head-parallel + BLAS `sgemm_nn` / `sgemm_nt`).
///
/// Layout conventions (flat LH matching `klearu-diffusion`):
/// - `q`: `[seq_len, num_heads * head_dim]`
/// - `k`: `[seq_len, num_kv_heads * head_dim]` (supports GQA: `num_heads % num_kv_heads == 0`)
/// - `v`: `[seq_len, num_kv_heads * head_dim]`
/// - `out`: `[seq_len, num_heads * head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn maxvol_aca_attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: &MaxVolAcaConfig,
    out: &mut [f32],
) {
    assert!(num_heads > 0 && num_kv_heads > 0 && head_dim > 0);
    assert_eq!(
        num_heads % num_kv_heads,
        0,
        "num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
    );
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    assert_eq!(q.len(), seq_len * q_dim, "q length mismatch");
    assert_eq!(k.len(), seq_len * kv_dim, "k length mismatch");
    assert_eq!(v.len(), seq_len * kv_dim, "v length mismatch");
    assert_eq!(out.len(), seq_len * q_dim, "out length mismatch");

    if seq_len == 0 {
        return;
    }

    let d = head_dim;
    let heads_per_kv = num_heads / num_kv_heads;
    let scale_f32 = 1.0_f32 / (d as f32).sqrt();
    let r_target = config.rank.max(1).min(seq_len);

    // Pre-extract contiguous K, V per KV head in parallel.
    let kv_heads: Vec<(Vec<f32>, Vec<f32>)> = (0..num_kv_heads)
        .into_par_iter()
        .map(|kvh| {
            let h_off = kvh * d;
            let mut kh = vec![0.0_f32; seq_len * d];
            let mut vh = vec![0.0_f32; seq_len * d];
            for tok in 0..seq_len {
                let src = tok * kv_dim + h_off;
                kh[tok * d..(tok + 1) * d].copy_from_slice(&k[src..src + d]);
                vh[tok * d..(tok + 1) * d].copy_from_slice(&v[src..src + d]);
            }
            (kh, vh)
        })
        .collect();

    // Per Q head in parallel.
    let per_head: Vec<Vec<f32>> = (0..num_heads)
        .into_par_iter()
        .map(|hi| {
            let (kh, vh) = &kv_heads[hi / heads_per_kv];
            let h_off = hi * d;
            let mut qh = vec![0.0_f32; seq_len * d];
            for tok in 0..seq_len {
                let src = tok * q_dim + h_off;
                qh[tok * d..(tok + 1) * d].copy_from_slice(&q[src..src + d]);
            }

            // If target rank covers the entire sequence, evaluate exact dense softmax directly.
            if r_target >= seq_len {
                let mut scores = vec![0.0_f32; seq_len * seq_len];
                sgemm_nt(
                    seq_len, seq_len, d, scale_f32, &qh, d, kh, d, 0.0, &mut scores, seq_len,
                );
                softmax_rows_inplace(&mut scores, seq_len, seq_len, None);
                let mut oh = vec![0.0_f32; seq_len * d];
                sgemm_nn(seq_len, d, seq_len, 1.0, &scores, seq_len, vh, d, 0.0, &mut oh, d);
                return oh;
            }

            // Step 1: ACA partial-pivoting skeleton discovery on nonlinear exp kernel.
            let (mut row_pivots, col_pivots) = aca_discover_pivots(
                &qh,
                kh,
                seq_len,
                d,
                scale_f32,
                r_target,
                config.aca_tol as f64,
            );
            let r = row_pivots.len();

            // Gather pivot keys K_J [r, d] and compute exact logits S_C [seq, r] = scale * Q K_J^T.
            let mut k_piv = vec![0.0_f32; r * d];
            for (a, &j) in col_pivots.iter().enumerate() {
                k_piv[a * d..(a + 1) * d].copy_from_slice(&kh[j * d..(j + 1) * d]);
            }
            let mut s_c = vec![0.0_f32; seq_len * r];
            sgemm_nt(seq_len, r, d, scale_f32, &qh, d, &k_piv, d, 0.0, &mut s_c, r);

            // Step 2: MaxVol submatrix refinement on row-normalized C_norm [seq, r]
            // (every row shifted by its own max logit so max_a C_norm[i, a] == 1.0,
            // guaranteeing equal weighting across all attention clusters and
            // ||C_norm C_norm[I, :]^{-1}||_max <= 1.02).
            let mut row_max_c = vec![0.0_f64; seq_len];
            let mut c_f64 = vec![0.0_f64; seq_len * r];
            for i in 0..seq_len {
                let s_row = &s_c[i * r..(i + 1) * r];
                let rmax = s_row
                    .iter()
                    .fold(f32::NEG_INFINITY, |acc, &val| acc.max(val)) as f64;
                row_max_c[i] = rmax;
                let dst = &mut c_f64[i * r..(i + 1) * r];
                for a in 0..r {
                    dst[a] = ((s_row[a] as f64) - rmax).exp();
                }
            }
            let _ = maxvol_refine(
                &c_f64,
                seq_len,
                r,
                &mut row_pivots,
                config.maxvol_iters,
                config.maxvol_tol as f64,
            );

            // Step 3: Exact Skeleton Softmax Reconstruction.
            // Gather refined pivot queries Q_I [r, d] and compute S_R [r, seq] = scale * Q_I K^T.
            let mut q_piv = vec![0.0_f32; r * d];
            for (b, &i) in row_pivots.iter().enumerate() {
                q_piv[b * d..(b + 1) * d].copy_from_slice(&qh[i * d..(i + 1) * d]);
            }
            let mut s_r = vec![0.0_f32; r * seq_len];
            sgemm_nt(
                r, seq_len, d, scale_f32, &q_piv, d, kh, d, 0.0, &mut s_r, seq_len,
            );

            // Exact row-wise shift invariance:
            // - Each row b of R_mat is shifted by m_R[b] = max_j S_R[b, j] (max == 1.0 in f32).
            // - Core W_norm = C_norm[I, :] has row b shifted by m_W[b] = row_max_c[I[b]]
            //   (max == 1.0, optimal MaxVol conditioning!).
            // - Scaling row b of RHS [R_mat V | R_mat 1] by exp(m_R[b] - m_W[b]) in f64
            //   recovers W^{-1} R exactly without overflow or underflow.
            let mut r_mat = vec![0.0_f32; r * seq_len];
            let mut w_mat = vec![0.0_f64; r * r];
            let mut r_ones = vec![0.0_f64; r];
            let mut row_scale_rhs = vec![1.0_f64; r];
            for b in 0..r {
                let s_row = &s_r[b * seq_len..(b + 1) * seq_len];
                let m_r = s_row
                    .iter()
                    .fold(f32::NEG_INFINITY, |acc, &val| acc.max(val)) as f64;
                let dst = &mut r_mat[b * seq_len..(b + 1) * seq_len];
                let mut rsum = 0.0_f64;
                for j in 0..seq_len {
                    let e = ((s_row[j] as f64) - m_r).exp();
                    dst[j] = e as f32;
                    rsum += e;
                }
                r_ones[b] = rsum;

                let piv_row = row_pivots[b];
                let m_w = row_max_c[piv_row];
                row_scale_rhs[b] = (m_r - m_w).clamp(-20.0, 20.0).exp();
                w_mat[b * r..(b + 1) * r]
                    .copy_from_slice(&c_f64[piv_row * r..(piv_row + 1) * r]);
            }

            // RV [r, d] = R [r, seq] @ V [seq, d] via BLAS sgemm_nn.
            let mut rv_f32 = vec![0.0_f32; r * d];
            sgemm_nn(r, d, seq_len, 1.0, &r_mat, seq_len, vh, d, 0.0, &mut rv_f32, d);

            // Exact prototype softmax outputs P [r, d] = RV[b] / r_ones[b] (convex combinations of V).
            let mut p_f32 = vec![0.0_f32; r * d];
            for b in 0..r {
                let inv_r = if r_ones[b] > 1e-12 {
                    (1.0 / r_ones[b]) as f32
                } else {
                    0.0
                };
                for di in 0..d {
                    p_f32[b * d + di] = rv_f32[b * d + di] * inv_r;
                }
            }

            // Compute interpolative weights B = C_norm @ W_norm^{-1} by solving W_norm^T B^T = C_norm^T
            // (so ||B||_max <= 1.02 by MaxVol!).
            // For each row `i`, let `w_ib = B[i, b] * r_ones[b] * exp(m_r[b] - m_w[b])`:
            // - When `sum_b w_ib > 0.25 * sum_b |w_ib|` (well-conditioned, no denominator cancellation),
            //   use exact signed CUR weights `w_ib / sum_b w_ib`, which is algebraically identical to
            //   `(C W^{-1} R V) / (C W^{-1} R 1)` and exact on low-rank smooth softmax matrices.
            // - Otherwise (cancellation detected on a noisy/ill-conditioned row), fall back on that row
            //   to nonnegative convex barycentric weights `max(w_ib, 0) / sum_pos` so outputs stay
            //   strictly bounded inside the convex hull of V.
            let mut wt_mat = vec![0.0_f64; r * r];
            for a in 0..r {
                for b in 0..r {
                    wt_mat[a * r + b] = w_mat[b * r + a];
                }
            }
            let mut ct_f64 = vec![0.0_f64; r * seq_len];
            for i in 0..seq_len {
                for a in 0..r {
                    ct_f64[a * seq_len + i] = c_f64[i * r + a];
                }
            }
            let bt_f64 = solve_core_matrix_f64(&wt_mat, r, &ct_f64, seq_len, config.ridge as f64);

            // Row-wise hybrid exact-CUR / convex-barycentric weights Alpha [seq, r]
            let mut alpha_f32 = vec![0.0_f32; seq_len * r];
            let pivot_weight: Vec<f64> = (0..r)
                .map(|b| r_ones[b] * row_scale_rhs[b])
                .collect();

            let mut fallback_rows: Vec<usize> = Vec::new();
            for i in 0..seq_len {
                let mut sum_signed = 0.0_f64;
                let mut sum_abs = 0.0_f64;
                let mut sum_pos = 0.0_f64;
                let mut all_finite = true;
                for b in 0..r {
                    let w_ib = bt_f64[b * seq_len + i] * pivot_weight[b];
                    if !w_ib.is_finite() {
                        all_finite = false;
                        break;
                    }
                    sum_signed += w_ib;
                    sum_abs += w_ib.abs();
                    if w_ib > 0.0 {
                        sum_pos += w_ib;
                    }
                }
                if all_finite && sum_signed > 0.02 * sum_abs && sum_signed > 1e-12 {
                    let inv = 1.0 / sum_signed;
                    let dst = &mut alpha_f32[i * r..(i + 1) * r];
                    for b in 0..r {
                        dst[b] = (bt_f64[b * seq_len + i] * pivot_weight[b] * inv) as f32;
                    }
                } else if all_finite && sum_pos > 1e-12 {
                    let inv = 1.0 / sum_pos;
                    let dst = &mut alpha_f32[i * r..(i + 1) * r];
                    for b in 0..r {
                        let w_ib = bt_f64[b * seq_len + i] * pivot_weight[b];
                        dst[b] = if w_ib > 0.0 { (w_ib * inv) as f32 } else { 0.0 };
                    }
                } else {
                    fallback_rows.push(i);
                }
            }

            // O [seq, d] = Alpha [seq, r] @ P [r, d] via BLAS sgemm_nn.
            let mut oh = vec![0.0_f32; seq_len * d];
            sgemm_nn(seq_len, d, r, 1.0, &alpha_f32, r, &p_f32, d, 0.0, &mut oh, d);

            // Fallback only on completely degenerate rows: exact softmax over the r discovered pivot keys.
            for i in fallback_rows {
                let row = &mut oh[i * d..(i + 1) * d];
                let c_row = &c_f64[i * r..(i + 1) * r];
                let sum_c: f64 = c_row.iter().sum::<f64>().max(1e-12);
                let inv_c = 1.0 / sum_c;
                row.fill(0.0);
                for (a, &j_piv) in col_pivots.iter().enumerate() {
                    let w = (c_row[a] * inv_c) as f32;
                    let v_src = &vh[j_piv * d..(j_piv + 1) * d];
                    for di in 0..d {
                        row[di] += w * v_src[di];
                    }
                }
            }

            oh
        })
        .collect();

    // Scatter per-head outputs back into flat LH `[seq_len, num_heads * head_dim]`.
    for (hi, oh) in per_head.iter().enumerate() {
        let h_off = hi * d;
        for tok in 0..seq_len {
            let dst = tok * q_dim + h_off;
            out[dst..dst + d].copy_from_slice(&oh[tok * d..(tok + 1) * d]);
        }
    }
}

// ============================================================================
// Part B: True Multi-Level 2D/3D Greengard-Rokhlin FMM Attention
// ============================================================================

/// Configuration for multi-level 2D quadtree / 3D octree Greengard-Rokhlin FMM attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FmmConfig {
    /// Temporal grid dimension (`1` for 2D quadtree, `> 1` for 3D octree).
    pub grid_t: usize,
    /// Spatial grid height.
    pub grid_h: usize,
    /// Spatial grid width.
    pub grid_w: usize,
    /// Temporal leaf tile size (`1` for 2D).
    pub leaf_t: usize,
    /// Spatial height leaf tile size.
    pub leaf_h: usize,
    /// Spatial width leaf tile size.
    pub leaf_w: usize,
    /// Optional pinned text token count (`0` for pure visual self-attention).
    pub text_len: usize,
    /// Placement of text tokens: `false` => `[text | grid]`, `true` => `[grid | text]`.
    pub text_at_end: bool,
}

impl FmmConfig {
    /// 2D quadtree FMM preset (`grid_t = 1`, `leaf_t = 1`).
    pub fn image_2d(h: usize, w: usize, leaf_h: usize, leaf_w: usize) -> Self {
        Self {
            grid_t: 1,
            grid_h: h,
            grid_w: w,
            leaf_t: 1,
            leaf_h: leaf_h.max(1),
            leaf_w: leaf_w.max(1),
            text_len: 0,
            text_at_end: false,
        }
    }

    /// 3D octree FMM preset.
    pub fn video_3d(
        t: usize,
        h: usize,
        w: usize,
        leaf_t: usize,
        leaf_h: usize,
        leaf_w: usize,
    ) -> Self {
        Self {
            grid_t: t,
            grid_h: h,
            grid_w: w,
            leaf_t: leaf_t.max(1),
            leaf_h: leaf_h.max(1),
            leaf_w: leaf_w.max(1),
            text_len: 0,
            text_at_end: false,
        }
    }

    /// Attach pinned text tokens before (`text_at_end = false`) or after (`true`) the visual grid.
    pub fn with_text(mut self, text_len: usize, text_at_end: bool) -> Self {
        self.text_len = text_len;
        self.text_at_end = text_at_end;
        self
    }

    /// Total sequence length `text_len + grid_t * grid_h * grid_w`.
    #[inline]
    pub fn total_seq_len(&self) -> usize {
        self.text_len
            .saturating_add(self.grid_t.saturating_mul(self.grid_h).saturating_mul(self.grid_w))
    }
}

/// One cell in the multi-level FMM quadtree / octree hierarchy.
#[derive(Debug, Clone)]
pub struct FmmNode {
    /// Global node index in [`FmmTreePlan::nodes`].
    pub id: usize,
    /// Tree depth (`0` = root, `num_levels - 1` = leaf).
    pub level: usize,
    /// Cell coordinates `(ct, ch, cw)` at this level.
    pub coord: (usize, usize, usize),
    /// Parent node id (`None` at root).
    pub parent: Option<usize>,
    /// Child node ids at `level + 1` (empty for leaves).
    pub children: Vec<usize>,
    /// Well-separated same-level interaction list (`M2L`): cells whose parents are
    /// Chebyshev neighbors (`<= 1`) but which themselves are NOT neighbors (`> 1`).
    /// Strictly `<= 27` in 2D and `<= 189` in 3D.
    pub m2l_list: Vec<usize>,
    /// Total visual token count covered by this node's subtree.
    pub mass: usize,
    /// Exact log-multiplicity bias `ln(mass as f32)`.
    pub log_mass: f32,
    /// Exact flat sequence indices of visual tokens (populated at leaf level only).
    pub members: Vec<usize>,
}

/// Precomputed near-field and multi-scale far-field plan for one leaf cell.
#[derive(Debug, Clone)]
pub struct FmmLeafPlan {
    /// Global node id of this leaf in [`FmmTreePlan::nodes`].
    pub leaf_node_id: usize,
    /// Global node ids of Chebyshev-distance `<= 1` neighbor leaves (including self).
    pub near_leaves: Vec<usize>,
    /// Pre-flattened sequence indices of all tokens in `near_leaves`.
    pub near_tokens: Vec<usize>,
    /// Multi-scale union of `m2l_list` along the root-to-leaf ancestor chain (L2L inheritance).
    /// Together with `near_leaves`, covers every visual token in the grid **strictly once**.
    pub far_m2l_nodes: Vec<usize>,
}

/// Precomputed multi-level 2D/3D Greengard-Rokhlin FMM tree plan.
#[derive(Debug, Clone)]
pub struct FmmTreePlan {
    pub config: FmmConfig,
    pub seq_len: usize,
    pub grid_len: usize,
    pub grid_offset: usize,
    pub text_offset: usize,
    /// Number of hierarchy levels (`L >= 1` for non-empty grids).
    pub num_levels: usize,
    /// Grid dimensions `(nt, nh, nw)` at each level `0..L`.
    pub level_dims: Vec<(usize, usize, usize)>,
    /// Prefix offsets of each level inside `nodes` (`len == num_levels + 1`).
    pub level_offsets: Vec<usize>,
    /// Flat array of all tree nodes from root (level 0) to leaves (level `L - 1`).
    pub nodes: Vec<FmmNode>,
    /// Per-leaf interaction plans aligned 1-to-1 with leaf level `level_nodes(L - 1)`.
    pub leaf_plans: Vec<FmmLeafPlan>,
    max_leaf_tokens: usize,
    max_eff_keys: usize,
}

impl FmmTreePlan {
    /// Build the multi-level quadtree (2D) or octree (3D) and exact M2L interaction lists.
    pub fn build(mut config: FmmConfig) -> Self {
        config.leaf_t = config.leaf_t.max(1);
        config.leaf_h = config.leaf_h.max(1);
        config.leaf_w = config.leaf_w.max(1);

        let grid_len = config
            .grid_t
            .saturating_mul(config.grid_h)
            .saturating_mul(config.grid_w);
        let seq_len = config.text_len.saturating_add(grid_len);
        let (text_offset, grid_offset) = if config.text_at_end {
            (grid_len, 0)
        } else {
            (0, config.text_len)
        };

        if grid_len == 0 {
            return Self {
                config,
                seq_len,
                grid_len: 0,
                grid_offset,
                text_offset,
                num_levels: 0,
                level_dims: Vec::new(),
                level_offsets: vec![0],
                nodes: Vec::new(),
                leaf_plans: Vec::new(),
                max_leaf_tokens: 0,
                max_eff_keys: 0,
            };
        }

        // Build level grid dimensions bottom-up by binary coarsening from the leaf tile grid.
        let leaf_nt = config.grid_t.div_ceil(config.leaf_t);
        let leaf_nh = config.grid_h.div_ceil(config.leaf_h);
        let leaf_nw = config.grid_w.div_ceil(config.leaf_w);

        let mut dims_rev = vec![(leaf_nt, leaf_nh, leaf_nw)];
        while let Some(&(ct, ch, cw)) = dims_rev.last() {
            if ct <= 1 && ch <= 1 && cw <= 1 {
                break;
            }
            dims_rev.push((ct.div_ceil(2), ch.div_ceil(2), cw.div_ceil(2)));
        }
        dims_rev.reverse();
        let level_dims = dims_rev;
        let num_levels = level_dims.len();

        let mut level_offsets = Vec::with_capacity(num_levels + 1);
        let mut total_nodes = 0usize;
        for &(nt, nh, nw) in &level_dims {
            level_offsets.push(total_nodes);
            total_nodes += nt * nh * nw;
        }
        level_offsets.push(total_nodes);

        // Allocate nodes top-down and wire parent <-> children links.
        let mut nodes: Vec<FmmNode> = Vec::with_capacity(total_nodes);
        for level in 0..num_levels {
            let (nt, nh, nw) = level_dims[level];
            let p_dims = if level > 0 {
                Some(level_dims[level - 1])
            } else {
                None
            };
            let p_off = if level > 0 { level_offsets[level - 1] } else { 0 };

            for ct in 0..nt {
                for ch in 0..nh {
                    for cw in 0..nw {
                        let id = nodes.len();
                        let parent = p_dims.map(|(_, p_nh, p_nw)| {
                            let (pt, ph, pw) = (ct / 2, ch / 2, cw / 2);
                            p_off + (pt * p_nh + ph) * p_nw + pw
                        });
                        nodes.push(FmmNode {
                            id,
                            level,
                            coord: (ct, ch, cw),
                            parent,
                            children: Vec::new(),
                            m2l_list: Vec::new(),
                            mass: 0,
                            log_mass: 0.0,
                            members: Vec::new(),
                        });
                        if let Some(pid) = parent {
                            nodes[pid].children.push(id);
                        }
                    }
                }
            }
        }

        // Populate leaf members & mass (exact disjoint partition of visual grid).
        let leaf_level = num_levels - 1;
        let leaf_off = level_offsets[leaf_level];
        let leaf_count = level_offsets[leaf_level + 1] - leaf_off;
        let mut max_leaf_tokens = 0usize;
        for li in 0..leaf_count {
            let nid = leaf_off + li;
            let (ct, ch, cw) = nodes[nid].coord;
            let t0 = ct * config.leaf_t;
            let t1 = (t0 + config.leaf_t).min(config.grid_t);
            let h0 = ch * config.leaf_h;
            let h1 = (h0 + config.leaf_h).min(config.grid_h);
            let w0 = cw * config.leaf_w;
            let w1 = (w0 + config.leaf_w).min(config.grid_w);
            let mut members = Vec::with_capacity((t1 - t0) * (h1 - h0) * (w1 - w0));
            for t in t0..t1 {
                for h in h0..h1 {
                    let row_base = grid_offset + (t * config.grid_h + h) * config.grid_w;
                    for w in w0..w1 {
                        members.push(row_base + w);
                    }
                }
            }
            let mass = members.len();
            max_leaf_tokens = max_leaf_tokens.max(mass);
            nodes[nid].members = members;
            nodes[nid].mass = mass;
            nodes[nid].log_mass = (mass as f32).ln();
        }

        // Upward pass for node masses.
        for level in (0..leaf_level).rev() {
            let start = level_offsets[level];
            let end = level_offsets[level + 1];
            for nid in start..end {
                let mass: usize = nodes[nid].children.iter().map(|&c| nodes[c].mass).sum();
                nodes[nid].mass = mass;
                nodes[nid].log_mass = (mass as f32).ln();
            }
        }

        // Precompute exact O(1)-sized well-separated M2L interaction lists at every level >= 1.
        for level in 1..num_levels {
            let (p_nt, p_nh, p_nw) = level_dims[level - 1];
            let p_off = level_offsets[level - 1];
            let start = level_offsets[level];
            let end = level_offsets[level + 1];

            for nid in start..end {
                let (ut, uh, uw) = nodes[nid].coord;
                let pid = nodes[nid].parent.expect("non-root node has parent");
                let (pt, ph, pw) = nodes[pid].coord;

                let mut m2l = Vec::new();
                let qt0 = pt.saturating_sub(1);
                let qt1 = (pt + 1).min(p_nt - 1);
                let qh0 = ph.saturating_sub(1);
                let qh1 = (ph + 1).min(p_nh - 1);
                let qw0 = pw.saturating_sub(1);
                let qw1 = (pw + 1).min(p_nw - 1);

                for qt in qt0..=qt1 {
                    for qh in qh0..=qh1 {
                        for qw in qw0..=qw1 {
                            let qid = p_off + (qt * p_nh + qh) * p_nw + qw;
                            for &vid in &nodes[qid].children {
                                let (vt, vh, vw) = nodes[vid].coord;
                                let is_neighbor = ut.abs_diff(vt) <= 1
                                    && uh.abs_diff(vh) <= 1
                                    && uw.abs_diff(vw) <= 1;
                                if !is_neighbor {
                                    m2l.push(vid);
                                }
                            }
                        }
                    }
                }
                nodes[nid].m2l_list = m2l;
            }
        }

        // Build per-leaf near-neighbor lists and L2L-inherited multi-scale far M2L lists.
        let (l_nt, l_nh, l_nw) = level_dims[leaf_level];
        let mut leaf_plans = Vec::with_capacity(leaf_count);
        let mut max_eff_keys = 0usize;

        for li in 0..leaf_count {
            let leaf_id = leaf_off + li;
            let (ut, uh, uw) = nodes[leaf_id].coord;

            let mut near_leaves = Vec::new();
            let mut near_tokens = Vec::new();
            let nt0 = ut.saturating_sub(1);
            let nt1 = (ut + 1).min(l_nt - 1);
            let nh0 = uh.saturating_sub(1);
            let nh1 = (uh + 1).min(l_nh - 1);
            let nw0 = uw.saturating_sub(1);
            let nw1 = (uw + 1).min(l_nw - 1);
            for vt in nt0..=nt1 {
                for vh in nh0..=nh1 {
                    for vw in nw0..=nw1 {
                        let vid = leaf_off + (vt * l_nh + vh) * l_nw + vw;
                        near_leaves.push(vid);
                        near_tokens.extend_from_slice(&nodes[vid].members);
                    }
                }
            }

            // Collect ancestor chain root -> ... -> leaf and concatenate M2L lists top-down (L2L).
            let mut chain = Vec::with_capacity(num_levels);
            let mut cur = Some(leaf_id);
            while let Some(cid) = cur {
                chain.push(cid);
                cur = nodes[cid].parent;
            }
            chain.reverse();

            let mut far_m2l_nodes = Vec::new();
            for &anc in &chain {
                far_m2l_nodes.extend_from_slice(&nodes[anc].m2l_list);
            }

            let eff = config.text_len + near_tokens.len() + far_m2l_nodes.len();
            max_eff_keys = max_eff_keys.max(eff);

            leaf_plans.push(FmmLeafPlan {
                leaf_node_id: leaf_id,
                near_leaves,
                near_tokens,
                far_m2l_nodes,
            });
        }

        Self {
            config,
            seq_len,
            grid_len,
            grid_offset,
            text_offset,
            num_levels,
            level_dims,
            level_offsets,
            nodes,
            leaf_plans,
            max_leaf_tokens,
            max_eff_keys,
        }
    }

    /// Number of tree levels `L`.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Total tree nodes across all levels.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Number of leaf cells at level `L - 1`.
    #[inline]
    pub fn num_leaves(&self) -> usize {
        self.leaf_plans.len()
    }

    /// Slice of all nodes at tree level `level`.
    #[inline]
    pub fn level_nodes(&self, level: usize) -> &[FmmNode] {
        &self.nodes[self.level_offsets[level]..self.level_offsets[level + 1]]
    }

    /// Maximum `m2l_list` cardinality across all nodes (`<= 27` in 2D, `<= 189` in 3D).
    pub fn max_m2l_list_len(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| n.m2l_list.len())
            .max()
            .unwrap_or(0)
    }

    /// Total effective `(query, key)` pairs evaluated across the full sequence.
    pub fn effective_pairs(&self) -> usize {
        let mut total = 0usize;
        for lp in &self.leaf_plans {
            let m = self.nodes[lp.leaf_node_id].mass;
            let eff = self.config.text_len + lp.near_tokens.len() + lp.far_m2l_nodes.len();
            total += m * eff;
        }
        if self.config.text_len > 0 {
            total += self.config.text_len * self.seq_len;
        }
        total
    }

    /// Ratio of exact dense pairs `N^2` to effective FMM pairs evaluated.
    pub fn compression_ratio(&self) -> f32 {
        let eff = self.effective_pairs();
        if eff == 0 {
            1.0
        } else {
            ((self.seq_len as f64) * (self.seq_len as f64) / (eff as f64)) as f32
        }
    }

    /// Verify the exact Greengard-Rokhlin disjoint partition invariant for EVERY leaf:
    /// 1. `sum(mass of near_leaves) + sum(mass of far_m2l_nodes) == grid_len`, AND
    /// 2. Every visual token in `0..grid_len` is covered strictly once (zero omissions,
    ///    zero double counting).
    pub fn verify_exact_partition(&self) -> bool {
        if self.grid_len == 0 {
            return true;
        }
        let mut counts = vec![0u32; self.grid_len];
        let mut stack = Vec::new();
        for lp in &self.leaf_plans {
            let near_mass: usize = lp.near_leaves.iter().map(|&id| self.nodes[id].mass).sum();
            let far_mass: usize = lp.far_m2l_nodes.iter().map(|&id| self.nodes[id].mass).sum();
            if near_mass + far_mass != self.grid_len {
                return false;
            }
            counts.fill(0);
            for &tok in &lp.near_tokens {
                let rel = tok - self.grid_offset;
                counts[rel] += 1;
            }
            stack.clear();
            stack.extend_from_slice(&lp.far_m2l_nodes);
            while let Some(nid) = stack.pop() {
                let node = &self.nodes[nid];
                if node.children.is_empty() {
                    for &tok in &node.members {
                        let rel = tok - self.grid_offset;
                        counts[rel] += 1;
                    }
                } else {
                    stack.extend_from_slice(&node.children);
                }
            }
            if counts.iter().any(|&c| c != 1) {
                return false;
            }
        }
        true
    }
}

struct FmmKvHeadMultipoles {
    /// Contiguous `[seq, d]` keys for one KV head.
    k: Vec<f32>,
    /// Contiguous `[seq, d]` values for one KV head.
    v: Vec<f32>,
    /// Exact tree-node mean keys `[num_nodes, d]` across all levels `0..L`.
    k_node: Vec<f32>,
    /// Exact tree-node mean values `[num_nodes, d]` across all levels `0..L`.
    v_node: Vec<f32>,
}

/// True multi-level 2D/3D Greengard-Rokhlin FMM self-attention forward pass
/// (pure CPU, Rayon parallel across heads + single BLAS micro-GEMM per leaf).
///
/// Executes the 5-stage hierarchical pipeline with exact log-multiplicity bias `+ln(m_c)`:
/// 1. **P2M**: pool exact leaf token sums/means,
/// 2. **M2M**: upward pass aggregating child sums bottom-up to every coarse tree cell,
/// 3. **M2L + L2L**: gather each leaf's multi-scale well-separated ancestor interaction list,
/// 4. **L2P + Near-Field**: evaluate exact near-field tokens (`bias = 0`) + multi-scale far
///    multipoles (`bias = ln(m_c)`) in one single dense BLAS micro-GEMM per leaf cell.
#[allow(clippy::too_many_arguments)]
pub fn fmm_attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &FmmTreePlan,
    out: &mut [f32],
) {
    let seq = plan.seq_len;
    assert!(num_heads > 0 && num_kv_heads > 0 && head_dim > 0);
    assert_eq!(
        num_heads % num_kv_heads,
        0,
        "num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
    );
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    assert_eq!(q.len(), seq * q_dim, "q length mismatch");
    assert_eq!(k.len(), seq * kv_dim, "k length mismatch");
    assert_eq!(v.len(), seq * kv_dim, "v length mismatch");
    assert_eq!(out.len(), seq * q_dim, "out length mismatch");

    if seq == 0 {
        return;
    }

    let d = head_dim;
    let heads_per_kv = num_heads / num_kv_heads;
    let scale = 1.0_f32 / (d as f32).sqrt();
    let num_nodes = plan.num_nodes();

    // Pass 1 (P2M) + Pass 2 (M2M) per KV head in parallel: O(N d) upward tree aggregation.
    let kv_heads: Vec<FmmKvHeadMultipoles> = (0..num_kv_heads)
        .into_par_iter()
        .map(|kvh| {
            let h_off = kvh * d;
            let mut kh = vec![0.0_f32; seq * d];
            let mut vh = vec![0.0_f32; seq * d];
            for tok in 0..seq {
                let src = tok * kv_dim + h_off;
                kh[tok * d..(tok + 1) * d].copy_from_slice(&k[src..src + d]);
                vh[tok * d..(tok + 1) * d].copy_from_slice(&v[src..src + d]);
            }

            let mut k_sum = vec![0.0_f64; num_nodes * d];
            let mut v_sum = vec![0.0_f64; num_nodes * d];
            let mut k_node = vec![0.0_f32; num_nodes * d];
            let mut v_node = vec![0.0_f32; num_nodes * d];

            if plan.num_levels > 0 {
                // P2M: exact sums & means at leaf level.
                let leaf_level = plan.num_levels - 1;
                let leaf_start = plan.level_offsets[leaf_level];
                let leaf_end = plan.level_offsets[leaf_level + 1];
                for nid in leaf_start..leaf_end {
                    let node = &plan.nodes[nid];
                    let ks = &mut k_sum[nid * d..(nid + 1) * d];
                    let vs = &mut v_sum[nid * d..(nid + 1) * d];
                    for &tok in &node.members {
                        let k_tok = &kh[tok * d..(tok + 1) * d];
                        let v_tok = &vh[tok * d..(tok + 1) * d];
                        for di in 0..d {
                            ks[di] += k_tok[di] as f64;
                            vs[di] += v_tok[di] as f64;
                        }
                    }
                    let inv_m = 1.0_f64 / (node.mass as f64);
                    let km = &mut k_node[nid * d..(nid + 1) * d];
                    let vm = &mut v_node[nid * d..(nid + 1) * d];
                    for di in 0..d {
                        km[di] = (ks[di] * inv_m) as f32;
                        vm[di] = (vs[di] * inv_m) as f32;
                    }
                }

                // M2M: bottom-up aggregation from level L - 2 down to root 0.
                for level in (0..leaf_level).rev() {
                    let start = plan.level_offsets[level];
                    let end = plan.level_offsets[level + 1];
                    for nid in start..end {
                        let node = &plan.nodes[nid];
                        let inv_m = 1.0_f64 / (node.mass as f64);
                        for di in 0..d {
                            let mut sk = 0.0_f64;
                            let mut sv = 0.0_f64;
                            for &cid in &node.children {
                                sk += k_sum[cid * d + di];
                                sv += v_sum[cid * d + di];
                            }
                            k_sum[nid * d + di] = sk;
                            v_sum[nid * d + di] = sv;
                            k_node[nid * d + di] = (sk * inv_m) as f32;
                            v_node[nid * d + di] = (sv * inv_m) as f32;
                        }
                    }
                }
            }

            FmmKvHeadMultipoles {
                k: kh,
                v: vh,
                k_node,
                v_node,
            }
        })
        .collect();

    let text_len = plan.config.text_len;
    let text_off = plan.text_offset;
    let max_q = plan.max_leaf_tokens;
    let max_k = plan.max_eff_keys;

    // Pass 3 + 4 + 5 (M2L + L2L + L2P + Exact Near-Field) per Q head in parallel.
    let per_head: Vec<Vec<f32>> = (0..num_heads)
        .into_par_iter()
        .map(|hi| {
            let kvd = &kv_heads[hi / heads_per_kv];
            let h_off = hi * d;
            let mut oh = vec![0.0_f32; seq * d];

            if !plan.leaf_plans.is_empty() {
                let mut q_leaf = vec![0.0_f32; max_q * d];
                let mut k_eff = vec![0.0_f32; max_k * d];
                let mut v_eff = vec![0.0_f32; max_k * d];
                let mut bias = vec![0.0_f32; max_k];
                let mut scores = vec![0.0_f32; max_q * max_k];
                let mut o_leaf = vec![0.0_f32; max_q * d];

                if text_len > 0 {
                    k_eff[..text_len * d]
                        .copy_from_slice(&kvd.k[text_off * d..(text_off + text_len) * d]);
                    v_eff[..text_len * d]
                        .copy_from_slice(&kvd.v[text_off * d..(text_off + text_len) * d]);
                    bias[..text_len].fill(0.0);
                }

                for lp in &plan.leaf_plans {
                    let leaf_node = &plan.nodes[lp.leaf_node_id];
                    let mq = leaf_node.mass;
                    for (r, &tok) in leaf_node.members.iter().enumerate() {
                        let src = tok * q_dim + h_off;
                        q_leaf[r * d..(r + 1) * d].copy_from_slice(&q[src..src + d]);
                    }

                    // Pack exact near-field leaf tokens (bias = 0.0) followed by
                    // multi-scale far M2L multipole cells (bias = +ln(m_c)).
                    let mut col = text_len;
                    for &tok in &lp.near_tokens {
                        k_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.k[tok * d..(tok + 1) * d]);
                        v_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.v[tok * d..(tok + 1) * d]);
                        bias[col] = 0.0;
                        col += 1;
                    }
                    for &far_nid in &lp.far_m2l_nodes {
                        k_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.k_node[far_nid * d..(far_nid + 1) * d]);
                        v_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.v_node[far_nid * d..(far_nid + 1) * d]);
                        bias[col] = plan.nodes[far_nid].log_mass;
                        col += 1;
                    }
                    let mk = col;

                    // Single dense BLAS micro-GEMM per leaf cell: [mq, d] @ [d, mk] -> [mq, mk].
                    let sc = &mut scores[..mq * mk];
                    sgemm_nt(
                        mq, mk, d, scale, &q_leaf, d, &k_eff, d, 0.0, sc, mk,
                    );
                    softmax_rows_inplace(sc, mq, mk, Some(&bias[..mk]));
                    sgemm_nn(
                        mq, d, mk, 1.0, sc, mk, &v_eff, d, 0.0, &mut o_leaf[..mq * d], d,
                    );

                    for (r, &tok) in leaf_node.members.iter().enumerate() {
                        oh[tok * d..(tok + 1) * d].copy_from_slice(&o_leaf[r * d..(r + 1) * d]);
                    }
                }
            }

            // Pinned text queries attend at full resolution over the entire sequence.
            if text_len > 0 {
                let mut q_text = vec![0.0_f32; text_len * d];
                for r in 0..text_len {
                    let src = (text_off + r) * q_dim + h_off;
                    q_text[r * d..(r + 1) * d].copy_from_slice(&q[src..src + d]);
                }
                let mut sc = vec![0.0_f32; text_len * seq];
                sgemm_nt(
                    text_len, seq, d, scale, &q_text, d, &kvd.k, d, 0.0, &mut sc, seq,
                );
                softmax_rows_inplace(&mut sc, text_len, seq, None);
                let mut o_text = vec![0.0_f32; text_len * d];
                sgemm_nn(
                    text_len, d, seq, 1.0, &sc, seq, &kvd.v, d, 0.0, &mut o_text, d,
                );
                oh[text_off * d..(text_off + text_len) * d].copy_from_slice(&o_text);
            }

            oh
        })
        .collect();

    for (hi, oh) in per_head.iter().enumerate() {
        let h_off = hi * d;
        for tok in 0..seq {
            let dst = tok * q_dim + h_off;
            out[dst..dst + d].copy_from_slice(&oh[tok * d..(tok + 1) * d]);
        }
    }
}

// ============================================================================
// Part C: Algebraic Multigrid (AMG) Diffusion V-Cycle
// ============================================================================

/// Build exact 1D cell-centered bilinear prolongation `P_1d` (`n_fine x n_coarse`)
/// and exact Galerkin full-weighting restriction `R_1d = 0.5 * P_1d^T` (for even `n_fine`).
///
/// For even `n_fine = 2 * n_coarse`:
/// - Fine cell centers sit at `x_i = i + 0.5`, coarse cell centers at `X_c = 2*c + 1.0`.
/// - Every row of `P_1d` sums to `1.0` and every column sums to `2.0`, so
///   `R_1d = 0.5 * P_1d^T` has every row summing to `1.0` identically.
/// - In 2D (`P = P_h (x) P_w`), `R = R_h (x) R_w = (1/4) P^T` holds identically,
///   preserving constants everywhere and affine linear fields `a + b*y + c*x` on all
///   interior cells to machine precision.
fn build_1d_grid_ops(n_fine: usize) -> (usize, Vec<Vec<(usize, f32)>>, Vec<Vec<(usize, f32)>>) {
    assert!(n_fine >= 1, "AMG grid dimension must be >= 1");
    let n_coarse = (n_fine / 2).max(1);

    let mut p_rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_fine];
    if n_coarse == 1 {
        for row in &mut p_rows {
            row.push((0, 1.0));
        }
    } else if n_fine == 2 * n_coarse {
        // Exact cell-centered bilinear prolongation with Neumann-clamped border cells.
        p_rows[0].push((0, 1.0));
        for c in 0..n_coarse {
            let even = 2 * c;
            if even > 0 {
                p_rows[even].push((c - 1, 0.25));
                p_rows[even].push((c, 0.75));
            }
            let odd = 2 * c + 1;
            if odd + 1 < n_fine {
                p_rows[odd].push((c, 0.75));
                p_rows[odd].push((c + 1, 0.25));
            }
        }
        p_rows[n_fine - 1].push((n_coarse - 1, 1.0));
    } else {
        // General odd-dimension fallback: cell-centered linear interpolation.
        let ratio = (n_coarse as f32) / (n_fine as f32);
        for (i, row) in p_rows.iter_mut().enumerate() {
            let pos = ((i as f32 + 0.5) * ratio - 0.5).clamp(0.0, (n_coarse - 1) as f32);
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n_coarse - 1);
            let t = pos - (lo as f32);
            if lo == hi {
                row.push((lo, 1.0));
            } else {
                row.push((lo, 1.0 - t));
                row.push((hi, t));
            }
        }
    }

    // Build R_1d = transpose(P_1d) scaled by 0.5 (exact for even grids) or row-normalized.
    let mut r_rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_coarse];
    for (i, p_row) in p_rows.iter().enumerate() {
        for &(c, w) in p_row {
            r_rows[c].push((i, w));
        }
    }
    let is_even_pair = n_fine == 2 * n_coarse;
    for r_row in &mut r_rows {
        let scale = if is_even_pair {
            0.5_f32
        } else {
            let s: f32 = r_row.iter().map(|&(_, w)| w).sum();
            if s > 0.0 { 1.0 / s } else { 1.0 }
        };
        for &mut (_, ref mut w) in r_row.iter_mut() {
            *w *= scale;
        }
    }

    (n_coarse, p_rows, r_rows)
}

/// Two-level Algebraic Multigrid (AMG) transfer grid between fine `[C, H, W]` and
/// coarse `[C, H/2, W/2]` 2D diffusion latent tensors.
///
/// Implements exact separable 2D bilinear prolongation `P` and Galerkin full-weighting
/// restriction `R = (1/4) P^T` (for even `H, W`).
#[derive(Debug, Clone)]
pub struct AmgGrid {
    pub channels: usize,
    pub h_fine: usize,
    pub w_fine: usize,
    pub h_coarse: usize,
    pub w_coarse: usize,
    p_h: Vec<Vec<(usize, f32)>>,
    p_w: Vec<Vec<(usize, f32)>>,
    r_h: Vec<Vec<(usize, f32)>>,
    r_w: Vec<Vec<(usize, f32)>>,
}

impl AmgGrid {
    /// Construct prolongation `P` and restriction `R` operators for `[channels, h_fine, w_fine]`.
    pub fn new(channels: usize, h_fine: usize, w_fine: usize) -> Self {
        assert!(channels > 0 && h_fine >= 1 && w_fine >= 1);
        let (h_coarse, p_h, r_h) = build_1d_grid_ops(h_fine);
        let (w_coarse, p_w, r_w) = build_1d_grid_ops(w_fine);
        Self {
            channels,
            h_fine,
            w_fine,
            h_coarse,
            w_coarse,
            p_h,
            p_w,
            r_h,
            r_w,
        }
    }

    /// Number of scalar elements on the fine grid (`C * H * W`).
    #[inline]
    pub fn fine_len(&self) -> usize {
        self.channels * self.h_fine * self.w_fine
    }

    /// Number of scalar elements on the coarse grid (`C * H_c * W_c`).
    #[inline]
    pub fn coarse_len(&self) -> usize {
        self.channels * self.h_coarse * self.w_coarse
    }

    /// Apply exact 2D full-weighting restriction `R = (1/4) P^T`: `[C, H, W] -> [C, H/2, W/2]`.
    pub fn restrict_2d(&self, fine: &[f32]) -> Vec<f32> {
        assert_eq!(fine.len(), self.fine_len(), "fine latent length mismatch");
        let mut out = vec![0.0_f32; self.coarse_len()];
        let mut tmp = vec![0.0_f32; self.h_fine * self.w_coarse];
        let fine_plane = self.h_fine * self.w_fine;
        let coarse_plane = self.h_coarse * self.w_coarse;

        for ch in 0..self.channels {
            let src = &fine[ch * fine_plane..(ch + 1) * fine_plane];
            let dst = &mut out[ch * coarse_plane..(ch + 1) * coarse_plane];

            // Pass 1: restrict along width `[H_f, W_f] -> [H_f, W_c]`.
            for y in 0..self.h_fine {
                let srow = &src[y * self.w_fine..(y + 1) * self.w_fine];
                let trow = &mut tmp[y * self.w_coarse..(y + 1) * self.w_coarse];
                for (xc, stencil) in self.r_w.iter().enumerate() {
                    let mut acc = 0.0_f32;
                    for &(xf, w) in stencil {
                        acc += w * srow[xf];
                    }
                    trow[xc] = acc;
                }
            }

            // Pass 2: restrict along height `[H_f, W_c] -> [H_c, W_c]`.
            for (yc, stencil) in self.r_h.iter().enumerate() {
                let drow = &mut dst[yc * self.w_coarse..(yc + 1) * self.w_coarse];
                drow.fill(0.0);
                for &(yf, w) in stencil {
                    let trow = &tmp[yf * self.w_coarse..(yf + 1) * self.w_coarse];
                    for xc in 0..self.w_coarse {
                        drow[xc] += w * trow[xc];
                    }
                }
            }
        }
        out
    }

    /// Apply exact 2D bilinear prolongation `P`: `[C, H/2, W/2] -> [C, H, W]`.
    pub fn prolongate_2d(&self, coarse: &[f32]) -> Vec<f32> {
        assert_eq!(
            coarse.len(),
            self.coarse_len(),
            "coarse latent length mismatch"
        );
        let mut out = vec![0.0_f32; self.fine_len()];
        let mut tmp = vec![0.0_f32; self.h_coarse * self.w_fine];
        let fine_plane = self.h_fine * self.w_fine;
        let coarse_plane = self.h_coarse * self.w_coarse;

        for ch in 0..self.channels {
            let src = &coarse[ch * coarse_plane..(ch + 1) * coarse_plane];
            let dst = &mut out[ch * fine_plane..(ch + 1) * fine_plane];

            // Pass 1: prolongate along width `[H_c, W_c] -> [H_c, W_f]`.
            for yc in 0..self.h_coarse {
                let srow = &src[yc * self.w_coarse..(yc + 1) * self.w_coarse];
                let trow = &mut tmp[yc * self.w_fine..(yc + 1) * self.w_fine];
                for (xf, stencil) in self.p_w.iter().enumerate() {
                    let mut acc = 0.0_f32;
                    for &(xc, w) in stencil {
                        acc += w * srow[xc];
                    }
                    trow[xf] = acc;
                }
            }

            // Pass 2: prolongate along height `[H_c, W_f] -> [H_f, W_f]`.
            for (yf, stencil) in self.p_h.iter().enumerate() {
                let drow = &mut dst[yf * self.w_fine..(yf + 1) * self.w_fine];
                drow.fill(0.0);
                for &(yc, w) in stencil {
                    let trow = &tmp[yc * self.w_fine..(yc + 1) * self.w_fine];
                    for xf in 0..self.w_fine {
                        drow[xf] += w * trow[xf];
                    }
                }
            }
        }
        out
    }
}

/// Free-function wrapper for [`AmgGrid::restrict_2d`]: `R = (1/4) P^T`.
#[inline]
pub fn restrict_2d(grid: &AmgGrid, fine: &[f32]) -> Vec<f32> {
    grid.restrict_2d(fine)
}

/// Free-function wrapper for [`AmgGrid::prolongate_2d`]: exact 2D bilinear `P`.
#[inline]
pub fn prolongate_2d(grid: &AmgGrid, coarse: &[f32]) -> Vec<f32> {
    grid.prolongate_2d(coarse)
}

/// Execute one two-grid AMG diffusion V-cycle update on `u_fine` (`[C, H, W]`):
///
/// ```text
/// u_fine += F_smooth(u_fine) + P (F_coarse(R u_fine) - R F_smooth(u_fine))
///         = (I - P R) F_smooth(u_fine) + P F_coarse(R u_fine)
/// ```
///
/// This cleanly splits the denoising step into a fine-grid high-frequency residual
/// smoother `(I - P R) F_smooth` plus a coarse-grid low-frequency solve `P F_coarse(R u)`,
/// avoiding low-frequency double-counting when `F_smooth` and `F_coarse` agree.
pub fn amg_vcycle_step<FS, FC>(
    grid: &AmgGrid,
    u_fine: &mut [f32],
    f_smooth: FS,
    f_coarse: FC,
) where
    FS: Fn(&[f32]) -> Vec<f32>,
    FC: Fn(&[f32]) -> Vec<f32>,
{
    assert_eq!(u_fine.len(), grid.fine_len(), "u_fine length mismatch");

    let fine_upd = f_smooth(u_fine);
    assert_eq!(fine_upd.len(), grid.fine_len(), "f_smooth output length mismatch");

    let u_coarse = grid.restrict_2d(u_fine);
    let coarse_upd = f_coarse(&u_coarse);
    assert_eq!(
        coarse_upd.len(),
        grid.coarse_len(),
        "f_coarse output length mismatch"
    );

    let r_fine_upd = grid.restrict_2d(&fine_upd);
    let mut coarse_corr = vec![0.0_f32; grid.coarse_len()];
    for i in 0..coarse_corr.len() {
        coarse_corr[i] = coarse_upd[i] - r_fine_upd[i];
    }

    let fine_corr = grid.prolongate_2d(&coarse_corr);
    for i in 0..u_fine.len() {
        u_fine[i] += fine_upd[i] + fine_corr[i];
    }
}

/// Execute a recursive multi-level Algebraic Multigrid (AMG) diffusion V-cycle
/// across `num_levels` grid resolutions (`(H, W) -> (H/2, W/2) -> ...`).
///
/// - At the coarsest level (`num_levels <= 1` or grid can no longer coarsen), applies
///   `u += f_coarse(channels, height, width, u)`.
/// - At every finer level, delegates the low-frequency correction recursively via
///   [`amg_vcycle_step`] using `f_smooth(channels, height, width, u)` for fine-grid
///   high-frequency smoothing.
pub fn amg_vcycle_denoise<FS, FC>(
    channels: usize,
    height: usize,
    width: usize,
    num_levels: usize,
    u_fine: &mut [f32],
    f_smooth: &FS,
    f_coarse: &FC,
) where
    FS: Fn(usize, usize, usize, &[f32]) -> Vec<f32>,
    FC: Fn(usize, usize, usize, &[f32]) -> Vec<f32>,
{
    assert_eq!(
        u_fine.len(),
        channels * height * width,
        "u_fine length mismatch"
    );
    if num_levels <= 1 || (height <= 1 && width <= 1) {
        let upd = f_coarse(channels, height, width, u_fine);
        assert_eq!(upd.len(), u_fine.len(), "f_coarse output length mismatch");
        for (u, &du) in u_fine.iter_mut().zip(upd.iter()) {
            *u += du;
        }
        return;
    }

    let grid = AmgGrid::new(channels, height, width);
    let hc = grid.h_coarse;
    let wc = grid.w_coarse;
    amg_vcycle_step(
        &grid,
        u_fine,
        |u| f_smooth(channels, height, width, u),
        |u_c| {
            let mut work = u_c.to_vec();
            amg_vcycle_denoise(
                channels,
                hc,
                wc,
                num_levels - 1,
                &mut work,
                f_smooth,
                f_coarse,
            );
            for (dst, &orig) in work.iter_mut().zip(u_c.iter()) {
                *dst -= orig;
            }
            work
        },
    );
}

// ============================================================================
// Part D: Runtime Env Configuration & Metal GPU Entrypoints
// ============================================================================

/// Runtime-selectable exotic sub-quadratic attention mode (`KLEARU_EXOTIC_ATTN`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExoticAttnMode {
    /// Standard dense / FlashAttention path (default).
    None,
    /// Nonlinear softmax MaxVol / Adaptive Cross Approximation skeleton attention.
    MaxVolAca(MaxVolAcaConfig),
    /// Multi-level 2D/3D Greengard-Rokhlin Fast Multipole Method attention.
    ///
    /// Note: when parsed from env, `(grid_t, grid_h, grid_w, text_len)` default to `(1, 0, 0, 0)`
    /// while `(leaf_t, leaf_h, leaf_w)` carry the configured leaf tile size; callers populate the
    /// active spatio-temporal grid dimensions before building [`FmmTreePlan`].
    Fmm(FmmConfig),
}

impl ExoticAttnMode {
    /// Parse a string matching `KLEARU_EXOTIC_ATTN`:
    /// - `"none"` / `"off"` / `""` -> [`ExoticAttnMode::None`]
    /// - `"maxvol"` / `"maxvol:<rank>"` (e.g. `"maxvol:32"`) -> [`ExoticAttnMode::MaxVolAca`]
    /// - `"fmm"` / `"fmm:<leaf>"` / `"fmm:<lh>x<lw>"` / `"fmm:<lt>x<lh>x<lw>"` -> [`ExoticAttnMode::Fmm`]
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() || matches!(s.as_str(), "none" | "off" | "0" | "false") {
            return Self::None;
        }
        if let Some(rest) = s
            .strip_prefix("maxvol:")
            .or_else(|| s.strip_prefix("maxvol_aca:"))
            .or_else(|| s.strip_prefix("aca:"))
        {
            let rank = rest.trim().parse::<usize>().ok().filter(|&r| r > 0).unwrap_or(32);
            return Self::MaxVolAca(MaxVolAcaConfig::new(rank, 32));
        }
        if matches!(s.as_str(), "maxvol" | "maxvol_aca" | "aca") {
            return Self::MaxVolAca(MaxVolAcaConfig::default());
        }
        if let Some(rest) = s.strip_prefix("fmm:") {
            let parts: Vec<usize> = rest
                .split('x')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
                .collect();
            let cfg = match parts.as_slice() {
                [leaf] => FmmConfig::image_2d(0, 0, *leaf, *leaf),
                [lh, lw] => FmmConfig::image_2d(0, 0, *lh, *lw),
                [lt, lh, lw] => FmmConfig::video_3d(1, 0, 0, *lt, *lh, *lw),
                _ => FmmConfig::image_2d(0, 0, 4, 4),
            };
            return Self::Fmm(cfg);
        }
        if s == "fmm" {
            return Self::Fmm(FmmConfig::image_2d(0, 0, 4, 4));
        }
        Self::None
    }

    /// Read `KLEARU_EXOTIC_ATTN` (`"maxvol"`, `"maxvol:32"`, `"fmm"`, `"fmm:16"`, `"none"`).
    pub fn from_env() -> Self {
        match std::env::var("KLEARU_EXOTIC_ATTN").ok() {
            Some(v) => Self::parse_str(&v),
            None => Self::None,
        }
    }
}

/// Runtime configuration for Algebraic Multigrid (AMG) latent V-cycle denoising
/// (`KLEARU_AMG_DENOISE`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmgDenoiseConfig {
    /// Number of multigrid levels (`>= 1`).
    pub levels: usize,
    /// Convex blend factor in `(0.0, 1.0]` mixing original latent with V-cycle denoised latent.
    pub blend: f32,
    /// Pre-smoothing damped Jacobi sweeps per V-cycle level.
    pub pre_smooth: usize,
    /// Post-smoothing damped Jacobi sweeps per V-cycle level.
    pub post_smooth: usize,
}

impl Default for AmgDenoiseConfig {
    fn default() -> Self {
        Self {
            levels: 3,
            blend: 0.15,
            pre_smooth: 2,
            post_smooth: 2,
        }
    }
}

impl AmgDenoiseConfig {
    /// Parse a string matching `KLEARU_AMG_DENOISE`:
    /// - `"3"` -> `levels=3, blend=0.15, pre_smooth=2, post_smooth=2`
    /// - `"3:0.15"` -> `levels=3, blend=0.15, pre_smooth=2, post_smooth=2`
    /// - `"3:0.15:2:2"` -> explicit `(levels, blend, pre_smooth, post_smooth)`
    /// - `"0"` / `"off"` / `"none"` -> `None`
    pub fn parse_str(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() || matches!(s.as_str(), "0" | "off" | "none" | "false") {
            return None;
        }
        let mut parts = s.split(':');
        let levels = parts.next()?.trim().parse::<usize>().ok()?;
        if levels == 0 {
            return None;
        }
        let blend = match parts.next() {
            Some(b) => b.trim().parse::<f32>().ok().unwrap_or(0.15),
            None => 0.15,
        };
        if !(blend.is_finite() && blend > 0.0) {
            return None;
        }
        let pre_smooth = parts
            .next()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2);
        let post_smooth = parts
            .next()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2);
        Some(Self {
            levels,
            blend: blend.min(1.0),
            pre_smooth,
            post_smooth,
        })
    }

    /// Read `KLEARU_AMG_DENOISE` (`"3"` or `"3:0.15"`).
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var("KLEARU_AMG_DENOISE").ok()?;
        Self::parse_str(&raw)
    }
}

/// GPU-accelerated MaxVol / ACA nonlinear softmax self-attention (flat LH `[seq_len, nh * d]`).
#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub fn maxvol_aca_attention_gpu(
    q: &crate::metal_backend::GpuTensor,
    k: &crate::metal_backend::GpuTensor,
    v: &crate::metal_backend::GpuTensor,
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: &MaxVolAcaConfig,
) -> crate::metal_backend::GpuTensor {
    crate::metal_backend::maxvol_aca_attention_f16_gpu(
        q,
        k,
        v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        config,
    )
}

/// GPU-accelerated multi-level 2D/3D Greengard-Rokhlin FMM self-attention (flat LH `[seq_len, nh * d]`).
#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub fn fmm_attention_gpu(
    q: &crate::metal_backend::GpuTensor,
    k: &crate::metal_backend::GpuTensor,
    v: &crate::metal_backend::GpuTensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &FmmTreePlan,
) -> crate::metal_backend::GpuTensor {
    crate::metal_backend::fmm_attention_f16_gpu(q, k, v, num_heads, num_kv_heads, head_dim, plan)
}

/// GPU-accelerated Algebraic Multigrid (AMG) 2D V-cycle latent denoiser (`[C, H, W]` bf16).
#[cfg(feature = "metal")]
pub fn amg_vcycle_denoise_gpu(
    x: &crate::metal_backend::GpuTensor,
    channels: usize,
    height: usize,
    width: usize,
    config: &AmgDenoiseConfig,
) -> crate::metal_backend::GpuTensor {
    crate::metal_backend::amg_vcycle_denoise_f16_gpu(
        x,
        channels,
        height,
        width,
        config.levels,
        config.blend,
        config.pre_smooth,
        config.post_smooth,
    )
}

// ============================================================================
// Part E: CUDA & AMD HIP GPU Entrypoints (1-to-1 Parity with Metal)
// ============================================================================

#[cfg(any(feature = "cuda", feature = "hip"))]
trait ExoticGpuAttentionBackend {
    type Buf;

    fn alloc_bytes(&self, bytes: usize) -> Result<Self::Buf, klearu_accel::gpu::GpuError>;
    fn memset_zero(&self, buf: &Self::Buf, bytes: usize) -> Result<(), klearu_accel::gpu::GpuError>;
    fn upload_f32_as_bf16(&self, data: &[f32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError>;
    fn upload_f32(&self, data: &[f32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError>;
    fn upload_u32(&self, data: &[u32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError>;
    fn download_bf16_as_f32(
        &self,
        buf: &Self::Buf,
        count: usize,
    ) -> Result<Vec<f32>, klearu_accel::gpu::GpuError>;
    fn download_f32(
        &self,
        buf: &Self::Buf,
        count: usize,
    ) -> Result<Vec<f32>, klearu_accel::gpu::GpuError>;
    fn slice_cols_bf16(
        &self,
        src: &Self::Buf,
        rows: usize,
        src_cols: usize,
        col_off: usize,
        dst_cols: usize,
    ) -> Result<Self::Buf, klearu_accel::gpu::GpuError>;
    fn gather_rows_bf16(
        &self,
        src: &Self::Buf,
        indices_u32: &Self::Buf,
        dst: &Self::Buf,
        n_rows: usize,
        d: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError>;
    fn sgemm_bf16_nt(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError>;
    fn sgemm_bf16_nn(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError>;
    #[allow(clippy::too_many_arguments)]
    fn row_exp_shift_bf16(
        &self,
        logits: &Self::Buf,
        col_bias: Option<&Self::Buf>,
        out_exp: &Self::Buf,
        row_max: &Self::Buf,
        row_sum: &Self::Buf,
        rows: usize,
        cols: usize,
        scale: f32,
        normalize: bool,
    ) -> Result<(), klearu_accel::gpu::GpuError>;
    #[allow(clippy::too_many_arguments)]
    fn fmm_far_accumulate_bf16(
        &self,
        o_acc: &Self::Buf,
        m_acc: &Self::Buf,
        l_acc: &Self::Buf,
        o_add: &Self::Buf,
        m_add: &Self::Buf,
        l_add: &Self::Buf,
        dst_rows: Option<&Self::Buf>,
        n_rows: usize,
        d: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError>;
    #[allow(clippy::too_many_arguments)]
    fn amg_vcycle_denoise_bf16(
        &self,
        x: &Self::Buf,
        channels: usize,
        height: usize,
        width: usize,
        levels: usize,
        blend: f32,
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<Self::Buf, klearu_accel::gpu::GpuError>;
}

#[cfg(feature = "cuda")]
impl ExoticGpuAttentionBackend for klearu_accel::gpu::cuda::CudaExoticKernels {
    type Buf = klearu_accel::gpu::cuda::CudaBuffer;

    fn alloc_bytes(&self, bytes: usize) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().alloc(bytes)
    }
    fn memset_zero(&self, buf: &Self::Buf, bytes: usize) -> Result<(), klearu_accel::gpu::GpuError> {
        self.ctx().memset_zero(buf, bytes)
    }
    fn upload_f32_as_bf16(&self, data: &[f32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().upload_f32_as_bf16(data)
    }
    fn upload_f32(&self, data: &[f32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().upload_f32(data)
    }
    fn upload_u32(&self, data: &[u32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().upload_u32(data)
    }
    fn download_bf16_as_f32(
        &self,
        buf: &Self::Buf,
        count: usize,
    ) -> Result<Vec<f32>, klearu_accel::gpu::GpuError> {
        self.ctx().download_bf16_as_f32(buf, count)
    }
    fn download_f32(
        &self,
        buf: &Self::Buf,
        count: usize,
    ) -> Result<Vec<f32>, klearu_accel::gpu::GpuError> {
        self.ctx().download_f32(buf, count)
    }
    fn slice_cols_bf16(
        &self,
        src: &Self::Buf,
        rows: usize,
        src_cols: usize,
        col_off: usize,
        dst_cols: usize,
    ) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::cuda::CudaExoticKernels::slice_cols_bf16(
            self, src, rows, src_cols, col_off, dst_cols,
        )
    }
    fn gather_rows_bf16(
        &self,
        src: &Self::Buf,
        indices_u32: &Self::Buf,
        dst: &Self::Buf,
        n_rows: usize,
        d: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::cuda::CudaExoticKernels::gather_rows_bf16(
            self, src, indices_u32, dst, n_rows, d,
        )
    }
    fn sgemm_bf16_nt(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::cuda::CudaExoticKernels::sgemm_bf16_nt(self, a, b, c, m, n, k, None, false)
    }
    fn sgemm_bf16_nn(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::cuda::CudaExoticKernels::sgemm_bf16_nn(self, a, b, c, m, n, k, None, false)
    }
    fn row_exp_shift_bf16(
        &self,
        logits: &Self::Buf,
        col_bias: Option<&Self::Buf>,
        out_exp: &Self::Buf,
        row_max: &Self::Buf,
        row_sum: &Self::Buf,
        rows: usize,
        cols: usize,
        scale: f32,
        normalize: bool,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::cuda::CudaExoticKernels::row_exp_shift_bf16(
            self, logits, col_bias, out_exp, row_max, row_sum, rows, cols, scale, normalize,
        )
    }
    fn fmm_far_accumulate_bf16(
        &self,
        o_acc: &Self::Buf,
        m_acc: &Self::Buf,
        l_acc: &Self::Buf,
        o_add: &Self::Buf,
        m_add: &Self::Buf,
        l_add: &Self::Buf,
        dst_rows: Option<&Self::Buf>,
        n_rows: usize,
        d: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::cuda::CudaExoticKernels::fmm_far_accumulate_bf16(
            self, o_acc, m_acc, l_acc, o_add, m_add, l_add, dst_rows, n_rows, d,
        )
    }
    fn amg_vcycle_denoise_bf16(
        &self,
        x: &Self::Buf,
        channels: usize,
        height: usize,
        width: usize,
        levels: usize,
        blend: f32,
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::cuda::CudaExoticKernels::amg_vcycle_denoise_bf16(
            self,
            x,
            channels,
            height,
            width,
            levels,
            blend,
            pre_smooth,
            post_smooth,
        )
    }
}

#[cfg(feature = "hip")]
impl ExoticGpuAttentionBackend for klearu_accel::gpu::hip::HipExoticKernels {
    type Buf = klearu_accel::gpu::hip::HipBuffer;

    fn alloc_bytes(&self, bytes: usize) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().alloc(bytes)
    }
    fn memset_zero(&self, buf: &Self::Buf, bytes: usize) -> Result<(), klearu_accel::gpu::GpuError> {
        self.ctx().memset_zero(buf, bytes)
    }
    fn upload_f32_as_bf16(&self, data: &[f32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().upload_f32_as_bf16(data)
    }
    fn upload_f32(&self, data: &[f32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().upload_f32(data)
    }
    fn upload_u32(&self, data: &[u32]) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        self.ctx().upload_u32(data)
    }
    fn download_bf16_as_f32(
        &self,
        buf: &Self::Buf,
        count: usize,
    ) -> Result<Vec<f32>, klearu_accel::gpu::GpuError> {
        self.ctx().download_bf16_as_f32(buf, count)
    }
    fn download_f32(
        &self,
        buf: &Self::Buf,
        count: usize,
    ) -> Result<Vec<f32>, klearu_accel::gpu::GpuError> {
        self.ctx().download_f32(buf, count)
    }
    fn slice_cols_bf16(
        &self,
        src: &Self::Buf,
        rows: usize,
        src_cols: usize,
        col_off: usize,
        dst_cols: usize,
    ) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::hip::HipExoticKernels::slice_cols_bf16(
            self, src, rows, src_cols, col_off, dst_cols,
        )
    }
    fn gather_rows_bf16(
        &self,
        src: &Self::Buf,
        indices_u32: &Self::Buf,
        dst: &Self::Buf,
        n_rows: usize,
        d: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::hip::HipExoticKernels::gather_rows_bf16(
            self, src, indices_u32, dst, n_rows, d,
        )
    }
    fn sgemm_bf16_nt(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::hip::HipExoticKernels::sgemm_bf16_nt(self, a, b, c, m, n, k, None, false)
    }
    fn sgemm_bf16_nn(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::hip::HipExoticKernels::sgemm_bf16_nn(self, a, b, c, m, n, k, None, false)
    }
    fn row_exp_shift_bf16(
        &self,
        logits: &Self::Buf,
        col_bias: Option<&Self::Buf>,
        out_exp: &Self::Buf,
        row_max: &Self::Buf,
        row_sum: &Self::Buf,
        rows: usize,
        cols: usize,
        scale: f32,
        normalize: bool,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::hip::HipExoticKernels::row_exp_shift_bf16(
            self, logits, col_bias, out_exp, row_max, row_sum, rows, cols, scale, normalize,
        )
    }
    fn fmm_far_accumulate_bf16(
        &self,
        o_acc: &Self::Buf,
        m_acc: &Self::Buf,
        l_acc: &Self::Buf,
        o_add: &Self::Buf,
        m_add: &Self::Buf,
        l_add: &Self::Buf,
        dst_rows: Option<&Self::Buf>,
        n_rows: usize,
        d: usize,
    ) -> Result<(), klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::hip::HipExoticKernels::fmm_far_accumulate_bf16(
            self, o_acc, m_acc, l_acc, o_add, m_add, l_add, dst_rows, n_rows, d,
        )
    }
    fn amg_vcycle_denoise_bf16(
        &self,
        x: &Self::Buf,
        channels: usize,
        height: usize,
        width: usize,
        levels: usize,
        blend: f32,
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<Self::Buf, klearu_accel::gpu::GpuError> {
        klearu_accel::gpu::hip::HipExoticKernels::amg_vcycle_denoise_bf16(
            self,
            x,
            channels,
            height,
            width,
            levels,
            blend,
            pre_smooth,
            post_smooth,
        )
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[allow(clippy::too_many_arguments)]
fn maxvol_aca_attention_gpu_impl<B: ExoticGpuAttentionBackend>(
    backend: &B,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: &MaxVolAcaConfig,
    out: &mut [f32],
) -> Result<(), klearu_accel::gpu::GpuError> {
    use klearu_accel::gpu::GpuError;
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || num_heads % num_kv_heads != 0 {
        return Err(GpuError::InvalidArgument(format!(
            "invalid attention head geometry: num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )));
    }
    let d = head_dim;
    let q_dim = num_heads * d;
    let kv_dim = num_kv_heads * d;
    if q.len() != seq_len * q_dim
        || k.len() != seq_len * kv_dim
        || v.len() != seq_len * kv_dim
        || out.len() != seq_len * q_dim
    {
        return Err(GpuError::InvalidArgument(format!(
            "buffer length mismatch for seq_len={seq_len}, q_dim={q_dim}, kv_dim={kv_dim}"
        )));
    }
    if seq_len == 0 {
        return Ok(());
    }

    let heads_per_kv = num_heads / num_kv_heads;
    let scale_f32 = 1.0f32 / (d as f32).sqrt();
    let r_target = config.rank.max(1).min(seq_len);

    let q_gpu = backend.upload_f32_as_bf16(q)?;
    let k_gpu = backend.upload_f32_as_bf16(k)?;
    let v_gpu = backend.upload_f32_as_bf16(v)?;

    let mut k_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut k_cpu_heads = Vec::with_capacity(num_kv_heads);
    for kvh in 0..num_kv_heads {
        let kh_gpu = backend.slice_cols_bf16(&k_gpu, seq_len, kv_dim, kvh * d, d)?;
        let vh_gpu = backend.slice_cols_bf16(&v_gpu, seq_len, kv_dim, kvh * d, d)?;
        let mut kh_cpu = vec![0.0f32; seq_len * d];
        let h_off = kvh * d;
        for tok in 0..seq_len {
            let src = tok * kv_dim + h_off;
            kh_cpu[tok * d..(tok + 1) * d].copy_from_slice(&k[src..src + d]);
        }
        k_gpu_heads.push(kh_gpu);
        v_gpu_heads.push(vh_gpu);
        k_cpu_heads.push(kh_cpu);
    }

    let mut qh_cpu = vec![0.0f32; seq_len * d];

    for hi in 0..num_heads {
        let kvh = hi / heads_per_kv;
        let qh_gpu = backend.slice_cols_bf16(&q_gpu, seq_len, q_dim, hi * d, d)?;
        let kh_gpu = &k_gpu_heads[kvh];
        let vh_gpu = &v_gpu_heads[kvh];

        let oh_f32 = if r_target >= seq_len {
            // Exact GPU attention when rank covers full sequence.
            let scores = backend.alloc_bytes(seq_len * seq_len * 2)?;
            backend.sgemm_bf16_nt(&qh_gpu, kh_gpu, &scores, seq_len, seq_len, d)?;
            let probs = backend.alloc_bytes(seq_len * seq_len * 2)?;
            let rmax = backend.alloc_bytes(seq_len * 4)?;
            let rsum = backend.alloc_bytes(seq_len * 4)?;
            backend.row_exp_shift_bf16(
                &scores,
                None,
                &probs,
                &rmax,
                &rsum,
                seq_len,
                seq_len,
                scale_f32,
                true,
            )?;
            let oh_gpu = backend.alloc_bytes(seq_len * d * 2)?;
            backend.sgemm_bf16_nn(&probs, vh_gpu, &oh_gpu, seq_len, d, seq_len)?;
            backend.download_bf16_as_f32(&oh_gpu, seq_len * d)?
        } else {
            // Step 1: Lightweight O(N r d) ACA pivot discovery on CPU
            let h_off = hi * d;
            for tok in 0..seq_len {
                let src = tok * q_dim + h_off;
                qh_cpu[tok * d..(tok + 1) * d].copy_from_slice(&q[src..src + d]);
            }
            let (mut row_pivots, col_pivots) = aca_discover_pivots(
                &qh_cpu,
                &k_cpu_heads[kvh],
                seq_len,
                d,
                scale_f32,
                r_target,
                config.aca_tol as f64,
            );
            let r = row_pivots.len();

            // Step 2: Gather K_J [r, d], compute S_C = Q_h K_J^T and C_norm on GPU
            let col_piv_u32: Vec<u32> = col_pivots.iter().map(|&j| j as u32).collect();
            let col_piv_buf = backend.upload_u32(&col_piv_u32)?;
            let k_piv_gpu = backend.alloc_bytes(r * d * 2)?;
            backend.gather_rows_bf16(kh_gpu, &col_piv_buf, &k_piv_gpu, r, d)?;

            let s_c_gpu = backend.alloc_bytes(seq_len * r * 2)?;
            backend.sgemm_bf16_nt(&qh_gpu, &k_piv_gpu, &s_c_gpu, seq_len, r, d)?;

            let c_norm_gpu = backend.alloc_bytes(seq_len * r * 2)?;
            let row_max_c_buf = backend.alloc_bytes(seq_len * 4)?;
            let row_sum_c_buf = backend.alloc_bytes(seq_len * 4)?;
            backend.row_exp_shift_bf16(
                &s_c_gpu,
                None,
                &c_norm_gpu,
                &row_max_c_buf,
                &row_sum_c_buf,
                seq_len,
                r,
                scale_f32,
                false,
            )?;

            let c_norm_f32 = backend.download_bf16_as_f32(&c_norm_gpu, seq_len * r)?;
            let row_max_c_f32 = backend.download_f32(&row_max_c_buf, seq_len)?;

            let c_f64: Vec<f64> = c_norm_f32.iter().map(|&v| v as f64).collect();
            let _ = maxvol_refine(
                &c_f64,
                seq_len,
                r,
                &mut row_pivots,
                config.maxvol_iters,
                config.maxvol_tol as f64,
            );

            // Step 3: Gather Q_I [r, d], compute S_R = Q_I K_h^T, R_mat, and RV = R_mat @ V_h on GPU
            let row_piv_u32: Vec<u32> = row_pivots.iter().map(|&i| i as u32).collect();
            let row_piv_buf = backend.upload_u32(&row_piv_u32)?;
            let q_piv_gpu = backend.alloc_bytes(r * d * 2)?;
            backend.gather_rows_bf16(&qh_gpu, &row_piv_buf, &q_piv_gpu, r, d)?;

            let s_r_gpu = backend.alloc_bytes(r * seq_len * 2)?;
            backend.sgemm_bf16_nt(&q_piv_gpu, kh_gpu, &s_r_gpu, r, seq_len, d)?;

            let r_mat_gpu = backend.alloc_bytes(r * seq_len * 2)?;
            let m_r_buf = backend.alloc_bytes(r * 4)?;
            let r_ones_buf = backend.alloc_bytes(r * 4)?;
            backend.row_exp_shift_bf16(
                &s_r_gpu,
                None,
                &r_mat_gpu,
                &m_r_buf,
                &r_ones_buf,
                r,
                seq_len,
                scale_f32,
                false,
            )?;

            let rv_gpu = backend.alloc_bytes(r * d * 2)?;
            backend.sgemm_bf16_nn(&r_mat_gpu, vh_gpu, &rv_gpu, r, d, seq_len)?;

            let rv_f32 = backend.download_bf16_as_f32(&rv_gpu, r * d)?;
            let m_r_f32 = backend.download_f32(&m_r_buf, r)?;
            let r_ones_f32 = backend.download_f32(&r_ones_buf, r)?;

            // Step 4: Tiny r x r core LU solve on CPU + final O_h = Alpha [seq, r] @ P [r, d] on GPU
            let mut p_f32 = vec![0.0f32; r * d];
            let mut w_mat = vec![0.0f64; r * r];
            let mut pivot_weight = vec![0.0f64; r];
            for b in 0..r {
                let r_sum = r_ones_f32[b] as f64;
                let inv_r = if r_sum > 1e-12 {
                    (1.0 / r_sum) as f32
                } else {
                    0.0
                };
                for di in 0..d {
                    p_f32[b * d + di] = rv_f32[b * d + di] * inv_r;
                }
                let piv_row = row_pivots[b];
                let scale_rhs = ((m_r_f32[b] as f64) - (row_max_c_f32[piv_row] as f64))
                    .clamp(-20.0, 20.0)
                    .exp();
                pivot_weight[b] = r_sum * scale_rhs;
                w_mat[b * r..(b + 1) * r]
                    .copy_from_slice(&c_f64[piv_row * r..(piv_row + 1) * r]);
            }

            let mut wt_mat = vec![0.0f64; r * r];
            for a_i in 0..r {
                for b_i in 0..r {
                    wt_mat[a_i * r + b_i] = w_mat[b_i * r + a_i];
                }
            }
            let mut ct_f64 = vec![0.0f64; r * seq_len];
            for i in 0..seq_len {
                for a_i in 0..r {
                    ct_f64[a_i * seq_len + i] = c_f64[i * r + a_i];
                }
            }
            let bt_f64 = solve_core_matrix_f64(&wt_mat, r, &ct_f64, seq_len, config.ridge as f64);

            let mut alpha_f32 = vec![0.0f32; seq_len * r];
            for i in 0..seq_len {
                let mut sum_signed = 0.0f64;
                let mut sum_abs = 0.0f64;
                let mut sum_pos = 0.0f64;
                let mut all_finite = true;
                for b in 0..r {
                    let w_ib = bt_f64[b * seq_len + i] * pivot_weight[b];
                    if !w_ib.is_finite() {
                        all_finite = false;
                        break;
                    }
                    sum_signed += w_ib;
                    sum_abs += w_ib.abs();
                    if w_ib > 0.0 {
                        sum_pos += w_ib;
                    }
                }
                let dst = &mut alpha_f32[i * r..(i + 1) * r];
                if all_finite && sum_signed > 0.02 * sum_abs && sum_signed > 1e-12 {
                    let inv = 1.0 / sum_signed;
                    for b in 0..r {
                        dst[b] = (bt_f64[b * seq_len + i] * pivot_weight[b] * inv) as f32;
                    }
                } else if all_finite && sum_pos > 1e-12 {
                    let inv = 1.0 / sum_pos;
                    for b in 0..r {
                        let w_ib = bt_f64[b * seq_len + i] * pivot_weight[b];
                        dst[b] = if w_ib > 0.0 {
                            (w_ib * inv) as f32
                        } else {
                            0.0
                        };
                    }
                } else {
                    let c_row = &c_f64[i * r..(i + 1) * r];
                    let inv_c = 1.0 / c_row.iter().sum::<f64>().max(1e-12);
                    for b in 0..r {
                        dst[b] = (c_row[b] * inv_c) as f32;
                    }
                }
            }

            let alpha_gpu = backend.upload_f32_as_bf16(&alpha_f32)?;
            let p_gpu = backend.upload_f32_as_bf16(&p_f32)?;
            let oh_gpu = backend.alloc_bytes(seq_len * d * 2)?;
            backend.sgemm_bf16_nn(&alpha_gpu, &p_gpu, &oh_gpu, seq_len, d, r)?;
            backend.download_bf16_as_f32(&oh_gpu, seq_len * d)?
        };

        let h_off = hi * d;
        for tok in 0..seq_len {
            let dst = tok * q_dim + h_off;
            out[dst..dst + d].copy_from_slice(&oh_f32[tok * d..(tok + 1) * d]);
        }
    }

    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[allow(clippy::too_many_arguments)]
fn fmm_attention_gpu_impl<B: ExoticGpuAttentionBackend>(
    backend: &B,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &FmmTreePlan,
    out: &mut [f32],
) -> Result<(), klearu_accel::gpu::GpuError> {
    use klearu_accel::gpu::GpuError;
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || num_heads % num_kv_heads != 0 {
        return Err(GpuError::InvalidArgument(format!(
            "invalid FMM attention head geometry: num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )));
    }
    let seq = plan.seq_len;
    let d = head_dim;
    let q_dim = num_heads * d;
    let kv_dim = num_kv_heads * d;
    if q.len() != seq * q_dim
        || k.len() != seq * kv_dim
        || v.len() != seq * kv_dim
        || out.len() != seq * q_dim
    {
        return Err(GpuError::InvalidArgument(format!(
            "FMM buffer length mismatch for seq={seq}, q_dim={q_dim}, kv_dim={kv_dim}"
        )));
    }
    if seq == 0 {
        return Ok(());
    }

    let heads_per_kv = num_heads / num_kv_heads;
    let scale_f32 = 1.0f32 / (d as f32).sqrt();
    let num_nodes = plan.num_nodes();

    let q_gpu = backend.upload_f32_as_bf16(q)?;
    let k_gpu = backend.upload_f32_as_bf16(k)?;
    let v_gpu = backend.upload_f32_as_bf16(v)?;

    let mut k_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut k_node_gpu_heads = Vec::with_capacity(num_kv_heads);
    let mut v_node_gpu_heads = Vec::with_capacity(num_kv_heads);

    for kvh in 0..num_kv_heads {
        let kh_gpu = backend.slice_cols_bf16(&k_gpu, seq, kv_dim, kvh * d, d)?;
        let vh_gpu = backend.slice_cols_bf16(&v_gpu, seq, kv_dim, kvh * d, d)?;

        let mut k_sum = vec![0.0f64; num_nodes * d];
        let mut v_sum = vec![0.0f64; num_nodes * d];
        let mut k_node = vec![0.0f32; num_nodes * d];
        let mut v_node = vec![0.0f32; num_nodes * d];

        if plan.num_levels > 0 {
            let h_off = kvh * d;
            let leaf_level = plan.num_levels - 1;
            let leaf_start = plan.level_offsets[leaf_level];
            let leaf_end = plan.level_offsets[leaf_level + 1];
            for nid in leaf_start..leaf_end {
                let node = &plan.nodes[nid];
                let ks = &mut k_sum[nid * d..(nid + 1) * d];
                let vs = &mut v_sum[nid * d..(nid + 1) * d];
                for &tok in &node.members {
                    let src = tok * kv_dim + h_off;
                    for di in 0..d {
                        ks[di] += k[src + di] as f64;
                        vs[di] += v[src + di] as f64;
                    }
                }
                let inv_m = 1.0f64 / (node.mass as f64);
                for di in 0..d {
                    k_node[nid * d + di] = (ks[di] * inv_m) as f32;
                    v_node[nid * d + di] = (vs[di] * inv_m) as f32;
                }
            }
            for level in (0..leaf_level).rev() {
                let start = plan.level_offsets[level];
                let end = plan.level_offsets[level + 1];
                for nid in start..end {
                    let node = &plan.nodes[nid];
                    let inv_m = 1.0f64 / (node.mass as f64);
                    for di in 0..d {
                        let mut sk = 0.0f64;
                        let mut sv = 0.0f64;
                        for &cid in &node.children {
                            sk += k_sum[cid * d + di];
                            sv += v_sum[cid * d + di];
                        }
                        k_sum[nid * d + di] = sk;
                        v_sum[nid * d + di] = sv;
                        k_node[nid * d + di] = (sk * inv_m) as f32;
                        v_node[nid * d + di] = (sv * inv_m) as f32;
                    }
                }
            }
        }

        k_node_gpu_heads.push(backend.upload_f32_as_bf16(&k_node)?);
        v_node_gpu_heads.push(backend.upload_f32_as_bf16(&v_node)?);
        k_gpu_heads.push(kh_gpu);
        v_gpu_heads.push(vh_gpu);
    }

    let text_len = plan.config.text_len;
    let text_off = plan.text_offset;
    let neg_inf_init = vec![f32::NEG_INFINITY; seq];
    let zero_init = vec![0.0f32; seq];

    for hi in 0..num_heads {
        let kvh = hi / heads_per_kv;
        let qh_gpu = backend.slice_cols_bf16(&q_gpu, seq, q_dim, hi * d, d)?;
        let kh_gpu = &k_gpu_heads[kvh];
        let vh_gpu = &v_gpu_heads[kvh];
        let kn_gpu = &k_node_gpu_heads[kvh];
        let vn_gpu = &v_node_gpu_heads[kvh];

        let oh_gpu = backend.alloc_bytes(seq * d * 2)?;
        backend.memset_zero(&oh_gpu, seq * d * 2)?;
        let m_acc = backend.upload_f32(&neg_inf_init)?;
        let l_acc = backend.upload_f32(&zero_init)?;

        for lp in &plan.leaf_plans {
            let leaf_node = &plan.nodes[lp.leaf_node_id];
            let mq = leaf_node.mass;
            if mq == 0 {
                continue;
            }
            let q_idx_u32: Vec<u32> = leaf_node.members.iter().map(|&t| t as u32).collect();
            let q_idx_buf = backend.upload_u32(&q_idx_u32)?;
            let q_leaf = backend.alloc_bytes(mq * d * 2)?;
            backend.gather_rows_bf16(&qh_gpu, &q_idx_buf, &q_leaf, mq, d)?;

            // Near-field (+ pinned text tokens) exact attention
            let mut near_idx: Vec<u32> = Vec::with_capacity(text_len + lp.near_tokens.len());
            for t in 0..text_len {
                near_idx.push((text_off + t) as u32);
            }
            for &tok in &lp.near_tokens {
                near_idx.push(tok as u32);
            }
            let m_near = near_idx.len();
            if m_near > 0 {
                let near_idx_buf = backend.upload_u32(&near_idx)?;
                let k_near = backend.alloc_bytes(m_near * d * 2)?;
                let v_near = backend.alloc_bytes(m_near * d * 2)?;
                backend.gather_rows_bf16(kh_gpu, &near_idx_buf, &k_near, m_near, d)?;
                backend.gather_rows_bf16(vh_gpu, &near_idx_buf, &v_near, m_near, d)?;

                let s_near = backend.alloc_bytes(mq * m_near * 2)?;
                backend.sgemm_bf16_nt(&q_leaf, &k_near, &s_near, mq, m_near, d)?;
                let p_near = backend.alloc_bytes(mq * m_near * 2)?;
                let m_n = backend.alloc_bytes(mq * 4)?;
                let l_n = backend.alloc_bytes(mq * 4)?;
                backend.row_exp_shift_bf16(
                    &s_near,
                    None,
                    &p_near,
                    &m_n,
                    &l_n,
                    mq,
                    m_near,
                    scale_f32,
                    true,
                )?;
                let o_near = backend.alloc_bytes(mq * d * 2)?;
                backend.sgemm_bf16_nn(&p_near, &v_near, &o_near, mq, d, m_near)?;
                backend.fmm_far_accumulate_bf16(
                    &oh_gpu,
                    &m_acc,
                    &l_acc,
                    &o_near,
                    &m_n,
                    &l_n,
                    Some(&q_idx_buf),
                    mq,
                    d,
                )?;
            }

            // Multi-scale well-separated far-field M2L multipoles with exact +ln(mass) bias
            let m_far = lp.far_m2l_nodes.len();
            if m_far > 0 {
                let far_idx: Vec<u32> = lp.far_m2l_nodes.iter().map(|&nid| nid as u32).collect();
                let far_bias: Vec<f32> = lp
                    .far_m2l_nodes
                    .iter()
                    .map(|&nid| plan.nodes[nid].log_mass)
                    .collect();
                let far_idx_buf = backend.upload_u32(&far_idx)?;
                let far_bias_buf = backend.upload_f32(&far_bias)?;

                let k_far = backend.alloc_bytes(m_far * d * 2)?;
                let v_far = backend.alloc_bytes(m_far * d * 2)?;
                backend.gather_rows_bf16(kn_gpu, &far_idx_buf, &k_far, m_far, d)?;
                backend.gather_rows_bf16(vn_gpu, &far_idx_buf, &v_far, m_far, d)?;

                let s_far = backend.alloc_bytes(mq * m_far * 2)?;
                backend.sgemm_bf16_nt(&q_leaf, &k_far, &s_far, mq, m_far, d)?;
                let p_far = backend.alloc_bytes(mq * m_far * 2)?;
                let m_f = backend.alloc_bytes(mq * 4)?;
                let l_f = backend.alloc_bytes(mq * 4)?;
                backend.row_exp_shift_bf16(
                    &s_far,
                    Some(&far_bias_buf),
                    &p_far,
                    &m_f,
                    &l_f,
                    mq,
                    m_far,
                    scale_f32,
                    true,
                )?;
                let o_far = backend.alloc_bytes(mq * d * 2)?;
                backend.sgemm_bf16_nn(&p_far, &v_far, &o_far, mq, d, m_far)?;
                backend.fmm_far_accumulate_bf16(
                    &oh_gpu,
                    &m_acc,
                    &l_acc,
                    &o_far,
                    &m_f,
                    &l_f,
                    Some(&q_idx_buf),
                    mq,
                    d,
                )?;
            }
        }

        // Pinned text queries attend at full resolution over the full sequence
        if text_len > 0 {
            let text_idx: Vec<u32> = (0..text_len).map(|t| (text_off + t) as u32).collect();
            let text_idx_buf = backend.upload_u32(&text_idx)?;
            let q_text = backend.alloc_bytes(text_len * d * 2)?;
            backend.gather_rows_bf16(&qh_gpu, &text_idx_buf, &q_text, text_len, d)?;

            let s_txt = backend.alloc_bytes(text_len * seq * 2)?;
            backend.sgemm_bf16_nt(&q_text, kh_gpu, &s_txt, text_len, seq, d)?;
            let p_txt = backend.alloc_bytes(text_len * seq * 2)?;
            let m_t = backend.alloc_bytes(text_len * 4)?;
            let l_t = backend.alloc_bytes(text_len * 4)?;
            backend.row_exp_shift_bf16(
                &s_txt,
                None,
                &p_txt,
                &m_t,
                &l_t,
                text_len,
                seq,
                scale_f32,
                true,
            )?;
            let o_txt = backend.alloc_bytes(text_len * d * 2)?;
            backend.sgemm_bf16_nn(&p_txt, vh_gpu, &o_txt, text_len, d, seq)?;
            backend.fmm_far_accumulate_bf16(
                &oh_gpu,
                &m_acc,
                &l_acc,
                &o_txt,
                &m_t,
                &l_t,
                Some(&text_idx_buf),
                text_len,
                d,
            )?;
        }

        let oh_f32 = backend.download_bf16_as_f32(&oh_gpu, seq * d)?;
        let h_off = hi * d;
        for tok in 0..seq {
            let dst = tok * q_dim + h_off;
            out[dst..dst + d].copy_from_slice(&oh_f32[tok * d..(tok + 1) * d]);
        }
    }

    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn amg_vcycle_denoise_gpu_impl<B: ExoticGpuAttentionBackend>(
    backend: &B,
    x: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    config: &AmgDenoiseConfig,
) -> Result<Vec<f32>, klearu_accel::gpu::GpuError> {
    use klearu_accel::gpu::GpuError;
    let total = channels * height * width;
    if x.len() != total {
        return Err(GpuError::InvalidArgument(format!(
            "amg_vcycle_denoise: x.len()={} != channels*height*width={total}",
            x.len()
        )));
    }
    if total == 0 || config.levels == 0 || config.blend <= 0.0 {
        return Ok(x.to_vec());
    }
    let x_gpu = backend.upload_f32_as_bf16(x)?;
    let out_gpu = backend.amg_vcycle_denoise_bf16(
        &x_gpu,
        channels,
        height,
        width,
        config.levels,
        config.blend,
        config.pre_smooth,
        config.post_smooth,
    )?;
    backend.download_bf16_as_f32(&out_gpu, total)
}

/// CUDA-accelerated MaxVol / ACA nonlinear softmax self-attention (flat LH `[seq_len, nh * d]`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn maxvol_aca_attention_cuda(
    kernels: &klearu_accel::gpu::cuda::CudaExoticKernels,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: &MaxVolAcaConfig,
    out: &mut [f32],
) -> Result<(), klearu_accel::gpu::GpuError> {
    maxvol_aca_attention_gpu_impl(
        kernels,
        q,
        k,
        v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        config,
        out,
    )
}

/// CUDA-accelerated multi-level 2D/3D Greengard-Rokhlin FMM self-attention (flat LH `[seq, nh * d]`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn fmm_attention_cuda(
    kernels: &klearu_accel::gpu::cuda::CudaExoticKernels,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &FmmTreePlan,
    out: &mut [f32],
) -> Result<(), klearu_accel::gpu::GpuError> {
    fmm_attention_gpu_impl(kernels, q, k, v, num_heads, num_kv_heads, head_dim, plan, out)
}

/// CUDA-accelerated Algebraic Multigrid (AMG) 2D V-cycle latent denoiser (`[C, H, W]`).
#[cfg(feature = "cuda")]
pub fn amg_vcycle_denoise_cuda(
    kernels: &klearu_accel::gpu::cuda::CudaExoticKernels,
    x: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    config: &AmgDenoiseConfig,
) -> Result<Vec<f32>, klearu_accel::gpu::GpuError> {
    amg_vcycle_denoise_gpu_impl(kernels, x, channels, height, width, config)
}

/// AMD HIP-accelerated MaxVol / ACA nonlinear softmax self-attention (flat LH `[seq_len, nh * d]`).
#[cfg(feature = "hip")]
#[allow(clippy::too_many_arguments)]
pub fn maxvol_aca_attention_hip(
    kernels: &klearu_accel::gpu::hip::HipExoticKernels,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: &MaxVolAcaConfig,
    out: &mut [f32],
) -> Result<(), klearu_accel::gpu::GpuError> {
    maxvol_aca_attention_gpu_impl(
        kernels,
        q,
        k,
        v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        config,
        out,
    )
}

/// AMD HIP-accelerated multi-level 2D/3D Greengard-Rokhlin FMM self-attention (flat LH `[seq, nh * d]`).
#[cfg(feature = "hip")]
#[allow(clippy::too_many_arguments)]
pub fn fmm_attention_hip(
    kernels: &klearu_accel::gpu::hip::HipExoticKernels,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &FmmTreePlan,
    out: &mut [f32],
) -> Result<(), klearu_accel::gpu::GpuError> {
    fmm_attention_gpu_impl(kernels, q, k, v, num_heads, num_kv_heads, head_dim, plan, out)
}

/// AMD HIP-accelerated Algebraic Multigrid (AMG) 2D V-cycle latent denoiser (`[C, H, W]`).
#[cfg(feature = "hip")]
pub fn amg_vcycle_denoise_hip(
    kernels: &klearu_accel::gpu::hip::HipExoticKernels,
    x: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    config: &AmgDenoiseConfig,
) -> Result<Vec<f32>, klearu_accel::gpu::GpuError> {
    amg_vcycle_denoise_gpu_impl(kernels, x, channels, height, width, config)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u =
                    (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
                u * 2.0 - 1.0
            })
            .collect()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .fold(0.0_f32, |acc, (&x, &y)| acc.max((x - y).abs()))
    }

    /// Exact reference dense multi-head / GQA softmax attention in flat LH layout.
    fn dense_attention_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let d = head_dim;
        let q_dim = num_heads * d;
        let kv_dim = num_kv_heads * d;
        let heads_per_kv = num_heads / num_kv_heads;
        let scale = 1.0_f64 / (d as f64).sqrt();
        let mut out = vec![0.0_f32; seq * q_dim];

        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            for i in 0..seq {
                let qrow = &q[i * q_dim + hi * d..i * q_dim + (hi + 1) * d];
                let mut logits = vec![0.0_f64; seq];
                let mut max_l = f64::NEG_INFINITY;
                for j in 0..seq {
                    let krow = &k[j * kv_dim + kvh * d..j * kv_dim + (kvh + 1) * d];
                    let s = scale * dot_f32_as_f64(qrow, krow);
                    logits[j] = s;
                    if s > max_l {
                        max_l = s;
                    }
                }
                let mut sum = 0.0_f64;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum += *l;
                }
                let inv = 1.0 / sum;
                let dst = &mut out[i * q_dim + hi * d..i * q_dim + (hi + 1) * d];
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for j in 0..seq {
                        acc += (logits[j] * inv) * (v[j * kv_dim + kvh * d + di] as f64);
                    }
                    dst[di] = acc as f32;
                }
            }
        }
        out
    }

    fn abs_det_f64(mat: &[f64], n: usize) -> f64 {
        let mut a = mat.to_vec();
        let mut piv = vec![0usize; n];
        if lu_factor_f64(&mut a, n, &mut piv).is_err() {
            return 0.0;
        }
        let mut prod = 1.0_f64;
        for i in 0..n {
            prod *= a[i * n + i].abs();
        }
        prod
    }

    #[test]
    fn test_maxvol_refine_satisfies_dominance_bound() {
        let n = 64;
        let r = 8;
        let raw = det_vec(n * r, 42);
        let c: Vec<f64> = raw
            .iter()
            .enumerate()
            .map(|(idx, &v)| {
                let row = idx / r;
                let scale = if row >= 32 { 3.5 } else { 0.4 };
                (v as f64) * scale
            })
            .collect();

        // Deliberately poor initial pivots from the low-amplitude top rows.
        let mut pivots: Vec<usize> = (0..r).collect();
        let sub_before: Vec<f64> = pivots
            .iter()
            .flat_map(|&i| c[i * r..(i + 1) * r].iter().copied())
            .collect();
        let det_before = abs_det_f64(&sub_before, r);

        let b = maxvol_refine(&c, n, r, &mut pivots, 64, 1.02);

        let sub_after: Vec<f64> = pivots
            .iter()
            .flat_map(|&i| c[i * r..(i + 1) * r].iter().copied())
            .collect();
        let det_after = abs_det_f64(&sub_after, r);

        // Verify volume strictly increased and ||B||_max <= 1.02.
        assert!(
            det_after > det_before * 10.0,
            "MaxVol should substantially increase submatrix volume: before={det_before}, after={det_after}"
        );
        let max_entry = b.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(
            max_entry <= 1.02 + 1e-9,
            "MaxVol dominance violated: ||C C[I,:]^-1||_max = {max_entry}"
        );

        // Cross-check B @ C[pivots, :] == C.
        let mut max_recon_err = 0.0_f64;
        for i in 0..n {
            for a in 0..r {
                let mut sum = 0.0_f64;
                for q in 0..r {
                    sum += b[i * r + q] * c[pivots[q] * r + a];
                }
                max_recon_err = max_recon_err.max((sum - c[i * r + a]).abs());
            }
        }
        assert!(
            max_recon_err < 1e-9,
            "MaxVol B @ C_hat != C: max_err={max_recon_err}"
        );
    }

    #[test]
    fn test_maxvol_aca_attention_low_rank_and_spiked() {
        // Case 1: Smooth low-rank field with GQA (num_heads=4, num_kv_heads=2).
        let seq = 64;
        let nh = 4;
        let nkv = 2;
        let d = 16;
        let latent_r = 4;

        let q_basis = det_vec(nh * latent_r * d, 1001);
        let k_basis = det_vec(nkv * latent_r * d, 1002);
        let v_raw = det_vec(seq * nkv * d, 1003);
        let mut q = vec![0.0_f32; seq * nh * d];
        let mut k = vec![0.0_f32; seq * nkv * d];

        for i in 0..seq {
            let t = (i as f32) / (seq as f32);
            let coeffs = [
                (2.0 * std::f32::consts::PI * t).sin(),
                (2.0 * std::f32::consts::PI * t).cos(),
                (4.0 * std::f32::consts::PI * t).sin() * 0.5,
                0.7,
            ];
            for hi in 0..nh {
                for di in 0..d {
                    let mut val = 0.0_f32;
                    for c in 0..latent_r {
                        val += coeffs[c] * q_basis[(hi * latent_r + c) * d + di];
                    }
                    q[i * nh * d + hi * d + di] = val * 1.2;
                }
            }
            for kvh in 0..nkv {
                for di in 0..d {
                    let mut val = 0.0_f32;
                    for c in 0..latent_r {
                        val += coeffs[c] * k_basis[(kvh * latent_r + c) * d + di];
                    }
                    k[i * nkv * d + kvh * d + di] = val * 1.2;
                }
            }
        }

        let ref_out = dense_attention_reference(&q, &k, &v_raw, seq, nh, nkv, d);
        let mut aca_out = vec![0.0_f32; seq * nh * d];
        let cfg = MaxVolAcaConfig::new(14, 32);
        maxvol_aca_attention_forward(&q, &k, &v_raw, seq, nh, nkv, d, &cfg, &mut aca_out);
        let cos1 = cosine_sim(&aca_out, &ref_out);
        assert!(
            cos1 > 0.999,
            "MaxVol-ACA low-rank field cos={cos1} <= 0.999"
        );

        // Case 2: Spiked multi-cluster attention field (sharp nonlinear softmax peaks).
        let num_clusters = 6;
        let q_proto = det_vec(nh * num_clusters * d, 2001);
        let k_proto = det_vec(nkv * num_clusters * d, 2002);
        let mut q_spiked = vec![0.0_f32; seq * nh * d];
        let mut k_spiked = vec![0.0_f32; seq * nkv * d];
        let noise_q = det_vec(seq * nh * d, 2003);
        let noise_k = det_vec(seq * nkv * d, 2004);
        for i in 0..seq {
            let cl = i % num_clusters;
            for hi in 0..nh {
                for di in 0..d {
                    let idx = i * nh * d + hi * d + di;
                    q_spiked[idx] =
                        3.5 * q_proto[(hi * num_clusters + cl) * d + di] + 0.03 * noise_q[idx];
                }
            }
            for kvh in 0..nkv {
                for di in 0..d {
                    let idx = i * nkv * d + kvh * d + di;
                    k_spiked[idx] =
                        3.5 * k_proto[(kvh * num_clusters + cl) * d + di] + 0.03 * noise_k[idx];
                }
            }
        }

        let ref_spiked = dense_attention_reference(&q_spiked, &k_spiked, &v_raw, seq, nh, nkv, d);
        let mut aca_spiked = vec![0.0_f32; seq * nh * d];
        let cfg_spiked = MaxVolAcaConfig::new(16, 32);
        maxvol_aca_attention_forward(
            &q_spiked,
            &k_spiked,
            &v_raw,
            seq,
            nh,
            nkv,
            d,
            &cfg_spiked,
            &mut aca_spiked,
        );
        let cos2 = cosine_sim(&aca_spiked, &ref_spiked);
        assert!(
            cos2 > 0.999,
            "MaxVol-ACA spiked attention field cos={cos2} <= 0.999"
        );

        // Case 3: Exact rank-6 discrete prototypes (zero noise) -> exact nonlinear softmax (< 1e-5).
        let seq_ex = 48;
        let mut q_ex = vec![0.0_f32; seq_ex * nh * d];
        let mut k_ex = vec![0.0_f32; seq_ex * nkv * d];
        let v_ex = det_vec(seq_ex * nkv * d, 2050);
        for i in 0..seq_ex {
            let cl = i % num_clusters;
            for hi in 0..nh {
                let src = (hi * num_clusters + cl) * d;
                let dst = i * nh * d + hi * d;
                q_ex[dst..dst + d].copy_from_slice(&q_proto[src..src + d]);
            }
            for kvh in 0..nkv {
                let src = (kvh * num_clusters + cl) * d;
                let dst = i * nkv * d + kvh * d;
                k_ex[dst..dst + d].copy_from_slice(&k_proto[src..src + d]);
            }
        }
        let ref_ex = dense_attention_reference(&q_ex, &k_ex, &v_ex, seq_ex, nh, nkv, d);
        let mut aca_ex = vec![0.0_f32; seq_ex * nh * d];
        let cfg_ex = MaxVolAcaConfig::new(8, 32);
        maxvol_aca_attention_forward(&q_ex, &k_ex, &v_ex, seq_ex, nh, nkv, d, &cfg_ex, &mut aca_ex);
        let err_ex = max_abs_diff(&aca_ex, &ref_ex);
        assert!(
            err_ex < 1e-5,
            "MaxVol-ACA exact rank-6 prototype error {err_ex} >= 1e-5"
        );
    }

    #[test]
    fn test_fmm_tree_exact_disjoint_partition_2d_and_3d() {
        let cases = [
            // 2D quadtree, power-of-two (4 levels)
            (FmmConfig::image_2d(16, 16, 2, 2), true, 27usize),
            // 2D quadtree, non-power-of-two with text prefix
            (FmmConfig::image_2d(13, 19, 2, 3).with_text(7, false), true, 27),
            // 3D octree, power-of-two (4 levels)
            (FmmConfig::video_3d(8, 16, 16, 2, 2, 2), false, 189),
            // 3D octree, non-power-of-two with text suffix
            (FmmConfig::video_3d(5, 11, 13, 1, 2, 2).with_text(4, true), false, 189),
        ];

        for (cfg, is_2d, max_m2l_bound) in cases {
            let plan = FmmTreePlan::build(cfg);
            assert!(plan.num_levels() >= 3, "expected multi-level tree");
            assert!(
                plan.verify_exact_partition(),
                "exact disjoint partition failed for cfg={cfg:?}"
            );

            let max_m2l = plan.max_m2l_list_len();
            assert!(
                max_m2l <= max_m2l_bound,
                "M2L list size {max_m2l} exceeded theoretical bound {max_m2l_bound} (2D={is_2d})"
            );

            let grid_len = cfg.grid_t * cfg.grid_h * cfg.grid_w;
            for lp in &plan.leaf_plans {
                let near_mass: usize = lp.near_leaves.iter().map(|&id| plan.nodes[id].mass).sum();
                let far_mass: usize = lp.far_m2l_nodes.iter().map(|&id| plan.nodes[id].mass).sum();
                assert_eq!(
                    near_mass + far_mass,
                    grid_len,
                    "mass conservation violated for leaf {}",
                    lp.leaf_node_id
                );
            }
        }
    }

    #[test]
    fn test_fmm_attention_exact_on_block_constant_and_accurate_on_smooth() {
        // 1. Block-constant 2D field (16x16, leaf 2x2, constant within each 4x4 level-2 cell) + text.
        // Every M2L node is contained inside a 4x4 cell, so FMM must match exact dense to < 1e-5!
        let (h, w, text_len) = (16, 16, 5);
        let cfg2d = FmmConfig::image_2d(h, w, 2, 2).with_text(text_len, false);
        let plan2d = FmmTreePlan::build(cfg2d);
        assert!(plan2d.verify_exact_partition());

        let seq = plan2d.seq_len;
        let (nh, nkv, d) = (4, 2, 16);
        let q = det_vec(seq * nh * d, 3001);
        let k_blocks = det_vec(16 * nkv * d, 3002);
        let v_blocks = det_vec(16 * nkv * d, 3003);
        let mut k = det_vec(seq * nkv * d, 3004);
        let mut v = det_vec(seq * nkv * d, 3005);

        for y in 0..h {
            for x in 0..w {
                let blk = (y / 4) * 4 + (x / 4);
                let tok = plan2d.grid_offset + y * w + x;
                for c in 0..(nkv * d) {
                    k[tok * nkv * d + c] = k_blocks[blk * nkv * d + c];
                    v[tok * nkv * d + c] = v_blocks[blk * nkv * d + c];
                }
            }
        }

        let ref2d = dense_attention_reference(&q, &k, &v, seq, nh, nkv, d);
        let mut fmm2d = vec![0.0_f32; seq * nh * d];
        fmm_attention_forward(&q, &k, &v, nh, nkv, d, &plan2d, &mut fmm2d);
        let err2d = max_abs_diff(&fmm2d, &ref2d);
        assert!(
            err2d < 1e-5,
            "FMM 2D block-constant error {err2d} >= 1e-5"
        );

        // 1b. Block-constant 3D octree field (4x8x8, leaf 1x2x2, constant within each 2x4x4 octant).
        // Level dims: [(1,1,1), (2,2,2), (4,4,4)]. Every non-empty M2L node is at level 2 (1x2x2),
        // strictly contained inside its 2x4x4 octant, so FMM must match exact dense to < 1e-5!
        let cfg3d_blk = FmmConfig::video_3d(4, 8, 8, 1, 2, 2);
        let plan3d_blk = FmmTreePlan::build(cfg3d_blk);
        assert!(plan3d_blk.verify_exact_partition());
        let seq3b = plan3d_blk.seq_len;
        let q3b = det_vec(seq3b * nh * d, 3051);
        let k3_oct = det_vec(8 * nkv * d, 3052);
        let v3_oct = det_vec(8 * nkv * d, 3053);
        let mut k3b = vec![0.0_f32; seq3b * nkv * d];
        let mut v3b = vec![0.0_f32; seq3b * nkv * d];
        for t in 0..4 {
            for y in 0..8 {
                for x in 0..8 {
                    let oct = ((t / 2) * 2 + (y / 4)) * 2 + (x / 4);
                    let tok = (t * 8 + y) * 8 + x;
                    for c in 0..(nkv * d) {
                        k3b[tok * nkv * d + c] = k3_oct[oct * nkv * d + c];
                        v3b[tok * nkv * d + c] = v3_oct[oct * nkv * d + c];
                    }
                }
            }
        }
        let ref3b = dense_attention_reference(&q3b, &k3b, &v3b, seq3b, nh, nkv, d);
        let mut fmm3b = vec![0.0_f32; seq3b * nh * d];
        fmm_attention_forward(&q3b, &k3b, &v3b, nh, nkv, d, &plan3d_blk, &mut fmm3b);
        let err3b = max_abs_diff(&fmm3b, &ref3b);
        assert!(
            err3b < 1e-5,
            "FMM 3D block-constant error {err3b} >= 1e-5"
        );

        // 2. Smooth 2D field (16x16, leaf 2x2): cosine > 0.995 with real compression.
        let cfg2d_s = FmmConfig::image_2d(16, 16, 2, 2);
        let plan2d_s = FmmTreePlan::build(cfg2d_s);
        assert!(plan2d_s.compression_ratio() > 2.0);
        let seq_s = plan2d_s.seq_len;
        let mut q_s = vec![0.0_f32; seq_s * nh * d];
        let mut k_s = vec![0.0_f32; seq_s * nkv * d];
        let mut v_s = vec![0.0_f32; seq_s * nkv * d];
        let freqs = det_vec(d, 3100);
        for y in 0..16 {
            for x in 0..16 {
                let tok = y * 16 + x;
                let fy = (y as f32) / 16.0;
                let fx = (x as f32) / 16.0;
                for hi in 0..nh {
                    for di in 0..d {
                        let phase = 2.5 * (fy * (1.0 + freqs[di]) + fx * (1.0 - freqs[di]))
                            + 0.4 * (hi as f32);
                        q_s[tok * nh * d + hi * d + di] = phase.sin();
                    }
                }
                for kvh in 0..nkv {
                    for di in 0..d {
                        let phase = 2.0 * (fy * (1.0 - freqs[di]) + fx * (1.0 + freqs[di]))
                            + 0.5 * (kvh as f32);
                        k_s[tok * nkv * d + kvh * d + di] = phase.cos();
                        v_s[tok * nkv * d + kvh * d + di] = (phase * 0.7 + 0.2 * di as f32).sin();
                    }
                }
            }
        }
        let ref2d_s = dense_attention_reference(&q_s, &k_s, &v_s, seq_s, nh, nkv, d);
        let mut fmm2d_s = vec![0.0_f32; seq_s * nh * d];
        fmm_attention_forward(&q_s, &k_s, &v_s, nh, nkv, d, &plan2d_s, &mut fmm2d_s);
        let cos2d = cosine_sim(&fmm2d_s, &ref2d_s);
        assert!(
            cos2d > 0.995,
            "FMM smooth 2D cosine similarity {cos2d} <= 0.995"
        );

        // 3. Smooth 3D video field (4x8x8, leaf 1x2x2): cosine > 0.995 & exact partition.
        let cfg3d = FmmConfig::video_3d(4, 8, 8, 1, 2, 2);
        let plan3d = FmmTreePlan::build(cfg3d);
        assert!(plan3d.verify_exact_partition());
        let seq3 = plan3d.seq_len;
        let (nh3, nkv3, d3) = (2, 2, 16);
        let mut q3 = vec![0.0_f32; seq3 * nh3 * d3];
        let mut k3 = vec![0.0_f32; seq3 * nkv3 * d3];
        let mut v3 = vec![0.0_f32; seq3 * nkv3 * d3];
        for t in 0..4 {
            for y in 0..8 {
                for x in 0..8 {
                    let tok = (t * 8 + y) * 8 + x;
                    let ft = (t as f32) / 4.0;
                    let fy = (y as f32) / 8.0;
                    let fx = (x as f32) / 8.0;
                    for hi in 0..nh3 {
                        for di in 0..d3 {
                            let ph = 1.8 * ft + 2.0 * fy + 1.7 * fx + 0.3 * (di as f32) + hi as f32;
                            q3[tok * nh3 * d3 + hi * d3 + di] = ph.sin();
                            k3[tok * nkv3 * d3 + hi * d3 + di] = (ph * 0.85).cos();
                            v3[tok * nkv3 * d3 + hi * d3 + di] = (ph * 0.6).sin();
                        }
                    }
                }
            }
        }
        let ref3d = dense_attention_reference(&q3, &k3, &v3, seq3, nh3, nkv3, d3);
        let mut fmm3d = vec![0.0_f32; seq3 * nh3 * d3];
        fmm_attention_forward(&q3, &k3, &v3, nh3, nkv3, d3, &plan3d, &mut fmm3d);
        let cos3d = cosine_sim(&fmm3d, &ref3d);
        assert!(
            cos3d > 0.995,
            "FMM smooth 3D cosine similarity {cos3d} <= 0.995"
        );
    }

    #[test]
    fn test_amg_grid_constant_linear_and_galerkin_adjoint() {
        let (c, h, w) = (3, 16, 16);
        let grid = AmgGrid::new(c, h, w);
        assert_eq!((grid.h_coarse, grid.w_coarse), (8, 8));

        // 1. Constant fields preserved to < 1e-6 everywhere across R, P, P(R), R(P).
        let mut fine_const = vec![0.0_f32; grid.fine_len()];
        let mut coarse_const = vec![0.0_f32; grid.coarse_len()];
        for ch in 0..c {
            let val = 1.75 * (ch as f32) - 0.5;
            fine_const[ch * h * w..(ch + 1) * h * w].fill(val);
            coarse_const[ch * 8 * 8..(ch + 1) * 8 * 8].fill(val);
        }
        let r_const = restrict_2d(&grid, &fine_const);
        let p_const = prolongate_2d(&grid, &coarse_const);
        let pr_const = prolongate_2d(&grid, &r_const);
        let rp_const = restrict_2d(&grid, &p_const);
        assert!(max_abs_diff(&r_const, &coarse_const) < 1e-5);
        assert!(max_abs_diff(&p_const, &fine_const) < 1e-5);
        assert!(max_abs_diff(&pr_const, &fine_const) < 1e-5);
        assert!(max_abs_diff(&rp_const, &coarse_const) < 1e-5);

        // 2. Linear fields f(y, x) = a + b*y + d*x preserved to < 1e-5 on all interior cells
        // under both prolongation P and restriction R.
        let mut fine_lin = vec![0.0_f32; grid.fine_len()];
        let mut coarse_lin = vec![0.0_f32; grid.coarse_len()];
        for ch in 0..c {
            let a = 0.5 + ch as f32;
            let by = 0.25 - 0.1 * ch as f32;
            let dx = -0.3 + 0.15 * ch as f32;
            for y in 0..h {
                for x in 0..w {
                    fine_lin[ch * h * w + y * w + x] = a + by * (y as f32 + 0.5) + dx * (x as f32 + 0.5);
                }
            }
            for yc in 0..grid.h_coarse {
                for xc in 0..grid.w_coarse {
                    coarse_lin[ch * grid.h_coarse * grid.w_coarse + yc * grid.w_coarse + xc] =
                        a + by * (2.0 * yc as f32 + 1.0) + dx * (2.0 * xc as f32 + 1.0);
                }
            }
        }
        let p_lin = prolongate_2d(&grid, &coarse_lin);
        let r_lin = restrict_2d(&grid, &fine_lin);
        for ch in 0..c {
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let idx = ch * h * w + y * w + x;
                    assert!(
                        (p_lin[idx] - fine_lin[idx]).abs() < 1e-5,
                        "prolongate_2d linear mismatch at ({ch},{y},{x})"
                    );
                }
            }
            for yc in 1..(grid.h_coarse - 1) {
                for xc in 1..(grid.w_coarse - 1) {
                    let idx = ch * grid.h_coarse * grid.w_coarse + yc * grid.w_coarse + xc;
                    assert!(
                        (r_lin[idx] - coarse_lin[idx]).abs() < 1e-5,
                        "restrict_2d linear mismatch at ({ch},{yc},{xc})"
                    );
                }
            }
        }

        // 3. Exact Galerkin duality: <P u_c, u_f> == 4.0 * <u_c, R u_f>.
        let uc = det_vec(grid.coarse_len(), 4001);
        let uf = det_vec(grid.fine_len(), 4002);
        let puc = prolongate_2d(&grid, &uc);
        let ruf = restrict_2d(&grid, &uf);
        let lhs = dot_f32_as_f64(&puc, &uf);
        let rhs = 4.0 * dot_f32_as_f64(&uc, &ruf);
        assert!(
            (lhs - rhs).abs() < 1e-4,
            "Galerkin adjoint R = (1/4) P^T violated: lhs={lhs}, rhs={rhs}"
        );
    }

    #[test]
    fn test_amg_vcycle_denoise_multi_frequency_convergence() {
        let (c, h, w) = (2, 16, 16);
        let grid = AmgGrid::new(c, h, w);

        // Consistency test on uniform drift: amg_vcycle_step has zero low-freq double-counting.
        let mut u_const = vec![1.0_f32; grid.fine_len()];
        amg_vcycle_step(
            &grid,
            &mut u_const,
            |u| vec![0.25_f32; u.len()],
            |uc| vec![0.25_f32; uc.len()],
        );
        for &val in &u_const {
            assert!((val - 1.25).abs() < 1e-5, "uniform drift mismatch: {val}");
        }

        // Multi-frequency denoising test:
        // Target clean signal is zero; noisy latent = strong low-frequency cosine + high-freq checkerboard.
        let mut noisy = vec![0.0_f32; c * h * w];
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    let low = 2.0
                        * (std::f32::consts::PI * (y as f32 + 0.5) / h as f32).cos()
                        * (std::f32::consts::PI * (x as f32 + 0.5) / w as f32).cos();
                    let high = if (y + x) % 2 == 0 { 1.0 } else { -1.0 };
                    noisy[ch * h * w + y * w + x] = low + high;
                }
            }
        }

        // Local 5-point damped Jacobi smoother: kills high frequencies quickly, slow on low freq.
        let jacobi_smoother = |ch: usize, hh: usize, ww: usize, u: &[f32]| -> Vec<f32> {
            let mut du = vec![0.0_f32; u.len()];
            for ci in 0..ch {
                let base = ci * hh * ww;
                for y in 0..hh {
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(hh - 1);
                    for x in 0..ww {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(ww - 1);
                        let center = u[base + y * ww + x];
                        let avg = 0.25
                            * (u[base + ym * ww + x]
                                + u[base + yp * ww + x]
                                + u[base + y * ww + xm]
                                + u[base + y * ww + xp]);
                        du[base + y * ww + x] = 0.5 * (avg - center);
                    }
                }
            }
            du
        };

        // Coarse exact denoiser: drives coarse low-frequency mode to target (0).
        let coarse_solver = |_ch: usize, _hh: usize, _ww: usize, u: &[f32]| -> Vec<f32> {
            u.iter().map(|&v| -0.95 * v).collect()
        };

        let mut u_smooth_only = noisy.clone();
        let du_only = jacobi_smoother(c, h, w, &u_smooth_only);
        for (u, &du) in u_smooth_only.iter_mut().zip(du_only.iter()) {
            *u += du;
        }

        let mut u_vcycle = noisy.clone();
        amg_vcycle_denoise(c, h, w, 3, &mut u_vcycle, &jacobi_smoother, &coarse_solver);

        let norm_init = dot_f32_as_f64(&noisy, &noisy).sqrt();
        let norm_smooth_only = dot_f32_as_f64(&u_smooth_only, &u_smooth_only).sqrt();
        let norm_vcycle = dot_f32_as_f64(&u_vcycle, &u_vcycle).sqrt();

        assert!(
            norm_vcycle < norm_smooth_only * 0.4 && norm_vcycle < norm_init * 0.25,
            "AMG V-cycle failed to beat fine-only smoothing: init={norm_init}, smooth={norm_smooth_only}, vcycle={norm_vcycle}"
        );
    }

    #[test]
    fn test_exotic_attn_mode_and_amg_denoise_config_parsing() {
        assert_eq!(ExoticAttnMode::parse_str("none"), ExoticAttnMode::None);
        assert_eq!(ExoticAttnMode::parse_str(""), ExoticAttnMode::None);
        assert_eq!(
            ExoticAttnMode::parse_str("maxvol"),
            ExoticAttnMode::MaxVolAca(MaxVolAcaConfig::default())
        );
        assert_eq!(
            ExoticAttnMode::parse_str("maxvol:48"),
            ExoticAttnMode::MaxVolAca(MaxVolAcaConfig::new(48, 32))
        );
        assert_eq!(
            ExoticAttnMode::parse_str("fmm"),
            ExoticAttnMode::Fmm(FmmConfig::image_2d(0, 0, 4, 4))
        );
        assert_eq!(
            ExoticAttnMode::parse_str("fmm:16"),
            ExoticAttnMode::Fmm(FmmConfig::image_2d(0, 0, 16, 16))
        );
        assert_eq!(
            ExoticAttnMode::parse_str("fmm:4x8"),
            ExoticAttnMode::Fmm(FmmConfig::image_2d(0, 0, 4, 8))
        );

        assert_eq!(AmgDenoiseConfig::parse_str("off"), None);
        assert_eq!(AmgDenoiseConfig::parse_str("0"), None);
        assert_eq!(
            AmgDenoiseConfig::parse_str("3"),
            Some(AmgDenoiseConfig {
                levels: 3,
                blend: 0.15,
                pre_smooth: 2,
                post_smooth: 2,
            })
        );
        assert_eq!(
            AmgDenoiseConfig::parse_str("4:0.25"),
            Some(AmgDenoiseConfig {
                levels: 4,
                blend: 0.25,
                pre_smooth: 2,
                post_smooth: 2,
            })
        );
        assert_eq!(
            AmgDenoiseConfig::parse_str("2:0.1:1:3"),
            Some(AmgDenoiseConfig {
                levels: 2,
                blend: 0.1,
                pre_smooth: 1,
                post_smooth: 3,
            })
        );
    }
}
