//! System P: Tensor Trains (TT / Matrix Product States) and 2-Site DMRG Adaptive-Rank Training.
//!
//! Represents an $M \times N$ linear operator where $M = \prod_{k=0}^{d-1} m_k$ and
//! $N = \prod_{k=0}^{d-1} n_k$ as a chain of $d$ 4-way TT cores
//! $G_k \in \mathbb{R}^{r_k \times m_k \times n_k \times r_{k+1}}$ with boundary ranks
//! $r_0 = r_d = 1$:
//!
//! $$A((o_0, \dots, o_{d-1}), (i_0, \dots, i_{d-1})) =
//! \sum_{r_1, \dots, r_{d-1}} G_0[0, o_0, i_0, r_1] \, G_1[r_1, o_1, i_1, r_2]
//! \cdots G_{d-1}[r_{d-1}, o_{d-1}, i_{d-1}, 0].$$
//!
//! Provides:
//! - Exact **Oseledets (2011) TT-SVD** compression in `f64` internal precision with guaranteed
//!   Frobenius error bound $\|A - A_{\text{TT}}\|_F \le \varepsilon \|A\|_F$ when uncapped by
//!   `max_rank`.
//! - Fast matrix-free contraction [`TensorTrainMatrix::matvec`] and
//!   [`TensorTrainMatrix::forward_batch`] in $O(B \cdot d \cdot N \cdot n \cdot r^2)$ without ever
//!   materializing the dense $M \times N$ matrix.
//! - Exact analytical [`TensorTrainMatrix::backward_batch`] via forward prefix / backward suffix
//!   sweeps.
//! - **White (1992) 2-site DMRG adaptive-rank training** ([`TensorTrainMatrix::dmrg_two_site_step`])
//!   that contracts neighboring cores into a 2-site super-core, takes an exact gradient step in
//!   the full 2-site space, and re-splits via thin SVD to dynamically grow or shrink internal bond
//!   ranks.

use serde::{Deserialize, Serialize};

/// Deterministic SplitMix64 PRNG for reproducible weight initialization without external crates.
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

    /// Uniform float in `(0.0, 1.0]` (strictly positive so `ln()` is always finite).
    #[inline]
    fn next_f64_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) + 1;
        (bits as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    /// Standard Gaussian `N(0, 1)` sample via Box-Muller transform.
    #[inline]
    fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos()
    }
}

/// Thin SVD of a tall or square matrix `A` (`m >= n >= 1`) in `f64` using one-sided Jacobi
/// orthogonalization with overflow/underflow prescaling and nullspace completion.
///
/// Returns `(u, s, v)` where:
/// - `u` is row-major `[m, n]` with orthonormal columns (`U^T U = I_n`),
/// - `s` has length `n`, non-negative and sorted in descending order,
/// - `v` is row-major `[n, n]` orthogonal (`V^T V = V V^T = I_n`),
/// - `U * diag(S) * V^T == A`.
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

    // Column-major working copy of scaled A: `w_cols[col * m + row]`.
    let mut w_cols = vec![0.0_f64; n * m];
    for r in 0..m {
        for c in 0..n {
            w_cols[c * m + r] = a[r * n + c] / scale;
        }
    }

    // Column-major accumulator for right singular vectors V: initialized to I_n.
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

                // Exact Givens rotation diagonalizing [[alpha, gamma], [gamma, beta]].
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
            // Complete column `k` to an orthonormal vector orthogonal to `u_cols[0..k]`.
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
            // Two-pass Modified Gram-Schmidt for machine-precision orthogonality.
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

/// Thin SVD of an arbitrary `m × n` matrix `A` (`m >= 1, n >= 1`) in `f64`.
///
/// Let `k = min(m, n)`. Returns `(u, s, v)` where:
/// - `u` is row-major `[m, k]` with orthonormal columns,
/// - `s` has length `k`, non-negative and sorted descending,
/// - `v` is row-major `[n, k]` with orthonormal columns,
/// - `U * diag(S) * V^T == A`.
fn svd_thin_f64(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    debug_assert!(m >= 1 && n >= 1);
    debug_assert_eq!(a.len(), m * n);

    if m >= n {
        svd_tall_f64(a, m, n)
    } else {
        let mut a_t = vec![0.0_f64; n * m];
        for r in 0..m {
            for c in 0..n {
                a_t[c * m + r] = a[r * n + c];
            }
        }
        let (u_t, s, v_t) = svd_tall_f64(&a_t, n, m);
        // A^T = U_t * diag(S) * V_t^T  =>  A = V_t * diag(S) * U_t^T
        (v_t, s, u_t)
    }
}

/// A single 4-way Tensor-Train matrix core of shape `[r_left, out_dim, in_dim, r_right]`.
///
/// Stored in row-major order with linear index:
/// `(((rl * out_dim + o) * in_dim + i) * r_right + rr)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorTrainCore {
    pub r_left: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub r_right: usize,
    pub data: Vec<f32>,
}

impl TensorTrainCore {
    /// Create a validated TT core from raw row-major data.
    pub fn new(
        r_left: usize,
        out_dim: usize,
        in_dim: usize,
        r_right: usize,
        data: Vec<f32>,
    ) -> Result<Self, String> {
        let expected = r_left
            .checked_mul(out_dim)
            .and_then(|v| v.checked_mul(in_dim))
            .and_then(|v| v.checked_mul(r_right))
            .ok_or_else(|| "TensorTrainCore shape overflow".to_string())?;
        if expected == 0 {
            return Err("TensorTrainCore dimensions must all be >= 1".to_string());
        }
        if data.len() != expected {
            return Err(format!(
                "TensorTrainCore data length {} does not match shape [{r_left}, {out_dim}, {in_dim}, {r_right}] (expected {expected})",
                data.len()
            ));
        }
        Ok(Self {
            r_left,
            out_dim,
            in_dim,
            r_right,
            data,
        })
    }

    /// Row-major linear index `(((rl * out_dim + o) * in_dim + i) * r_right + rr)`.
    #[inline]
    pub fn idx(&self, rl: usize, o: usize, i: usize, rr: usize) -> usize {
        (((rl * self.out_dim + o) * self.in_dim + i) * self.r_right) + rr
    }

    /// Read core entry at `(rl, o, i, rr)`.
    #[inline]
    pub fn get(&self, rl: usize, o: usize, i: usize, rr: usize) -> f32 {
        self.data[self.idx(rl, o, i, rr)]
    }

    /// Write core entry at `(rl, o, i, rr)`.
    #[inline]
    pub fn set(&mut self, rl: usize, o: usize, i: usize, rr: usize, val: f32) {
        let index = self.idx(rl, o, i, rr);
        self.data[index] = val;
    }
}

/// Diagnostics returned by a single White (1992) 2-site DMRG adaptive-rank optimization step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmrgStepStats {
    /// Left core index `site` of the updated pair `(site, site + 1)`.
    pub site: usize,
    /// Bond rank `r_{site + 1}` before the 2-site update.
    pub old_rank: usize,
    /// Bond rank `r_{site + 1}` after SVD truncation.
    pub new_rank: usize,
    /// Frobenius norm `||dW||_F` of the exact 2-site super-core gradient.
    pub grad_norm: f64,
    /// Sum of squared singular values discarded during truncation (`sum_{j >= new_rank} s_j^2`).
    pub truncated_tail_energy: f64,
}

/// Matrix in Tensor-Train (TT / MPO) format representing an `M × N` linear map where
/// `M = prod(out_modes)` and `N = prod(in_modes)`, with boundary ranks `r_0 = r_d = 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorTrainMatrix {
    pub cores: Vec<TensorTrainCore>,
    pub out_modes: Vec<usize>,
    pub in_modes: Vec<usize>,
}

/// Compute row-major strides for a mode slice: `strides[k] = prod_{j > k} modes[j]`.
fn row_major_strides(modes: &[usize]) -> Vec<usize> {
    let d = modes.len();
    let mut strides = vec![1usize; d];
    for k in (0..d.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * modes[k + 1];
    }
    strides
}

/// Validate mode slices and return `(M, N)`.
fn validate_modes(out_modes: &[usize], in_modes: &[usize]) -> Result<(usize, usize), String> {
    if out_modes.is_empty() {
        return Err("out_modes must not be empty".to_string());
    }
    if out_modes.len() != in_modes.len() {
        return Err(format!(
            "out_modes length ({}) must match in_modes length ({})",
            out_modes.len(),
            in_modes.len()
        ));
    }
    let mut m = 1usize;
    let mut n = 1usize;
    for (k, (&mk, &nk)) in out_modes.iter().zip(in_modes.iter()).enumerate() {
        if mk == 0 || nk == 0 {
            return Err(format!("mode {k} has zero dimension ({mk} × {nk})"));
        }
        m = m
            .checked_mul(mk)
            .ok_or_else(|| "out_modes product overflow".to_string())?;
        n = n
            .checked_mul(nk)
            .ok_or_else(|| "in_modes product overflow".to_string())?;
    }
    Ok((m, n))
}

impl TensorTrainMatrix {
    /// Decompose a dense row-major `M × N` matrix into Tensor-Train format using the exact
    /// **Oseledets (2011) TT-SVD** algorithm in `f64` internal precision.
    ///
    /// When internal ranks are not capped by `max_rank`, the reconstructed matrix satisfies the
    /// Frobenius error bound:
    /// `||A - A_TT||_F <= rel_eps * ||A||_F`.
    pub fn from_dense_tt_svd(
        matrix: &[f32],
        out_modes: &[usize],
        in_modes: &[usize],
        max_rank: usize,
        rel_eps: f64,
    ) -> Result<Self, String> {
        let (m, n) = validate_modes(out_modes, in_modes)?;
        if max_rank == 0 {
            return Err("max_rank must be >= 1".to_string());
        }
        if !rel_eps.is_finite() || rel_eps < 0.0_f64 {
            return Err(format!("rel_eps must be finite and >= 0, got {rel_eps}"));
        }
        let expected_len = m
            .checked_mul(n)
            .ok_or_else(|| "matrix size M * N overflow".to_string())?;
        if matrix.len() != expected_len {
            return Err(format!(
                "matrix length {} does not match M * N = {} * {} = {expected_len}",
                matrix.len(),
                m,
                n
            ));
        }

        let d = out_modes.len();
        if d == 1 {
            let core = TensorTrainCore::new(1, out_modes[0], in_modes[0], 1, matrix.to_vec())?;
            return Ok(Self {
                cores: vec![core],
                out_modes: out_modes.to_vec(),
                in_modes: in_modes.to_vec(),
            });
        }

        // Permute row-major `[o_0, ..., o_{d-1}, i_0, ..., i_{d-1}]` into interleaved mode order
        // `[s_0, s_1, ..., s_{d-1}]` where `s_k = o_k * n_k + i_k`, accumulating ||A||_F^2.
        let out_strides = row_major_strides(out_modes);
        let in_strides = row_major_strides(in_modes);
        let pair_dims: Vec<usize> = out_modes
            .iter()
            .zip(in_modes.iter())
            .map(|(&mk, &nk)| mk * nk)
            .collect();
        let pair_strides = row_major_strides(&pair_dims);

        let mut c_tensor = vec![0.0_f64; expected_len];
        let mut norm_sq = 0.0_f64;

        for row in 0..m {
            let mut row_base = 0usize;
            for k in 0..d {
                let ok = (row / out_strides[k]) % out_modes[k];
                row_base += (ok * in_modes[k]) * pair_strides[k];
            }
            let mat_row_off = row * n;
            for col in 0..n {
                let mut t_idx = row_base;
                for k in 0..d {
                    let ik = (col / in_strides[k]) % in_modes[k];
                    t_idx += ik * pair_strides[k];
                }
                let val = matrix[mat_row_off + col] as f64;
                c_tensor[t_idx] = val;
                norm_sq += val * val;
            }
        }

        let norm_f = norm_sq.sqrt();
        let delta = (rel_eps / ((d - 1).max(1) as f64).sqrt()) * norm_f;
        let delta_sq = delta * delta;

        let mut cores = Vec::with_capacity(d);
        let mut r_prev = 1usize;
        let mut rem_cols = expected_len;

        for k in 0..(d - 1) {
            let mk = out_modes[k];
            let nk = in_modes[k];
            let pk = mk * nk;
            let rows = r_prev * pk;
            rem_cols /= pk;
            let cols = rem_cols;

            let (u, s, v) = svd_thin_f64(&c_tensor, rows, cols);
            let s_len = s.len();
            let cap = max_rank.min(s_len).max(1);

            // Suffix sums of squared singular values: `tail_sq[r] = sum_{j >= r} s[j]^2`.
            let mut tail_sq = vec![0.0_f64; s_len + 1];
            for j in (0..s_len).rev() {
                tail_sq[j] = tail_sq[j + 1] + s[j] * s[j];
            }

            let r_next = if norm_f == 0.0_f64 {
                1usize
            } else {
                let mut chosen = cap;
                for r in 1..=cap {
                    if tail_sq[r] <= delta_sq {
                        chosen = r;
                        break;
                    }
                }
                chosen
            };

            // Core k takes the first `r_next` columns of U: row-major `[r_prev * mk * nk, r_next]`,
            // which matches `[r_prev, mk, nk, r_next]` directly.
            let mut core_data = vec![0.0_f32; rows * r_next];
            for row in 0..rows {
                let src_off = row * s_len;
                let dst_off = row * r_next;
                for rr in 0..r_next {
                    core_data[dst_off + rr] = u[src_off + rr] as f32;
                }
            }
            cores.push(TensorTrainCore::new(r_prev, mk, nk, r_next, core_data)?);

            // Next residual tensor: `C_next = diag(S[0..r_next]) * V[:, 0..r_next]^T`,
            // stored row-major `[r_next, cols]`.
            let mut next_c = vec![0.0_f64; r_next * cols];
            for rr in 0..r_next {
                let sig = s[rr];
                let dst_off = rr * cols;
                for col in 0..cols {
                    next_c[dst_off + col] = sig * v[col * s_len + rr];
                }
            }

            c_tensor = next_c;
            r_prev = r_next;
        }

        // Final core k = d - 1 has shape `[r_prev, m_{d-1}, n_{d-1}, 1]`.
        let last = d - 1;
        let last_data: Vec<f32> = c_tensor.into_iter().map(|v| v as f32).collect();
        cores.push(TensorTrainCore::new(
            r_prev,
            out_modes[last],
            in_modes[last],
            1,
            last_data,
        )?);

        Ok(Self {
            cores,
            out_modes: out_modes.to_vec(),
            in_modes: in_modes.to_vec(),
        })
    }

    /// Deterministically initialize a random Tensor-Train matrix using SplitMix64 + Box-Muller,
    /// scaled so an i.i.d. unit-variance input yields unit-variance outputs (`Var(y_o) = 1`).
    ///
    /// `ranks` may be either:
    /// - full rank list of length `d + 1` with boundary ranks `ranks[0] == 1 && ranks[d] == 1`, or
    /// - internal bond ranks of length `d - 1` (boundary ranks `1` are added automatically).
    pub fn random_init(
        out_modes: &[usize],
        in_modes: &[usize],
        ranks: &[usize],
        seed: u64,
    ) -> Result<Self, String> {
        validate_modes(out_modes, in_modes)?;
        let d = out_modes.len();

        let full_ranks: Vec<usize> = if ranks.len() == d + 1 {
            if ranks[0] != 1 || ranks[d] != 1 {
                return Err(format!(
                    "boundary ranks must be 1, got r_0={} and r_{d}={}",
                    ranks[0], ranks[d]
                ));
            }
            ranks.to_vec()
        } else if ranks.len() == d - 1 {
            let mut r = Vec::with_capacity(d + 1);
            r.push(1);
            r.extend_from_slice(ranks);
            r.push(1);
            r
        } else {
            return Err(format!(
                "ranks length must be d-1 ({}) or d+1 ({}), got {}",
                d - 1,
                d + 1,
                ranks.len()
            ));
        };

        for (idx, &rk) in full_ranks.iter().enumerate() {
            if rk == 0 {
                return Err(format!("rank at index {idx} must be >= 1"));
            }
        }

        let mut rng = SplitMix64::new(seed);
        let mut cores = Vec::with_capacity(d);

        for k in 0..d {
            let r_l = full_ranks[k];
            let mk = out_modes[k];
            let nk = in_modes[k];
            let r_r = full_ranks[k + 1];
            // Product over k of sigma_k^2 * nk * sqrt(r_l * r_r) = 1 => Var(y_o) = 1.
            let std_dev = 1.0_f64 / ((nk as f64) * ((r_l * r_r) as f64).sqrt()).sqrt();
            let len = r_l * mk * nk * r_r;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                data.push((rng.next_normal_f64() * std_dev) as f32);
            }
            cores.push(TensorTrainCore::new(r_l, mk, nk, r_r, data)?);
        }

        Ok(Self {
            cores,
            out_modes: out_modes.to_vec(),
            in_modes: in_modes.to_vec(),
        })
    }

    /// Total output dimension `M = prod(out_modes)`.
    pub fn out_dim(&self) -> usize {
        self.out_modes.iter().product()
    }

    /// Total input dimension `N = prod(in_modes)`.
    pub fn in_dim(&self) -> usize {
        self.in_modes.iter().product()
    }

    /// Full rank profile `[r_0, r_1, ..., r_d]` (length `d + 1`, with `r_0 = r_d = 1`).
    pub fn ranks(&self) -> Vec<usize> {
        let mut r = Vec::with_capacity(self.cores.len() + 1);
        if let Some(first) = self.cores.first() {
            r.push(first.r_left);
            for core in &self.cores {
                r.push(core.r_right);
            }
        }
        r
    }

    /// Total number of scalar parameters stored across all TT cores.
    pub fn param_count(&self) -> usize {
        self.cores.iter().map(|c| c.data.len()).sum()
    }

    /// Equivalent dense matrix parameter count `M * N`.
    pub fn dense_param_count(&self) -> usize {
        self.out_dim() * self.in_dim()
    }

    /// Compression ratio `dense_param_count() / param_count()`.
    pub fn compression_ratio(&self) -> f64 {
        let params = self.param_count().max(1);
        (self.dense_param_count() as f64) / (params as f64)
    }

    /// Reconstruct the full row-major `M × N` dense matrix by contracting cores left-to-right.
    pub fn to_dense(&self) -> Vec<f32> {
        let mut acc = vec![1.0_f64];
        let mut out_pre = 1usize;
        let mut in_pre = 1usize;
        let mut r_prev = 1usize;

        for core in &self.cores {
            let mk = core.out_dim;
            let nk = core.in_dim;
            let r_next = core.r_right;
            let next_out = out_pre * mk;
            let next_in = in_pre * nk;
            let mut next_acc = vec![0.0_f64; next_out * next_in * r_next];

            for op in 0..out_pre {
                for ip in 0..in_pre {
                    let acc_base = (op * in_pre + ip) * r_prev;
                    for o in 0..mk {
                        let new_o = op * mk + o;
                        for i in 0..nk {
                            let new_i = ip * nk + i;
                            let dst_base = (new_o * next_in + new_i) * r_next;
                            for rl in 0..r_prev {
                                let a_val = acc[acc_base + rl];
                                let g_base = ((rl * mk + o) * nk + i) * r_next;
                                for rr in 0..r_next {
                                    next_acc[dst_base + rr] +=
                                        a_val * (core.data[g_base + rr] as f64);
                                }
                            }
                        }
                    }
                }
            }

            acc = next_acc;
            out_pre = next_out;
            in_pre = next_in;
            r_prev = r_next;
        }

        acc.into_iter().map(|v| v as f32).collect()
    }

    /// Fast matrix-free single-vector contraction `y = A x` without forming the dense matrix.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        self.forward_batch(x, 1)
    }

    /// Internal helper: compute all `d + 1` forward prefix states `H_0, ..., H_d` in `f64`.
    ///
    /// State `H_k` has shape `[batch, out_pre_k, r_k, in_suf_k]` stored row-major, where:
    /// - `out_pre_k = prod_{j < k} m_j`,
    /// - `in_suf_k = prod_{j >= k} n_j`.
    fn forward_states_f64(&self, x: &[f32], batch: usize) -> Result<Vec<Vec<f64>>, String> {
        let d = self.cores.len();
        if d == 0 {
            return Err("TensorTrainMatrix has no cores".to_string());
        }
        let in_dim = self.in_dim();
        let expected_x = batch
            .checked_mul(in_dim)
            .ok_or_else(|| "batch * in_dim overflow".to_string())?;
        if x.len() != expected_x {
            return Err(format!(
                "input length {} does not match batch * in_dim = {} * {} = {expected_x}",
                x.len(),
                batch,
                in_dim
            ));
        }

        let mut states: Vec<Vec<f64>> = Vec::with_capacity(d + 1);
        states.push(x.iter().map(|&v| v as f64).collect());

        let mut out_pre = 1usize;
        let mut in_suf = in_dim;

        for k in 0..d {
            let core = &self.cores[k];
            let r_l = core.r_left;
            let mk = core.out_dim;
            let nk = core.in_dim;
            let r_r = core.r_right;
            let next_out_pre = out_pre * mk;
            let next_in_suf = in_suf / nk;

            let prev = &states[k];
            let mut next = vec![0.0_f64; batch * next_out_pre * r_r * next_in_suf];

            let prev_b_stride = out_pre * r_l * in_suf;
            let next_b_stride = next_out_pre * r_r * next_in_suf;

            for b in 0..batch {
                let pb = b * prev_b_stride;
                let nb = b * next_b_stride;
                for op in 0..out_pre {
                    let prev_op_off = pb + op * (r_l * in_suf);
                    for o in 0..mk {
                        let next_op_off = nb + (op * mk + o) * (r_r * next_in_suf);
                        for rl in 0..r_l {
                            let prev_rl_off = prev_op_off + rl * in_suf;
                            for i in 0..nk {
                                let prev_i_off = prev_rl_off + i * next_in_suf;
                                let g_base = ((rl * mk + o) * nk + i) * r_r;
                                for rr in 0..r_r {
                                    let g_val = core.data[g_base + rr] as f64;
                                    let next_rr_off = next_op_off + rr * next_in_suf;
                                    for isuf in 0..next_in_suf {
                                        next[next_rr_off + isuf] +=
                                            prev[prev_i_off + isuf] * g_val;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            states.push(next);
            out_pre = next_out_pre;
            in_suf = next_in_suf;
        }

        Ok(states)
    }

    /// Fast matrix-free batched forward pass `Y = X A^T` mapping `[batch, N]` to `[batch, M]`.
    ///
    /// Contracts one TT core at a time in $O(\text{batch} \cdot d \cdot N \cdot n \cdot r^2)$
    /// without ever materializing the dense `M × N` matrix.
    pub fn forward_batch(&self, x: &[f32], batch: usize) -> Result<Vec<f32>, String> {
        let states = self.forward_states_f64(x, batch)?;
        let out = states.last().ok_or_else(|| "missing output state".to_string())?;
        Ok(out.iter().map(|&v| v as f32).collect())
    }

    /// Exact analytical backward pass returning `(dx, core_grads)`.
    ///
    /// Given input batch `x` (`[batch, N]`) and upstream output gradient `dy` (`[batch, M]`),
    /// computes:
    /// - `dx` of shape `[batch, N]`,
    /// - `core_grads`: `Vec<Vec<f32>>` of length `d` matching each `cores[k].data` layout.
    pub fn backward_batch(
        &self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
        let out_dim = self.out_dim();
        let expected_dy = batch
            .checked_mul(out_dim)
            .ok_or_else(|| "batch * out_dim overflow".to_string())?;
        if dy.len() != expected_dy {
            return Err(format!(
                "dy length {} does not match batch * out_dim = {} * {} = {expected_dy}",
                dy.len(),
                batch,
                out_dim
            ));
        }

        let d = self.cores.len();
        let states = self.forward_states_f64(x, batch)?;

        // Precompute `out_pre[k]` and `in_suf[k]` for `k = 0..=d`.
        let mut out_pres = vec![1usize; d + 1];
        let mut in_sufs = vec![1usize; d + 1];
        for k in 0..d {
            out_pres[k + 1] = out_pres[k] * self.out_modes[k];
        }
        for k in (0..d).rev() {
            in_sufs[k] = in_sufs[k + 1] * self.in_modes[k];
        }

        let mut core_grads: Vec<Vec<f32>> = vec![Vec::new(); d];
        let mut dh_next: Vec<f64> = dy.iter().map(|&v| v as f64).collect();

        for k in (0..d).rev() {
            let core = &self.cores[k];
            let r_l = core.r_left;
            let mk = core.out_dim;
            let nk = core.in_dim;
            let r_r = core.r_right;
            let out_pre = out_pres[k];
            let next_out_pre = out_pres[k + 1];
            let in_suf = in_sufs[k];
            let next_in_suf = in_sufs[k + 1];

            let h_k = &states[k];
            let mut dg_k = vec![0.0_f64; core.data.len()];
            let mut dh_k = vec![0.0_f64; batch * out_pre * r_l * in_suf];

            let h_b_stride = out_pre * r_l * in_suf;
            let dhn_b_stride = next_out_pre * r_r * next_in_suf;

            for b in 0..batch {
                let hb = b * h_b_stride;
                let dnb = b * dhn_b_stride;
                for op in 0..out_pre {
                    let h_op_off = hb + op * (r_l * in_suf);
                    for o in 0..mk {
                        let dhn_op_off = dnb + (op * mk + o) * (r_r * next_in_suf);
                        for rl in 0..r_l {
                            let h_rl_off = h_op_off + rl * in_suf;
                            for i in 0..nk {
                                let h_i_off = h_rl_off + i * next_in_suf;
                                let g_base = ((rl * mk + o) * nk + i) * r_r;
                                for rr in 0..r_r {
                                    let dhn_rr_off = dhn_op_off + rr * next_in_suf;
                                    let g_val = core.data[g_base + rr] as f64;
                                    let mut grad_acc = 0.0_f64;
                                    for isuf in 0..next_in_suf {
                                        let dhn_val = dh_next[dhn_rr_off + isuf];
                                        grad_acc += h_k[h_i_off + isuf] * dhn_val;
                                        dh_k[h_i_off + isuf] += dhn_val * g_val;
                                    }
                                    dg_k[g_base + rr] += grad_acc;
                                }
                            }
                        }
                    }
                }
            }

            core_grads[k] = dg_k.into_iter().map(|v| v as f32).collect();
            dh_next = dh_k;
        }

        let dx: Vec<f32> = dh_next.into_iter().map(|v| v as f32).collect();
        Ok((dx, core_grads))
    }

    /// Perform one **White (1992) 2-site DMRG adaptive-rank optimization step** on adjacent cores
    /// `(site, site + 1)`.
    ///
    /// Contracts `cores[site]` and `cores[site + 1]` into the full 2-site super-core
    /// `W[r_L, o_k, i_k, o_{k+1}, i_{k+1}, r_R]`, computes its exact gradient `dW` from the left
    /// prefix environment `H_{site}` and right suffix environment `dH_{site + 2}`, updates
    /// `W <- W - lr * dW`, and re-splits `W` via thin SVD keeping all singular values strictly
    /// greater than `svd_rel_cutoff * sigma_0` (clamped to `[1, max_rank]`).
    #[allow(clippy::too_many_arguments)]
    pub fn dmrg_two_site_step(
        &mut self,
        site: usize,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        lr: f32,
        max_rank: usize,
        svd_rel_cutoff: f64,
    ) -> Result<DmrgStepStats, String> {
        let d = self.cores.len();
        if d < 2 {
            return Err("2-site DMRG requires at least 2 cores".to_string());
        }
        if site + 1 >= d {
            return Err(format!(
                "site {site} out of bounds for 2-site DMRG on {d} cores (must satisfy site + 1 < {d})"
            ));
        }
        if max_rank == 0 {
            return Err("max_rank must be >= 1".to_string());
        }
        if !svd_rel_cutoff.is_finite() || svd_rel_cutoff < 0.0_f64 {
            return Err(format!(
                "svd_rel_cutoff must be finite and >= 0, got {svd_rel_cutoff}"
            ));
        }

        let out_dim = self.out_dim();
        let expected_dy = batch
            .checked_mul(out_dim)
            .ok_or_else(|| "batch * out_dim overflow".to_string())?;
        if dy.len() != expected_dy {
            return Err(format!(
                "dy length {} does not match batch * out_dim = {expected_dy}",
                dy.len()
            ));
        }

        // Precompute mode prefixes and suffixes.
        let mut out_pres = vec![1usize; d + 1];
        let mut in_sufs = vec![1usize; d + 1];
        for k in 0..d {
            out_pres[k + 1] = out_pres[k] * self.out_modes[k];
        }
        for k in (0..d).rev() {
            in_sufs[k] = in_sufs[k + 1] * self.in_modes[k];
        }

        // 1. Forward prefix contraction up to `H_{site}` (`states[site]`).
        let states = self.forward_states_f64(x, batch)?;
        let h_left = &states[site];

        // 2. Backward suffix contraction from `dH_d = dy` down to `dH_{site + 2}`.
        let mut dh_right: Vec<f64> = dy.iter().map(|&v| v as f64).collect();
        for k in ((site + 2)..d).rev() {
            let core = &self.cores[k];
            let r_l = core.r_left;
            let mk = core.out_dim;
            let nk = core.in_dim;
            let r_r = core.r_right;
            let out_pre = out_pres[k];
            let next_out_pre = out_pres[k + 1];
            let in_suf = in_sufs[k];
            let next_in_suf = in_sufs[k + 1];

            let mut dh_prev = vec![0.0_f64; batch * out_pre * r_l * in_suf];
            let prev_b_stride = out_pre * r_l * in_suf;
            let next_b_stride = next_out_pre * r_r * next_in_suf;

            for b in 0..batch {
                let pb = b * prev_b_stride;
                let nb = b * next_b_stride;
                for op in 0..out_pre {
                    let prev_op_off = pb + op * (r_l * in_suf);
                    for o in 0..mk {
                        let next_op_off = nb + (op * mk + o) * (r_r * next_in_suf);
                        for rl in 0..r_l {
                            let prev_rl_off = prev_op_off + rl * in_suf;
                            for i in 0..nk {
                                let prev_i_off = prev_rl_off + i * next_in_suf;
                                let g_base = ((rl * mk + o) * nk + i) * r_r;
                                for rr in 0..r_r {
                                    let next_rr_off = next_op_off + rr * next_in_suf;
                                    let g_val = core.data[g_base + rr] as f64;
                                    for isuf in 0..next_in_suf {
                                        dh_prev[prev_i_off + isuf] +=
                                            dh_right[next_rr_off + isuf] * g_val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            dh_right = dh_prev;
        }

        // 3. Contract `cores[site]` and `cores[site + 1]` into 2-site super-core `W`
        //    shaped as matrix `[r_L * m0 * n0, m1 * n1 * r_R]`.
        let g0 = &self.cores[site];
        let g1 = &self.cores[site + 1];
        let r_l = g0.r_left;
        let m0 = g0.out_dim;
        let n0 = g0.in_dim;
        let old_rank = g0.r_right;
        let m1 = g1.out_dim;
        let n1 = g1.in_dim;
        let r_r = g1.r_right;

        let w_rows = r_l * m0 * n0;
        let w_cols = m1 * n1 * r_r;
        let mut w_mat = vec![0.0_f64; w_rows * w_cols];

        for row in 0..w_rows {
            let g0_off = row * old_rank;
            let w_row_off = row * w_cols;
            for rm in 0..old_rank {
                let v0 = g0.data[g0_off + rm] as f64;
                let g1_off = rm * w_cols;
                for col in 0..w_cols {
                    w_mat[w_row_off + col] += v0 * (g1.data[g1_off + col] as f64);
                }
            }
        }

        // 4. Compute exact gradient `dW` of shape `[w_rows, w_cols]` from `h_left` and `dh_right`.
        let out_pre = out_pres[site];
        let out_pre_after = out_pres[site + 2];
        let in_suf_left = in_sufs[site];
        let in_suf_after = in_sufs[site + 2];

        let mut dw_mat = vec![0.0_f64; w_rows * w_cols];
        let hl_b_stride = out_pre * r_l * in_suf_left;
        let dhr_b_stride = out_pre_after * r_r * in_suf_after;

        for b in 0..batch {
            let hlb = b * hl_b_stride;
            let dhrb = b * dhr_b_stride;
            for op in 0..out_pre {
                let hl_op_off = hlb + op * (r_l * in_suf_left);
                for rl in 0..r_l {
                    let hl_rl_off = hl_op_off + rl * in_suf_left;
                    for o0 in 0..m0 {
                        for i0 in 0..n0 {
                            let row = (rl * m0 + o0) * n0 + i0;
                            let dw_row_off = row * w_cols;
                            for o1 in 0..m1 {
                                let dhr_o_off =
                                    dhrb + ((op * m0 + o0) * m1 + o1) * (r_r * in_suf_after);
                                for i1 in 0..n1 {
                                    let hl_i_off = hl_rl_off + (i0 * n1 + i1) * in_suf_after;
                                    let col_base = (o1 * n1 + i1) * r_r;
                                    for rr in 0..r_r {
                                        let dhr_rr_off = dhr_o_off + rr * in_suf_after;
                                        let mut acc = 0.0_f64;
                                        for isuf in 0..in_suf_after {
                                            acc += h_left[hl_i_off + isuf]
                                                * dh_right[dhr_rr_off + isuf];
                                        }
                                        dw_mat[dw_row_off + col_base + rr] += acc;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut grad_norm_sq = 0.0_f64;
        let lr_f64 = lr as f64;
        for idx in 0..w_mat.len() {
            let g = dw_mat[idx];
            grad_norm_sq += g * g;
            w_mat[idx] -= lr_f64 * g;
        }
        let grad_norm = grad_norm_sq.sqrt();

        // 5. Thin SVD of updated 2-site super-core `W_new` and dynamic rank adaptation.
        let (u, s, v) = svd_thin_f64(&w_mat, w_rows, w_cols);
        let s_len = s.len();
        let cap = max_rank.min(s_len).max(1);
        let sigma_0 = s[0];

        let new_rank = if sigma_0 == 0.0_f64 {
            1usize
        } else {
            let thresh = svd_rel_cutoff * sigma_0;
            let mut kept = 0usize;
            for &sig in s.iter().take(cap) {
                if sig > thresh {
                    kept += 1;
                } else {
                    break;
                }
            }
            kept.max(1)
        };

        let truncated_tail_energy: f64 = s[new_rank..].iter().map(|&sig| sig * sig).sum();

        // Balanced singular value split (`sqrt(S)` on each side) preserves exact `W_trunc`
        // while keeping both cores well-scaled across arbitrary sweep directions.
        let sqrt_s: Vec<f64> = s[..new_rank].iter().map(|&sig| sig.max(0.0_f64).sqrt()).collect();

        let mut new_g0_data = vec![0.0_f32; w_rows * new_rank];
        for row in 0..w_rows {
            let src_off = row * s_len;
            let dst_off = row * new_rank;
            for rm in 0..new_rank {
                new_g0_data[dst_off + rm] = (u[src_off + rm] * sqrt_s[rm]) as f32;
            }
        }

        let mut new_g1_data = vec![0.0_f32; new_rank * w_cols];
        for rm in 0..new_rank {
            let scale = sqrt_s[rm];
            let dst_off = rm * w_cols;
            for col in 0..w_cols {
                new_g1_data[dst_off + col] = (scale * v[col * s_len + rm]) as f32;
            }
        }

        self.cores[site] = TensorTrainCore::new(r_l, m0, n0, new_rank, new_g0_data)?;
        self.cores[site + 1] = TensorTrainCore::new(new_rank, m1, n1, r_r, new_g1_data)?;

        Ok(DmrgStepStats {
            site,
            old_rank,
            new_rank,
            grad_norm,
            truncated_tail_energy,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_matmul_batch(mat: &[f32], m: usize, n: usize, x: &[f32], batch: usize) -> Vec<f32> {
        let mut y = vec![0.0_f32; batch * m];
        for b in 0..batch {
            for r in 0..m {
                let mut acc = 0.0_f64;
                for c in 0..n {
                    acc += (mat[r * n + c] as f64) * (x[b * n + c] as f64);
                }
                y[b * m + r] = acc as f32;
            }
        }
        y
    }

    #[test]
    fn test_tt_svd_roundtrip_and_compression_kronecker_sum() {
        // 64 x 64 matrix with modes [4, 4, 4] x [4, 4, 4]:
        // Kronecker sum A = A0 (x) I (x) I + I (x) A1 (x) I + I (x) I (x) A2
        // has exact TT rank <= 2 everywhere, giving dramatic compression!
        let out_modes = [4usize, 4, 4];
        let in_modes = [4usize, 4, 4];
        let dim = 64usize;

        let mut rng = SplitMix64::new(0x1234_5678);
        let mut a0 = [0.0_f64; 16];
        let mut a1 = [0.0_f64; 16];
        let mut a2 = [0.0_f64; 16];
        for k in 0..16 {
            a0[k] = rng.next_normal_f64();
            a1[k] = rng.next_normal_f64();
            a2[k] = rng.next_normal_f64();
        }

        let mut dense = vec![0.0_f32; dim * dim];
        for o0 in 0..4 {
            for o1 in 0..4 {
                for o2 in 0..4 {
                    let row = (o0 * 4 + o1) * 4 + o2;
                    for i0 in 0..4 {
                        for i1 in 0..4 {
                            for i2 in 0..4 {
                                let col = (i0 * 4 + i1) * 4 + i2;
                                let mut val = 0.0_f64;
                                if o1 == i1 && o2 == i2 {
                                    val += a0[o0 * 4 + i0];
                                }
                                if o0 == i0 && o2 == i2 {
                                    val += a1[o1 * 4 + i1];
                                }
                                if o0 == i0 && o1 == i1 {
                                    val += a2[o2 * 4 + i2];
                                }
                                dense[row * dim + col] = val as f32;
                            }
                        }
                    }
                }
            }
        }

        let rel_eps = 1e-5_f64;
        let tt = TensorTrainMatrix::from_dense_tt_svd(&dense, &out_modes, &in_modes, 8, rel_eps)
            .expect("TT-SVD should succeed");
        let recon = tt.to_dense();

        let mut err_sq = 0.0_f64;
        let mut norm_sq = 0.0_f64;
        for (&a, &b) in dense.iter().zip(recon.iter()) {
            let d = (a - b) as f64;
            err_sq += d * d;
            norm_sq += (a as f64) * (a as f64);
        }
        let rel_err = (err_sq / norm_sq).sqrt();

        assert!(
            rel_err <= rel_eps,
            "TT-SVD relative Frobenius error {rel_err} exceeded rel_eps {rel_eps}"
        );
        assert!(
            tt.compression_ratio() > 5.0_f64,
            "expected > 5x compression on Kronecker-sum 64x64 matrix, got {:.2}x (ranks {:?})",
            tt.compression_ratio(),
            tt.ranks()
        );
        assert_eq!(tt.ranks(), vec![1, 2, 2, 1]);
    }

    #[test]
    fn test_forward_batch_matches_dense_nonsquare_modes() {
        let out_modes = [2usize, 3, 4]; // M = 24
        let in_modes = [3usize, 2, 5]; // N = 30
        let ranks = [1usize, 3, 4, 1];
        let tt = TensorTrainMatrix::random_init(&out_modes, &in_modes, &ranks, 42)
            .expect("random_init should succeed");

        let dense = tt.to_dense();
        let batch = 5usize;
        let n = tt.in_dim();
        let m = tt.out_dim();

        let mut rng = SplitMix64::new(99);
        let x: Vec<f32> = (0..(batch * n))
            .map(|_| rng.next_normal_f64() as f32)
            .collect();

        let y_tt = tt
            .forward_batch(&x, batch)
            .expect("forward_batch should succeed");
        let y_dense = dense_matmul_batch(&dense, m, n, &x, batch);

        let max_diff = y_tt
            .iter()
            .zip(y_dense.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            max_diff < 1e-5_f32,
            "forward_batch vs dense matmul max diff {max_diff} >= 1e-5"
        );

        // Verify single-vector `matvec` matches batch slice 0.
        let y0 = tt.matvec(&x[..n]).expect("matvec should succeed");
        let matvec_diff = y0
            .iter()
            .zip(y_tt[..m].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(matvec_diff < 1e-6_f32);
    }

    #[test]
    fn test_backward_batch_matches_central_finite_differences() {
        let out_modes = [2usize, 3, 2]; // M = 12
        let in_modes = [3usize, 2, 2]; // N = 12
        let ranks = [1usize, 2, 3, 1];
        let mut tt = TensorTrainMatrix::random_init(&out_modes, &in_modes, &ranks, 777)
            .expect("random_init should succeed");

        let batch = 3usize;
        let n = tt.in_dim();
        let m = tt.out_dim();

        let mut rng = SplitMix64::new(1337);
        let mut x: Vec<f32> = (0..(batch * n))
            .map(|_| (rng.next_normal_f64() * 0.5_f64) as f32)
            .collect();
        let dy: Vec<f32> = (0..(batch * m))
            .map(|_| (rng.next_normal_f64() * 0.5_f64) as f32)
            .collect();

        let loss = |model: &TensorTrainMatrix, inp: &[f32]| -> f64 {
            let y = model.forward_batch(inp, batch).expect("forward");
            y.iter()
                .zip(dy.iter())
                .map(|(&yv, &dv)| (yv as f64) * (dv as f64))
                .sum()
        };

        let (dx, core_grads) = tt
            .backward_batch(&x, &dy, batch)
            .expect("backward_batch should succeed");

        let eps = 1e-2_f32;

        // Check every entry of dx (L is strictly linear in each entry of x).
        let mut max_dx_err = 0.0_f64;
        for idx in 0..x.len() {
            let orig = x[idx];
            let xp = orig + eps;
            let xm = orig - eps;
            x[idx] = xp;
            let lp = loss(&tt, &x);
            x[idx] = xm;
            let lm = loss(&tt, &x);
            x[idx] = orig;

            let fd = (lp - lm) / ((xp as f64) - (xm as f64));
            let err = ((dx[idx] as f64) - fd).abs();
            if err > max_dx_err {
                max_dx_err = err;
            }
        }
        assert!(
            max_dx_err < 1e-3_f64,
            "dx max finite-diff error {max_dx_err} >= 1e-3"
        );

        // Check every entry of every core gradient (L is strictly linear in each core entry).
        let mut max_dg_err = 0.0_f64;
        for k in 0..tt.cores.len() {
            let len = tt.cores[k].data.len();
            assert_eq!(core_grads[k].len(), len);
            for idx in 0..len {
                let orig = tt.cores[k].data[idx];
                let gp = orig + eps;
                let gm = orig - eps;
                tt.cores[k].data[idx] = gp;
                let lp = loss(&tt, &x);
                tt.cores[k].data[idx] = gm;
                let lm = loss(&tt, &x);
                tt.cores[k].data[idx] = orig;

                let fd = (lp - lm) / ((gp as f64) - (gm as f64));
                let err = ((core_grads[k][idx] as f64) - fd).abs();
                if err > max_dg_err {
                    max_dg_err = err;
                }
            }
        }
        assert!(
            max_dg_err < 1e-3_f64,
            "core_grads max finite-diff error {max_dg_err} >= 1e-3"
        );
    }

    #[test]
    fn test_dmrg_two_site_grows_rank_and_lowers_loss() {
        let out_modes = [2usize, 2, 2]; // M = 8
        let in_modes = [2usize, 2, 2]; // N = 8
        let dim = 8usize;

        // Ground-truth rank-3 TT matrix.
        let target = TensorTrainMatrix::random_init(&out_modes, &in_modes, &[1, 3, 3, 1], 2025)
            .expect("target init");

        // Full-rank probe inputs: identity basis I_8 (`batch = 8`).
        let batch = dim;
        let mut x = vec![0.0_f32; batch * dim];
        for i in 0..dim {
            x[i * dim + i] = 1.0_f32;
        }
        let y_target = target.forward_batch(&x, batch).expect("target forward");

        // Student starts strictly at rank 1: `[1, 1, 1, 1]`.
        let mut student =
            TensorTrainMatrix::random_init(&out_modes, &in_modes, &[1, 1, 1, 1], 9001)
                .expect("student init");
        assert_eq!(student.ranks(), vec![1, 1, 1, 1]);

        let compute_mse = |model: &TensorTrainMatrix| -> f64 {
            let y = model.forward_batch(&x, batch).expect("student forward");
            let sq: f64 = y
                .iter()
                .zip(y_target.iter())
                .map(|(&a, &b)| {
                    let d = (a - b) as f64;
                    d * d
                })
                .sum();
            sq / (y.len() as f64)
        };

        let initial_loss = compute_mse(&student);

        // Run alternating 2-site DMRG sweeps (sites 0 -> 1 -> 0 -> 1 ...).
        // With MSE scaling `2 / 64`, effective step on W is `lr * 2 / 64 ≈ 0.078`,
        // safely below the stability bound `2 / ||G_env||_2^2` while converging rapidly.
        let lr = 2.5_f32;
        let max_rank = 4usize;
        let svd_rel_cutoff = 1e-3_f64;

        for _sweep in 0..80 {
            for site in [0usize, 1usize] {
                let y = student.forward_batch(&x, batch).expect("forward");
                let scale = 2.0_f32 / (y.len() as f32);
                let dy: Vec<f32> = y
                    .iter()
                    .zip(y_target.iter())
                    .map(|(&a, &b)| (a - b) * scale)
                    .collect();
                let stats = student
                    .dmrg_two_site_step(site, &x, &dy, batch, lr, max_rank, svd_rel_cutoff)
                    .expect("dmrg step should succeed");
                assert!(stats.new_rank >= 1 && stats.new_rank <= max_rank);
                assert!(stats.grad_norm.is_finite());
                assert!(stats.truncated_tail_energy >= 0.0_f64);
            }
        }

        let final_loss = compute_mse(&student);
        let final_ranks = student.ranks();

        assert!(
            final_ranks[1] > 1 && final_ranks[2] > 1,
            "2-site DMRG should grow internal bond ranks above 1, got {final_ranks:?}"
        );
        assert!(
            final_loss < initial_loss * 0.1_f64,
            "2-site DMRG should substantially reduce MSE: initial={initial_loss:.6}, final={final_loss:.6}, ranks={final_ranks:?}"
        );
    }
}
