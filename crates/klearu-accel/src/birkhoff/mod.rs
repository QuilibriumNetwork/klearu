//! System Z: Birkhoff–Sinkhorn Doubly Stochastic Attention & $O(1)$-Memory Implicit Differentiation.
//!
//! Projects square attention score matrices $S \in \mathbb{R}^{n \times n}$ onto the Birkhoff
//! polytope $\mathcal{B}_n = \{P \ge 0 : P \mathbf{1} = \mathbf{1},\; P^T \mathbf{1} = \mathbf{1}\}$
//! via log-domain Sinkhorn–Knopp iterations, provably eliminating attention sinks ($\|P\|_2 = 1$,
//! every column sum $= 1$).
//!
//! Differentiates through the Sinkhorn fixed point in **$O(1)$ memory with respect to iteration
//! depth** via the Implicit Function Theorem (IFT), solving the exact symmetric Schur complement
//! $(I - P^T P)\,\beta = P^T r - c$ by direct LU (`n <= 64`) or $O(n^2)$-per-step Conjugate
//! Gradient (`n > 64`).

use serde::{Deserialize, Serialize};

/// Configuration for Birkhoff–Sinkhorn forward projection and IFT backward solve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BirkhoffConfig {
    /// Softmax/Sinkhorn temperature $\tau > 0$ (`P_{ij} = exp((S_{ij} + f_i + g_j) / tau)`).
    pub tau: f64,
    /// Maximum log-domain Sinkhorn–Knopp iterations.
    pub max_iters: usize,
    /// Convergence tolerance on $\max(\|P\mathbf{1} - \mathbf{1}\|_\infty, \|P^T\mathbf{1} - \mathbf{1}\|_\infty)$.
    pub tol: f64,
    /// Maximum Conjugate Gradient iterations for large-$n$ IFT backward solves.
    pub cg_max_iters: usize,
    /// Relative residual tolerance for Conjugate Gradient in the IFT backward pass.
    pub cg_tol: f64,
}

impl Default for BirkhoffConfig {
    fn default() -> Self {
        Self {
            tau: 1.0,
            max_iters: 500,
            tol: 1e-11,
            cg_max_iters: 250,
            cg_tol: 1e-11,
        }
    }
}

/// Converged Birkhoff–Sinkhorn fixed point stored for $O(1)$-memory implicit differentiation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BirkhoffForward {
    /// Doubly stochastic matrix $P \in \mathcal{B}_n$ (row-major `[n, n]`).
    pub plan: Vec<f64>,
    /// Log row scaling potential $u_i = f_i / \tau$ (length `n`).
    pub log_u: Vec<f64>,
    /// Log column scaling potential $v_j = g_j / \tau$ (length `n`).
    pub log_v: Vec<f64>,
    /// Matrix dimension `n`.
    pub n: usize,
    /// Number of Sinkhorn–Knopp iterations executed.
    pub iters: usize,
    /// Final max absolute marginal deviation from `1.0`.
    pub max_marginal_err: f64,
}

/// Projects an $n \times n$ score matrix `scores` (row-major) onto the Birkhoff polytope
/// $\mathcal{B}_n$ via log-domain Sinkhorn–Knopp:
///
/// $$P_{ij} = \exp\left(\frac{S_{ij}}{\tau} + u_i + v_j\right)$$
pub fn sinkhorn_birkhoff_forward(
    scores: &[f64],
    n: usize,
    cfg: &BirkhoffConfig,
) -> Result<BirkhoffForward, String> {
    if n == 0 {
        return Err("matrix dimension n must be positive".into());
    }
    if scores.len() != n * n {
        return Err("scores length must equal n * n".into());
    }
    if cfg.tau <= 0.0 || !cfg.tau.is_finite() {
        return Err("cfg.tau must be positive and finite".into());
    }
    if scores.iter().any(|v| !v.is_finite()) {
        return Err("scores must be finite".into());
    }

    let inv_tau = 1.0 / cfg.tau;
    let k_log: Vec<f64> = scores.iter().map(|&s| s * inv_tau).collect();
    let mut log_u = vec![0.0_f64; n];
    let mut log_v = vec![0.0_f64; n];
    let mut iters = 0usize;

    for iter in 0..cfg.max_iters.max(1) {
        iters = iter + 1;

        // Row update: log_u[i] = -logsumexp_j(k_log[i, j] + log_v[j])
        for i in 0..n {
            let row = &k_log[i * n..(i + 1) * n];
            let mut m = f64::NEG_INFINITY;
            for j in 0..n {
                let val = row[j] + log_v[j];
                if val > m {
                    m = val;
                }
            }
            let mut sum_exp = 0.0_f64;
            for j in 0..n {
                sum_exp += (row[j] + log_v[j] - m).exp();
            }
            log_u[i] = -(m + sum_exp.ln());
        }

        // Column update: log_v[j] = -logsumexp_i(k_log[i, j] + log_u[i])
        for j in 0..n {
            let mut m = f64::NEG_INFINITY;
            for i in 0..n {
                let val = k_log[i * n + j] + log_u[i];
                if val > m {
                    m = val;
                }
            }
            let mut sum_exp = 0.0_f64;
            for i in 0..n {
                sum_exp += (k_log[i * n + j] + log_u[i] - m).exp();
            }
            log_v[j] = -(m + sum_exp.ln());
        }

        // Keep potential gauge centered to prevent floating-point drift over many iterations
        let v_mean = log_v.iter().sum::<f64>() / (n as f64);
        for u in &mut log_u {
            *u += v_mean;
        }
        for v in &mut log_v {
            *v -= v_mean;
        }

        // Check row marginal error (column sums are exact after column update)
        if iter % 2 == 0 || iter + 1 == cfg.max_iters {
            let mut max_row_err = 0.0_f64;
            for i in 0..n {
                let row = &k_log[i * n..(i + 1) * n];
                let mut m = f64::NEG_INFINITY;
                for j in 0..n {
                    let val = row[j] + log_v[j];
                    if val > m {
                        m = val;
                    }
                }
                let mut sum_exp = 0.0_f64;
                for j in 0..n {
                    sum_exp += (row[j] + log_v[j] - m).exp();
                }
                let row_sum = (log_u[i] + m + sum_exp.ln()).exp();
                let err = (row_sum - 1.0).abs();
                if err > max_row_err {
                    max_row_err = err;
                }
            }
            if max_row_err <= cfg.tol {
                break;
            }
        }
    }

    let mut plan = vec![0.0_f64; n * n];
    let mut row_sums = vec![0.0_f64; n];
    let mut col_sums = vec![0.0_f64; n];
    for i in 0..n {
        let ui = log_u[i];
        let k_row = &k_log[i * n..(i + 1) * n];
        let p_row = &mut plan[i * n..(i + 1) * n];
        for j in 0..n {
            let val = (k_row[j] + ui + log_v[j]).exp();
            p_row[j] = val;
            row_sums[i] += val;
            col_sums[j] += val;
        }
    }

    let mut max_marginal_err = 0.0_f64;
    for i in 0..n {
        max_marginal_err = max_marginal_err.max((row_sums[i] - 1.0).abs());
        max_marginal_err = max_marginal_err.max((col_sums[i] - 1.0).abs());
    }

    Ok(BirkhoffForward {
        plan,
        log_u,
        log_v,
        n,
        iters,
        max_marginal_err,
    })
}

/// Exact $O(1)$-memory Implicit Function Theorem backward pass through the Sinkhorn–Knopp
/// fixed point.
///
/// Given upstream gradient `d_plan` $= \frac{\partial \mathcal{L}}{\partial P}$ (row-major `[n, n]`),
/// solves the Schur-complement adjoint system
///
/// $$\begin{cases} \alpha + P\beta = -r \\ P^T\alpha + \beta = -c \end{cases}
/// \quad\Longrightarrow\quad
/// (I - P^T P)\,\beta = P^T r - c, \qquad \alpha = -r - P\beta,$$
///
/// where $W = P \odot \frac{\partial \mathcal{L}}{\partial P}$, $r = W\mathbf{1}$,
/// $c = W^T\mathbf{1}$, and returns
/// $\frac{\partial \mathcal{L}}{\partial S_{ij}} = \frac{P_{ij}}{\tau}(dP_{ij} + \alpha_i + \beta_j)$.
pub fn sinkhorn_birkhoff_backward(
    fwd: &BirkhoffForward,
    d_plan: &[f64],
    cfg: &BirkhoffConfig,
) -> Vec<f64> {
    let n = fwd.n;
    assert_eq!(fwd.plan.len(), n * n, "invalid BirkhoffForward plan size");
    assert_eq!(d_plan.len(), n * n, "d_plan length must equal n * n");

    if n == 1 {
        return vec![0.0];
    }

    let p = &fwd.plan;

    // r_i = sum_j P_{ij} dP_{ij},  c_j = sum_i P_{ij} dP_{ij}
    let mut r = vec![0.0_f64; n];
    let mut c = vec![0.0_f64; n];
    for i in 0..n {
        let p_row = &p[i * n..(i + 1) * n];
        let g_row = &d_plan[i * n..(i + 1) * n];
        let mut r_acc = 0.0_f64;
        for j in 0..n {
            let w = p_row[j] * g_row[j];
            r_acc += w;
            c[j] += w;
        }
        r[i] = r_acc;
    }

    // rhs = P^T r - c  (guaranteed orthogonal to 1 when P is doubly stochastic)
    let mut rhs = vec![0.0_f64; n];
    for i in 0..n {
        let ri = r[i];
        let p_row = &p[i * n..(i + 1) * n];
        for j in 0..n {
            rhs[j] += p_row[j] * ri;
        }
    }
    for j in 0..n {
        rhs[j] -= c[j];
    }
    // Enforce exact mean-zero RHS against tiny Sinkhorn residual
    let rhs_mean = rhs.iter().sum::<f64>() / (n as f64);
    for v in &mut rhs {
        *v -= rhs_mean;
    }

    // Solve (I - P^T P + (1/n) 1 1^T) beta = rhs
    let beta = if n <= 64 {
        solve_schur_direct(p, &rhs, n)
    } else {
        solve_schur_cg(p, &rhs, n, cfg.cg_max_iters, cfg.cg_tol)
    };

    // alpha = -r - P * beta
    let mut alpha = vec![0.0_f64; n];
    for i in 0..n {
        let p_row = &p[i * n..(i + 1) * n];
        let mut pb = 0.0_f64;
        for j in 0..n {
            pb += p_row[j] * beta[j];
        }
        alpha[i] = -r[i] - pb;
    }

    // dS_{ij} = (P_{ij} / tau) * (dP_{ij} + alpha_i + beta_j)
    let inv_tau = 1.0 / cfg.tau;
    let mut d_scores = vec![0.0_f64; n * n];
    for i in 0..n {
        let ai = alpha[i];
        let base = i * n;
        for j in 0..n {
            let idx = base + j;
            d_scores[idx] = p[idx] * inv_tau * (d_plan[idx] + ai + beta[j]);
        }
    }
    d_scores
}

/// Solves `(I - P^T P + (1/n) 1 1^T) beta = rhs` directly via Gaussian elimination with partial
/// pivoting (exact for small/medium `n <= 64`).
fn solve_schur_direct(p: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
    let inv_n = 1.0 / (n as f64);
    let mut a = vec![inv_n; n * n];
    for i in 0..n {
        a[i * n + i] += 1.0;
    }
    // Subtract P^T P
    for k in 0..n {
        let p_row = &p[k * n..(k + 1) * n];
        for i in 0..n {
            let pki = p_row[i];
            if pki == 0.0 {
                continue;
            }
            let a_row = &mut a[i * n..(i + 1) * n];
            for j in 0..n {
                a_row[j] -= pki * p_row[j];
            }
        }
    }

    let mut b = rhs.to_vec();
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_abs = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if piv_row != col {
            for j in col..n {
                a.swap(col * n + j, piv_row * n + j);
            }
            b.swap(col, piv_row);
        }
        let piv = a[col * n + col];
        if piv.abs() < 1e-14 {
            // Near-permutation boundary regularization safeguard
            a[col * n + col] = if piv >= 0.0 { 1e-14 } else { -1e-14 };
        }
        let piv = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / piv;
            a[r * n + col] = 0.0;
            for j in (col + 1)..n {
                a[r * n + j] -= factor * a[col * n + j];
            }
            b[r] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n {
            sum -= a[r * n + c] * x[c];
        }
        x[r] = sum / a[r * n + r];
    }
    x
}

/// Matrix-free Conjugate Gradient solver for `(I - P^T P + (1/n) 1 1^T) beta = rhs` in $O(n^2)$
/// per iteration (never forms $P^T P$).
fn solve_schur_cg(p: &[f64], rhs: &[f64], n: usize, max_iters: usize, tol: f64) -> Vec<f64> {
    let b_norm = rhs.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if b_norm == 0.0 {
        return vec![0.0; n];
    }

    let mut x = vec![0.0_f64; n];
    let mut r = rhs.to_vec();
    let mut dir = r.clone();
    let mut tmp = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];

    let mut rs_old: f64 = r.iter().map(|&v| v * v).sum();
    let abs_tol = tol * b_norm.max(1.0);
    let inv_n = 1.0 / (n as f64);

    for _ in 0..max_iters.max(n) {
        if rs_old.sqrt() <= abs_tol {
            break;
        }

        // tmp = P * dir
        for i in 0..n {
            let p_row = &p[i * n..(i + 1) * n];
            let mut acc = 0.0_f64;
            for j in 0..n {
                acc += p_row[j] * dir[j];
            }
            tmp[i] = acc;
        }
        // ap = dir - P^T * tmp + mean(dir)
        let dir_mean = dir.iter().sum::<f64>() * inv_n;
        for j in 0..n {
            ap[j] = dir[j] + dir_mean;
        }
        for i in 0..n {
            let ti = tmp[i];
            let p_row = &p[i * n..(i + 1) * n];
            for j in 0..n {
                ap[j] -= p_row[j] * ti;
            }
        }

        let denom: f64 = dir.iter().zip(ap.iter()).map(|(&a, &b)| a * b).sum();
        if denom <= 1e-30 {
            break;
        }
        let step = rs_old / denom;
        let mut rs_new = 0.0_f64;
        for i in 0..n {
            x[i] += step * dir[i];
            r[i] -= step * ap[i];
            rs_new += r[i] * r[i];
        }
        if rs_new.sqrt() <= abs_tol {
            break;
        }
        let beta_cg = rs_new / rs_old;
        for i in 0..n {
            dir[i] = r[i] + beta_cg * dir[i];
        }
        rs_old = rs_new;
    }

    // Project out any tiny drift along the constant vector
    let x_mean = x.iter().sum::<f64>() * inv_n;
    for v in &mut x {
        *v -= x_mean;
    }
    x
}

/// Forward pass of doubly stochastic Birkhoff attention:
/// $S = \frac{1}{\sqrt{d_k}} Q K^T$, $P = \operatorname{Sinkhorn}(S; \tau) \in \mathcal{B}_n$,
/// $O = P V$.
///
/// - `q`: `[n, d_k]` row-major
/// - `k`: `[n, d_k]` row-major
/// - `v`: `[n, d_v]` row-major
///
/// Returns `(output [n, d_v], BirkhoffForward)`.
pub fn birkhoff_attention_forward(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    n: usize,
    d_k: usize,
    d_v: usize,
    cfg: &BirkhoffConfig,
) -> Result<(Vec<f64>, BirkhoffForward), String> {
    if n == 0 || d_k == 0 || d_v == 0 {
        return Err("n, d_k, and d_v must be positive".into());
    }
    if q.len() != n * d_k || k.len() != n * d_k || v.len() != n * d_v {
        return Err("q, k, or v dimension mismatch".into());
    }

    let scale = 1.0 / (d_k as f64).sqrt();
    let mut scores = vec![0.0_f64; n * n];
    for i in 0..n {
        let qi = &q[i * d_k..(i + 1) * d_k];
        let s_row = &mut scores[i * n..(i + 1) * n];
        for j in 0..n {
            let kj = &k[j * d_k..(j + 1) * d_k];
            let mut dot = 0.0_f64;
            for r in 0..d_k {
                dot += qi[r] * kj[r];
            }
            s_row[j] = dot * scale;
        }
    }

    let fwd = sinkhorn_birkhoff_forward(&scores, n, cfg)?;

    let mut out = vec![0.0_f64; n * d_v];
    for i in 0..n {
        let p_row = &fwd.plan[i * n..(i + 1) * n];
        let o_row = &mut out[i * d_v..(i + 1) * d_v];
        for j in 0..n {
            let pij = p_row[j];
            let vj = &v[j * d_v..(j + 1) * d_v];
            for c in 0..d_v {
                o_row[c] += pij * vj[c];
            }
        }
    }

    Ok((out, fwd))
}

/// Exact $O(1)$-memory backward pass of Birkhoff attention returning `(dQ, dK, dV)`.
#[allow(clippy::too_many_arguments)]
pub fn birkhoff_attention_backward(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    fwd: &BirkhoffForward,
    d_out: &[f64],
    n: usize,
    d_k: usize,
    d_v: usize,
    cfg: &BirkhoffConfig,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    assert_eq!(fwd.n, n, "BirkhoffForward size mismatch");
    assert_eq!(q.len(), n * d_k);
    assert_eq!(k.len(), n * d_k);
    assert_eq!(v.len(), n * d_v);
    assert_eq!(d_out.len(), n * d_v);

    // dV = P^T * dO  (n x d_v)
    let mut d_v_grad = vec![0.0_f64; n * d_v];
    for i in 0..n {
        let p_row = &fwd.plan[i * n..(i + 1) * n];
        let do_row = &d_out[i * d_v..(i + 1) * d_v];
        for j in 0..n {
            let pij = p_row[j];
            let dv_row = &mut d_v_grad[j * d_v..(j + 1) * d_v];
            for c in 0..d_v {
                dv_row[c] += pij * do_row[c];
            }
        }
    }

    // dP = dO * V^T  (n x n)
    let mut d_plan = vec![0.0_f64; n * n];
    for i in 0..n {
        let do_row = &d_out[i * d_v..(i + 1) * d_v];
        let dp_row = &mut d_plan[i * n..(i + 1) * n];
        for j in 0..n {
            let vj = &v[j * d_v..(j + 1) * d_v];
            let mut dot = 0.0_f64;
            for c in 0..d_v {
                dot += do_row[c] * vj[c];
            }
            dp_row[j] = dot;
        }
    }

    // Exact IFT backward through Sinkhorn fixed point
    let d_scores = sinkhorn_birkhoff_backward(fwd, &d_plan, cfg);

    // dQ = (1/sqrt(d_k)) * dS * K,  dK = (1/sqrt(d_k)) * dS^T * Q
    let scale = 1.0 / (d_k as f64).sqrt();
    let mut d_q = vec![0.0_f64; n * d_k];
    let mut d_k_grad = vec![0.0_f64; n * d_k];

    for i in 0..n {
        let ds_row = &d_scores[i * n..(i + 1) * n];
        let qi = &q[i * d_k..(i + 1) * d_k];
        let dq_row = &mut d_q[i * d_k..(i + 1) * d_k];
        for j in 0..n {
            let ds_ij = ds_row[j] * scale;
            let kj = &k[j * d_k..(j + 1) * d_k];
            let dk_row = &mut d_k_grad[j * d_k..(j + 1) * d_k];
            for r in 0..d_k {
                dq_row[r] += ds_ij * kj[r];
                dk_row[r] += ds_ij * qi[r];
            }
        }
    }

    (d_q, d_k_grad, d_v_grad)
}

/// Computes attention-sink diagnostics for an $n \times n$ attention matrix `attn` (row-major):
/// returns `(max_col_sum, col_sum_std, estimated_spectral_norm)`.
///
/// For any doubly stochastic matrix $P \in \mathcal{B}_n$, `max_col_sum == 1.0`,
/// `col_sum_std == 0.0`, and `estimated_spectral_norm == 1.0`.
pub fn attention_sink_metrics(attn: &[f64], n: usize) -> (f64, f64, f64) {
    assert_eq!(attn.len(), n * n, "attn length must equal n * n");
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }

    let mut col_sums = vec![0.0_f64; n];
    for i in 0..n {
        let row = &attn[i * n..(i + 1) * n];
        for j in 0..n {
            col_sums[j] += row[j];
        }
    }

    let max_col_sum = col_sums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = col_sums.iter().sum::<f64>() / (n as f64);
    let var = col_sums
        .iter()
        .map(|&s| (s - mean) * (s - mean))
        .sum::<f64>()
        / (n as f64);
    let col_sum_std = var.sqrt();

    // Estimate largest singular value ||A||_2 via power iteration on A^T A
    // Deterministic non-degenerate initial vector (uniform + tiny deterministic perturbation)
    let mut v = vec![0.0_f64; n];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for vj in &mut v {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
        *vj = 1.0 + 0.1 * (u - 0.5);
    }
    let norm0 = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm0 > 0.0 {
        for vj in &mut v {
            *vj /= norm0;
        }
    }

    let mut av = vec![0.0_f64; n];
    let mut at_av = vec![0.0_f64; n];
    let mut sigma = 0.0_f64;

    for _ in 0..120 {
        // av = A * v
        for i in 0..n {
            let row = &attn[i * n..(i + 1) * n];
            let mut acc = 0.0_f64;
            for j in 0..n {
                acc += row[j] * v[j];
            }
            av[i] = acc;
        }
        let next_sigma = av.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if next_sigma <= 1e-30 {
            sigma = 0.0;
            break;
        }

        // at_av = A^T * av
        at_av.fill(0.0);
        for i in 0..n {
            let avi = av[i];
            let row = &attn[i * n..(i + 1) * n];
            for j in 0..n {
                at_av[j] += row[j] * avi;
            }
        }
        let nrm = at_av.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm <= 1e-30 {
            sigma = next_sigma;
            break;
        }
        for j in 0..n {
            v[j] = at_av[j] / nrm;
        }

        if (next_sigma - sigma).abs() <= 1e-13 * next_sigma.max(1.0) {
            sigma = next_sigma;
            break;
        }
        sigma = next_sigma;
    }

    (max_col_sum, col_sum_std, sigma)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_normal(&mut self) -> f64 {
            let u1 = (((self.next_u64() >> 11) + 1) as f64) / ((1u64 << 53) as f64);
            let u2 = (((self.next_u64() >> 11) + 1) as f64) / ((1u64 << 53) as f64);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    fn row_softmax(scores: &[f64], n: usize, tau: f64) -> Vec<f64> {
        let mut out = vec![0.0_f64; n * n];
        for i in 0..n {
            let row = &scores[i * n..(i + 1) * n];
            let m = row
                .iter()
                .map(|&v| v / tau)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for j in 0..n {
                let e = (row[j] / tau - m).exp();
                out[i * n + j] = e;
                sum += e;
            }
            for j in 0..n {
                out[i * n + j] /= sum;
            }
        }
        out
    }

    #[test]
    fn birkhoff_forward_is_exact_doubly_stochastic_and_eliminates_attention_sink() {
        let mut rng = SplitMix64::new(0xB18C_0FF0_0001);
        let n = 16;
        let mut scores: Vec<f64> = (0..n * n).map(|_| 0.4 * rng.next_normal()).collect();

        // Inject a strong attention sink on column 0 (huge logit bias on token 0)
        for i in 0..n {
            scores[i * n] += 5.5;
        }

        let softmax_attn = row_softmax(&scores, n, 1.0);
        let (sm_max_col, sm_col_std, sm_spec) = attention_sink_metrics(&softmax_attn, n);
        assert!(
            sm_max_col > 10.0,
            "softmax should exhibit attention sink > 10.0, got {sm_max_col}"
        );
        assert!(sm_col_std > 2.0);
        assert!(sm_spec > 2.5);

        let cfg = BirkhoffConfig {
            tau: 1.0,
            max_iters: 1000,
            tol: 1e-12,
            ..BirkhoffConfig::default()
        };
        let fwd = sinkhorn_birkhoff_forward(&scores, n, &cfg).expect("Sinkhorn must succeed");
        assert!(
            fwd.max_marginal_err < 1e-10,
            "marginal error too high: {}",
            fwd.max_marginal_err
        );

        // Verify exact row and column sums = 1.0
        for i in 0..n {
            let rsum: f64 = fwd.plan[i * n..(i + 1) * n].iter().sum();
            let csum: f64 = (0..n).map(|r| fwd.plan[r * n + i]).sum();
            assert!((rsum - 1.0).abs() < 1e-10);
            assert!((csum - 1.0).abs() < 1e-10);
        }

        let (bk_max_col, bk_col_std, bk_spec) = attention_sink_metrics(&fwd.plan, n);
        assert!((bk_max_col - 1.0).abs() < 1e-10);
        assert!(bk_col_std < 1e-10);
        assert!(
            bk_spec <= 1.0 + 1e-9,
            "doubly stochastic spectral norm must be <= 1.0, got {bk_spec}"
        );
    }

    #[test]
    fn sinkhorn_ift_backward_matches_central_finite_differences_direct_and_cg() {
        let mut rng = SplitMix64::new(0x1F7B_AC40_0002);
        let n = 6;
        let scores: Vec<f64> = (0..n * n).map(|_| 0.7 * rng.next_normal()).collect();
        let weight: Vec<f64> = (0..n * n).map(|_| rng.next_normal()).collect();

        for &tau in &[0.7, 1.3] {
            let cfg = BirkhoffConfig {
                tau,
                max_iters: 2000,
                tol: 1e-13,
                cg_max_iters: 500,
                cg_tol: 1e-13,
            };

            let fwd = sinkhorn_birkhoff_forward(&scores, n, &cfg).unwrap();
            let d_scores = sinkhorn_birkhoff_backward(&fwd, &weight, &cfg);

            // Also verify CG Schur solver matches direct Schur solver to machine precision
            let mut r = vec![0.0; n];
            let mut c = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    let w = fwd.plan[i * n + j] * weight[i * n + j];
                    r[i] += w;
                    c[j] += w;
                }
            }
            let mut rhs = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    rhs[j] += fwd.plan[i * n + j] * r[i];
                }
            }
            for j in 0..n {
                rhs[j] -= c[j];
            }
            let beta_direct = solve_schur_direct(&fwd.plan, &rhs, n);
            let beta_cg = solve_schur_cg(&fwd.plan, &rhs, n, 500, 1e-13);
            for j in 0..n {
                assert!(
                    (beta_direct[j] - beta_cg[j]).abs() < 1e-10,
                    "CG vs direct Schur mismatch at {j}: {} vs {}",
                    beta_direct[j],
                    beta_cg[j]
                );
            }

            // Central finite-difference verification on every single entry of S
            let h = 1e-6;
            let loss_fn = |s: &[f64]| -> f64 {
                let f = sinkhorn_birkhoff_forward(s, n, &cfg).unwrap();
                f.plan
                    .iter()
                    .zip(weight.iter())
                    .map(|(&p, &w)| p * w)
                    .sum()
            };

            let mut max_err = 0.0_f64;
            for idx in 0..(n * n) {
                let mut sp = scores.clone();
                let mut sm = scores.clone();
                sp[idx] += h;
                sm[idx] -= h;
                let fd = (loss_fn(&sp) - loss_fn(&sm)) / (2.0 * h);
                let err = (d_scores[idx] - fd).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 1e-6,
                "IFT backward mismatch for tau={tau}: max_err={max_err}"
            );
        }
    }

    #[test]
    fn birkhoff_attention_backward_matches_finite_differences_for_q_k_v() {
        let mut rng = SplitMix64::new(0xA77E_2710_0003);
        let n = 5;
        let d_k = 4;
        let d_v = 3;

        let q: Vec<f64> = (0..n * d_k).map(|_| 0.5 * rng.next_normal()).collect();
        let k: Vec<f64> = (0..n * d_k).map(|_| 0.5 * rng.next_normal()).collect();
        let v: Vec<f64> = (0..n * d_v).map(|_| 0.5 * rng.next_normal()).collect();
        let d_out: Vec<f64> = (0..n * d_v).map(|_| rng.next_normal()).collect();

        let cfg = BirkhoffConfig {
            tau: 0.85,
            max_iters: 2000,
            tol: 1e-13,
            cg_max_iters: 500,
            cg_tol: 1e-13,
        };

        let (_out, fwd) = birkhoff_attention_forward(&q, &k, &v, n, d_k, d_v, &cfg).unwrap();
        let (dq, dk, dv) =
            birkhoff_attention_backward(&q, &k, &v, &fwd, &d_out, n, d_k, d_v, &cfg);

        let loss = |qq: &[f64], kk: &[f64], vv: &[f64]| -> f64 {
            let (o, _) = birkhoff_attention_forward(qq, kk, vv, n, d_k, d_v, &cfg).unwrap();
            o.iter().zip(d_out.iter()).map(|(&a, &b)| a * b).sum()
        };

        let h = 1e-6;
        let mut max_dq_err = 0.0_f64;
        for idx in 0..q.len() {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[idx] += h;
            qm[idx] -= h;
            let fd = (loss(&qp, &k, &v) - loss(&qm, &k, &v)) / (2.0 * h);
            max_dq_err = max_dq_err.max((dq[idx] - fd).abs());
        }

        let mut max_dk_err = 0.0_f64;
        for idx in 0..k.len() {
            let mut kp = k.clone();
            let mut km = k.clone();
            kp[idx] += h;
            km[idx] -= h;
            let fd = (loss(&q, &kp, &v) - loss(&q, &km, &v)) / (2.0 * h);
            max_dk_err = max_dk_err.max((dk[idx] - fd).abs());
        }

        let mut max_dv_err = 0.0_f64;
        for idx in 0..v.len() {
            let mut vp = v.clone();
            let mut vm = v.clone();
            vp[idx] += h;
            vm[idx] -= h;
            let fd = (loss(&q, &k, &vp) - loss(&q, &k, &vm)) / (2.0 * h);
            max_dv_err = max_dv_err.max((dv[idx] - fd).abs());
        }

        assert!(max_dq_err < 1e-6, "dQ error too large: {max_dq_err}");
        assert!(max_dk_err < 1e-6, "dK error too large: {max_dk_err}");
        assert!(max_dv_err < 1e-6, "dV error too large: {max_dv_err}");
    }

    #[test]
    fn large_n_cg_backward_path_matches_finite_differences() {
        // Exercises the n > 64 CG Schur solver path in sinkhorn_birkhoff_backward
        let mut rng = SplitMix64::new(0xC6_0000_0065);
        let n = 66;
        let scores: Vec<f64> = (0..n * n).map(|_| 0.3 * rng.next_normal()).collect();
        let weight: Vec<f64> = (0..n * n).map(|_| rng.next_normal()).collect();
        let cfg = BirkhoffConfig {
            tau: 1.0,
            max_iters: 1000,
            tol: 1e-13,
            cg_max_iters: 500,
            cg_tol: 1e-12,
        };
        let fwd = sinkhorn_birkhoff_forward(&scores, n, &cfg).unwrap();
        let d_scores = sinkhorn_birkhoff_backward(&fwd, &weight, &cfg);

        let h = 1e-6;
        let loss_fn = |s: &[f64]| -> f64 {
            let f = sinkhorn_birkhoff_forward(s, n, &cfg).unwrap();
            f.plan
                .iter()
                .zip(weight.iter())
                .map(|(&p, &w)| p * w)
                .sum()
        };

        for &idx in &[0usize, 7, 133, 2000, n * n - 1] {
            let mut sp = scores.clone();
            let mut sm = scores.clone();
            sp[idx] += h;
            sm[idx] -= h;
            let fd = (loss_fn(&sp) - loss_fn(&sm)) / (2.0 * h);
            assert!(
                (d_scores[idx] - fd).abs() < 1e-6,
                "large-n CG backward mismatch at {idx}: {} vs {fd}",
                d_scores[idx]
            );
        }
    }
}
