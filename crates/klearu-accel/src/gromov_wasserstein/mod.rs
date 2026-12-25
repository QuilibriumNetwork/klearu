//! System X: Gromov–Wasserstein & Fused-GW Cross-Space Structural Alignment (`GW-JEPA`).
//!
//! Solves entropic Gromov–Wasserstein (Peyré, Cuturi & Solomon 2016) and Fused Gromov–Wasserstein
//! (Vayer et al. 2019) optimal transport between metric measure spaces of **different ambient
//! dimensions** ($X \in \mathbb{R}^{n \times d_1}$, $Y \in \mathbb{R}^{m \times d_2}$) with zero
//! paired supervision:
//!
//! - Exact $O(n^2 m + n m^2)$ tensor-matrix contraction
//!   $L(C_X, C_Y) \otimes T = (C_X^{\odot 2} p)\mathbf{1}_m^T + \mathbf{1}_n (C_Y^{\odot 2} q)^T - 2 C_X T C_Y^T$.
//! - Log-domain stabilized inner Sinkhorn projection ([`log_sinkhorn_plan`]).
//! - Unsupervised cross-space projection via barycentric mapping ([`barycentric_cross_space_map`])
//!   and ridge-regularized linear bridge estimation ([`fit_gw_linear_bridge`]).

use serde::{Deserialize, Serialize};

/// Configuration for entropic Gromov–Wasserstein and Fused-GW solvers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GwConfig {
    /// Entropic regularization strength $\varepsilon > 0$.
    pub eps: f64,
    /// Maximum outer GW mirror-descent / fixed-point iterations.
    pub max_outer_iters: usize,
    /// Maximum inner log-Sinkhorn scaling iterations per outer step.
    pub max_sinkhorn_iters: usize,
    /// Stopping tolerance on $\|T^{(k+1)} - T^{(k)}\|_F$ (or $L_1$).
    pub outer_tol: f64,
    /// Stopping tolerance on inner Sinkhorn marginal error.
    pub sinkhorn_tol: f64,
    /// Structural weight $\alpha \in [0, 1]$ for Fused-GW (`1.0` = pure GW, `0.0` = pure OT).
    pub alpha_fgw: f64,
}

impl Default for GwConfig {
    fn default() -> Self {
        Self {
            eps: 0.05,
            max_outer_iters: 100,
            max_sinkhorn_iters: 300,
            outer_tol: 1e-7,
            sinkhorn_tol: 1e-9,
            alpha_fgw: 1.0,
        }
    }
}

/// Solution returned by [`entropic_gromov_wasserstein`] and [`fused_gromov_wasserstein`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GwResult {
    /// Optimal coupling matrix $T \in \mathbb{R}^{n \times m}$ (row-major).
    pub transport_plan: Vec<f64>,
    /// Number of source points $n$.
    pub n: usize,
    /// Number of target points $m$.
    pub m: usize,
    /// Objective value: $\text{GW}_2^2(C_X, p, C_Y, q; T)$ for pure GW, or
    /// $(1-\alpha)\langle M_{\text{feat}}, T\rangle + \alpha\,\text{GW}_2^2(T)$ for Fused-GW.
    pub gw_distance_sq: f64,
    /// Number of outer iterations executed.
    pub outer_iters: usize,
    /// Maximum absolute marginal violation $\max(\|T\mathbf{1}_m - p\|_\infty, \|T^T\mathbf{1}_n - q\|_\infty)$.
    pub marginal_err: f64,
}

/// Computes the symmetric $n \times n$ pairwise distance matrix (row-major) for `n` points in
/// $\mathbb{R}^d$ (row-major `[n, d]`).
///
/// - `cosine = false`: Euclidean distance $\|x_i - x_j\|_2$.
/// - `cosine = true`: cosine distance $1 - \frac{\langle x_i, x_j\rangle}{\|x_i\|_2 \|x_j\|_2}$.
pub fn pairwise_distance_matrix(pts: &[f64], n: usize, d: usize, cosine: bool) -> Vec<f64> {
    assert_eq!(pts.len(), n * d, "pts length must equal n * d");
    let mut dist = vec![0.0_f64; n * n];
    if !cosine {
        for i in 0..n {
            let xi = &pts[i * d..(i + 1) * d];
            for j in (i + 1)..n {
                let xj = &pts[j * d..(j + 1) * d];
                let mut sq = 0.0_f64;
                for k in 0..d {
                    let diff = xi[k] - xj[k];
                    sq += diff * diff;
                }
                let val = sq.sqrt();
                dist[i * n + j] = val;
                dist[j * n + i] = val;
            }
        }
    } else {
        let mut norms = vec![0.0_f64; n];
        for i in 0..n {
            let xi = &pts[i * d..(i + 1) * d];
            norms[i] = xi.iter().map(|&v| v * v).sum::<f64>().sqrt();
        }
        for i in 0..n {
            let xi = &pts[i * d..(i + 1) * d];
            let ni = norms[i];
            for j in (i + 1)..n {
                let xj = &pts[j * d..(j + 1) * d];
                let nj = norms[j];
                let val = if ni == 0.0 || nj == 0.0 {
                    1.0
                } else {
                    let mut dot = 0.0_f64;
                    for k in 0..d {
                        dot += xi[k] * xj[k];
                    }
                    (1.0 - (dot / (ni * nj)).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
                };
                dist[i * n + j] = val;
                dist[j * n + i] = val;
            }
        }
    }
    dist
}

/// Computes the exact $O(n^2 m + n m^2)$ Peyré–Cuturi–Solomon tensor-matrix contraction
/// $L(C_X, C_Y) \otimes T = (C_X^{\odot 2} p)\mathbf{1}_m^T + \mathbf{1}_n (C_Y^{\odot 2} q)^T - 2 C_X T C_Y^T$
/// for squared loss $L(a, b) = (a - b)^2$.
pub fn gw_tensor_product(
    cx: &[f64],
    p: &[f64],
    cy: &[f64],
    q: &[f64],
    plan: &[f64],
    n: usize,
    m: usize,
) -> Vec<f64> {
    let const_c = gw_const_term(cx, p, cy, q, n, m);
    gw_tensor_product_with_const(cx, cy, &const_c, plan, n, m)
}

fn gw_const_term(cx: &[f64], p: &[f64], cy: &[f64], q: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut cx2_p = vec![0.0_f64; n];
    for i in 0..n {
        let row = &cx[i * n..(i + 1) * n];
        let mut acc = 0.0_f64;
        for k in 0..n {
            acc += row[k] * row[k] * p[k];
        }
        cx2_p[i] = acc;
    }
    let mut cy2_q = vec![0.0_f64; m];
    for j in 0..m {
        let row = &cy[j * m..(j + 1) * m];
        let mut acc = 0.0_f64;
        for l in 0..m {
            acc += row[l] * row[l] * q[l];
        }
        cy2_q[j] = acc;
    }
    let mut out = vec![0.0_f64; n * m];
    for i in 0..n {
        let c_i = cx2_p[i];
        let row = &mut out[i * m..(i + 1) * m];
        for j in 0..m {
            row[j] = c_i + cy2_q[j];
        }
    }
    out
}

fn gw_tensor_product_with_const(
    cx: &[f64],
    cy: &[f64],
    const_c: &[f64],
    plan: &[f64],
    n: usize,
    m: usize,
) -> Vec<f64> {
    // tmp = C_X * T  (n x m)
    let mut tmp = vec![0.0_f64; n * m];
    for i in 0..n {
        let cx_row = &cx[i * n..(i + 1) * n];
        let tmp_row = &mut tmp[i * m..(i + 1) * m];
        for k in 0..n {
            let c_ik = cx_row[k];
            if c_ik == 0.0 {
                continue;
            }
            let t_row = &plan[k * m..(k + 1) * m];
            for j in 0..m {
                tmp_row[j] += c_ik * t_row[j];
            }
        }
    }

    // out = const_c - 2 * tmp * C_Y^T  (n x m)
    let mut out = const_c.to_vec();
    for i in 0..n {
        let tmp_row = &tmp[i * m..(i + 1) * m];
        let out_row = &mut out[i * m..(i + 1) * m];
        for j in 0..m {
            let cy_row = &cy[j * m..(j + 1) * m];
            let mut acc = 0.0_f64;
            for l in 0..m {
                acc += tmp_row[l] * cy_row[l];
            }
            out_row[j] -= 2.0 * acc;
        }
    }
    out
}

/// Log-stabilized Sinkhorn–Knopp projection solving
/// $\arg\min_{T \in \Pi(p, q)} \langle M, T \rangle + \varepsilon \sum_{i,j} T_{ij}(\ln T_{ij} - 1)$.
///
/// Returns `(plan, marginal_err)`.
#[allow(clippy::too_many_arguments)]
pub fn log_sinkhorn_plan(
    cost: &[f64],
    p: &[f64],
    q: &[f64],
    n: usize,
    m: usize,
    eps: f64,
    max_iters: usize,
    tol: f64,
) -> Result<(Vec<f64>, f64), String> {
    if cost.len() != n * m || p.len() != n || q.len() != m {
        return Err("dimension mismatch in log_sinkhorn_plan".into());
    }
    if n == 0 || m == 0 {
        return Err("empty marginals in log_sinkhorn_plan".into());
    }
    if eps <= 0.0 || !eps.is_finite() {
        return Err("eps must be positive and finite".into());
    }

    let inv_eps = 1.0 / eps;
    let k_log: Vec<f64> = cost.iter().map(|&c| -c * inv_eps).collect();
    let log_p: Vec<f64> = p
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();
    let log_q: Vec<f64> = q
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();

    let mut u = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; m];

    for iter in 0..max_iters.max(1) {
        // Row update: u_i = ln p_i - logsumexp_j(k_log[i,j] + v_j)
        for i in 0..n {
            if p[i] <= 0.0 {
                u[i] = f64::NEG_INFINITY;
                continue;
            }
            let row = &k_log[i * m..(i + 1) * m];
            let mut max_val = f64::NEG_INFINITY;
            for j in 0..m {
                if q[j] > 0.0 {
                    let s = row[j] + v[j];
                    if s > max_val {
                        max_val = s;
                    }
                }
            }
            let mut sum_exp = 0.0_f64;
            for j in 0..m {
                if q[j] > 0.0 {
                    sum_exp += (row[j] + v[j] - max_val).exp();
                }
            }
            u[i] = log_p[i] - (max_val + sum_exp.ln());
        }

        // Column update: v_j = ln q_j - logsumexp_i(k_log[i,j] + u_i)
        for j in 0..m {
            if q[j] <= 0.0 {
                v[j] = f64::NEG_INFINITY;
                continue;
            }
            let mut max_val = f64::NEG_INFINITY;
            for i in 0..n {
                if p[i] > 0.0 {
                    let s = k_log[i * m + j] + u[i];
                    if s > max_val {
                        max_val = s;
                    }
                }
            }
            let mut sum_exp = 0.0_f64;
            for i in 0..n {
                if p[i] > 0.0 {
                    sum_exp += (k_log[i * m + j] + u[i] - max_val).exp();
                }
            }
            v[j] = log_q[j] - (max_val + sum_exp.ln());
        }

        // Check convergence every 5 iterations (and on final iter)
        if iter % 5 == 0 || iter + 1 == max_iters {
            let mut max_row_err = 0.0_f64;
            for i in 0..n {
                if p[i] <= 0.0 {
                    continue;
                }
                let row = &k_log[i * m..(i + 1) * m];
                let mut max_val = f64::NEG_INFINITY;
                for j in 0..m {
                    if q[j] > 0.0 {
                        let s = row[j] + v[j];
                        if s > max_val {
                            max_val = s;
                        }
                    }
                }
                let mut sum_exp = 0.0_f64;
                for j in 0..m {
                    if q[j] > 0.0 {
                        sum_exp += (row[j] + v[j] - max_val).exp();
                    }
                }
                let row_sum = (u[i] + max_val + sum_exp.ln()).exp();
                let err = (row_sum - p[i]).abs();
                if err > max_row_err {
                    max_row_err = err;
                }
            }
            if max_row_err <= tol {
                break;
            }
        }
    }

    let mut plan = vec![0.0_f64; n * m];
    let mut row_sums = vec![0.0_f64; n];
    let mut col_sums = vec![0.0_f64; m];
    for i in 0..n {
        if p[i] <= 0.0 {
            continue;
        }
        let ui = u[i];
        for j in 0..m {
            if q[j] <= 0.0 {
                continue;
            }
            let val = (k_log[i * m + j] + ui + v[j]).exp();
            plan[i * m + j] = val;
            row_sums[i] += val;
            col_sums[j] += val;
        }
    }

    let mut marg_err = 0.0_f64;
    for i in 0..n {
        marg_err = marg_err.max((row_sums[i] - p[i]).abs());
    }
    for j in 0..m {
        marg_err = marg_err.max((col_sums[j] - q[j]).abs());
    }
    Ok((plan, marg_err))
}

fn validate_gw_inputs(
    cx: &[f64],
    p: &[f64],
    cy: &[f64],
    q: &[f64],
    n: usize,
    m: usize,
    cfg: &GwConfig,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n == 0 || m == 0 {
        return Err("n and m must be positive".into());
    }
    if cx.len() != n * n || cy.len() != m * m {
        return Err("distance matrix size mismatch".into());
    }
    if p.len() != n || q.len() != m {
        return Err("marginal vector size mismatch".into());
    }
    if cfg.eps <= 0.0 || !cfg.eps.is_finite() {
        return Err("cfg.eps must be positive and finite".into());
    }
    if !(0.0..=1.0).contains(&cfg.alpha_fgw) {
        return Err("cfg.alpha_fgw must be in [0, 1]".into());
    }
    if p.iter().any(|&v| v < 0.0 || !v.is_finite()) || q.iter().any(|&v| v < 0.0 || !v.is_finite())
    {
        return Err("marginals must be finite and non-negative".into());
    }
    let sp: f64 = p.iter().sum();
    let sq: f64 = q.iter().sum();
    if sp <= 0.0 || sq <= 0.0 {
        return Err("marginals must have positive total mass".into());
    }
    let pn: Vec<f64> = p.iter().map(|&v| v / sp).collect();
    let qn: Vec<f64> = q.iter().map(|&v| v / sq).collect();
    Ok((pn, qn))
}

/// Solves pure entropic Gromov–Wasserstein optimal transport between intra-space metric matrices
/// `cx` ($n \times n$) and `cy` ($m \times m$) with marginals `p` and `q`.
pub fn entropic_gromov_wasserstein(
    cx: &[f64],
    p: &[f64],
    cy: &[f64],
    q: &[f64],
    n: usize,
    m: usize,
    cfg: &GwConfig,
) -> Result<GwResult, String> {
    let mut pure_cfg = *cfg;
    pure_cfg.alpha_fgw = 1.0;
    solve_gw_core(cx, p, cy, q, None, n, m, &pure_cfg)
}

/// Solves entropic Fused Gromov–Wasserstein optimal transport blending cross-space feature cost
/// `feature_cost` ($n \times m$, row-major) with intra-space structural cost:
/// $(1 - \alpha) \langle M_{\text{feat}}, T \rangle + \alpha \, \text{GW}_2^2(C_X, C_Y; T)$.
#[allow(clippy::too_many_arguments)]
pub fn fused_gromov_wasserstein(
    cx: &[f64],
    p: &[f64],
    cy: &[f64],
    q: &[f64],
    feature_cost: &[f64],
    n: usize,
    m: usize,
    cfg: &GwConfig,
) -> Result<GwResult, String> {
    if feature_cost.len() != n * m {
        return Err("feature_cost length must equal n * m".into());
    }
    solve_gw_core(cx, p, cy, q, Some(feature_cost), n, m, cfg)
}

#[allow(clippy::too_many_arguments)]
fn solve_gw_core(
    cx: &[f64],
    p: &[f64],
    cy: &[f64],
    q: &[f64],
    feature_cost: Option<&[f64]>,
    n: usize,
    m: usize,
    cfg: &GwConfig,
) -> Result<GwResult, String> {
    let (pn, qn) = validate_gw_inputs(cx, p, cy, q, n, m, cfg)?;
    let const_c = gw_const_term(cx, &pn, cy, &qn, n, m);
    let alpha = cfg.alpha_fgw;

    // Canonical independent-coupling initialization T^(0) = p q^T
    let mut plan = vec![0.0_f64; n * m];
    for i in 0..n {
        for j in 0..m {
            plan[i * m + j] = pn[i] * qn[j];
        }
    }

    // Pure feature OT shortcut when alpha == 0
    if alpha == 0.0 {
        let feat = feature_cost.ok_or_else(|| "alpha_fgw == 0 requires feature_cost".to_string())?;
        let (t, marg_err) = log_sinkhorn_plan(
            feat,
            &pn,
            &qn,
            n,
            m,
            cfg.eps,
            cfg.max_sinkhorn_iters,
            cfg.sinkhorn_tol,
        )?;
        let obj: f64 = feat.iter().zip(t.iter()).map(|(&c, &v)| c * v).sum();
        return Ok(GwResult {
            transport_plan: t,
            n,
            m,
            gw_distance_sq: obj.max(0.0),
            outer_iters: 1,
            marginal_err: marg_err,
        });
    }

    // Mild geometric entropic continuation during the initial warm-up steps prevents premature
    // locking into radial-shell local minima when cfg.eps is very small, while finishing at the
    // exact requested cfg.eps.
    let cx_scale = cx.iter().copied().fold(0.0_f64, f64::max);
    let cy_scale = cy.iter().copied().fold(0.0_f64, f64::max);
    let geom_scale = (cx_scale * cy_scale).max(1e-6);
    let warmup_iters = if cfg.max_outer_iters >= 20 { 8 } else { 0 };
    let eps_start = (0.15 * geom_scale).max(cfg.eps);

    let mut marginal_err = 0.0_f64;
    let mut outer_iters = 0usize;
    let mut prev_diff = f64::INFINITY;

    for iter in 0..cfg.max_outer_iters.max(1) {
        outer_iters = iter + 1;
        let eps_cur = if iter < warmup_iters && eps_start > cfg.eps {
            let frac = (iter as f64) / (warmup_iters as f64);
            eps_start * (cfg.eps / eps_start).powf(frac)
        } else {
            cfg.eps
        };

        let m_gw = gw_tensor_product_with_const(cx, cy, &const_c, &plan, n, m);
        let eff_cost: Vec<f64> = match feature_cost {
            Some(feat) => m_gw
                .iter()
                .zip(feat.iter())
                .map(|(&g, &f)| (1.0 - alpha) * f + alpha * g)
                .collect(),
            None => m_gw,
        };

        let (next_plan, m_err) = log_sinkhorn_plan(
            &eff_cost,
            &pn,
            &qn,
            n,
            m,
            eps_cur,
            cfg.max_sinkhorn_iters,
            cfg.sinkhorn_tol,
        )?;
        marginal_err = m_err;

        let diff: f64 = plan
            .iter()
            .zip(next_plan.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();

        // Dampen only if fixed-point iterates begin oscillating past warmup
        if iter >= warmup_iters && diff > prev_diff * 0.99 && diff > cfg.outer_tol {
            for idx in 0..plan.len() {
                plan[idx] = 0.5 * plan[idx] + 0.5 * next_plan[idx];
            }
        } else {
            plan = next_plan;
        }
        prev_diff = diff;

        if iter >= warmup_iters && diff <= cfg.outer_tol {
            break;
        }
    }

    // Evaluate exact final GW / FGW objective at converged transport plan
    let final_m_gw = gw_tensor_product_with_const(cx, cy, &const_c, &plan, n, m);
    let gw_val: f64 = final_m_gw
        .iter()
        .zip(plan.iter())
        .map(|(&c, &t)| c * t)
        .sum();
    let total_obj = match feature_cost {
        Some(feat) => {
            let feat_val: f64 = feat.iter().zip(plan.iter()).map(|(&c, &t)| c * t).sum();
            (1.0 - alpha) * feat_val + alpha * gw_val
        }
        None => gw_val,
    };

    Ok(GwResult {
        transport_plan: plan,
        n,
        m,
        gw_distance_sq: total_obj.max(0.0),
        outer_iters,
        marginal_err,
    })
}

/// Maps every source point $x_i$ ($i = 0, \dots, n-1$) to its GW-aligned barycentric image in the
/// target space $\mathbb{R}^{d_y}$:
/// $\hat{y}_i = \frac{1}{p_i} \sum_{j=0}^{m-1} \pi_{ij} y_j$, where $p_i = \sum_j \pi_{ij}$.
///
/// Returns row-major `[n, d_y]`.
pub fn barycentric_cross_space_map(
    plan: &[f64],
    y: &[f64],
    n: usize,
    m: usize,
    d_y: usize,
) -> Vec<f64> {
    assert_eq!(plan.len(), n * m, "plan length must equal n * m");
    assert_eq!(y.len(), m * d_y, "y length must equal m * d_y");
    let mut out = vec![0.0_f64; n * d_y];
    for i in 0..n {
        let row = &plan[i * m..(i + 1) * m];
        let p_i: f64 = row.iter().sum();
        if p_i <= 0.0 {
            continue;
        }
        let inv_p = 1.0 / p_i;
        let out_row = &mut out[i * d_y..(i + 1) * d_y];
        for j in 0..m {
            let w = row[j] * inv_p;
            if w == 0.0 {
                continue;
            }
            let y_row = &y[j * d_y..(j + 1) * d_y];
            for c in 0..d_y {
                out_row[c] += w * y_row[c];
            }
        }
    }
    out
}

/// Fits a cross-dimension linear bridge $W \in \mathbb{R}^{d_y \times d_x}$ (row-major `[d_y, d_x]`,
/// mapping $x \mapsto W x$) directly from an unsupervised GW transport plan $\pi \in \mathbb{R}^{n \times m}$:
///
/// $$W = \arg\min_{W \in \mathbb{R}^{d_y \times d_x}} \sum_{i=1}^n \sum_{j=1}^m \pi_{ij} \|W x_i - y_j\|_2^2 + \lambda \|W\|_F^2$$
///
/// Solved exactly via $(X^T \operatorname{diag}(p) X + \lambda I_{d_x}) W^T = X^T \Pi Y$.
#[allow(clippy::too_many_arguments)]
pub fn fit_gw_linear_bridge(
    x: &[f64],
    d_x: usize,
    y: &[f64],
    d_y: usize,
    plan: &[f64],
    n: usize,
    m: usize,
    ridge: f64,
) -> Vec<f64> {
    assert_eq!(x.len(), n * d_x, "x length must equal n * d_x");
    assert_eq!(y.len(), m * d_y, "y length must equal m * d_y");
    assert_eq!(plan.len(), n * m, "plan length must equal n * m");
    assert!(ridge >= 0.0 && ridge.is_finite(), "ridge must be non-negative");
    if d_x == 0 || d_y == 0 {
        return Vec::new();
    }

    // Row marginals p_i = sum_j plan[i, j]
    let mut p = vec![0.0_f64; n];
    for i in 0..n {
        p[i] = plan[i * m..(i + 1) * m].iter().sum();
    }

    // A = X^T diag(p) X + ridge * I_{d_x}  (d_x x d_x)
    let mut a = vec![0.0_f64; d_x * d_x];
    for i in 0..n {
        let pi = p[i];
        let xi = &x[i * d_x..(i + 1) * d_x];
        for r in 0..d_x {
            let pxr = pi * xi[r];
            let a_row = &mut a[r * d_x..(r + 1) * d_x];
            for c in 0..d_x {
                a_row[c] += pxr * xi[c];
            }
        }
    }
    let reg = ridge.max(1e-12);
    for r in 0..d_x {
        a[r * d_x + r] += reg;
    }

    // py = Pi * Y  (n x d_y)
    let mut py = vec![0.0_f64; n * d_y];
    for i in 0..n {
        let p_row = &plan[i * m..(i + 1) * m];
        let py_row = &mut py[i * d_y..(i + 1) * d_y];
        for j in 0..m {
            let pij = p_row[j];
            if pij == 0.0 {
                continue;
            }
            let yj = &y[j * d_y..(j + 1) * d_y];
            for c in 0..d_y {
                py_row[c] += pij * yj[c];
            }
        }
    }

    // rhs = X^T * (Pi * Y)  (d_x x d_y)
    let mut rhs = vec![0.0_f64; d_x * d_y];
    for i in 0..n {
        let xi = &x[i * d_x..(i + 1) * d_x];
        let pyi = &py[i * d_y..(i + 1) * d_y];
        for r in 0..d_x {
            let xir = xi[r];
            let rhs_row = &mut rhs[r * d_y..(r + 1) * d_y];
            for c in 0..d_y {
                rhs_row[c] += xir * pyi[c];
            }
        }
    }

    // Solve A * W^T = rhs via Gaussian elimination with partial pivoting
    let wt = solve_spd_or_pivoted(&a, &rhs, d_x, d_y);

    // Transpose W^T (d_x x d_y) -> W (d_y x d_x)
    let mut w = vec![0.0_f64; d_y * d_x];
    for r in 0..d_x {
        for c in 0..d_y {
            w[c * d_x + r] = wt[r * d_y + c];
        }
    }
    w
}

fn solve_spd_or_pivoted(a: &[f64], b: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();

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
            for j in 0..k {
                rhs.swap(col * k + j, piv_row * k + j);
            }
        }
        let piv = m[col * n + col];
        if piv.abs() < 1e-18 {
            continue;
        }
        for r in (col + 1)..n {
            let factor = m[r * n + col] / piv;
            m[r * n + col] = 0.0;
            for j in (col + 1)..n {
                m[r * n + j] -= factor * m[col * n + j];
            }
            for j in 0..k {
                rhs[r * k + j] -= factor * rhs[col * k + j];
            }
        }
    }

    let mut x = vec![0.0_f64; n * k];
    for r in (0..n).rev() {
        let diag = m[r * n + r];
        if diag.abs() < 1e-18 {
            continue;
        }
        for j in 0..k {
            let mut sum = rhs[r * k + j];
            for c in (r + 1)..n {
                sum -= m[r * n + c] * x[c * k + j];
            }
            x[r * k + j] = sum / diag;
        }
    }
    x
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
        fn next_f64_open01(&mut self) -> f64 {
            let bits = (self.next_u64() >> 11) + 1;
            (bits as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn next_normal(&mut self) -> f64 {
            let u1 = self.next_f64_open01();
            let u2 = self.next_f64_open01();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// Generates an orthonormal `d_out x d_in` matrix (`Q^T Q = I_{d_in}`) via MGS.
    fn random_isometry(d_out: usize, d_in: usize, rng: &mut SplitMix64) -> Vec<f64> {
        let mut cols = vec![vec![0.0_f64; d_out]; d_in];
        for c in 0..d_in {
            for r in 0..d_out {
                cols[c][r] = rng.next_normal();
            }
            for _ in 0..2 {
                for prev in 0..c {
                    let dot: f64 = cols[c]
                        .iter()
                        .zip(cols[prev].iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    for r in 0..d_out {
                        cols[c][r] -= dot * cols[prev][r];
                    }
                }
            }
            let norm: f64 = cols[c].iter().map(|v| v * v).sum::<f64>().sqrt();
            for r in 0..d_out {
                cols[c][r] /= norm;
            }
        }
        // Pack row-major [d_out, d_in]
        let mut q = vec![0.0_f64; d_out * d_in];
        for r in 0..d_out {
            for c in 0..d_in {
                q[r * d_in + c] = cols[c][r];
            }
        }
        q
    }

    #[test]
    fn gw_recovers_unknown_permutation_and_cross_dimension_isometry() {
        let mut rng = SplitMix64::new(0x5EED_1234_ABCD_0001);
        let n = 16;
        let d_x = 4;
        let d_y = 12;

        // Distinct asymmetric point cloud in R^4 with varying radial scales
        let mut x = vec![0.0_f64; n * d_x];
        for i in 0..n {
            let radial = 0.5 + 0.28 * (i as f64);
            for c in 0..d_x {
                x[i * d_x + c] = radial * rng.next_normal();
            }
        }

        // Unknown orthogonal embedding Q in R^{12 x 4} + unknown translation + unknown permutation
        let q_iso = random_isometry(d_y, d_x, &mut rng);
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }

        // y[perm[i]] = Q * x[i]
        let mut y = vec![0.0_f64; n * d_y];
        for i in 0..n {
            let target_idx = perm[i];
            for r in 0..d_y {
                let mut acc = 0.0;
                for c in 0..d_x {
                    acc += q_iso[r * d_x + c] * x[i * d_x + c];
                }
                y[target_idx * d_y + r] = acc;
            }
        }

        let cx = pairwise_distance_matrix(&x, n, d_x, false);
        let cy = pairwise_distance_matrix(&y, n, d_y, false);
        let p = vec![1.0 / (n as f64); n];
        let q = vec![1.0 / (n as f64); n];

        let cfg = GwConfig {
            eps: 0.02,
            max_outer_iters: 120,
            max_sinkhorn_iters: 400,
            outer_tol: 1e-9,
            sinkhorn_tol: 1e-10,
            alpha_fgw: 1.0,
        };

        let res = entropic_gromov_wasserstein(&cx, &p, &cy, &q, n, n, &cfg)
            .expect("GW solver must succeed");

        // 1. Strict marginal conservation
        assert!(
            res.marginal_err < 1e-7,
            "marginal error too large: {}",
            res.marginal_err
        );

        // 2. Exact isometric GW distance ~ 0
        assert!(
            res.gw_distance_sq < 1e-4,
            "isometric GW distance should be near 0, got {}",
            res.gw_distance_sq
        );

        // 3. 100% top-1 permutation recovery with ZERO paired labels!
        let mut correct = 0usize;
        for i in 0..n {
            let row = &res.transport_plan[i * n..(i + 1) * n];
            let best_j = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            if best_j == perm[i] {
                correct += 1;
            }
        }
        assert_eq!(correct, n, "expected 100% top-1 recovery, got {correct}/{n}");

        // 4. Barycentric cross-space map accurately projects x_i -> y_{perm[i]}
        let y_hat = barycentric_cross_space_map(&res.transport_plan, &y, n, n, d_y);
        for i in 0..n {
            let ti = perm[i];
            let err_sq: f64 = (0..d_y)
                .map(|c| (y_hat[i * d_y + c] - y[ti * d_y + c]).powi(2))
                .sum();
            assert!(
                err_sq.sqrt() < 1e-2,
                "barycentric map error too large at {i}: {}",
                err_sq.sqrt()
            );
        }

        // 5. Unsupervised linear bridge W in R^{12 x 4} recovers Q on unseen held-out points
        let w = fit_gw_linear_bridge(&x, d_x, &y, d_y, &res.transport_plan, n, n, 1e-8);
        let x_test = [0.7, -1.1, 0.4, 1.3];
        let mut y_true = vec![0.0; d_y];
        let mut y_pred = vec![0.0; d_y];
        for r in 0..d_y {
            for c in 0..d_x {
                y_true[r] += q_iso[r * d_x + c] * x_test[c];
                y_pred[r] += w[r * d_x + c] * x_test[c];
            }
        }
        let bridge_err: f64 = y_true
            .iter()
            .zip(y_pred.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            bridge_err < 1e-2,
            "unsupervised GW linear bridge error too high: {bridge_err}"
        );
    }

    #[test]
    fn gw_tensor_product_matches_naive_o_n2m2_formula() {
        let n = 4;
        let m = 3;
        let cx = vec![
            0.0, 1.0, 2.5, 1.8, //
            1.0, 0.0, 1.3, 2.2, //
            2.5, 1.3, 0.0, 0.9, //
            1.8, 2.2, 0.9, 0.0,
        ];
        let cy = vec![
            0.0, 1.4, 2.1, //
            1.4, 0.0, 0.8, //
            2.1, 0.8, 0.0,
        ];
        let plan = vec![
            0.10, 0.10, 0.05, //
            0.05, 0.15, 0.05, //
            0.10, 0.05, 0.10, //
            0.05, 0.10, 0.10,
        ];
        let mut p = vec![0.0; n];
        let mut q = vec![0.0; m];
        for i in 0..n {
            for j in 0..m {
                p[i] += plan[i * m + j];
                q[j] += plan[i * m + j];
            }
        }

        let fast = gw_tensor_product(&cx, &p, &cy, &q, &plan, n, m);
        for i in 0..n {
            for j in 0..m {
                let mut naive = 0.0;
                for k in 0..n {
                    for l in 0..m {
                        let d = cx[i * n + k] - cy[j * m + l];
                        naive += d * d * plan[k * m + l];
                    }
                }
                assert!(
                    (fast[i * m + j] - naive).abs() < 1e-13,
                    "tensor product mismatch at ({i},{j}): fast={} naive={naive}",
                    fast[i * m + j]
                );
            }
        }
    }

    #[test]
    fn fused_gw_breaks_symmetry_on_identical_cycle_graphs() {
        // Two identical 4-cycles (C_4): completely automorphism-symmetric under pure GW.
        // Every cyclic shift & reflection has identical GW cost 0.
        // Adding a weak node feature cost breaks the symmetry cleanly to the unique ground-truth alignment!
        let n = 4;
        let cycle_dist = vec![
            0.0, 1.0, 2.0, 1.0, //
            1.0, 0.0, 1.0, 2.0, //
            2.0, 1.0, 0.0, 1.0, //
            1.0, 2.0, 1.0, 0.0,
        ];
        // Target cycle is shifted by 2: target node (i + 2) % 4 matches source node i
        let true_match = [2usize, 3, 0, 1];
        let mut feat_cost = vec![1.0_f64; n * n];
        for (i, &j) in true_match.iter().enumerate() {
            feat_cost[i * n + j] = 0.0;
        }
        let p = vec![0.25; n];
        let q = vec![0.25; n];

        let cfg = GwConfig {
            eps: 0.03,
            max_outer_iters: 80,
            max_sinkhorn_iters: 300,
            outer_tol: 1e-9,
            sinkhorn_tol: 1e-10,
            alpha_fgw: 0.7,
        };

        let res = fused_gromov_wasserstein(&cycle_dist, &p, &cycle_dist, &q, &feat_cost, n, n, &cfg)
            .expect("Fused-GW must succeed");
        assert!(res.marginal_err < 1e-8);
        assert!(
            res.gw_distance_sq < 1e-3,
            "expected near-zero FGW objective, got {}",
            res.gw_distance_sq
        );

        for (i, &expected_j) in true_match.iter().enumerate() {
            let row = &res.transport_plan[i * n..(i + 1) * n];
            let best_j = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            assert_eq!(best_j, expected_j, "FGW failed to break symmetry at node {i}");
        }
    }

    #[test]
    fn cosine_distance_matrix_properties() {
        let pts = vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0];
        let d = pairwise_distance_matrix(&pts, 3, 2, true);
        assert!(d[0].abs() < 1e-15);
        assert!((d[1] - 1.0).abs() < 1e-15);
        assert!((d[2] - 2.0).abs() < 1e-15);
        assert!((d[1 * 3 + 2] - 1.0).abs() < 1e-15);
    }
}
