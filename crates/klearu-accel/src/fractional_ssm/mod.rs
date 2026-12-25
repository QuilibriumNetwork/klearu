//! System AE: Caputo Fractional-Order ODEs & Beylkin–Monzón Sum-of-Exponentials
//! (`FractionalSsmLayer`).
//!
//! Solves Caputo fractional differential equations of order `0 < α < 1`:
//! ```text
//! ^C D_t^α x(t) = A x(t) + B u(t),    x(0) = x_0
//! ```
//! whose homogeneous relaxation obeys the heavy-tailed **Mittag-Leffler** power law
//! `E_α(-λ t^α) ~ (λ Γ(1 - α))^{-1} t^{-α}`, in `O(d_state · M)` memory and `O(d_state · M)`
//! arithmetic per step instead of the naive `O(T^2)` history convolution.
//!
//! Key primitives:
//! - [`SoeKernel`]: Constructs a high-accuracy, strictly positive-pole/positive-weight
//!   **Sum-of-Exponentials (SOE)** approximation
//!   `t^{-α} / Γ(1 - α) ≈ ∑_{m=1}^M w_m exp(-s_m t)` over `t ∈ [t_min, T_max]` via exact
//!   Gauss–Jacobi + composite Gauss–Legendre Laplace quadrature compressed by symmetric
//!   completely-monotone balanced truncation (Beylkin–Monzón / Xu–Jiang / Jiang et al. 2017).
//! - [`mittag_leffler_e_alpha`]: High-precision reference evaluation of `E_α(z)` combining
//!   power series for small/positive `z` with Pollard's cancellation-free strictly positive
//!   integral representation for negative `z`.
//! - [`solve_caputo_relaxation`]: Exact implicit L1 + fast SOE solver for scalar Caputo
//!   fractional relaxation `^C D_t^α x = -λ x`, `x(0) = x_0`.
//! - [`FractionalSsmLayer`]: Multi-channel fractional State-Space Model maintaining per-state
//!   SOE history poles `H ∈ R^{d_state × M}` with unconditional BIBO stability and power-law
//!   long-range memory (`power_law_impulse_response`).

use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG & Special Functions (Gamma, Mittag-Leffler)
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

    /// Uniform in `[-1.0, 1.0)`.
    #[inline]
    fn next_sym(&mut self) -> f64 {
        2.0 * self.next_f64() - 1.0
    }
}

/// High-precision Euler Gamma function `Γ(z)` for `z > 0` via Lanczos approximation (`g = 7, n = 9`).
pub fn gamma_fn(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_9,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI / ((PI * z).sin() * gamma_fn(1.0 - z));
    }
    let zm1 = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    (2.0 * PI).sqrt() * t.powf(zm1 + 0.5) * (-t).exp() * x
}

/// Log-Gamma function `ln Γ(z)` for `z > 0` (avoids overflow for large arguments).
fn ln_gamma(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_9,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().abs().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Evaluate the one-parameter Mittag-Leffler function `E_α(z) = ∑_{k=0}^∞ z^k / Γ(α k + 1)`
/// for `0 < α <= 1` and real `z`.
///
/// - For `α == 1.0`, returns `z.exp()`.
/// - For `z >= 0.0` or small `|z| < 0.25`, evaluates the rapidly convergent power series.
/// - For `z < -0.25` and `0 < α < 1`, evaluates Pollard's (1948) exact strictly-positive
///   integral representation (zero catastrophic cancellation at arbitrarily large `-z`):
///   ```text
///   E_α(-x) = (sin(π α) / (π α)) ∫_0^∞ [x exp(-v^{1/α}) / (v^2 + 2 x v cos(π α) + x^2)] dv
///   ```
pub fn mittag_leffler_e_alpha(alpha: f64, z: f64) -> f64 {
    assert!(
        alpha > 0.0 && alpha <= 1.0 && alpha.is_finite(),
        "alpha must be in (0, 1], got {alpha}"
    );
    if z == 0.0 {
        return 1.0;
    }
    if (alpha - 1.0).abs() < 1e-15 {
        return z.exp();
    }

    // Power series is strictly positive for z > 0 and cancellation-free for small |z|
    if z > 0.0 || z.abs() < 0.25 {
        let mut sum = 1.0_f64;
        let abs_z = z.abs();
        let ln_abs_z = abs_z.ln();
        let mut sign = 1.0_f64;
        for k in 1..250 {
            if z < 0.0 {
                sign = -sign;
            }
            let log_term = (k as f64) * ln_abs_z - ln_gamma(alpha * (k as f64) + 1.0);
            if log_term < -40.0 && k > 4 {
                break;
            }
            let term = sign * log_term.exp();
            sum += term;
            if term.abs() <= 1e-15 * sum.abs().max(1e-30) && k > 4 {
                break;
            }
        }
        return sum;
    }

    // Exact Pollard integral for z = -x < 0, 0 < alpha < 1 (strictly positive integrand!)
    let x = -z;
    let sin_pa = (PI * alpha).sin();
    let cos_pa = (PI * alpha).cos();
    let inv_alpha = 1.0 / alpha;
    let prefactor = sin_pa / (PI * alpha);

    // Split v = s * tan(theta) on theta in [0, pi/2] with scale s = min(x, 1.0),
    // using 2-panel 32-point Gauss-Legendre quadrature (exact to ~14 digits for all x > 0).
    let scale = x.min(1.0);
    let (gl_nodes, gl_weights) = gauss_legendre_nodes_weights(32);
    let panels = [(0.0_f64, 0.25 * PI), (0.25 * PI, 0.5 * PI)];

    let mut integral = 0.0_f64;
    for (a, b) in panels {
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        for (&xi, &wi) in gl_nodes.iter().zip(gl_weights.iter()) {
            let theta = mid + half * xi;
            let (s_th, c_th) = theta.sin_cos();
            if c_th < 1e-15 {
                continue;
            }
            let tan_th = s_th / c_th;
            let v = scale * tan_th;
            let exp_arg = v.powf(inv_alpha);
            if exp_arg > 700.0 {
                continue;
            }
            let sec2 = 1.0 / (c_th * c_th);
            let denom = v * v + 2.0 * x * v * cos_pa + x * x;
            let integrand = (x * scale * sec2 * (-exp_arg).exp()) / denom;
            integral += half * wi * integrand;
        }
    }

    prefactor * integral
}

// ---------------------------------------------------------------------------
// Self-contained Quadrature & Symmetric Eigendecomposition Helpers
// ---------------------------------------------------------------------------

/// Cyclic Jacobi symmetric eigendecomposition `A = V diag(evals) V^T`.
fn jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _ in 0..120 {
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
                if apq.abs() < 1e-16 {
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

/// `n`-point Gauss–Legendre nodes and weights on `[-1, 1]` via Golub–Welsch.
fn gauss_legendre_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut j_mat = vec![0.0_f64; n * n];
    for k in 1..n {
        let kf = k as f64;
        let off = kf / (4.0 * kf * kf - 1.0).sqrt();
        j_mat[(k - 1) * n + k] = off;
        j_mat[k * n + (k - 1)] = off;
    }
    let (evals, vecs) = jacobi_symmetric_eigen(&j_mat, n);
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|k| (evals[k], 2.0 * vecs[k][0] * vecs[k][0]))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    (nodes, weights)
}

/// `n`-point Gauss–Jacobi nodes and weights on `[0, 1]` for weight function `x^{α - 1}` (`α > 0`),
/// computed via exact Golub–Welsch tridiagonal Jacobi matrix.
fn gauss_jacobi_unit_interval(n: usize, alpha: f64) -> (Vec<f64>, Vec<f64>) {
    let b = alpha - 1.0; // weight (1 + z)^b on [-1, 1] with a = 0
    let mut j_mat = vec![0.0_f64; n * n];
    for k in 0..n {
        let kf = k as f64;
        // Diagonal: (b^2 - a^2) / ((2k + b)(2k + b + 2)), exact cancellation at k=0 => b/(b+2)
        let diag = if k == 0 {
            b / (b + 2.0)
        } else {
            (b * b) / ((2.0 * kf + b) * (2.0 * kf + b + 2.0))
        };
        j_mat[k * n + k] = diag;
        if k > 0 {
            let off = (2.0 * kf * (kf + b))
                / ((2.0 * kf + b) * ((2.0 * kf + b + 1.0) * (2.0 * kf + b - 1.0)).sqrt());
            j_mat[(k - 1) * n + k] = off;
            j_mat[k * n + (k - 1)] = off;
        }
    }

    let (evals, vecs) = jacobi_symmetric_eigen(&j_mat, n);
    let inv_alpha = 1.0 / alpha;
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|k| {
            let x = (0.5 * (1.0 + evals[k])).clamp(1e-15, 1.0);
            let w = inv_alpha * vecs[k][0] * vecs[k][0];
            (x, w)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    (nodes, weights)
}

// ---------------------------------------------------------------------------
// SoeKernel: Beylkin–Monzón / Balanced-Truncation Sum-of-Exponentials Kernel
// ---------------------------------------------------------------------------

/// High-accuracy Sum-of-Exponentials (SOE) approximation to the weakly singular Caputo /
/// Riemann–Liouville power-law kernel:
///
/// ```text
/// K_α(t) = t^{-α} / Γ(1 - α) ≈ ∑_{m=1}^M w_m exp(-s_m t),    t ∈ [t_min, t_max]
/// ```
///
/// All poles `nodes[m] = s_m > 0` and weights `weights[m] = w_m > 0` are strictly positive,
/// preserving exact complete monotonicity and unconditional stability in the fast L1-SOE
/// recurrence.
#[derive(Debug, Clone)]
pub struct SoeKernel {
    /// Fractional order `α ∈ (0, 1)`.
    pub alpha: f64,
    /// Strictly positive exponential decay rates `s_m > 0` (sorted ascending).
    pub nodes: Vec<f64>,
    /// Strictly positive quadrature/compressed weights `w_m > 0`.
    pub weights: Vec<f64>,
}

impl SoeKernel {
    /// Construct an `M`-pole Sum-of-Exponentials approximation to `t^{-α} / Γ(1 - α)` over
    /// `t ∈ [t_min, t_max]` (`0 < α < 1`, `0 < t_min < t_max`).
    ///
    /// Algorithm (scale-invariant Gauss–Jacobi / composite Gauss–Legendre + Beylkin–Monzón
    /// symmetric completely-monotone balanced truncation):
    /// 1. Rescale to dimensionless `τ = t / t_min ∈ [1, R]` (`R = t_max / t_min`).
    /// 2. Discretize the exact Laplace integral `(sin(πα)/π) ∫_0^∞ s^{α-1} e^{-s τ} ds` to
    ///    `< 1e-13` accuracy with 8-point Gauss–Jacobi on `[0, 1/R]` and multi-panel
    ///    Gauss–Legendre in `u = ln s` on `[ln(1/R), ln(34)]`.
    /// 3. Compress the completely-monotone state-space realization `(A, b, b^T)` shifted to
    ///    `τ_0 = 0.5` via exact symmetric balanced truncation (`P = Q` Cauchy Gramian),
    ///    producing `<= num_poles` strictly positive poles and weights, then rescale back by
    ///    `s_m = s_hat_m / t_min`, `w_m = t_min^{-α} w_hat_m`.
    pub fn build(alpha: f64, t_min: f64, t_max: f64, num_poles: usize) -> Result<Self, String> {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(format!("alpha must lie in (0, 1), got {alpha}"));
        }
        if !t_min.is_finite() || !t_max.is_finite() || t_min <= 0.0 || t_max <= t_min {
            return Err(format!(
                "require 0 < t_min < t_max (got t_min={t_min}, t_max={t_max})"
            ));
        }
        if num_poles == 0 {
            return Err("num_poles must be >= 1".to_string());
        }

        // Dimensionless range [1, ratio]
        let ratio = (t_max / t_min).max(2.0);
        let pre = (PI * alpha).sin() / PI;

        // 1. High-accuracy initial positive SOE on tau in [1, ratio] (~1e-13 relative accuracy)
        let s0 = 1.0 / ratio;
        let s_max = 32.0_f64; // exp(-32 * 1) = 1.3e-14

        let mut ref_s = Vec::new();
        let mut ref_w = Vec::new();

        // Part A: [0, s0] via 8-point Gauss-Jacobi with weight x^{alpha - 1}
        let (gj_x, gj_w) = gauss_jacobi_unit_interval(8, alpha);
        let s0_pow = s0.powf(alpha);
        for (&xk, &wk) in gj_x.iter().zip(gj_w.iter()) {
            ref_s.push(s0 * xk);
            ref_w.push(pre * s0_pow * wk);
        }

        // Part B: [ln(s0), ln(s_max)] via composite 8-point Gauss-Legendre in u = ln(s)
        let u_lo = s0.ln();
        let u_hi = s_max.ln();
        let span = u_hi - u_lo;
        let n_panels = ((span / 1.5).ceil() as usize).clamp(4, 16);
        let (gl_x, gl_w) = gauss_legendre_nodes_weights(8);

        for p in 0..n_panels {
            let a = u_lo + span * (p as f64) / (n_panels as f64);
            let b = u_lo + span * ((p + 1) as f64) / (n_panels as f64);
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                let u = mid + half * xi;
                let s = u.exp();
                let w = pre * half * wi * (alpha * u).exp();
                ref_s.push(s);
                ref_w.push(w);
            }
        }

        let n_ref = ref_s.len();
        let m_target = num_poles.min(n_ref);

        // 2. Symmetric completely-monotone Balanced Truncation shifted to tau_0 = 0.5:
        //    K_alpha(tau) = sum_j (w_j e^{-shift * s_j}) e^{-s_j (tau - shift)}
        //    State-space realization: A = -diag(s), b_j = c_j = sqrt(w_j) * e^{-0.5 * shift * s_j}.
        //    Exact Controllability = Observability Gramian: P_{ij} = (b_i b_j) / (s_i + s_j).
        let shift = 0.5_f64;
        let b_vec: Vec<f64> = (0..n_ref)
            .map(|j| ref_w[j].sqrt() * (-0.5 * shift * ref_s[j]).exp())
            .collect();

        let mut gram = vec![0.0_f64; n_ref * n_ref];
        for i in 0..n_ref {
            for j in i..n_ref {
                let val = (b_vec[i] * b_vec[j]) / (ref_s[i] + ref_s[j]);
                gram[i * n_ref + j] = val;
                gram[j * n_ref + i] = val;
            }
        }

        let (hsv, u_vecs) = jacobi_symmetric_eigen(&gram, n_ref);
        let mut order: Vec<usize> = (0..n_ref).collect();
        order.sort_by(|&a, &b| hsv[b].total_cmp(&hsv[a]));

        let max_hsv = hsv[order[0]].max(1e-30);
        let kept: Vec<usize> = order
            .into_iter()
            .take(m_target)
            .filter(|&idx| hsv[idx] > 1e-15 * max_hsv)
            .collect();
        let m = kept.len().max(1);

        // Project: -A_hat = U_m^T diag(ref_s) U_m (symmetric strictly positive definite!)
        //          b_hat  = U_m^T b_vec
        let mut neg_a_hat = vec![0.0_f64; m * m];
        let mut b_hat = vec![0.0_f64; m];
        for a in 0..m {
            let ua = &u_vecs[kept[a]];
            let mut dot_b = 0.0_f64;
            for i in 0..n_ref {
                dot_b += ua[i] * b_vec[i];
            }
            b_hat[a] = dot_b;

            for b in a..m {
                let ub = &u_vecs[kept[b]];
                let mut acc = 0.0_f64;
                for i in 0..n_ref {
                    acc += ua[i] * ref_s[i] * ub[i];
                }
                neg_a_hat[a * m + b] = acc;
                neg_a_hat[b * m + a] = acc;
            }
        }

        // Eigendecompose symmetric positive-definite (-A_hat) = V diag(s_hat) V^T
        let (s_hat, v_vecs) = jacobi_symmetric_eigen(&neg_a_hat, m);

        // Unshift weights w_hat_k = (v_k^T b_hat)^2 * exp(shift * s_hat_k), then rescale to [t_min, t_max]
        let inv_tmin = 1.0 / t_min;
        let tmin_pow = t_min.powf(-alpha);
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(m);
        for k in 0..m {
            let sk = s_hat[k];
            if !sk.is_finite() || sk <= 0.0 {
                continue;
            }
            let mut proj = 0.0_f64;
            for r in 0..m {
                proj += v_vecs[k][r] * b_hat[r];
            }
            let wk = (proj * proj) * (shift * sk).exp();
            if wk.is_finite() && wk > 0.0 {
                pairs.push((sk * inv_tmin, wk * tmin_pow));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let nodes: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let weights: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        if nodes.is_empty() {
            return Err("SOE compression produced zero valid poles".to_string());
        }

        Ok(Self {
            alpha,
            nodes,
            weights,
        })
    }

    /// Evaluate the SOE approximation `∑_m w_m exp(-s_m t)` at `t > 0`.
    #[inline]
    pub fn eval(&self, t: f64) -> f64 {
        let mut acc = 0.0_f64;
        for (&s, &w) in self.nodes.iter().zip(self.weights.iter()) {
            acc += w * (-s * t).exp();
        }
        acc
    }

    /// Evaluate the exact analytical weakly-singular power-law kernel `t^{-α} / Γ(1 - α)`.
    #[inline]
    pub fn exact_kernel(&self, t: f64) -> f64 {
        t.powf(-self.alpha) / gamma_fn(1.0 - self.alpha)
    }

    /// Number of exponential poles `M`.
    #[inline]
    pub fn num_poles(&self) -> usize {
        self.nodes.len()
    }
}

/// Compute `exp(-z) * (1 - exp(-z)) / z` accurately without cancellation for small `z >= 0`.
#[inline]
fn soe_increment_coeff(z: f64) -> f64 {
    let e = (-z).exp();
    if z < 1e-5 {
        // (1 - e^{-z}) / z = 1 - z/2 + z^2/6 - z^3/24
        e * (1.0 - 0.5 * z + (z * z) / 6.0 - (z * z * z) / 24.0)
    } else {
        e * (1.0 - e) / z
    }
}

/// Solve the scalar Caputo fractional relaxation ODE:
///
/// ```text
/// ^C D_t^α x(t) = -λ x(t),    x(0) = x0,    t_n = n * dt (n = 0..=steps)
/// ```
///
/// using the unconditionally stable implicit L1 + fast Beylkin–Monzón SOE scheme in `O(steps · M)`
/// time. Returns `[x(0), x(dt), ..., x(steps * dt)]` (length `steps + 1`).
pub fn solve_caputo_relaxation(
    alpha: f64,
    lambda: f64,
    x0: f64,
    dt: f64,
    steps: usize,
    num_poles: usize,
) -> Result<Vec<f64>, String> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("dt must be finite and > 0, got {dt}"));
    }
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(format!("lambda must be finite and >= 0, got {lambda}"));
    }
    let t_max = ((steps.max(2) as f64) * dt).max(2.0 * dt);
    let kernel = SoeKernel::build(alpha, dt, t_max, num_poles)?;
    let m = kernel.num_poles();

    let gamma0 = dt.powf(-alpha) / gamma_fn(2.0 - alpha);
    let decays: Vec<f64> = kernel.nodes.iter().map(|&s| (-s * dt).exp()).collect();
    let betas: Vec<f64> = kernel
        .nodes
        .iter()
        .map(|&s| soe_increment_coeff(s * dt))
        .collect();

    let mut out = Vec::with_capacity(steps + 1);
    out.push(x0);

    let mut x_prev = x0;
    let mut hist = vec![0.0_f64; m];
    let inv_denom = 1.0 / (gamma0 + lambda);

    for _ in 0..steps {
        let mut hist_sum = 0.0_f64;
        for j in 0..m {
            hist_sum += kernel.weights[j] * hist[j];
        }
        let x_new = (gamma0 * x_prev - hist_sum) * inv_denom;
        let dx = x_new - x_prev;
        for j in 0..m {
            hist[j] = decays[j] * hist[j] + betas[j] * dx;
        }
        out.push(x_new);
        x_prev = x_new;
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// FractionalSsmConfig & FractionalSsmLayer
// ---------------------------------------------------------------------------

/// Configuration for [`FractionalSsmLayer`].
#[derive(Debug, Clone, PartialEq)]
pub struct FractionalSsmConfig {
    /// Input and output feature dimension.
    pub d_model: usize,
    /// Number of fractional hidden state modes.
    pub d_state: usize,
    /// Caputo fractional derivative order `α ∈ (0, 1)`.
    pub alpha: f64,
    /// Number of Beylkin–Monzón SOE history poles `M` per state mode.
    pub num_poles: usize,
    /// Discrete integration step size `Δt > 0`.
    pub dt: f64,
    /// Maximum memory horizon `T_max > Δt` over which the SOE kernel is accurate.
    pub t_max: f64,
    /// Deterministic PRNG seed for initializing dynamics and projections.
    pub seed: u64,
}

impl Default for FractionalSsmConfig {
    fn default() -> Self {
        Self {
            d_model: 8,
            d_state: 16,
            alpha: 0.5,
            num_poles: 20,
            dt: 1.0,
            t_max: 4096.0,
            seed: 42,
        }
    }
}

/// Caputo Fractional-Order State-Space Model Layer (`^C D_t^α x = A x + B u`, `y = C x + D u`).
///
/// Propagates strictly stable diagonal dynamics `A = diag(-λ_1, ..., -λ_{d_state})` (`λ_i > 0`)
/// via the exact `O(d_state · M)` implicit L1 + Beylkin–Monzón Sum-of-Exponentials recurrence,
/// delivering Mittag-Leffler `t^{-α}` power-law memory while remaining unconditionally BIBO-stable.
#[derive(Debug, Clone)]
pub struct FractionalSsmLayer {
    pub config: FractionalSsmConfig,
    /// Compressed SOE approximation to `t^{-α} / Γ(1 - α)` on `[dt, t_max]`.
    pub soe_kernel: SoeKernel,
    /// Local L1 diagonal coefficient `γ_0 = Δt^{-α} / Γ(2 - α)`.
    gamma0: f64,
    /// Precomputed per-pole decay factors `exp(-s_m Δt)` (length `M`).
    pole_decays: Vec<f64>,
    /// Precomputed per-pole increment weights `exp(-s_m Δt) (1 - exp(-s_m Δt)) / (s_m Δt)` (length `M`).
    pole_betas: Vec<f64>,
    /// Positive relaxation rates `λ_i > 0` (`A_{ii} = -λ_i`), length `d_state`.
    pub lambdas: Vec<f64>,
    /// Input projection `B`, row-major `[d_state × d_model]`.
    pub b_proj: Vec<f64>,
    /// Output projection `C`, row-major `[d_model × d_state]`.
    pub c_proj: Vec<f64>,
    /// Skip connection `D`, length `d_model`.
    pub d_skip: Vec<f64>,
    /// Current state vector `x_n`, length `d_state`.
    state_x: Vec<f64>,
    /// Per-state SOE history poles `H_{i, m}`, row-major `[d_state × M]`.
    history_h: Vec<f64>,
}

impl FractionalSsmLayer {
    /// Construct a new [`FractionalSsmLayer`] with deterministic log-spaced stable relaxation
    /// rates `λ_i > 0` and Glorot-scaled input/output projections.
    pub fn new(config: FractionalSsmConfig) -> Result<Self, String> {
        if config.d_model == 0 || config.d_state == 0 {
            return Err("d_model and d_state must both be > 0".to_string());
        }
        if !config.dt.is_finite() || config.dt <= 0.0 {
            return Err(format!("dt must be finite and > 0, got {}", config.dt));
        }
        if !config.t_max.is_finite() || config.t_max <= config.dt {
            return Err(format!(
                "t_max ({}) must be > dt ({})",
                config.t_max, config.dt
            ));
        }

        let soe_kernel = SoeKernel::build(config.alpha, config.dt, config.t_max, config.num_poles)?;
        let m = soe_kernel.num_poles();
        let gamma0 = config.dt.powf(-config.alpha) / gamma_fn(2.0 - config.alpha);
        let pole_decays: Vec<f64> = soe_kernel
            .nodes
            .iter()
            .map(|&s| (-s * config.dt).exp())
            .collect();
        let pole_betas: Vec<f64> = soe_kernel
            .nodes
            .iter()
            .map(|&s| soe_increment_coeff(s * config.dt))
            .collect();

        let mut rng = SplitMix64::new(config.seed);

        // Log-spaced strictly positive relaxation rates λ_i ∈ [0.1, 1.5]
        let mut lambdas = Vec::with_capacity(config.d_state);
        for i in 0..config.d_state {
            let frac = if config.d_state == 1 {
                0.5
            } else {
                (i as f64) / ((config.d_state - 1) as f64)
            };
            let log_lam = (-2.302_585_f64) + frac * (0.405_465_f64 - (-2.302_585_f64));
            lambdas.push(log_lam.exp());
        }

        let b_scale = (1.0 / (config.d_model as f64)).sqrt();
        let c_scale = (1.0 / (config.d_state as f64)).sqrt();
        let b_proj: Vec<f64> = (0..config.d_state * config.d_model)
            .map(|_| b_scale * rng.next_sym())
            .collect();
        let c_proj: Vec<f64> = (0..config.d_model * config.d_state)
            .map(|_| c_scale * rng.next_sym())
            .collect();
        let d_skip: Vec<f64> = (0..config.d_model).map(|_| 0.1 * rng.next_sym()).collect();

        Ok(Self {
            state_x: vec![0.0_f64; config.d_state],
            history_h: vec![0.0_f64; config.d_state * m],
            config,
            soe_kernel,
            gamma0,
            pole_decays,
            pole_betas,
            lambdas,
            b_proj,
            c_proj,
            d_skip,
        })
    }

    /// Reset hidden state `x` and all SOE history poles `H` to zero.
    pub fn reset_state(&mut self) {
        self.state_x.fill(0.0);
        self.history_h.fill(0.0);
    }

    /// Borrow current fractional hidden state `x` (length `d_state`).
    #[inline]
    pub fn state(&self) -> &[f64] {
        &self.state_x
    }

    /// Borrow per-state SOE history poles `H` (`[d_state × M]`).
    #[inline]
    pub fn history_poles(&self) -> &[f64] {
        &self.history_h
    }

    /// Advance the fractional SSM by one step `Δt` with input `u` (length `d_model`) in
    /// strictly `O(d_state · M + d_state · d_model)` time, returning output `y = C x + D u`.
    pub fn step(&mut self, u: &[f64]) -> Vec<f64> {
        let d_model = self.config.d_model;
        let d_state = self.config.d_state;
        assert_eq!(u.len(), d_model, "input u must have length d_model");
        let m = self.soe_kernel.num_poles();
        let weights = &self.soe_kernel.weights;

        for i in 0..d_state {
            // Input drive (B u)_i
            let b_row = &self.b_proj[i * d_model..(i + 1) * d_model];
            let mut bu = 0.0_f64;
            for j in 0..d_model {
                bu += b_row[j] * u[j];
            }

            // SOE history integral sum_m w_m H_{i, m}
            let h_row = &mut self.history_h[i * m..(i + 1) * m];
            let mut hist_sum = 0.0_f64;
            for k in 0..m {
                hist_sum += weights[k] * h_row[k];
            }

            // Exact implicit L1 update: (γ_0 + λ_i) x_n = γ_0 x_{n-1} - hist_sum + (B u)_i
            let x_prev = self.state_x[i];
            let x_new = (self.gamma0 * x_prev - hist_sum + bu) / (self.gamma0 + self.lambdas[i]);
            let dx = x_new - x_prev;
            self.state_x[i] = x_new;

            // Exact O(M) SOE history update for step n + 1
            for k in 0..m {
                h_row[k] = self.pole_decays[k] * h_row[k] + self.pole_betas[k] * dx;
            }
        }

        // Output readout y = C x + D u
        let mut y = vec![0.0_f64; d_model];
        for o in 0..d_model {
            let c_row = &self.c_proj[o * d_state..(o + 1) * d_state];
            let mut acc = self.d_skip[o] * u[o];
            for i in 0..d_state {
                acc += c_row[i] * self.state_x[i];
            }
            y[o] = acc;
        }
        y
    }

    /// Process a flattened input sequence `[seq_len × d_model]` from the current state,
    /// returning flattened outputs `[seq_len × d_model]`.
    pub fn forward_sequence(&mut self, inputs: &[f64], seq_len: usize) -> Vec<f64> {
        let d_model = self.config.d_model;
        assert_eq!(
            inputs.len(),
            seq_len * d_model,
            "inputs length must equal seq_len * d_model"
        );
        let mut outputs = Vec::with_capacity(seq_len * d_model);
        for t in 0..seq_len {
            let u_t = &inputs[t * d_model..(t + 1) * d_model];
            let y_t = self.step(u_t);
            outputs.extend_from_slice(&y_t);
        }
        outputs
    }

    /// Compute the layer's canonical fractional state relaxation / memory impulse response
    /// across `horizon` steps (`t = 0, Δt, ..., (horizon - 1) Δt`):
    ///
    /// ```text
    /// r(t_n) = (1 / d_state) ∑_{i=1}^{d_state} E_α(-λ_i t_n^α)
    /// ```
    ///
    /// Computed using the layer's own fast `O(d_state · M)` L1-SOE recurrence starting from
    /// unit initial excitation `x(0) = 1` with `u ≡ 0`. Strictly positive, monotonically
    /// decaying, and asymptotically power-law `O(t^{-α})`.
    pub fn power_law_impulse_response(&self, horizon: usize) -> Vec<f64> {
        if horizon == 0 {
            return Vec::new();
        }
        let d_state = self.config.d_state;
        let m = self.soe_kernel.num_poles();
        let weights = &self.soe_kernel.weights;

        let mut x = vec![1.0_f64; d_state];
        let mut h = vec![0.0_f64; d_state * m];
        let mut resp = Vec::with_capacity(horizon);
        resp.push(1.0);

        let inv_d = 1.0 / (d_state as f64);
        for _ in 1..horizon {
            let mut mean_x = 0.0_f64;
            for i in 0..d_state {
                let h_row = &mut h[i * m..(i + 1) * m];
                let mut hist_sum = 0.0_f64;
                for k in 0..m {
                    hist_sum += weights[k] * h_row[k];
                }
                let x_prev = x[i];
                let x_new = (self.gamma0 * x_prev - hist_sum) / (self.gamma0 + self.lambdas[i]);
                let dx = x_new - x_prev;
                x[i] = x_new;
                mean_x += x_new;
                for k in 0..m {
                    h_row[k] = self.pole_decays[k] * h_row[k] + self.pole_betas[k] * dx;
                }
            }
            resp.push(mean_x * inv_d);
        }

        resp
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gamma_and_mittag_leffler_identities() {
        // Gamma special values
        assert!((gamma_fn(0.5) - PI.sqrt()).abs() < 1e-13);
        assert!((gamma_fn(1.0) - 1.0).abs() < 1e-13);
        assert!((gamma_fn(5.0) - 24.0).abs() < 1e-12);
        // Reflection formula Gamma(alpha) Gamma(1 - alpha) == pi / sin(pi alpha)
        for &alpha in &[0.2, 0.35, 0.5, 0.75, 0.9] {
            let lhs = gamma_fn(alpha) * gamma_fn(1.0 - alpha);
            let rhs = PI / (PI * alpha).sin();
            assert!((lhs - rhs).abs() / rhs < 1e-13);
        }

        // E_1(z) == exp(z)
        for &z in &[-5.0, -1.0, 0.0, 1.5] {
            assert!((mittag_leffler_e_alpha(1.0, z) - z.exp()).abs() < 1e-13);
        }

        // E_0.5(-x) asymptotic tail ~ 1 / (sqrt(pi) * x) for large x
        let x = 20.0_f64;
        let ml = mittag_leffler_e_alpha(0.5, -x);
        // Exact asymptotic expansion: E_0.5(-x) = e^{x^2} erfc(x) = (1/(sqrt(pi)*x)) * (1 - 1/(2x^2) + 3/(4x^4) - ...)
        let asymp = (1.0 / (PI.sqrt() * x))
            * (1.0 - 0.5 / (x * x) + 0.75 / (x * x * x * x) - 1.875 / x.powi(6));
        assert!(
            (ml - asymp).abs() / asymp < 1e-7,
            "E_0.5(-20) = {ml:.12e} vs asymp {asymp:.12e}"
        );

        // Continuity across series/Pollard boundary z = -0.25
        for &alpha in &[0.3, 0.5, 0.75] {
            let left = mittag_leffler_e_alpha(alpha, -0.249_999);
            let right = mittag_leffler_e_alpha(alpha, -0.250_001);
            assert!(
                (left - right).abs() < 1e-4,
                "discontinuity at z=-0.25 for alpha={alpha}: {left} vs {right}"
            );
        }
    }

    #[test]
    fn test_soe_kernel_relative_accuracy_across_four_decades() {
        for &alpha in &[0.25, 0.5, 0.75, 0.85] {
            let soe = SoeKernel::build(alpha, 1.0, 4096.0, 24).unwrap();
            assert!(soe.num_poles() <= 24);
            assert!(soe.nodes.iter().all(|&s| s > 0.0 && s.is_finite()));
            assert!(soe.weights.iter().all(|&w| w > 0.0 && w.is_finite()));

            // Evaluate max relative error over 200 log-spaced points in [1, 4096]
            let mut max_rel_err = 0.0_f64;
            let n_pts = 200;
            for i in 0..=n_pts {
                let t = 4096.0_f64.powf((i as f64) / (n_pts as f64));
                let approx = soe.eval(t);
                let exact = soe.exact_kernel(t);
                let rel = (approx - exact).abs() / exact;
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
            }
            assert!(
                max_rel_err < 1e-6,
                "SOE kernel max relative error for alpha={alpha} (M={}) on [1, 4096] = {max_rel_err:.3e}, expected < 1e-6",
                soe.num_poles()
            );
        }
    }

    #[test]
    fn test_caputo_fractional_relaxation_matches_mittag_leffler() {
        let dt = 0.05;
        let t_end = 50.0;
        let steps = (t_end / dt) as usize; // 1000 steps across t in [0, 50]

        for &(alpha, lambda) in &[(0.5, 0.6), (0.7, 0.5), (0.35, 0.8)] {
            let sol = solve_caputo_relaxation(alpha, lambda, 1.0, dt, steps, 22).unwrap();
            assert_eq!(sol.len(), steps + 1);

            let mut max_err = 0.0_f64;
            for k in (0..=steps).step_by(10) {
                let t = (k as f64) * dt;
                let exact = mittag_leffler_e_alpha(alpha, -lambda * t.powf(alpha));
                let err = (sol[k] - exact).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 2e-2,
                "Caputo relaxation vs E_{alpha}(-{lambda} t^{alpha}) max abs error on [0, 50] = {max_err:.4e}"
            );
        }
    }

    #[test]
    fn test_fractional_ssm_power_law_memory_beats_exponential_and_is_bibo_stable() {
        let cfg = FractionalSsmConfig {
            d_model: 4,
            d_state: 8,
            alpha: 0.5,
            num_poles: 20,
            dt: 1.0,
            t_max: 1024.0,
            seed: 2026,
        };
        let mut layer = FractionalSsmLayer::new(cfg).unwrap();

        let horizon = 250;
        let resp = layer.power_law_impulse_response(horizon);
        assert_eq!(resp.len(), horizon);
        assert!((resp[0] - 1.0).abs() < 1e-12);

        // Strictly finite, strictly positive, and monotonically decaying
        for t in 1..horizon {
            assert!(resp[t].is_finite() && resp[t] > 0.0, "resp[{t}] = {}", resp[t]);
            assert!(
                resp[t] < resp[t - 1],
                "expected monotonic decay at t={t}: {} vs {}",
                resp[t],
                resp[t - 1]
            );
        }

        // Find half-life t_{1/2} where fractional response first drops <= 0.5
        let t_half = resp
            .iter()
            .position(|&v| v <= 0.5)
            .expect("fractional response should cross 0.5 within horizon") as f64;
        // Matched-half-life exponential decay exp(-ln(2) * t / t_half)
        let exp_at_200 = (-std::f64::consts::LN_2 * 200.0 / t_half).exp();
        let frac_at_200 = resp[200];

        assert!(
            frac_at_200 > 10.0 * exp_at_200,
            "at t=200 fractional response ({frac_at_200:.4e}) should retain >10x more signal than matched-half-life exponential ({exp_at_200:.4e}, t_half={t_half})"
        );

        // Verify BIBO stability under bounded oscillating input sequence
        let seq_len = 300;
        let mut inputs = Vec::with_capacity(seq_len * 4);
        for t in 0..seq_len {
            let phase = 0.1 * (t as f64);
            inputs.push(phase.sin());
            inputs.push(phase.cos());
            inputs.push((0.3 * phase).sin());
            inputs.push(if t % 20 < 10 { 1.0 } else { -1.0 });
        }
        layer.reset_state();
        let outputs = layer.forward_sequence(&inputs, seq_len);
        assert_eq!(outputs.len(), seq_len * 4);
        let max_out = outputs
            .iter()
            .map(|v| {
                assert!(v.is_finite(), "non-finite SSM output");
                v.abs()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_out < 50.0,
            "BIBO stability check failed: max |output| = {max_out}"
        );

        // Also check input-driven impulse decay: single unit impulse at t=0, zero afterwards
        layer.reset_state();
        let mut imp_in = vec![0.0_f64; 220 * 4];
        imp_in[0] = 1.0;
        let imp_out = layer.forward_sequence(&imp_in, 220);
        let norm_t0: f64 = imp_out[0..4].iter().map(|v| v * v).sum::<f64>().sqrt();
        let norm_t200: f64 = imp_out[200 * 4..201 * 4]
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        assert!(norm_t0 > 0.0 && norm_t200.is_finite() && norm_t200 < norm_t0);
    }
}
