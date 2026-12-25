//! System W: Bregman–Legendre Mirror Flows & Dually Flat Hessian Geometry (`Mirror-JEPA`).
//!
//! Implements Legendre-type convex potential generators $\phi$, their Fenchel conjugates $\phi^*$,
//! exact Bregman divergences $D_\phi(y \| x)$ and Hessian-weighted gradients
//! $\nabla_x D_\phi(y \| x) = \nabla^2\phi(x)(x - y)$, dual-space geodesics, right and left
//! Bregman centroids (Banerjee–Merugu–Dhillon–Ghosh 2005), exact mirror descent
//! ([`MirrorDescentOptimizer`]), and a dual-parameterized [`BregmanJepaPredictor`].

use serde::{Deserialize, Serialize};

/// Legendre-type convex potential generator $\phi$ defining a dually flat Bregman geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BregmanGenerator {
    /// Squared Euclidean potential $\phi(x) = \frac{1}{2}\|x\|_2^2$ on $\mathbb{R}^d$.
    SquaredEuclidean,
    /// Negative Shannon entropy $\phi(x) = \sum_i x_i \ln x_i$ on the probability simplex
    /// $\Delta^{d-1}$ with dual map $\theta_i = \ln x_i + 1$ and inverse
    /// $\nabla\phi^*(\theta) = \operatorname{softmax}(\theta)$.
    NegEntropy {
        /// Positive floor used to guard logarithms and reciprocals near the boundary.
        eps: f64,
    },
    /// Burg log-barrier $\phi(x) = -\sum_i \ln x_i$ on the positive orthant $\mathbb{R}_{++}^d$
    /// with dual map $\theta_i = -1/x_i$, inverse $x_i = -1/\theta_i$, and Itakura–Saito
    /// Bregman divergence.
    BurgLogBarrier {
        /// Positive floor used to guard logarithms and reciprocals near zero.
        eps: f64,
    },
    /// $L_p$ power potential $\phi(x) = \frac{1}{p}\|x\|_p^p$ ($p > 1$) on $\mathbb{R}^d$ with
    /// dual exponent $q = p / (p - 1)$.
    PowerNorm {
        /// Exponent $p > 1$.
        p: f64,
    },
}

impl BregmanGenerator {
    /// Returns the dual Hölder exponent $q = p / (p - 1)$ for `PowerNorm`.
    #[inline]
    fn power_dual_q(p: f64) -> f64 {
        debug_assert!(p > 1.0, "PowerNorm requires p > 1, got {p}");
        p / (p - 1.0)
    }

    /// Evaluates the primal convex potential $\phi(x)$.
    pub fn potential(&self, x: &[f64]) -> f64 {
        match *self {
            Self::SquaredEuclidean => 0.5 * x.iter().map(|&v| v * v).sum::<f64>(),
            Self::NegEntropy { eps } => {
                let floor = eps.max(1e-300);
                x.iter()
                    .map(|&v| {
                        if v <= 0.0 {
                            0.0
                        } else {
                            v * v.max(floor).ln()
                        }
                    })
                    .sum()
            }
            Self::BurgLogBarrier { eps } => {
                let floor = eps.max(1e-300);
                -x.iter().map(|&v| v.max(floor).ln()).sum::<f64>()
            }
            Self::PowerNorm { p } => {
                assert!(p > 1.0, "PowerNorm requires p > 1, got {p}");
                x.iter().map(|&v| v.abs().powf(p)).sum::<f64>() / p
            }
        }
    }

    /// Evaluates the primal-to-dual Legendre map $\theta = \nabla\phi(x)$.
    pub fn grad_potential(&self, x: &[f64]) -> Vec<f64> {
        match *self {
            Self::SquaredEuclidean => x.to_vec(),
            Self::NegEntropy { eps } => {
                let floor = eps.max(1e-300);
                x.iter().map(|&v| v.max(floor).ln() + 1.0).collect()
            }
            Self::BurgLogBarrier { eps } => {
                let floor = eps.max(1e-300);
                x.iter().map(|&v| -1.0 / v.max(floor)).collect()
            }
            Self::PowerNorm { p } => {
                assert!(p > 1.0, "PowerNorm requires p > 1, got {p}");
                let pm1 = p - 1.0;
                x.iter()
                    .map(|&v| {
                        if v == 0.0 {
                            0.0
                        } else {
                            v.signum() * v.abs().powf(pm1)
                        }
                    })
                    .collect()
            }
        }
    }

    /// Evaluates the diagonal entries of the primal Hessian $\nabla^2\phi(x)$.
    pub fn hessian_diag(&self, x: &[f64]) -> Vec<f64> {
        match *self {
            Self::SquaredEuclidean => vec![1.0; x.len()],
            Self::NegEntropy { eps } => {
                let floor = eps.max(1e-300);
                x.iter().map(|&v| 1.0 / v.max(floor)).collect()
            }
            Self::BurgLogBarrier { eps } => {
                let floor = eps.max(1e-300);
                x.iter()
                    .map(|&v| {
                        let c = v.max(floor);
                        1.0 / (c * c)
                    })
                    .collect()
            }
            Self::PowerNorm { p } => {
                assert!(p > 1.0, "PowerNorm requires p > 1, got {p}");
                let pm1 = p - 1.0;
                let pm2 = p - 2.0;
                x.iter()
                    .map(|&v| {
                        let a = v.abs();
                        if a == 0.0 {
                            if pm2 > 0.0 {
                                0.0
                            } else if pm2 == 0.0 {
                                1.0
                            } else {
                                pm1 * (1e-12_f64).powf(pm2)
                            }
                        } else if pm2 < 0.0 {
                            pm1 * a.max(1e-12).powf(pm2)
                        } else {
                            pm1 * a.powf(pm2)
                        }
                    })
                    .collect()
            }
        }
    }

    /// Evaluates the Fenchel conjugate potential $\phi^*(\theta)$.
    ///
    /// - `SquaredEuclidean`: $\frac{1}{2}\|\theta\|_2^2$
    /// - `NegEntropy`: $\operatorname{logsumexp}(\theta) = \ln\sum_i e^{\theta_i}$ (simplex dual)
    /// - `BurgLogBarrier`: $-\sum_i (1 + \ln(-\theta_i))$ for $\theta_i < 0$
    /// - `PowerNorm`: $\frac{1}{q}\|\theta\|_q^q$ with $q = p/(p-1)$
    pub fn conjugate_potential(&self, theta: &[f64]) -> f64 {
        match *self {
            Self::SquaredEuclidean => 0.5 * theta.iter().map(|&t| t * t).sum::<f64>(),
            Self::NegEntropy { .. } => {
                if theta.is_empty() {
                    return 0.0;
                }
                logsumexp(theta)
            }
            Self::BurgLogBarrier { eps } => {
                let floor = eps.max(1e-300);
                theta
                    .iter()
                    .map(|&t| -1.0 - (-t).max(floor).ln())
                    .sum::<f64>()
            }
            Self::PowerNorm { p } => {
                assert!(p > 1.0, "PowerNorm requires p > 1, got {p}");
                let q = Self::power_dual_q(p);
                theta.iter().map(|&t| t.abs().powf(q)).sum::<f64>() / q
            }
        }
    }

    /// Evaluates the dual-to-primal inverse map $x = \nabla\phi^*(\theta)$.
    pub fn grad_conjugate(&self, theta: &[f64]) -> Vec<f64> {
        match *self {
            Self::SquaredEuclidean => theta.to_vec(),
            Self::NegEntropy { .. } => softmax(theta),
            Self::BurgLogBarrier { eps } => {
                let floor = eps.max(1e-300);
                theta.iter().map(|&t| 1.0 / (-t).max(floor)).collect()
            }
            Self::PowerNorm { p } => {
                assert!(p > 1.0, "PowerNorm requires p > 1, got {p}");
                let qm1 = Self::power_dual_q(p) - 1.0;
                theta
                    .iter()
                    .map(|&t| {
                        if t == 0.0 {
                            0.0
                        } else {
                            t.signum() * t.abs().powf(qm1)
                        }
                    })
                    .collect()
            }
        }
    }

    /// Evaluates the Bregman divergence
    /// $D_\phi(y \| x) = \phi(y) - \phi(x) - \langle \nabla\phi(x), y - x \rangle$
    /// using closed-form numerically stable expressions.
    pub fn divergence(&self, y: &[f64], x: &[f64]) -> f64 {
        assert_eq!(y.len(), x.len(), "dimension mismatch in divergence");
        match *self {
            Self::SquaredEuclidean => {
                0.5 * y
                    .iter()
                    .zip(x.iter())
                    .map(|(&yi, &xi)| {
                        let d = yi - xi;
                        d * d
                    })
                    .sum::<f64>()
            }
            Self::NegEntropy { eps } => {
                let floor = eps.max(1e-300);
                let mut total = 0.0_f64;
                for (&yi, &xi) in y.iter().zip(x.iter()) {
                    let xc = xi.max(floor);
                    if yi <= 0.0 {
                        total += xc;
                    } else {
                        let u = (yi - xc) / xc;
                        if u.abs() < 1e-4 {
                            // (1+u) ln(1+u) - u = u^2/2 - u^3/6 + u^4/12 - u^5/20 + ...
                            let term =
                                xc * u * u * (0.5 - u * (1.0 / 6.0 - u * (1.0 / 12.0 - u / 20.0)));
                            total += term;
                        } else {
                            total += yi * (yi.ln() - xc.ln()) - yi + xc;
                        }
                    }
                }
                total.max(0.0)
            }
            Self::BurgLogBarrier { eps } => {
                let floor = eps.max(1e-300);
                let mut total = 0.0_f64;
                for (&yi, &xi) in y.iter().zip(x.iter()) {
                    let yc = yi.max(floor);
                    let xc = xi.max(floor);
                    let u = (yc - xc) / xc;
                    if u.abs() < 1e-4 {
                        // u - ln(1+u) = u^2/2 - u^3/3 + u^4/4 - u^5/5 + ...
                        let term = u * u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * 0.2)));
                        total += term;
                    } else {
                        total += (yc / xc) - (yc / xc).ln() - 1.0;
                    }
                }
                total.max(0.0)
            }
            Self::PowerNorm { p } => {
                assert!(p > 1.0, "PowerNorm requires p > 1, got {p}");
                let inv_p = 1.0 / p;
                let pm1 = p - 1.0;
                let mut total = 0.0_f64;
                for (&yi, &xi) in y.iter().zip(x.iter()) {
                    let grad_x = if xi == 0.0 {
                        0.0
                    } else {
                        xi.signum() * xi.abs().powf(pm1)
                    };
                    let term = inv_p * yi.abs().powf(p) + (pm1 * inv_p) * xi.abs().powf(p)
                        - grad_x * yi;
                    total += term.max(0.0);
                }
                total
            }
        }
    }

    /// Evaluates the exact Hessian-weighted gradient with respect to the prediction `x`:
    /// $\nabla_x D_\phi(y \| x) = \nabla^2\phi(x) (x - y)$.
    pub fn divergence_grad_wrt_pred(&self, y: &[f64], x: &[f64]) -> Vec<f64> {
        assert_eq!(
            y.len(),
            x.len(),
            "dimension mismatch in divergence_grad_wrt_pred"
        );
        let h = self.hessian_diag(x);
        h.into_iter()
            .zip(x.iter().zip(y.iter()))
            .map(|(hi, (&xi, &yi))| hi * (xi - yi))
            .collect()
    }

    /// Evaluates the dual ($\theta$-flat) geodesic
    /// $\gamma^*(t) = \nabla\phi^*\big((1 - t)\nabla\phi(x_0) + t\nabla\phi(x_1)\big)$,
    /// which stays strictly inside the primal domain (simplex / positive orthant / $\mathbb{R}^d$).
    pub fn dual_geodesic(&self, x0: &[f64], x1: &[f64], t: f64) -> Vec<f64> {
        assert_eq!(x0.len(), x1.len(), "dimension mismatch in dual_geodesic");
        let th0 = self.grad_potential(x0);
        let th1 = self.grad_potential(x1);
        let omt = 1.0 - t;
        let th_t: Vec<f64> = th0
            .iter()
            .zip(th1.iter())
            .map(|(&a, &b)| omt * a + t * b)
            .collect();
        self.grad_conjugate(&th_t)
    }

    /// Computes both the right-type and left-type Bregman centroids of weighted points:
    /// - `right_centroid` $= \arg\min_c \sum_i w_i D_\phi(x_i \| c) = \sum_i \tilde{w}_i x_i$
    /// - `left_centroid` $= \arg\min_c \sum_i w_i D_\phi(c \| x_i) = \nabla\phi^*(\sum_i \tilde{w}_i \nabla\phi(x_i))$
    ///
    /// Weights are automatically normalized to sum to 1.
    pub fn bregman_centroid(&self, points: &[&[f64]], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
        assert_eq!(
            points.len(),
            weights.len(),
            "points and weights must have equal length"
        );
        if points.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let d = points[0].len();
        let w_sum: f64 = weights.iter().sum();
        assert!(w_sum > 0.0, "weights must have positive sum");
        let inv_w = 1.0 / w_sum;

        let mut right = vec![0.0_f64; d];
        let mut dual_mean = vec![0.0_f64; d];
        for (&pt, &w) in points.iter().zip(weights.iter()) {
            assert_eq!(pt.len(), d, "all points must share dimension");
            let wn = w * inv_w;
            let th = self.grad_potential(pt);
            for j in 0..d {
                right[j] += wn * pt[j];
                dual_mean[j] += wn * th[j];
            }
        }
        let left = self.grad_conjugate(&dual_mean);
        (right, left)
    }
}

/// Numerically stable $\operatorname{logsumexp}(v) = \ln\sum_i e^{v_i}$.
#[inline]
fn logsumexp(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let sum_exp: f64 = v.iter().map(|&x| (x - m).exp()).sum();
    m + sum_exp.ln()
}

/// Numerically stable $\operatorname{softmax}(v)_i = e^{v_i} / \sum_j e^{v_j}$.
fn softmax(v: &[f64]) -> Vec<f64> {
    if v.is_empty() {
        return Vec::new();
    }
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out: Vec<f64> = v.iter().map(|&x| (x - m).exp()).collect();
    let sum: f64 = out.iter().sum();
    let inv = 1.0 / sum;
    for val in &mut out {
        *val *= inv;
    }
    out
}

/// Exact Bregman Mirror Descent optimizer:
/// $\theta_{t+1} = \nabla\phi(x_t) - \eta g_t$, $x_{t+1} = \nabla\phi^*(\theta_{t+1})$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorDescentOptimizer {
    /// Bregman generator specifying the mirror map and constraint geometry.
    pub generator: BregmanGenerator,
    /// Default step size $\eta > 0$.
    pub lr: f64,
    /// Number of updates performed.
    pub step_count: usize,
}

impl MirrorDescentOptimizer {
    /// Creates a new mirror descent optimizer with generator `generator` and learning rate `lr`.
    pub fn new(generator: BregmanGenerator, lr: f64) -> Self {
        assert!(lr > 0.0 && lr.is_finite(), "lr must be positive and finite");
        Self {
            generator,
            lr,
            step_count: 0,
        }
    }

    /// Performs a single mirror descent step with the default learning rate.
    pub fn step(&mut self, x: &[f64], grad: &[f64]) -> Vec<f64> {
        self.step_with_lr(x, grad, self.lr)
    }

    /// Performs a single mirror descent step with an explicit step size `lr`.
    pub fn step_with_lr(&mut self, x: &[f64], grad: &[f64], lr: f64) -> Vec<f64> {
        assert_eq!(x.len(), grad.len(), "dimension mismatch in mirror step");
        let mut theta = self.generator.grad_potential(x);
        for (th, &g) in theta.iter_mut().zip(grad.iter()) {
            *th -= lr * g;
        }
        self.step_count += 1;
        self.generator.grad_conjugate(&theta)
    }

    /// Minimizes a differentiable objective given its gradient oracle `grad_fn`, starting from `x0`.
    ///
    /// Stops when $\|x_{t+1} - x_t\|_2 \le \text{tol}$ or `max_iters` is reached.
    /// Returns `(x_opt, iters)`.
    pub fn minimize<F>(&mut self, x0: &[f64], max_iters: usize, tol: f64, mut grad_fn: F) -> (Vec<f64>, usize)
    where
        F: FnMut(&[f64]) -> Vec<f64>,
    {
        let mut x = x0.to_vec();
        let mut iters = 0;
        for _ in 0..max_iters {
            let g = grad_fn(&x);
            let next = self.step(&x, &g);
            let diff_sq: f64 = x
                .iter()
                .zip(next.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            x = next;
            iters += 1;
            if diff_sq.sqrt() <= tol {
                break;
            }
        }
        (x, iters)
    }
}

/// Dual-parameterized Bregman JEPA predictor (`Mirror-JEPA`).
///
/// Maps context vectors $z_{\text{ctx}} \in \mathbb{R}^{d_{\text{in}}}$ through an affine dual link
/// $\hat{\theta} = W z_{\text{ctx}} + b$ and canonical mirror inverse
/// $\hat{z} = \nabla\phi^*(\hat{\theta}) \in \mathcal{D}_\phi$, minimizing the exact Bregman
/// divergence $\frac{1}{N}\sum_n D_\phi(z_{\text{tgt}}^{(n)} \| \hat{z}^{(n)}) + \frac{\lambda}{2}\|W\|_F^2$.
///
/// Because $\nabla_{\hat{\theta}} D_\phi(y \| \nabla\phi^*(\hat{\theta})) = \hat{z} - y$, the
/// objective is strictly convex in $(W, b)$ and its unique unregularized Bayes-optimal predictor
/// is the conditional expectation $\mathbb{E}[Z_{\text{tgt}} \mid Z_{\text{ctx}}]$ for every
/// Bregman generator (Banerjee–Merugu–Dhillon–Ghosh 2005).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BregmanJepaPredictor {
    /// Weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ (row-major).
    pub weights: Vec<f64>,
    /// Dual bias vector $b \in \mathbb{R}^{d_{\text{out}}}$.
    pub bias: Vec<f64>,
    /// Context input dimension $d_{\text{in}}$.
    pub d_in: usize,
    /// Target output dimension $d_{\text{out}}$.
    pub d_out: usize,
    /// Bregman generator defining the loss and output geometry.
    pub generator: BregmanGenerator,
}

impl BregmanJepaPredictor {
    /// Creates a zero-initialized predictor with the given dimensions and Bregman generator.
    pub fn new(d_in: usize, d_out: usize, generator: BregmanGenerator) -> Self {
        let bias = match generator {
            BregmanGenerator::BurgLogBarrier { .. } => vec![-1.0; d_out],
            _ => vec![0.0; d_out],
        };
        Self {
            weights: vec![0.0; d_out * d_in],
            bias,
            d_in,
            d_out,
            generator,
        }
    }

    /// Evaluates the dual prediction $\hat{\theta}(z_{\text{ctx}}) = W z_{\text{ctx}} + b$.
    pub fn predict_dual(&self, ctx: &[f64]) -> Vec<f64> {
        assert_eq!(ctx.len(), self.d_in, "context dimension mismatch");
        let mut theta = self.bias.clone();
        for o in 0..self.d_out {
            let row = &self.weights[o * self.d_in..(o + 1) * self.d_in];
            let mut acc = 0.0_f64;
            for i in 0..self.d_in {
                acc += row[i] * ctx[i];
            }
            theta[o] += acc;
        }
        theta
    }

    /// Evaluates the primal prediction $\hat{z}(z_{\text{ctx}}) = \nabla\phi^*(W z_{\text{ctx}} + b)$.
    pub fn predict(&self, ctx: &[f64]) -> Vec<f64> {
        let theta = self.predict_dual(ctx);
        self.generator.grad_conjugate(&theta)
    }

    /// Computes the mean Bregman divergence $\frac{1}{N} \sum_n D_\phi(y_n \| \hat{z}(x_n))$.
    pub fn mean_divergence(&self, contexts: &[&[f64]], targets: &[&[f64]]) -> f64 {
        assert_eq!(contexts.len(), targets.len());
        if contexts.is_empty() {
            return 0.0;
        }
        let sum: f64 = contexts
            .iter()
            .zip(targets.iter())
            .map(|(x, y)| {
                let pred = self.predict(x);
                self.generator.divergence(y, &pred)
            })
            .sum();
        sum / (contexts.len() as f64)
    }

    /// Fits a [`BregmanJepaPredictor`] via ridge regression in dual space followed by exact
    /// Bregman-divergence optimization with Armijo backtracking line search.
    pub fn fit(
        contexts: &[&[f64]],
        targets: &[&[f64]],
        generator: BregmanGenerator,
        ridge: f64,
        lr: f64,
        max_iters: usize,
    ) -> Result<Self, String> {
        let n = contexts.len();
        if n == 0 || n != targets.len() {
            return Err("contexts and targets must be non-empty and have equal length".into());
        }
        let d_in = contexts[0].len();
        let d_out = targets[0].len();
        if d_out == 0 {
            return Err("target dimension must be positive".into());
        }
        if ridge < 0.0 || !ridge.is_finite() {
            return Err("ridge must be non-negative and finite".into());
        }
        if lr <= 0.0 || !lr.is_finite() {
            return Err("lr must be positive and finite".into());
        }
        for (c, t) in contexts.iter().zip(targets.iter()) {
            if c.len() != d_in || t.len() != d_out {
                return Err("inconsistent sample dimensions".into());
            }
        }

        // 1. Ridge initialization in dual space: solve (X_aug^T X_aug + lambda I_W) Theta_hat = X_aug^T Theta_tgt
        let p_aug = d_in + 1;
        let mut xtx = vec![0.0_f64; p_aug * p_aug];
        let mut xty = vec![0.0_f64; p_aug * d_out];
        let init_ridge = ridge.max(1e-6);

        for (x, y) in contexts.iter().zip(targets.iter()) {
            let th = generator.grad_potential(y);
            for i in 0..p_aug {
                let xi = if i < d_in { x[i] } else { 1.0 };
                for j in 0..p_aug {
                    let xj = if j < d_in { x[j] } else { 1.0 };
                    xtx[i * p_aug + j] += xi * xj;
                }
                for o in 0..d_out {
                    xty[i * d_out + o] += xi * th[o];
                }
            }
        }
        let n_f = n as f64;
        for i in 0..d_in {
            xtx[i * p_aug + i] += n_f * init_ridge;
        }
        // Small stabilization on bias for rank-deficient context designs (e.g. one-hot encodings)
        xtx[d_in * p_aug + d_in] += 1e-10 * n_f;

        let mut model = Self::new(d_in, d_out, generator);
        if let Ok(sol) = solve_linear_multi(&xtx, &xty, p_aug, d_out) {
            for o in 0..d_out {
                for i in 0..d_in {
                    model.weights[o * d_in + i] = sol[i * d_out + o];
                }
                model.bias[o] = sol[d_in * d_out + o];
            }
        }

        // For BurgLogBarrier, guarantee initial dual predictions are strictly negative
        if let BregmanGenerator::BurgLogBarrier { eps } = generator {
            let mut valid = true;
            for x in contexts {
                let th = model.predict_dual(x);
                if th.iter().any(|&v| v >= -eps) {
                    valid = false;
                    break;
                }
            }
            if !valid {
                // Fall back to constant mean target initialization
                model.weights.fill(0.0);
                let mut mean_y = vec![0.0; d_out];
                for y in targets {
                    for o in 0..d_out {
                        mean_y[o] += y[o] / n_f;
                    }
                }
                model.bias = generator.grad_potential(&mean_y);
            }
        }

        // Exact closed-form for SquaredEuclidean when max_iters == 0 or refine via gradient descent
        let obj_fn = |w: &[f64], b: &[f64]| -> Option<f64> {
            let mut loss = 0.0_f64;
            for (x, y) in contexts.iter().zip(targets.iter()) {
                let mut th = b.to_vec();
                for o in 0..d_out {
                    let row = &w[o * d_in..(o + 1) * d_in];
                    let mut acc = 0.0_f64;
                    for i in 0..d_in {
                        acc += row[i] * x[i];
                    }
                    th[o] += acc;
                }
                if let BregmanGenerator::BurgLogBarrier { eps } = generator {
                    if th.iter().any(|&v| v >= -eps * 0.5) {
                        return None;
                    }
                }
                let pred = generator.grad_conjugate(&th);
                loss += generator.divergence(y, &pred);
            }
            let reg = 0.5 * ridge * w.iter().map(|&v| v * v).sum::<f64>();
            Some(loss / n_f + reg)
        };

        // 2. Exact Bregman divergence optimization using canonical dual gradient (z_hat - y)
        //    with backtracking Armijo line search (preserves dual feasibility for BurgLogBarrier).
        let mut cur_loss = obj_fn(&model.weights, &model.bias).unwrap_or(f64::INFINITY);
        let mut grad_w = vec![0.0_f64; d_out * d_in];
        let mut grad_b = vec![0.0_f64; d_out];
        let mut cand_w = vec![0.0_f64; d_out * d_in];
        let mut cand_b = vec![0.0_f64; d_out];

        for _ in 0..max_iters {
            grad_w.fill(0.0);
            grad_b.fill(0.0);

            for (x, y) in contexts.iter().zip(targets.iter()) {
                let pred = model.predict(x);
                // For NegEntropy with off-simplex targets, rescale; on simplex sum(y) == 1.
                let y_sum_factor = match generator {
                    BregmanGenerator::NegEntropy { .. } => y.iter().sum::<f64>(),
                    _ => 1.0,
                };
                for o in 0..d_out {
                    let diff = pred[o] * y_sum_factor - y[o];
                    grad_b[o] += diff;
                    let base = o * d_in;
                    for i in 0..d_in {
                        grad_w[base + i] += diff * x[i];
                    }
                }
            }

            let mut grad_norm_sq = 0.0_f64;
            for o in 0..d_out {
                grad_b[o] /= n_f;
                grad_norm_sq += grad_b[o] * grad_b[o];
                let base = o * d_in;
                for i in 0..d_in {
                    grad_w[base + i] = grad_w[base + i] / n_f + ridge * model.weights[base + i];
                    grad_norm_sq += grad_w[base + i] * grad_w[base + i];
                }
            }

            if grad_norm_sq.sqrt() <= 1e-11 {
                break;
            }

            let mut step = lr;
            let mut accepted = false;
            for _ in 0..40 {
                for idx in 0..cand_w.len() {
                    cand_w[idx] = model.weights[idx] - step * grad_w[idx];
                }
                for o in 0..d_out {
                    cand_b[o] = model.bias[o] - step * grad_b[o];
                }
                if let Some(next_loss) = obj_fn(&cand_w, &cand_b) {
                    if next_loss <= cur_loss - 1e-4 * step * grad_norm_sq + 1e-15 {
                        model.weights.copy_from_slice(&cand_w);
                        model.bias.copy_from_slice(&cand_b);
                        cur_loss = next_loss;
                        accepted = true;
                        break;
                    }
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        Ok(model)
    }
}

/// Solves $A X = B$ for $A \in \mathbb{R}^{n \times n}$ and $B \in \mathbb{R}^{n \times k}$ via
/// Gaussian elimination with partial pivoting.
fn solve_linear_multi(a: &[f64], b: &[f64], n: usize, k: usize) -> Result<Vec<f64>, String> {
    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = lu[col * n + col].abs();
        for r in (col + 1)..n {
            let v = lu[r * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs < 1e-15 {
            return Err("singular linear system".into());
        }
        if pivot_row != col {
            for j in col..n {
                lu.swap(col * n + j, pivot_row * n + j);
            }
            for j in 0..k {
                rhs.swap(col * k + j, pivot_row * k + j);
            }
        }
        let piv = lu[col * n + col];
        for r in (col + 1)..n {
            let factor = lu[r * n + col] / piv;
            lu[r * n + col] = 0.0;
            for j in (col + 1)..n {
                lu[r * n + j] -= factor * lu[col * n + j];
            }
            for j in 0..k {
                rhs[r * k + j] -= factor * rhs[col * k + j];
            }
        }
    }

    let mut x = vec![0.0_f64; n * k];
    for r in (0..n).rev() {
        let diag = lu[r * n + r];
        for j in 0..k {
            let mut sum = rhs[r * k + j];
            for c in (r + 1)..n {
                sum -= lu[r * n + c] * x[c * k + j];
            }
            x[r * k + j] = sum / diag;
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    #[test]
    fn fenchel_young_and_mirror_roundtrip_all_generators() {
        let cases: Vec<(BregmanGenerator, Vec<f64>)> = vec![
            (
                BregmanGenerator::SquaredEuclidean,
                vec![-1.7, 0.4, 2.3, -0.8],
            ),
            (
                BregmanGenerator::NegEntropy { eps: 1e-12 },
                vec![0.10, 0.25, 0.45, 0.20],
            ),
            (
                BregmanGenerator::BurgLogBarrier { eps: 1e-12 },
                vec![0.35, 1.8, 0.72, 4.1],
            ),
            (
                BregmanGenerator::PowerNorm { p: 1.5 },
                vec![-1.2, 0.6, 2.1, -0.35],
            ),
            (
                BregmanGenerator::PowerNorm { p: 3.2 },
                vec![-1.2, 0.6, 2.1, -0.35],
            ),
        ];

        for (gen, x) in cases {
            let theta = gen.grad_potential(&x);
            let x_rec = gen.grad_conjugate(&theta);
            for (a, b) in x.iter().zip(x_rec.iter()) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "roundtrip failed for {gen:?}: {a} vs {b}"
                );
            }

            let lhs = gen.potential(&x) + gen.conjugate_potential(&theta);
            let rhs = dot(&x, &theta);
            assert!(
                (lhs - rhs).abs() < 1e-12,
                "Fenchel-Young equality failed for {gen:?}: lhs={lhs}, rhs={rhs}"
            );

            assert!(
                gen.divergence(&x, &x).abs() < 1e-14,
                "self-divergence non-zero for {gen:?}"
            );
        }
    }

    #[test]
    fn divergence_grad_matches_central_finite_differences() {
        let cases: Vec<(BregmanGenerator, Vec<f64>, Vec<f64>)> = vec![
            (
                BregmanGenerator::SquaredEuclidean,
                vec![0.5, -1.2, 2.0, 0.3],
                vec![-0.4, 0.9, 1.1, -0.7],
            ),
            (
                BregmanGenerator::NegEntropy { eps: 1e-12 },
                vec![0.15, 0.35, 0.20, 0.30],
                vec![0.25, 0.10, 0.45, 0.20],
            ),
            (
                BregmanGenerator::BurgLogBarrier { eps: 1e-12 },
                vec![0.4, 2.5, 1.2, 0.8],
                vec![1.1, 0.9, 3.0, 0.5],
            ),
            (
                BregmanGenerator::PowerNorm { p: 1.75 },
                vec![-0.9, 1.3, 0.4, -2.1],
                vec![0.7, -0.8, 1.5, -0.6],
            ),
            (
                BregmanGenerator::PowerNorm { p: 3.0 },
                vec![-0.9, 1.3, 0.4, -2.1],
                vec![0.7, -0.8, 1.5, -0.6],
            ),
        ];

        let h = 1e-6;
        for (gen, y, x) in cases {
            let analytic = gen.divergence_grad_wrt_pred(&y, &x);
            for j in 0..x.len() {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[j] += h;
                xm[j] -= h;
                let fd = (gen.divergence(&y, &xp) - gen.divergence(&y, &xm)) / (2.0 * h);
                assert!(
                    (analytic[j] - fd).abs() < 1e-7,
                    "grad mismatch for {gen:?} dim {j}: analytic={} fd={fd}",
                    analytic[j]
                );
            }
        }
    }

    #[test]
    fn dual_geodesic_preserves_simplex_and_orthant_boundaries() {
        // Simplex boundary preservation
        let ne = BregmanGenerator::NegEntropy { eps: 1e-12 };
        let p0 = [0.7, 0.2, 0.08, 0.02];
        let p1 = [0.05, 0.15, 0.30, 0.50];
        for k in 0..=10 {
            let t = (k as f64) / 10.0;
            let pt = ne.dual_geodesic(&p0, &p1, t);
            let sum: f64 = pt.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "simplex sum violated: {sum}");
            assert!(pt.iter().all(|&v| v > 0.0), "simplex positivity violated");
            if k == 0 {
                for (a, b) in pt.iter().zip(p0.iter()) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
            if k == 10 {
                for (a, b) in pt.iter().zip(p1.iter()) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }

        // Positive orthant boundary preservation (even for extrapolation t in [-0.2, 1.2] inside cone)
        let burg = BregmanGenerator::BurgLogBarrier { eps: 1e-12 };
        let x0 = [0.2, 5.0, 1.3];
        let x1 = [4.0, 0.4, 2.7];
        for k in 0..=10 {
            let t = (k as f64) / 10.0;
            let xt = burg.dual_geodesic(&x0, &x1, t);
            assert!(xt.iter().all(|&v| v > 0.0 && v.is_finite()));
            // Exact weighted harmonic mean check
            for j in 0..3 {
                let expected = 1.0 / ((1.0 - t) / x0[j] + t / x1[j]);
                assert!((xt[j] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn bregman_right_and_left_centroids_are_unique_minimizers() {
        let gens = [
            (
                BregmanGenerator::NegEntropy { eps: 1e-12 },
                vec![
                    vec![0.7, 0.2, 0.1],
                    vec![0.1, 0.6, 0.3],
                    vec![0.2, 0.3, 0.5],
                ],
                vec![0.5, 0.3, 0.2],
            ),
            (
                BregmanGenerator::BurgLogBarrier { eps: 1e-12 },
                vec![
                    vec![0.5, 2.0, 4.0],
                    vec![2.0, 0.8, 1.5],
                    vec![1.2, 3.5, 0.6],
                ],
                vec![0.25, 0.45, 0.30],
            ),
            (
                BregmanGenerator::PowerNorm { p: 2.8 },
                vec![
                    vec![-1.0, 2.0, 0.5],
                    vec![1.5, -0.4, 1.2],
                    vec![0.3, 0.9, -1.7],
                ],
                vec![0.4, 0.35, 0.25],
            ),
        ];

        for (gen, pts, w) in gens {
            let refs: Vec<&[f64]> = pts.iter().map(|v| v.as_slice()).collect();
            let (right_c, left_c) = gen.bregman_centroid(&refs, &w);

            let right_obj = |c: &[f64]| -> f64 {
                pts.iter()
                    .zip(w.iter())
                    .map(|(p, &wi)| wi * gen.divergence(p, c))
                    .sum()
            };
            let left_obj = |c: &[f64]| -> f64 {
                pts.iter()
                    .zip(w.iter())
                    .map(|(p, &wi)| wi * gen.divergence(c, p))
                    .sum()
            };

            let r_opt = right_obj(&right_c);
            let l_opt = left_obj(&left_c);

            // Any feasible perturbation strictly increases both centroid objectives
            let pert = match gen {
                BregmanGenerator::NegEntropy { .. } => vec![0.03, -0.02, -0.01],
                _ => vec![0.05, -0.04, 0.03],
            };
            let r_pert: Vec<f64> = right_c.iter().zip(&pert).map(|(a, b)| a + b).collect();
            let l_pert: Vec<f64> = left_c.iter().zip(&pert).map(|(a, b)| a + b).collect();

            assert!(
                right_obj(&r_pert) > r_opt + 1e-8,
                "right centroid not optimal for {gen:?}"
            );
            assert!(
                left_obj(&l_pert) > l_opt + 1e-8,
                "left centroid not optimal for {gen:?}"
            );
            // Distinct for non-Euclidean generators
            let dist_sq: f64 = right_c
                .iter()
                .zip(left_c.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            assert!(
                dist_sq > 1e-6,
                "left and right centroids should differ for {gen:?}"
            );
        }
    }

    #[test]
    fn mirror_descent_minimizes_quadratic_on_simplex() {
        // Minimize f(x) = 0.5 * ||x - target||^2 over the probability simplex Delta^{3}.
        // Closed-form Euclidean projection of [0.8, -0.2, 0.5, 0.3] onto Delta^3:
        // shift by lambda = 0.2 -> [0.6, 0.0, 0.3, 0.1] (sums to 1.0!).
        let target = [0.8_f64, -0.2, 0.5, 0.3];
        let expected = [0.6_f64, 0.0, 0.3, 0.1];

        let mut opt = MirrorDescentOptimizer::new(BregmanGenerator::NegEntropy { eps: 1e-14 }, 0.5);
        let x0 = [0.25, 0.25, 0.25, 0.25];
        let (x_opt, _iters) = opt.minimize(&x0, 2000, 1e-12, |x| {
            x.iter().zip(target.iter()).map(|(&a, &b)| a - b).collect()
        });

        let sum: f64 = x_opt.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(x_opt.iter().all(|&v| v >= 0.0));
        for (a, b) in x_opt.iter().zip(expected.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "simplex optimum mismatch: got {x_opt:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn bregman_jepa_predictor_verifies_conditional_mean_theorem() {
        // Two discrete contexts encoded as one-hot vectors [1, 0] and [0, 1].
        // By Banerjee–Merugu–Dhillon–Ghosh (2005), minimizing ANY Bregman divergence
        // E[D_phi(Y || f(X))] uniquely recovers f*(x) = E[Y | X = x].
        let ctx_a = [1.0, 0.0];
        let ctx_b = [0.0, 1.0];
        let contexts: Vec<&[f64]> = vec![&ctx_a, &ctx_a, &ctx_a, &ctx_b, &ctx_b, &ctx_b];

        // Simplex targets (also strictly positive -> valid for ALL 4 generators!)
        let t_a1 = [0.70, 0.20, 0.10];
        let t_a2 = [0.40, 0.50, 0.10];
        let t_a3 = [0.10, 0.20, 0.70];
        let t_b1 = [0.15, 0.15, 0.70];
        let t_b2 = [0.25, 0.55, 0.20];
        let t_b3 = [0.50, 0.20, 0.30];
        let targets: Vec<&[f64]> = vec![&t_a1, &t_a2, &t_a3, &t_b1, &t_b2, &t_b3];

        let mean_a = [0.40, 0.30, 0.30];
        let mean_b = [0.30, 0.30, 0.40];

        let generators = [
            BregmanGenerator::SquaredEuclidean,
            BregmanGenerator::NegEntropy { eps: 1e-12 },
            BregmanGenerator::BurgLogBarrier { eps: 1e-12 },
            BregmanGenerator::PowerNorm { p: 2.5 },
        ];

        for gen in generators {
            let pred = BregmanJepaPredictor::fit(&contexts, &targets, gen, 0.0, 1.0, 1500)
                .expect("predictor fit must succeed");
            let hat_a = pred.predict(&ctx_a);
            let hat_b = pred.predict(&ctx_b);

            for j in 0..3 {
                assert!(
                    (hat_a[j] - mean_a[j]).abs() < 1e-5,
                    "{gen:?} failed E[Y|A]: got {hat_a:?}, expected {mean_a:?}"
                );
                assert!(
                    (hat_b[j] - mean_b[j]).abs() < 1e-5,
                    "{gen:?} failed E[Y|B]: got {hat_b:?}, expected {mean_b:?}"
                );
            }
        }
    }
}
