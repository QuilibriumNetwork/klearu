//! **System AF — Input-Convex Brenier Potential Flows (`IcnnPotential`) &
//! Monge–Ampère Exact 1-Step Optimal Transport.**
//!
//! By **Brenier's Theorem (1991)**, the unique $W_2$-optimal transport map
//! between absolutely continuous measures on $\mathbb{R}^d$ is the gradient of a
//! convex potential:
//! ```text
//! T_θ(x) = ∇_x ψ_θ(x),     ∇^2 ψ_θ(x) ⪰ α I_d  (strictly PSD, curl-free)
//! ```
//!
//! This module parameterizes $\psi_\theta(x)$ as a strictly $\alpha$-strongly
//! convex **Input-Convex Neural Network (ICNN)** (Amos–Xu–Kolter 2017):
//! ```text
//! z_0     = σ_β(W_x^(0) x + b^(0))
//! z_l     = σ_β(softplus(W_z^(l-1)) z_{l-1} + W_x^(l) x + b^(l)),   l = 1..L-1
//! ψ_θ(x)  = softplus(u_out)^T z_{L-1} + c^T x + (α / 2) ||x||_2^2
//! ```
//! where $\sigma_\beta(u) = \beta^{-1} \ln(1 + e^{\beta u})$ is smooth,
//! convex, and strictly increasing, and elementwise $\operatorname{softplus}(\cdot) > 0$
//! guarantees convexity for **all** unconstrained parameters!
//!
//! Key exact capabilities:
//! 1. **Exact analytical transport map** `T_θ(x) = ∇_x ψ_θ(x)` (`O(L h^2)`).
//! 2. **Exact analytical PSD Hessian** `∇^2 ψ_θ(x) = α I + Σ_l U_l^T diag(z̄_l ⊙ σ''_β(a_l)) U_l`
//!    and **Monge–Ampère log-determinant** `ln det ∇^2 ψ_θ(x)` via Cholesky.
//! 3. **Zero-curvature McCann displacement interpolation**: `x_t = (1 - t) x_0 + t T_θ(x_0)`.
//! 4. **Exact bidirectional Legendre conjugate inverse** `T_θ^{-1}(y) = ∇ψ_θ^*(y)`:
//!    solves `min_x (ψ_θ(x) - <x, y>)` via damped Newton with exact Hessian and
//!    Armijo backtracking — guaranteed global quadratic convergence in ~6–12 steps!
//! 5. **Exact analytical double-backprop** ([`IcnnPotential::backward_transport_map`])
//!    for training `T_θ(x) = ∇_x ψ_θ(x)` directly on OT pairs (e.g. Log-Sinkhorn
//!    coupled noise-to-data pairs) or dual Kantorovich objectives.

use crate::error::{ImageGenError, Result};

// ============================================================================
// Deterministic PRNG & Smooth Activation / Cholesky Primitives (`f64`)
// ============================================================================

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5_f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0_f64 * u1.ln()).sqrt();
        let theta = 2.0_f64 * std::f64::consts::PI * u2;
        (r * theta.cos()) as f32
    }

    fn fill_normal_shifted(&mut self, len: usize, mean: f32, std_dev: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(mean + self.next_normal() * std_dev);
        }
        out
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0_f64 {
        1.0_f64 / (1.0_f64 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0_f64 + e)
    }
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))` for weight positivity constraints.
#[inline]
fn softplus_unit_f64(x: f64) -> f64 {
    if x > 35.0_f64 {
        x
    } else if x < -35.0_f64 {
        x.exp()
    } else {
        x.max(0.0_f64) + (-x.abs()).exp().ln_1p()
    }
}

/// Inverse of `softplus(x) = ln(1 + exp(x))` for initializing positive weights cleanly.
#[inline]
fn softplus_inv_f32(y: f32) -> f32 {
    let yc = (y as f64).max(1e-6_f64);
    if yc > 20.0_f64 {
        yc as f32
    } else {
        (yc.exp_m1().ln()) as f32
    }
}

/// Numerically stable activation `σ_β(u) = (1 / β) ln(1 + exp(β u))` and its
/// exact first and second derivatives:
///   `σ'_β(u)  = sigmoid(β u)`
///   `σ''_β(u) = β * sigmoid(β u) * (1 - sigmoid(β u))`
#[inline]
fn softplus_beta_val_d1_d2(u: f64, beta: f64) -> (f64, f64, f64) {
    let bu = beta * u;
    let val = softplus_unit_f64(bu) / beta;
    let s = sigmoid_f64(bu);
    let q = beta * s * (1.0_f64 - s);
    (val, s, q)
}

/// Compute lower-triangular Cholesky factor `L` such that `H = L * L^T` for an
/// SPD matrix `H ∈ R^{d × d}` (row-major). Returns `None` if not numerically SPD.
fn cholesky_decompose_spd(h: &[f64], d: usize) -> Option<Vec<f64>> {
    debug_assert_eq!(h.len(), d * d);
    let mut l = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = h[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0_f64 {
                    return None;
                }
                l[i * d + j] = sum.sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    Some(l)
}

/// Solve `L L^T x = rhs` given lower-triangular Cholesky factor `L`.
fn cholesky_solve(l: &[f64], rhs: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0_f64; d];
    for i in 0..d {
        let mut acc = rhs[i];
        let row = i * d;
        for k in 0..i {
            acc -= l[row + k] * y[k];
        }
        y[i] = acc / l[row + i];
    }

    let mut x = vec![0.0_f64; d];
    for i in (0..d).rev() {
        let mut acc = y[i];
        for k in (i + 1)..d {
            acc -= l[k * d + i] * x[k];
        }
        x[i] = acc / l[i * d + i];
    }
    x
}

/// Compute `ln det(H) = 2 * sum_i ln(L_ii)` for an SPD matrix `H`.
pub fn log_det_spd_cholesky(h: &[f64], d: usize) -> Option<f64> {
    let l = cholesky_decompose_spd(h, d)?;
    let mut acc = 0.0_f64;
    for i in 0..d {
        acc += l[i * d + i].ln();
    }
    Some(2.0_f64 * acc)
}

// ============================================================================
// ICNN Brenier Potential Configuration & Parameters
// ============================================================================

/// Configuration for [`IcnnPotential`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IcnnConfig {
    /// Ambient Euclidean space dimension `d` (`x ∈ R^d`).
    pub dim: usize,
    /// Hidden width `h` per convex layer.
    pub hidden_dim: usize,
    /// Number of ICNN hidden layers `L >= 1`.
    pub num_layers: usize,
    /// Strong convexity coefficient `α > 0` (`∇^2 ψ_θ(x) ⪰ α I_d` everywhere).
    pub strong_convexity: f32,
    /// Sharpness `β > 0` of the smooth convex activation `σ_β(u) = ln(1 + exp(β u)) / β`.
    pub softplus_beta: f32,
}

impl Default for IcnnConfig {
    fn default() -> Self {
        Self {
            dim: 8,
            hidden_dim: 32,
            num_layers: 3,
            strong_convexity: 0.2_f32,
            softplus_beta: 2.0_f32,
        }
    }
}

impl IcnnConfig {
    /// Validate ICNN architecture and convexity hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 {
            return Err(ImageGenError::Config("IcnnConfig.dim must be > 0".into()));
        }
        if self.hidden_dim == 0 {
            return Err(ImageGenError::Config(
                "IcnnConfig.hidden_dim must be > 0".into(),
            ));
        }
        if self.num_layers == 0 {
            return Err(ImageGenError::Config(
                "IcnnConfig.num_layers must be >= 1".into(),
            ));
        }
        if !(self.strong_convexity.is_finite() && self.strong_convexity > 0.0) {
            return Err(ImageGenError::Config(format!(
                "IcnnConfig.strong_convexity must be finite and > 0, got {}",
                self.strong_convexity
            )));
        }
        if !(self.softplus_beta.is_finite() && self.softplus_beta > 0.0) {
            return Err(ImageGenError::Config(format!(
                "IcnnConfig.softplus_beta must be finite and > 0, got {}",
                self.softplus_beta
            )));
        }
        Ok(())
    }
}

/// Strictly strongly convex Input-Convex Neural Network Brenier potential `ψ_θ(x)`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IcnnPotential {
    /// Architecture and convexity hyperparameters.
    pub cfg: IcnnConfig,
    /// Input-skip weight matrices `W_x^(l)` (`num_layers` matrices, each `[hidden_dim, dim]`).
    pub w_x: Vec<Vec<f32>>,
    /// Unconstrained hidden-to-hidden weights `W_z^(k)` (`num_layers - 1` matrices,
    /// each `[hidden_dim, hidden_dim]`), passed elementwise through `softplus(·) > 0`.
    pub w_z: Vec<Vec<f32>>,
    /// Layer bias vectors `b^(l)` (`num_layers` vectors, each `[hidden_dim]`).
    pub b: Vec<Vec<f32>>,
    /// Unconstrained output weights `u_out` (`[hidden_dim]`), passed through `softplus(·) > 0`.
    pub u_out: Vec<f32>,
    /// Linear tilt vector `c` (`[dim]`, contributes `c^T x` to `ψ` and `+c` to `T(x)`).
    pub c: Vec<f32>,
}

/// Parameter gradients of a loss depending on the Brenier transport map `T_θ(x) = ∇_x ψ_θ(x)`.
#[derive(Debug, Clone, PartialEq)]
pub struct IcnnGrads {
    pub d_w_x: Vec<Vec<f32>>,
    pub d_w_z: Vec<Vec<f32>>,
    pub d_b: Vec<Vec<f32>>,
    pub d_u_out: Vec<f32>,
    pub d_c: Vec<f32>,
}

impl IcnnGrads {
    /// Allocate zero-initialized gradient buffers matching `cfg`.
    pub fn zeros(cfg: &IcnnConfig) -> Self {
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let l = cfg.num_layers;
        Self {
            d_w_x: (0..l).map(|_| vec![0.0_f32; h * d]).collect(),
            d_w_z: (0..l.saturating_sub(1))
                .map(|_| vec![0.0_f32; h * h])
                .collect(),
            d_b: (0..l).map(|_| vec![0.0_f32; h]).collect(),
            d_u_out: vec![0.0_f32; h],
            d_c: vec![0.0_f32; d],
        }
    }

    /// Accumulate `other` into `self` in-place.
    pub fn add_assign(&mut self, other: &Self) {
        for (dst, src) in self.d_w_x.iter_mut().zip(other.d_w_x.iter()) {
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        }
        for (dst, src) in self.d_w_z.iter_mut().zip(other.d_w_z.iter()) {
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        }
        for (dst, src) in self.d_b.iter_mut().zip(other.d_b.iter()) {
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        }
        for (a, &b) in self.d_u_out.iter_mut().zip(other.d_u_out.iter()) {
            *a += b;
        }
        for (a, &b) in self.d_c.iter_mut().zip(other.d_c.iter()) {
            *a += b;
        }
    }
}

/// Cached forward + first-order reverse state in `f64` for a single point `x`.
struct IcnnForwardCacheF64 {
    a_pos: Vec<Vec<f64>>,   // softplus(W_z^(l-1)) for l=1..L-1 (len = L - 1)
    z: Vec<Vec<f64>>,       // z_l (len = L)
    s: Vec<Vec<f64>>,       // σ'_β(a_l) (len = L)
    q: Vec<Vec<f64>>,       // σ''_β(a_l) (len = L)
    z_bar: Vec<Vec<f64>>,   // ∂ψ / ∂z_l (len = L)
    g: Vec<Vec<f64>>,       // ∂ψ / ∂a_l = z_bar_l ⊙ s_l (len = L)
    psi: f64,
    grad_x: Vec<f64>,       // T_θ(x) = ∇_x ψ_θ(x)
}

impl IcnnPotential {
    /// Construct a new [`IcnnPotential`] with well-conditioned, depth-stable
    /// deterministic pseudo-random initialization.
    pub fn new(cfg: IcnnConfig, seed: u64) -> Result<Self> {
        cfg.validate()?;
        let mut rng = SplitMix64::new(seed);
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let l = cfg.num_layers;

        let wx_std = 0.6_f32 / (d as f32).sqrt();
        // Initialize W_z and u_out so softplus(W_z) row sums stay O(0.5) across arbitrary depth.
        let wz_mean = softplus_inv_f32(0.5_f32 / (h as f32));
        let uout_mean = softplus_inv_f32(0.5_f32 / (h as f32));

        let mut w_x = Vec::with_capacity(l);
        let mut b = Vec::with_capacity(l);
        for _ in 0..l {
            w_x.push(rng.fill_normal_shifted(h * d, 0.0_f32, wx_std));
            b.push(rng.fill_normal_shifted(h, 0.0_f32, 0.1_f32));
        }

        let mut w_z = Vec::with_capacity(l.saturating_sub(1));
        for _ in 0..l.saturating_sub(1) {
            w_z.push(rng.fill_normal_shifted(h * h, wz_mean, 0.25_f32));
        }

        let u_out = rng.fill_normal_shifted(h, uout_mean, 0.25_f32);
        let c = vec![0.0_f32; d];

        Ok(Self {
            cfg,
            w_x,
            w_z,
            b,
            u_out,
            c,
        })
    }

    /// Evaluate forward activations, scalar potential `ψ(x)`, and exact gradient
    /// `T(x) = ∇_x ψ(x)` in `f64` for maximum numerical accuracy.
    fn forward_and_grad_f64(&self, x: &[f64]) -> IcnnForwardCacheF64 {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        let l_cnt = self.cfg.num_layers;
        let beta = self.cfg.softplus_beta as f64;
        let alpha = self.cfg.strong_convexity as f64;
        assert_eq!(x.len(), d, "input dimension mismatch");

        // Positive transformed hidden-to-hidden matrices A_l = softplus(W_z^(l-1)) > 0.
        let mut a_pos = Vec::with_capacity(l_cnt.saturating_sub(1));
        for wz in &self.w_z {
            let mut mat = Vec::with_capacity(h * h);
            for &v in wz {
                mat.push(softplus_unit_f64(v as f64));
            }
            a_pos.push(mat);
        }

        let mut w_out = Vec::with_capacity(h);
        for &v in &self.u_out {
            w_out.push(softplus_unit_f64(v as f64));
        }

        // Forward pass through layers l = 0..L-1.
        let mut z: Vec<Vec<f64>> = Vec::with_capacity(l_cnt);
        let mut s: Vec<Vec<f64>> = Vec::with_capacity(l_cnt);
        let mut q: Vec<Vec<f64>> = Vec::with_capacity(l_cnt);

        for l in 0..l_cnt {
            let wx = &self.w_x[l];
            let bl = &self.b[l];
            let mut zl = vec![0.0_f64; h];
            let mut sl = vec![0.0_f64; h];
            let mut ql = vec![0.0_f64; h];

            for i in 0..h {
                let mut act = bl[i] as f64;
                let wx_row = i * d;
                for j in 0..d {
                    act += (wx[wx_row + j] as f64) * x[j];
                }
                if l > 0 {
                    let a_mat = &a_pos[l - 1];
                    let z_prev = &z[l - 1];
                    let a_row = i * h;
                    for k in 0..h {
                        act += a_mat[a_row + k] * z_prev[k];
                    }
                }
                let (val, d1, d2) = softplus_beta_val_d1_d2(act, beta);
                zl[i] = val;
                sl[i] = d1;
                ql[i] = d2;
            }
            z.push(zl);
            s.push(sl);
            q.push(ql);
        }

        // Potential ψ(x) = w_out^T z_{L-1} + c^T x + 0.5 * α * ||x||^2.
        let z_last = &z[l_cnt - 1];
        let mut psi = 0.0_f64;
        for i in 0..h {
            psi += w_out[i] * z_last[i];
        }
        for j in 0..d {
            psi += (self.c[j] as f64) * x[j] + 0.5_f64 * alpha * x[j] * x[j];
        }

        // Reverse pass for exact Brenier transport map T(x) = ∇_x ψ(x).
        let mut z_bar = vec![vec![0.0_f64; h]; l_cnt];
        let mut g = vec![vec![0.0_f64; h]; l_cnt];
        z_bar[l_cnt - 1].clone_from(&w_out);

        for l in (0..l_cnt).rev() {
            for i in 0..h {
                g[l][i] = z_bar[l][i] * s[l][i];
            }
            if l > 0 {
                let a_mat = &a_pos[l - 1];
                for i in 0..h {
                    let gi = g[l][i];
                    let a_row = i * h;
                    for k in 0..h {
                        z_bar[l - 1][k] += a_mat[a_row + k] * gi;
                    }
                }
            }
        }

        let mut grad_x = vec![0.0_f64; d];
        for j in 0..d {
            grad_x[j] = (self.c[j] as f64) + alpha * x[j];
        }
        for l in 0..l_cnt {
            let wx = &self.w_x[l];
            let gl = &g[l];
            for i in 0..h {
                let gi = gl[i];
                let wx_row = i * d;
                for j in 0..d {
                    grad_x[j] += (wx[wx_row + j] as f64) * gi;
                }
            }
        }

        IcnnForwardCacheF64 {
            a_pos,
            z,
            s,
            q,
            z_bar,
            g,
            psi,
            grad_x,
        }
    }

    /// Evaluate the exact `(psi, grad, hessian)` in `f64` at `x ∈ R^d`.
    ///
    /// Uses the exact identity:
    /// ```text
    /// ∇^2 ψ(x) = α I_d + sum_{l=0}^{L-1} U_l^T diag(z̄_l ⊙ σ''_β(a_l)) U_l
    /// ```
    /// where `U_l = ∂a_l / ∂x ∈ R^{h × d}` satisfies `U_0 = W_x^(0)`,
    /// `J_l = diag(σ'_β(a_l)) U_l`, `U_l = A_l J_{l-1} + W_x^(l)`.
    fn potential_grad_hessian_f64(&self, x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        let l_cnt = self.cfg.num_layers;
        let alpha = self.cfg.strong_convexity as f64;
        let cache = self.forward_and_grad_f64(x);

        let mut hess = vec![0.0_f64; d * d];
        for j in 0..d {
            hess[j * d + j] = alpha;
        }

        let mut j_prev = vec![0.0_f64; h * d];
        let mut u_curr = vec![0.0_f64; h * d];

        for l in 0..l_cnt {
            let wx = &self.w_x[l];
            if l == 0 {
                for idx in 0..(h * d) {
                    u_curr[idx] = wx[idx] as f64;
                }
            } else {
                let a_mat = &cache.a_pos[l - 1];
                for i in 0..h {
                    let u_row = i * d;
                    let wx_row = i * d;
                    for j in 0..d {
                        u_curr[u_row + j] = wx[wx_row + j] as f64;
                    }
                    let a_row = i * h;
                    for k in 0..h {
                        let aik = a_mat[a_row + k];
                        let jp_row = k * d;
                        for j in 0..d {
                            u_curr[u_row + j] += aik * j_prev[jp_row + j];
                        }
                    }
                }
            }

            // Accumulate symmetric PSD rank-1 outer products:
            //   H += sum_i (z_bar[l][i] * q[l][i]) * u_i u_i^T.
            for i in 0..h {
                let weight = cache.z_bar[l][i] * cache.q[l][i];
                let u_row = i * d;
                for r in 0..d {
                    let wr = weight * u_curr[u_row + r];
                    let h_row = r * d;
                    for c in r..d {
                        hess[h_row + c] += wr * u_curr[u_row + c];
                    }
                }
            }

            // Prepare J_l = diag(s_l) * U_l for next layer.
            if l + 1 < l_cnt {
                for i in 0..h {
                    let si = cache.s[l][i];
                    let row = i * d;
                    for j in 0..d {
                        j_prev[row + j] = si * u_curr[row + j];
                    }
                }
            }
        }

        // Mirror upper triangle to lower triangle for exact bit-level symmetry.
        for r in 0..d {
            for c in (r + 1)..d {
                hess[c * d + r] = hess[r * d + c];
            }
        }

        (cache.psi, cache.grad_x, hess)
    }

    /// Evaluate the scalar strictly convex Brenier potential `ψ_θ(x)`.
    pub fn potential(&self, x: &[f32]) -> f32 {
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        self.forward_and_grad_f64(&x64).psi as f32
    }

    /// Evaluate the exact analytical Brenier optimal transport map `T_θ(x) = ∇_x ψ_θ(x)`.
    pub fn transport_map(&self, x: &[f32]) -> Vec<f32> {
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        self.forward_and_grad_f64(&x64)
            .grad_x
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }

    /// Evaluate `T_θ(x) = ∇_x ψ_θ(x)` across a flattened batch `[batch, dim]`.
    pub fn transport_map_batch(&self, x_batch: &[f32], batch: usize) -> Vec<f32> {
        let d = self.cfg.dim;
        assert_eq!(x_batch.len(), batch * d, "x_batch length mismatch");
        let mut out = vec![0.0_f32; batch * d];
        let mut x64 = vec![0.0_f64; d];
        for bi in 0..batch {
            let x_row = &x_batch[bi * d..(bi + 1) * d];
            for j in 0..d {
                x64[j] = x_row[j] as f64;
            }
            let grad = self.forward_and_grad_f64(&x64).grad_x;
            let out_row = &mut out[bi * d..(bi + 1) * d];
            for j in 0..d {
                out_row[j] = grad[j] as f32;
            }
        }
        out
    }

    /// Compute both the exact Brenier transport map `T_θ(x) = ∇_x ψ_θ(x)` (`[dim]`)
    /// and the exact symmetric positive-definite Hessian `∇^2 ψ_θ(x)` (`[dim * dim]`,
    /// row-major, satisfying `∇^2 ψ_θ(x) ⪰ α I_d`).
    pub fn transport_map_and_hessian(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let (_psi, grad, hess) = self.potential_grad_hessian_f64(&x64);
        (
            grad.into_iter().map(|v| v as f32).collect(),
            hess.into_iter().map(|v| v as f32).collect(),
        )
    }

    /// Compute the exact Monge–Ampère change-of-variables log-determinant
    /// `ln det(∇^2 ψ_θ(x))` via Cholesky factorization of the exact SPD Hessian.
    pub fn monge_ampere_log_det(&self, x: &[f32]) -> f64 {
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let (_psi, _grad, hess) = self.potential_grad_hessian_f64(&x64);
        log_det_spd_cholesky(&hess, self.cfg.dim)
            .expect("ICNN Hessian with strong_convexity > 0 is strictly SPD")
    }

    /// Compute `(T_θ(x), ∇^2 ψ_θ(x), ln det ∇^2 ψ_θ(x))` in a single pass.
    pub fn transport_map_hessian_and_log_det(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>, f64) {
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let (_psi, grad, hess) = self.potential_grad_hessian_f64(&x64);
        let log_det = log_det_spd_cholesky(&hess, self.cfg.dim)
            .expect("ICNN Hessian with strong_convexity > 0 is strictly SPD");
        (
            grad.into_iter().map(|v| v as f32).collect(),
            hess.into_iter().map(|v| v as f32).collect(),
            log_det,
        )
    }

    /// Exact zero-curvature McCann displacement interpolation along the
    /// Wasserstein-2 geodesic:
    /// ```text
    /// x_t = (1 - t) x_0 + t ∇ψ_θ(x_0).
    /// ```
    pub fn displacement_interpolate(&self, x0: &[f32], t: f32) -> Vec<f32> {
        let tx = self.transport_map(x0);
        let one_minus_t = 1.0_f32 - t;
        x0.iter()
            .zip(tx.iter())
            .map(|(&a, &b)| one_minus_t * a + t * b)
            .collect()
    }

    /// **Exact Convex Legendre Conjugate Inverse** `x* = T_θ^{-1}(y) = ∇ψ_θ^*(y)`.
    ///
    /// Solves the strictly `α`-strongly convex minimization problem
    /// ```text
    /// x* = argmin_x  Φ(x),    Φ(x) = ψ_θ(x) - <x, y>
    /// ```
    /// whose unique global minimizer satisfies `∇ψ_θ(x*) = y`, using **damped
    /// Newton's method with the exact analytical Hessian `∇^2 ψ_θ(x)` and
    /// Armijo backtracking line search**.
    ///
    /// Returns `(x_inv, final_grad_norm, iters)`.
    pub fn inverse_map(&self, y: &[f32], max_iters: usize, tol: f64) -> (Vec<f32>, f64, usize) {
        let d = self.cfg.dim;
        assert_eq!(y.len(), d, "target y dimension mismatch");
        let y64: Vec<f64> = y.iter().map(|&v| v as f64).collect();

        // Warm-start at x = y (near identity for trained OT maps, well-conditioned everywhere).
        let mut x = y64.clone();
        let mut iters_used = 0usize;

        let eval_phi = |xv: &[f64]| -> f64 {
            let psi = self.forward_and_grad_f64(xv).psi;
            let mut dot = 0.0_f64;
            for j in 0..d {
                dot += xv[j] * y64[j];
            }
            psi - dot
        };

        let mut grad_norm = f64::INFINITY;

        for iter in 1..=max_iters {
            let (psi, grad_psi, hess) = self.potential_grad_hessian_f64(&x);
            let mut phi_x = psi;
            let mut grad_phi = vec![0.0_f64; d];
            let mut g_sq = 0.0_f64;
            for j in 0..d {
                phi_x -= x[j] * y64[j];
                let gj = grad_psi[j] - y64[j];
                grad_phi[j] = gj;
                g_sq += gj * gj;
            }
            grad_norm = g_sq.sqrt();
            if grad_norm <= tol {
                return (x.into_iter().map(|v| v as f32).collect(), grad_norm, iters_used);
            }

            // Newton step: H * dx = -grad_phi.
            let neg_grad: Vec<f64> = grad_phi.iter().map(|&v| -v).collect();
            let dx = if let Some(l_chol) = cholesky_decompose_spd(&hess, d) {
                cholesky_solve(&l_chol, &neg_grad, d)
            } else {
                // Defensive Levenberg shift (never needed for valid strong_convexity > 0).
                let mut h_reg = hess.clone();
                for j in 0..d {
                    h_reg[j * d + j] += 1e-4_f64;
                }
                let l_chol = cholesky_decompose_spd(&h_reg, d)
                    .expect("shifted SPD Hessian Cholesky failed");
                cholesky_solve(&l_chol, &neg_grad, d)
            };

            let mut dir_deriv = 0.0_f64;
            for j in 0..d {
                dir_deriv += grad_phi[j] * dx[j];
            }

            // Armijo backtracking line search (c1 = 1e-4).
            let mut step = 1.0_f64;
            let mut x_trial = vec![0.0_f64; d];
            for _ in 0..40 {
                for j in 0..d {
                    x_trial[j] = x[j] + step * dx[j];
                }
                let phi_trial = eval_phi(&x_trial);
                if phi_trial.is_finite() && phi_trial <= phi_x + 1e-4_f64 * step * dir_deriv {
                    break;
                }
                step *= 0.5_f64;
            }

            x = x_trial;
            iters_used = iter;

            // Check updated residual norm immediately after step.
            let g_after = self.forward_and_grad_f64(&x).grad_x;
            let mut gn_sq = 0.0_f64;
            for j in 0..d {
                let diff = g_after[j] - y64[j];
                gn_sq += diff * diff;
            }
            grad_norm = gn_sq.sqrt();
            if grad_norm <= tol {
                return (x.into_iter().map(|v| v as f32).collect(), grad_norm, iters_used);
            }
        }

        (x.into_iter().map(|v| v as f32).collect(), grad_norm, iters_used)
    }

    /// **Exact Analytical Double-Backprop for Training the Brenier Transport Map**
    /// `T_θ(x) = ∇_x ψ_θ(x)`.
    ///
    /// Given input point `x` (`[dim]`) and upstream gradient `d_t = ∂L / ∂T_θ(x)`
    /// (`[dim]`), computes exact analytical gradients `(d_x, IcnnGrads)` of the
    /// directional scalar `S(x, θ) = <d_t, ∇_x ψ_θ(x)>` via forward-over-reverse
    /// differentiation through the ICNN reverse pass (notice `d_x = (∇^2 ψ_θ(x)) d_t`!).
    pub fn backward_transport_map(&self, x: &[f32], d_t: &[f32]) -> (Vec<f32>, IcnnGrads) {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        let l_cnt = self.cfg.num_layers;
        let alpha = self.cfg.strong_convexity as f64;
        assert_eq!(x.len(), d, "x dimension mismatch");
        assert_eq!(d_t.len(), d, "d_t dimension mismatch");

        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let v: Vec<f64> = d_t.iter().map(|&u| u as f64).collect();
        let cache = self.forward_and_grad_f64(&x64);

        let mut d_w_x = (0..l_cnt).map(|_| vec![0.0_f64; h * d]).collect::<Vec<_>>();
        let mut d_a_pos = (0..l_cnt.saturating_sub(1))
            .map(|_| vec![0.0_f64; h * h])
            .collect::<Vec<_>>();
        let mut d_b = (0..l_cnt).map(|_| vec![0.0_f64; h]).collect::<Vec<_>>();

        // Step A: Direct terms from S = v^T c + α v^T x + sum_l g_l^T (W_x^(l) v),
        // and reverse through the reverse pass for T(x) (runs forward l = 0..L-1!).
        let mut hat_z_bar = vec![vec![0.0_f64; h]; l_cnt];
        let mut hat_s = vec![vec![0.0_f64; h]; l_cnt];

        for l in 0..l_cnt {
            let wx = &self.w_x[l];
            let gl = &cache.g[l];

            // Direct outer product ∂S / ∂W_x^(l) += g_l * v^T, and hat_g_l = W_x^(l) * v.
            let mut hat_g = vec![0.0_f64; h];
            for i in 0..h {
                let gi = gl[i];
                let row = i * d;
                let mut acc = 0.0_f64;
                for j in 0..d {
                    d_w_x[l][row + j] += gi * v[j];
                    acc += (wx[row + j] as f64) * v[j];
                }
                hat_g[i] = acc;
            }

            // Reverse through z_bar[l-1] = A_l^T g_l:
            //   hat_g_l  += A_l * hat_z_bar[l-1]
            //   d_A_l    += g_l * hat_z_bar[l-1]^T
            if l > 0 {
                let a_mat = &cache.a_pos[l - 1];
                let hzb_prev = &hat_z_bar[l - 1];
                for i in 0..h {
                    let gi = gl[i];
                    let a_row = i * h;
                    let mut acc = 0.0_f64;
                    for k in 0..h {
                        acc += a_mat[a_row + k] * hzb_prev[k];
                        d_a_pos[l - 1][a_row + k] += gi * hzb_prev[k];
                    }
                    hat_g[i] += acc;
                }
            }

            // Reverse through g_l = z_bar_l ⊙ s_l:
            for i in 0..h {
                hat_z_bar[l][i] = hat_g[i] * cache.s[l][i];
                hat_s[l][i] = hat_g[i] * cache.z_bar[l][i];
            }
        }

        // ∂S / ∂w_out = hat_z_bar[L-1] (which equals dz_{L-1}[v]).
        let mut d_u_out = vec![0.0_f32; h];
        for i in 0..h {
            let d_wout_i = hat_z_bar[l_cnt - 1][i];
            d_u_out[i] = (d_wout_i * sigmoid_f64(self.u_out[i] as f64)) as f32;
        }

        // Step B: Reverse through the forward pass (l = L-1 down to 0).
        let mut tilde_z = vec![0.0_f64; h];
        let mut d_x64 = vec![0.0_f64; d];
        for j in 0..d {
            d_x64[j] = alpha * v[j];
        }

        for l in (0..l_cnt).rev() {
            let mut hat_a = vec![0.0_f64; h];
            for i in 0..h {
                hat_a[i] = hat_s[l][i] * cache.q[l][i] + tilde_z[i] * cache.s[l][i];
                d_b[l][i] += hat_a[i];
            }

            let wx = &self.w_x[l];
            for i in 0..h {
                let hai = hat_a[i];
                let row = i * d;
                for j in 0..d {
                    d_w_x[l][row + j] += hai * x64[j];
                    d_x64[j] += (wx[row + j] as f64) * hai;
                }
            }

            if l > 0 {
                let a_mat = &cache.a_pos[l - 1];
                let z_prev = &cache.z[l - 1];
                let mut next_tilde_z = vec![0.0_f64; h];
                for i in 0..h {
                    let hai = hat_a[i];
                    let a_row = i * h;
                    for k in 0..h {
                        d_a_pos[l - 1][a_row + k] += hai * z_prev[k];
                        next_tilde_z[k] += a_mat[a_row + k] * hai;
                    }
                }
                tilde_z = next_tilde_z;
            }
        }

        // Chain d_A_l through A_l = softplus(W_z^(l-1)): dW_z = dA * sigmoid(W_z).
        let mut d_w_z = Vec::with_capacity(self.w_z.len());
        for (l_idx, wz) in self.w_z.iter().enumerate() {
            let mut dwz = Vec::with_capacity(h * h);
            for idx in 0..(h * h) {
                dwz.push((d_a_pos[l_idx][idx] * sigmoid_f64(wz[idx] as f64)) as f32);
            }
            d_w_z.push(dwz);
        }

        let grads = IcnnGrads {
            d_w_x: d_w_x
                .into_iter()
                .map(|vec64| vec64.into_iter().map(|u| u as f32).collect())
                .collect(),
            d_w_z,
            d_b: d_b
                .into_iter()
                .map(|vec64| vec64.into_iter().map(|u| u as f32).collect())
                .collect(),
            d_u_out,
            d_c: d_t.to_vec(),
        };
        let d_x = d_x64.into_iter().map(|u| u as f32).collect();
        (d_x, grads)
    }

    /// Accumulate exact transport-map parameter gradients across a flattened batch
    /// `x_batch` (`[batch, dim]`) and `d_t_batch` (`[batch, dim]`).
    pub fn backward_transport_map_batch(
        &self,
        x_batch: &[f32],
        d_t_batch: &[f32],
        batch: usize,
    ) -> (Vec<f32>, IcnnGrads) {
        let d = self.cfg.dim;
        assert_eq!(x_batch.len(), batch * d, "x_batch length mismatch");
        assert_eq!(d_t_batch.len(), batch * d, "d_t_batch length mismatch");

        let mut total_grads = IcnnGrads::zeros(&self.cfg);
        let mut d_x_batch = vec![0.0_f32; batch * d];
        for bi in 0..batch {
            let x_row = &x_batch[bi * d..(bi + 1) * d];
            let dt_row = &d_t_batch[bi * d..(bi + 1) * d];
            let (dx_i, g_i) = self.backward_transport_map(x_row, dt_row);
            d_x_batch[bi * d..(bi + 1) * d].copy_from_slice(&dx_i);
            total_grads.add_assign(&g_i);
        }
        (d_x_batch, total_grads)
    }

    /// Apply a single SGD update `θ <- θ - lr * grads`.
    pub fn apply_sgd(&mut self, grads: &IcnnGrads, lr: f32) {
        for (mat, g) in self.w_x.iter_mut().zip(grads.d_w_x.iter()) {
            for (w, &gw) in mat.iter_mut().zip(g.iter()) {
                *w -= lr * gw;
            }
        }
        for (mat, g) in self.w_z.iter_mut().zip(grads.d_w_z.iter()) {
            for (w, &gw) in mat.iter_mut().zip(g.iter()) {
                *w -= lr * gw;
            }
        }
        for (vec, g) in self.b.iter_mut().zip(grads.d_b.iter()) {
            for (w, &gw) in vec.iter_mut().zip(g.iter()) {
                *w -= lr * gw;
            }
        }
        for (w, &gw) in self.u_out.iter_mut().zip(grads.d_u_out.iter()) {
            *w -= lr * gw;
        }
        for (w, &gw) in self.c.iter_mut().zip(grads.d_c.iter()) {
            *w -= lr * gw;
        }
    }
}

/// Lightweight Adam optimizer state for [`IcnnPotential`].
#[derive(Debug, Clone)]
pub struct IcnnAdamState {
    m_w_x: Vec<Vec<f32>>,
    v_w_x: Vec<Vec<f32>>,
    m_w_z: Vec<Vec<f32>>,
    v_w_z: Vec<Vec<f32>>,
    m_b: Vec<Vec<f32>>,
    v_b: Vec<Vec<f32>>,
    m_u_out: Vec<f32>,
    v_u_out: Vec<f32>,
    m_c: Vec<f32>,
    v_c: Vec<f32>,
    step_count: u64,
    beta1: f32,
    beta2: f32,
    eps: f32,
}

impl IcnnAdamState {
    /// Allocate zero-initialized Adam moment buffers matching `icnn`.
    pub fn new(icnn: &IcnnPotential) -> Self {
        Self {
            m_w_x: icnn.w_x.iter().map(|v| vec![0.0; v.len()]).collect(),
            v_w_x: icnn.w_x.iter().map(|v| vec![0.0; v.len()]).collect(),
            m_w_z: icnn.w_z.iter().map(|v| vec![0.0; v.len()]).collect(),
            v_w_z: icnn.w_z.iter().map(|v| vec![0.0; v.len()]).collect(),
            m_b: icnn.b.iter().map(|v| vec![0.0; v.len()]).collect(),
            v_b: icnn.b.iter().map(|v| vec![0.0; v.len()]).collect(),
            m_u_out: vec![0.0; icnn.u_out.len()],
            v_u_out: vec![0.0; icnn.u_out.len()],
            m_c: vec![0.0; icnn.c.len()],
            v_c: vec![0.0; icnn.c.len()],
            step_count: 0,
            beta1: 0.9_f32,
            beta2: 0.999_f32,
            eps: 1e-8_f32,
        }
    }

    /// Perform one bias-corrected Adam step on `icnn`.
    pub fn step(&mut self, icnn: &mut IcnnPotential, grads: &IcnnGrads, lr: f32) {
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0_f32 - self.beta1.powi(t);
        let bc2 = 1.0_f32 - self.beta2.powi(t);
        let b1 = self.beta1;
        let b2 = self.beta2;
        let eps = self.eps;

        let update_slice = |params: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
            for i in 0..params.len() {
                m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        };

        for idx in 0..icnn.w_x.len() {
            update_slice(
                &mut icnn.w_x[idx],
                &grads.d_w_x[idx],
                &mut self.m_w_x[idx],
                &mut self.v_w_x[idx],
            );
        }
        for idx in 0..icnn.w_z.len() {
            update_slice(
                &mut icnn.w_z[idx],
                &grads.d_w_z[idx],
                &mut self.m_w_z[idx],
                &mut self.v_w_z[idx],
            );
        }
        for idx in 0..icnn.b.len() {
            update_slice(
                &mut icnn.b[idx],
                &grads.d_b[idx],
                &mut self.m_b[idx],
                &mut self.v_b[idx],
            );
        }
        update_slice(
            &mut icnn.u_out,
            &grads.d_u_out,
            &mut self.m_u_out,
            &mut self.v_u_out,
        );
        update_slice(&mut icnn.c, &grads.d_c, &mut self.m_c, &mut self.v_c);
    }
}

/// Train a 1-step bidirectional Brenier OT map `T_θ(x_0) ≈ x_1` directly on
/// paired source/target samples `(x0_batch, x1_batch)` (each `[batch, dim]`,
/// e.g. Sinkhorn-coupled noise-to-data pairs) using Adam.
///
/// Returns `(initial_mse, final_mse)` measured as `mean(||T_θ(x_0) - x_1||^2 / dim)`.
pub fn train_brenier_from_ot_pairs(
    icnn: &mut IcnnPotential,
    x0_batch: &[f32],
    x1_batch: &[f32],
    batch: usize,
    lr: f32,
    steps: usize,
) -> (f32, f32) {
    let d = icnn.cfg.dim;
    assert_eq!(x0_batch.len(), batch * d, "x0_batch length mismatch");
    assert_eq!(x1_batch.len(), batch * d, "x1_batch length mismatch");
    if batch == 0 {
        return (0.0, 0.0);
    }

    let n_elem = (batch * d) as f32;
    let eval_mse = |model: &IcnnPotential| -> f32 {
        let pred = model.transport_map_batch(x0_batch, batch);
        let sq: f32 = pred
            .iter()
            .zip(x1_batch.iter())
            .map(|(&p, &t)| (p - t) * (p - t))
            .sum();
        sq / n_elem
    };

    let initial_mse = eval_mse(icnn);
    let mut adam = IcnnAdamState::new(icnn);
    let grad_scale = 2.0_f32 / n_elem;
    let mut d_t_batch = vec![0.0_f32; batch * d];

    for _ in 0..steps {
        let pred = icnn.transport_map_batch(x0_batch, batch);
        for i in 0..pred.len() {
            d_t_batch[i] = grad_scale * (pred[i] - x1_batch[i]);
        }
        let (_dx, grads) = icnn.backward_transport_map_batch(x0_batch, &d_t_batch, batch);
        adam.step(icnn, &grads, lr);
    }

    let final_mse = eval_mse(icnn);
    (initial_mse, final_mse)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Compute all eigenvalues of a small symmetric `d x d` matrix via cyclic Jacobi rotations.
    fn symmetric_eigenvalues_jacobi(mat: &[f64], d: usize) -> Vec<f64> {
        let mut a = mat.to_vec();
        for _ in 0..80 {
            let mut max_off = 0.0_f64;
            for p in 0..d {
                for q in (p + 1)..d {
                    let apq = a[p * d + q];
                    if apq.abs() > max_off {
                        max_off = apq.abs();
                    }
                    if apq.abs() < 1e-14_f64 {
                        continue;
                    }
                    let app = a[p * d + p];
                    let aqq = a[q * d + q];
                    let tau = (aqq - app) / (2.0_f64 * apq);
                    let t = if tau >= 0.0_f64 {
                        1.0_f64 / (tau + (1.0_f64 + tau * tau).sqrt())
                    } else {
                        -1.0_f64 / (-tau + (1.0_f64 + tau * tau).sqrt())
                    };
                    let c = 1.0_f64 / (1.0_f64 + t * t).sqrt();
                    let s = t * c;

                    a[p * d + p] = app - t * apq;
                    a[q * d + q] = aqq + t * apq;
                    a[p * d + q] = 0.0_f64;
                    a[q * d + p] = 0.0_f64;

                    for r in 0..d {
                        if r == p || r == q {
                            continue;
                        }
                        let arp = a[r * d + p];
                        let arq = a[r * d + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * d + p] = nrp;
                        a[p * d + r] = nrp;
                        a[r * d + q] = nrq;
                        a[q * d + r] = nrq;
                    }
                }
            }
            if max_off < 1e-13_f64 {
                break;
            }
        }
        let mut eigs: Vec<f64> = (0..d).map(|i| a[i * d + i]).collect();
        eigs.sort_by(|u, v| u.partial_cmp(v).unwrap());
        eigs
    }

    #[test]
    fn test_icnn_strict_strong_convexity_across_100_random_pairs() {
        let cfg = IcnnConfig {
            dim: 6,
            hidden_dim: 16,
            num_layers: 3,
            strong_convexity: 0.35,
            softplus_beta: 2.0,
        };
        let icnn = IcnnPotential::new(cfg.clone(), 12345).unwrap();
        let alpha = cfg.strong_convexity as f64;
        let mut rng = SplitMix64::new(67890);

        for trial in 0..100 {
            let x: Vec<f64> = (0..cfg.dim).map(|_| (rng.next_normal() * 1.5) as f64).collect();
            let y: Vec<f64> = (0..cfg.dim).map(|_| (rng.next_normal() * 1.5) as f64).collect();
            let lam = 0.05_f64 + 0.9_f64 * rng.next_f64_open01();

            let mut mid = vec![0.0_f64; cfg.dim];
            let mut dist_sq = 0.0_f64;
            for j in 0..cfg.dim {
                mid[j] = lam * x[j] + (1.0_f64 - lam) * y[j];
                let diff = x[j] - y[j];
                dist_sq += diff * diff;
            }

            let psi_x = icnn.forward_and_grad_f64(&x).psi;
            let psi_y = icnn.forward_and_grad_f64(&y).psi;
            let psi_mid = icnn.forward_and_grad_f64(&mid).psi;
            let rhs = lam * psi_x
                + (1.0_f64 - lam) * psi_y
                - 0.5_f64 * alpha * lam * (1.0_f64 - lam) * dist_sq;

            assert!(
                psi_mid <= rhs + 1e-10_f64,
                "Strong convexity violated on trial {trial}: psi(mid)={psi_mid:.8} > rhs={rhs:.8}"
            );
        }
    }

    #[test]
    fn test_icnn_exact_hessian_symmetry_psd_curl_free_and_monge_ampere() {
        let cfg = IcnnConfig {
            dim: 5,
            hidden_dim: 12,
            num_layers: 3,
            strong_convexity: 0.25,
            softplus_beta: 1.5,
        };
        let icnn = IcnnPotential::new(cfg.clone(), 4242).unwrap();
        let mut rng = SplitMix64::new(31415);
        let x: Vec<f32> = rng.fill_normal_shifted(cfg.dim, 0.0, 1.0);

        let (t_map, hess_f32, log_det) = icnn.transport_map_hessian_and_log_det(&x);
        assert_eq!(t_map.len(), cfg.dim);
        assert_eq!(hess_f32.len(), cfg.dim * cfg.dim);

        // 1. Verify exact symmetry (curl-freedom: ∂_i T_j == ∂_j T_i).
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let (_psi, _grad64, hess64) = icnn.potential_grad_hessian_f64(&x64);
        for i in 0..cfg.dim {
            for j in 0..cfg.dim {
                assert!(
                    (hess_f32[i * cfg.dim + j] - hess_f32[j * cfg.dim + i]).abs() < 1e-7,
                    "Hessian asymmetry at ({i}, {j})"
                );
            }
        }

        // 2. Verify analytical Hessian matches central finite differences of T(x) = ∇ψ(x) to < 1e-4.
        let eps = 1e-5_f64;
        for j in 0..cfg.dim {
            let mut xp = x64.clone();
            let mut xm = x64.clone();
            xp[j] += eps;
            xm[j] -= eps;
            let tp = icnn.forward_and_grad_f64(&xp).grad_x;
            let tm = icnn.forward_and_grad_f64(&xm).grad_x;
            for i in 0..cfg.dim {
                let fd_ij = (tp[i] - tm[i]) / (2.0_f64 * eps);
                let ana_ij = hess_f32[i * cfg.dim + j] as f64;
                assert!(
                    (ana_ij - fd_ij).abs() < 1e-4,
                    "Hessian FD mismatch at ({i}, {j}): ana={ana_ij:.7}, fd={fd_ij:.7}"
                );
            }
        }

        // 3. Verify all eigenvalues >= strong_convexity and Monge–Ampère log-det exactness.
        let eigs = symmetric_eigenvalues_jacobi(&hess64, cfg.dim);
        for (idx, &lam) in eigs.iter().enumerate() {
            assert!(
                lam >= (cfg.strong_convexity as f64) - 1e-7,
                "Eigenvalue[{idx}] = {lam:.7} < strong_convexity {}",
                cfg.strong_convexity
            );
        }
        let expected_log_det: f64 = eigs.iter().map(|&lam| lam.ln()).sum();
        assert!(
            (log_det - expected_log_det).abs() < 1e-9,
            "Monge–Ampère log-det mismatch: cholesky={log_det:.9}, eig={expected_log_det:.9}"
        );
    }

    #[test]
    fn test_legendre_conjugate_newton_inverse_roundtrip_under_15_iters() {
        let cfg = IcnnConfig {
            dim: 6,
            hidden_dim: 16,
            num_layers: 3,
            strong_convexity: 0.2,
            softplus_beta: 2.0,
        };
        let icnn = IcnnPotential::new(cfg.clone(), 8888).unwrap();
        let mut rng = SplitMix64::new(9999);

        for trial in 0..10 {
            let x = rng.fill_normal_shifted(cfg.dim, 0.0, 1.5);
            let y = icnn.transport_map(&x);
            let (x_rec, res_norm, iters) = icnn.inverse_map(&y, 30, 1e-10);

            assert!(
                iters <= 15,
                "Trial {trial}: Newton inverse took {iters} iters (> 15)"
            );
            assert!(
                res_norm < 1e-6,
                "Trial {trial}: inverse residual {res_norm:.3e} too large"
            );

            let err_l2: f64 = x
                .iter()
                .zip(x_rec.iter())
                .map(|(&a, &b)| ((a as f64) - (b as f64)).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                err_l2 < 1e-5,
                "Trial {trial}: inverse_map(transport_map(x)) != x, L2 err = {err_l2:.3e}"
            );
        }
    }

    #[test]
    fn test_backward_transport_map_exact_central_fd_all_parameters() {
        let cfg = IcnnConfig {
            dim: 4,
            hidden_dim: 6,
            num_layers: 3,
            strong_convexity: 0.25,
            softplus_beta: 1.8,
        };
        let mut icnn = IcnnPotential::new(cfg.clone(), 2027).unwrap();
        let mut rng = SplitMix64::new(5050);
        let x = rng.fill_normal_shifted(cfg.dim, 0.0, 0.9);
        let target = rng.fill_normal_shifted(cfg.dim, 0.0, 0.9);

        let eval_loss = |model: &IcnnPotential, x_in: &[f32]| -> f64 {
            let x64: Vec<f64> = x_in.iter().map(|&v| v as f64).collect();
            let t = model.forward_and_grad_f64(&x64).grad_x;
            let mut loss = 0.0_f64;
            for j in 0..t.len() {
                let diff = t[j] - (target[j] as f64);
                loss += 0.5_f64 * diff * diff;
            }
            loss
        };

        let t_out = icnn.transport_map(&x);
        let d_t: Vec<f32> = t_out
            .iter()
            .zip(target.iter())
            .map(|(&p, &y)| p - y)
            .collect();
        let (d_x, grads) = icnn.backward_transport_map(&x, &d_t);

        let eps = 2e-3_f32;
        let check_err = |label: &str, idx: usize, ana: f32, fd: f64| {
            let err = ((ana as f64) - fd).abs();
            let scale = (ana as f64).abs().max(fd.abs()).max(1.0_f64);
            let rel = err / scale;
            assert!(
                rel < 5e-4,
                "{label}[{idx}] FD mismatch: ana={ana:.6}, fd={fd:.6}, rel={rel:.3e}"
            );
        };

        // 1. d_x
        let mut x_pert = x.clone();
        for i in 0..x.len() {
            let orig = x[i];
            x_pert[i] = orig + eps;
            let lp = eval_loss(&icnn, &x_pert);
            x_pert[i] = orig - eps;
            let lm = eval_loss(&icnn, &x_pert);
            x_pert[i] = orig;
            check_err("d_x", i, d_x[i], (lp - lm) / (2.0_f64 * (eps as f64)));
        }

        // 2. w_x (all layers)
        for l in 0..icnn.w_x.len() {
            for i in 0..icnn.w_x[l].len() {
                let orig = icnn.w_x[l][i];
                icnn.w_x[l][i] = orig + eps;
                let lp = eval_loss(&icnn, &x);
                icnn.w_x[l][i] = orig - eps;
                let lm = eval_loss(&icnn, &x);
                icnn.w_x[l][i] = orig;
                check_err(
                    &format!("d_w_x[{l}]"),
                    i,
                    grads.d_w_x[l][i],
                    (lp - lm) / (2.0_f64 * (eps as f64)),
                );
            }
        }

        // 3. w_z (all hidden-to-hidden positive layers)
        for l in 0..icnn.w_z.len() {
            for i in 0..icnn.w_z[l].len() {
                let orig = icnn.w_z[l][i];
                icnn.w_z[l][i] = orig + eps;
                let lp = eval_loss(&icnn, &x);
                icnn.w_z[l][i] = orig - eps;
                let lm = eval_loss(&icnn, &x);
                icnn.w_z[l][i] = orig;
                check_err(
                    &format!("d_w_z[{l}]"),
                    i,
                    grads.d_w_z[l][i],
                    (lp - lm) / (2.0_f64 * (eps as f64)),
                );
            }
        }

        // 4. b (all layers)
        for l in 0..icnn.b.len() {
            for i in 0..icnn.b[l].len() {
                let orig = icnn.b[l][i];
                icnn.b[l][i] = orig + eps;
                let lp = eval_loss(&icnn, &x);
                icnn.b[l][i] = orig - eps;
                let lm = eval_loss(&icnn, &x);
                icnn.b[l][i] = orig;
                check_err(
                    &format!("d_b[{l}]"),
                    i,
                    grads.d_b[l][i],
                    (lp - lm) / (2.0_f64 * (eps as f64)),
                );
            }
        }

        // 5. u_out
        for i in 0..icnn.u_out.len() {
            let orig = icnn.u_out[i];
            icnn.u_out[i] = orig + eps;
            let lp = eval_loss(&icnn, &x);
            icnn.u_out[i] = orig - eps;
            let lm = eval_loss(&icnn, &x);
            icnn.u_out[i] = orig;
            check_err(
                "d_u_out",
                i,
                grads.d_u_out[i],
                (lp - lm) / (2.0_f64 * (eps as f64)),
            );
        }

        // 6. c
        for i in 0..icnn.c.len() {
            let orig = icnn.c[i];
            icnn.c[i] = orig + eps;
            let lp = eval_loss(&icnn, &x);
            icnn.c[i] = orig - eps;
            let lm = eval_loss(&icnn, &x);
            icnn.c[i] = orig;
            check_err("d_c", i, grads.d_c[i], (lp - lm) / (2.0_f64 * (eps as f64)));
        }
    }

    #[test]
    fn test_brenier_learns_nonlinear_anisotropic_ot_map_and_inverts_exactly() {
        let d = 3usize;
        let batch = 32usize;
        let cfg = IcnnConfig {
            dim: d,
            hidden_dim: 24,
            num_layers: 2,
            strong_convexity: 0.15,
            softplus_beta: 2.0,
        };
        let mut icnn = IcnnPotential::new(cfg, 7331).unwrap();

        // Ground-truth nonlinear Brenier OT map T*(x) = A x + shift + 0.4 * tanh(x)
        // where A is strictly SPD (anisotropic scaling + rotation/shear), so T* = ∇ψ*
        // for a strictly convex potential ψ*(x) = 0.5 x^T A x + shift^T x + 0.4 Σ ln cosh(x_i).
        let a_mat = [
            [2.1_f32, 0.45_f32, -0.2_f32],
            [0.45_f32, 0.85_f32, 0.3_f32],
            [-0.2_f32, 0.3_f32, 1.55_f32],
        ];
        let shift = [0.6_f32, -0.4_f32, 0.25_f32];

        let mut rng = SplitMix64::new(10101);
        let x0 = rng.fill_normal_shifted(batch * d, 0.0, 1.0);
        let mut x1 = vec![0.0_f32; batch * d];
        for bi in 0..batch {
            let x_row = &x0[bi * d..(bi + 1) * d];
            let y_row = &mut x1[bi * d..(bi + 1) * d];
            for i in 0..d {
                let mut acc = shift[i] + 0.4_f32 * x_row[i].tanh();
                for j in 0..d {
                    acc += a_mat[i][j] * x_row[j];
                }
                y_row[i] = acc;
            }
        }

        let (init_mse, final_mse) =
            train_brenier_from_ot_pairs(&mut icnn, &x0, &x1, batch, 0.04_f32, 220);

        let drop_ratio = init_mse / final_mse.max(1e-12);
        assert!(
            drop_ratio > 10.0,
            "Expected > 10x MSE drop learning nonlinear OT map, got {drop_ratio:.2}x (init={init_mse:.5}, final={final_mse:.5})"
        );

        // Verify McCann displacement interpolation endpoints t=0 -> x0, t=1 -> T(x0),
        // and exact bidirectional Legendre conjugate inversion on trained weights!
        let sample_x0 = &x0[0..d];
        let mapped_y = icnn.transport_map(sample_x0);
        let mid_0 = icnn.displacement_interpolate(sample_x0, 0.0);
        let mid_1 = icnn.displacement_interpolate(sample_x0, 1.0);
        for j in 0..d {
            assert!((mid_0[j] - sample_x0[j]).abs() < 1e-6);
            assert!((mid_1[j] - mapped_y[j]).abs() < 1e-6);
        }

        let (x_inv, res, iters) = icnn.inverse_map(&mapped_y, 25, 1e-10);
        assert!(iters <= 15, "Trained ICNN inverse took {iters} iters");
        assert!(res < 1e-6, "Trained ICNN inverse residual = {res:.3e}");
        let inv_err: f64 = sample_x0
            .iter()
            .zip(x_inv.iter())
            .map(|(&a, &b)| ((a as f64) - (b as f64)).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            inv_err < 1e-5,
            "Trained bidirectional inversion error = {inv_err:.3e}"
        );
    }

    #[test]
    fn test_icnn_serde_roundtrip() {
        let cfg = IcnnConfig {
            dim: 3,
            hidden_dim: 8,
            num_layers: 2,
            strong_convexity: 0.25,
            softplus_beta: 2.0,
        };
        let icnn = IcnnPotential::new(cfg, 42).unwrap();
        let json = serde_json::to_string(&icnn).unwrap();
        let decoded: IcnnPotential = serde_json::from_str(&json).unwrap();
        assert_eq!(icnn.cfg, decoded.cfg);
        assert_eq!(icnn.w_x, decoded.w_x);
        assert_eq!(icnn.w_z, decoded.w_z);
        assert_eq!(icnn.b, decoded.b);
        assert_eq!(icnn.u_out, decoded.u_out);
        assert_eq!(icnn.c, decoded.c);
    }

    // ========================================================================
    // System AF Release A/B Benchmark (run via `--release -- --ignored --nocapture --test-threads=1`)
    // ========================================================================

    /// Unconstrained matched-parameter Flow Velocity MLP `v_φ(x_t, t): R^{d} x [0,1] -> R^d`
    /// using Fourier time features `[t, sin(πt), cos(πt), sin(2πt), cos(2πt)]` and smooth `SiLU`
    /// activations, with exact analytical backpropagation and Euler ODE forward/backward integration.
    struct FlowVelocityMlp {
        dim: usize,
        in_dim: usize,
        h: usize,
        w1: Vec<f32>, // [h, in_dim]
        b1: Vec<f32>, // [h]
        w2: Vec<f32>, // [h, h]
        b2: Vec<f32>, // [h]
        w3: Vec<f32>, // [dim, h]
        b3: Vec<f32>, // [dim]
    }

    struct FlowMlpGrads {
        d_w1: Vec<f32>,
        d_b1: Vec<f32>,
        d_w2: Vec<f32>,
        d_b2: Vec<f32>,
        d_w3: Vec<f32>,
        d_b3: Vec<f32>,
    }

    struct FlowMlpAdam {
        m_w1: Vec<f32>,
        v_w1: Vec<f32>,
        m_b1: Vec<f32>,
        v_b1: Vec<f32>,
        m_w2: Vec<f32>,
        v_w2: Vec<f32>,
        m_b2: Vec<f32>,
        v_b2: Vec<f32>,
        m_w3: Vec<f32>,
        v_w3: Vec<f32>,
        m_b3: Vec<f32>,
        v_b3: Vec<f32>,
        step_count: u64,
    }

    #[inline]
    fn silu_val_deriv_f64(u: f64) -> (f64, f64) {
        let s = sigmoid_f64(u);
        (u * s, s * (1.0_f64 + u * (1.0_f64 - s)))
    }

    impl FlowVelocityMlp {
        fn new(dim: usize, h: usize, seed: u64) -> Self {
            let in_dim = dim + 5;
            let mut rng = SplitMix64::new(seed);
            let s1 = (2.0_f32 / (in_dim as f32)).sqrt() * 0.7_f32;
            let s2 = (2.0_f32 / (h as f32)).sqrt() * 0.7_f32;
            let s3 = (1.0_f32 / (h as f32)).sqrt() * 0.5_f32;
            Self {
                dim,
                in_dim,
                h,
                w1: rng.fill_normal_shifted(h * in_dim, 0.0, s1),
                b1: vec![0.0_f32; h],
                w2: rng.fill_normal_shifted(h * h, 0.0, s2),
                b2: vec![0.0_f32; h],
                w3: rng.fill_normal_shifted(dim * h, 0.0, s3),
                b3: vec![0.0_f32; dim],
            }
        }

        fn param_count(&self) -> usize {
            self.w1.len()
                + self.b1.len()
                + self.w2.len()
                + self.b2.len()
                + self.w3.len()
                + self.b3.len()
        }

        #[inline]
        fn build_input(&self, x: &[f64], t: f64, buf: &mut [f64]) {
            let d = self.dim;
            buf[..d].copy_from_slice(x);
            let pi_t = std::f64::consts::PI * t;
            buf[d] = t;
            buf[d + 1] = pi_t.sin();
            buf[d + 2] = pi_t.cos();
            buf[d + 3] = (2.0_f64 * pi_t).sin();
            buf[d + 4] = (2.0_f64 * pi_t).cos();
        }

        fn forward_one_f64(&self, x: &[f64], t: f64) -> Vec<f64> {
            let d = self.dim;
            let id = self.in_dim;
            let h = self.h;
            let mut inp = vec![0.0_f64; id];
            self.build_input(x, t, &mut inp);

            let mut h1 = vec![0.0_f64; h];
            for i in 0..h {
                let mut acc = self.b1[i] as f64;
                let row = i * id;
                for j in 0..id {
                    acc += (self.w1[row + j] as f64) * inp[j];
                }
                h1[i] = silu_val_deriv_f64(acc).0;
            }
            let mut h2 = vec![0.0_f64; h];
            for i in 0..h {
                let mut acc = self.b2[i] as f64;
                let row = i * h;
                for j in 0..h {
                    acc += (self.w2[row + j] as f64) * h1[j];
                }
                h2[i] = silu_val_deriv_f64(acc).0;
            }
            let mut out = vec![0.0_f64; d];
            for i in 0..d {
                let mut acc = self.b3[i] as f64;
                let row = i * h;
                for j in 0..h {
                    acc += (self.w3[row + j] as f64) * h2[j];
                }
                out[i] = acc;
            }
            out
        }

        fn forward_and_backward_batch(
            &self,
            x_t: &[f32],
            t_vec: &[f32],
            v_target: &[f32],
            batch: usize,
        ) -> (f64, FlowMlpGrads) {
            let d = self.dim;
            let id = self.in_dim;
            let h = self.h;
            let mut d_w1 = vec![0.0_f64; h * id];
            let mut d_b1 = vec![0.0_f64; h];
            let mut d_w2 = vec![0.0_f64; h * h];
            let mut d_b2 = vec![0.0_f64; h];
            let mut d_w3 = vec![0.0_f64; d * h];
            let mut d_b3 = vec![0.0_f64; d];

            let mut inp = vec![0.0_f64; id];
            let mut h1 = vec![0.0_f64; h];
            let mut dh1_act = vec![0.0_f64; h];
            let mut h2 = vec![0.0_f64; h];
            let mut dh2_act = vec![0.0_f64; h];
            let mut dv = vec![0.0_f64; d];
            let mut g_h2 = vec![0.0_f64; h];
            let mut g_h1 = vec![0.0_f64; h];

            let n_elem = (batch * d) as f64;
            let grad_scale = 2.0_f64 / n_elem;
            let mut sq_sum = 0.0_f64;

            for bi in 0..batch {
                let x_row = &x_t[bi * d..(bi + 1) * d];
                let vt_row = &v_target[bi * d..(bi + 1) * d];
                let x64: Vec<f64> = x_row.iter().map(|&v| v as f64).collect();
                self.build_input(&x64, t_vec[bi] as f64, &mut inp);

                for i in 0..h {
                    let mut acc = self.b1[i] as f64;
                    let row = i * id;
                    for j in 0..id {
                        acc += (self.w1[row + j] as f64) * inp[j];
                    }
                    let (v, dv1) = silu_val_deriv_f64(acc);
                    h1[i] = v;
                    dh1_act[i] = dv1;
                }
                for i in 0..h {
                    let mut acc = self.b2[i] as f64;
                    let row = i * h;
                    for j in 0..h {
                        acc += (self.w2[row + j] as f64) * h1[j];
                    }
                    let (v, dv2) = silu_val_deriv_f64(acc);
                    h2[i] = v;
                    dh2_act[i] = dv2;
                }
                for i in 0..d {
                    let mut acc = self.b3[i] as f64;
                    let row = i * h;
                    for j in 0..h {
                        acc += (self.w3[row + j] as f64) * h2[j];
                    }
                    let diff = acc - (vt_row[i] as f64);
                    sq_sum += diff * diff;
                    dv[i] = grad_scale * diff;
                    d_b3[i] += dv[i];
                }

                g_h2.fill(0.0);
                for i in 0..d {
                    let g = dv[i];
                    let row = i * h;
                    for j in 0..h {
                        d_w3[row + j] += g * h2[j];
                        g_h2[j] += (self.w3[row + j] as f64) * g;
                    }
                }
                for i in 0..h {
                    g_h2[i] *= dh2_act[i];
                    d_b2[i] += g_h2[i];
                }

                g_h1.fill(0.0);
                for i in 0..h {
                    let g = g_h2[i];
                    let row = i * h;
                    for j in 0..h {
                        d_w2[row + j] += g * h1[j];
                        g_h1[j] += (self.w2[row + j] as f64) * g;
                    }
                }
                for i in 0..h {
                    g_h1[i] *= dh1_act[i];
                    d_b1[i] += g_h1[i];
                }

                for i in 0..h {
                    let g = g_h1[i];
                    let row = i * id;
                    for j in 0..id {
                        d_w1[row + j] += g * inp[j];
                    }
                }
            }

            (
                sq_sum / n_elem,
                FlowMlpGrads {
                    d_w1: d_w1.into_iter().map(|v| v as f32).collect(),
                    d_b1: d_b1.into_iter().map(|v| v as f32).collect(),
                    d_w2: d_w2.into_iter().map(|v| v as f32).collect(),
                    d_b2: d_b2.into_iter().map(|v| v as f32).collect(),
                    d_w3: d_w3.into_iter().map(|v| v as f32).collect(),
                    d_b3: d_b3.into_iter().map(|v| v as f32).collect(),
                },
            )
        }

        /// Euler integration from `t = 0 -> 1` in `nfe` steps starting at `x0`.
        fn sample_euler_f64(&self, x0: &[f64], nfe: usize) -> Vec<f64> {
            let dt = 1.0_f64 / (nfe as f64);
            let mut x = x0.to_vec();
            for step in 0..nfe {
                let t = (step as f64) * dt;
                let v = self.forward_one_f64(&x, t);
                for j in 0..self.dim {
                    x[j] += dt * v[j];
                }
            }
            x
        }

        /// Backward Euler ODE inversion from `t = 1 -> 0` in `nfe` steps starting at `x1`.
        fn invert_euler_f64(&self, x1: &[f64], nfe: usize) -> Vec<f64> {
            let dt = 1.0_f64 / (nfe as f64);
            let mut x = x1.to_vec();
            for step in 0..nfe {
                let t = 1.0_f64 - (step as f64) * dt;
                let v = self.forward_one_f64(&x, t);
                for j in 0..self.dim {
                    x[j] -= dt * v[j];
                }
            }
            x
        }

        fn sample_euler_batch(&self, x0_batch: &[f32], batch: usize, nfe: usize) -> Vec<f32> {
            let d = self.dim;
            let mut out = vec![0.0_f32; batch * d];
            let mut x64 = vec![0.0_f64; d];
            for bi in 0..batch {
                for j in 0..d {
                    x64[j] = x0_batch[bi * d + j] as f64;
                }
                let y64 = self.sample_euler_f64(&x64, nfe);
                for j in 0..d {
                    out[bi * d + j] = y64[j] as f32;
                }
            }
            out
        }
    }

    impl FlowMlpAdam {
        fn new(m: &FlowVelocityMlp) -> Self {
            Self {
                m_w1: vec![0.0; m.w1.len()],
                v_w1: vec![0.0; m.w1.len()],
                m_b1: vec![0.0; m.b1.len()],
                v_b1: vec![0.0; m.b1.len()],
                m_w2: vec![0.0; m.w2.len()],
                v_w2: vec![0.0; m.w2.len()],
                m_b2: vec![0.0; m.b2.len()],
                v_b2: vec![0.0; m.b2.len()],
                m_w3: vec![0.0; m.w3.len()],
                v_w3: vec![0.0; m.w3.len()],
                m_b3: vec![0.0; m.b3.len()],
                v_b3: vec![0.0; m.b3.len()],
                step_count: 0,
            }
        }

        fn step(&mut self, m: &mut FlowVelocityMlp, g: &FlowMlpGrads, lr: f32) {
            self.step_count += 1;
            let t = self.step_count as i32;
            let b1 = 0.9_f32;
            let b2 = 0.999_f32;
            let eps = 1e-8_f32;
            let bc1 = 1.0_f32 - b1.powi(t);
            let bc2 = 1.0_f32 - b2.powi(t);
            let upd = |p: &mut [f32], gr: &[f32], mv: &mut [f32], vv: &mut [f32]| {
                for i in 0..p.len() {
                    mv[i] = b1 * mv[i] + (1.0 - b1) * gr[i];
                    vv[i] = b2 * vv[i] + (1.0 - b2) * gr[i] * gr[i];
                    p[i] -= lr * (mv[i] / bc1) / ((vv[i] / bc2).sqrt() + eps);
                }
            };
            upd(&mut m.w1, &g.d_w1, &mut self.m_w1, &mut self.v_w1);
            upd(&mut m.b1, &g.d_b1, &mut self.m_b1, &mut self.v_b1);
            upd(&mut m.w2, &g.d_w2, &mut self.m_w2, &mut self.v_w2);
            upd(&mut m.b2, &g.d_b2, &mut self.m_b2, &mut self.v_b2);
            upd(&mut m.w3, &g.d_w3, &mut self.m_w3, &mut self.v_w3);
            upd(&mut m.b3, &g.d_b3, &mut self.m_b3, &mut self.v_b3);
        }
    }

    fn empirical_mean_and_cov_f64(data: &[f32], n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
        let mut mean = vec![0.0_f64; d];
        for i in 0..n {
            let row = &data[i * d..(i + 1) * d];
            for j in 0..d {
                mean[j] += row[j] as f64;
            }
        }
        for j in 0..d {
            mean[j] /= n as f64;
        }
        let mut cov = vec![0.0_f64; d * d];
        let inv_n = 1.0_f64 / ((n.saturating_sub(1)).max(1) as f64);
        for i in 0..n {
            let row = &data[i * d..(i + 1) * d];
            for r in 0..d {
                let dr = (row[r] as f64) - mean[r];
                for c in r..d {
                    let dc = (row[c] as f64) - mean[c];
                    cov[r * d + c] += dr * dc * inv_n;
                }
            }
        }
        for r in 0..d {
            for c in (r + 1)..d {
                cov[c * d + r] = cov[r * d + c];
            }
        }
        (mean, cov)
    }

    #[test]
    #[ignore]
    fn benchmark_brenier_icnn_1step_ot_vs_flow_ab() {
        use std::hint::black_box;
        use std::time::Instant;
        use crate::flow::backward::pair_noise_sinkhorn_ot;

        println!("\n================================================================================");
        println!("SYSTEM AF — BRENIER ICNN 1-STEP OT FLOW vs RECTIFIED FLOW MLP (--release A/B)");
        println!("================================================================================");

        const D: usize = 8;
        const N_BLOCKS: usize = 2;
        const BLOCK_SIZE: usize = 512;
        const N_TRAIN: usize = N_BLOCKS * BLOCK_SIZE; // 1024 Sinkhorn-coupled pairs (2x512)
        const N_TEST: usize = 256;
        const N_EVAL: usize = 1024;
        const SINKHORN_EPS: f64 = 0.03;
        const TRAIN_STEPS: usize = 1200;
        const MINI_BATCH: usize = 128;

        // 0. FD-verify FlowVelocityMlp analytical backward pass before benchmarking.
        {
            let mut mlp = FlowVelocityMlp::new(4, 10, 505);
            let mut r = SplitMix64::new(606);
            let xt = r.fill_normal_shifted(2 * 4, 0.0, 1.0);
            let vt = r.fill_normal_shifted(2 * 4, 0.0, 1.0);
            let tv = vec![0.35_f32, 0.72_f32];
            let (_loss, g) = mlp.forward_and_backward_batch(&xt, &tv, &vt, 2);
            let eps = 2e-3_f32;
            let eval_l = |mm: &FlowVelocityMlp| -> f64 {
                mm.forward_and_backward_batch(&xt, &tv, &vt, 2).0
            };
            for i in 0..mlp.w1.len() {
                let o = mlp.w1[i];
                mlp.w1[i] = o + eps;
                let lp = eval_l(&mlp);
                mlp.w1[i] = o - eps;
                let lm = eval_l(&mlp);
                mlp.w1[i] = o;
                let fd = (lp - lm) / (2.0 * eps as f64);
                assert!((g.d_w1[i] as f64 - fd).abs() < 2e-3, "FlowMLP d_w1[{i}] mismatch");
            }
            for i in 0..mlp.w2.len() {
                let o = mlp.w2[i];
                mlp.w2[i] = o + eps;
                let lp = eval_l(&mlp);
                mlp.w2[i] = o - eps;
                let lm = eval_l(&mlp);
                mlp.w2[i] = o;
                let fd = (lp - lm) / (2.0 * eps as f64);
                assert!((g.d_w2[i] as f64 - fd).abs() < 2e-3, "FlowMLP d_w2[{i}] mismatch");
            }
            for i in 0..mlp.w3.len() {
                let o = mlp.w3[i];
                mlp.w3[i] = o + eps;
                let lp = eval_l(&mlp);
                mlp.w3[i] = o - eps;
                let lm = eval_l(&mlp);
                mlp.w3[i] = o;
                let fd = (lp - lm) / (2.0 * eps as f64);
                assert!((g.d_w3[i] as f64 - fd).abs() < 2e-3, "FlowMLP d_w3[{i}] mismatch");
            }
        }

        // 1. Construct deterministic random orthogonal rotation Q ∈ O(8) and 4-mode curved crescent target.
        let mut q_rng = SplitMix64::new(2026_0909);
        let mut q_cols = vec![vec![0.0_f64; D]; D];
        for c in 0..D {
            for r in 0..D {
                q_cols[c][r] = q_rng.next_normal() as f64;
            }
            for prev in 0..c {
                let dot: f64 = (0..D).map(|r| q_cols[c][r] * q_cols[prev][r]).sum();
                for r in 0..D {
                    q_cols[c][r] -= dot * q_cols[prev][r];
                }
            }
            let norm = q_cols[c].iter().map(|v| v * v).sum::<f64>().sqrt();
            for r in 0..D {
                q_cols[c][r] /= norm;
            }
        }
        let mut q_mat = vec![0.0_f64; D * D];
        for r in 0..D {
            for c in 0..D {
                q_mat[r * D + c] = q_cols[c][r];
            }
        }

        let centers: [[f64; D]; 4] = [
            [1.6, 1.2, 0.5, -0.4, 0.3, -0.2, 0.4, -0.3],
            [-1.6, 1.2, -0.5, 0.4, -0.3, 0.2, -0.4, 0.3],
            [-1.4, -1.4, 0.4, 0.5, 0.2, 0.4, -0.3, -0.2],
            [1.4, -1.4, -0.4, -0.5, -0.2, -0.4, 0.3, 0.2],
        ];
        let signs: [f64; 4] = [1.0, -1.0, 1.0, -1.0];
        let scales: [f64; D] = [0.65, 0.35, 1.15, 0.45, 1.50, 0.55, 1.25, 0.70];
        let global_shift: [f64; D] = [0.35, -0.25, 0.20, -0.30, 0.40, -0.15, 0.25, -0.20];
        let sum_log_scales: f64 = scales.iter().map(|s| s.ln()).sum();

        let sample_target = |n: usize, seed: u64| -> Vec<f32> {
            let mut rng = SplitMix64::new(seed);
            let mut out = vec![0.0_f32; n * D];
            for s in 0..n {
                let k = s % 4;
                let u: [f64; D] = std::array::from_fn(|_| rng.next_normal() as f64);
                let sk = signs[k];
                let ck = &centers[k];
                let y = [
                    ck[0] + scales[0] * u[0],
                    ck[1] + scales[1] * u[1] + 0.38 * sk * (u[0] * u[0] - 1.0),
                    ck[2] + scales[2] * u[2] + 0.22 * sk * u[0].sin(),
                    ck[3] + scales[3] * u[3] + 0.28 * sk * (u[2] * u[2] - 1.0),
                    ck[4] + scales[4] * u[4] + 0.20 * u[0].tanh(),
                    ck[5] + scales[5] * u[5] + 0.18 * u[2].tanh(),
                    ck[6] + scales[6] * u[6],
                    ck[7] + scales[7] * u[7],
                ];
                let row = &mut out[s * D..(s + 1) * D];
                for r in 0..D {
                    let mut acc = global_shift[r];
                    for c in 0..D {
                        acc += q_mat[r * D + c] * y[c];
                    }
                    row[r] = acc as f32;
                }
            }
            out
        };

        // Exact log-density of our 4-mode curved crescent mixture (triangular diffeomorphism + orthogonal Q).
        let exact_target_log_density = |x: &[f32]| -> f64 {
            let mut y = [0.0_f64; D];
            for c in 0..D {
                let mut acc = 0.0_f64;
                for r in 0..D {
                    acc += q_mat[r * D + c] * ((x[r] as f64) - global_shift[r]);
                }
                y[c] = acc;
            }
            let log_norm = -0.5_f64 * (D as f64) * (2.0_f64 * std::f64::consts::PI).ln();
            let mut log_terms = [0.0_f64; 4];
            let mut max_lt = f64::NEG_INFINITY;
            for k in 0..4 {
                let ck = &centers[k];
                let sk = signs[k];
                let u0 = (y[0] - ck[0]) / scales[0];
                let u1 = (y[1] - ck[1] - 0.38 * sk * (u0 * u0 - 1.0)) / scales[1];
                let u2 = (y[2] - ck[2] - 0.22 * sk * u0.sin()) / scales[2];
                let u3 = (y[3] - ck[3] - 0.28 * sk * (u2 * u2 - 1.0)) / scales[3];
                let u4 = (y[4] - ck[4] - 0.20 * u0.tanh()) / scales[4];
                let u5 = (y[5] - ck[5] - 0.18 * u2.tanh()) / scales[5];
                let u6 = (y[6] - ck[6]) / scales[6];
                let u7 = (y[7] - ck[7]) / scales[7];
                let u_sq = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4 + u5 * u5 + u6 * u6 + u7 * u7;
                let lt = log_norm - 0.5_f64 * u_sq - sum_log_scales;
                log_terms[k] = lt;
                if lt > max_lt {
                    max_lt = lt;
                }
            }
            let sum_exp: f64 = log_terms.iter().map(|&lt| (lt - max_lt).exp()).sum();
            max_lt + sum_exp.ln() - (4.0_f64).ln()
        };

        // 2. Build Sinkhorn-OT coupled training set (`4 x 256 = 1024`), held-out OT test set (`256`),
        //    and large distribution evaluation set (`1024`).
        let mut x0_train_ot = Vec::with_capacity(N_TRAIN * D);
        let mut x0_train_indep = Vec::with_capacity(N_TRAIN * D);
        let mut x1_train = Vec::with_capacity(N_TRAIN * D);
        let t_sink = Instant::now();
        for blk in 0..N_BLOCKS {
            let mut nrng = SplitMix64::new(10_000 + blk as u64);
            let x0_raw = nrng.fill_normal_shifted(BLOCK_SIZE * D, 0.0, 1.0);
            let x1_blk = sample_target(BLOCK_SIZE, 20_000 + blk as u64);
            let x0_ot = pair_noise_sinkhorn_ot(&x1_blk, &x0_raw, BLOCK_SIZE, SINKHORN_EPS);
            x0_train_indep.extend_from_slice(&x0_raw);
            x0_train_ot.extend_from_slice(&x0_ot);
            x1_train.extend_from_slice(&x1_blk);
        }
        let sinkhorn_ms = t_sink.elapsed().as_secs_f64() * 1e3;

        let mut test_nrng = SplitMix64::new(30_000);
        let x0_test_raw = test_nrng.fill_normal_shifted(N_TEST * D, 0.0, 1.0);
        let x1_test = sample_target(N_TEST, 40_000);
        let x0_test_ot = pair_noise_sinkhorn_ot(&x1_test, &x0_test_raw, N_TEST, SINKHORN_EPS);

        let mut eval_nrng = SplitMix64::new(50_000);
        let x0_eval = eval_nrng.fill_normal_shifted(N_EVAL * D, 0.0, 1.0);
        let x1_eval = sample_target(N_EVAL, 60_000);

        // 3. Instantiate matched-parameter models (~2,780 vs 2,738 params, within 1.5%).
        let icnn_cfg = IcnnConfig {
            dim: D,
            hidden_dim: 44,
            num_layers: 2,
            strong_convexity: 0.10_f32,
            softplus_beta: 2.0_f32,
        };
        let mut icnn = IcnnPotential::new(icnn_cfg.clone(), 7331).unwrap();
        let icnn_params: usize = icnn.w_x.iter().map(|v| v.len()).sum::<usize>()
            + icnn.w_z.iter().map(|v| v.len()).sum::<usize>()
            + icnn.b.iter().map(|v| v.len()).sum::<usize>()
            + icnn.u_out.len()
            + icnn.c.len();

        let mut mlp_rf_std = FlowVelocityMlp::new(D, 42, 7332);
        let mut mlp_rf_ot = FlowVelocityMlp::new(D, 42, 7332);
        let mlp_params = mlp_rf_std.param_count();

        let cosine_lr = |step: usize, total: usize, lr_max: f32, lr_min: f32| -> f32 {
            let frac = (step as f32) / (total.max(1) as f32);
            lr_min + 0.5_f32 * (lr_max - lr_min) * (1.0_f32 + (std::f32::consts::PI * frac).cos())
        };

        // 4a. Train Brenier ICNN on Sinkhorn OT pairs (`MINI_BATCH = 128`, `TRAIN_STEPS = 1200`).
        let mut icnn_opt = IcnnAdamState::new(&icnn);
        let mut bx0 = vec![0.0_f32; MINI_BATCH * D];
        let mut bx1 = vec![0.0_f32; MINI_BATCH * D];
        let mut dt_buf = vec![0.0_f32; MINI_BATCH * D];
        let mut tr_rng = SplitMix64::new(88_001);
        let grad_scale_mb = 2.0_f32 / ((MINI_BATCH * D) as f32);

        let icnn_init_mse = {
            let p = icnn.transport_map_batch(&x0_train_ot, N_TRAIN);
            p.iter()
                .zip(x1_train.iter())
                .map(|(&a, &b)| ((a as f64) - (b as f64)).powi(2))
                .sum::<f64>()
                / ((N_TRAIN * D) as f64)
        };
        let t_tr_icnn = Instant::now();
        for step in 0..TRAIN_STEPS {
            for bi in 0..MINI_BATCH {
                let idx = (tr_rng.next_u64() as usize) % N_TRAIN;
                bx0[bi * D..(bi + 1) * D].copy_from_slice(&x0_train_ot[idx * D..(idx + 1) * D]);
                bx1[bi * D..(bi + 1) * D].copy_from_slice(&x1_train[idx * D..(idx + 1) * D]);
            }
            let pred = icnn.transport_map_batch(&bx0, MINI_BATCH);
            for i in 0..pred.len() {
                dt_buf[i] = grad_scale_mb * (pred[i] - bx1[i]);
            }
            let (_dx, grads) = icnn.backward_transport_map_batch(&bx0, &dt_buf, MINI_BATCH);
            let lr = cosine_lr(step, TRAIN_STEPS, 0.035_f32, 0.002_f32);
            icnn_opt.step(&mut icnn, &grads, lr);
        }
        let icnn_train_ms = t_tr_icnn.elapsed().as_secs_f64() * 1e3;
        let icnn_final_mse = {
            let p = icnn.transport_map_batch(&x0_train_ot, N_TRAIN);
            p.iter()
                .zip(x1_train.iter())
                .map(|(&a, &b)| ((a as f64) - (b as f64)).powi(2))
                .sum::<f64>()
                / ((N_TRAIN * D) as f64)
        };

        // 4b. Train Standard Rectified Flow MLP (independent noise-target pairs, `x_t = (1-t)x_0 + t x_1`).
        let mut opt_rf_std = FlowMlpAdam::new(&mlp_rf_std);
        let mut bxt = vec![0.0_f32; MINI_BATCH * D];
        let mut bvt = vec![0.0_f32; MINI_BATCH * D];
        let mut bt = vec![0.0_f32; MINI_BATCH];
        let mut tr_rng_std = SplitMix64::new(88_002);

        let t_tr_std = Instant::now();
        for step in 0..TRAIN_STEPS {
            for bi in 0..MINI_BATCH {
                let idx1 = (tr_rng_std.next_u64() as usize) % N_TRAIN;
                let t = (0.001_f64 + 0.998_f64 * tr_rng_std.next_f64_open01()) as f32;
                bt[bi] = t;
                let omt = 1.0_f32 - t;
                for j in 0..D {
                    let x0_val = tr_rng_std.next_normal();
                    let x1_val = x1_train[idx1 * D + j];
                    bxt[bi * D + j] = omt * x0_val + t * x1_val;
                    bvt[bi * D + j] = x1_val - x0_val;
                }
            }
            let (_loss, grads) = mlp_rf_std.forward_and_backward_batch(&bxt, &bt, &bvt, MINI_BATCH);
            let lr = cosine_lr(step, TRAIN_STEPS, 0.015_f32, 0.0015_f32);
            opt_rf_std.step(&mut mlp_rf_std, &grads, lr);
        }
        let rf_std_train_ms = t_tr_std.elapsed().as_secs_f64() * 1e3;

        // 4c. Train OT-Coupled Rectified Flow MLP (same Sinkhorn-OT pairs as Brenier ICNN!).
        let mut opt_rf_ot = FlowMlpAdam::new(&mlp_rf_ot);
        let mut tr_rng_ot = SplitMix64::new(88_003);

        let t_tr_ot = Instant::now();
        for step in 0..TRAIN_STEPS {
            for bi in 0..MINI_BATCH {
                let idx = (tr_rng_ot.next_u64() as usize) % N_TRAIN;
                let t = (0.001_f64 + 0.998_f64 * tr_rng_ot.next_f64_open01()) as f32;
                bt[bi] = t;
                let omt = 1.0_f32 - t;
                for j in 0..D {
                    let x0_val = x0_train_ot[idx * D + j];
                    let x1_val = x1_train[idx * D + j];
                    bxt[bi * D + j] = omt * x0_val + t * x1_val;
                    bvt[bi * D + j] = x1_val - x0_val;
                }
            }
            let (_loss, grads) = mlp_rf_ot.forward_and_backward_batch(&bxt, &bt, &bvt, MINI_BATCH);
            let lr = cosine_lr(step, TRAIN_STEPS, 0.015_f32, 0.0015_f32);
            opt_rf_ot.step(&mut mlp_rf_ot, &grads, lr);
        }
        let rf_ot_train_ms = t_tr_ot.elapsed().as_secs_f64() * 1e3;

        // 5. Evaluation Helpers: Held-out OT Pair L2 Error, Empirical W2, Mean/Cov Matching, Latency.
        let (mean_true, cov_true) = empirical_mean_and_cov_f64(&x1_eval, N_EVAL, D);
        let (_mean_src, cov_src) = empirical_mean_and_cov_f64(&x0_eval, N_EVAL, D);
        let cov_true_frob = cov_true.iter().map(|v| v * v).sum::<f64>().sqrt();

        let eval_transport_metrics = |gen_test_ot: &[f32], gen_eval: &[f32]| -> (f64, f64, f64, f64) {
            // 1. Held-out Sinkhorn-OT paired L2 error: mean ||T(x0_test_ot) - x1_test||_2
            let mut l2_sum = 0.0_f64;
            for i in 0..N_TEST {
                let mut sq = 0.0_f64;
                for j in 0..D {
                    let diff = (gen_test_ot[i * D + j] as f64) - (x1_test[i * D + j] as f64);
                    sq += diff * diff;
                }
                l2_sum += sq.sqrt();
            }
            let pair_l2 = l2_sum / (N_TEST as f64);

            // 2. Empirical W2 between generated distribution and held-out x1_test via Sinkhorn-Hungarian
            let gen_matched = pair_noise_sinkhorn_ot(&x1_test, gen_test_ot, N_TEST, 0.05);
            let mut w2_sq = 0.0_f64;
            for i in 0..N_TEST {
                for j in 0..D {
                    let diff = (gen_matched[i * D + j] as f64) - (x1_test[i * D + j] as f64);
                    w2_sq += diff * diff;
                }
            }
            let emp_w2 = (w2_sq / (N_TEST as f64)).sqrt();

            // 3. Mean L2 error & relative Covariance Frobenius error on N_EVAL = 1024
            let (mean_gen, cov_gen) = empirical_mean_and_cov_f64(gen_eval, N_EVAL, D);
            let mean_err: f64 = mean_gen
                .iter()
                .zip(mean_true.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let cov_diff_frob: f64 = cov_gen
                .iter()
                .zip(cov_true.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let rel_cov_err = cov_diff_frob / cov_true_frob;
            (pair_l2, emp_w2, mean_err, rel_cov_err)
        };

        // Measure inference latency on N_TEST = 256 (averaged over 20 reps after warm-up).
        let lat_reps = 20usize;
        let _ = black_box(icnn.transport_map_batch(&x0_test_ot, N_TEST));
        let t0 = Instant::now();
        let mut sink = 0.0_f32;
        for _ in 0..lat_reps {
            let y = icnn.transport_map_batch(&x0_test_ot, N_TEST);
            sink += y[0];
        }
        let brenier_us = t0.elapsed().as_secs_f64() * 1e6 / ((lat_reps * N_TEST) as f64);

        let measure_mlp_us = |mlp: &FlowVelocityMlp, nfe: usize| -> f64 {
            let _ = black_box(mlp.sample_euler_batch(&x0_test_ot, N_TEST, nfe));
            let ts = Instant::now();
            let mut acc = 0.0_f32;
            for _ in 0..lat_reps {
                let y = mlp.sample_euler_batch(&x0_test_ot, N_TEST, nfe);
                acc += y[0];
            }
            black_box(acc);
            ts.elapsed().as_secs_f64() * 1e6 / ((lat_reps * N_TEST) as f64)
        };

        let gen_brenier_test = icnn.transport_map_batch(&x0_test_ot, N_TEST);
        let gen_brenier_eval = icnn.transport_map_batch(&x0_eval, N_EVAL);
        let (br_l2, br_w2, br_mean, br_cov) =
            eval_transport_metrics(&gen_brenier_test, &gen_brenier_eval);

        println!(
            "\nSetup: d={D}, Gaussian N(0,I) -> Rotated Anisotropic 4-Mode Crescent Mixture"
        );
        println!(
            "Coupling: pair_noise_sinkhorn_ot (eps={SINKHORN_EPS}, {N_BLOCKS}x{BLOCK_SIZE}={N_TRAIN} train pairs in {sinkhorn_ms:.1} ms, N_test={N_TEST}, N_eval={N_EVAL})"
        );
        println!(
            "Training ({TRAIN_STEPS} Adam steps, mb={MINI_BATCH}): Brenier ICNN={icnn_train_ms:.1}ms (train MSE {icnn_init_mse:.4}->{icnn_final_mse:.4}), RF-Std={rf_std_train_ms:.1}ms, RF-OT={rf_ot_train_ms:.1}ms"
        );

        println!("\n--- PART 2A: Transport Accuracy, Distribution Matching & Inference Latency ---");
        println!(
            "{:<26} {:>6} {:>4} | {:>10} {:>8} {:>9} {:>10} | {:>10}",
            "Model", "Params", "NFE", "OT Pair L2", "Emp W2", "Mean Err", "Rel CovErr", "Inf us/s"
        );
        println!("{}", "-".repeat(98));
        println!(
            "{:<26} {:>6} {:>4} | {:>10.4} {:>8.4} {:>9.4} {:>10.4} | {:>10.2}",
            "Brenier ICNN (OT)", icnn_params, 1, br_l2, br_w2, br_mean, br_cov, brenier_us
        );

        for &(label, mlp) in &[
            ("Flow MLP (Std RF)", &mlp_rf_std),
            ("Flow MLP (Sinkhorn OT)", &mlp_rf_ot),
        ] {
            for &nfe in &[1usize, 4, 16] {
                let g_test = mlp.sample_euler_batch(&x0_test_ot, N_TEST, nfe);
                let g_eval = mlp.sample_euler_batch(&x0_eval, N_EVAL, nfe);
                let (l2, w2, me, ce) = eval_transport_metrics(&g_test, &g_eval);
                let us = measure_mlp_us(mlp, nfe);
                println!(
                    "{:<26} {:>6} {:>4} | {:>10.4} {:>8.4} {:>9.4} {:>10.4} | {:>10.2}",
                    label, mlp_params, nfe, l2, w2, me, ce, us
                );
            }
        }

        // 6. Trajectory Straightness / Curvature, Curl-Freedom & PSD Monotonicity Check.
        const CURV_STEPS: usize = 16;
        const GEOM_N: usize = 64;

        // 6a. Brenier ICNN geometry (exact McCann interpolation + exact analytical & FD Hessian).
        let mut br_curv_sum = 0.0_f64;
        let mut br_excess_sum = 0.0_f64;
        let mut br_ana_curl_max = 0.0_f64;
        let mut br_fd_curl_max = 0.0_f64;
        let mut br_min_eig = f64::INFINITY;

        for s in 0..GEOM_N {
            let x0_f32 = &x0_test_ot[s * D..(s + 1) * D];
            let x0_64: Vec<f64> = x0_f32.iter().map(|&v| v as f64).collect();
            let mut pts = Vec::with_capacity(CURV_STEPS + 1);
            for k in 0..=CURV_STEPS {
                let t = (k as f32) / (CURV_STEPS as f32);
                pts.push(icnn.displacement_interpolate(x0_f32, t));
            }
            let chord: Vec<f64> = (0..D)
                .map(|j| (pts[CURV_STEPS][j] as f64) - (pts[0][j] as f64))
                .collect();
            let chord_len = chord.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            let mut vel_dev = 0.0_f64;
            let mut path_len = 0.0_f64;
            for k in 0..CURV_STEPS {
                let mut step_sq = 0.0_f64;
                let mut dev_sq = 0.0_f64;
                for j in 0..D {
                    let dx = (pts[k + 1][j] as f64) - (pts[k][j] as f64);
                    let vk = dx * (CURV_STEPS as f64);
                    step_sq += dx * dx;
                    dev_sq += (vk - chord[j]).powi(2);
                }
                path_len += step_sq.sqrt();
                vel_dev += dev_sq.sqrt();
            }
            br_curv_sum += vel_dev / (CURV_STEPS as f64);
            br_excess_sum += (path_len / chord_len) - 1.0_f64;

            let (_psi, _g, hess) = icnn.potential_grad_hessian_f64(&x0_64);
            let mut ana_skew_sq = 0.0_f64;
            for r in 0..D {
                for c in 0..D {
                    let diff = hess[r * D + c] - hess[c * D + r];
                    ana_skew_sq += diff * diff;
                }
            }
            br_ana_curl_max = br_ana_curl_max.max(ana_skew_sq.sqrt());

            // Also FD-verify Jacobian of T_θ(x) = ∇ψ_θ(x) for empirical curl-freedom check.
            let eps_fd = 1e-5_f64;
            let mut jac_fd = vec![0.0_f64; D * D];
            for j in 0..D {
                let mut xp = x0_64.clone();
                let mut xm = x0_64.clone();
                xp[j] += eps_fd;
                xm[j] -= eps_fd;
                let tp = icnn.forward_and_grad_f64(&xp).grad_x;
                let tm = icnn.forward_and_grad_f64(&xm).grad_x;
                for i in 0..D {
                    jac_fd[i * D + j] = (tp[i] - tm[i]) / (2.0_f64 * eps_fd);
                }
            }
            let mut fd_skew_sq = 0.0_f64;
            for r in 0..D {
                for c in 0..D {
                    let diff = jac_fd[r * D + c] - jac_fd[c * D + r];
                    fd_skew_sq += diff * diff;
                }
            }
            br_fd_curl_max = br_fd_curl_max.max(fd_skew_sq.sqrt());

            let eigs = symmetric_eigenvalues_jacobi(&hess, D);
            if eigs[0] < br_min_eig {
                br_min_eig = eigs[0];
            }
        }
        assert!(br_ana_curl_max < 1e-12);
        assert!(br_fd_curl_max < 1e-6);
        assert!(br_min_eig >= (icnn_cfg.strong_convexity as f64) - 1e-6);

        // 6b. Unconstrained Flow MLP geometry (16-step Euler trajectory curvature + end-to-end map Jacobian curl/eigs).
        let measure_mlp_geometry = |mlp: &FlowVelocityMlp| -> (f64, f64, f64, f64, f64) {
            let mut curv_sum = 0.0_f64;
            let mut excess_sum = 0.0_f64;
            let mut curl_sum = 0.0_f64;
            let mut rel_curl_sum = 0.0_f64;
            let mut min_sym_eig = f64::INFINITY;
            let dt = 1.0_f64 / (CURV_STEPS as f64);
            let eps_fd = 1e-4_f64;

            for s in 0..GEOM_N {
                let x0: Vec<f64> = x0_test_ot[s * D..(s + 1) * D]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let mut pts = Vec::with_capacity(CURV_STEPS + 1);
                let mut curr = x0.clone();
                pts.push(curr.clone());
                for k in 0..CURV_STEPS {
                    let t = (k as f64) * dt;
                    let v = mlp.forward_one_f64(&curr, t);
                    for j in 0..D {
                        curr[j] += dt * v[j];
                    }
                    pts.push(curr.clone());
                }
                let chord: Vec<f64> = (0..D).map(|j| pts[CURV_STEPS][j] - pts[0][j]).collect();
                let chord_len = chord.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                let mut vel_dev = 0.0_f64;
                let mut path_len = 0.0_f64;
                for k in 0..CURV_STEPS {
                    let mut step_sq = 0.0_f64;
                    let mut dev_sq = 0.0_f64;
                    for j in 0..D {
                        let dx = pts[k + 1][j] - pts[k][j];
                        let vk = dx * (CURV_STEPS as f64);
                        step_sq += dx * dx;
                        dev_sq += (vk - chord[j]).powi(2);
                    }
                    path_len += step_sq.sqrt();
                    vel_dev += dev_sq.sqrt();
                }
                curv_sum += vel_dev / (CURV_STEPS as f64);
                excess_sum += (path_len / chord_len) - 1.0_f64;

                // Jacobian of end-to-end 16-NFE transport map Φ_1(x0) via central finite differences.
                let mut jac = vec![0.0_f64; D * D];
                for j in 0..D {
                    let mut xp = x0.clone();
                    let mut xm = x0.clone();
                    xp[j] += eps_fd;
                    xm[j] -= eps_fd;
                    let fp = mlp.sample_euler_f64(&xp, CURV_STEPS);
                    let fm = mlp.sample_euler_f64(&xm, CURV_STEPS);
                    for i in 0..D {
                        jac[i * D + j] = (fp[i] - fm[i]) / (2.0_f64 * eps_fd);
                    }
                }
                let mut skew_sq = 0.0_f64;
                let mut jac_sq = 0.0_f64;
                let mut sym = vec![0.0_f64; D * D];
                for r in 0..D {
                    for c in 0..D {
                        let jrc = jac[r * D + c];
                        let jcr = jac[c * D + r];
                        jac_sq += jrc * jrc;
                        skew_sq += (jrc - jcr).powi(2);
                        sym[r * D + c] = 0.5_f64 * (jrc + jcr);
                    }
                }
                let curl_norm = skew_sq.sqrt();
                curl_sum += curl_norm;
                rel_curl_sum += curl_norm / jac_sq.sqrt().max(1e-12);
                let eigs = symmetric_eigenvalues_jacobi(&sym, D);
                if eigs[0] < min_sym_eig {
                    min_sym_eig = eigs[0];
                }
            }
            (
                curv_sum / (GEOM_N as f64),
                excess_sum / (GEOM_N as f64),
                curl_sum / (GEOM_N as f64),
                rel_curl_sum / (GEOM_N as f64),
                min_sym_eig,
            )
        };

        let (std_curv, std_exc, std_curl, std_rcurl, std_meig) = measure_mlp_geometry(&mlp_rf_std);
        let (ot_curv, ot_exc, ot_curl, ot_rcurl, ot_meig) = measure_mlp_geometry(&mlp_rf_ot);

        println!("\n--- PART 2B: Trajectory Straightness, Curl-Freedom & PSD Monotonicity (N={GEOM_N}) ---");
        println!(
            "{:<26} | {:>10} {:>11} | {:>13} {:>10} | {:>12}",
            "Model",
            "Traj Curv",
            "Path Excess",
            "||J - J^T||_F",
            "Rel Curl",
            "min eig(J_s)"
        );
        println!("{}", "-".repeat(96));
        println!(
            "{:<26} | {:>10.6} {:>11.6} | {:>13.2e} {:>10.2e} | {:>12.4}",
            "Brenier ICNN (McCann)",
            br_curv_sum / (GEOM_N as f64),
            br_excess_sum / (GEOM_N as f64),
            br_fd_curl_max,
            0.0_f64,
            br_min_eig
        );
        println!(
            "{:<26} | {:>10.6} {:>11.6} | {:>13.4} {:>10.4} | {:>12.4}",
            "Flow MLP (Std RF, 16-NFE)", std_curv, std_exc, std_curl, std_rcurl, std_meig
        );
        println!(
            "{:<26} | {:>10.6} {:>11.6} | {:>13.4} {:>10.4} | {:>12.4}",
            "Flow MLP (OT RF, 16-NFE)", ot_curv, ot_exc, ot_curl, ot_rcurl, ot_meig
        );
        println!(
            "Brenier exact analytical Hessian asymmetry: {:.2e} | FD Hessian asymmetry: {:.2e} | strong_convexity alpha={:.2}",
            br_ana_curl_max, br_fd_curl_max, icnn_cfg.strong_convexity
        );

        // 7. Exact Legendre Conjugate Inverse Roundtrip vs 16-NFE Backward Euler ODE Inversion.
        // Use tol = 1e-7 (matching f32 transport_map precision, cleanly above f64 Armijo rounding floor).
        const INV_TOL: f64 = 1e-7;
        const INV_MAX_ITERS: usize = 30;
        let mut inv_err_sum = 0.0_f64;
        let mut inv_err_max = 0.0_f64;
        let mut inv_iters_sum = 0usize;
        let mut inv_iters_max = 0usize;
        let mut inv_res_max = 0.0_f64;

        // Warm-up + measure accuracy across all N_TEST = 256 samples.
        for s in 0..N_TEST {
            let x0 = &x0_test_ot[s * D..(s + 1) * D];
            let y = &gen_brenier_test[s * D..(s + 1) * D];
            let (x_rec, res, iters) = icnn.inverse_map(y, INV_MAX_ITERS, INV_TOL);
            let err: f64 = x0
                .iter()
                .zip(x_rec.iter())
                .map(|(&a, &b)| ((a as f64) - (b as f64)).powi(2))
                .sum::<f64>()
                .sqrt();
            inv_err_sum += err;
            inv_err_max = inv_err_max.max(err);
            inv_iters_sum += iters;
            inv_iters_max = inv_iters_max.max(iters);
            inv_res_max = inv_res_max.max(res);
        }

        let inv_reps = 10usize;
        let t_inv = Instant::now();
        let mut inv_sink = 0.0_f32;
        for _ in 0..inv_reps {
            for s in 0..N_TEST {
                let y = &gen_brenier_test[s * D..(s + 1) * D];
                let (xr, _, _) = icnn.inverse_map(y, INV_MAX_ITERS, INV_TOL);
                inv_sink += xr[0];
            }
        }
        black_box(inv_sink);
        let brenier_inv_us = t_inv.elapsed().as_secs_f64() * 1e6 / ((inv_reps * N_TEST) as f64);

        // Compare against 16-step backward Euler ODE inversion of both 16-NFE Flow MLPs.
        let measure_mlp_ode_inverse = |mlp: &FlowVelocityMlp| -> (f64, f64, f64) {
            let y_fwd = mlp.sample_euler_batch(&x0_test_ot, N_TEST, 16);
            let mut err_sum = 0.0_f64;
            let mut err_max = 0.0_f64;
            let t_s = Instant::now();
            for s in 0..N_TEST {
                let x0 = &x0_test_ot[s * D..(s + 1) * D];
                let y64: Vec<f64> = y_fwd[s * D..(s + 1) * D].iter().map(|&v| v as f64).collect();
                let x_rec = mlp.invert_euler_f64(&y64, 16);
                let err: f64 = x0
                    .iter()
                    .zip(x_rec.iter())
                    .map(|(&a, &b)| ((a as f64) - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                err_sum += err;
                err_max = err_max.max(err);
            }
            let us = t_s.elapsed().as_secs_f64() * 1e6 / (N_TEST as f64);
            (err_sum / (N_TEST as f64), err_max, us)
        };
        let (std_inv_mean, std_inv_max, std_inv_us) = measure_mlp_ode_inverse(&mlp_rf_std);
        let (ot_inv_mean, ot_inv_max, ot_inv_us) = measure_mlp_ode_inverse(&mlp_rf_ot);

        println!("\n--- PART 2C: Bidirectional Inversion Roundtrip ||T^-1(T(x0)) - x0||_2 (N={N_TEST}) ---");
        println!(
            "{:<30} | {:>12} {:>12} | {:>12} | {:>10}",
            "Method", "Mean L2 Err", "Max L2 Err", "Steps/Iters", "Inv us/s"
        );
        println!("{}", "-".repeat(88));
        println!(
            "{:<30} | {:>12.2e} {:>12.2e} | {:>5.2} (max {}) | {:>10.2}",
            "Brenier Legendre Newton",
            inv_err_sum / (N_TEST as f64),
            inv_err_max,
            (inv_iters_sum as f64) / (N_TEST as f64),
            inv_iters_max,
            brenier_inv_us
        );
        println!(
            "{:<30} | {:>12.4} {:>12.4} | {:>12} | {:>10.2}",
            "Flow MLP (Std RF, 16-NFE ODE)", std_inv_mean, std_inv_max, "16 Euler", std_inv_us
        );
        println!(
            "{:<30} | {:>12.4} {:>12.4} | {:>12} | {:>10.2}",
            "Flow MLP (OT RF, 16-NFE ODE)", ot_inv_mean, ot_inv_max, "16 Euler", ot_inv_us
        );
        println!(
            "Brenier inverse max gradient residual: {:.2e} (1-NFE Flow MLP has no closed-form exact inverse)",
            inv_res_max
        );
        assert!(inv_err_max < 1e-4, "Brenier inverse roundtrip too large: {inv_err_max:.3e}");

        // 8. Monge–Ampère Exact Log-Det Density Check (N_EVAL = 1024).
        let mut ma_log_det_sum = 0.0_f64;
        let mut ma_log_det_sq = 0.0_f64;
        for s in 0..N_EVAL {
            let x0 = &x0_eval[s * D..(s + 1) * D];
            let ld = icnn.monge_ampere_log_det(x0);
            ma_log_det_sum += ld;
            ma_log_det_sq += ld * ld;
        }
        let mean_ma_log_det = ma_log_det_sum / (N_EVAL as f64);
        let std_ma_log_det = (ma_log_det_sq / (N_EVAL as f64) - mean_ma_log_det * mean_ma_log_det)
            .max(0.0)
            .sqrt();

        // Exact Monte Carlo differential entropy difference h(p_target) - h(N(0, I_8)).
        let h_gauss = 0.5_f64 * (D as f64) * (1.0_f64 + (2.0_f64 * std::f64::consts::PI).ln());
        let mut neg_log_p_sum = 0.0_f64;
        for s in 0..N_EVAL {
            neg_log_p_sum += -exact_target_log_density(&x1_eval[s * D..(s + 1) * D]);
        }
        let h_target_exact = neg_log_p_sum / (N_EVAL as f64);
        let exact_entropy_vol_log_ratio = h_target_exact - h_gauss;

        // Empirical covariance volume log-ratios: 0.5 * ln(det Cov_target / det Cov_source).
        let (_mg, cov_br_gen) = empirical_mean_and_cov_f64(&gen_brenier_eval, N_EVAL, D);
        let log_det_cov_src = log_det_spd_cholesky(&cov_src, D).unwrap();
        let log_det_cov_true = log_det_spd_cholesky(&cov_true, D).unwrap();
        let log_det_cov_gen = log_det_spd_cholesky(&cov_br_gen, D).unwrap();
        let emp_cov_vol_ratio_true = 0.5_f64 * (log_det_cov_true - log_det_cov_src);
        let emp_cov_vol_ratio_gen = 0.5_f64 * (log_det_cov_gen - log_det_cov_src);

        // Empirical Gaussianity gap (KL(p_target || N(mu_true, Cov_true))) = 0.5 * ln det Cov_true + 0.5*d*(1+ln 2pi) - h_target.
        let h_gauss_matched_cov = h_gauss + 0.5_f64 * log_det_cov_true;
        let kl_non_gaussian = h_gauss_matched_cov - h_target_exact;

        println!("\n--- PART 2D: Monge-Ampere Exact Log-Det Density & Volume Ratio Check (N={N_EVAL}) ---");
        println!(
            "  Brenier mean ln det(∇²ψ(x0))                 : {:>8.4} ± {:.4} (std across samples)",
            mean_ma_log_det, std_ma_log_det
        );
        println!(
            "  Exact Monge-Ampere target h(p_1) - h(p_0)    : {:>8.4}  (exact differential entropy change)",
            exact_entropy_vol_log_ratio
        );
        println!(
            "  Empirical target/source 0.5*ln(|Σ_1|/|Σ_0|)  : {:>8.4}  (Gaussian upper bound; non-Gaussian KL={:.4})",
            emp_cov_vol_ratio_true, kl_non_gaussian
        );
        println!(
            "  Empirical gen/source    0.5*ln(|Σ_g|/|Σ_0|)  : {:>8.4}",
            emp_cov_vol_ratio_gen
        );
        println!(
            "  |mean ln det(∇²ψ) - (h(p_1) - h(p_0))|       : {:>8.4} nats ({:.4} nats/dim)",
            (mean_ma_log_det - exact_entropy_vol_log_ratio).abs(),
            (mean_ma_log_det - exact_entropy_vol_log_ratio).abs() / (D as f64)
        );
        black_box(sink);
    }
}
