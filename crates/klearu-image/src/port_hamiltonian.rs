//! **System V — Contact Geometry & Port-Hamiltonian / GENERIC Dissipative Blocks**
//! for `klearu-image` (pure CPU with BLAS acceleration).
//!
//! Complements the strictly volume-preserving [`crate::exotic_arch::SymplecticBlock`]
//! (`det(J) = 1`) with physically grounded **open / dissipative** neural dynamical
//! systems:
//!
//! 1. **Port-Hamiltonian Dissipative Blocks** ([`PortHamiltonianConfig`],
//!    [`PortHamiltonianBlock`], [`PortHamiltonianStack`]):
//!    ```text
//!    dx / dt = (J - R) ∇H(x) + B u,     y = B^T ∇H(x)
//!    ```
//!    - Skew-symmetric interconnection `J = U_J V_J^T - V_J U_J^T` (`J^T = -J`,
//!      `z^T J z = 0` identically) in `O(d * skew_rank)`.
//!    - Symmetric positive-semidefinite dissipation `R = L_R L_R^T` (`R >= 0`,
//!      `z^T R z = ||L_R^T z||^2 >= 0` identically) in `O(d * diss_rank)`.
//!    - Strictly coercive smooth energy `H(x) = 0.5 * sum_i h_i x_i^2 + sum_i alpha_i softplus(x_i)`
//!      with `h_i = softplus(h_raw_i) + eps > 0`.
//!    - Exact passivity inequality `dH/dt = -||L_R^T ∇H||^2 + u^T y <= u^T y`,
//!      plus an optional **GENERIC** `(E, S)` thermodynamic split enforcing exact
//!      degeneracy (`J_perp ∇S = 0`, `R_perp ∇E = 0`) so `dE/dt = 0` (1st Law)
//!      and `dS/dt >= 0` (2nd Law).
//!    - Integrated with 2nd-order explicit midpoint RK2 over `substeps` (which
//!      conserves quadratic Hamiltonian energy to `O(dt^4)` per step at `R = 0, u = 0`)
//!      and paired with exact analytical reverse-mode gradients in [`PortHamiltonianBlock::backward_batch`].
//!
//! 2. **Contact Hamiltonian Blocks** ([`ContactHamiltonianBlock`]):
//!    Operates on odd-dimensional contact phase space `(q, p, s) ∈ R^n × R^n × R`
//!    with contact 1-form `alpha = ds - p · dq` and Hamiltonian
//!    `H_c(q, p, s) = 0.5 * ||p||^2 + V(q) + gamma * s` (`gamma = softplus(gamma_raw) > 0`).
//!    Integrated with the symmetric 5-stage **Bravetti–Cruz–Tapias (2017) Contact
//!    Splitting Integrator**, preserving `alpha` up to conformal factor `exp(-gamma * dt)`
//!    and contracting `(q, p)` phase-space volume by the EXACT factor `exp(-n * gamma * dt)`.

use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};

use crate::error::{ImageGenError, Result};

/// Strictly positive floor added to `softplus(h_raw)` so `H(x)` is always coercive.
const H_DIAG_EPS: f32 = 1e-4_f32;

// ============================================================================
// Deterministic PRNG & Numerically Stable Scalar Activations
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

    fn fill_normal(&mut self, len: usize, std_dev: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_normal() * std_dev);
        }
        out
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0_f32 + e)
    }
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0_f32 {
        x
    } else if x < -20.0_f32 {
        x.exp()
    } else {
        x.max(0.0_f32) + (-x.abs()).exp().ln_1p()
    }
}

#[inline]
fn ln_cosh_f32(u: f32) -> f32 {
    let a = u.abs();
    a + (-2.0_f32 * a).exp().ln_1p() - std::f32::consts::LN_2
}

// ============================================================================
// Part 1: Port-Hamiltonian & GENERIC Dissipative Blocks
// ============================================================================

/// Configuration for [`PortHamiltonianBlock`] and [`PortHamiltonianStack`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PortHamiltonianConfig {
    /// State vector dimension `d`.
    pub d_model: usize,
    /// Low-rank half-rank `r_skew` of skew-symmetric `J = U_J V_J^T - V_J U_J^T`.
    pub skew_rank: usize,
    /// Low-rank rank `r_diss` of PSD dissipation `R = L_R L_R^T`.
    pub diss_rank: usize,
    /// External control / conditioning port dimension `m` (`0` = autonomous closed/dissipative system).
    pub port_dim: usize,
    /// Total integration horizon `Δt`.
    pub dt: f32,
    /// Number of RK2 midpoint substeps dividing `dt` (`>= 1`).
    pub substeps: usize,
}

impl Default for PortHamiltonianConfig {
    fn default() -> Self {
        Self {
            d_model: 64,
            skew_rank: 8,
            diss_rank: 8,
            port_dim: 0,
            dt: 0.1_f32,
            substeps: 2,
        }
    }
}

impl PortHamiltonianConfig {
    /// Validate configuration dimensions and numerical parameters.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0 {
            return Err(ImageGenError::Config(
                "PortHamiltonianConfig.d_model must be > 0".into(),
            ));
        }
        if !self.dt.is_finite() || self.dt <= 0.0_f32 {
            return Err(ImageGenError::Config(format!(
                "PortHamiltonianConfig.dt must be finite and > 0, got {}",
                self.dt
            )));
        }
        if self.substeps == 0 {
            return Err(ImageGenError::Config(
                "PortHamiltonianConfig.substeps must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Low-rank structured Port-Hamiltonian dynamical block:
///
/// ```text
/// dx / dt = (J - R) ∇H(x) + B u,
/// J = U_J V_J^T - V_J U_J^T   (exact skew-symmetric, J^T = -J),
/// R = L_R L_R^T               (exact symmetric PSD, R >= 0),
/// H(x) = 0.5 * sum_i h_i x_i^2 + sum_i alpha_i softplus(x_i),
/// h_i = softplus(h_raw_i) + 1e-4 > 0.
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PortHamiltonianBlock {
    pub config: PortHamiltonianConfig,
    /// Skew-symmetric left factor `U_J`, row-major `[d_model, skew_rank]`.
    pub u_j: Vec<f32>,
    /// Skew-symmetric right factor `V_J`, row-major `[d_model, skew_rank]`.
    pub v_j: Vec<f32>,
    /// PSD dissipation factor `L_R`, row-major `[d_model, diss_rank]`.
    pub l_r: Vec<f32>,
    /// Unconstrained stiffness parameters `[d_model]` mapped to `h_diag = softplus(h_raw) + eps`.
    pub h_raw: Vec<f32>,
    /// Smooth nonlinear softplus energy weights `[d_model]`.
    pub alpha: Vec<f32>,
    /// External control / conditioning port matrix `B`, row-major `[d_model, port_dim]`.
    pub b_port: Vec<f32>,
}

/// Cached intermediate states for exact analytical backpropagation through one RK2 stage.
#[derive(Debug, Clone)]
struct RhsStageCache {
    x: Vec<f32>,      // [batch, d]
    sig: Vec<f32>,    // [batch, d]
    g: Vec<f32>,      // [batch, d]
    a_skew: Vec<f32>, // [batch, skew_rank] = G @ V_J
    c_skew: Vec<f32>, // [batch, skew_rank] = G @ U_J
    p_diss: Vec<f32>, // [batch, diss_rank] = G @ L_R
}

/// Forward activation cache returned by [`PortHamiltonianBlock::forward_batch`].
#[derive(Debug, Clone)]
pub struct PortHamiltonianCache {
    batch: usize,
    u: Option<Vec<f32>>,
    h_diag: Vec<f32>,
    /// For each substep `s`, `(stage1_at_xs, stage2_at_xmid)`.
    stages: Vec<(RhsStageCache, RhsStageCache)>,
}

/// Exact analytical parameter gradients for [`PortHamiltonianBlock`].
#[derive(Debug, Clone)]
pub struct PortHamiltonianGrads {
    pub d_u_j: Vec<f32>,
    pub d_v_j: Vec<f32>,
    pub d_l_r: Vec<f32>,
    pub d_h_raw: Vec<f32>,
    pub d_alpha: Vec<f32>,
    pub d_b: Vec<f32>,
}

impl PortHamiltonianGrads {
    /// Allocate zeroed gradient buffers matching `block`.
    pub fn zeros_for(block: &PortHamiltonianBlock) -> Self {
        Self {
            d_u_j: vec![0.0_f32; block.u_j.len()],
            d_v_j: vec![0.0_f32; block.v_j.len()],
            d_l_r: vec![0.0_f32; block.l_r.len()],
            d_h_raw: vec![0.0_f32; block.h_raw.len()],
            d_alpha: vec![0.0_f32; block.alpha.len()],
            d_b: vec![0.0_f32; block.b_port.len()],
        }
    }

    /// Zero all gradient buffers in place without reallocating.
    pub fn zero(&mut self) {
        self.d_u_j.fill(0.0_f32);
        self.d_v_j.fill(0.0_f32);
        self.d_l_r.fill(0.0_f32);
        self.d_h_raw.fill(0.0_f32);
        self.d_alpha.fill(0.0_f32);
        self.d_b.fill(0.0_f32);
    }

    /// Accumulate another gradient buffer into `self`.
    pub fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.d_u_j.iter_mut().zip(other.d_u_j.iter()) {
            *a += b;
        }
        for (a, &b) in self.d_v_j.iter_mut().zip(other.d_v_j.iter()) {
            *a += b;
        }
        for (a, &b) in self.d_l_r.iter_mut().zip(other.d_l_r.iter()) {
            *a += b;
        }
        for (a, &b) in self.d_h_raw.iter_mut().zip(other.d_h_raw.iter()) {
            *a += b;
        }
        for (a, &b) in self.d_alpha.iter_mut().zip(other.d_alpha.iter()) {
            *a += b;
        }
        for (a, &b) in self.d_b.iter_mut().zip(other.d_b.iter()) {
            *a += b;
        }
    }

    /// Apply a plain SGD parameter update `param -= lr * grad` to `block`.
    pub fn sgd_step(&self, block: &mut PortHamiltonianBlock, lr: f32) {
        for (p, &g) in block.u_j.iter_mut().zip(self.d_u_j.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in block.v_j.iter_mut().zip(self.d_v_j.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in block.l_r.iter_mut().zip(self.d_l_r.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in block.h_raw.iter_mut().zip(self.d_h_raw.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in block.alpha.iter_mut().zip(self.d_alpha.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in block.b_port.iter_mut().zip(self.d_b.iter()) {
            *p -= lr * g;
        }
    }
}

impl PortHamiltonianBlock {
    /// Construct a deterministically initialized Port-Hamiltonian block.
    pub fn new(config: PortHamiltonianConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let d = config.d_model;
        let rs = config.skew_rank;
        let rd = config.diss_rank;
        let pm = config.port_dim;
        let mut rng = SplitMix64::new(seed);

        let skew_std = if rs > 0 {
            1.0_f32 / ((d as f32) * (rs as f32).sqrt()).sqrt()
        } else {
            0.0_f32
        };
        let diss_std = if rd > 0 {
            0.5_f32 / ((d as f32) * (rd as f32).sqrt()).sqrt()
        } else {
            0.0_f32
        };
        let port_std = if pm > 0 {
            1.0_f32 / ((d + pm) as f32).sqrt()
        } else {
            0.0_f32
        };

        // Initialize h_raw near 0.5413 so softplus(h_raw) ≈ 1.0 (unit quadratic stiffness).
        let h_raw: Vec<f32> = (0..d)
            .map(|_| 0.54132485_f32 + 0.05_f32 * rng.next_normal())
            .collect();
        let alpha: Vec<f32> = (0..d)
            .map(|_| 0.05_f32 * rng.next_normal().abs())
            .collect();

        Ok(Self {
            u_j: rng.fill_normal(d * rs, skew_std),
            v_j: rng.fill_normal(d * rs, skew_std),
            l_r: rng.fill_normal(d * rd, diss_std),
            h_raw,
            alpha,
            b_port: rng.fill_normal(d * pm, port_std),
            config,
        })
    }

    /// Total number of learnable scalar parameters.
    pub fn param_count(&self) -> usize {
        self.u_j.len()
            + self.v_j.len()
            + self.l_r.len()
            + self.h_raw.len()
            + self.alpha.len()
            + self.b_port.len()
    }

    /// Positive stiffness diagonal `h_diag[i] = softplus(h_raw[i]) + 1e-4 > 0`.
    pub fn h_diag(&self) -> Vec<f32> {
        self.h_raw
            .iter()
            .map(|&r| softplus_f32(r) + H_DIAG_EPS)
            .collect()
    }

    /// Scalar Hamiltonian energy `H(x) = 0.5 * sum_i h_i x_i^2 + sum_i alpha_i softplus(x_i)`.
    pub fn energy(&self, x: &[f32]) -> f32 {
        let d = self.config.d_model;
        assert_eq!(x.len(), d, "x length must match d_model ({d})");
        let mut sum = 0.0_f64;
        for i in 0..d {
            let hi = (softplus_f32(self.h_raw[i]) + H_DIAG_EPS) as f64;
            let xi = x[i] as f64;
            let ai = self.alpha[i] as f64;
            sum += 0.5_f64 * hi * xi * xi + ai * (softplus_f32(x[i]) as f64);
        }
        sum as f32
    }

    /// Exact Hamiltonian energy gradient `∇H(x)_i = h_i * x_i + alpha_i * sigmoid(x_i)`.
    pub fn grad_h(&self, x: &[f32]) -> Vec<f32> {
        let d = self.config.d_model;
        assert_eq!(x.len(), d, "x length must match d_model ({d})");
        let mut g = Vec::with_capacity(d);
        for i in 0..d {
            let hi = softplus_f32(self.h_raw[i]) + H_DIAG_EPS;
            g.push(hi * x[i] + self.alpha[i] * sigmoid_f32(x[i]));
        }
        g
    }

    /// Exact diagonal Hessian `∇^2 H(x)_{ii} = h_i + alpha_i * sigmoid(x_i) * (1 - sigmoid(x_i))`.
    pub fn hessian_diag_h(&self, x: &[f32]) -> Vec<f32> {
        let d = self.config.d_model;
        assert_eq!(x.len(), d, "x length must match d_model ({d})");
        let mut hess = Vec::with_capacity(d);
        for i in 0..d {
            let hi = softplus_f32(self.h_raw[i]) + H_DIAG_EPS;
            let s = sigmoid_f32(x[i]);
            hess.push(hi + self.alpha[i] * s * (1.0_f32 - s));
        }
        hess
    }

    /// Apply skew-symmetric interconnection operator `J g = (U_J V_J^T - V_J U_J^T) g` in `O(d * r_skew)`.
    pub fn apply_j(&self, g: &[f32]) -> Vec<f32> {
        let d = self.config.d_model;
        let rs = self.config.skew_rank;
        assert_eq!(g.len(), d, "g length must match d_model ({d})");
        if rs == 0 {
            return vec![0.0_f32; d];
        }
        let mut a = vec![0.0_f64; rs];
        let mut b = vec![0.0_f64; rs];
        for i in 0..d {
            let gi = g[i] as f64;
            let row = i * rs;
            for r in 0..rs {
                a[r] += (self.v_j[row + r] as f64) * gi;
                b[r] += (self.u_j[row + r] as f64) * gi;
            }
        }
        let mut out = vec![0.0_f32; d];
        for i in 0..d {
            let row = i * rs;
            let mut acc = 0.0_f64;
            for r in 0..rs {
                acc += (self.u_j[row + r] as f64) * a[r] - (self.v_j[row + r] as f64) * b[r];
            }
            out[i] = acc as f32;
        }
        out
    }

    /// Apply symmetric PSD dissipation operator `R g = L_R (L_R^T g)` in `O(d * r_diss)`.
    pub fn apply_r(&self, g: &[f32]) -> Vec<f32> {
        let d = self.config.d_model;
        let rd = self.config.diss_rank;
        assert_eq!(g.len(), d, "g length must match d_model ({d})");
        if rd == 0 {
            return vec![0.0_f32; d];
        }
        let mut c = vec![0.0_f64; rd];
        for i in 0..d {
            let gi = g[i] as f64;
            let row = i * rd;
            for r in 0..rd {
                c[r] += (self.l_r[row + r] as f64) * gi;
            }
        }
        let mut out = vec![0.0_f32; d];
        for i in 0..d {
            let row = i * rd;
            let mut acc = 0.0_f64;
            for r in 0..rd {
                acc += (self.l_r[row + r] as f64) * c[r];
            }
            out[i] = acc as f32;
        }
        out
    }

    /// Conjugate passive port output `y = B^T ∇H(x)` of length `port_dim`.
    pub fn passive_output(&self, x: &[f32]) -> Vec<f32> {
        let d = self.config.d_model;
        let pm = self.config.port_dim;
        assert_eq!(x.len(), d, "x length must match d_model ({d})");
        if pm == 0 {
            return Vec::new();
        }
        let g = self.grad_h(x);
        let mut y = vec![0.0_f64; pm];
        for i in 0..d {
            let gi = g[i] as f64;
            let row = i * pm;
            for p in 0..pm {
                y[p] += (self.b_port[row + p] as f64) * gi;
            }
        }
        y.into_iter().map(|v| v as f32).collect()
    }

    /// Exact instantaneous energy balance `(dH_dt, dissipation_rate, supply_rate)`
    /// for state `x` and optional control input `u`, satisfying
    ///
    /// ```text
    /// dH_dt == -dissipation_rate + supply_rate <= supply_rate
    /// ```
    ///
    /// with `dissipation_rate = ||L_R^T ∇H(x)||_2^2 >= 0` and `supply_rate = u^T (B^T ∇H(x))`.
    pub fn energy_rate(&self, x: &[f32], u: Option<&[f32]>) -> (f32, f32, f32) {
        let d = self.config.d_model;
        let rd = self.config.diss_rank;
        let pm = self.config.port_dim;
        assert_eq!(x.len(), d, "x length must match d_model ({d})");

        let g = self.grad_h(x);
        let jg = self.apply_j(&g);
        let rg = self.apply_r(&g);

        // Exact dissipation rate ||L_R^T g||^2 >= 0.
        let mut diss_rate = 0.0_f64;
        if rd > 0 {
            for r in 0..rd {
                let mut dot = 0.0_f64;
                for i in 0..d {
                    dot += (self.l_r[i * rd + r] as f64) * (g[i] as f64);
                }
                diss_rate += dot * dot;
            }
        }

        // Control port term B u and supply rate u^T (B^T g).
        let mut bu = vec![0.0_f64; d];
        let mut supply_rate = 0.0_f64;
        if let Some(u_vec) = u {
            if pm > 0 {
                assert_eq!(
                    u_vec.len(),
                    pm,
                    "control input length {} must match port_dim {}",
                    u_vec.len(),
                    pm
                );
                let y = self.passive_output(x);
                for p in 0..pm {
                    supply_rate += (u_vec[p] as f64) * (y[p] as f64);
                }
                for i in 0..d {
                    let row = i * pm;
                    let mut acc = 0.0_f64;
                    for p in 0..pm {
                        acc += (self.b_port[row + p] as f64) * (u_vec[p] as f64);
                    }
                    bu[i] = acc;
                }
            }
        }

        // Exact dH/dt = g^T ((J - R) g + B u).
        let mut dh_dt = 0.0_f64;
        for i in 0..d {
            let rhs_i = (jg[i] as f64) - (rg[i] as f64) + bu[i];
            dh_dt += (g[i] as f64) * rhs_i;
        }

        (dh_dt as f32, diss_rate as f32, supply_rate as f32)
    }

    // ---- Optional GENERIC Thermodynamic Split (E, S) ----

    /// Energy gradient `∇E(x)` for the GENERIC split (uses the block's convex Hamiltonian).
    pub fn energy_grad(&self, x: &[f32]) -> Vec<f32> {
        self.grad_h(x)
    }

    /// Concave entropy gradient `∇S(x)_i = -s_weights[i] * tanh(x_i)` (gradient of
    /// `S(x) = -sum_i s_weights[i] * ln(cosh(x_i))`, strictly concave for `s_weights > 0`).
    pub fn entropy_grad(&self, x: &[f32], s_weights: &[f32]) -> Vec<f32> {
        let d = self.config.d_model;
        assert_eq!(x.len(), d);
        assert_eq!(s_weights.len(), d);
        (0..d).map(|i| -s_weights[i] * x[i].tanh()).collect()
    }

    /// Evaluate the exact **GENERIC** evolution RHS
    /// `dx/dt = J_{⊥∇S} ∇E(x) + R_{⊥∇E} ∇S(x)` where low-rank factors of `J` and `R`
    /// are orthogonally projected onto the hyperplanes orthogonal to `∇S` and `∇E`
    /// respectively, guaranteeing exact degeneracy `J_{⊥∇S} ∇S = 0` and
    /// `R_{⊥∇E} ∇E = 0`.
    ///
    /// Returns `(dx_dt, dE_dt, dS_dt)` satisfying `dE_dt == 0` (1st Law) and
    /// `dS_dt >= 0` (2nd Law) to floating-point precision.
    pub fn generic_rhs_and_rates(&self, x: &[f32], s_weights: &[f32]) -> (Vec<f32>, f32, f32) {
        let d = self.config.d_model;
        let rs = self.config.skew_rank;
        let rd = self.config.diss_rank;
        let grad_e = self.energy_grad(x);
        let grad_s = self.entropy_grad(x, s_weights);

        let e_norm_sq: f64 = grad_e.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let s_norm_sq: f64 = grad_s.iter().map(|&v| (v as f64) * (v as f64)).sum();

        // 1. Reversible term: J_{⊥∇S} ∇E (project every column of U_J, V_J orthogonal to ∇S).
        let mut rev = vec![0.0_f64; d];
        if rs > 0 {
            for r in 0..rs {
                let mut dot_us = 0.0_f64;
                let mut dot_vs = 0.0_f64;
                if s_norm_sq > 1e-24_f64 {
                    for i in 0..d {
                        let gs = grad_s[i] as f64;
                        dot_us += (self.u_j[i * rs + r] as f64) * gs;
                        dot_vs += (self.v_j[i * rs + r] as f64) * gs;
                    }
                    dot_us /= s_norm_sq;
                    dot_vs /= s_norm_sq;
                }
                let mut a_r = 0.0_f64; // v_tilde^T grad_e
                let mut b_r = 0.0_f64; // u_tilde^T grad_e
                for i in 0..d {
                    let gs = grad_s[i] as f64;
                    let ge = grad_e[i] as f64;
                    let ut = (self.u_j[i * rs + r] as f64) - dot_us * gs;
                    let vt = (self.v_j[i * rs + r] as f64) - dot_vs * gs;
                    a_r += vt * ge;
                    b_r += ut * ge;
                }
                for i in 0..d {
                    let gs = grad_s[i] as f64;
                    let ut = (self.u_j[i * rs + r] as f64) - dot_us * gs;
                    let vt = (self.v_j[i * rs + r] as f64) - dot_vs * gs;
                    rev[i] += ut * a_r - vt * b_r;
                }
            }
        }

        // 2. Irreversible term: +R_{⊥∇E} ∇S (project every column of L_R orthogonal to ∇E).
        let mut irrev = vec![0.0_f64; d];
        if rd > 0 {
            for r in 0..rd {
                let mut dot_le = 0.0_f64;
                if e_norm_sq > 1e-24_f64 {
                    for i in 0..d {
                        dot_le += (self.l_r[i * rd + r] as f64) * (grad_e[i] as f64);
                    }
                    dot_le /= e_norm_sq;
                }
                let mut c_r = 0.0_f64; // l_tilde^T grad_s
                for i in 0..d {
                    let lt = (self.l_r[i * rd + r] as f64) - dot_le * (grad_e[i] as f64);
                    c_r += lt * (grad_s[i] as f64);
                }
                for i in 0..d {
                    let lt = (self.l_r[i * rd + r] as f64) - dot_le * (grad_e[i] as f64);
                    irrev[i] += lt * c_r;
                }
            }
        }

        let mut rhs = Vec::with_capacity(d);
        let mut de_dt = 0.0_f64;
        let mut ds_dt = 0.0_f64;
        for i in 0..d {
            let ri = rev[i] + irrev[i];
            rhs.push(ri as f32);
            de_dt += (grad_e[i] as f64) * ri;
            ds_dt += (grad_s[i] as f64) * ri;
        }
        (rhs, de_dt as f32, ds_dt as f32)
    }

    // ---- Batched RK2 Midpoint Forward & Exact Analytical Backward ----

    /// Evaluate batched RHS `K = (J - R) ∇H(X) + B U` (`[batch, d]`) saving stage cache.
    fn eval_rhs_batch(
        &self,
        x: &[f32],
        u: Option<&[f32]>,
        h_diag: &[f32],
        batch: usize,
    ) -> (Vec<f32>, RhsStageCache) {
        let d = self.config.d_model;
        let rs = self.config.skew_rank;
        let rd = self.config.diss_rank;
        let pm = self.config.port_dim;

        let mut sig = vec![0.0_f32; batch * d];
        let mut g = vec![0.0_f32; batch * d];
        for b in 0..batch {
            let base = b * d;
            for j in 0..d {
                let xbj = x[base + j];
                let s = sigmoid_f32(xbj);
                sig[base + j] = s;
                g[base + j] = h_diag[j] * xbj + self.alpha[j] * s;
            }
        }

        let mut k = vec![0.0_f32; batch * d];

        let mut a_skew = Vec::new();
        let mut c_skew = Vec::new();
        if rs > 0 {
            a_skew.resize(batch * rs, 0.0_f32);
            c_skew.resize(batch * rs, 0.0_f32);
            // A = G @ V_J  [batch, rs]
            sgemm_nn(batch, rs, d, 1.0_f32, &g, d, &self.v_j, rs, 0.0_f32, &mut a_skew, rs);
            // C = G @ U_J  [batch, rs]
            sgemm_nn(batch, rs, d, 1.0_f32, &g, d, &self.u_j, rs, 0.0_f32, &mut c_skew, rs);
            // K += A @ U_J^T - C @ V_J^T
            sgemm_nt(batch, d, rs, 1.0_f32, &a_skew, rs, &self.u_j, rs, 0.0_f32, &mut k, d);
            sgemm_nt(batch, d, rs, -1.0_f32, &c_skew, rs, &self.v_j, rs, 1.0_f32, &mut k, d);
        }

        let mut p_diss = Vec::new();
        if rd > 0 {
            p_diss.resize(batch * rd, 0.0_f32);
            // P = G @ L_R  [batch, rd]
            sgemm_nn(batch, rd, d, 1.0_f32, &g, d, &self.l_r, rd, 0.0_f32, &mut p_diss, rd);
            // K -= P @ L_R^T
            sgemm_nt(batch, d, rd, -1.0_f32, &p_diss, rd, &self.l_r, rd, 1.0_f32, &mut k, d);
        }

        if pm > 0 {
            if let Some(u_mat) = u {
                // K += U @ B^T
                sgemm_nt(batch, d, pm, 1.0_f32, u_mat, pm, &self.b_port, pm, 1.0_f32, &mut k, d);
            }
        }

        let cache = RhsStageCache {
            x: x.to_vec(),
            sig,
            g,
            a_skew,
            c_skew,
            p_diss,
        };
        (k, cache)
    }

    /// Accumulate exact analytical reverse-mode gradients of `K = f(X, U)` given `dK [batch, d]`.
    #[allow(clippy::too_many_arguments)]
    fn backward_rhs_stage(
        &self,
        stage: &RhsStageCache,
        u: Option<&[f32]>,
        h_diag: &[f32],
        dk: &[f32],
        batch: usize,
        dx_accum: &mut [f32],
        du_accum: Option<&mut [f32]>,
        grads: &mut PortHamiltonianGrads,
    ) {
        let d = self.config.d_model;
        let rs = self.config.skew_rank;
        let rd = self.config.diss_rank;
        let pm = self.config.port_dim;

        // 1. Control port: K += U @ B^T
        if pm > 0 {
            if let Some(u_mat) = u {
                if let Some(du) = du_accum {
                    sgemm_nn(batch, pm, d, 1.0_f32, dk, d, &self.b_port, pm, 1.0_f32, du, pm);
                }
                sgemm_tn(d, pm, batch, 1.0_f32, dk, d, u_mat, pm, 1.0_f32, &mut grads.d_b, pm);
            }
        }

        let mut dg = vec![0.0_f32; batch * d];

        // 2. Dissipation: K -= P @ L_R^T, P = G @ L_R
        if rd > 0 {
            let mut dp = vec![0.0_f32; batch * rd];
            sgemm_nn(batch, rd, d, -1.0_f32, dk, d, &self.l_r, rd, 0.0_f32, &mut dp, rd);
            sgemm_tn(d, rd, batch, -1.0_f32, dk, d, &stage.p_diss, rd, 1.0_f32, &mut grads.d_l_r, rd);
            sgemm_nt(batch, d, rd, 1.0_f32, &dp, rd, &self.l_r, rd, 1.0_f32, &mut dg, d);
            sgemm_tn(d, rd, batch, 1.0_f32, &stage.g, d, &dp, rd, 1.0_f32, &mut grads.d_l_r, rd);
        }

        // 3. Skew-symmetric: K += A @ U_J^T - C @ V_J^T, A = G @ V_J, C = G @ U_J
        if rs > 0 {
            let mut da = vec![0.0_f32; batch * rs];
            let mut dc = vec![0.0_f32; batch * rs];
            sgemm_nn(batch, rs, d, 1.0_f32, dk, d, &self.u_j, rs, 0.0_f32, &mut da, rs);
            sgemm_nn(batch, rs, d, -1.0_f32, dk, d, &self.v_j, rs, 0.0_f32, &mut dc, rs);

            sgemm_tn(d, rs, batch, 1.0_f32, dk, d, &stage.a_skew, rs, 1.0_f32, &mut grads.d_u_j, rs);
            sgemm_tn(d, rs, batch, -1.0_f32, dk, d, &stage.c_skew, rs, 1.0_f32, &mut grads.d_v_j, rs);

            sgemm_nt(batch, d, rs, 1.0_f32, &da, rs, &self.v_j, rs, 1.0_f32, &mut dg, d);
            sgemm_nt(batch, d, rs, 1.0_f32, &dc, rs, &self.u_j, rs, 1.0_f32, &mut dg, d);

            sgemm_tn(d, rs, batch, 1.0_f32, &stage.g, d, &da, rs, 1.0_f32, &mut grads.d_v_j, rs);
            sgemm_tn(d, rs, batch, 1.0_f32, &stage.g, d, &dc, rs, 1.0_f32, &mut grads.d_u_j, rs);
        }

        // 4. Energy gradient: g[b, j] = h_diag[j] * x[b, j] + alpha[j] * sig[b, j]
        let mut d_h_diag = vec![0.0_f32; d];
        for b in 0..batch {
            let base = b * d;
            for j in 0..d {
                let dgj = dg[base + j];
                let s = stage.sig[base + j];
                let xbj = stage.x[base + j];
                d_h_diag[j] += dgj * xbj;
                grads.d_alpha[j] += dgj * s;
                let hess_jj = h_diag[j] + self.alpha[j] * s * (1.0_f32 - s);
                dx_accum[base + j] += dgj * hess_jj;
            }
        }
        for j in 0..d {
            grads.d_h_raw[j] += d_h_diag[j] * sigmoid_f32(self.h_raw[j]);
        }
    }

    /// Integrate `batch` state vectors `x [batch, d_model]` forward by `config.dt`
    /// over `config.substeps` RK2 midpoint substeps with optional external port input
    /// `u [batch, port_dim]`.
    pub fn forward_batch(
        &self,
        x: &[f32],
        u: Option<&[f32]>,
        batch: usize,
    ) -> (Vec<f32>, PortHamiltonianCache) {
        let d = self.config.d_model;
        let pm = self.config.port_dim;
        assert_eq!(x.len(), batch * d, "x must have length batch * d_model");
        if let Some(u_mat) = u {
            if pm > 0 {
                assert_eq!(
                    u_mat.len(),
                    batch * pm,
                    "u must have length batch * port_dim"
                );
            }
        }
        let h_diag = self.h_diag();
        if batch == 0 {
            return (
                Vec::new(),
                PortHamiltonianCache {
                    batch: 0,
                    u: u.map(|s| s.to_vec()),
                    h_diag,
                    stages: Vec::new(),
                },
            );
        }

        let substeps = self.config.substeps.max(1);
        let h_step = self.config.dt / (substeps as f32);
        let half_h = 0.5_f32 * h_step;

        let mut curr = x.to_vec();
        let mut x_mid = vec![0.0_f32; batch * d];
        let mut stages = Vec::with_capacity(substeps);

        for _ in 0..substeps {
            let (k1, c1) = self.eval_rhs_batch(&curr, u, &h_diag, batch);
            for i in 0..(batch * d) {
                x_mid[i] = curr[i] + half_h * k1[i];
            }
            let (k2, c2) = self.eval_rhs_batch(&x_mid, u, &h_diag, batch);
            for i in 0..(batch * d) {
                curr[i] += h_step * k2[i];
            }
            stages.push((c1, c2));
        }

        let cache = PortHamiltonianCache {
            batch,
            u: if pm > 0 { u.map(|s| s.to_vec()) } else { None },
            h_diag,
            stages,
        };
        (curr, cache)
    }

    /// Exact analytical reverse-mode backpropagation through all RK2 midpoint substeps.
    ///
    /// Returns `(dx, du, grads)` where `du` is `Some(Vec<f32>)` whenever `port_dim > 0`
    /// and `u` was supplied during [`Self::forward_batch`].
    pub fn backward_batch(
        &self,
        cache: &PortHamiltonianCache,
        dy: &[f32],
    ) -> (Vec<f32>, Option<Vec<f32>>, PortHamiltonianGrads) {
        let d = self.config.d_model;
        let pm = self.config.port_dim;
        let batch = cache.batch;
        assert_eq!(dy.len(), batch * d, "dy must have length batch * d_model");

        let mut grads = PortHamiltonianGrads::zeros_for(self);
        let mut du = if pm > 0 && cache.u.is_some() {
            Some(vec![0.0_f32; batch * pm])
        } else {
            None
        };
        if batch == 0 {
            return (Vec::new(), du, grads);
        }

        let substeps = cache.stages.len().max(1);
        let h_step = self.config.dt / (substeps as f32);
        let half_h = 0.5_f32 * h_step;
        let u_ref = cache.u.as_deref();

        let mut dx = dy.to_vec();
        let mut dk2 = vec![0.0_f32; batch * d];
        let mut dx_mid = vec![0.0_f32; batch * d];
        let mut dk1 = vec![0.0_f32; batch * d];

        for (c1, c2) in cache.stages.iter().rev() {
            // x_{s+1} = x_s + h * k2
            for i in 0..(batch * d) {
                dk2[i] = h_step * dx[i];
            }
            dx_mid.fill(0.0_f32);
            self.backward_rhs_stage(
                c2,
                u_ref,
                &cache.h_diag,
                &dk2,
                batch,
                &mut dx_mid,
                du.as_deref_mut(),
                &mut grads,
            );

            // x_mid = x_s + (h / 2) * k1
            for i in 0..(batch * d) {
                dx[i] += dx_mid[i];
                dk1[i] = half_h * dx_mid[i];
            }
            self.backward_rhs_stage(
                c1,
                u_ref,
                &cache.h_diag,
                &dk1,
                batch,
                &mut dx,
                du.as_deref_mut(),
                &mut grads,
            );
        }

        (dx, du, grads)
    }
}

/// Multi-layer dynamical stack of [`PortHamiltonianBlock`]s.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PortHamiltonianStack {
    pub blocks: Vec<PortHamiltonianBlock>,
}

impl PortHamiltonianStack {
    /// Construct `num_layers` deterministically seeded Port-Hamiltonian blocks.
    pub fn new(num_layers: usize, config: PortHamiltonianConfig, seed: u64) -> Result<Self> {
        if num_layers == 0 {
            return Err(ImageGenError::Config(
                "PortHamiltonianStack requires num_layers >= 1".into(),
            ));
        }
        config.validate()?;
        let mut blocks = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let bseed = seed.wrapping_add((l as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            blocks.push(PortHamiltonianBlock::new(config.clone(), bseed)?);
        }
        Ok(Self { blocks })
    }

    pub fn param_count(&self) -> usize {
        self.blocks.iter().map(PortHamiltonianBlock::param_count).sum()
    }

    /// Forward pass through all layers in sequence, sharing optional external control `u`.
    pub fn forward_batch(
        &self,
        x: &[f32],
        u: Option<&[f32]>,
        batch: usize,
    ) -> (Vec<f32>, Vec<PortHamiltonianCache>) {
        let mut curr = x.to_vec();
        let mut caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (next, cache) = blk.forward_batch(&curr, u, batch);
            curr = next;
            caches.push(cache);
        }
        (curr, caches)
    }

    /// Exact reverse-mode backpropagation through the entire stack.
    pub fn backward_batch(
        &self,
        caches: &[PortHamiltonianCache],
        dy: &[f32],
    ) -> (Vec<f32>, Option<Vec<f32>>, Vec<PortHamiltonianGrads>) {
        assert_eq!(
            caches.len(),
            self.blocks.len(),
            "cache length must match number of blocks"
        );
        let mut d_curr = dy.to_vec();
        let mut du_total: Option<Vec<f32>> = None;
        let mut grads_rev = Vec::with_capacity(self.blocks.len());

        for (blk, cache) in self.blocks.iter().zip(caches.iter()).rev() {
            let (dx, du_opt, g) = blk.backward_batch(cache, &d_curr);
            d_curr = dx;
            if let Some(du) = du_opt {
                match du_total {
                    Some(ref mut acc) => {
                        for (a, &b) in acc.iter_mut().zip(du.iter()) {
                            *a += b;
                        }
                    }
                    None => du_total = Some(du),
                }
            }
            grads_rev.push(g);
        }
        grads_rev.reverse();
        (d_curr, du_total, grads_rev)
    }
}

// ============================================================================
// Part 2: Contact Hamiltonian Block on Odd-Dimensional (q, p, s) ∈ R^{2n+1}
//         Bravetti–Cruz–Tapias (2017) Exact Contact Splitting Integrator
// ============================================================================

/// Contact Hamiltonian dynamical block on odd-dimensional contact phase space
/// `(q, p, s) ∈ R^n × R^n × R` (state dimension `2n + 1`) with contact 1-form
/// `alpha = ds - p · dq` and Hamiltonian:
///
/// ```text
/// H_c(q, p, s) = 0.5 * ||p||^2 + V(q) + gamma * s,
/// V(q)         = 0.5 * sum_i k_quad[i] * q_i^2 + sum_j ln(cosh((W_V q + b_V)_j)),
/// gamma        = softplus(gamma_raw) > 0.
/// ```
///
/// Contact Hamilton's equations:
/// - `dq/dt =  ∂H_c/∂p              = p`
/// - `dp/dt = -∂H_c/∂q - p ∂H_c/∂s  = -∇V(q) - gamma * p`
/// - `ds/dt =  p · ∂H_c/∂p - H_c    = 0.5 * ||p||^2 - V(q) - gamma * s`
///
/// Integrated with the symmetric 5-stage contact splitting integrator
/// `Psi_h = Phi_C^{h/2} o Phi_B^{h/2} o Phi_A^h o Phi_B^{h/2} o Phi_C^{h/2}`,
/// which preserves the contact structure `Psi_h^* alpha = exp(-gamma * h) * alpha`
/// and contracts `(q, p)` phase-space volume by the EXACT factor `exp(-n * gamma * dt)`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ContactHamiltonianBlock {
    /// Configuration space dimension `n` (full contact state dimension is `2n + 1`).
    pub n: usize,
    /// Hidden width `m` of the smooth coercive potential MLP `V(q)`.
    pub hidden_dim: usize,
    /// Total integration horizon `Δt`.
    pub dt: f32,
    /// Number of symmetric contact splitting substeps (`>= 1`).
    pub substeps: usize,
    /// Unconstrained damping parameter mapped to `gamma = softplus(gamma_raw) > 0`.
    pub gamma_raw: f32,
    /// Positive quadratic harmonic stiffness `k_quad [n]` in `V(q)`.
    pub k_quad: Vec<f32>,
    /// Nonlinear potential MLP weights `W_V`, row-major `[hidden_dim, n]`.
    pub w_v: Vec<f32>,
    /// Nonlinear potential MLP biases `b_V`, length `hidden_dim`.
    pub b_v: Vec<f32>,
}

impl ContactHamiltonianBlock {
    /// Construct a deterministically initialized contact Hamiltonian block with
    /// initial positive damping `gamma_init > 0`.
    pub fn new(
        n: usize,
        hidden_dim: usize,
        dt: f32,
        substeps: usize,
        gamma_init: f32,
        seed: u64,
    ) -> Self {
        assert!(n > 0, "contact dimension n must be > 0");
        assert!(hidden_dim > 0, "hidden_dim must be > 0");
        assert!(dt.is_finite() && dt > 0.0_f32, "dt must be finite and > 0");
        assert!(substeps >= 1, "substeps must be >= 1");
        assert!(
            gamma_init.is_finite() && gamma_init > 0.0_f32,
            "gamma_init must be finite and > 0"
        );

        // Invert softplus(gamma_raw) = gamma_init => gamma_raw = ln(exp(gamma_init) - 1).
        let gamma_raw = if gamma_init > 20.0_f32 {
            gamma_init
        } else {
            (gamma_init.exp_m1()).max(1e-7_f32).ln()
        };
        let mut rng = SplitMix64::new(seed);
        let w_std = 0.6_f32 / ((hidden_dim + n) as f32).sqrt();
        Self {
            n,
            hidden_dim,
            dt,
            substeps,
            gamma_raw,
            k_quad: vec![0.5_f32; n],
            w_v: rng.fill_normal(hidden_dim * n, w_std),
            b_v: rng.fill_normal(hidden_dim, 0.1_f32),
        }
    }

    /// Odd-dimensional contact state length `2n + 1` (`[q_0..q_{n-1}, p_0..p_{n-1}, s]`).
    #[inline]
    pub fn state_dim(&self) -> usize {
        2 * self.n + 1
    }

    /// Positive contact damping rate `gamma = softplus(gamma_raw) > 0`.
    #[inline]
    pub fn gamma(&self) -> f32 {
        softplus_f32(self.gamma_raw)
    }

    /// Exact `(q, p)` phase-space volume contraction factor `exp(-n * gamma * dt)`.
    #[inline]
    pub fn volume_contraction_factor(&self) -> f32 {
        (-(self.n as f32) * self.gamma() * self.dt).exp()
    }

    /// Exact full `(q, p, s)` contact-manifold volume contraction factor `exp(-(n + 1) * gamma * dt)`.
    #[inline]
    pub fn contact_volume_contraction_factor(&self) -> f32 {
        (-((self.n + 1) as f32) * self.gamma() * self.dt).exp()
    }

    /// Evaluate smooth potential energy `V(q)`.
    pub fn potential(&self, q: &[f32]) -> f32 {
        let n = self.n;
        let m = self.hidden_dim;
        assert_eq!(q.len(), n);
        let mut v = 0.0_f64;
        for i in 0..n {
            let qi = q[i] as f64;
            v += 0.5_f64 * (self.k_quad[i] as f64) * qi * qi;
        }
        for j in 0..m {
            let mut z = self.b_v[j] as f64;
            let row = j * n;
            for i in 0..n {
                z += (self.w_v[row + i] as f64) * (q[i] as f64);
            }
            v += ln_cosh_f32(z as f32) as f64;
        }
        v as f32
    }

    /// Evaluate exact potential energy gradient `∇V(q)` and scalar `V(q)` together.
    pub fn potential_and_grad(&self, q: &[f32]) -> (f32, Vec<f32>) {
        let n = self.n;
        let m = self.hidden_dim;
        assert_eq!(q.len(), n);
        let mut v = 0.0_f64;
        let mut grad = vec![0.0_f64; n];
        for i in 0..n {
            let qi = q[i] as f64;
            let ki = self.k_quad[i] as f64;
            v += 0.5_f64 * ki * qi * qi;
            grad[i] = ki * qi;
        }
        for j in 0..m {
            let mut z = self.b_v[j] as f64;
            let row = j * n;
            for i in 0..n {
                z += (self.w_v[row + i] as f64) * (q[i] as f64);
            }
            v += ln_cosh_f32(z as f32) as f64;
            let act = z.tanh();
            for i in 0..n {
                grad[i] += (self.w_v[row + i] as f64) * act;
            }
        }
        (v as f32, grad.into_iter().map(|g| g as f32).collect())
    }

    /// Evaluate exact potential energy gradient `∇V(q)`.
    pub fn grad_potential(&self, q: &[f32]) -> Vec<f32> {
        self.potential_and_grad(q).1
    }

    /// Evaluate contact Hamiltonian `H_c(q, p, s) = 0.5 * ||p||^2 + V(q) + gamma * s`.
    pub fn contact_hamiltonian(&self, state: &[f32]) -> f32 {
        let n = self.n;
        assert_eq!(state.len(), 2 * n + 1);
        let q = &state[..n];
        let p = &state[n..2 * n];
        let s = state[2 * n];
        let p_sq: f64 = p.iter().map(|&pi| (pi as f64) * (pi as f64)).sum();
        (0.5_f64 * p_sq + (self.potential(q) as f64) + (self.gamma() as f64) * (s as f64)) as f32
    }

    fn contact_substep_inplace(&self, q: &mut [f32], p: &mut [f32], s: &mut f32, h: f32) {
        let n = self.n;
        let half_h = 0.5_f32 * h;
        let gamma = self.gamma();
        let decay = (-gamma * half_h).exp();

        // 1. Phi_C^{h/2}: conformal damping of (p, s)
        for pi in p.iter_mut() {
            *pi *= decay;
        }
        *s *= decay;

        // 2. Phi_B^{h/2}: potential kick
        let (v0, gv0) = self.potential_and_grad(q);
        for i in 0..n {
            p[i] -= half_h * gv0[i];
        }
        *s -= half_h * v0;

        // 3. Phi_A^h: kinetic drift
        let mut p_sq = 0.0_f64;
        for i in 0..n {
            q[i] += h * p[i];
            p_sq += (p[i] as f64) * (p[i] as f64);
        }
        *s += (0.5_f64 * (h as f64) * p_sq) as f32;

        // 4. Phi_B^{h/2}: potential kick
        let (v1, gv1) = self.potential_and_grad(q);
        for i in 0..n {
            p[i] -= half_h * gv1[i];
        }
        *s -= half_h * v1;

        // 5. Phi_C^{h/2}: conformal damping of (p, s)
        for pi in p.iter_mut() {
            *pi *= decay;
        }
        *s *= decay;
    }

    /// Forward contact splitting integration of a single contact state `[q, p, s]` (length `2n + 1`).
    pub fn forward_one(&self, state: &[f32]) -> Vec<f32> {
        let n = self.n;
        assert_eq!(state.len(), 2 * n + 1, "contact state must have length 2n + 1");
        let mut q = state[..n].to_vec();
        let mut p = state[n..2 * n].to_vec();
        let mut s = state[2 * n];
        let h = self.dt / (self.substeps.max(1) as f32);
        for _ in 0..self.substeps.max(1) {
            self.contact_substep_inplace(&mut q, &mut p, &mut s, h);
        }
        let mut out = Vec::with_capacity(2 * n + 1);
        out.extend_from_slice(&q);
        out.extend_from_slice(&p);
        out.push(s);
        out
    }

    /// Exact algebraic inverse of [`Self::forward_one`] (running substeps with `-h`).
    pub fn inverse_one(&self, state: &[f32]) -> Vec<f32> {
        let n = self.n;
        assert_eq!(state.len(), 2 * n + 1, "contact state must have length 2n + 1");
        let mut q = state[..n].to_vec();
        let mut p = state[n..2 * n].to_vec();
        let mut s = state[2 * n];
        let h = -self.dt / (self.substeps.max(1) as f32);
        for _ in 0..self.substeps.max(1) {
            self.contact_substep_inplace(&mut q, &mut p, &mut s, h);
        }
        let mut out = Vec::with_capacity(2 * n + 1);
        out.extend_from_slice(&q);
        out.extend_from_slice(&p);
        out.push(s);
        out
    }

    /// Batched forward contact splitting integration on `[batch, 2n + 1]`.
    pub fn forward_batch(&self, states: &[f32], batch: usize) -> Vec<f32> {
        let sd = self.state_dim();
        assert_eq!(states.len(), batch * sd);
        let mut out = Vec::with_capacity(batch * sd);
        for b in 0..batch {
            out.extend_from_slice(&self.forward_one(&states[b * sd..(b + 1) * sd]));
        }
        out
    }

    /// Batched exact algebraic inverse on `[batch, 2n + 1]`.
    pub fn inverse_batch(&self, states: &[f32], batch: usize) -> Vec<f32> {
        let sd = self.state_dim();
        assert_eq!(states.len(), batch * sd);
        let mut out = Vec::with_capacity(batch * sd);
        for b in 0..batch {
            out.extend_from_slice(&self.inverse_one(&states[b * sd..(b + 1) * sd]));
        }
        out
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense `f64` Gaussian-elimination determinant for Jacobian volume checks.
    fn dense_determinant_f64(mat: &[f64], n: usize) -> f64 {
        let mut a = mat.to_vec();
        let mut det = 1.0_f64;
        for k in 0..n {
            let mut piv = k;
            let mut best = a[k * n + k].abs();
            for r in (k + 1)..n {
                let v = a[r * n + k].abs();
                if v > best {
                    best = v;
                    piv = r;
                }
            }
            if best < 1e-15_f64 {
                return 0.0_f64;
            }
            if piv != k {
                det = -det;
                for c in 0..n {
                    a.swap(k * n + c, piv * n + c);
                }
            }
            let pval = a[k * n + k];
            det *= pval;
            for r in (k + 1)..n {
                let factor = a[r * n + k] / pval;
                for c in (k + 1)..n {
                    a[r * n + c] -= factor * a[k * n + c];
                }
            }
        }
        det
    }

    #[test]
    fn test_skew_and_psd_operator_invariants() {
        let cfg = PortHamiltonianConfig {
            d_model: 12,
            skew_rank: 4,
            diss_rank: 5,
            port_dim: 3,
            dt: 0.05_f32,
            substeps: 2,
        };
        let blk = PortHamiltonianBlock::new(cfg.clone(), 42).unwrap();
        let mut rng = SplitMix64::new(777);

        for _ in 0..16 {
            let x = rng.fill_normal(cfg.d_model, 1.0_f32);
            let y = rng.fill_normal(cfg.d_model, 1.0_f32);

            let jx = blk.apply_j(&x);
            let jy = blk.apply_j(&y);
            let rx = blk.apply_r(&x);
            let ry = blk.apply_r(&y);

            // Skew-symmetry: x^T J x == 0 and x^T J y == -y^T J x.
            let x_jx: f32 = x.iter().zip(jx.iter()).map(|(&a, &b)| a * b).sum();
            let x_jy: f32 = x.iter().zip(jy.iter()).map(|(&a, &b)| a * b).sum();
            let y_jx: f32 = y.iter().zip(jx.iter()).map(|(&a, &b)| a * b).sum();
            assert!(x_jx.abs() < 1e-5_f32, "skew quadratic form not zero: {x_jx}");
            assert!(
                (x_jy + y_jx).abs() < 1e-5_f32,
                "J not skew-symmetric: {x_jy} vs -{y_jx}"
            );

            // Symmetric PSD: x^T R x >= 0 and x^T R y == y^T R x.
            let x_rx: f32 = x.iter().zip(rx.iter()).map(|(&a, &b)| a * b).sum();
            let x_ry: f32 = x.iter().zip(ry.iter()).map(|(&a, &b)| a * b).sum();
            let y_rx: f32 = y.iter().zip(rx.iter()).map(|(&a, &b)| a * b).sum();
            assert!(x_rx >= -1e-7_f32, "R not PSD: x^T R x = {x_rx}");
            assert!(
                (x_ry - y_rx).abs() < 1e-5_f32,
                "R not symmetric: {x_ry} vs {y_rx}"
            );
        }
    }

    #[test]
    fn test_exact_energy_balance_passivity_and_generic_laws() {
        let cfg = PortHamiltonianConfig {
            d_model: 10,
            skew_rank: 3,
            diss_rank: 4,
            port_dim: 3,
            dt: 0.05_f32,
            substeps: 4,
        };
        let blk = PortHamiltonianBlock::new(cfg.clone(), 101).unwrap();
        let mut rng = SplitMix64::new(202);
        let x = rng.fill_normal(cfg.d_model, 1.2_f32);
        let u = rng.fill_normal(cfg.port_dim, 0.8_f32);

        // 1. Exact energy balance with control port: dH/dt == -dissipation + supply.
        let (dh_dt, diss, supply) = blk.energy_rate(&x, Some(&u));
        assert!(diss >= 0.0_f32);
        assert!(
            (dh_dt - (-diss + supply)).abs() < 1e-5_f32,
            "energy balance failed: dH/dt={dh_dt}, -diss+supply={}",
            -diss + supply
        );
        assert!(dh_dt <= supply + 1e-5_f32);

        // 2. Autonomous passivity (u = None): H(x_out) <= H(x_in) + 1e-5.
        let (dh_auto, diss_auto, sup_auto) = blk.energy_rate(&x, None);
        assert_eq!(sup_auto, 0.0_f32);
        assert!(dh_auto <= 1e-6_f32);
        assert!((dh_auto + diss_auto).abs() < 1e-5_f32);

        let e_in = blk.energy(&x);
        let (x_out, _) = blk.forward_batch(&x, None, 1);
        let e_out = blk.energy(&x_out);
        assert!(
            e_out <= e_in + 1e-5_f32,
            "autonomous Port-Hamiltonian step increased energy: {e_in} -> {e_out}"
        );

        // 3. Conservative limit (L_R = 0, u = None, small dt): |H(x_out) - H(x_in)| < 1e-4.
        let mut cons = blk.clone();
        cons.l_r.fill(0.0_f32);
        cons.config.dt = 0.02_f32;
        cons.config.substeps = 4;
        let e0 = cons.energy(&x);
        let (x_cons, _) = cons.forward_batch(&x, None, 1);
        let e1 = cons.energy(&x_cons);
        assert!(
            (e1 - e0).abs() < 1e-4_f32,
            "conservative limit failed to conserve energy: {e0} -> {e1} (diff={})",
            (e1 - e0).abs()
        );

        // 4. GENERIC 1st & 2nd Laws: dE/dt == 0 and dS/dt >= 0.
        let s_weights = vec![1.0_f32; cfg.d_model];
        let (_rhs, de_dt, ds_dt) = blk.generic_rhs_and_rates(&x, &s_weights);
        assert!(
            de_dt.abs() < 1e-5_f32,
            "GENERIC 1st law (energy conservation) violated: dE/dt={de_dt}"
        );
        assert!(
            ds_dt >= -1e-6_f32,
            "GENERIC 2nd law (entropy production) violated: dS/dt={ds_dt}"
        );
    }

    #[test]
    fn test_contact_hamiltonian_volume_contraction_and_inverse() {
        let n = 3usize;
        let blk = ContactHamiltonianBlock::new(n, 8, 0.35_f32, 3, 0.45_f32, 314);
        let mut rng = SplitMix64::new(2718);
        let z0 = rng.fill_normal(2 * n + 1, 0.7_f32);

        // Exact algebraic inverse roundtrip.
        let z1 = blk.forward_one(&z0);
        let z0_rec = blk.inverse_one(&z1);
        for i in 0..z0.len() {
            assert!(
                (z0[i] - z0_rec[i]).abs() < 1e-4_f32,
                "contact inverse mismatch at {i}: {} vs {}",
                z0[i],
                z0_rec[i]
            );
        }

        // Finite-difference Jacobian of (q, p) -> (q_out, p_out) (2n x 2n).
        let two_n = 2 * n;
        let eps = 1e-3_f32;
        let mut jac_qp = vec![0.0_f64; two_n * two_n];
        for col in 0..two_n {
            let mut zp = z0.clone();
            let mut zm = z0.clone();
            zp[col] += eps;
            zm[col] -= eps;
            let fp = blk.forward_one(&zp);
            let fm = blk.forward_one(&zm);
            for row in 0..two_n {
                jac_qp[row * two_n + col] = ((fp[row] as f64) - (fm[row] as f64)) / (2.0_f64 * eps as f64);
            }
        }
        let det_qp = dense_determinant_f64(&jac_qp, two_n);
        let expected_qp = blk.volume_contraction_factor() as f64;
        assert!(
            (det_qp - expected_qp).abs() < 5e-3_f64,
            "contact (q,p) Jacobian det={det_qp:.6} != exp(-n*gamma*dt)={expected_qp:.6}"
        );
        assert!(expected_qp < 0.8_f64, "expected genuine phase-space contraction");

        // Full (2n+1) x (2n+1) Jacobian determinant matches exp(-(n+1)*gamma*dt).
        let sd = 2 * n + 1;
        let mut jac_full = vec![0.0_f64; sd * sd];
        for col in 0..sd {
            let mut zp = z0.clone();
            let mut zm = z0.clone();
            zp[col] += eps;
            zm[col] -= eps;
            let fp = blk.forward_one(&zp);
            let fm = blk.forward_one(&zm);
            for row in 0..sd {
                jac_full[row * sd + col] = ((fp[row] as f64) - (fm[row] as f64)) / (2.0_f64 * eps as f64);
            }
        }
        let det_full = dense_determinant_f64(&jac_full, sd);
        let expected_full = blk.contact_volume_contraction_factor() as f64;
        assert!(
            (det_full - expected_full).abs() < 5e-3_f64,
            "contact full Jacobian det={det_full:.6} != exp(-(n+1)*gamma*dt)={expected_full:.6}"
        );
    }

    #[test]
    fn test_port_hamiltonian_backward_finite_difference() {
        let cfg = PortHamiltonianConfig {
            d_model: 6,
            skew_rank: 3,
            diss_rank: 2,
            port_dim: 2,
            dt: 0.12_f32,
            substeps: 2,
        };
        let mut blk = PortHamiltonianBlock::new(cfg.clone(), 555).unwrap();
        let batch = 3usize;
        let mut rng = SplitMix64::new(888);
        let x = rng.fill_normal(batch * cfg.d_model, 0.9_f32);
        let u = rng.fill_normal(batch * cfg.port_dim, 0.8_f32);
        let dy = rng.fill_normal(batch * cfg.d_model, 0.7_f32);

        let (_y, cache) = blk.forward_batch(&x, Some(&u), batch);
        let (dx, du_opt, grads) = blk.backward_batch(&cache, &dy);
        let du = du_opt.expect("du must be Some when port_dim > 0 and u is Some");

        let eval_loss = |b: &PortHamiltonianBlock, xv: &[f32], uv: &[f32]| -> f64 {
            let (out, _) = b.forward_batch(xv, Some(uv), batch);
            out.iter()
                .zip(dy.iter())
                .map(|(&o, &g)| (o as f64) * (g as f64))
                .sum()
        };

        let eps = 1e-3_f32;

        // 1. Check dx
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&blk, &xp, &u) - eval_loss(&blk, &xm, &u)) / (2.0_f64 * eps as f64);
            let ana = dx[i] as f64;
            assert!(
                (num - ana).abs() < 2e-3_f64,
                "dx[{i}] mismatch: ana={ana:.6} vs num={num:.6}"
            );
        }

        // 2. Check du
        for i in 0..u.len() {
            let mut up = u.clone();
            let mut um = u.clone();
            up[i] += eps;
            um[i] -= eps;
            let num = (eval_loss(&blk, &x, &up) - eval_loss(&blk, &x, &um)) / (2.0_f64 * eps as f64);
            let ana = du[i] as f64;
            assert!(
                (num - ana).abs() < 2e-3_f64,
                "du[{i}] mismatch: ana={ana:.6} vs num={num:.6}"
            );
        }

        // 3. Check all parameter gradients: d_u_j, d_v_j, d_l_r, d_h_raw, d_alpha, d_b.
        macro_rules! check_param_grad {
            ($label:expr, $field:ident, $gvec:expr) => {{
                for i in 0..blk.$field.len() {
                    let orig = blk.$field[i];
                    blk.$field[i] = orig + eps;
                    let lp = eval_loss(&blk, &x, &u);
                    blk.$field[i] = orig - eps;
                    let lm = eval_loss(&blk, &x, &u);
                    blk.$field[i] = orig;
                    let num = (lp - lm) / (2.0_f64 * eps as f64);
                    let ana = $gvec[i] as f64;
                    assert!(
                        (num - ana).abs() < 2e-3_f64,
                        "{}[{i}] mismatch: ana={ana:.6} vs num={num:.6}",
                        $label
                    );
                }
            }};
        }

        check_param_grad!("d_u_j", u_j, grads.d_u_j);
        check_param_grad!("d_v_j", v_j, grads.d_v_j);
        check_param_grad!("d_l_r", l_r, grads.d_l_r);
        check_param_grad!("d_h_raw", h_raw, grads.d_h_raw);
        check_param_grad!("d_alpha", alpha, grads.d_alpha);
        check_param_grad!("d_b", b_port, grads.d_b);
    }

    #[test]
    fn test_port_hamiltonian_stack_sgd_and_serde() {
        let cfg = PortHamiltonianConfig {
            d_model: 8,
            skew_rank: 2,
            diss_rank: 2,
            port_dim: 2,
            dt: 0.08_f32,
            substeps: 2,
        };
        let mut stack = PortHamiltonianStack::new(2, cfg.clone(), 999).unwrap();
        let mut rng = SplitMix64::new(1234);
        let batch = 2usize;
        let x = rng.fill_normal(batch * cfg.d_model, 0.8_f32);
        let u = rng.fill_normal(batch * cfg.port_dim, 0.5_f32);
        let target = rng.fill_normal(batch * cfg.d_model, 0.5_f32);

        let mse = |y: &[f32]| -> f32 {
            y.iter()
                .zip(target.iter())
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f32>()
                / (y.len() as f32)
        };

        let (y0, _) = stack.forward_batch(&x, Some(&u), batch);
        let loss0 = mse(&y0);
        for _ in 0..10 {
            let (y, caches) = stack.forward_batch(&x, Some(&u), batch);
            let dy: Vec<f32> = y
                .iter()
                .zip(target.iter())
                .map(|(&a, &b)| 2.0_f32 * (a - b) / (y.len() as f32))
                .collect();
            let (_dx, _du, grads) = stack.backward_batch(&caches, &dy);
            for (blk, g) in stack.blocks.iter_mut().zip(grads.iter()) {
                g.sgd_step(blk, 0.2_f32);
            }
        }
        let (y1, _) = stack.forward_batch(&x, Some(&u), batch);
        let loss1 = mse(&y1);
        assert!(
            loss1 < loss0,
            "PortHamiltonianStack SGD failed to decrease loss: {loss0} -> {loss1}"
        );

        // Serde JSON roundtrip check.
        let json = serde_json::to_string(&stack).unwrap();
        let decoded: PortHamiltonianStack = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.param_count(), stack.param_count());
        let (y_dec, _) = decoded.forward_batch(&x, Some(&u), batch);
        assert_eq!(y1, y_dec);
    }

    // ========================================================================
    // Empirical A/B Benchmark (System V Port-Hamiltonian & Contact Geometry
    // vs Volume-Preserving SymplecticBlock on Curved 4D Manifold Denoising)
    // Run with:
    //   cargo test --release -p klearu-image --lib benchmark_port_hamiltonian_contact_vs_symplectic_manifold_denoising -- --ignored --nocapture
    // ========================================================================

    struct FlatAdam {
        m: Vec<f32>,
        v: Vec<f32>,
        step: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
    }

    impl FlatAdam {
        fn new(n_params: usize, lr: f32) -> Self {
            Self {
                m: vec![0.0_f32; n_params],
                v: vec![0.0_f32; n_params],
                step: 0,
                lr,
                beta1: 0.9_f32,
                beta2: 0.999_f32,
                eps: 1e-8_f32,
            }
        }

        fn update_slices(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]], lr_scale: f32) {
            self.step += 1;
            let bc1 = 1.0_f32 - self.beta1.powi(self.step as i32);
            let bc2 = 1.0_f32 - self.beta2.powi(self.step as i32);
            let lr = self.lr * lr_scale;

            // Global L2 gradient clip at 5.0 for clean stability across all architectures.
            let mut g_sq = 0.0_f64;
            for g in grads {
                for &v in *g {
                    g_sq += (v as f64) * (v as f64);
                }
            }
            let g_norm = g_sq.sqrt() as f32;
            let clip = if g_norm > 5.0_f32 { 5.0_f32 / g_norm } else { 1.0_f32 };

            let mut off = 0usize;
            for (p, g) in params.iter_mut().zip(grads.iter()) {
                assert_eq!(p.len(), g.len());
                for i in 0..p.len() {
                    let gi = g[i] * clip;
                    self.m[off] = self.beta1 * self.m[off] + (1.0 - self.beta1) * gi;
                    self.v[off] = self.beta2 * self.v[off] + (1.0 - self.beta2) * gi * gi;
                    let mh = self.m[off] / bc1;
                    let vh = self.v[off] / bc2;
                    p[i] -= lr * mh / (vh.sqrt() + self.eps);
                    off += 1;
                }
            }
            assert_eq!(off, self.m.len());
        }
    }

    struct ContactSubstepCache {
        q0: Vec<f32>,
        p0: Vec<f32>,
        s0: f32,
        a0: Vec<f32>,
        p2: Vec<f32>,
        q1: Vec<f32>,
        a1: Vec<f32>,
        p3: Vec<f32>,
        s4: f32,
    }

    struct ContactBlockGrads {
        d_gamma_raw: f32,
        d_k_quad: Vec<f32>,
        d_w_v: Vec<f32>,
        d_b_v: Vec<f32>,
    }

    impl ContactBlockGrads {
        fn zeros_for(blk: &ContactHamiltonianBlock) -> Self {
            Self {
                d_gamma_raw: 0.0,
                d_k_quad: vec![0.0; blk.k_quad.len()],
                d_w_v: vec![0.0; blk.w_v.len()],
                d_b_v: vec![0.0; blk.b_v.len()],
            }
        }
    }

    fn contact_pot_grad_with_act(blk: &ContactHamiltonianBlock, q: &[f32]) -> (f32, Vec<f32>, Vec<f32>) {
        let n = blk.n;
        let m = blk.hidden_dim;
        let mut v = 0.0_f64;
        let mut g = vec![0.0_f64; n];
        let mut act = vec![0.0_f32; m];
        for i in 0..n {
            let qi = q[i] as f64;
            let ki = blk.k_quad[i] as f64;
            v += 0.5 * ki * qi * qi;
            g[i] = ki * qi;
        }
        for j in 0..m {
            let mut z = blk.b_v[j] as f64;
            let row = j * n;
            for i in 0..n {
                z += (blk.w_v[row + i] as f64) * (q[i] as f64);
            }
            v += ln_cosh_f32(z as f32) as f64;
            let a = z.tanh();
            act[j] = a as f32;
            for i in 0..n {
                g[i] += (blk.w_v[row + i] as f64) * a;
            }
        }
        (v as f32, g.into_iter().map(|x| x as f32).collect(), act)
    }

    fn contact_forward_one_cached(
        blk: &ContactHamiltonianBlock,
        state: &[f32],
    ) -> (Vec<f32>, Vec<ContactSubstepCache>) {
        let n = blk.n;
        let substeps = blk.substeps.max(1);
        let h = blk.dt / (substeps as f32);
        let half_h = 0.5_f32 * h;
        let decay = (-blk.gamma() * half_h).exp();

        let mut q = state[..n].to_vec();
        let mut p = state[n..2 * n].to_vec();
        let mut s = state[2 * n];
        let mut caches = Vec::with_capacity(substeps);

        for _ in 0..substeps {
            let q0 = q.clone();
            let p0 = p.clone();
            let s0 = s;

            // 1. Phi_C^{h/2}
            for pi in p.iter_mut() {
                *pi *= decay;
            }
            s *= decay;

            // 2. Phi_B^{h/2}
            let (v0, g0, a0) = contact_pot_grad_with_act(blk, &q);
            for i in 0..n {
                p[i] -= half_h * g0[i];
            }
            s -= half_h * v0;
            let p2 = p.clone();

            // 3. Phi_A^h
            let mut p_sq = 0.0_f64;
            for i in 0..n {
                q[i] += h * p[i];
                p_sq += (p[i] as f64) * (p[i] as f64);
            }
            s += (0.5_f64 * (h as f64) * p_sq) as f32;
            let q1 = q.clone();

            // 4. Phi_B^{h/2}
            let (v1, g1, a1) = contact_pot_grad_with_act(blk, &q);
            for i in 0..n {
                p[i] -= half_h * g1[i];
            }
            s -= half_h * v1;
            let p3 = p.clone();
            let s4 = s;

            // 5. Phi_C^{h/2}
            for pi in p.iter_mut() {
                *pi *= decay;
            }
            s *= decay;

            caches.push(ContactSubstepCache {
                q0,
                p0,
                s0,
                a0,
                p2,
                q1,
                a1,
                p3,
                s4,
            });
        }
        let mut out = Vec::with_capacity(2 * n + 1);
        out.extend_from_slice(&q);
        out.extend_from_slice(&p);
        out.push(s);
        (out, caches)
    }

    fn contact_pot_grad_backward(
        blk: &ContactHamiltonianBlock,
        q: &[f32],
        act: &[f32],
        dv: f32,
        dg: &[f32],
        dq: &mut [f32],
        grads: &mut ContactBlockGrads,
    ) {
        let n = blk.n;
        let m = blk.hidden_dim;
        for i in 0..n {
            grads.d_k_quad[i] += dv * 0.5_f32 * q[i] * q[i] + dg[i] * q[i];
            dq[i] += dv * blk.k_quad[i] * q[i] + dg[i] * blk.k_quad[i];
        }
        for j in 0..m {
            let row = j * n;
            let aj = act[j];
            let mut d_aj = 0.0_f32;
            for i in 0..n {
                d_aj += dg[i] * blk.w_v[row + i];
                grads.d_w_v[row + i] += aj * dg[i];
            }
            let dz = dv * aj + d_aj * (1.0_f32 - aj * aj);
            grads.d_b_v[j] += dz;
            for i in 0..n {
                dq[i] += dz * blk.w_v[row + i];
                grads.d_w_v[row + i] += dz * q[i];
            }
        }
    }

    fn contact_backward_one(
        blk: &ContactHamiltonianBlock,
        caches: &[ContactSubstepCache],
        d_out: &[f32],
        grads: &mut ContactBlockGrads,
    ) -> Vec<f32> {
        let n = blk.n;
        let substeps = caches.len().max(1);
        let h = blk.dt / (substeps as f32);
        let half_h = 0.5_f32 * h;
        let decay = (-blk.gamma() * half_h).exp();
        let d_gamma_d_raw = sigmoid_f32(blk.gamma_raw);

        let mut dq = d_out[..n].to_vec();
        let mut dp = d_out[n..2 * n].to_vec();
        let mut ds = d_out[2 * n];
        let mut dg = vec![0.0_f32; n];
        let mut d_decay = 0.0_f64;

        for c in caches.iter().rev() {
            // Reverse 5. Phi_C^{h/2}
            for i in 0..n {
                d_decay += (dp[i] as f64) * (c.p3[i] as f64);
                dp[i] *= decay;
            }
            d_decay += (ds as f64) * (c.s4 as f64);
            ds *= decay;

            // Reverse 4. Phi_B^{h/2}
            for i in 0..n {
                dg[i] = -half_h * dp[i];
            }
            let dv1 = -half_h * ds;
            contact_pot_grad_backward(blk, &c.q1, &c.a1, dv1, &dg, &mut dq, grads);

            // Reverse 3. Phi_A^h
            for i in 0..n {
                dp[i] += h * dq[i] + ds * h * c.p2[i];
            }

            // Reverse 2. Phi_B^{h/2}
            for i in 0..n {
                dg[i] = -half_h * dp[i];
            }
            let dv0 = -half_h * ds;
            contact_pot_grad_backward(blk, &c.q0, &c.a0, dv0, &dg, &mut dq, grads);

            // Reverse 1. Phi_C^{h/2}
            for i in 0..n {
                d_decay += (dp[i] as f64) * (c.p0[i] as f64);
                dp[i] *= decay;
            }
            d_decay += (ds as f64) * (c.s0 as f64);
            ds *= decay;
        }

        grads.d_gamma_raw += (d_decay * (decay as f64) * (-half_h as f64) * (d_gamma_d_raw as f64)) as f32;

        let mut d_in = Vec::with_capacity(2 * n + 1);
        d_in.extend_from_slice(&dq);
        d_in.extend_from_slice(&dp);
        d_in.push(ds);
        d_in
    }

    #[test]
    #[ignore]
    fn benchmark_port_hamiltonian_contact_vs_symplectic_manifold_denoising() {
        use std::time::Instant;
        use crate::exotic_arch::SymplecticStack;

        // 0. Finite-difference verification of the ContactHamiltonianBlock analytical backward helper.
        {
            let mut blk = ContactHamiltonianBlock::new(4, 6, 0.4, 2, 0.6, 42);
            let mut rng = SplitMix64::new(10101);
            let st = rng.fill_normal(9, 0.8);
            let dy = rng.fill_normal(9, 0.7);
            let (_y, c) = contact_forward_one_cached(&blk, &st);
            let mut g = ContactBlockGrads::zeros_for(&blk);
            let dx = contact_backward_one(&blk, &c, &dy, &mut g);
            let eval = |b: &ContactHamiltonianBlock, s: &[f32]| -> f64 {
                let y = b.forward_one(s);
                y.iter().zip(dy.iter()).map(|(&a, &d)| (a as f64) * (d as f64)).sum()
            };
            let eps = 1e-3_f32;
            for i in 0..st.len() {
                let mut sp = st.clone();
                let mut sm = st.clone();
                sp[i] += eps;
                sm[i] -= eps;
                let num = (eval(&blk, &sp) - eval(&blk, &sm)) / (2.0 * eps as f64);
                assert!((num - dx[i] as f64).abs() < 2e-3, "contact dx[{i}] mismatch: {num} vs {}", dx[i]);
            }
            {
                let orig = blk.gamma_raw;
                blk.gamma_raw = orig + eps;
                let lp = eval(&blk, &st);
                blk.gamma_raw = orig - eps;
                let lm = eval(&blk, &st);
                blk.gamma_raw = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                assert!((num - g.d_gamma_raw as f64).abs() < 2e-3, "contact d_gamma_raw mismatch: {num} vs {}", g.d_gamma_raw);
            }
            for i in 0..blk.k_quad.len() {
                let orig = blk.k_quad[i];
                blk.k_quad[i] = orig + eps;
                let lp = eval(&blk, &st);
                blk.k_quad[i] = orig - eps;
                let lm = eval(&blk, &st);
                blk.k_quad[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                assert!((num - g.d_k_quad[i] as f64).abs() < 2e-3, "contact d_k_quad[{i}] mismatch");
            }
            for i in 0..blk.w_v.len() {
                let orig = blk.w_v[i];
                blk.w_v[i] = orig + eps;
                let lp = eval(&blk, &st);
                blk.w_v[i] = orig - eps;
                let lm = eval(&blk, &st);
                blk.w_v[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                assert!((num - g.d_w_v[i] as f64).abs() < 2e-3, "contact d_w_v[{i}] mismatch");
            }
            for i in 0..blk.b_v.len() {
                let orig = blk.b_v[i];
                blk.b_v[i] = orig + eps;
                let lp = eval(&blk, &st);
                blk.b_v[i] = orig - eps;
                let lm = eval(&blk, &st);
                blk.b_v[i] = orig;
                let num = (lp - lm) / (2.0 * eps as f64);
                assert!((num - g.d_b_v[i] as f64).abs() < 2e-3, "contact d_b_v[{i}] mismatch");
            }
        }

        // 1. Construct a deterministic random orthonormal basis Q ∈ O(32) via Modified Gram-Schmidt:
        //    - U     = Q[:, 0..4]   (4D curved manifold embedding subspace)
        //    - U_perp = Q[:, 4..32] (28D exact orthogonal noise complement)
        const D: usize = 32;
        const MANIFOLD_DIM: usize = 4;
        const NOISE_DIM: usize = D - MANIFOLD_DIM; // 28
        const SIGMA: f32 = 0.6_f32;

        let mut rng = SplitMix64::new(2026_0515);
        let mut basis = vec![vec![0.0_f64; D]; D];
        for col in 0..D {
            for r in 0..D {
                basis[col][r] = rng.next_normal() as f64;
            }
            for prev in 0..col {
                let dot: f64 = (0..D).map(|r| basis[col][r] * basis[prev][r]).sum();
                for r in 0..D {
                    basis[col][r] -= dot * basis[prev][r];
                }
            }
            let norm = basis[col].iter().map(|v| v * v).sum::<f64>().sqrt();
            for r in 0..D {
                basis[col][r] /= norm;
            }
        }
        // Verify exact orthonormality of U and U_perp.
        for i in 0..D {
            for j in 0..D {
                let dot: f64 = (0..D).map(|r| basis[i][r] * basis[j][r]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-10);
            }
        }

        // Generate curved 4D manifold data embedded in R^32 with ||x_clean|| ~ 1.0:
        //   4 curved harmonic lobes/clusters on a warped S^3 inside U (spanning all 4D nonlinearly),
        //   paired with 4D one-hot class condition for the class-conditioned port test.
        let sample_dataset = |n_samples: usize, seed: u64| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut drng = SplitMix64::new(seed);
            let mut x_clean = vec![0.0_f32; n_samples * D];
            let mut x_in = vec![0.0_f32; n_samples * D];
            let mut cond4 = vec![0.0_f32; n_samples * 4];

            for s in 0..n_samples {
                let cls = s % 4;
                cond4[s * 4 + cls] = 1.0_f32;

                // Continuous curved 4D surface parameterization: warped hyperspherical coordinates
                // concentrated around 4 curved quadrants so all 4 coordinates are nonlinearly coupled.
                let phi = (cls as f64) * 0.5 * std::f64::consts::PI + 0.55 * (drng.next_f64_open01() - 0.5) * std::f64::consts::PI;
                let theta = (drng.next_f64_open01() - 0.5) * std::f64::consts::PI;
                let psi = 0.7 * (phi * 2.0).sin() + 0.35 * (drng.next_normal() as f64);
                let r_warp = 1.0 + 0.12 * (3.0 * phi + theta).cos();

                let raw4 = [
                    phi.cos() * theta.cos(),
                    phi.sin() * theta.cos(),
                    theta.sin() * psi.cos(),
                    theta.sin() * psi.sin() + 0.25 * (phi * 2.0).cos(),
                ];
                let norm4 = raw4.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                let z4: [f64; 4] = [
                    r_warp * raw4[0] / norm4,
                    r_warp * raw4[1] / norm4,
                    r_warp * raw4[2] / norm4,
                    r_warp * raw4[3] / norm4,
                ];

                let base = s * D;
                for r in 0..D {
                    let mut val = 0.0_f64;
                    for k in 0..MANIFOLD_DIM {
                        val += basis[k][r] * z4[k];
                    }
                    let clean_r = val as f32;
                    x_clean[base + r] = clean_r;
                    x_in[base + r] = clean_r + SIGMA * drng.next_normal();
                }
            }
            (x_clean, x_in, cond4)
        };

        let n_train = 512usize;
        let n_test = 256usize;
        let (tr_clean, tr_in, tr_cond4) = sample_dataset(n_train, 1111);
        let (te_clean, te_in, te_cond4) = sample_dataset(n_test, 2222);

        struct DenoiseMetrics {
            total_mse: f32,
            on_manifold_mse: f32,
            off_manifold_mse: f32,
            off_manifold_rms_norm: f32,
            off_manifold_std: f32,
        }

        let eval_metrics = |pred: &[f32], clean: &[f32], n: usize| -> DenoiseMetrics {
            let mut tot_sq = 0.0_f64;
            let mut on_sq = 0.0_f64;
            let mut off_sq = 0.0_f64;
            let mut off_coords = Vec::with_capacity(n * NOISE_DIM);

            for s in 0..n {
                let p = &pred[s * D..(s + 1) * D];
                let c = &clean[s * D..(s + 1) * D];
                for r in 0..D {
                    let diff = (p[r] - c[r]) as f64;
                    tot_sq += diff * diff;
                }
                for k in 0..MANIFOLD_DIM {
                    let mut proj_diff = 0.0_f64;
                    for r in 0..D {
                        proj_diff += basis[k][r] * ((p[r] - c[r]) as f64);
                    }
                    on_sq += proj_diff * proj_diff;
                }
                for k in MANIFOLD_DIM..D {
                    let mut proj_p = 0.0_f64;
                    for r in 0..D {
                        proj_p += basis[k][r] * (p[r] as f64);
                    }
                    off_sq += proj_p * proj_p;
                    off_coords.push(proj_p);
                }
            }
            let mean_off: f64 = off_coords.iter().sum::<f64>() / (off_coords.len() as f64);
            let var_off: f64 = off_coords
                .iter()
                .map(|&v| (v - mean_off).powi(2))
                .sum::<f64>()
                / (off_coords.len() as f64);
            DenoiseMetrics {
                total_mse: (tot_sq / ((n * D) as f64)) as f32,
                on_manifold_mse: (on_sq / ((n * MANIFOLD_DIM) as f64)) as f32,
                off_manifold_mse: (off_sq / ((n * NOISE_DIM) as f64)) as f32,
                off_manifold_rms_norm: (off_sq / (n as f64)).sqrt() as f32,
                off_manifold_std: var_off.sqrt() as f32,
            }
        };

        let fd_jacobian_abs_det = |f: &dyn Fn(&[f32]) -> Vec<f32>, x0: &[f32]| -> f64 {
            let eps = 1e-3_f32;
            let mut jac = vec![0.0_f64; D * D];
            for col in 0..D {
                let mut xp = x0.to_vec();
                let mut xm = x0.to_vec();
                xp[col] += eps;
                xm[col] -= eps;
                let fp = f(&xp);
                let fm = f(&xm);
                for row in 0..D {
                    jac[row * D + col] = ((fp[row] as f64) - (fm[row] as f64)) / (2.0 * eps as f64);
                }
            }
            dense_determinant_f64(&jac, D).abs()
        };

        let init_input_metrics = eval_metrics(&te_in, &te_clean, n_test);
        let clean_rms_norm: f64 = (0..n_test)
            .map(|s| {
                te_clean[s * D..(s + 1) * D]
                    .iter()
                    .map(|&v| (v as f64).powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / (n_test as f64);
        let clean_rms_norm = clean_rms_norm.sqrt();

        let steps = 600usize;
        let batch_size = 64usize;
        let jac_probe = &te_in[..D];

        println!("\n================================================================================");
        println!("EXPERIMENT 1B: System V (Port-Hamiltonian & Contact Geometry) vs SymplecticBlock");
        println!(
            "Task: Curved 4D manifold (||x_clean||_rms={clean_rms_norm:.3}) in R^32 + Gaussian noise (sigma={SIGMA:.2})"
        );
        println!(
            "Noisy input baseline: total_MSE={:.4} | on_4D_MSE={:.4} | off_28D_MSE={:.4} | off_28D_norm={:.3} | off_std={:.4}",
            init_input_metrics.total_mse,
            init_input_metrics.on_manifold_mse,
            init_input_metrics.off_manifold_mse,
            init_input_metrics.off_manifold_rms_norm,
            init_input_metrics.off_manifold_std,
        );
        println!("Train: {n_train} pairs, Test: {n_test} pairs | Adam ({steps} steps, batch={batch_size}, cosine LR)");
        println!("================================================================================\n");

        // --------------------------------------------------------------------
        // Model 1: SymplecticStack (L=4, dim=32, hidden=32, dt=0.25 -> 4,352 params)
        // --------------------------------------------------------------------
        let mut symp = SymplecticStack::new(4, D, 32, 0.25_f32, 1001);
        let symp_params: usize = symp
            .blocks
            .iter()
            .map(|b| b.w_v.len() + b.b_v.len() + b.w_t.len() + b.b_t.len())
            .sum();
        let symp_y0 = symp.forward_final_only(&te_in, n_test);
        let symp_m0 = eval_metrics(&symp_y0, &te_clean, n_test);
        let symp_det0 = fd_jacobian_abs_det(&|x| symp.forward_final_only(x, 1), jac_probe);
        // Mean Hamiltonian energy conservation |H(x_out) - H(x_in)| on block 0 before training
        let symp_h0_in: f32 = symp.blocks[0].hamiltonian(&te_in, n_test).iter().sum::<f32>() / n_test as f32;
        let mut symp_b0_out = vec![0.0_f32; n_test * D];
        symp.blocks[0].forward_step(&te_in, n_test, &mut symp_b0_out);
        let symp_h0_out: f32 = symp.blocks[0].hamiltonian(&symp_b0_out, n_test).iter().sum::<f32>() / n_test as f32;
        let symp_dh0 = symp_h0_out - symp_h0_in;

        let mut symp_opt = FlatAdam::new(symp_params, 1.5e-2_f32);
        let t_symp = Instant::now();
        for step in 0..steps {
            let start = (step * batch_size) % n_train;
            let mut bx = vec![0.0_f32; batch_size * D];
            let mut bt = vec![0.0_f32; batch_size * D];
            for b in 0..batch_size {
                let idx = (start + b) % n_train;
                bx[b * D..(b + 1) * D].copy_from_slice(&tr_in[idx * D..(idx + 1) * D]);
                bt[b * D..(b + 1) * D].copy_from_slice(&tr_clean[idx * D..(idx + 1) * D]);
            }
            let y = symp.forward_final_only(&bx, batch_size);
            let inv_n = 2.0_f32 / (y.len() as f32);
            let dy: Vec<f32> = y.iter().zip(bt.iter()).map(|(&a, &b)| inv_n * (a - b)).collect();
            let (_dx, grads) = symp.backward_o1_memory(&y, &dy, batch_size);
            let lr_scale = 0.5_f32 * (1.0_f32 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
            let mut p_refs: Vec<&mut [f32]> = Vec::new();
            let mut g_refs: Vec<&[f32]> = Vec::new();
            for (blk, g) in symp.blocks.iter_mut().zip(grads.iter()) {
                p_refs.push(&mut blk.w_v);
                p_refs.push(&mut blk.b_v);
                p_refs.push(&mut blk.w_t);
                p_refs.push(&mut blk.b_t);
                g_refs.push(&g.dw_v);
                g_refs.push(&g.db_v);
                g_refs.push(&g.dw_t);
                g_refs.push(&g.db_t);
            }
            symp_opt.update_slices(&mut p_refs, &g_refs, lr_scale.max(0.05));
        }
        let symp_ms_step = (t_symp.elapsed().as_secs_f64() * 1000.0) / (steps as f64);
        let t_symp_inf = Instant::now();
        let symp_y1 = symp.forward_final_only(&te_in, n_test);
        let symp_us_samp = (t_symp_inf.elapsed().as_secs_f64() * 1e6) / (n_test as f64);
        let symp_m1 = eval_metrics(&symp_y1, &te_clean, n_test);
        let symp_det1 = fd_jacobian_abs_det(&|x| symp.forward_final_only(x, 1), jac_probe);
        let symp_h1_in: f32 = symp.blocks[0].hamiltonian(&te_in, n_test).iter().sum::<f32>() / n_test as f32;
        symp.blocks[0].forward_step(&te_in, n_test, &mut symp_b0_out);
        let symp_h1_out: f32 = symp.blocks[0].hamiltonian(&symp_b0_out, n_test).iter().sum::<f32>() / n_test as f32;
        let symp_dh1 = symp_h1_out - symp_h1_in;

        // Helper for PortHamiltonianStack training + passivity diagnostics.
        let run_ph = |label: &'static str,
                      num_layers: usize,
                      cfg: PortHamiltonianConfig,
                      tr_u: Option<&[f32]>,
                      te_u: Option<&[f32]>,
                      lr: f32,
                      seed: u64| {
            let mut stack = PortHamiltonianStack::new(num_layers, cfg.clone(), seed).unwrap();
            let n_params = stack.param_count();
            let pm = cfg.port_dim;

            let ph_passivity = |st: &PortHamiltonianStack, x_all: &[f32], u_all: Option<&[f32]>| -> (f32, f32, f32, f32) {
                let mut cur = x_all.to_vec();
                let mut dh_dt_sum = 0.0_f64;
                let mut diss_sum = 0.0_f64;
                let mut sup_sum = 0.0_f64;
                let mut delta_h_sum = 0.0_f64;
                let count = (st.blocks.len() * n_test) as f64;
                for blk in &st.blocks {
                    let (next, _) = blk.forward_batch(&cur, u_all, n_test);
                    for s in 0..n_test {
                        let xs = &cur[s * D..(s + 1) * D];
                        let ns = &next[s * D..(s + 1) * D];
                        let us = u_all.map(|u| &u[s * pm..(s + 1) * pm]);
                        let (dh, dis, sup) = blk.energy_rate(xs, us);
                        dh_dt_sum += dh as f64;
                        diss_sum += dis as f64;
                        sup_sum += sup as f64;
                        delta_h_sum += (blk.energy(ns) - blk.energy(xs)) as f64;
                    }
                    cur = next;
                }
                (
                    (dh_dt_sum / count) as f32,
                    (diss_sum / count) as f32,
                    (sup_sum / count) as f32,
                    (delta_h_sum / count) as f32,
                )
            };

            let (y0, _) = stack.forward_batch(&te_in, te_u, n_test);
            let m0 = eval_metrics(&y0, &te_clean, n_test);
            let pass0 = ph_passivity(&stack, &te_in, te_u);
            let u_probe = te_u.map(|u| u[..pm].to_vec());
            let det0 = fd_jacobian_abs_det(
                &|x| stack.forward_batch(x, u_probe.as_deref(), 1).0,
                jac_probe,
            );

            let mut opt = FlatAdam::new(n_params, lr);
            let t0 = Instant::now();
            for step in 0..steps {
                let start = (step * batch_size) % n_train;
                let mut bx = vec![0.0_f32; batch_size * D];
                let mut bt = vec![0.0_f32; batch_size * D];
                let mut bu = tr_u.map(|_| vec![0.0_f32; batch_size * pm]);
                for b in 0..batch_size {
                    let idx = (start + b) % n_train;
                    bx[b * D..(b + 1) * D].copy_from_slice(&tr_in[idx * D..(idx + 1) * D]);
                    bt[b * D..(b + 1) * D].copy_from_slice(&tr_clean[idx * D..(idx + 1) * D]);
                    if let (Some(src_u), Some(ref mut dst_u)) = (tr_u, &mut bu) {
                        dst_u[b * pm..(b + 1) * pm].copy_from_slice(&src_u[idx * pm..(idx + 1) * pm]);
                    }
                }
                let (y, caches) = stack.forward_batch(&bx, bu.as_deref(), batch_size);
                let inv_n = 2.0_f32 / (y.len() as f32);
                let dy: Vec<f32> = y.iter().zip(bt.iter()).map(|(&a, &b)| inv_n * (a - b)).collect();
                let (_dx, _du, grads) = stack.backward_batch(&caches, &dy);
                let lr_scale = 0.5_f32 * (1.0_f32 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
                let mut p_refs: Vec<&mut [f32]> = Vec::new();
                let mut g_refs: Vec<&[f32]> = Vec::new();
                for (blk, g) in stack.blocks.iter_mut().zip(grads.iter()) {
                    p_refs.push(&mut blk.u_j);
                    p_refs.push(&mut blk.v_j);
                    p_refs.push(&mut blk.l_r);
                    p_refs.push(&mut blk.h_raw);
                    p_refs.push(&mut blk.alpha);
                    p_refs.push(&mut blk.b_port);
                    g_refs.push(&g.d_u_j);
                    g_refs.push(&g.d_v_j);
                    g_refs.push(&g.d_l_r);
                    g_refs.push(&g.d_h_raw);
                    g_refs.push(&g.d_alpha);
                    g_refs.push(&g.d_b);
                }
                opt.update_slices(&mut p_refs, &g_refs, lr_scale.max(0.05));
            }
            let ms_step = (t0.elapsed().as_secs_f64() * 1000.0) / (steps as f64);

            let t_inf = Instant::now();
            let (y1, _) = stack.forward_batch(&te_in, te_u, n_test);
            let us_samp = (t_inf.elapsed().as_secs_f64() * 1e6) / (n_test as f64);
            let m1 = eval_metrics(&y1, &te_clean, n_test);
            let pass1 = ph_passivity(&stack, &te_in, te_u);
            let det1 = fd_jacobian_abs_det(
                &|x| stack.forward_batch(x, u_probe.as_deref(), 1).0,
                jac_probe,
            );
            (label, n_params, m0, m1, det0, det1, pass0, pass1, ms_step, us_samp)
        };

        // Model 2: PortHamiltonianStack (autonomous u = 0, L=4, rs=8, rd=16, port=0 -> 4,352 params)
        let ph_auto = run_ph(
            "2. PortHamiltonianStack (auto u=0)",
            4,
            PortHamiltonianConfig {
                d_model: D,
                skew_rank: 8,
                diss_rank: 16,
                port_dim: 0,
                dt: 0.35,
                substeps: 4,
            },
            None,
            None,
            1.5e-2,
            2002,
        );

        // Model 3a: PortHamiltonianStack (anchor port u = x_in, L=2, rs=8, rd=16, port=32 -> 4,224 params)
        let ph_anchor = run_ph(
            "3a. PortHamiltonianStack (port u=x_in)",
            2,
            PortHamiltonianConfig {
                d_model: D,
                skew_rank: 8,
                diss_rank: 16,
                port_dim: D,
                dt: 0.70,
                substeps: 4,
            },
            Some(&tr_in),
            Some(&te_in),
            1.5e-2,
            3003,
        );

        // Model 3b: PortHamiltonianStack (class/mode cond port u ∈ R^4, L=4, rs=8, rd=12, port=4 -> 4,352 params)
        let ph_cond = run_ph(
            "3b. PortHamiltonianStack (port u=cls4)",
            4,
            PortHamiltonianConfig {
                d_model: D,
                skew_rank: 8,
                diss_rank: 12,
                port_dim: 4,
                dt: 0.35,
                substeps: 4,
            },
            Some(&tr_cond4),
            Some(&te_cond4),
            1.5e-2,
            3033,
        );

        // --------------------------------------------------------------------
        // Model 4: ContactHamiltonianBlock stack (L=4, n=16, odd-dim 33, hidden=63 -> 4,352 params)
        // --------------------------------------------------------------------
        let mut contact_blocks: Vec<ContactHamiltonianBlock> = (0..4)
            .map(|l| ContactHamiltonianBlock::new(16, 63, 0.50_f32, 2, 0.50_f32, 4004 + l as u64 * 17))
            .collect();
        let contact_params: usize = contact_blocks
            .iter()
            .map(|b| 1 + b.k_quad.len() + b.w_v.len() + b.b_v.len())
            .sum();

        let contact_eval_forward = |blks: &[ContactHamiltonianBlock], x: &[f32], n: usize| -> Vec<f32> {
            let mut out = vec![0.0_f32; n * D];
            for s in 0..n {
                let mut st = Vec::with_capacity(D + 1);
                st.extend_from_slice(&x[s * D..(s + 1) * D]);
                st.push(0.0_f32);
                for blk in blks {
                    st = blk.forward_one(&st);
                }
                out[s * D..(s + 1) * D].copy_from_slice(&st[..D]);
            }
            out
        };

        let contact_mech_dissipation = |blks: &[ContactHamiltonianBlock], x: &[f32], n: usize| -> (f32, f32) {
            // Instantaneous mechanical energy rate dE_mech/dt = -gamma * ||p||^2 <= 0,
            // and exact per-block delta E_mech = E_mech(out) - E_mech(in).
            let mut cur: Vec<Vec<f32>> = (0..n)
                .map(|s| {
                    let mut st = Vec::with_capacity(D + 1);
                    st.extend_from_slice(&x[s * D..(s + 1) * D]);
                    st.push(0.0_f32);
                    st
                })
                .collect();
            let mut de_dt_sum = 0.0_f64;
            let mut delta_e_sum = 0.0_f64;
            let count = (blks.len() * n) as f64;
            for blk in blks {
                let g = blk.gamma() as f64;
                for st in cur.iter_mut() {
                    let q0 = &st[..16];
                    let p0 = &st[16..32];
                    let p0_sq: f64 = p0.iter().map(|&v| (v as f64).powi(2)).sum();
                    let e0 = 0.5 * p0_sq + (blk.potential(q0) as f64);
                    de_dt_sum += -g * p0_sq;
                    let next = blk.forward_one(st);
                    let q1 = &next[..16];
                    let p1 = &next[16..32];
                    let p1_sq: f64 = p1.iter().map(|&v| (v as f64).powi(2)).sum();
                    let e1 = 0.5 * p1_sq + (blk.potential(q1) as f64);
                    delta_e_sum += e1 - e0;
                    *st = next;
                }
            }
            ((de_dt_sum / count) as f32, (delta_e_sum / count) as f32)
        };

        let contact_analytical_vol = |blks: &[ContactHamiltonianBlock]| -> f64 {
            blks.iter()
                .map(|b| (-(b.n as f64) * (b.gamma() as f64) * (b.dt as f64)).exp())
                .product()
        };

        let c_y0 = contact_eval_forward(&contact_blocks, &te_in, n_test);
        let c_m0 = eval_metrics(&c_y0, &te_clean, n_test);
        let c_det0 = fd_jacobian_abs_det(&|x| contact_eval_forward(&contact_blocks, x, 1), jac_probe);
        let c_ana_vol0 = contact_analytical_vol(&contact_blocks);
        let (c_dedt0, c_de0) = contact_mech_dissipation(&contact_blocks, &te_in, n_test);
        let c_gammas0: Vec<f32> = contact_blocks.iter().map(|b| b.gamma()).collect();

        let mut c_opt = FlatAdam::new(contact_params, 1.5e-2_f32);
        let t_contact = Instant::now();
        for step in 0..steps {
            let start = (step * batch_size) % n_train;
            let mut acc_grads: Vec<ContactBlockGrads> = contact_blocks
                .iter()
                .map(ContactBlockGrads::zeros_for)
                .collect();
            let inv_n = 2.0_f32 / ((batch_size * D) as f32);

            for b in 0..batch_size {
                let idx = (start + b) % n_train;
                let mut st = Vec::with_capacity(D + 1);
                st.extend_from_slice(&tr_in[idx * D..(idx + 1) * D]);
                st.push(0.0_f32);
                let mut layer_caches = Vec::with_capacity(contact_blocks.len());
                for blk in &contact_blocks {
                    let (next, c) = contact_forward_one_cached(blk, &st);
                    layer_caches.push(c);
                    st = next;
                }
                let tgt = &tr_clean[idx * D..(idx + 1) * D];
                let mut d_curr = vec![0.0_f32; D + 1];
                for r in 0..D {
                    d_curr[r] = inv_n * (st[r] - tgt[r]);
                }
                for l in (0..contact_blocks.len()).rev() {
                    d_curr = contact_backward_one(
                        &contact_blocks[l],
                        &layer_caches[l],
                        &d_curr,
                        &mut acc_grads[l],
                    );
                }
            }

            let lr_scale = 0.5_f32 * (1.0_f32 + (std::f32::consts::PI * (step as f32) / (steps as f32)).cos());
            let mut gamma_slices: Vec<[f32; 1]> = contact_blocks.iter().map(|b| [b.gamma_raw]).collect();
            let gamma_grad_slices: Vec<[f32; 1]> = acc_grads.iter().map(|g| [g.d_gamma_raw]).collect();
            {
                let mut p_refs: Vec<&mut [f32]> = Vec::new();
                let mut g_refs: Vec<&[f32]> = Vec::new();
                for ((blk, gs), (g, ggs)) in contact_blocks
                    .iter_mut()
                    .zip(gamma_slices.iter_mut())
                    .zip(acc_grads.iter().zip(gamma_grad_slices.iter()))
                {
                    p_refs.push(&mut gs[..]);
                    p_refs.push(&mut blk.k_quad);
                    p_refs.push(&mut blk.w_v);
                    p_refs.push(&mut blk.b_v);
                    g_refs.push(&ggs[..]);
                    g_refs.push(&g.d_k_quad);
                    g_refs.push(&g.d_w_v);
                    g_refs.push(&g.d_b_v);
                }
                c_opt.update_slices(&mut p_refs, &g_refs, lr_scale.max(0.05));
            }
            for (blk, gs) in contact_blocks.iter_mut().zip(gamma_slices.iter()) {
                blk.gamma_raw = gs[0];
                for k in blk.k_quad.iter_mut() {
                    *k = k.max(1e-4_f32);
                }
            }
        }
        let c_ms_step = (t_contact.elapsed().as_secs_f64() * 1000.0) / (steps as f64);

        let t_c_inf = Instant::now();
        let c_y1 = contact_eval_forward(&contact_blocks, &te_in, n_test);
        let c_us_samp = (t_c_inf.elapsed().as_secs_f64() * 1e6) / (n_test as f64);
        let c_m1 = eval_metrics(&c_y1, &te_clean, n_test);
        let c_det1 = fd_jacobian_abs_det(&|x| contact_eval_forward(&contact_blocks, x, 1), jac_probe);
        let c_ana_vol1 = contact_analytical_vol(&contact_blocks);
        let (c_dedt1, c_de1) = contact_mech_dissipation(&contact_blocks, &te_in, n_test);
        let c_gammas1: Vec<f32> = contact_blocks.iter().map(|b| b.gamma()).collect();

        // Print comprehensive structured summary tables.
        println!(
            "{:<40} | {:>6} | {:>13} | {:>8} | {:>8} | {:>9} | {:>9} | {:>12} | {:>7} | {:>7}",
            "Architecture",
            "Params",
            "MSE (0 -> F)",
            "On4D MSE",
            "Off28MSE",
            "Off28Norm",
            "StdRatio",
            "|det J| (F)",
            "ms/stp",
            "us/smp"
        );
        println!("{}", "-".repeat(144));
        let print_row = |name: &str, params: usize, m0: &DenoiseMetrics, m1: &DenoiseMetrics, det1: f64, ms: f64, us: f64| {
            let std_ratio = m1.off_manifold_std / init_input_metrics.off_manifold_std;
            println!(
                "{:<40} | {:>6} | {:.4}->{:.4} | {:>8.4} | {:>8.4} | {:>9.4} | {:>9.4} | {:>12.4e} | {:>7.2} | {:>7.1}",
                name,
                params,
                m0.total_mse,
                m1.total_mse,
                m1.on_manifold_mse,
                m1.off_manifold_mse,
                m1.off_manifold_rms_norm,
                std_ratio,
                det1,
                ms,
                us,
            );
        };
        print_row("1. SymplecticStack (det J = 1)", symp_params, &symp_m0, &symp_m1, symp_det1, symp_ms_step, symp_us_samp);
        print_row(ph_auto.0, ph_auto.1, &ph_auto.2, &ph_auto.3, ph_auto.5, ph_auto.8, ph_auto.9);
        print_row(ph_anchor.0, ph_anchor.1, &ph_anchor.2, &ph_anchor.3, ph_anchor.5, ph_anchor.8, ph_anchor.9);
        print_row(ph_cond.0, ph_cond.1, &ph_cond.2, &ph_cond.3, ph_cond.5, ph_cond.8, ph_cond.9);
        print_row("4. ContactHamiltonianBlock stack (33D)", contact_params, &c_m0, &c_m1, c_det1, c_ms_step, c_us_samp);

        println!("\n--- Energy, Passivity & Exact Volume Contraction Diagnostics ---");
        println!(
            "SymplecticStack        : |det J| init={symp_det0:.6} -> final={symp_det1:.6} (Liouville exact=1.0) | blk0 dH init={symp_dh0:+.4e} -> final={symp_dh1:+.4e}"
        );
        for ph in [&ph_auto, &ph_anchor, &ph_cond] {
            println!(
                "{:<23}: |det J| {:.4e} -> {:.4e} | init (dH/dt={:+.4}, diss={:.4}, sup={:+.4}, dH={:+.4}) -> final (dH/dt={:+.4}, diss={:.4}, sup={:+.4}, dH={:+.4})",
                ph.0,
                ph.4,
                ph.5,
                ph.6.0,
                ph.6.1,
                ph.6.2,
                ph.6.3,
                ph.7.0,
                ph.7.1,
                ph.7.2,
                ph.7.3,
            );
        }
        println!(
            "ContactHamiltonianStack: |det J_qp| FD={c_det0:.4e} (exact={c_ana_vol0:.4e}) -> FD={c_det1:.4e} (exact={c_ana_vol1:.4e}) | dE_mech/dt {c_dedt0:+.4} -> {c_dedt1:+.4} | dE_mech/blk {c_de0:+.4} -> {c_de1:+.4}"
        );
        println!(
            "Contact learned gammas : init={c_gammas0:.3?} -> final={c_gammas1:.3?}"
        );
        let vol28 = |m: &DenoiseMetrics| -> f64 {
            ((m.off_manifold_std as f64) / (init_input_metrics.off_manifold_std as f64)).powi(28)
        };
        println!(
            "Empirical 28D vol ratio (std_ratio^28): Symp={:.3e} | PH_auto={:.3e} | PH_anchor={:.3e} | PH_cond={:.3e} | Contact={:.3e}\n",
            vol28(&symp_m1),
            vol28(&ph_auto.3),
            vol28(&ph_anchor.3),
            vol28(&ph_cond.3),
            vol28(&c_m1),
        );

        // Hard mathematical invariant sanity checks:
        assert!((symp_det0 - 1.0).abs() < 1e-2 && (symp_det1 - 1.0).abs() < 1e-2);
        assert!(ph_auto.7.0 <= 1e-5, "autonomous PH must have dH/dt <= 0");
        assert!(ph_auto.7.3 <= 1e-4, "autonomous PH must dissipate energy");
        assert!(
            (c_det1 - c_ana_vol1).abs() / c_ana_vol1.max(1e-12) < 5e-2 || (c_det1 - c_ana_vol1).abs() < 1e-5,
            "Contact FD det {c_det1:.4e} should match exact analytical exp(-n*sum(gamma*dt)) {c_ana_vol1:.4e}"
        );
    }
}
