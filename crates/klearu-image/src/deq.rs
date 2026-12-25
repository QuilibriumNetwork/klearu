//! **System AD — Contractive Deep Equilibrium Models (DEQ)** with Type-II
//! Anderson Acceleration (Walker–Ni 2011) and $O(1)$-Memory Implicit Function
//! Theorem (IFT) Backpropagation.
//!
//! Instead of stacking finite-depth layers and storing all intermediate
//! activations for backpropagation, a Contractive DEQ defines its output as the
//! **unique global fixed point**
//! ```text
//! z*(x) = f_θ(z*(x), x)
//! ```
//! of a provably contractive operator (`||J_f(z)||_2 < max_lip < 1` everywhere).
//!
//! By **Banach's Fixed-Point Theorem**, strict contractivity simultaneously
//! guarantees:
//! 1. **Existence & global uniqueness** of `z*(x)` independent of initialization `z_0`.
//! 2. **Guaranteed convergence** of forward fixed-point iteration, accelerated
//!    superlinearly via Type-II Anderson Acceleration ([`anderson_accelerate`]).
//! 3. **Exact $O(1)$-memory backpropagation** via the Implicit Function Theorem:
//!    differentiating `z* = f_θ(z*, x)` yields the linear fixed-point system
//!    ```text
//!    v = J_{f_θ}(z*)^T v + ∂L / ∂z*
//!    ```
//!    whose operator norm satisfies `||J_f^T||_2 = ||J_f||_2 < max_lip < 1`, so
//!    the exact adjoint `v` is itself solved by Anderson Acceleration in `O(1)`
//!    memory with **zero unrolling** of forward iterations!
//!
//! Two provably contractive parameterizations are supported:
//! - **Smooth Frobenius-Normalized Tanh Contraction** (`use_port_hamiltonian_contraction = false`):
//!   `f_θ(z, x) = tanh(W̃_z z + W_x x + b)` with `W̃_z = α * W_z / sqrt(||W_z||_F^2 + 1)`,
//!   giving `||J_f(z)||_2 <= ||W̃_z||_2 <= ||W̃_z||_F < α = max_lip < 1` everywhere
//!   with an exact smooth analytical Jacobian `∂W̃_z / ∂W_z`.
//! - **Dissipative Port-Hamiltonian Contraction** (`use_port_hamiltonian_contraction = true`):
//!   `f_θ(z, x) = z + (J - R) ∇H(z) + W_x x + b` where `J = 0.5 (W̃_z - W̃_z^T)` is
//!   strictly skew-symmetric (`J^T = -J`), `R = I + P^2` (`P = 0.5 (W̃_z + W̃_z^T)`)
//!   is strictly symmetric positive definite (`R >= I`), `H(z)` is a strictly
//!   strongly convex nonlinear Hamiltonian energy, and `||W̃_z||_F < r` with
//!   `r + r^2 = α / 2`, guaranteeing `||J_f(z)||_2 < α < 1` globally!

use std::collections::VecDeque;

use klearu_accel::blas::{sgemm_nn, sgemm_nt, sgemm_tn};

use crate::error::{ImageGenError, Result};

// ============================================================================
// Deterministic PRNG & Linear-Algebra Helpers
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
fn l2_norm_f64(v: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for &x in v {
        sum += x * x;
    }
    sum.sqrt()
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Solve a small dense `m x m` linear system `A * x = b` via Gaussian
/// elimination with partial pivoting. Returns `None` if singular or non-finite.
fn solve_linear_system_pivoted(a: &mut [f64], b: &mut [f64], m: usize) -> Option<Vec<f64>> {
    if m == 0 {
        return Some(Vec::new());
    }
    debug_assert_eq!(a.len(), m * m);
    debug_assert_eq!(b.len(), m);

    for k in 0..m {
        // Partial pivoting: find row with maximum |A[r, k]| for r >= k.
        let mut pivot_row = k;
        let mut pivot_abs = a[k * m + k].abs();
        for r in (k + 1)..m {
            let v = a[r * m + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-18_f64 {
            return None;
        }
        if pivot_row != k {
            for c in k..m {
                a.swap(k * m + c, pivot_row * m + c);
            }
            b.swap(k, pivot_row);
        }

        let diag = a[k * m + k];
        for r in (k + 1)..m {
            let factor = a[r * m + k] / diag;
            a[r * m + k] = 0.0_f64;
            for c in (k + 1)..m {
                a[r * m + c] -= factor * a[k * m + c];
            }
            b[r] -= factor * b[k];
        }
    }

    // Back substitution.
    let mut x = vec![0.0_f64; m];
    for k in (0..m).rev() {
        let mut rhs = b[k];
        for c in (k + 1)..m {
            rhs -= a[k * m + c] * x[c];
        }
        let val = rhs / a[k * m + k];
        if !val.is_finite() {
            return None;
        }
        x[k] = val;
    }
    Some(x)
}

// ============================================================================
// Type-II Anderson Acceleration (Walker–Ni 2011)
// ============================================================================

/// Configuration for Type-II Anderson Acceleration ([`anderson_accelerate`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AndersonConfig {
    /// Maximum history depth `m` (number of past secant pairs kept; `0` = damped Picard).
    pub history_m: usize,
    /// Mixing / damping parameter `β ∈ (0, 2]` (typically `1.0`).
    pub beta: f64,
    /// Relative Tikhonov regularization `λ >= 0` applied to the column-normalized
    /// `(m x m)` normal equations so acceleration remains scale-invariant down to `1e-14`.
    pub reg: f64,
    /// Maximum number of fixed-point iterations.
    pub max_iters: usize,
    /// Stopping tolerance on the L2 fixed-point residual `||g(x) - x||_2 <= tol`.
    pub tol: f64,
}

impl Default for AndersonConfig {
    fn default() -> Self {
        Self {
            history_m: 6,
            beta: 1.0_f64,
            reg: 1e-8_f64,
            max_iters: 100,
            tol: 1e-8_f64,
        }
    }
}

impl AndersonConfig {
    /// Validate Anderson Acceleration hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !(self.beta.is_finite() && self.beta > 0.0 && self.beta <= 2.0) {
            return Err(ImageGenError::Config(format!(
                "AndersonConfig.beta must be in (0, 2], got {}",
                self.beta
            )));
        }
        if !(self.reg.is_finite() && self.reg >= 0.0) {
            return Err(ImageGenError::Config(format!(
                "AndersonConfig.reg must be finite and >= 0, got {}",
                self.reg
            )));
        }
        if !(self.tol.is_finite() && self.tol >= 0.0) {
            return Err(ImageGenError::Config(format!(
                "AndersonConfig.tol must be finite and >= 0, got {}",
                self.tol
            )));
        }
        Ok(())
    }
}

/// Output of [`anderson_accelerate`] or [`picard_iterate`].
#[derive(Debug, Clone, PartialEq)]
pub struct AndersonResult {
    /// Converged (or lowest-residual) fixed-point iterate `x*`.
    pub solution: Vec<f64>,
    /// Number of fixed-point map evaluations / update iterations performed.
    pub iters: usize,
    /// Final L2 residual norm `||g(solution) - solution||_2`.
    pub residual_norm: f64,
    /// Whether `residual_norm <= cfg.tol` was reached within `cfg.max_iters`.
    pub converged: bool,
}

/// Plain damped Picard fixed-point iteration `x_{k+1} = (1 - beta) x_k + beta g(x_k)`
/// (useful as a baseline against [`anderson_accelerate`]).
pub fn picard_iterate<F>(
    mut g: F,
    x0: &[f64],
    beta: f64,
    max_iters: usize,
    tol: f64,
) -> AndersonResult
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let n = x0.len();
    if n == 0 {
        return AndersonResult {
            solution: Vec::new(),
            iters: 0,
            residual_norm: 0.0,
            converged: true,
        };
    }

    let mut x = x0.to_vec();
    let mut gx = g(&x);
    debug_assert_eq!(gx.len(), n);
    let mut f = vec![0.0_f64; n];
    for i in 0..n {
        f[i] = gx[i] - x[i];
    }
    let mut res = l2_norm_f64(&f);
    if res <= tol {
        return AndersonResult {
            solution: x,
            iters: 1,
            residual_norm: res,
            converged: true,
        };
    }

    let mut best_x = x.clone();
    let mut best_res = res;

    for iter in 1..=max_iters {
        for i in 0..n {
            x[i] += beta * f[i];
        }
        gx = g(&x);
        debug_assert_eq!(gx.len(), n);
        for i in 0..n {
            f[i] = gx[i] - x[i];
        }
        res = l2_norm_f64(&f);
        if res.is_finite() && res < best_res {
            best_res = res;
            best_x.clone_from(&x);
        }
        if res <= tol {
            return AndersonResult {
                solution: x,
                iters: iter,
                residual_norm: res,
                converged: true,
            };
        }
    }

    AndersonResult {
        solution: best_x,
        iters: max_iters,
        residual_norm: best_res,
        converged: best_res <= tol,
    }
}

/// Solve the fixed-point problem `x = g(x)` (equivalently `f(x) = g(x) - x = 0`)
/// using **Type-II Anderson Acceleration** (Walker–Ni 2011) with scale-invariant
/// Tikhonov regularization and damped-Picard residual-spike safeguard.
///
/// At iteration `k` with up to `m = cfg.history_m` recent secant pairs
/// `(ΔX_j, ΔF_j)`, solves the regularized `(m_k × m_k)` least-squares problem
/// ```text
/// min_γ  ||f_k - ΔF γ||_2^2 + λ ||D γ||_2^2
/// ```
/// (where `D = diag(||ΔF_j||_2)` keeps regularization scale-invariant at any
/// residual magnitude) via partial-pivoted Gaussian elimination, then forms
/// ```text
/// x_{k+1} = (1 - β)(x_k - ΔX γ) + β(g_k - ΔG γ)
///         = x_k + β f_k - ΔX γ - β ΔF γ.
/// ```
/// If an Anderson candidate produces a non-finite value or a large residual spike
/// (`res_cand > 10 * res_curr`), the step safely falls back to damped Picard.
pub fn anderson_accelerate<F>(mut g: F, x0: &[f64], cfg: &AndersonConfig) -> AndersonResult
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let n = x0.len();
    if n == 0 {
        return AndersonResult {
            solution: Vec::new(),
            iters: 0,
            residual_norm: 0.0,
            converged: true,
        };
    }

    let beta = if cfg.beta.is_finite() && cfg.beta > 0.0 {
        cfg.beta
    } else {
        1.0_f64
    };
    let reg = if cfg.reg.is_finite() && cfg.reg >= 0.0 {
        cfg.reg
    } else {
        1e-8_f64
    };
    let m_cap = cfg.history_m;

    let mut x_curr = x0.to_vec();
    let g_init = g(&x_curr);
    debug_assert_eq!(g_init.len(), n);
    let mut f_curr = vec![0.0_f64; n];
    for i in 0..n {
        f_curr[i] = g_init[i] - x_curr[i];
    }
    let mut res_curr = l2_norm_f64(&f_curr);

    if res_curr <= cfg.tol {
        return AndersonResult {
            solution: x_curr,
            iters: 1,
            residual_norm: res_curr,
            converged: true,
        };
    }

    let mut best_x = x_curr.clone();
    let mut best_res = res_curr;

    // Sliding window of secant pairs: dx_hist[j] = x_{j+1} - x_j, df_hist[j] = f_{j+1} - f_j.
    let mut dx_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m_cap);
    let mut df_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m_cap);
    let mut x_cand = vec![0.0_f64; n];
    let mut f_cand = vec![0.0_f64; n];

    for iter in 1..=cfg.max_iters {
        let used_anderson = if !df_hist.is_empty() {
            // Collect non-degenerate history columns and their L2 norms for scale-invariant solve.
            let mut active_idx = Vec::with_capacity(df_hist.len());
            let mut col_scales = Vec::with_capacity(df_hist.len());
            for (j, df_j) in df_hist.iter().enumerate() {
                let s = l2_norm_f64(df_j);
                if s.is_finite() && s > 1e-30_f64 {
                    active_idx.push(j);
                    col_scales.push(s);
                }
            }

            let mk = active_idx.len();
            if mk > 0 {
                let mut normal_a = vec![0.0_f64; mk * mk];
                let mut rhs_b = vec![0.0_f64; mk];
                for i in 0..mk {
                    let df_i = &df_hist[active_idx[i]];
                    let si = col_scales[i];
                    rhs_b[i] = dot_f64(df_i, &f_curr) / si;
                    for j in i..mk {
                        let df_j = &df_hist[active_idx[j]];
                        let sj = col_scales[j];
                        let mut val = dot_f64(df_i, df_j) / (si * sj);
                        if i == j {
                            val += reg;
                        }
                        normal_a[i * mk + j] = val;
                        normal_a[j * mk + i] = val;
                    }
                }

                if let Some(gamma_hat) = solve_linear_system_pivoted(&mut normal_a, &mut rhs_b, mk)
                {
                    // Start from damped Picard x_k + beta * f_k, then subtract
                    // sum_j gamma_j * (dx_j + beta * df_j).
                    for i in 0..n {
                        x_cand[i] = x_curr[i] + beta * f_curr[i];
                    }
                    let mut all_finite = true;
                    for c in 0..mk {
                        let gamma_j = gamma_hat[c] / col_scales[c];
                        if !gamma_j.is_finite() {
                            all_finite = false;
                            break;
                        }
                        let idx = active_idx[c];
                        let dx_j = &dx_hist[idx];
                        let df_j = &df_hist[idx];
                        for i in 0..n {
                            x_cand[i] -= gamma_j * (dx_j[i] + beta * df_j[i]);
                        }
                    }
                    all_finite && x_cand.iter().all(|v| v.is_finite())
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if !used_anderson {
            for i in 0..n {
                x_cand[i] = x_curr[i] + beta * f_curr[i];
            }
        }

        let mut g_next = g(&x_cand);
        debug_assert_eq!(g_next.len(), n);
        for i in 0..n {
            f_cand[i] = g_next[i] - x_cand[i];
        }
        let mut res_next = l2_norm_f64(&f_cand);

        // Safeguard: if Anderson extrapolation spiked severely or overflowed,
        // fall back cleanly to damped Picard.
        let spike_limit = 10.0_f64 * res_curr.max(cfg.tol);
        if used_anderson && (!res_next.is_finite() || res_next > spike_limit) {
            if !res_next.is_finite() || res_next > 10.0_f64 * spike_limit {
                dx_hist.clear();
                df_hist.clear();
            }
            for i in 0..n {
                x_cand[i] = x_curr[i] + beta * f_curr[i];
            }
            g_next = g(&x_cand);
            debug_assert_eq!(g_next.len(), n);
            for i in 0..n {
                f_cand[i] = g_next[i] - x_cand[i];
            }
            res_next = l2_norm_f64(&f_cand);
        }

        // Record secant pair (x_next - x_curr, f_next - f_curr).
        if m_cap > 0 {
            let mut dx = vec![0.0_f64; n];
            let mut df = vec![0.0_f64; n];
            for i in 0..n {
                dx[i] = x_cand[i] - x_curr[i];
                df[i] = f_cand[i] - f_curr[i];
            }
            if dx_hist.len() == m_cap {
                dx_hist.pop_front();
                df_hist.pop_front();
            }
            dx_hist.push_back(dx);
            df_hist.push_back(df);
        }

        x_curr.clone_from(&x_cand);
        f_curr.clone_from(&f_cand);
        res_curr = res_next;

        if res_curr.is_finite() && res_curr < best_res {
            best_res = res_curr;
            best_x.clone_from(&x_curr);
        }

        if res_curr <= cfg.tol {
            return AndersonResult {
                solution: x_curr,
                iters: iter,
                residual_norm: res_curr,
                converged: true,
            };
        }
    }

    AndersonResult {
        solution: best_x,
        iters: cfg.max_iters,
        residual_norm: best_res,
        converged: best_res <= cfg.tol,
    }
}

// ============================================================================
// Contractive Deep Equilibrium Layer (`ContractiveDeqLayer`)
// ============================================================================

/// Configuration for [`ContractiveDeqLayer`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ContractiveDeqConfig {
    /// External input dimension (`x ∈ R^{d_model}`).
    pub d_model: usize,
    /// Equilibrium latent state dimension (`z ∈ R^{hidden_dim}`).
    pub hidden_dim: usize,
    /// Strict Lipschitz contraction upper bound `α ∈ (0, 1)` (e.g. `0.85`).
    pub max_lip: f32,
    /// If `false`, uses smooth Frobenius-normalized `tanh(W̃_z z + W_x x + b)`.
    /// If `true`, uses dissipative Port-Hamiltonian contraction
    /// `z + (J - R) ∇H(z) + W_x x + b` with guaranteed `||J_f(z)||_2 < max_lip`.
    pub use_port_hamiltonian_contraction: bool,
    /// Anderson Acceleration history depth `m` for forward and IFT backward solves.
    pub anderson_m: usize,
    /// Maximum iterations for forward and IFT backward Anderson solvers.
    pub max_iters: usize,
    /// Convergence tolerance `||f_θ(z, x) - z||_2 <= tol`.
    pub tol: f64,
}

impl Default for ContractiveDeqConfig {
    fn default() -> Self {
        Self {
            d_model: 32,
            hidden_dim: 32,
            max_lip: 0.85_f32,
            use_port_hamiltonian_contraction: false,
            anderson_m: 6,
            max_iters: 100,
            tol: 1e-8_f64,
        }
    }
}

impl ContractiveDeqConfig {
    /// Validate DEQ layer configuration.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0 {
            return Err(ImageGenError::Config(
                "ContractiveDeqConfig.d_model must be > 0".into(),
            ));
        }
        if self.hidden_dim == 0 {
            return Err(ImageGenError::Config(
                "ContractiveDeqConfig.hidden_dim must be > 0".into(),
            ));
        }
        if !(self.max_lip.is_finite() && self.max_lip > 0.0 && self.max_lip < 1.0) {
            return Err(ImageGenError::Config(format!(
                "ContractiveDeqConfig.max_lip must lie strictly in (0, 1), got {}",
                self.max_lip
            )));
        }
        if self.max_iters == 0 {
            return Err(ImageGenError::Config(
                "ContractiveDeqConfig.max_iters must be > 0".into(),
            ));
        }
        if !(self.tol.is_finite() && self.tol > 0.0) {
            return Err(ImageGenError::Config(format!(
                "ContractiveDeqConfig.tol must be finite and > 0, got {}",
                self.tol
            )));
        }
        Ok(())
    }
}

/// Convergence telemetry returned by [`ContractiveDeqLayer::forward_batch`].
///
/// Notice that **zero** intermediate equilibrium iterates are stored — backward
/// differentiation uses only the converged fixed point `z*` via the Implicit
/// Function Theorem (`O(1)` activation memory).
#[derive(Debug, Clone, PartialEq)]
pub struct DeqForwardStats {
    /// Mean Anderson iterations across the batch.
    pub mean_iters: f64,
    /// Maximum Anderson iterations across the batch.
    pub max_iters: usize,
    /// Maximum L2 fixed-point residual `||f_θ(z*, x) - z*||_2` across the batch.
    pub max_residual: f64,
    /// Whether every sample in the batch satisfied `residual <= cfg.tol`.
    pub all_converged: bool,
    /// Guaranteed upper bound on the global Lipschitz constant `sup_z ||J_f(z)||_2`.
    pub effective_lip_bound: f32,
}

/// Parameter gradients computed in `O(1)` memory by [`ContractiveDeqLayer::backward_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeqGrads {
    /// Gradient w.r.t. unconstrained recurrent weights `W_z` (`[hidden_dim, hidden_dim]`).
    pub d_w_z: Vec<f32>,
    /// Gradient w.r.t. input injection weights `W_x` (`[hidden_dim, d_model]`).
    pub d_w_x: Vec<f32>,
    /// Gradient w.r.t. bias `b` (`[hidden_dim]`).
    pub d_b: Vec<f32>,
}

impl DeqGrads {
    /// Allocate zero-initialized gradients matching `(d_model, hidden_dim)`.
    pub fn zeros(d_model: usize, hidden_dim: usize) -> Self {
        Self {
            d_w_z: vec![0.0_f32; hidden_dim * hidden_dim],
            d_w_x: vec![0.0_f32; hidden_dim * d_model],
            d_b: vec![0.0_f32; hidden_dim],
        }
    }
}

/// Provably Contractive Deep Equilibrium Layer (`z* = f_θ(z*, x)`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ContractiveDeqLayer {
    /// Layer hyperparameters and solver settings.
    pub cfg: ContractiveDeqConfig,
    /// Unconstrained recurrent weight matrix `W_z` (`[hidden_dim, hidden_dim]`, row-major).
    /// Smoothly normalized to `W̃_z` during forward and backward so `||J_f||_2 < max_lip`.
    pub w_z: Vec<f32>,
    /// Input injection weight matrix `W_x` (`[hidden_dim, d_model]`, row-major).
    pub w_x: Vec<f32>,
    /// Bias vector `b` (`[hidden_dim]`).
    pub b: Vec<f32>,
}

/// Precomputed smooth contraction operators in `f64` for exact fixed-point solves.
struct ContractedOpsF64 {
    h: usize,
    scale: f64,
    denom: f64,
    w_tilde: Vec<f64>,
    /// Only populated in Port-Hamiltonian mode: `P = 0.5 * (W̃ + W̃^T)` and `M = J - I - P^2`.
    ph_p: Vec<f64>,
    ph_m: Vec<f64>,
    effective_lip_bound: f32,
}

impl ContractiveDeqLayer {
    /// Create a new [`ContractiveDeqLayer`] with deterministic pseudo-random weights.
    pub fn new(cfg: ContractiveDeqConfig, seed: u64) -> Result<Self> {
        cfg.validate()?;
        let mut rng = SplitMix64::new(seed);
        let h = cfg.hidden_dim;
        let d = cfg.d_model;
        let w_z_std = 1.0_f32 / (h as f32).sqrt();
        let w_x_std = 1.0_f32 / (d as f32).sqrt();
        let w_z = rng.fill_normal(h * h, w_z_std);
        let w_x = rng.fill_normal(h * d, w_x_std);
        let b = rng.fill_normal(h, 0.05_f32);
        Ok(Self { cfg, w_z, w_x, b })
    }

    /// Smoothly normalized Frobenius contraction parameters:
    /// - Tanh mode: `W̃_z = (α / sqrt(||W_z||_F^2 + 1)) * W_z`, so `||W̃_z||_F < α`.
    /// - Port-Hamiltonian mode: `W̃_z = (r / sqrt(||W_z||_F^2 + 1)) * W_z` where
    ///   `r = (-1 + sqrt(1 + 2α)) / 2` satisfies `r + r^2 = α / 2`, guaranteeing
    ///   `||I + (J - I - P^2) diag(H''(z))||_2 <= α / 2 + (||W̃_z||_F + ||W̃_z||_F^2) < α`.
    fn build_contracted_ops(&self) -> ContractedOpsF64 {
        let h = self.cfg.hidden_dim;
        let alpha = self.cfg.max_lip as f64;
        let mut norm_sq = 0.0_f64;
        for &v in &self.w_z {
            let vf = v as f64;
            norm_sq += vf * vf;
        }
        let denom = norm_sq + 1.0_f64;
        let inv_sqrt_denom = 1.0_f64 / denom.sqrt();
        let norm_f = norm_sq.sqrt();

        if !self.cfg.use_port_hamiltonian_contraction {
            let scale = alpha * inv_sqrt_denom;
            let mut w_tilde = Vec::with_capacity(h * h);
            for &v in &self.w_z {
                w_tilde.push(scale * (v as f64));
            }
            let lip = (scale * norm_f) as f32;
            ContractedOpsF64 {
                h,
                scale,
                denom,
                w_tilde,
                ph_p: Vec::new(),
                ph_m: Vec::new(),
                effective_lip_bound: lip,
            }
        } else {
            let r_cap = 0.5_f64 * (-1.0_f64 + (1.0_f64 + 2.0_f64 * alpha).sqrt());
            let scale = r_cap * inv_sqrt_denom;
            let mut w_tilde = Vec::with_capacity(h * h);
            for &v in &self.w_z {
                w_tilde.push(scale * (v as f64));
            }

            let mut p = vec![0.0_f64; h * h];
            let mut j_skew = vec![0.0_f64; h * h];
            for r in 0..h {
                for c in 0..h {
                    let wt_rc = w_tilde[r * h + c];
                    let wt_cr = w_tilde[c * h + r];
                    p[r * h + c] = 0.5_f64 * (wt_rc + wt_cr);
                    j_skew[r * h + c] = 0.5_f64 * (wt_rc - wt_cr);
                }
            }

            // M = J - R = J - (I + P^2).
            let mut m_op = vec![0.0_f64; h * h];
            for r in 0..h {
                for c in 0..h {
                    let mut p2_rc = 0.0_f64;
                    for k in 0..h {
                        p2_rc += p[r * h + k] * p[k * h + c];
                    }
                    let diag = if r == c { 1.0_f64 } else { 0.0_f64 };
                    m_op[r * h + c] = j_skew[r * h + c] - diag - p2_rc;
                }
            }

            let wt_frob = scale * norm_f;
            let lip = (0.5_f64 * alpha + wt_frob + wt_frob * wt_frob) as f32;
            ContractedOpsF64 {
                h,
                scale,
                denom,
                w_tilde,
                ph_p: p,
                ph_m: m_op,
                effective_lip_bound: lip,
            }
        }
    }

    /// Return the currently active smoothly contracted recurrent matrix `W̃_z`.
    pub fn contracted_w_z(&self) -> Vec<f32> {
        self.build_contracted_ops()
            .w_tilde
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }

    /// Guaranteed global upper bound on `sup_z ||J_{f_θ}(z)||_2` (strictly `< cfg.max_lip < 1`).
    pub fn effective_lipschitz_bound(&self) -> f32 {
        self.build_contracted_ops().effective_lip_bound
    }

    /// Evaluate a single application of the equilibrium map `f_θ(z, x)` for one sample.
    pub fn step_map(&self, z: &[f32], x: &[f32]) -> Vec<f32> {
        let h = self.cfg.hidden_dim;
        let d = self.cfg.d_model;
        assert_eq!(z.len(), h, "z length mismatch");
        assert_eq!(x.len(), d, "x length mismatch");

        let ops = self.build_contracted_ops();
        let mut u_x = vec![0.0_f64; h];
        for i in 0..h {
            let mut acc = self.b[i] as f64;
            let row = i * d;
            for j in 0..d {
                acc += (self.w_x[row + j] as f64) * (x[j] as f64);
            }
            u_x[i] = acc;
        }
        let z64: Vec<f64> = z.iter().map(|&v| v as f64).collect();
        let out64 = self.eval_map_f64(&ops, &z64, &u_x);
        out64.into_iter().map(|v| v as f32).collect()
    }

    /// Evaluate `f_θ(z, x)` in `f64` given precomputed input drive `u_x = W_x x + b`.
    fn eval_map_f64(&self, ops: &ContractedOpsF64, z: &[f64], u_x: &[f64]) -> Vec<f64> {
        let h = ops.h;
        let mut out = vec![0.0_f64; h];
        if !self.cfg.use_port_hamiltonian_contraction {
            for i in 0..h {
                let mut acc = u_x[i];
                let row = i * h;
                for j in 0..h {
                    acc += ops.w_tilde[row + j] * z[j];
                }
                out[i] = acc.tanh();
            }
        } else {
            let alpha = self.cfg.max_lip as f64;
            let c1 = 1.0_f64 - 0.5_f64 * alpha;
            let c2 = 0.5_f64 * alpha;
            let mut grad_h = vec![0.0_f64; h];
            for i in 0..h {
                grad_h[i] = c1 * z[i] + c2 * z[i].tanh();
            }
            for i in 0..h {
                let mut acc = z[i] + u_x[i];
                let row = i * h;
                for j in 0..h {
                    acc += ops.ph_m[row + j] * grad_h[j];
                }
                out[i] = acc;
            }
        }
        out
    }

    fn anderson_cfg(&self, tol_override: Option<f64>) -> AndersonConfig {
        AndersonConfig {
            history_m: self.cfg.anderson_m,
            beta: 1.0_f64,
            reg: 1e-8_f64,
            max_iters: self.cfg.max_iters,
            tol: tol_override.unwrap_or(self.cfg.tol),
        }
    }

    /// Compute batched equilibrium fixed points `z* = f_θ(z*, x)` starting from `z_0 = 0`.
    ///
    /// Returns `(z_star, stats)` where `z_star` has shape `[batch, hidden_dim]`.
    /// **Zero** intermediate iteration activations are retained.
    pub fn forward_batch(&self, x: &[f32], batch: usize) -> (Vec<f32>, DeqForwardStats) {
        let z0 = vec![0.0_f32; batch * self.cfg.hidden_dim];
        self.forward_batch_from_init(x, &z0, batch)
    }

    /// Compute batched equilibrium fixed points `z* = f_θ(z*, x)` starting from an
    /// explicit initial guess `z0` (`[batch, hidden_dim]`).
    pub fn forward_batch_from_init(
        &self,
        x: &[f32],
        z0: &[f32],
        batch: usize,
    ) -> (Vec<f32>, DeqForwardStats) {
        let d = self.cfg.d_model;
        let h = self.cfg.hidden_dim;
        assert_eq!(x.len(), batch * d, "x length must equal batch * d_model");
        assert_eq!(
            z0.len(),
            batch * h,
            "z0 length must equal batch * hidden_dim"
        );

        let ops = self.build_contracted_ops();
        if batch == 0 {
            return (
                Vec::new(),
                DeqForwardStats {
                    mean_iters: 0.0,
                    max_iters: 0,
                    max_residual: 0.0,
                    all_converged: true,
                    effective_lip_bound: ops.effective_lip_bound,
                },
            );
        }

        // Precompute batched input drive U_x[batch, h] = X[batch, d] * W_x[h, d]^T + b via BLAS.
        let mut u_x_f32 = vec![0.0_f32; batch * h];
        sgemm_nt(batch, h, d, 1.0_f32, x, d, &self.w_x, d, 0.0_f32, &mut u_x_f32, h);
        for bi in 0..batch {
            let row = &mut u_x_f32[bi * h..(bi + 1) * h];
            for i in 0..h {
                row[i] += self.b[i];
            }
        }

        let solver_cfg = self.anderson_cfg(None);
        let mut z_star = vec![0.0_f32; batch * h];
        let mut total_iters = 0usize;
        let mut max_iters = 0usize;
        let mut max_residual = 0.0_f64;
        let mut all_converged = true;

        let mut u_x_sample = vec![0.0_f64; h];
        let mut z0_sample = vec![0.0_f64; h];

        for bi in 0..batch {
            let u_slice = &u_x_f32[bi * h..(bi + 1) * h];
            let z0_slice = &z0[bi * h..(bi + 1) * h];
            for i in 0..h {
                u_x_sample[i] = u_slice[i] as f64;
                z0_sample[i] = z0_slice[i] as f64;
            }

            let res = anderson_accelerate(
                |z| self.eval_map_f64(&ops, z, &u_x_sample),
                &z0_sample,
                &solver_cfg,
            );

            total_iters += res.iters;
            if res.iters > max_iters {
                max_iters = res.iters;
            }
            if res.residual_norm > max_residual {
                max_residual = res.residual_norm;
            }
            if !res.converged {
                all_converged = false;
            }

            let out_row = &mut z_star[bi * h..(bi + 1) * h];
            for i in 0..h {
                out_row[i] = res.solution[i] as f32;
            }
        }

        (
            z_star,
            DeqForwardStats {
                mean_iters: (total_iters as f64) / (batch as f64),
                max_iters,
                max_residual,
                all_converged,
                effective_lip_bound: ops.effective_lip_bound,
            },
        )
    }

    /// **Exact $O(1)$-Memory Implicit Function Theorem Backward Pass.**
    ///
    /// Given input `x` (`[batch, d_model]`), converged fixed point `z_star`
    /// (`[batch, hidden_dim]`), and upstream loss gradient `d_z_star` (`[batch, hidden_dim]`),
    /// solves the exact linear adjoint fixed-point system
    /// ```text
    /// v = J_{f_θ}(z*)^T v + d_z_star
    /// ```
    /// via Type-II Anderson Acceleration without storing or unrolling any forward
    /// trajectory, then computes exact gradients `(d_x, DeqGrads, max_backward_iters)`
    /// including the analytical Jacobian of the smooth contraction map `W_z -> W̃_z`.
    pub fn backward_batch(
        &self,
        x: &[f32],
        z_star: &[f32],
        d_z_star: &[f32],
        batch: usize,
    ) -> (Vec<f32>, DeqGrads, usize) {
        let d = self.cfg.d_model;
        let h = self.cfg.hidden_dim;
        assert_eq!(x.len(), batch * d, "x length must equal batch * d_model");
        assert_eq!(
            z_star.len(),
            batch * h,
            "z_star length must equal batch * hidden_dim"
        );
        assert_eq!(
            d_z_star.len(),
            batch * h,
            "d_z_star length must equal batch * hidden_dim"
        );

        let mut grads = DeqGrads::zeros(d, h);
        if batch == 0 {
            return (Vec::new(), grads, 0);
        }

        let ops = self.build_contracted_ops();
        let bwd_cfg = self.anderson_cfg(Some(self.cfg.tol.min(1e-10_f64)));

        // Precompute u_x = W_x x + b via BLAS (needed for tanh pre-activation in Mode A).
        let mut u_x_f32 = vec![0.0_f32; batch * h];
        if !self.cfg.use_port_hamiltonian_contraction {
            sgemm_nt(batch, h, d, 1.0_f32, x, d, &self.w_x, d, 0.0_f32, &mut u_x_f32, h);
            for bi in 0..batch {
                let row = &mut u_x_f32[bi * h..(bi + 1) * h];
                for i in 0..h {
                    row[i] += self.b[i];
                }
            }
        }

        // Per-sample drive adjoints `q_batch[batch, h]` such that:
        //   d_b   = sum_b q_b
        //   d_w_x = Q^T * X
        //   d_x   = Q * W_x
        let mut q_batch = vec![0.0_f32; batch * h];
        let mut d_b_f64 = vec![0.0_f64; h];
        let mut g_accum = vec![0.0_f64; h * h];
        let mut max_bwd_iters = 0usize;

        if !self.cfg.use_port_hamiltonian_contraction {
            let mut sech2 = vec![0.0_f64; h];
            let mut z_sample = vec![0.0_f64; h];
            let mut dz_sample = vec![0.0_f64; h];

            for bi in 0..batch {
                let z_row = &z_star[bi * h..(bi + 1) * h];
                let dz_row = &d_z_star[bi * h..(bi + 1) * h];
                let u_row = &u_x_f32[bi * h..(bi + 1) * h];

                for i in 0..h {
                    z_sample[i] = z_row[i] as f64;
                    dz_sample[i] = dz_row[i] as f64;
                }

                // Recompute pre-activation u = W̃_z z* + W_x x + b and sech^2(u) at z*.
                for i in 0..h {
                    let mut u_i = u_row[i] as f64;
                    let row = i * h;
                    for j in 0..h {
                        u_i += ops.w_tilde[row + j] * z_sample[j];
                    }
                    let t = u_i.tanh();
                    sech2[i] = 1.0_f64 - t * t;
                }

                // Solve v = J_f(z*)^T v + d_z_star = W̃_z^T (sech^2 ⊙ v) + d_z_star.
                let res = anderson_accelerate(
                    |v| {
                        let mut out = dz_sample.clone();
                        for i in 0..h {
                            let sv = sech2[i] * v[i];
                            let row = i * h;
                            for j in 0..h {
                                out[j] += ops.w_tilde[row + j] * sv;
                            }
                        }
                        out
                    },
                    &dz_sample,
                    &bwd_cfg,
                );
                if res.iters > max_bwd_iters {
                    max_bwd_iters = res.iters;
                }

                let q_row = &mut q_batch[bi * h..(bi + 1) * h];
                for i in 0..h {
                    let qi = sech2[i] * res.solution[i];
                    q_row[i] = qi as f32;
                    d_b_f64[i] += qi;
                    let g_row = i * h;
                    for j in 0..h {
                        g_accum[g_row + j] += qi * z_sample[j];
                    }
                }
            }

            // Chain G = ∂L/∂W̃_z through W̃_z = scale * W_z where scale = α / sqrt(||W_z||_F^2 + 1).
            let mut dot_gw = 0.0_f64;
            for idx in 0..(h * h) {
                dot_gw += g_accum[idx] * (self.w_z[idx] as f64);
            }
            let coeff = dot_gw / ops.denom;
            for idx in 0..(h * h) {
                grads.d_w_z[idx] =
                    (ops.scale * (g_accum[idx] - coeff * (self.w_z[idx] as f64))) as f32;
            }
        } else {
            let alpha = self.cfg.max_lip as f64;
            let c1 = 1.0_f64 - 0.5_f64 * alpha;
            let c2 = 0.5_f64 * alpha;

            let mut grad_h = vec![0.0_f64; h];
            let mut hess_h = vec![0.0_f64; h];
            let mut dz_sample = vec![0.0_f64; h];

            for bi in 0..batch {
                let z_row = &z_star[bi * h..(bi + 1) * h];
                let dz_row = &d_z_star[bi * h..(bi + 1) * h];
                for i in 0..h {
                    let zi = z_row[i] as f64;
                    let ti = zi.tanh();
                    grad_h[i] = c1 * zi + c2 * ti;
                    hess_h[i] = c1 + c2 * (1.0_f64 - ti * ti);
                    dz_sample[i] = dz_row[i] as f64;
                }

                // Solve v = J_f(z*)^T v + d_z_star = v + diag(H''(z*)) M^T v + d_z_star.
                let res = anderson_accelerate(
                    |v| {
                        let mut mt_v = vec![0.0_f64; h];
                        for i in 0..h {
                            let vi = v[i];
                            let row = i * h;
                            for j in 0..h {
                                mt_v[j] += ops.ph_m[row + j] * vi;
                            }
                        }
                        let mut out = vec![0.0_f64; h];
                        for j in 0..h {
                            out[j] = v[j] + hess_h[j] * mt_v[j] + dz_sample[j];
                        }
                        out
                    },
                    &dz_sample,
                    &bwd_cfg,
                );
                if res.iters > max_bwd_iters {
                    max_bwd_iters = res.iters;
                }

                let q_row = &mut q_batch[bi * h..(bi + 1) * h];
                for i in 0..h {
                    let vi = res.solution[i];
                    q_row[i] = vi as f32;
                    d_b_f64[i] += vi;
                    let c_row = i * h;
                    for j in 0..h {
                        g_accum[c_row + j] += vi * grad_h[j];
                    }
                }
            }

            // g_accum holds C = sum_b v_b * grad_H(z*_b)^T = ∂L / ∂M where M = J - I - P^2.
            // ∂L/∂W̃_z = 0.5 * (C - C^T) - (C_sym * P + P * C_sym).
            let mut c_sym = vec![0.0_f64; h * h];
            for r in 0..h {
                for c in 0..h {
                    c_sym[r * h + c] = 0.5_f64 * (g_accum[r * h + c] + g_accum[c * h + r]);
                }
            }
            let mut g_wtilde = vec![0.0_f64; h * h];
            for r in 0..h {
                for c in 0..h {
                    let c_skew = 0.5_f64 * (g_accum[r * h + c] - g_accum[c * h + r]);
                    let mut sym_prod = 0.0_f64;
                    for k in 0..h {
                        sym_prod += c_sym[r * h + k] * ops.ph_p[k * h + c]
                            + ops.ph_p[r * h + k] * c_sym[k * h + c];
                    }
                    g_wtilde[r * h + c] = c_skew - sym_prod;
                }
            }

            let mut dot_gw = 0.0_f64;
            for idx in 0..(h * h) {
                dot_gw += g_wtilde[idx] * (self.w_z[idx] as f64);
            }
            let coeff = dot_gw / ops.denom;
            for idx in 0..(h * h) {
                grads.d_w_z[idx] =
                    (ops.scale * (g_wtilde[idx] - coeff * (self.w_z[idx] as f64))) as f32;
            }
        }

        for i in 0..h {
            grads.d_b[i] = d_b_f64[i] as f32;
        }

        // Batched BLAS gradients:
        //   d_w_x[h, d] = q_batch[batch, h]^T * x[batch, d]
        //   d_x[batch, d] = q_batch[batch, h] * w_x[h, d]
        sgemm_tn(h, d, batch, 1.0_f32, &q_batch, h, x, d, 0.0_f32, &mut grads.d_w_x, d);
        let mut d_x = vec![0.0_f32; batch * d];
        sgemm_nn(batch, d, h, 1.0_f32, &q_batch, h, &self.w_x, d, 0.0_f32, &mut d_x, d);

        (d_x, grads, max_bwd_iters)
    }

    /// Apply a single SGD parameter update `θ <- θ - lr * grads`.
    pub fn apply_sgd(&mut self, grads: &DeqGrads, lr: f32) {
        for (w, &g) in self.w_z.iter_mut().zip(grads.d_w_z.iter()) {
            *w -= lr * g;
        }
        for (w, &g) in self.w_x.iter_mut().zip(grads.d_w_x.iter()) {
            *w -= lr * g;
        }
        for (b, &g) in self.b.iter_mut().zip(grads.d_b.iter()) {
            *b -= lr * g;
        }
    }
}

/// Lightweight Adam optimizer state for [`ContractiveDeqLayer`].
#[derive(Debug, Clone)]
pub struct DeqAdamState {
    m_w_z: Vec<f32>,
    v_w_z: Vec<f32>,
    m_w_x: Vec<f32>,
    v_w_x: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
    step_count: u64,
    beta1: f32,
    beta2: f32,
    eps: f32,
}

impl DeqAdamState {
    /// Allocate zero-initialized Adam moment buffers for `layer`.
    pub fn new(layer: &ContractiveDeqLayer) -> Self {
        Self {
            m_w_z: vec![0.0; layer.w_z.len()],
            v_w_z: vec![0.0; layer.w_z.len()],
            m_w_x: vec![0.0; layer.w_x.len()],
            v_w_x: vec![0.0; layer.w_x.len()],
            m_b: vec![0.0; layer.b.len()],
            v_b: vec![0.0; layer.b.len()],
            step_count: 0,
            beta1: 0.9_f32,
            beta2: 0.999_f32,
            eps: 1e-8_f32,
        }
    }

    /// Perform one bias-corrected Adam update step on `layer`.
    pub fn step(&mut self, layer: &mut ContractiveDeqLayer, grads: &DeqGrads, lr: f32) {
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

        update_slice(&mut layer.w_z, &grads.d_w_z, &mut self.m_w_z, &mut self.v_w_z);
        update_slice(&mut layer.w_x, &grads.d_w_x, &mut self.m_w_x, &mut self.v_w_x);
        update_slice(&mut layer.b, &grads.d_b, &mut self.m_b, &mut self.v_b);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anderson_accelerates_stiff_fixed_point_over_3x_faster_than_picard() {
        // Stiff nonlinear + strongly coupled contractive system:
        //   g(x) = A x + 0.05 * tanh(x) + b
        // where A has spectral radius ~0.955 (slow Picard decay ~0.955^k),
        // so Picard needs > 400 steps to reach 1e-10 while Type-II Anderson
        // collapses the stiff Krylov subspace in < 35 steps!
        let n = 12usize;
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            // Tridiagonal + skew coupling with eigenvalues clustered near 0.94..0.955.
            let diag = 0.88_f64 + 0.05_f64 * (i as f64) / ((n - 1) as f64);
            a[i * n + i] = diag;
            if i + 1 < n {
                a[i * n + (i + 1)] = 0.025_f64;
                a[(i + 1) * n + i] = -0.025_f64;
            }
        }
        let b: Vec<f64> = (0..n).map(|i| 0.1_f64 * ((i as f64 + 1.0).sin())).collect();
        let x0 = vec![0.0_f64; n];

        let map = |x: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0_f64; n];
            for i in 0..n {
                let mut acc = b[i] + 0.03_f64 * x[i].tanh();
                for j in 0..n {
                    acc += a[i * n + j] * x[j];
                }
                out[i] = acc;
            }
            out
        };

        let tol = 1e-10_f64;
        let picard_res = picard_iterate(map, &x0, 1.0, 2000, tol);
        let anderson_cfg = AndersonConfig {
            history_m: 8,
            beta: 1.0,
            reg: 1e-10,
            max_iters: 200,
            tol,
        };
        let anderson_res = anderson_accelerate(map, &x0, &anderson_cfg);

        assert!(
            anderson_res.converged,
            "Anderson did not converge: residual = {:.3e} after {} iters",
            anderson_res.residual_norm,
            anderson_res.iters
        );
        assert!(
            anderson_res.residual_norm < 1e-10,
            "Anderson residual {:.3e} >= 1e-10",
            anderson_res.residual_norm
        );
        assert!(
            picard_res.converged,
            "Picard baseline should converge within 2000 steps"
        );
        let speedup = (picard_res.iters as f64) / (anderson_res.iters as f64);
        assert!(
            speedup > 3.0,
            "Expected Anderson > 3x faster than Picard, got {:.2}x (Anderson={} vs Picard={})",
            speedup,
            anderson_res.iters,
            picard_res.iters
        );

        // Both solvers must find the exact same fixed point.
        let diff: f64 = anderson_res
            .solution
            .iter()
            .zip(picard_res.solution.iter())
            .map(|(u, v)| (u - v).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            diff < 1e-7,
            "Anderson vs Picard fixed point mismatch: {:.3e}",
            diff
        );
    }

    #[test]
    fn test_banach_global_uniqueness_from_distant_initializations() {
        for &use_ph in &[false, true] {
            let cfg = ContractiveDeqConfig {
                d_model: 8,
                hidden_dim: 10,
                max_lip: 0.85,
                use_port_hamiltonian_contraction: use_ph,
                anderson_m: 6,
                max_iters: 120,
                tol: 1e-11,
            };
            let layer = ContractiveDeqLayer::new(cfg, 2026 + u64::from(use_ph)).unwrap();
            assert!(
                layer.effective_lipschitz_bound() < 0.85,
                "Lipschitz bound {} must be strictly < max_lip",
                layer.effective_lipschitz_bound()
            );

            let batch = 3usize;
            let mut rng = SplitMix64::new(777);
            let x = rng.fill_normal(batch * 8, 1.0);
            let z0_a = rng.fill_normal(batch * 10, 5.0);
            let z0_b: Vec<f32> = z0_a.iter().map(|&v| -3.0 * v + 4.25).collect();

            let (z_a, stats_a) = layer.forward_batch_from_init(&x, &z0_a, batch);
            let (z_b, stats_b) = layer.forward_batch_from_init(&x, &z0_b, batch);

            assert!(
                stats_a.all_converged && stats_b.all_converged,
                "use_ph={use_ph}: both solves must converge (res_a={:.2e}, res_b={:.2e})",
                stats_a.max_residual,
                stats_b.max_residual
            );

            let diff_l2: f64 = z_a
                .iter()
                .zip(z_b.iter())
                .map(|(&u, &v)| ((u as f64) - (v as f64)).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                diff_l2 < 1e-7,
                "use_ph={use_ph}: Banach uniqueness violated, ||z*_1 - z*_2||_2 = {:.3e}",
                diff_l2
            );
        }
    }

    fn verify_ift_gradients_central_fd(use_port_hamiltonian: bool) {
        let cfg = ContractiveDeqConfig {
            d_model: 4,
            hidden_dim: 5,
            max_lip: 0.8,
            use_port_hamiltonian_contraction: use_port_hamiltonian,
            anderson_m: 6,
            max_iters: 150,
            tol: 1e-11,
        };
        let mut layer = ContractiveDeqLayer::new(cfg, 4242 + u64::from(use_port_hamiltonian))
            .unwrap();
        let batch = 2usize;
        let mut rng = SplitMix64::new(9001);
        let x = rng.fill_normal(batch * 4, 0.8);
        let target = rng.fill_normal(batch * 5, 0.5);

        let eval_loss = |l: &ContractiveDeqLayer, x_in: &[f32]| -> f64 {
            let (z, stats) = l.forward_batch(x_in, batch);
            assert!(stats.all_converged, "FD forward solve failed to converge");
            let mut loss = 0.0_f64;
            for i in 0..z.len() {
                let diff = (z[i] as f64) - (target[i] as f64);
                loss += 0.5_f64 * diff * diff;
            }
            loss
        };

        let (z_star, stats) = layer.forward_batch(&x, batch);
        assert!(stats.all_converged);
        let d_z_star: Vec<f32> = z_star
            .iter()
            .zip(target.iter())
            .map(|(&z, &t)| z - t)
            .collect();
        let (d_x, grads, bwd_iters) = layer.backward_batch(&x, &z_star, &d_z_star, batch);
        assert!(bwd_iters > 0);

        let eps = 2e-3_f32;
        let check_err = |label: &str, idx: usize, ana: f32, fd: f64| {
            let err = ((ana as f64) - fd).abs();
            let scale = (ana as f64).abs().max(fd.abs()).max(1.0_f64);
            let rel = err / scale;
            assert!(
                rel < 5e-4,
                "use_ph={use_port_hamiltonian} {label}[{idx}] mismatch: ana={ana:.6}, fd={fd:.6}, rel={rel:.3e}"
            );
        };

        // 1. Check dx
        let mut x_pert = x.clone();
        for i in 0..x.len() {
            let orig = x[i];
            x_pert[i] = orig + eps;
            let lp = eval_loss(&layer, &x_pert);
            x_pert[i] = orig - eps;
            let lm = eval_loss(&layer, &x_pert);
            x_pert[i] = orig;
            let fd = (lp - lm) / (2.0_f64 * (eps as f64));
            check_err("d_x", i, d_x[i], fd);
        }

        // 2. Check d_w_z (including smooth contraction Jacobian!)
        for i in 0..layer.w_z.len() {
            let orig = layer.w_z[i];
            layer.w_z[i] = orig + eps;
            let lp = eval_loss(&layer, &x);
            layer.w_z[i] = orig - eps;
            let lm = eval_loss(&layer, &x);
            layer.w_z[i] = orig;
            let fd = (lp - lm) / (2.0_f64 * (eps as f64));
            check_err("d_w_z", i, grads.d_w_z[i], fd);
        }

        // 3. Check d_w_x
        for i in 0..layer.w_x.len() {
            let orig = layer.w_x[i];
            layer.w_x[i] = orig + eps;
            let lp = eval_loss(&layer, &x);
            layer.w_x[i] = orig - eps;
            let lm = eval_loss(&layer, &x);
            layer.w_x[i] = orig;
            let fd = (lp - lm) / (2.0_f64 * (eps as f64));
            check_err("d_w_x", i, grads.d_w_x[i], fd);
        }

        // 4. Check d_b
        for i in 0..layer.b.len() {
            let orig = layer.b[i];
            layer.b[i] = orig + eps;
            let lp = eval_loss(&layer, &x);
            layer.b[i] = orig - eps;
            let lm = eval_loss(&layer, &x);
            layer.b[i] = orig;
            let fd = (lp - lm) / (2.0_f64 * (eps as f64));
            check_err("d_b", i, grads.d_b[i], fd);
        }
    }

    #[test]
    fn test_ift_backward_central_fd_tanh_mode() {
        verify_ift_gradients_central_fd(false);
    }

    #[test]
    fn test_ift_backward_central_fd_port_hamiltonian_mode() {
        verify_ift_gradients_central_fd(true);
    }

    #[test]
    fn test_contractive_deq_learns_nonlinear_regression_task() {
        let d = 4usize;
        let h = 4usize;
        let batch = 16usize;
        let cfg = ContractiveDeqConfig {
            d_model: d,
            hidden_dim: h,
            max_lip: 0.85,
            use_port_hamiltonian_contraction: false,
            anderson_m: 6,
            max_iters: 80,
            tol: 1e-8,
        };
        let mut layer = ContractiveDeqLayer::new(cfg, 1337).unwrap();
        let mut adam = DeqAdamState::new(&layer);

        // Synthetic smooth nonlinear target inside (-1, 1):
        //   y_k = 0.6 * sin(x_k + 0.5 * x_{(k+1)%4}) + 0.2 * cos(x_{(k+2)%4})
        let mut rng = SplitMix64::new(555);
        let x = rng.fill_normal(batch * d, 1.0);
        let mut target = vec![0.0_f32; batch * h];
        for bi in 0..batch {
            for k in 0..h {
                let x0 = x[bi * d + k];
                let x1 = x[bi * d + (k + 1) % d];
                let x2 = x[bi * d + (k + 2) % d];
                target[bi * h + k] = 0.6 * (x0 + 0.5 * x1).sin() + 0.2 * x2.cos();
            }
        }

        let mse = |pred: &[f32]| -> f32 {
            let sum: f32 = pred
                .iter()
                .zip(target.iter())
                .map(|(&p, &t)| (p - t) * (p - t))
                .sum();
            sum / (pred.len() as f32)
        };

        let (init_pred, init_stats) = layer.forward_batch(&x, batch);
        assert!(init_stats.all_converged);
        let initial_mse = mse(&init_pred);

        for _ in 0..160 {
            let (z_star, stats) = layer.forward_batch(&x, batch);
            assert!(stats.all_converged);
            let scale = 2.0_f32 / (z_star.len() as f32);
            let d_z: Vec<f32> = z_star
                .iter()
                .zip(target.iter())
                .map(|(&z, &t)| scale * (z - t))
                .collect();
            let (_d_x, grads, _iters) = layer.backward_batch(&x, &z_star, &d_z, batch);
            adam.step(&mut layer, &grads, 0.05_f32);
        }

        let (final_pred, final_stats) = layer.forward_batch(&x, batch);
        assert!(final_stats.all_converged);
        let final_mse = mse(&final_pred);

        assert!(
            final_mse < initial_mse * 0.05,
            "DEQ failed to learn nonlinear regression: initial_mse={initial_mse:.5}, final_mse={final_mse:.5}"
        );
        assert!(
            layer.effective_lipschitz_bound() < 0.85,
            "Contraction bound must hold throughout training"
        );
    }

    #[test]
    fn test_deq_serde_roundtrip() {
        let cfg = ContractiveDeqConfig {
            d_model: 4,
            hidden_dim: 6,
            max_lip: 0.75,
            use_port_hamiltonian_contraction: true,
            anderson_m: 5,
            max_iters: 60,
            tol: 1e-9,
        };
        let layer = ContractiveDeqLayer::new(cfg, 99).unwrap();
        let json = serde_json::to_string(&layer).unwrap();
        let decoded: ContractiveDeqLayer = serde_json::from_str(&json).unwrap();
        assert_eq!(layer.cfg, decoded.cfg);
        assert_eq!(layer.w_z, decoded.w_z);
        assert_eq!(layer.w_x, decoded.w_x);
        assert_eq!(layer.b, decoded.b);
    }

    // ========================================================================
    // System AD Release A/B Benchmarks (run via `--release -- --ignored --nocapture --test-threads=1`)
    // ========================================================================

    /// Build a deterministic dense random orthogonal matrix `Q ∈ O(n)` (row-major `[n, n]`)
    /// via Modified Gram-Schmidt on Gaussian columns.
    fn random_orthogonal_matrix_f64(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = SplitMix64::new(seed);
        let mut cols = vec![vec![0.0_f64; n]; n];
        for c in 0..n {
            for r in 0..n {
                cols[c][r] = rng.next_normal() as f64;
            }
            for prev in 0..c {
                let mut dot = 0.0_f64;
                for r in 0..n {
                    dot += cols[c][r] * cols[prev][r];
                }
                for r in 0..n {
                    cols[c][r] -= dot * cols[prev][r];
                }
            }
            let norm = cols[c].iter().map(|v| v * v).sum::<f64>().sqrt();
            for r in 0..n {
                cols[c][r] /= norm;
            }
        }
        let mut q = vec![0.0_f64; n * n];
        for r in 0..n {
            for c in 0..n {
                q[r * n + c] = cols[c][r];
            }
        }
        q
    }

    /// Estimate the spectral norm `||J||_2 = sqrt(λ_max(J^T J))` of an `h x h` matrix via power iteration.
    fn spectral_norm_power_iter(mat: &[f64], h: usize) -> f64 {
        let mut v: Vec<f64> = (0..h).map(|i| ((i as f64) + 1.0).sin() + 0.37).collect();
        let vn = l2_norm_f64(&v).max(1e-12);
        for x in &mut v {
            *x /= vn;
        }
        let mut w = vec![0.0_f64; h];
        let mut next = vec![0.0_f64; h];
        let mut sigma = 0.0_f64;
        for _ in 0..60 {
            for i in 0..h {
                let mut acc = 0.0_f64;
                let row = i * h;
                for j in 0..h {
                    acc += mat[row + j] * v[j];
                }
                w[i] = acc;
            }
            sigma = l2_norm_f64(&w);
            if sigma < 1e-15 {
                return 0.0;
            }
            next.fill(0.0);
            for i in 0..h {
                let wi = w[i];
                let row = i * h;
                for j in 0..h {
                    next[j] += mat[row + j] * wi;
                }
            }
            let nn = l2_norm_f64(&next).max(1e-15);
            for j in 0..h {
                v[j] = next[j] / nn;
            }
        }
        sigma
    }

    /// Build the exact local Jacobian `J_f(z*)` (`[h, h]`) of `ContractiveDeqLayer` at fixed point `z*`.
    fn local_jacobian_f64(
        layer: &ContractiveDeqLayer,
        ops: &ContractedOpsF64,
        z: &[f64],
        u_x: &[f64],
    ) -> Vec<f64> {
        let h = ops.h;
        let mut jac = vec![0.0_f64; h * h];
        if !layer.cfg.use_port_hamiltonian_contraction {
            for i in 0..h {
                let mut pre = u_x[i];
                let row = i * h;
                for j in 0..h {
                    pre += ops.w_tilde[row + j] * z[j];
                }
                let t = pre.tanh();
                let s2 = 1.0_f64 - t * t;
                for j in 0..h {
                    jac[row + j] = s2 * ops.w_tilde[row + j];
                }
            }
        } else {
            let alpha = layer.cfg.max_lip as f64;
            let c1 = 1.0_f64 - 0.5_f64 * alpha;
            let c2 = 0.5_f64 * alpha;
            let mut hess_h = vec![0.0_f64; h];
            for j in 0..h {
                let tj = z[j].tanh();
                hess_h[j] = c1 + c2 * (1.0_f64 - tj * tj);
            }
            for i in 0..h {
                let row = i * h;
                for j in 0..h {
                    let diag = if i == j { 1.0_f64 } else { 0.0_f64 };
                    jac[row + j] = diag + ops.ph_m[row + j] * hess_h[j];
                }
            }
        }
        jac
    }

    /// Construct a stiff, densely-coupled `ContractiveDeqLayer` whose operator approaches the
    /// configured `max_lip` boundary across all `h` coupled coordinates via an orthogonal basis `Q`.
    fn build_stiff_deq_layer(
        d_model: usize,
        hidden_dim: usize,
        max_lip: f32,
        use_ph: bool,
        anderson_m: usize,
        tol: f64,
    ) -> ContractiveDeqLayer {
        let cfg = ContractiveDeqConfig {
            d_model,
            hidden_dim,
            max_lip,
            use_port_hamiltonian_contraction: use_ph,
            anderson_m,
            max_iters: 300,
            tol,
        };
        let mut layer = ContractiveDeqLayer::new(cfg, 2026_0010 + u64::from(use_ph)).unwrap();
        let h = hidden_dim;
        let q = random_orthogonal_matrix_f64(h, 9988_7766 + u64::from(use_ph));
        let mut rng = SplitMix64::new(5544_3322 + u64::from(use_ph));

        // Build structured core matrix `M_core` in the eigenbasis, normalize to ||M_core||_F = 1,
        // then rotate densely via Q * M_core * Q^T and scale to ||W_z||_F = 80 so smooth Frobenius
        // normalization W̃_z = (cap / sqrt(||W_z||_F^2 + 1)) * W_z sits within 0.01% of the cap.
        let mut m_core = vec![0.0_f64; h * h];
        if !use_ph {
            // Stiff multi-mode spectrum with dominant contraction mode near the Frobenius cap
            // plus skew-coupled secondary oscillatory modes and a dense background tail.
            m_core[0] = 0.975_f64;
            if h >= 6 {
                m_core[1 * h + 1] = 0.14_f64;
                m_core[2 * h + 2] = 0.11_f64;
                m_core[1 * h + 2] = 0.055_f64;
                m_core[2 * h + 1] = -0.055_f64;
                m_core[3 * h + 3] = 0.09_f64;
                m_core[4 * h + 4] = -0.07_f64;
                m_core[3 * h + 4] = 0.045_f64;
                m_core[4 * h + 3] = -0.045_f64;
            }
            for i in 0..h {
                for j in 0..h {
                    m_core[i * h + j] += 0.0012_f64 * (rng.next_normal() as f64);
                }
            }
        } else {
            // Oscillatory skew-dominant Port-Hamiltonian coupling (J dominant, light P dissipation),
            // creating swirling Hamiltonian trajectories in R^h.
            for blk in 0..(h / 2).min(6) {
                let weight = 0.65_f64 * (0.72_f64.powi(blk as i32));
                let r = 2 * blk;
                let c = 2 * blk + 1;
                m_core[r * h + c] = weight;
                m_core[c * h + r] = -weight;
                m_core[r * h + r] = 0.04_f64 * weight;
                m_core[c * h + c] = -0.03_f64 * weight;
            }
            for i in 0..h {
                for j in 0..h {
                    m_core[i * h + j] += 0.002_f64 * (rng.next_normal() as f64);
                }
            }
        }

        // Normalize ||M_core||_F = 1.0.
        let frob = m_core.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut m_core {
            *v /= frob;
        }

        // Compute W_rot = Q * M_core * Q^T and scale by 80.0.
        let mut tmp = vec![0.0_f64; h * h];
        for i in 0..h {
            for k in 0..h {
                let qik = q[i * h + k];
                for j in 0..h {
                    tmp[i * h + j] += qik * m_core[k * h + j];
                }
            }
        }
        let mut w_z = vec![0.0_f32; h * h];
        for i in 0..h {
            for j in 0..h {
                let mut acc = 0.0_f64;
                for k in 0..h {
                    acc += tmp[i * h + k] * q[j * h + k];
                }
                w_z[i * h + j] = (80.0_f64 * acc) as f32;
            }
        }
        layer.w_z = w_z;

        // Scale input drive so each mode operates in its maximally stiff nonlinear regime:
        // - Tanh: moderate drive keeps tanh active & nonlinear without saturating sech^2 -> 0.
        // - Port-Hamiltonian: strong drive pushes |z*| ~ 2..4 where H''(z) -> 1 - 0.5*alpha.
        let wx_scale = if !use_ph { 0.035_f32 } else { 3.5_f32 };
        let b_scale = if !use_ph { 0.02_f32 } else { 1.0_f32 };
        for v in &mut layer.w_x {
            *v *= wx_scale;
        }
        for v in &mut layer.b {
            *v *= b_scale;
        }
        layer
    }

    /// Explicit 8-Layer Residual MLP Stack (`h_0 = W_in x + b_in`, `h_{l+1} = h_l + s * tanh(W_l h_l + b_l)`)
    /// with full activation caching and exact analytical backpropagation for fair A/B comparison against
    /// `ContractiveDeqLayer`'s $O(1)$-memory IFT training.
    struct ExplicitResMlpStack {
        d: usize,
        num_layers: usize,
        res_scale: f32,
        w_in: Vec<f32>,
        b_in: Vec<f32>,
        w_res: Vec<Vec<f32>>,
        b_res: Vec<Vec<f32>>,
    }

    struct ResMlpCache {
        /// Cached layer input states `h_0 .. h_{L-1}`, each `[batch, d]` (`L` states = `O(L)` memory!).
        h_inputs: Vec<Vec<f32>>,
        /// Cached layer activations `tanh(a_l)` for each residual layer `l = 0..L-1`, each `[batch, d]`.
        tanh_acts: Vec<Vec<f32>>,
    }

    struct ResMlpGrads {
        d_w_in: Vec<f32>,
        d_b_in: Vec<f32>,
        d_w_res: Vec<Vec<f32>>,
        d_b_res: Vec<Vec<f32>>,
    }

    struct ResMlpAdam {
        m_w_in: Vec<f32>,
        v_w_in: Vec<f32>,
        m_b_in: Vec<f32>,
        v_b_in: Vec<f32>,
        m_w_res: Vec<Vec<f32>>,
        v_w_res: Vec<Vec<f32>>,
        m_b_res: Vec<Vec<f32>>,
        v_b_res: Vec<Vec<f32>>,
        step_count: u64,
    }

    impl ExplicitResMlpStack {
        fn new(d: usize, num_layers: usize, seed: u64) -> Self {
            let mut rng = SplitMix64::new(seed);
            let std_w = 0.8_f32 / (d as f32).sqrt();
            let w_in = rng.fill_normal(d * d, std_w);
            let b_in = rng.fill_normal(d, 0.05_f32);
            let mut w_res = Vec::with_capacity(num_layers);
            let mut b_res = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                w_res.push(rng.fill_normal(d * d, std_w));
                b_res.push(rng.fill_normal(d, 0.05_f32));
            }
            Self {
                d,
                num_layers,
                res_scale: 1.0_f32 / (num_layers as f32).sqrt(),
                w_in,
                b_in,
                w_res,
                b_res,
            }
        }

        fn param_count(&self) -> usize {
            (self.num_layers + 1) * (self.d * self.d + self.d)
        }

        fn forward_cached(&self, x: &[f32], batch: usize) -> (Vec<f32>, ResMlpCache) {
            let d = self.d;
            let mut h = vec![0.0_f32; batch * d];
            sgemm_nt(batch, d, d, 1.0_f32, x, d, &self.w_in, d, 0.0_f32, &mut h, d);
            for bi in 0..batch {
                let row = &mut h[bi * d..(bi + 1) * d];
                for i in 0..d {
                    row[i] += self.b_in[i];
                }
            }

            let mut h_inputs = Vec::with_capacity(self.num_layers);
            let mut tanh_acts = Vec::with_capacity(self.num_layers);
            let mut pre = vec![0.0_f32; batch * d];

            for l in 0..self.num_layers {
                h_inputs.push(h.clone());
                sgemm_nt(
                    batch,
                    d,
                    d,
                    1.0_f32,
                    &h,
                    d,
                    &self.w_res[l],
                    d,
                    0.0_f32,
                    &mut pre,
                    d,
                );
                let mut t_act = vec![0.0_f32; batch * d];
                for bi in 0..batch {
                    let p_row = &pre[bi * d..(bi + 1) * d];
                    let t_row = &mut t_act[bi * d..(bi + 1) * d];
                    let h_row = &mut h[bi * d..(bi + 1) * d];
                    for i in 0..d {
                        let tv = (p_row[i] + self.b_res[l][i]).tanh();
                        t_row[i] = tv;
                        h_row[i] += self.res_scale * tv;
                    }
                }
                tanh_acts.push(t_act);
            }

            (
                h,
                ResMlpCache {
                    h_inputs,
                    tanh_acts,
                },
            )
        }

        fn backward_batch(
            &self,
            x: &[f32],
            cache: &ResMlpCache,
            d_out: &[f32],
            batch: usize,
        ) -> ResMlpGrads {
            let d = self.d;
            let mut d_h = d_out.to_vec();
            let mut d_w_res = (0..self.num_layers)
                .map(|_| vec![0.0_f32; d * d])
                .collect::<Vec<_>>();
            let mut d_b_res = (0..self.num_layers)
                .map(|_| vec![0.0_f32; d])
                .collect::<Vec<_>>();
            let mut d_pre = vec![0.0_f32; batch * d];
            let mut d_h_branch = vec![0.0_f32; batch * d];

            for l in (0..self.num_layers).rev() {
                let t_act = &cache.tanh_acts[l];
                let h_in = &cache.h_inputs[l];
                let db = &mut d_b_res[l];
                for bi in 0..batch {
                    let dh_row = &d_h[bi * d..(bi + 1) * d];
                    let t_row = &t_act[bi * d..(bi + 1) * d];
                    let dp_row = &mut d_pre[bi * d..(bi + 1) * d];
                    for i in 0..d {
                        let g = self.res_scale * dh_row[i] * (1.0_f32 - t_row[i] * t_row[i]);
                        dp_row[i] = g;
                        db[i] += g;
                    }
                }
                // dW_l = d_pre^T * h_in
                sgemm_tn(
                    d,
                    d,
                    batch,
                    1.0_f32,
                    &d_pre,
                    d,
                    h_in,
                    d,
                    0.0_f32,
                    &mut d_w_res[l],
                    d,
                );
                // d_h_branch = d_pre * W_l
                sgemm_nn(
                    batch,
                    d,
                    d,
                    1.0_f32,
                    &d_pre,
                    d,
                    &self.w_res[l],
                    d,
                    0.0_f32,
                    &mut d_h_branch,
                    d,
                );
                for i in 0..d_h.len() {
                    d_h[i] += d_h_branch[i];
                }
            }

            let mut d_w_in = vec![0.0_f32; d * d];
            let mut d_b_in = vec![0.0_f32; d];
            sgemm_tn(d, d, batch, 1.0_f32, &d_h, d, x, d, 0.0_f32, &mut d_w_in, d);
            for bi in 0..batch {
                let row = &d_h[bi * d..(bi + 1) * d];
                for i in 0..d {
                    d_b_in[i] += row[i];
                }
            }

            ResMlpGrads {
                d_w_in,
                d_b_in,
                d_w_res,
                d_b_res,
            }
        }
    }

    impl ResMlpAdam {
        fn new(m: &ExplicitResMlpStack) -> Self {
            Self {
                m_w_in: vec![0.0; m.w_in.len()],
                v_w_in: vec![0.0; m.w_in.len()],
                m_b_in: vec![0.0; m.b_in.len()],
                v_b_in: vec![0.0; m.b_in.len()],
                m_w_res: m.w_res.iter().map(|v| vec![0.0; v.len()]).collect(),
                v_w_res: m.w_res.iter().map(|v| vec![0.0; v.len()]).collect(),
                m_b_res: m.b_res.iter().map(|v| vec![0.0; v.len()]).collect(),
                v_b_res: m.b_res.iter().map(|v| vec![0.0; v.len()]).collect(),
                step_count: 0,
            }
        }

        fn step(&mut self, model: &mut ExplicitResMlpStack, g: &ResMlpGrads, lr: f32) {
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
            upd(&mut model.w_in, &g.d_w_in, &mut self.m_w_in, &mut self.v_w_in);
            upd(&mut model.b_in, &g.d_b_in, &mut self.m_b_in, &mut self.v_b_in);
            for l in 0..model.num_layers {
                upd(
                    &mut model.w_res[l],
                    &g.d_w_res[l],
                    &mut self.m_w_res[l],
                    &mut self.v_w_res[l],
                );
                upd(
                    &mut model.b_res[l],
                    &g.d_b_res[l],
                    &mut self.m_b_res[l],
                    &mut self.v_b_res[l],
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn benchmark_deq_anderson_and_o1_memory_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        println!("\n================================================================================");
        println!("SYSTEM AD — CONTRACTIVE DEQ + ANDERSON ACCELERATION (--release A/B BENCHMARK)");
        println!("================================================================================");

        // --------------------------------------------------------------------
        // PART 1A: Anderson Acceleration (m = 5) vs Picard Iteration Speedup
        //          d_model = 64, hidden_dim = 64, batch = 16, tol = 1e-6
        // --------------------------------------------------------------------
        const D1: usize = 64;
        const B1: usize = 16;
        const TOL1: f64 = 1e-6;
        const ANDERSON_M: usize = 5;
        const MAX_PICARD_ITERS: usize = 2000;
        const MAX_ANDERSON_ITERS: usize = 300;
        let max_lips = [0.50_f32, 0.80_f32, 0.92_f32, 0.96_f32];

        let mut rng1 = SplitMix64::new(2026_1222);
        let x_bench = rng1.fill_normal(B1 * D1, 1.0_f32);
        let z0_sample = vec![0.0_f64; D1];

        println!(
            "\n--- PART 1A: Anderson (m={ANDERSON_M}) vs Picard (d_model={D1}, batch={B1}, tol={TOL1:.0e}) ---"
        );
        println!(
            "Regime: Stiff near-boundary contractive operators (||W_z||_F >> 1, dense Q-rotated coupled modes)"
        );
        println!(
            "{:<11} {:>7} {:>7} {:>8} | {:>10} {:>9} {:>9} | {:>10} {:>9} {:>9} | {:>8} {:>8}",
            "Mode",
            "max_lip",
            "lip_bnd",
            "||J*||_2",
            "Pic Iters",
            "Pic Res",
            "Pic us",
            "And Iters",
            "And Res",
            "And us",
            "Iter Spd",
            "Time Spd"
        );
        println!("{}", "-".repeat(126));

        for &use_ph in &[false, true] {
            let mode_name = if use_ph { "Port-Ham" } else { "Tanh" };
            for &lip in &max_lips {
                let layer = build_stiff_deq_layer(D1, D1, lip, use_ph, ANDERSON_M, TOL1);
                let ops = layer.build_contracted_ops();
                let lip_bnd = ops.effective_lip_bound;

                // Precompute exact per-sample input drive u_x = W_x x + b in f64.
                let mut u_x_f32 = vec![0.0_f32; B1 * D1];
                sgemm_nt(
                    B1,
                    D1,
                    D1,
                    1.0_f32,
                    &x_bench,
                    D1,
                    &layer.w_x,
                    D1,
                    0.0_f32,
                    &mut u_x_f32,
                    D1,
                );
                let mut u_x_batch: Vec<Vec<f64>> = Vec::with_capacity(B1);
                for bi in 0..B1 {
                    let mut row = vec![0.0_f64; D1];
                    for i in 0..D1 {
                        row[i] = (u_x_f32[bi * D1 + i] + layer.b[i]) as f64;
                    }
                    u_x_batch.push(row);
                }

                let anderson_cfg = AndersonConfig {
                    history_m: ANDERSON_M,
                    beta: 1.0_f64,
                    reg: 1e-8_f64,
                    max_iters: MAX_ANDERSON_ITERS,
                    tol: TOL1,
                };

                // Warm-up + collect accuracy & local Jacobian stats.
                let mut pic_iters_sum = 0usize;
                let mut pic_max_res = 0.0_f64;
                let mut pic_conv = 0usize;
                let mut and_iters_sum = 0usize;
                let mut and_max_res = 0.0_f64;
                let mut and_conv = 0usize;
                let mut jac_norm_sum = 0.0_f64;
                let mut max_sol_diff = 0.0_f64;

                for bi in 0..B1 {
                    let ux = &u_x_batch[bi];
                    let rp = picard_iterate(
                        |z| layer.eval_map_f64(&ops, z, ux),
                        &z0_sample,
                        1.0_f64,
                        MAX_PICARD_ITERS,
                        TOL1,
                    );
                    let ra = anderson_accelerate(
                        |z| layer.eval_map_f64(&ops, z, ux),
                        &z0_sample,
                        &anderson_cfg,
                    );
                    pic_iters_sum += rp.iters;
                    pic_max_res = pic_max_res.max(rp.residual_norm);
                    if rp.converged {
                        pic_conv += 1;
                    }
                    and_iters_sum += ra.iters;
                    and_max_res = and_max_res.max(ra.residual_norm);
                    if ra.converged {
                        and_conv += 1;
                    }
                    let jac = local_jacobian_f64(&layer, &ops, &ra.solution, ux);
                    jac_norm_sum += spectral_norm_power_iter(&jac, D1);
                    if rp.converged && ra.converged {
                        let diff: f64 = rp
                            .solution
                            .iter()
                            .zip(ra.solution.iter())
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f64>()
                            .sqrt();
                        max_sol_diff = max_sol_diff.max(diff);
                    }
                }
                assert_eq!(
                    and_conv, B1,
                    "{mode_name} max_lip={lip}: Anderson failed to converge on all samples"
                );
                if pic_conv == B1 {
                    assert!(
                        max_sol_diff < 5e-4,
                        "{mode_name} max_lip={lip}: Anderson vs Picard solution mismatch {max_sol_diff:.3e}"
                    );
                }

                // Wall-clock timing (average over 5 reps for stable microsecond resolution).
                let reps = 5usize;
                let t_pic_start = Instant::now();
                let mut pic_sink = 0.0_f64;
                for _ in 0..reps {
                    for ux in &u_x_batch {
                        let r = picard_iterate(
                            |z| layer.eval_map_f64(&ops, z, ux),
                            &z0_sample,
                            1.0_f64,
                            MAX_PICARD_ITERS,
                            TOL1,
                        );
                        pic_sink += r.solution[0];
                    }
                }
                black_box(pic_sink);
                let pic_us_batch = t_pic_start.elapsed().as_secs_f64() * 1e6 / (reps as f64);

                let t_and_start = Instant::now();
                let mut and_sink = 0.0_f64;
                for _ in 0..reps {
                    for ux in &u_x_batch {
                        let r = anderson_accelerate(
                            |z| layer.eval_map_f64(&ops, z, ux),
                            &z0_sample,
                            &anderson_cfg,
                        );
                        and_sink += r.solution[0];
                    }
                }
                black_box(and_sink);
                let and_us_batch = t_and_start.elapsed().as_secs_f64() * 1e6 / (reps as f64);

                let pic_mean_iters = (pic_iters_sum as f64) / (B1 as f64);
                let and_mean_iters = (and_iters_sum as f64) / (B1 as f64);
                let mean_jac_norm = jac_norm_sum / (B1 as f64);
                let iter_spd = pic_mean_iters / and_mean_iters.max(1e-9);
                let time_spd = pic_us_batch / and_us_batch.max(1e-9);

                println!(
                    "{:<11} {:>7.2} {:>7.4} {:>8.4} | {:>10.1} {:>9.2e} {:>9.1} | {:>10.1} {:>9.2e} {:>9.1} | {:>7.2}x {:>7.2}x",
                    mode_name,
                    lip,
                    lip_bnd,
                    mean_jac_norm,
                    pic_mean_iters,
                    pic_max_res,
                    pic_us_batch,
                    and_mean_iters,
                    and_max_res,
                    and_us_batch,
                    iter_spd,
                    time_spd
                );
            }
        }

        // Also report isotropic Gaussian random initialization for complete scientific transparency.
        println!("\n--- PART 1A (Control): Default Isotropic Random Init (`ContractiveDeqLayer::new`, d=64, B=16) ---");
        println!(
            "{:<11} {:>7} {:>7} {:>8} | {:>10} {:>9} {:>9} | {:>10} {:>9} {:>9} | {:>8} {:>8}",
            "Mode",
            "max_lip",
            "lip_bnd",
            "||J*||_2",
            "Pic Iters",
            "Pic Res",
            "Pic us",
            "And Iters",
            "And Res",
            "And us",
            "Iter Spd",
            "Time Spd"
        );
        println!("{}", "-".repeat(126));
        for &use_ph in &[false, true] {
            let mode_name = if use_ph { "Port-Ham" } else { "Tanh" };
            for &lip in &max_lips {
                let cfg = ContractiveDeqConfig {
                    d_model: D1,
                    hidden_dim: D1,
                    max_lip: lip,
                    use_port_hamiltonian_contraction: use_ph,
                    anderson_m: ANDERSON_M,
                    max_iters: MAX_ANDERSON_ITERS,
                    tol: TOL1,
                };
                let layer = ContractiveDeqLayer::new(cfg, 7777 + u64::from(use_ph)).unwrap();
                let ops = layer.build_contracted_ops();
                let mut u_x_f32 = vec![0.0_f32; B1 * D1];
                sgemm_nt(
                    B1,
                    D1,
                    D1,
                    1.0_f32,
                    &x_bench,
                    D1,
                    &layer.w_x,
                    D1,
                    0.0_f32,
                    &mut u_x_f32,
                    D1,
                );
                let mut u_x_batch: Vec<Vec<f64>> = Vec::with_capacity(B1);
                for bi in 0..B1 {
                    let mut row = vec![0.0_f64; D1];
                    for i in 0..D1 {
                        row[i] = (u_x_f32[bi * D1 + i] + layer.b[i]) as f64;
                    }
                    u_x_batch.push(row);
                }
                let anderson_cfg = AndersonConfig {
                    history_m: ANDERSON_M,
                    beta: 1.0,
                    reg: 1e-8,
                    max_iters: MAX_ANDERSON_ITERS,
                    tol: TOL1,
                };
                let mut pic_iters = 0usize;
                let mut pic_res = 0.0_f64;
                let mut and_iters = 0usize;
                let mut and_res = 0.0_f64;
                let mut jnorm = 0.0_f64;
                for ux in &u_x_batch {
                    let rp = picard_iterate(
                        |z| layer.eval_map_f64(&ops, z, ux),
                        &z0_sample,
                        1.0,
                        MAX_PICARD_ITERS,
                        TOL1,
                    );
                    pic_iters += rp.iters;
                    pic_res = pic_res.max(rp.residual_norm);
                    let ra = anderson_accelerate(
                        |z| layer.eval_map_f64(&ops, z, ux),
                        &z0_sample,
                        &anderson_cfg,
                    );
                    and_iters += ra.iters;
                    and_res = and_res.max(ra.residual_norm);
                    let jac = local_jacobian_f64(&layer, &ops, &ra.solution, ux);
                    jnorm += spectral_norm_power_iter(&jac, D1);
                }
                let ctrl_reps = 5usize;
                let t0 = Instant::now();
                let mut ctrl_sink = 0.0_f64;
                for _ in 0..ctrl_reps {
                    for ux in &u_x_batch {
                        let r = picard_iterate(
                            |z| layer.eval_map_f64(&ops, z, ux),
                            &z0_sample,
                            1.0,
                            MAX_PICARD_ITERS,
                            TOL1,
                        );
                        ctrl_sink += r.solution[0];
                    }
                }
                let pic_us = t0.elapsed().as_secs_f64() * 1e6 / (ctrl_reps as f64);
                let t1 = Instant::now();
                for _ in 0..ctrl_reps {
                    for ux in &u_x_batch {
                        let r = anderson_accelerate(
                            |z| layer.eval_map_f64(&ops, z, ux),
                            &z0_sample,
                            &anderson_cfg,
                        );
                        ctrl_sink += r.solution[0];
                    }
                }
                black_box(ctrl_sink);
                let and_us = t1.elapsed().as_secs_f64() * 1e6 / (ctrl_reps as f64);
                let pm = (pic_iters as f64) / (B1 as f64);
                let am = (and_iters as f64) / (B1 as f64);
                println!(
                    "{:<11} {:>7.2} {:>7.4} {:>8.4} | {:>10.1} {:>9.2e} {:>9.1} | {:>10.1} {:>9.2e} {:>9.1} | {:>7.2}x {:>7.2}x",
                    mode_name,
                    lip,
                    ops.effective_lip_bound,
                    jnorm / (B1 as f64),
                    pm,
                    pic_res,
                    pic_us,
                    am,
                    and_res,
                    and_us,
                    pm / am.max(1e-9),
                    pic_us / and_us.max(1e-9),
                );
            }
        }

        // --------------------------------------------------------------------
        // PART 1B: Contractive DEQ (O(1) activation memory, 1 tied layer) vs
        //          Explicit 8-Layer Residual MLP Stack on 16D -> 16D Nonlinear
        //          Implicit Equilibrium Task: z* = tanh(A z* + B x + c)
        // --------------------------------------------------------------------
        const D2: usize = 16;
        const N_TRAIN: usize = 256;
        const N_TEST: usize = 128;
        const STEPS: usize = 300;
        const RES_DEPTH: usize = 8;

        // First FD-verify our ExplicitResMlpStack analytical backward pass so baseline is bug-free.
        {
            let mut m = ExplicitResMlpStack::new(4, 3, 101);
            let mut r = SplitMix64::new(202);
            let x_fd = r.fill_normal(2 * 4, 0.9);
            let tgt_fd = r.fill_normal(2 * 4, 0.5);
            let eval_l = |mm: &ExplicitResMlpStack| -> f64 {
                let (out, _) = mm.forward_cached(&x_fd, 2);
                out.iter()
                    .zip(tgt_fd.iter())
                    .map(|(&p, &t)| 0.5 * ((p as f64) - (t as f64)).powi(2))
                    .sum()
            };
            let (out, cache) = m.forward_cached(&x_fd, 2);
            let dout: Vec<f32> = out.iter().zip(tgt_fd.iter()).map(|(&p, &t)| p - t).collect();
            let g = m.backward_batch(&x_fd, &cache, &dout, 2);
            let eps = 2e-3_f32;
            for i in 0..m.w_in.len() {
                let o = m.w_in[i];
                m.w_in[i] = o + eps;
                let lp = eval_l(&m);
                m.w_in[i] = o - eps;
                let lm = eval_l(&m);
                m.w_in[i] = o;
                let fd = (lp - lm) / (2.0 * eps as f64);
                assert!((g.d_w_in[i] as f64 - fd).abs() < 2e-3, "ResMLP d_w_in[{i}] mismatch");
            }
            for l in 0..m.num_layers {
                for i in 0..m.w_res[l].len() {
                    let o = m.w_res[l][i];
                    m.w_res[l][i] = o + eps;
                    let lp = eval_l(&m);
                    m.w_res[l][i] = o - eps;
                    let lm = eval_l(&m);
                    m.w_res[l][i] = o;
                    let fd = (lp - lm) / (2.0 * eps as f64);
                    assert!(
                        (g.d_w_res[l][i] as f64 - fd).abs() < 2e-3,
                        "ResMLP d_w_res[{l}][{i}] mismatch"
                    );
                }
            }
        }

        // Construct ground-truth 16D coupled-oscillator implicit equilibrium system:
        //   z* = tanh(A z* + B x + c),  with ||A||_F = 0.88 (strictly contractive, < 0.92).
        let q16 = random_orthogonal_matrix_f64(D2, 3141_5926);
        let mut a_core = vec![0.0_f64; D2 * D2];
        // 4 coupled damped-oscillator 2x2 blocks + 8 decaying modes in eigenbasis.
        let osc_re = [0.58_f64, 0.36, -0.28, 0.22];
        let osc_im = [0.34_f64, -0.26, 0.22, -0.15];
        for blk in 0..4 {
            let r = 2 * blk;
            let c = 2 * blk + 1;
            a_core[r * D2 + r] = osc_re[blk];
            a_core[c * D2 + c] = osc_re[blk];
            a_core[r * D2 + c] = osc_im[blk];
            a_core[c * D2 + r] = -osc_im[blk];
        }
        for k in 8..D2 {
            a_core[k * D2 + k] = if k % 2 == 0 { 0.14 } else { -0.11 };
        }
        let a_frob = a_core.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut a_core {
            *v *= 0.88_f64 / a_frob;
        }
        let mut tmp16 = vec![0.0_f64; D2 * D2];
        for i in 0..D2 {
            for k in 0..D2 {
                let qik = q16[i * D2 + k];
                for j in 0..D2 {
                    tmp16[i * D2 + j] += qik * a_core[k * D2 + j];
                }
            }
        }
        let mut a_true = vec![0.0_f64; D2 * D2];
        for i in 0..D2 {
            for j in 0..D2 {
                let mut acc = 0.0_f64;
                for k in 0..D2 {
                    acc += tmp16[i * D2 + k] * q16[j * D2 + k];
                }
                a_true[i * D2 + j] = acc;
            }
        }
        let a_spec = spectral_norm_power_iter(&a_true, D2);

        let mut drng = SplitMix64::new(2026_0888);
        let b_true: Vec<f64> = (0..(D2 * D2))
            .map(|_| (drng.next_normal() as f64) * (0.90_f64 / (D2 as f64).sqrt()))
            .collect();
        let c_true: Vec<f64> = (0..D2)
            .map(|_| (drng.next_normal() as f64) * 0.15_f64)
            .collect();

        let solve_gt_dataset = |n_samples: usize, seed: u64| -> (Vec<f32>, Vec<f32>) {
            let mut rng = SplitMix64::new(seed);
            let x_data = rng.fill_normal(n_samples * D2, 1.0_f32);
            let mut z_data = vec![0.0_f32; n_samples * D2];
            let gt_cfg = AndersonConfig {
                history_m: 6,
                beta: 1.0,
                reg: 1e-10,
                max_iters: 200,
                tol: 1e-12,
            };
            let z0 = vec![0.0_f64; D2];
            for s in 0..n_samples {
                let x_row = &x_data[s * D2..(s + 1) * D2];
                let mut bx = vec![0.0_f64; D2];
                for i in 0..D2 {
                    let mut acc = c_true[i];
                    for j in 0..D2 {
                        acc += b_true[i * D2 + j] * (x_row[j] as f64);
                    }
                    bx[i] = acc;
                }
                let sol = anderson_accelerate(
                    |z| {
                        let mut out = vec![0.0_f64; D2];
                        for i in 0..D2 {
                            let mut acc = bx[i];
                            let row = i * D2;
                            for j in 0..D2 {
                                acc += a_true[row + j] * z[j];
                            }
                            out[i] = acc.tanh();
                        }
                        out
                    },
                    &z0,
                    &gt_cfg,
                );
                assert!(sol.converged, "Ground-truth solver failed on sample {s}");
                for i in 0..D2 {
                    z_data[s * D2 + i] = sol.solution[i] as f32;
                }
            }
            (x_data, z_data)
        };

        let (x_train, y_train) = solve_gt_dataset(N_TRAIN, 1111_2222);
        let (x_test, y_test) = solve_gt_dataset(N_TEST, 3333_4444);

        let mse_fn = |pred: &[f32], target: &[f32]| -> f64 {
            let sq: f64 = pred
                .iter()
                .zip(target.iter())
                .map(|(&p, &t)| ((p as f64) - (t as f64)).powi(2))
                .sum();
            sq / (pred.len() as f64)
        };

        let cosine_lr = |step: usize, total: usize, lr_max: f32, lr_min: f32| -> f32 {
            let frac = (step as f32) / (total.max(1) as f32);
            lr_min + 0.5_f32 * (lr_max - lr_min) * (1.0_f32 + (std::f32::consts::PI * frac).cos())
        };

        // --- Model 1: ContractiveDeqLayer (Tanh, 1 tied layer, O(1) memory) ---
        let deq_tanh_cfg = ContractiveDeqConfig {
            d_model: D2,
            hidden_dim: D2,
            max_lip: 0.92,
            use_port_hamiltonian_contraction: false,
            anderson_m: 5,
            max_iters: 120,
            tol: 1e-6,
        };
        let mut deq_tanh = ContractiveDeqLayer::new(deq_tanh_cfg, 4242).unwrap();
        let mut opt_deq_tanh = DeqAdamState::new(&deq_tanh);
        let deq_params = deq_tanh.w_z.len() + deq_tanh.w_x.len() + deq_tanh.b.len();

        let (init_pred_dt, _) = deq_tanh.forward_batch(&x_train, N_TRAIN);
        let init_mse_dt = mse_fn(&init_pred_dt, &y_train);
        let mut dt_bwd_iters_sum = 0usize;
        let grad_scale_train = 2.0_f32 / ((N_TRAIN * D2) as f32);
        let mut dz_buf = vec![0.0_f32; N_TRAIN * D2];

        for step in 0..STEPS {
            let (z_star, stats) = deq_tanh.forward_batch(&x_train, N_TRAIN);
            assert!(stats.all_converged, "DEQ-Tanh forward diverged at step {step}");
            for i in 0..z_star.len() {
                dz_buf[i] = grad_scale_train * (z_star[i] - y_train[i]);
            }
            let (_dx, grads, bwd_max_it) = deq_tanh.backward_batch(&x_train, &z_star, &dz_buf, N_TRAIN);
            dt_bwd_iters_sum += bwd_max_it;
            let lr = cosine_lr(step, STEPS, 0.035_f32, 0.003_f32);
            opt_deq_tanh.step(&mut deq_tanh, &grads, lr);
        }
        let (tr_pred_dt, tr_stats_dt) = deq_tanh.forward_batch(&x_train, N_TRAIN);
        let (te_pred_dt, te_stats_dt) = deq_tanh.forward_batch(&x_test, N_TEST);
        let tr_mse_dt = mse_fn(&tr_pred_dt, &y_train);
        let te_mse_dt = mse_fn(&te_pred_dt, &y_test);

        // --- Model 2: ContractiveDeqLayer (Port-Hamiltonian, 1 tied layer, O(1) memory) ---
        let deq_ph_cfg = ContractiveDeqConfig {
            d_model: D2,
            hidden_dim: D2,
            max_lip: 0.92,
            use_port_hamiltonian_contraction: true,
            anderson_m: 5,
            max_iters: 120,
            tol: 1e-6,
        };
        let mut deq_ph = ContractiveDeqLayer::new(deq_ph_cfg, 4243).unwrap();
        let mut opt_deq_ph = DeqAdamState::new(&deq_ph);
        let mut dp_bwd_iters_sum = 0usize;

        for step in 0..STEPS {
            let (z_star, stats) = deq_ph.forward_batch(&x_train, N_TRAIN);
            assert!(stats.all_converged, "DEQ-PH forward diverged at step {step}");
            for i in 0..z_star.len() {
                dz_buf[i] = grad_scale_train * (z_star[i] - y_train[i]);
            }
            let (_dx, grads, bwd_max_it) = deq_ph.backward_batch(&x_train, &z_star, &dz_buf, N_TRAIN);
            dp_bwd_iters_sum += bwd_max_it;
            let lr = cosine_lr(step, STEPS, 0.035_f32, 0.003_f32);
            opt_deq_ph.step(&mut deq_ph, &grads, lr);
        }
        let (tr_pred_dp, _) = deq_ph.forward_batch(&x_train, N_TRAIN);
        let (te_pred_dp, te_stats_dp) = deq_ph.forward_batch(&x_test, N_TEST);
        let tr_mse_dp = mse_fn(&tr_pred_dp, &y_train);
        let te_mse_dp = mse_fn(&te_pred_dp, &y_test);

        // --- Model 3: Explicit 8-Layer Residual MLP Stack (O(L) activation cache) ---
        let mut res_mlp = ExplicitResMlpStack::new(D2, RES_DEPTH, 4244);
        let mut opt_res = ResMlpAdam::new(&res_mlp);
        let res_params = res_mlp.param_count();

        for step in 0..STEPS {
            let (out, cache) = res_mlp.forward_cached(&x_train, N_TRAIN);
            for i in 0..out.len() {
                dz_buf[i] = grad_scale_train * (out[i] - y_train[i]);
            }
            let grads = res_mlp.backward_batch(&x_train, &cache, &dz_buf, N_TRAIN);
            let lr = cosine_lr(step, STEPS, 0.025_f32, 0.002_f32);
            opt_res.step(&mut res_mlp, &grads, lr);
        }
        let (tr_pred_res, _) = res_mlp.forward_cached(&x_train, N_TRAIN);
        let (te_pred_res, _) = res_mlp.forward_cached(&x_test, N_TEST);
        let tr_mse_res = mse_fn(&tr_pred_res, &y_train);
        let te_mse_res = mse_fn(&te_pred_res, &y_test);

        // Latency benchmarks on held-out N_TEST = 128 (averaged over 20 reps after warm-up).
        let latency_reps = 20usize;
        let dz_test: Vec<f32> = te_pred_dt
            .iter()
            .zip(y_test.iter())
            .map(|(&p, &t)| 2.0_f32 * (p - t) / ((N_TEST * D2) as f32))
            .collect();

        // DEQ-Tanh forward & IFT backward latency
        let t0 = Instant::now();
        let mut sink = 0.0_f32;
        for _ in 0..latency_reps {
            let (z, _) = deq_tanh.forward_batch(&x_test, N_TEST);
            sink += z[0];
        }
        let dt_fwd_us = t0.elapsed().as_secs_f64() * 1e6 / ((latency_reps * N_TEST) as f64);

        let mut dt_test_bwd_max_it = 0usize;
        let t1 = Instant::now();
        for _ in 0..latency_reps {
            let (dx, _g, it) = deq_tanh.backward_batch(&x_test, &te_pred_dt, &dz_test, N_TEST);
            dt_test_bwd_max_it = it;
            sink += dx[0];
        }
        let dt_bwd_us = t1.elapsed().as_secs_f64() * 1e6 / ((latency_reps * N_TEST) as f64);

        // DEQ-PH forward & IFT backward latency
        let t2 = Instant::now();
        for _ in 0..latency_reps {
            let (z, _) = deq_ph.forward_batch(&x_test, N_TEST);
            sink += z[0];
        }
        let dp_fwd_us = t2.elapsed().as_secs_f64() * 1e6 / ((latency_reps * N_TEST) as f64);

        let mut dp_test_bwd_max_it = 0usize;
        let t3 = Instant::now();
        for _ in 0..latency_reps {
            let (dx, _g, it) = deq_ph.backward_batch(&x_test, &te_pred_dp, &dz_test, N_TEST);
            dp_test_bwd_max_it = it;
            sink += dx[0];
        }
        let dp_bwd_us = t3.elapsed().as_secs_f64() * 1e6 / ((latency_reps * N_TEST) as f64);

        // ResMLP-8 forward & backward latency
        let t4 = Instant::now();
        let mut last_res_cache = None;
        for _ in 0..latency_reps {
            let (y, c) = res_mlp.forward_cached(&x_test, N_TEST);
            sink += y[0];
            last_res_cache = Some(c);
        }
        let res_fwd_us = t4.elapsed().as_secs_f64() * 1e6 / ((latency_reps * N_TEST) as f64);

        let res_cache = last_res_cache.unwrap();
        let t5 = Instant::now();
        for _ in 0..latency_reps {
            let g = res_mlp.backward_batch(&x_test, &res_cache, &dz_test, N_TEST);
            sink += g.d_b_in[0];
        }
        let res_bwd_us = t5.elapsed().as_secs_f64() * 1e6 / ((latency_reps * N_TEST) as f64);
        black_box(sink);

        // Memory accounting (bytes per sample retained from forward for backward):
        // - DEQ: only 1 fixed-point state z* ∈ R^16 = 64 bytes/sample (O(1) w.r.t. solver iterations!).
        // - ResMLP-8: 8 layer input states h_0..h_7 (512 B/sample) + 8 tanh(a_l) caches (512 B/sample)
        //   = 1,024 B/sample (8x state count, 16x total activation cache bytes!).
        let deq_act_bytes_per_sample = D2 * std::mem::size_of::<f32>();
        let res_state_bytes_per_sample = RES_DEPTH * D2 * std::mem::size_of::<f32>();
        let res_total_cache_bytes_per_sample = 2 * RES_DEPTH * D2 * std::mem::size_of::<f32>();

        println!(
            "\n--- PART 1B: Contractive DEQ (1 Tied Layer, O(1) Mem) vs Explicit {RES_DEPTH}-Layer ResMLP ---"
        );
        println!(
            "Task: 16D->16D coupled-oscillator equilibrium z* = tanh(A z* + B x + c), ||A||_F=0.88, ||A||_2={a_spec:.3}"
        );
        println!(
            "Dataset: N_train={N_TRAIN}, N_test={N_TEST}, Adam steps={STEPS}, initial train MSE={init_mse_dt:.5}"
        );
        println!(
            "{:<22} {:>7} {:>14} {:>11} {:>11} {:>10} {:>10} {:>11} {:>10}",
            "Model",
            "Params",
            "Act Cache/samp",
            "Train MSE",
            "Test MSE",
            "Fwd us/s",
            "Bwd us/s",
            "Fwd/Bwd It",
            "Eff Lip"
        );
        println!("{}", "-".repeat(118));
        println!(
            "{:<22} {:>7} {:>14} {:>11.6} {:>11.6} {:>10.2} {:>10.2} {:>5.1}/{:<5} {:>10.4}",
            "DEQ-Tanh (1 tied)",
            deq_params,
            format!("1 st ({} B)", deq_act_bytes_per_sample),
            tr_mse_dt,
            te_mse_dt,
            dt_fwd_us,
            dt_bwd_us,
            te_stats_dt.mean_iters,
            dt_test_bwd_max_it,
            deq_tanh.effective_lipschitz_bound()
        );
        println!(
            "{:<22} {:>7} {:>14} {:>11.6} {:>11.6} {:>10.2} {:>10.2} {:>5.1}/{:<5} {:>10.4}",
            "DEQ-PortHam (1 tied)",
            deq_params,
            format!("1 st ({} B)", deq_act_bytes_per_sample),
            tr_mse_dp,
            te_mse_dp,
            dp_fwd_us,
            dp_bwd_us,
            te_stats_dp.mean_iters,
            dp_test_bwd_max_it,
            deq_ph.effective_lipschitz_bound()
        );
        println!(
            "{:<22} {:>7} {:>14} {:>11.6} {:>11.6} {:>10.2} {:>10.2} {:>11} {:>10}",
            "ResMLP-8 (8 untied)",
            res_params,
            format!(
                "8 st ({}/{} B)",
                res_state_bytes_per_sample, res_total_cache_bytes_per_sample
            ),
            tr_mse_res,
            te_mse_res,
            res_fwd_us,
            res_bwd_us,
            "8 / 8",
            "unbounded"
        );
        println!(
            "DEQ-Tanh avg max IFT backward iters during training: {:.2} (train fwd mean iters={:.2}, res={:.2e})",
            (dt_bwd_iters_sum as f64) / (STEPS as f64),
            tr_stats_dt.mean_iters,
            tr_stats_dt.max_residual
        );
        println!(
            "DEQ-PortHam avg max IFT backward iters during training: {:.2}",
            (dp_bwd_iters_sum as f64) / (STEPS as f64)
        );
        println!(
            "Param ratio (ResMLP-8 / DEQ): {:.2}x | Activation state ratio: {}x (cache bytes: {}x)",
            (res_params as f64) / (deq_params as f64),
            RES_DEPTH,
            res_total_cache_bytes_per_sample / deq_act_bytes_per_sample
        );

        assert!(
            te_mse_dt < init_mse_dt * 0.05,
            "DEQ-Tanh should strongly learn equilibrium map: te_mse_dt={te_mse_dt:.6}"
        );
        assert!(deq_tanh.effective_lipschitz_bound() < 0.92);
        assert!(deq_ph.effective_lipschitz_bound() < 0.92);
    }
}
