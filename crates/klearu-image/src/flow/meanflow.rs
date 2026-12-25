//! **System M — MeanFlow / Semigroup Flow Maps** (Geng et al. 2025) for
//! [`FlowImageTransformer`].
//!
//! Learns the interval-averaged velocity field
//!
//! ```text
//! u(x_t, r, t) = (1 / (t - r)) ∫_r^t v(x_τ, τ) dτ,   0 <= r <= t <= 1
//! ```
//!
//! matching Klearu's Rectified-Flow interpolation convention (`flow/backward.rs`):
//!
//! - `x_0 ~ N(0, I)` (pure Gaussian noise at `t = 0`),
//! - `x_1` (clean target latent at `t = 1`),
//! - `x_t = (1 - t) * x_0 + t * x_1`,
//! - instantaneous velocity `v(x_t, t) = dx/dt = x_1 - x_0`.
//!
//! Differentiating `(t - r) * u(x_t, r, t) = ∫_r^t v(x_τ, τ) dτ` along the ODE
//! trajectory `dx/dt = v(x_t, t)` (holding `r` fixed) yields the exact **MeanFlow PDE
//! identity**:
//!
//! ```text
//! u(x_t, r, t) = v(x_t, t) - (t - r) * (v(x_t, t) · ∇_x u(x_t, r, t) + ∂_t u(x_t, r, t))
//! ```
//!
//! When `r == t` (sampled with probability [`MeanFlowConfig::flow_ratio`]), the JVP
//! term vanishes identically and the objective reduces bit-for-bit to standard
//! Rectified Flow Matching (`u_tgt == v`).
//!
//! Integrating [`FlowImageTransformer`] requires zero architecture changes via
//! midpoint time conditioning `t_mid = 0.5 * (r + t)` (plus an optional zero-initialized
//! [`SpanModulationAdapter`] for explicit `(r, t, t - r)` span conditioning), enabling
//! 1-NFE and N-step semigroup sampling via [`sample_meanflow_field`] and
//! [`sample_meanflow_latents`].

use std::path::{Path, PathBuf};

use rand::{Rng, SeedableRng};

use crate::error::{ImageGenError, Result};
use crate::flow::backward::{
    build_rectified_flow_targets, flow_backward, flow_forward_train, pair_noise_sinkhorn_ot,
    sample_standard_normal, FlowBatchInput,
};
use crate::flow::model::{patchify_latents, unpatchify_latents, FlowImageTransformer};
use crate::flow::optim::{FlowAdamW, FlowEma, FlowGradients};
use crate::flow::sample::{eval_velocity_cfg, flow_time_schedule, FlowSampleConfig};

/// Anchoring convention for the MeanFlow average-velocity PDE.
///
/// - [`Self::ForwardStart`] (default): Start-anchored forward semigroup
///   `u(x_r, r, t) = (1 / (t - r)) ∫_r^t v(x_τ, τ) dτ` evaluated at `(x_r, t_in = r)`,
///   satisfying the exact forward PDE `u(x_r, r, t) = v(x_r, r) + (t - r) * D_{(v, 1)_r} u(x_r, r, t)`
///   matching Klearu's `0 (noise) -> 1 (clean)` forward sampler `x_t = x_r + (t - r) * u(x_r, r, t)`.
/// - [`Self::BackwardEnd`]: Endpoint-anchored MeanFlow evaluated at `(x_t, t_mid = 0.5 * (r + t))`,
///   satisfying `u(x_t, r, t) = v(x_t, t) - (t - r) * D_{(v, 1)_t} u(x_t, r, t)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum MeanFlowAnchor {
    #[default]
    ForwardStart,
    BackwardEnd,
}

/// Hyperparameters for System M MeanFlow training (Geng et al. 2025).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MeanFlowConfig {
    /// Probability of sampling the boundary condition `r == t` (standard Rectified Flow).
    pub flow_ratio: f32,
    /// Finite-difference step size `eps` for directional JVP evaluation.
    pub jvp_eps: f32,
    /// Adaptive L2 loss exponent `p` in `w = 1 / (||u_pred - u_tgt||^2 + c)^p` (`0.0` = unweighted MSE).
    pub adaptive_p: f32,
    /// Adaptive L2 loss stability floor `c > 0`.
    pub adaptive_c: f32,
    /// Mean of the logit-normal distribution used to sample `(r, t)`.
    pub logit_mean: f32,
    /// Standard deviation of the logit-normal distribution used to sample `(r, t)`.
    pub logit_std: f32,
    /// Symmetric elementwise clip magnitude on the JVP vector (`<= 0.0` disables clipping).
    pub jvp_clip: f32,
    /// Anchoring convention (`ForwardStart` by default).
    #[serde(default)]
    pub anchor: MeanFlowAnchor,
}

impl Default for MeanFlowConfig {
    fn default() -> Self {
        Self {
            flow_ratio: 0.25_f32,
            jvp_eps: 1e-3_f32,
            adaptive_p: 1.0_f32,
            adaptive_c: 1e-3_f32,
            logit_mean: -0.4_f32,
            logit_std: 1.0_f32,
            jvp_clip: 10.0_f32,
            anchor: MeanFlowAnchor::ForwardStart,
        }
    }
}

impl MeanFlowConfig {
    /// Validate numerical ranges of all MeanFlow hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !self.flow_ratio.is_finite() || self.flow_ratio < 0.0_f32 || self.flow_ratio > 1.0_f32 {
            return Err(ImageGenError::Config(format!(
                "MeanFlowConfig.flow_ratio must be in [0, 1], got {}",
                self.flow_ratio
            )));
        }
        if !self.jvp_eps.is_finite() || self.jvp_eps <= 0.0_f32 {
            return Err(ImageGenError::Config(format!(
                "MeanFlowConfig.jvp_eps must be finite and > 0, got {}",
                self.jvp_eps
            )));
        }
        if !self.adaptive_p.is_finite() || self.adaptive_p < 0.0_f32 {
            return Err(ImageGenError::Config(format!(
                "MeanFlowConfig.adaptive_p must be finite and >= 0, got {}",
                self.adaptive_p
            )));
        }
        if !self.adaptive_c.is_finite() || self.adaptive_c <= 0.0_f32 {
            return Err(ImageGenError::Config(format!(
                "MeanFlowConfig.adaptive_c must be finite and > 0, got {}",
                self.adaptive_c
            )));
        }
        if !self.logit_mean.is_finite() || !self.logit_std.is_finite() || self.logit_std <= 0.0_f32 {
            return Err(ImageGenError::Config(format!(
                "MeanFlowConfig logit_mean/logit_std must be finite with logit_std > 0, got ({}, {})",
                self.logit_mean, self.logit_std
            )));
        }
        if !self.jvp_clip.is_finite() {
            return Err(ImageGenError::Config(format!(
                "MeanFlowConfig.jvp_clip must be finite, got {}",
                self.jvp_clip
            )));
        }
        Ok(())
    }
}

/// Scalar diagnostics returned by one MeanFlow training step.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct MeanFlowMetrics {
    /// Mean stop-gradient adaptive weighted loss across the batch.
    pub loss: f32,
    /// Unweighted mean squared error `mean((u_pred - u_tgt)^2)`.
    pub raw_mse: f32,
    /// Average time interval span `mean(t - r)` over the batch.
    pub mean_span: f32,
    /// Root-mean-square magnitude of the directional JVP across non-zero-span samples.
    pub jvp_rms: f32,
    /// Fraction of batch examples that fell on the `r == t` Rectified-Flow boundary.
    pub flow_fraction: f32,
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
fn sample_logit_normal_scalar(rng: &mut impl Rng, mean: f32, std: f32) -> f32 {
    let u1 = rng.gen::<f32>().clamp(1e-7_f32, 1.0_f32 - 1e-7_f32);
    let u2 = rng.gen::<f32>();
    let z = (-2.0_f32 * u1.ln()).sqrt() * (2.0_f32 * std::f32::consts::PI * u2).cos();
    let logit = mean + std * z;
    sigmoid_f32(logit).clamp(1e-4_f32, 1.0_f32 - 1e-4_f32)
}

/// Draw a time interval `(r, t)` with `0.0 <= r <= t <= 1.0` from a logit-normal
/// distribution, collapsing to the standard Flow-Matching boundary `r == t` with
/// probability `cfg.flow_ratio`.
pub fn sample_r_t_pair(rng: &mut impl Rng, cfg: &MeanFlowConfig) -> (f32, f32) {
    let a = sample_logit_normal_scalar(rng, cfg.logit_mean, cfg.logit_std);
    let b = sample_logit_normal_scalar(rng, cfg.logit_mean, cfg.logit_std);
    let (r, t) = if a <= b { (a, b) } else { (b, a) };
    let ratio = cfg.flow_ratio.clamp(0.0_f32, 1.0_f32);
    if ratio >= 1.0_f32 || (ratio > 0.0_f32 && rng.gen::<f32>() < ratio) {
        (t, t)
    } else {
        (r, t)
    }
}

/// Draw a batch of `batch` `(r, t)` interval pairs via [`sample_r_t_pair`].
pub fn sample_r_t_batch(
    batch: usize,
    rng: &mut impl Rng,
    cfg: &MeanFlowConfig,
) -> (Vec<f32>, Vec<f32>) {
    let mut r_batch = Vec::with_capacity(batch);
    let mut t_batch = Vec::with_capacity(batch);
    for _ in 0..batch {
        let (r, t) = sample_r_t_pair(rng, cfg);
        r_batch.push(r);
        t_batch.push(t);
    }
    (r_batch, t_batch)
}

/// Abstract average-velocity field `u(x, r, t)` over state `x` and interval `[r, t]`.
pub trait MeanFlowField {
    /// Evaluate average velocity `u(x, r, t)` with the same length as `x`.
    fn eval_u(&self, x: &[f32], r: f32, t: f32) -> Vec<f32>;
}

/// Compute the directional Jacobian-vector product
///
/// ```text
/// D_{(v, 1)} u(x, r, t) = v · ∇_x u(x, r, t) + ∂_t u(x, r, t)
/// ```
///
/// via central finite differences `(u(x + eps * v, r, t + eps) - u(x - eps * v, r, t - eps)) / (2 * eps)`,
/// automatically falling back to an in-bounds one-sided difference whenever
/// `t + eps > 1.0` or `t - eps < r`.
pub fn compute_directional_jvp<F: MeanFlowField>(
    field: &F,
    x: &[f32],
    v: &[f32],
    r: f32,
    t: f32,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), v.len(), "x and v must have equal length");
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let h = eps.abs().max(1e-6_f32);

    if t + h <= 1.0_f32 && t - h >= r {
        let mut x_plus = Vec::with_capacity(n);
        let mut x_minus = Vec::with_capacity(n);
        for i in 0..n {
            x_plus.push(x[i] + h * v[i]);
            x_minus.push(x[i] - h * v[i]);
        }
        let u_plus = field.eval_u(&x_plus, r, t + h);
        let u_minus = field.eval_u(&x_minus, r, t - h);
        let inv_2h = 0.5_f32 / h;
        let mut jvp = Vec::with_capacity(n);
        for i in 0..n {
            jvp.push((u_plus[i] - u_minus[i]) * inv_2h);
        }
        return jvp;
    }

    let room_above = (1.0_f32 - t).max(0.0_f32);
    let room_below = (t - r).max(0.0_f32);

    if room_above >= room_below && room_above >= 1e-6_f32 {
        if room_above >= 2.0_f32 * h {
            // 2nd-order 3-point forward difference: (-3 u(0) + 4 u(+h) - u(+2h)) / (2h)
            let mut x1 = Vec::with_capacity(n);
            let mut x2 = Vec::with_capacity(n);
            let two_h = 2.0_f32 * h;
            for i in 0..n {
                x1.push(x[i] + h * v[i]);
                x2.push(x[i] + two_h * v[i]);
            }
            let u0 = field.eval_u(x, r, t);
            let u1 = field.eval_u(&x1, r, t + h);
            let u2 = field.eval_u(&x2, r, t + two_h);
            let inv_2h = 0.5_f32 / h;
            let mut jvp = Vec::with_capacity(n);
            for i in 0..n {
                jvp.push((-3.0_f32 * u0[i] + 4.0_f32 * u1[i] - u2[i]) * inv_2h);
            }
            return jvp;
        }
        let hf = h.min(room_above);
        let mut x_plus = Vec::with_capacity(n);
        for i in 0..n {
            x_plus.push(x[i] + hf * v[i]);
        }
        let u_plus = field.eval_u(&x_plus, r, t + hf);
        let u_curr = field.eval_u(x, r, t);
        let inv_h = 1.0_f32 / hf;
        let mut jvp = Vec::with_capacity(n);
        for i in 0..n {
            jvp.push((u_plus[i] - u_curr[i]) * inv_h);
        }
        jvp
    } else if room_below >= 1e-6_f32 {
        if room_below >= 2.0_f32 * h {
            // 2nd-order 3-point backward difference: (3 u(0) - 4 u(-h) + u(-2h)) / (2h)
            let mut x1 = Vec::with_capacity(n);
            let mut x2 = Vec::with_capacity(n);
            let two_h = 2.0_f32 * h;
            for i in 0..n {
                x1.push(x[i] - h * v[i]);
                x2.push(x[i] - two_h * v[i]);
            }
            let u0 = field.eval_u(x, r, t);
            let u1 = field.eval_u(&x1, r, t - h);
            let u2 = field.eval_u(&x2, r, t - two_h);
            let inv_2h = 0.5_f32 / h;
            let mut jvp = Vec::with_capacity(n);
            for i in 0..n {
                jvp.push((3.0_f32 * u0[i] - 4.0_f32 * u1[i] + u2[i]) * inv_2h);
            }
            return jvp;
        }
        let hb = h.min(room_below);
        let mut x_minus = Vec::with_capacity(n);
        for i in 0..n {
            x_minus.push(x[i] - hb * v[i]);
        }
        let u_curr = field.eval_u(x, r, t);
        let u_minus = field.eval_u(&x_minus, r, t - hb);
        let inv_h = 1.0_f32 / hb;
        let mut jvp = Vec::with_capacity(n);
        for i in 0..n {
            jvp.push((u_curr[i] - u_minus[i]) * inv_h);
        }
        jvp
    } else {
        vec![0.0_f32; n]
    }
}

/// Compute the start-anchored forward directional Jacobian-vector product
///
/// ```text
/// D_{(v, 1)_r} u(x, r, t) = v · ∇_x u(x, r, t) + ∂_r u(x, r, t)
/// ```
///
/// holding `t` fixed via central finite differences when `0 <= r - h` and
/// `r + h <= t`, falling back to 2nd-order 3-point one-sided differences near
/// the boundaries `r = 0` or `r = t` (and 1st-order when the interval is narrower
/// than `2 * eps`).
pub fn compute_forward_directional_jvp<F: MeanFlowField>(
    field: &F,
    x: &[f32],
    v: &[f32],
    r: f32,
    t: f32,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), v.len(), "x and v must have equal length");
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let h = eps.abs().max(1e-6_f32);

    if r + h <= t && r - h >= 0.0_f32 {
        let mut x_plus = Vec::with_capacity(n);
        let mut x_minus = Vec::with_capacity(n);
        for i in 0..n {
            x_plus.push(x[i] + h * v[i]);
            x_minus.push(x[i] - h * v[i]);
        }
        let u_plus = field.eval_u(&x_plus, r + h, t);
        let u_minus = field.eval_u(&x_minus, r - h, t);
        let inv_2h = 0.5_f32 / h;
        let mut jvp = Vec::with_capacity(n);
        for i in 0..n {
            jvp.push((u_plus[i] - u_minus[i]) * inv_2h);
        }
        return jvp;
    }

    let room_above = (t - r).max(0.0_f32);
    let room_below = r.max(0.0_f32);

    if room_above >= room_below && room_above >= 1e-6_f32 {
        if room_above >= 2.0_f32 * h {
            let mut x1 = Vec::with_capacity(n);
            let mut x2 = Vec::with_capacity(n);
            let two_h = 2.0_f32 * h;
            for i in 0..n {
                x1.push(x[i] + h * v[i]);
                x2.push(x[i] + two_h * v[i]);
            }
            let u0 = field.eval_u(x, r, t);
            let u1 = field.eval_u(&x1, r + h, t);
            let u2 = field.eval_u(&x2, r + two_h, t);
            let inv_2h = 0.5_f32 / h;
            let mut jvp = Vec::with_capacity(n);
            for i in 0..n {
                jvp.push((-3.0_f32 * u0[i] + 4.0_f32 * u1[i] - u2[i]) * inv_2h);
            }
            return jvp;
        }
        let hf = h.min(room_above);
        let mut x_plus = Vec::with_capacity(n);
        for i in 0..n {
            x_plus.push(x[i] + hf * v[i]);
        }
        let u_plus = field.eval_u(&x_plus, r + hf, t);
        let u_curr = field.eval_u(x, r, t);
        let inv_h = 1.0_f32 / hf;
        let mut jvp = Vec::with_capacity(n);
        for i in 0..n {
            jvp.push((u_plus[i] - u_curr[i]) * inv_h);
        }
        jvp
    } else if room_below >= 1e-6_f32 {
        if room_below >= 2.0_f32 * h {
            let mut x1 = Vec::with_capacity(n);
            let mut x2 = Vec::with_capacity(n);
            let two_h = 2.0_f32 * h;
            for i in 0..n {
                x1.push(x[i] - h * v[i]);
                x2.push(x[i] - two_h * v[i]);
            }
            let u0 = field.eval_u(x, r, t);
            let u1 = field.eval_u(&x1, r - h, t);
            let u2 = field.eval_u(&x2, r - two_h, t);
            let inv_2h = 0.5_f32 / h;
            let mut jvp = Vec::with_capacity(n);
            for i in 0..n {
                jvp.push((3.0_f32 * u0[i] - 4.0_f32 * u1[i] + u2[i]) * inv_2h);
            }
            return jvp;
        }
        let hb = h.min(room_below);
        let mut x_minus = Vec::with_capacity(n);
        for i in 0..n {
            x_minus.push(x[i] - hb * v[i]);
        }
        let u_curr = field.eval_u(x, r, t);
        let u_minus = field.eval_u(&x_minus, r - hb, t);
        let inv_h = 1.0_f32 / hb;
        let mut jvp = Vec::with_capacity(n);
        for i in 0..n {
            jvp.push((u_curr[i] - u_minus[i]) * inv_h);
        }
        jvp
    } else {
        vec![0.0_f32; n]
    }
}

/// Form the stop-gradient endpoint-anchored MeanFlow regression target
///
/// ```text
/// u_tgt = v - (t - r) * clip(jvp, -jvp_clip, +jvp_clip)
/// ```
///
/// When `r == t`, returns `v.to_vec()` identically (standard Rectified Flow).
/// Passing `jvp_clip <= 0.0` disables clipping.
pub fn meanflow_target(v: &[f32], r: f32, t: f32, jvp: &[f32], jvp_clip: f32) -> Vec<f32> {
    assert_eq!(v.len(), jvp.len(), "v and jvp must have equal length");
    let span = t - r;
    if span == 0.0_f32 {
        return v.to_vec();
    }
    let clip_enabled = jvp_clip > 0.0_f32 && jvp_clip.is_finite();
    let mut out = Vec::with_capacity(v.len());
    for (&vi, &ji) in v.iter().zip(jvp.iter()) {
        let clean_j = if ji.is_finite() { ji } else { 0.0_f32 };
        let clipped_j = if clip_enabled {
            clean_j.clamp(-jvp_clip, jvp_clip)
        } else {
            clean_j
        };
        out.push(vi - span * clipped_j);
    }
    out
}

/// Form the stop-gradient start-anchored forward MeanFlow regression target
///
/// ```text
/// u_tgt = v + (t - r) * clip(jvp, -jvp_clip, +jvp_clip)
/// ```
///
/// matching Klearu's `0 (noise) -> 1 (clean)` forward semigroup sampler
/// `x_t = x_r + (t - r) * u(x_r, r, t)`, where
/// `jvp = D_{(v, 1)_r} u(x_r, r, t) = v · ∇_x u(x_r, r, t) + ∂_r u(x_r, r, t)`.
///
/// When `r == t`, returns `v.to_vec()` identically (standard Rectified Flow).
/// Passing `jvp_clip <= 0.0` disables clipping.
pub fn meanflow_forward_target(v: &[f32], r: f32, t: f32, jvp: &[f32], jvp_clip: f32) -> Vec<f32> {
    assert_eq!(v.len(), jvp.len(), "v and jvp must have equal length");
    let span = t - r;
    if span == 0.0_f32 {
        return v.to_vec();
    }
    let clip_enabled = jvp_clip > 0.0_f32 && jvp_clip.is_finite();
    let mut out = Vec::with_capacity(v.len());
    for (&vi, &ji) in v.iter().zip(jvp.iter()) {
        let clean_j = if ji.is_finite() { ji } else { 0.0_f32 };
        let clipped_j = if clip_enabled {
            clean_j.clamp(-jvp_clip, jvp_clip)
        } else {
            clean_j
        };
        out.push(vi + span * clipped_j);
    }
    out
}

/// Compute the stop-gradient adaptive MeanFlow L2 loss and exact gradient w.r.t. `u_pred`:
///
/// - `delta_sq = ||u_pred - u_tgt||_2^2`
/// - `raw_mse  = delta_sq / N`
/// - `w        = 1 / (delta_sq + adaptive_c)^adaptive_p` (treated as stop-gradient constant)
/// - `loss     = w * raw_mse`
/// - `d_u_pred = w * (2 / N) * (u_pred - u_tgt)`
///
/// Returns `(weighted_loss, raw_mse, d_u_pred)`. At `adaptive_p == 0.0`, `w == 1.0`
/// and the loss/gradient reduce identically to standard MSE.
pub fn adaptive_meanflow_loss_and_grad(
    u_pred: &[f32],
    u_tgt: &[f32],
    adaptive_p: f32,
    adaptive_c: f32,
) -> (f32, f32, Vec<f32>) {
    assert_eq!(
        u_pred.len(),
        u_tgt.len(),
        "u_pred and u_tgt must have equal length"
    );
    let n = u_pred.len();
    if n == 0 {
        return (0.0_f32, 0.0_f32, Vec::new());
    }

    let mut delta_sq = 0.0_f64;
    for (&p, &t) in u_pred.iter().zip(u_tgt.iter()) {
        let d = (p as f64) - (t as f64);
        delta_sq += d * d;
    }
    let inv_n = 1.0_f64 / (n as f64);
    let raw_mse = delta_sq * inv_n;

    let c = (adaptive_c as f64).max(1e-12_f64);
    let p = (adaptive_p as f64).max(0.0_f64);
    let weight = if p == 0.0_f64 {
        1.0_f64
    } else {
        (delta_sq + c).powf(-p)
    };

    let weighted_loss = (weight * raw_mse) as f32;
    let grad_scale = (weight * 2.0_f64 * inv_n) as f32;
    let mut d_u_pred = Vec::with_capacity(n);
    for (&up, &ut) in u_pred.iter().zip(u_tgt.iter()) {
        d_u_pred.push(grad_scale * (up - ut));
    }

    (weighted_loss, raw_mse as f32, d_u_pred)
}

// ============================================================================
// Optional Lightweight Span Modulation Adapter (Zero-Init Residual on Velocity)
// ============================================================================

/// Lightweight sinusoidal `(r, t, t - r)` span-conditioning residual adapter for
/// retrofitting a pretrained single-time `FlowImageTransformer` with explicit
/// interval-span awareness without modifying any base transformer weights.
///
/// Computes a per-channel affine residual on the base velocity `v_base [N_img, patch_dim]`:
///
/// ```text
/// h = SiLU(W1 @ phi(r, t, t - r) + b1)
/// (delta_scale, delta_shift) = W2 @ h + b2       (zero-initialized)
/// u(x, r, t) = (1 + delta_scale) * v_base + delta_shift
/// ```
///
/// At initialization (`W2 = 0, b2 = 0`), `u(x, r, t) == v_base` identically.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SpanModulationAdapter {
    /// Patch velocity dimension (`patch_dim`).
    pub patch_dim: usize,
    /// Number of sinusoidal frequency pairs per scalar `(r, t, span)`.
    pub num_freqs: usize,
    /// Hidden width of the 2-layer modulation MLP.
    pub hidden_dim: usize,
    /// First layer weights `[hidden_dim, 6 * num_freqs]`.
    pub w1: Vec<f32>,
    /// First layer bias `[hidden_dim]`.
    pub b1: Vec<f32>,
    /// Second layer weights `[2 * patch_dim, hidden_dim]` (zero-initialized).
    pub w2: Vec<f32>,
    /// Second layer bias `[2 * patch_dim]` (zero-initialized).
    pub b2: Vec<f32>,
}

/// Parameter gradients for [`SpanModulationAdapter`].
#[derive(Debug, Clone)]
pub struct SpanModulationGrads {
    pub dw1: Vec<f32>,
    pub db1: Vec<f32>,
    pub dw2: Vec<f32>,
    pub db2: Vec<f32>,
}

impl SpanModulationGrads {
    pub fn zeros_for(adapter: &SpanModulationAdapter) -> Self {
        Self {
            dw1: vec![0.0_f32; adapter.w1.len()],
            db1: vec![0.0_f32; adapter.b1.len()],
            dw2: vec![0.0_f32; adapter.w2.len()],
            db2: vec![0.0_f32; adapter.b2.len()],
        }
    }

    pub fn zero(&mut self) {
        self.dw1.fill(0.0_f32);
        self.db1.fill(0.0_f32);
        self.dw2.fill(0.0_f32);
        self.db2.fill(0.0_f32);
    }

    pub fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.dw1.iter_mut().zip(other.dw1.iter()) {
            *a += b;
        }
        for (a, &b) in self.db1.iter_mut().zip(other.db1.iter()) {
            *a += b;
        }
        for (a, &b) in self.dw2.iter_mut().zip(other.dw2.iter()) {
            *a += b;
        }
        for (a, &b) in self.db2.iter_mut().zip(other.db2.iter()) {
            *a += b;
        }
    }

    pub fn scale(&mut self, factor: f32) {
        for v in &mut self.dw1 {
            *v *= factor;
        }
        for v in &mut self.db1 {
            *v *= factor;
        }
        for v in &mut self.dw2 {
            *v *= factor;
        }
        for v in &mut self.db2 {
            *v *= factor;
        }
    }

    pub fn global_norm(&self) -> f32 {
        let sq: f64 = self
            .dw1
            .iter()
            .chain(self.db1.iter())
            .chain(self.dw2.iter())
            .chain(self.db2.iter())
            .map(|&v| (v as f64) * (v as f64))
            .sum();
        sq.sqrt() as f32
    }

    pub fn average_and_clip(&mut self, divisor: f32, max_norm: f32) -> f32 {
        let inv = if divisor > 0.0_f32 { 1.0_f32 / divisor } else { 1.0_f32 };
        if (inv - 1.0_f32).abs() > 1e-7_f32 {
            self.scale(inv);
        }
        let norm = self.global_norm();
        if max_norm > 0.0_f32 && norm > max_norm && norm.is_finite() {
            self.scale(max_norm / (norm + 1e-6_f32));
        }
        norm
    }

    pub fn sgd_step(&self, adapter: &mut SpanModulationAdapter, lr: f32) {
        for (p, &g) in adapter.w1.iter_mut().zip(self.dw1.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in adapter.b1.iter_mut().zip(self.db1.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in adapter.w2.iter_mut().zip(self.dw2.iter()) {
            *p -= lr * g;
        }
        for (p, &g) in adapter.b2.iter_mut().zip(self.db2.iter()) {
            *p -= lr * g;
        }
    }
}

/// Decoupled AdamW optimizer for [`SpanModulationAdapter`] (decoupled weight decay on
/// `w1, w2`, zero weight decay on `b1, b2`).
#[derive(Debug, Clone)]
pub struct SpanModulationAdamW {
    pub m_w1: Vec<f32>,
    pub v_w1: Vec<f32>,
    pub m_b1: Vec<f32>,
    pub v_b1: Vec<f32>,
    pub m_w2: Vec<f32>,
    pub v_w2: Vec<f32>,
    pub m_b2: Vec<f32>,
    pub v_b2: Vec<f32>,
    pub step: u64,
    pub lr: f32,
    pub weight_decay: f32,
}

impl SpanModulationAdamW {
    pub fn new(adapter: &SpanModulationAdapter, lr: f32, weight_decay: f32) -> Self {
        Self {
            m_w1: vec![0.0_f32; adapter.w1.len()],
            v_w1: vec![0.0_f32; adapter.w1.len()],
            m_b1: vec![0.0_f32; adapter.b1.len()],
            v_b1: vec![0.0_f32; adapter.b1.len()],
            m_w2: vec![0.0_f32; adapter.w2.len()],
            v_w2: vec![0.0_f32; adapter.w2.len()],
            m_b2: vec![0.0_f32; adapter.b2.len()],
            v_b2: vec![0.0_f32; adapter.b2.len()],
            step: 0,
            lr,
            weight_decay,
        }
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    pub fn step(
        &mut self,
        adapter: &mut SpanModulationAdapter,
        grads: &SpanModulationGrads,
        grad_scale: f32,
    ) {
        self.step += 1;
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let s_i32 = self.step.min(i32::MAX as u64) as i32;
        let bc1 = 1.0_f32 - b1.powi(s_i32);
        let bc2 = 1.0_f32 - b2.powi(s_i32);
        let lr = self.lr;
        let wd = self.weight_decay;

        let upd = |p: &mut [f32], gr: &[f32], m: &mut [f32], v: &mut [f32], decay: f32| {
            for i in 0..p.len() {
                let gi = gr[i] * grad_scale;
                m[i] = b1 * m[i] + (1.0_f32 - b1) * gi;
                v[i] = b2 * v[i] + (1.0_f32 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                p[i] -= lr * (mh / (vh.sqrt() + eps) + decay * p[i]);
            }
        };
        upd(&mut adapter.w1, &grads.dw1, &mut self.m_w1, &mut self.v_w1, wd);
        upd(&mut adapter.b1, &grads.db1, &mut self.m_b1, &mut self.v_b1, 0.0_f32);
        upd(&mut adapter.w2, &grads.dw2, &mut self.m_w2, &mut self.v_w2, wd);
        upd(&mut adapter.b2, &grads.db2, &mut self.m_b2, &mut self.v_b2, 0.0_f32);
    }
}

/// Companion sidecar path `<checkpoint>.span_adapter.json` for [`SpanModulationAdapter`].
pub fn span_adapter_path_for(checkpoint_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.span_adapter.json", checkpoint_path.display()))
}

/// Forward cache for [`SpanModulationAdapter::backward`].
#[derive(Debug, Clone)]
pub struct SpanModulationCache {
    pub features: Vec<f32>,
    pub h_pre: Vec<f32>,
    pub h_act: Vec<f32>,
    pub scale: Vec<f32>,
    pub n_tokens: usize,
}

impl SpanModulationAdapter {
    /// Create a zero-output-initialized span adapter.
    pub fn new(patch_dim: usize, num_freqs: usize, hidden_dim: usize, seed: u64) -> Self {
        assert!(patch_dim > 0, "patch_dim must be > 0");
        assert!(num_freqs > 0, "num_freqs must be > 0");
        assert!(hidden_dim > 0, "hidden_dim must be > 0");
        let in_dim = 6 * num_freqs;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let std1 = (2.0_f32 / (in_dim + hidden_dim) as f32).sqrt();
        let mut w1 = Vec::with_capacity(hidden_dim * in_dim);
        for _ in 0..(hidden_dim * in_dim) {
            let u1 = rng.gen::<f32>().clamp(1e-7_f32, 1.0_f32 - 1e-7_f32);
            let u2 = rng.gen::<f32>();
            let z = (-2.0_f32 * u1.ln()).sqrt() * (2.0_f32 * std::f32::consts::PI * u2).cos();
            w1.push(z.clamp(-3.0_f32, 3.0_f32) * std1);
        }
        Self {
            patch_dim,
            num_freqs,
            hidden_dim,
            w1,
            b1: vec![0.0_f32; hidden_dim],
            w2: vec![0.0_f32; 2 * patch_dim * hidden_dim],
            b2: vec![0.0_f32; 2 * patch_dim],
        }
    }

    #[inline]
    pub fn input_dim(&self) -> usize {
        6 * self.num_freqs
    }

    /// Atomically serialize this adapter to a compact JSON sidecar file.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_vec(self)
            .map_err(|e| ImageGenError::Config(format!("serialize SpanModulationAdapter: {e}")))?;
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load and validate a [`SpanModulationAdapter`] from a JSON sidecar file.
    pub fn load_json(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let adapter: Self = serde_json::from_slice(&bytes)
            .map_err(|e| ImageGenError::Config(format!("parse SpanModulationAdapter: {e}")))?;
        if adapter.patch_dim == 0 || adapter.num_freqs == 0 || adapter.hidden_dim == 0 {
            return Err(ImageGenError::Config(
                "SpanModulationAdapter dimensions must be > 0".into(),
            ));
        }
        let in_dim = adapter.input_dim();
        let expected_w1 = adapter.hidden_dim * in_dim;
        let expected_w2 = 2 * adapter.patch_dim * adapter.hidden_dim;
        let expected_b2 = 2 * adapter.patch_dim;
        if adapter.w1.len() != expected_w1
            || adapter.b1.len() != adapter.hidden_dim
            || adapter.w2.len() != expected_w2
            || adapter.b2.len() != expected_b2
        {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!(
                    "w1={expected_w1}, b1={}, w2={expected_w2}, b2={expected_b2}",
                    adapter.hidden_dim
                ),
                got: format!(
                    "w1={}, b1={}, w2={}, b2={}",
                    adapter.w1.len(),
                    adapter.b1.len(),
                    adapter.w2.len(),
                    adapter.b2.len()
                ),
            });
        }
        Ok(adapter)
    }

    /// Blend `src` into `self` with exponential moving average factor `decay`.
    pub fn ema_update(&mut self, src: &Self, decay: f32) {
        let d = decay.clamp(0.0_f32, 0.99999_f32);
        let one_m_d = 1.0_f32 - d;
        for (a, &b) in self.w1.iter_mut().zip(src.w1.iter()) {
            *a = d * *a + one_m_d * b;
        }
        for (a, &b) in self.b1.iter_mut().zip(src.b1.iter()) {
            *a = d * *a + one_m_d * b;
        }
        for (a, &b) in self.w2.iter_mut().zip(src.w2.iter()) {
            *a = d * *a + one_m_d * b;
        }
        for (a, &b) in self.b2.iter_mut().zip(src.b2.iter()) {
            *a = d * *a + one_m_d * b;
        }
    }

    /// Encode `(r, t, t - r)` into `6 * num_freqs` sinusoidal Fourier features.
    pub fn encode_interval(&self, r: f32, t: f32) -> Vec<f32> {
        let nf = self.num_freqs;
        let span = t - r;
        let scalars = [r, t, span];
        let mut feat = Vec::with_capacity(6 * nf);
        for &s in &scalars {
            for k in 0..nf {
                let freq = std::f32::consts::PI * (2.0_f32).powi(k as i32);
                let (sn, cs) = (s * freq).sin_cos();
                feat.push(cs);
                feat.push(sn);
            }
        }
        feat
    }

    /// Apply interval modulation to `v_base` (`[n_tokens * patch_dim]`), returning
    /// `(modulated_velocity, cache)`.
    pub fn forward(&self, v_base: &[f32], r: f32, t: f32) -> (Vec<f32>, SpanModulationCache) {
        let pd = self.patch_dim;
        assert_eq!(
            v_base.len() % pd,
            0,
            "v_base length {} must be a multiple of patch_dim {}",
            v_base.len(),
            pd
        );
        let n_tokens = v_base.len() / pd;
        let in_dim = self.input_dim();
        let hd = self.hidden_dim;
        let features = self.encode_interval(r, t);

        let mut h_pre = vec![0.0_f32; hd];
        let mut h_act = vec![0.0_f32; hd];
        for i in 0..hd {
            let mut acc = self.b1[i];
            let row = &self.w1[i * in_dim..(i + 1) * in_dim];
            for j in 0..in_dim {
                acc += row[j] * features[j];
            }
            h_pre[i] = acc;
            h_act[i] = acc * sigmoid_f32(acc);
        }

        let mut mod_out = vec![0.0_f32; 2 * pd];
        for i in 0..(2 * pd) {
            let mut acc = self.b2[i];
            let row = &self.w2[i * hd..(i + 1) * hd];
            for j in 0..hd {
                acc += row[j] * h_act[j];
            }
            mod_out[i] = acc;
        }
        let scale = mod_out[..pd].to_vec();
        let shift = &mod_out[pd..2 * pd];

        let mut out = vec![0.0_f32; v_base.len()];
        for tok in 0..n_tokens {
            let base = tok * pd;
            for c in 0..pd {
                out[base + c] = (1.0_f32 + scale[c]) * v_base[base + c] + shift[c];
            }
        }
        let cache = SpanModulationCache {
            features,
            h_pre,
            h_act,
            scale,
            n_tokens,
        };
        (out, cache)
    }

    /// Exact analytical reverse-mode pass returning `d_v_base` and accumulating into `grads`.
    pub fn backward(
        &self,
        v_base: &[f32],
        cache: &SpanModulationCache,
        d_out: &[f32],
        grads: &mut SpanModulationGrads,
    ) -> Vec<f32> {
        let pd = self.patch_dim;
        let hd = self.hidden_dim;
        let in_dim = self.input_dim();
        assert_eq!(v_base.len(), d_out.len());
        assert_eq!(v_base.len(), cache.n_tokens * pd);

        let mut d_v_base = vec![0.0_f32; v_base.len()];
        let mut d_mod = vec![0.0_f32; 2 * pd];
        for tok in 0..cache.n_tokens {
            let base = tok * pd;
            for c in 0..pd {
                let go = d_out[base + c];
                d_v_base[base + c] = go * (1.0_f32 + cache.scale[c]);
                d_mod[c] += go * v_base[base + c];
                d_mod[pd + c] += go;
            }
        }

        let mut d_h_act = vec![0.0_f32; hd];
        for i in 0..(2 * pd) {
            let dm = d_mod[i];
            grads.db2[i] += dm;
            let w_row = &self.w2[i * hd..(i + 1) * hd];
            let dw_row = &mut grads.dw2[i * hd..(i + 1) * hd];
            for j in 0..hd {
                dw_row[j] += dm * cache.h_act[j];
                d_h_act[j] += dm * w_row[j];
            }
        }

        for i in 0..hd {
            let x = cache.h_pre[i];
            let sig = sigmoid_f32(x);
            let dsilu = sig * (1.0_f32 + x * (1.0_f32 - sig));
            let dh = d_h_act[i] * dsilu;
            grads.db1[i] += dh;
            let dw_row = &mut grads.dw1[i * in_dim..(i + 1) * in_dim];
            for j in 0..in_dim {
                dw_row[j] += dh * cache.features[j];
            }
        }

        d_v_base
    }
}

// ============================================================================
// Seamless FlowImageTransformer Integration (Zero Breaking Changes)
// ============================================================================

/// Zero-overhead adapter exposing a [`FlowImageTransformer`] (with fixed
/// single-example conditioning) as a [`MeanFlowField`] via start-anchored
/// (`t_in = r`, default) or midpoint (`t_in = 0.5 * (r + t)`) time conditioning
/// and optional [`SpanModulationAdapter`].
pub struct MeanFlowModelWrapper<'a> {
    pub model: &'a FlowImageTransformer,
    pub text_cond: &'a [f32],
    pub pooled_cond: &'a [f32],
    pub drop_cond: bool,
    pub ref_latents: Option<&'a [f32]>,
    pub l_text: usize,
    pub span_adapter: Option<&'a SpanModulationAdapter>,
    pub anchor: MeanFlowAnchor,
}

impl<'a> MeanFlowModelWrapper<'a> {
    pub fn new(
        model: &'a FlowImageTransformer,
        text_cond: &'a [f32],
        pooled_cond: &'a [f32],
        drop_cond: bool,
        ref_latents: Option<&'a [f32]>,
        l_text: usize,
    ) -> Self {
        Self {
            model,
            text_cond,
            pooled_cond,
            drop_cond,
            ref_latents,
            l_text,
            span_adapter: None,
            anchor: MeanFlowAnchor::ForwardStart,
        }
    }

    pub fn with_span_adapter(mut self, adapter: &'a SpanModulationAdapter) -> Self {
        self.span_adapter = Some(adapter);
        self
    }

    pub fn with_anchor(mut self, anchor: MeanFlowAnchor) -> Self {
        self.anchor = anchor;
        self
    }
}

impl<'a> MeanFlowField for MeanFlowModelWrapper<'a> {
    fn eval_u(&self, x: &[f32], r: f32, t: f32) -> Vec<f32> {
        let t_in = match self.anchor {
            MeanFlowAnchor::ForwardStart => r.clamp(0.0_f32, 1.0_f32),
            MeanFlowAnchor::BackwardEnd => (0.5_f32 * (r + t)).clamp(0.0_f32, 1.0_f32),
        };
        let base = self
            .model
            .forward(
                x,
                &[t_in],
                self.text_cond,
                self.pooled_cond,
                &[self.drop_cond],
                self.ref_latents,
                1,
                self.l_text,
            )
            .expect("MeanFlowModelWrapper::eval_u: FlowImageTransformer::forward failed");
        if let Some(adapter) = self.span_adapter {
            let (out, _) = adapter.forward(&base, r, t);
            out
        } else {
            base
        }
    }
}

/// Evaluate one batched MeanFlow forward + stop-gradient JVP + adaptive-loss
/// backward pass directly into `grad` (and optional `span_grads`) for
/// [`FlowImageTransformer`], without stepping the optimizer (supports gradient
/// accumulation across microbatches).
///
/// - When `cfg.anchor == MeanFlowAnchor::ForwardStart` (default): evaluates at
///   start state `x_r = (1 - r) * x0_noise + r * x1_clean` with `t_in = r`,
///   computes central / 3-point boundary directional JVP `D_{(v, 1)_r} u(x_r, r, t)`,
///   and regresses toward `u_tgt = v + (t - r) * clip(jvp)`.
/// - When `cfg.anchor == MeanFlowAnchor::BackwardEnd`: evaluates at endpoint state
///   `x_t = (1 - t) * x0_noise + t * x1_clean` with `t_in = 0.5 * (r + t)`,
///   computes `D_{(v, 1)_t} u(x_t, r, t)`, and regresses toward
///   `u_tgt = v - (t - r) * clip(jvp)`.
///
/// When `span_adapter` is `Some`, modulates both the primary and JVP probe velocities
/// through `SpanModulationAdapter` and accumulates batch-averaged gradients into
/// `span_grads` (when `Some`).
#[allow(clippy::too_many_arguments)]
pub fn meanflow_backward_step_with_adapter(
    model: &FlowImageTransformer,
    grad: &mut FlowGradients,
    input: &FlowBatchInput<'_>,
    x0_noise: &[f32],
    r_batch: &[f32],
    t_batch: &[f32],
    cfg: &MeanFlowConfig,
    span_adapter: Option<&SpanModulationAdapter>,
    mut span_grads: Option<&mut SpanModulationGrads>,
) -> Result<MeanFlowMetrics> {
    cfg.validate()?;
    let batch = input.batch;
    if batch == 0 {
        return Err(ImageGenError::Config("batch size must be > 0".into()));
    }
    if r_batch.len() != batch || t_batch.len() != batch {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("r_batch/t_batch len {batch}"),
            got: format!("({}, {})", r_batch.len(), t_batch.len()),
        });
    }
    let pd = model.config.patch_dim();
    let expected_x_len = batch * model.config.num_image_tokens() * pd;
    if input.x1_clean.len() != expected_x_len {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("x1_clean len {expected_x_len}"),
            got: format!("{}", input.x1_clean.len()),
        });
    }
    if x0_noise.len() != expected_x_len {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("x0_noise len {expected_x_len}"),
            got: format!("{}", x0_noise.len()),
        });
    }
    if let Some(ad) = span_adapter {
        if ad.patch_dim != pd {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("SpanModulationAdapter.patch_dim == {pd}"),
                got: format!("{}", ad.patch_dim),
            });
        }
    }
    for b in 0..batch {
        let r = r_batch[b];
        let t = t_batch[b];
        if !r.is_finite() || !t.is_finite() || r < 0.0_f32 || t > 1.0_f32 || r > t {
            return Err(ImageGenError::Config(format!(
                "invalid MeanFlow interval (r={r}, t={t}) at batch index {b}; expected 0 <= r <= t <= 1"
            )));
        }
    }

    let per_ex = input.x1_clean.len() / batch;
    let is_forward = matches!(cfg.anchor, MeanFlowAnchor::ForwardStart);
    let anchor_ts: &[f32] = if is_forward { r_batch } else { t_batch };
    let (x_anc, v_inst) = build_rectified_flow_targets(input.x1_clean, x0_noise, anchor_ts, batch);
    let t_model: Vec<f32> = r_batch
        .iter()
        .zip(t_batch.iter())
        .map(|(&r, &t)| {
            if is_forward {
                r.clamp(0.0_f32, 1.0_f32)
            } else {
                (0.5_f32 * (r + t)).clamp(0.0_f32, 1.0_f32)
            }
        })
        .collect();

    // 1. Primary training forward pass (cached for analytical backprop).
    let cache = flow_forward_train(
        model,
        &x_anc,
        &t_model,
        input.text_cond,
        input.pooled_cond,
        input.drop_mask,
        input.ref_latents,
        batch,
        input.l_text,
    )?;

    let mut u_preds_mod: Vec<Vec<f32>> = Vec::new();
    let mut scaches: Vec<SpanModulationCache> = Vec::new();
    if let Some(ad) = span_adapter {
        u_preds_mod.reserve(batch);
        scaches.reserve(batch);
        for b in 0..batch {
            let vb = &cache.v_pred[b * per_ex..(b + 1) * per_ex];
            let (ub, sc) = ad.forward(vb, r_batch[b], t_batch[b]);
            u_preds_mod.push(ub);
            scaches.push(sc);
        }
    }

    // 2. Plan batched stop-gradient directional JVP probes for examples with t > r.
    //    Uses at most 2 batched forward passes (`probe_a`, `probe_b`) covering central,
    //    2nd-order 3-point boundary, and 1st-order narrow-interval differences.
    #[derive(Clone, Copy)]
    enum JvpPlan {
        Zero,
        Central { h: f32 },
        Forward3Pt { h: f32 },
        Forward1Pt { hf: f32 },
        Backward3Pt { h: f32 },
        Backward1Pt { hb: f32 },
    }

    let h = cfg.jvp_eps.abs().max(1e-6_f32);
    let mut plans = Vec::with_capacity(batch);
    let mut need_a = false;
    let mut need_b = false;
    let mut flow_count = 0usize;
    let mut span_sum = 0.0_f64;

    let mut x_a = x_anc.clone();
    let mut tm_a = t_model.clone();
    let mut r_a = r_batch.to_vec();
    let mut t_a = t_batch.to_vec();

    let mut x_b = x_anc.clone();
    let mut tm_b = t_model.clone();
    let mut r_b = r_batch.to_vec();
    let mut t_b = t_batch.to_vec();

    let set_probe = |x_dst: &mut [f32],
                     tm_dst: &mut [f32],
                     r_dst: &mut [f32],
                     t_dst: &mut [f32],
                     b: usize,
                     delta: f32| {
        let base = b * per_ex;
        for i in 0..per_ex {
            x_dst[base + i] = x_anc[base + i] + delta * v_inst[base + i];
        }
        let r = r_batch[b];
        let t = t_batch[b];
        if is_forward {
            let rp = (r + delta).clamp(0.0_f32, t);
            r_dst[b] = rp;
            t_dst[b] = t;
            tm_dst[b] = rp.clamp(0.0_f32, 1.0_f32);
        } else {
            let tp = (t + delta).clamp(r, 1.0_f32);
            r_dst[b] = r;
            t_dst[b] = tp;
            tm_dst[b] = (0.5_f32 * (r + tp)).clamp(0.0_f32, 1.0_f32);
        }
    };

    for b in 0..batch {
        let r = r_batch[b];
        let t = t_batch[b];
        let span = t - r;
        span_sum += span as f64;
        if span <= 1e-7_f32 {
            flow_count += 1;
            plans.push(JvpPlan::Zero);
            continue;
        }
        let (can_central, room_above, room_below) = if is_forward {
            (r + h <= t && r - h >= 0.0_f32, (t - r).max(0.0_f32), r.max(0.0_f32))
        } else {
            (t + h <= 1.0_f32 && t - h >= r, (1.0_f32 - t).max(0.0_f32), (t - r).max(0.0_f32))
        };

        if can_central {
            need_a = true;
            need_b = true;
            set_probe(&mut x_a, &mut tm_a, &mut r_a, &mut t_a, b, h);
            set_probe(&mut x_b, &mut tm_b, &mut r_b, &mut t_b, b, -h);
            plans.push(JvpPlan::Central { h });
        } else if room_above >= room_below && room_above >= 1e-6_f32 {
            if room_above >= 2.0_f32 * h {
                need_a = true;
                need_b = true;
                set_probe(&mut x_a, &mut tm_a, &mut r_a, &mut t_a, b, h);
                set_probe(&mut x_b, &mut tm_b, &mut r_b, &mut t_b, b, 2.0_f32 * h);
                plans.push(JvpPlan::Forward3Pt { h });
            } else {
                let hf = h.min(room_above);
                need_a = true;
                set_probe(&mut x_a, &mut tm_a, &mut r_a, &mut t_a, b, hf);
                plans.push(JvpPlan::Forward1Pt { hf });
            }
        } else if room_below >= 1e-6_f32 {
            if room_below >= 2.0_f32 * h {
                need_a = true;
                need_b = true;
                set_probe(&mut x_a, &mut tm_a, &mut r_a, &mut t_a, b, -h);
                set_probe(&mut x_b, &mut tm_b, &mut r_b, &mut t_b, b, -2.0_f32 * h);
                plans.push(JvpPlan::Backward3Pt { h });
            } else {
                let hb = h.min(room_below);
                need_a = true;
                set_probe(&mut x_a, &mut tm_a, &mut r_a, &mut t_a, b, -hb);
                plans.push(JvpPlan::Backward1Pt { hb });
            }
        } else {
            plans.push(JvpPlan::Zero);
        }
    }

    let v_probe_a = if need_a {
        Some(model.forward(
            &x_a,
            &tm_a,
            input.text_cond,
            input.pooled_cond,
            input.drop_mask,
            input.ref_latents,
            batch,
            input.l_text,
        )?)
    } else {
        None
    };
    let v_probe_b = if need_b {
        Some(model.forward(
            &x_b,
            &tm_b,
            input.text_cond,
            input.pooled_cond,
            input.drop_mask,
            input.ref_latents,
            batch,
            input.l_text,
        )?)
    } else {
        None
    };

    // 3. Assemble stop-gradient MeanFlow targets & adaptive-weighted effective target
    //    `v_eff` so `flow_backward` injects the exact per-example adaptive gradient
    //    `(1 / B) * d_v_base_b` with zero modifications to `flow/backward.rs`.
    let mut v_eff = vec![0.0_f32; cache.v_pred.len()];
    let mut loss_sum = 0.0_f64;
    let mut raw_mse_sum = 0.0_f64;
    let mut jvp_sq_sum = 0.0_f64;
    let mut jvp_elem_count = 0usize;
    let mut jvp_buf = vec![0.0_f32; per_ex];
    let inv_b_f32 = 1.0_f32 / (batch as f32);
    let half_per = 0.5_f32 * (per_ex as f32);

    for b in 0..batch {
        let base = b * per_ex;
        let v_base_b = &cache.v_pred[base..base + per_ex];
        let u_pred_b: &[f32] = if span_adapter.is_some() {
            &u_preds_mod[b]
        } else {
            v_base_b
        };
        let v_b = &v_inst[base..base + per_ex];

        let eval_mod = |raw: &[f32], rp: f32, tp: f32| -> Vec<f32> {
            if let Some(ad) = span_adapter {
                ad.forward(raw, rp, tp).0
            } else {
                raw.to_vec()
            }
        };

        match plans[b] {
            JvpPlan::Zero => {
                jvp_buf.fill(0.0_f32);
            }
            JvpPlan::Central { h: hc } => {
                let ua = eval_mod(&v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex], r_a[b], t_a[b]);
                let ub = eval_mod(&v_probe_b.as_ref().expect("v_probe_b missing")[base..base + per_ex], r_b[b], t_b[b]);
                let inv_2h = 0.5_f32 / hc;
                for i in 0..per_ex {
                    let j = (ua[i] - ub[i]) * inv_2h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Forward3Pt { h: hc } => {
                let u1 = eval_mod(&v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex], r_a[b], t_a[b]);
                let u2 = eval_mod(&v_probe_b.as_ref().expect("v_probe_b missing")[base..base + per_ex], r_b[b], t_b[b]);
                let inv_2h = 0.5_f32 / hc;
                for i in 0..per_ex {
                    let j = (-3.0_f32 * u_pred_b[i] + 4.0_f32 * u1[i] - u2[i]) * inv_2h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Forward1Pt { hf } => {
                let ua = eval_mod(&v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex], r_a[b], t_a[b]);
                let inv_h = 1.0_f32 / hf;
                for i in 0..per_ex {
                    let j = (ua[i] - u_pred_b[i]) * inv_h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Backward3Pt { h: hc } => {
                let u1 = eval_mod(&v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex], r_a[b], t_a[b]);
                let u2 = eval_mod(&v_probe_b.as_ref().expect("v_probe_b missing")[base..base + per_ex], r_b[b], t_b[b]);
                let inv_2h = 0.5_f32 / hc;
                for i in 0..per_ex {
                    let j = (3.0_f32 * u_pred_b[i] - 4.0_f32 * u1[i] + u2[i]) * inv_2h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Backward1Pt { hb } => {
                let ua = eval_mod(&v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex], r_a[b], t_a[b]);
                let inv_h = 1.0_f32 / hb;
                for i in 0..per_ex {
                    let j = (u_pred_b[i] - ua[i]) * inv_h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
        }

        let u_tgt_b = if is_forward {
            meanflow_forward_target(v_b, r_batch[b], t_batch[b], &jvp_buf, cfg.jvp_clip)
        } else {
            meanflow_target(v_b, r_batch[b], t_batch[b], &jvp_buf, cfg.jvp_clip)
        };
        let (w_loss_b, raw_mse_b, d_u_b) =
            adaptive_meanflow_loss_and_grad(u_pred_b, &u_tgt_b, cfg.adaptive_p, cfg.adaptive_c);
        loss_sum += w_loss_b as f64;
        raw_mse_sum += raw_mse_b as f64;

        if let Some(ad) = span_adapter {
            let d_v_base_b = if let Some(ref mut sg) = span_grads {
                // Scale d_u_b by (1 / batch) so span_grads matches `grad` as exact
                // gradient of the batch-mean loss `L = (1 / B) * sum_b loss_b`.
                let d_u_scaled: Vec<f32> = d_u_b.iter().map(|&g| g * inv_b_f32).collect();
                let d_v_scaled = ad.backward(v_base_b, &scaches[b], &d_u_scaled, sg);
                d_v_scaled.into_iter().map(|g| g * (batch as f32)).collect::<Vec<f32>>()
            } else {
                let sc = &scaches[b];
                let mut d_v = vec![0.0_f32; per_ex];
                for tok in 0..sc.n_tokens {
                    let tbase = tok * pd;
                    for c in 0..pd {
                        d_v[tbase + c] = d_u_b[tbase + c] * (1.0_f32 + sc.scale[c]);
                    }
                }
                d_v
            };
            for i in 0..per_ex {
                v_eff[base + i] = v_base_b[i] - half_per * d_v_base_b[i];
            }
        } else {
            // `flow_backward` computes `grad_v_pred[b, i] = (2 / (B * per_ex)) * (u_pred[b, i] - v_eff[b, i])`.
            // Choosing `v_eff[b, i] = u_pred[b, i] - 0.5 * per_ex * d_u_b[i]` yields
            // `grad_v_pred[b, i] = (1 / B) * d_u_b[i]` exactly!
            for i in 0..per_ex {
                v_eff[base + i] = u_pred_b[i] - half_per * d_u_b[i];
            }
        }
    }

    let _ = flow_backward(
        model,
        &cache,
        &x_anc,
        input.text_cond,
        input.pooled_cond,
        input.drop_mask,
        input.ref_latents,
        &v_eff,
        grad,
    )?;

    let inv_b = 1.0_f64 / (batch as f64);
    let jvp_rms = if jvp_elem_count > 0 {
        (jvp_sq_sum / (jvp_elem_count as f64)).sqrt() as f32
    } else {
        0.0_f32
    };

    Ok(MeanFlowMetrics {
        loss: (loss_sum * inv_b) as f32,
        raw_mse: (raw_mse_sum * inv_b) as f32,
        mean_span: (span_sum * inv_b) as f32,
        jvp_rms,
        flow_fraction: (flow_count as f32) / (batch as f32),
    })
}

/// Evaluate one batched MeanFlow forward + stop-gradient JVP + adaptive-loss
/// backward pass directly into `grad` for [`FlowImageTransformer`], without
/// stepping the optimizer (supports gradient accumulation across microbatches).
#[allow(clippy::too_many_arguments)]
pub fn meanflow_backward_step(
    model: &FlowImageTransformer,
    grad: &mut FlowGradients,
    input: &FlowBatchInput<'_>,
    x0_noise: &[f32],
    r_batch: &[f32],
    t_batch: &[f32],
    cfg: &MeanFlowConfig,
) -> Result<MeanFlowMetrics> {
    meanflow_backward_step_with_adapter(
        model, grad, input, x0_noise, r_batch, t_batch, cfg, None, None,
    )
}

/// One full MeanFlow training step with optional [`SpanModulationAdapter`] and
/// optional mini-batch Log-Sinkhorn Optimal Transport noise pairing (`sinkhorn_ot_eps > 0`).
///
/// When `span_adapter` is `Some`, computes analytical adapter gradients alongside the
/// base model and updates the adapter with learning rate `span_lr` (falling back to
/// `opt.config.lr` if `span_lr <= 0.0`).
///
/// Returns `(MeanFlowMetrics, raw_grad_norm)`.
#[allow(clippy::too_many_arguments)]
pub fn meanflow_train_step_with_options(
    model: &mut FlowImageTransformer,
    opt: &mut FlowAdamW,
    ema: Option<&mut FlowEma>,
    grad: &mut FlowGradients,
    input: &FlowBatchInput<'_>,
    cfg: &MeanFlowConfig,
    mut span_adapter: Option<&mut SpanModulationAdapter>,
    span_lr: f32,
    sinkhorn_ot_eps: f32,
    rng: &mut impl Rng,
) -> Result<(MeanFlowMetrics, f32)> {
    cfg.validate()?;
    let (r_batch, t_batch) = sample_r_t_batch(input.batch, rng, cfg);
    let x0_raw = sample_standard_normal(input.x1_clean.len(), rng);
    let x0_noise = if sinkhorn_ot_eps > 0.0_f32 && sinkhorn_ot_eps.is_finite() {
        pair_noise_sinkhorn_ot(input.x1_clean, &x0_raw, input.batch, sinkhorn_ot_eps as f64)
    } else {
        x0_raw
    };

    grad.zero_inplace();
    let (metrics, span_grads_opt) = match span_adapter.as_deref() {
        Some(ad) => {
            let mut sg = SpanModulationGrads::zeros_for(ad);
            let m = meanflow_backward_step_with_adapter(
                model,
                grad,
                input,
                &x0_noise,
                &r_batch,
                &t_batch,
                cfg,
                Some(ad),
                Some(&mut sg),
            )?;
            (m, Some(sg))
        }
        None => {
            let m = meanflow_backward_step_with_adapter(
                model, grad, input, &x0_noise, &r_batch, &t_batch, cfg, None, None,
            )?;
            (m, None)
        }
    };

    let grad_norm = grad.average_and_clip(1.0_f32, opt.config.clip_norm);
    opt.step(model, grad);
    if let (Some(ad), Some(mut sg)) = (span_adapter.as_deref_mut(), span_grads_opt) {
        let effective_lr = if span_lr > 0.0_f32 && span_lr.is_finite() {
            span_lr
        } else {
            opt.config.lr
        };
        sg.average_and_clip(1.0_f32, opt.config.clip_norm);
        sg.sgd_step(ad, effective_lr);
    }
    if let Some(e) = ema {
        e.update(model);
    }
    Ok((metrics, grad_norm))
}

/// One full MeanFlow training step on a single microbatch: samples `(r, t)` pairs
/// and Gaussian noise `x_0 ~ N(0, I)`, runs [`meanflow_backward_step`], clips
/// gradients, updates `model` via `opt`, and updates optional `FlowEma`.
///
/// Returns `(MeanFlowMetrics, raw_grad_norm)`.
#[allow(clippy::too_many_arguments)]
pub fn meanflow_train_step(
    model: &mut FlowImageTransformer,
    opt: &mut FlowAdamW,
    ema: Option<&mut FlowEma>,
    grad: &mut FlowGradients,
    input: &FlowBatchInput<'_>,
    cfg: &MeanFlowConfig,
    rng: &mut impl Rng,
) -> Result<(MeanFlowMetrics, f32)> {
    meanflow_train_step_with_options(model, opt, ema, grad, input, cfg, None, 0.0_f32, 0.0_f32, rng)
}

// ============================================================================
// 1-Step and N-Step Semigroup Samplers
// ============================================================================

/// Forward MeanFlow semigroup sampler integrating from `t = 0` (`x0`) to `t = 1`.
///
/// - For `steps == 1` (true 1-NFE): `x_1 = x_0 + u(x_0, 0.0, 1.0)`.
/// - For `steps > 1`: composes uniform semigroup intervals
///   `x_{t_{k+1}} = x_{t_k} + (t_{k+1} - t_k) * u(x_{t_k}, t_k, t_{k+1})`.
pub fn sample_meanflow_field<F: MeanFlowField>(field: &F, x0: &[f32], steps: usize) -> Vec<f32> {
    assert!(steps >= 1, "sample_meanflow_field requires steps >= 1");
    if steps == 1 {
        let u = field.eval_u(x0, 0.0_f32, 1.0_f32);
        assert_eq!(u.len(), x0.len(), "field.eval_u output length mismatch");
        return x0.iter().zip(u.iter()).map(|(&xi, &ui)| xi + ui).collect();
    }

    let mut x = x0.to_vec();
    let inv_steps = 1.0_f32 / (steps as f32);
    for k in 0..steps {
        let tk = (k as f32) * inv_steps;
        let tk1 = if k + 1 == steps {
            1.0_f32
        } else {
            ((k + 1) as f32) * inv_steps
        };
        let dt = tk1 - tk;
        let u = field.eval_u(&x, tk, tk1);
        assert_eq!(u.len(), x.len(), "field.eval_u output length mismatch");
        for (xi, &ui) in x.iter_mut().zip(u.iter()) {
            *xi += dt * ui;
        }
    }
    x
}

/// Reverse MeanFlow semigroup sampler integrating from `t = 1` (`x1`) back to `t = 0`:
///
/// - For `steps == 1`: `x_0 = x_1 - u(x_1, 0.0, 1.0)`.
/// - For `steps > 1`: `x_{t_k} = x_{t_{k+1}} - (t_{k+1} - t_k) * u(x_{t_{k+1}}, t_k, t_{k+1})`.
///
/// Exact inverse flow map for endpoint-anchored average velocity fields
/// `u(x_t, r, t) = (x(t) - x(r)) / (t - r)`.
pub fn sample_meanflow_field_backward<F: MeanFlowField>(
    field: &F,
    x1: &[f32],
    steps: usize,
) -> Vec<f32> {
    assert!(steps >= 1, "sample_meanflow_field_backward requires steps >= 1");
    if steps == 1 {
        let u = field.eval_u(x1, 0.0_f32, 1.0_f32);
        assert_eq!(u.len(), x1.len(), "field.eval_u output length mismatch");
        return x1.iter().zip(u.iter()).map(|(&xi, &ui)| xi - ui).collect();
    }

    let mut x = x1.to_vec();
    let inv_steps = 1.0_f32 / (steps as f32);
    for k in (0..steps).rev() {
        let tk = (k as f32) * inv_steps;
        let tk1 = if k + 1 == steps {
            1.0_f32
        } else {
            ((k + 1) as f32) * inv_steps
        };
        let dt = tk1 - tk;
        let u = field.eval_u(&x, tk, tk1);
        assert_eq!(u.len(), x.len(), "field.eval_u output length mismatch");
        for (xi, &ui) in x.iter_mut().zip(u.iter()) {
            *xi -= dt * ui;
        }
    }
    x
}

/// Sample continuous NCHW latents `[C, H, W]` from a MeanFlow-trained
/// [`FlowImageTransformer`] in `cfg.steps` semigroup jumps (supporting true
/// 1-NFE `cfg.steps == 1` and few-step `cfg.steps == 2..4` inference) with
/// optional [`SpanModulationAdapter`] and configurable [`MeanFlowAnchor`].
#[allow(clippy::too_many_arguments)]
pub fn sample_meanflow_latents_with_adapter(
    model: &FlowImageTransformer,
    text_cond: &[f32],
    pooled_cond: &[f32],
    l_text: usize,
    ref_latent_nchw: Option<&[f32]>,
    cfg: &FlowSampleConfig,
    span_adapter: Option<&SpanModulationAdapter>,
    anchor: MeanFlowAnchor,
) -> Result<Vec<f32>> {
    if cfg.steps == 0 {
        return Err(ImageGenError::Config(
            "MeanFlow sample steps must be > 0".into(),
        ));
    }
    let mcfg = &model.config;
    let n_img = mcfg.num_image_tokens();
    let pd = mcfg.patch_dim();
    if let Some(ad) = span_adapter {
        if ad.patch_dim != pd {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("SpanModulationAdapter.patch_dim == {pd}"),
                got: format!("{}", ad.patch_dim),
            });
        }
    }

    let ref_patches = match ref_latent_nchw {
        Some(r) => Some(patchify_latents(mcfg, r, 1)?),
        None => None,
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
    let mut x = sample_standard_normal(n_img * pd, &mut rng);
    let schedule = flow_time_schedule(cfg.steps, cfg.time_shift);

    for k in 0..cfg.steps {
        let r = schedule[k];
        let t = schedule[k + 1];
        let dt = t - r;
        let t_in = match anchor {
            MeanFlowAnchor::ForwardStart => r.clamp(0.0_f32, 1.0_f32),
            MeanFlowAnchor::BackwardEnd => (0.5_f32 * (r + t)).clamp(0.0_f32, 1.0_f32),
        };

        let v_base = eval_velocity_cfg(
            model,
            &x,
            t_in,
            text_cond,
            pooled_cond,
            l_text,
            ref_patches.as_deref(),
            cfg,
        )?;
        let u = if let Some(ad) = span_adapter {
            ad.forward(&v_base, r, t).0
        } else {
            v_base
        };
        for (xi, &ui) in x.iter_mut().zip(u.iter()) {
            *xi += dt * ui;
        }
    }

    unpatchify_latents(mcfg, &x, 1)
}

/// Sample continuous NCHW latents `[C, H, W]` from a MeanFlow-trained
/// [`FlowImageTransformer`] in `cfg.steps` semigroup jumps (supporting true
/// 1-NFE `cfg.steps == 1` and few-step `cfg.steps == 2..4` inference) using the
/// default start-anchored forward semigroup convention (`t_in = r`).
pub fn sample_meanflow_latents(
    model: &FlowImageTransformer,
    text_cond: &[f32],
    pooled_cond: &[f32],
    l_text: usize,
    ref_latent_nchw: Option<&[f32]>,
    cfg: &FlowSampleConfig,
) -> Result<Vec<f32>> {
    sample_meanflow_latents_with_adapter(
        model,
        text_cond,
        pooled_cond,
        l_text,
        ref_latent_nchw,
        cfg,
        None,
        MeanFlowAnchor::ForwardStart,
    )
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::model::FlowConfig;
    use crate::flow::optim::FlowAdamWConfig;
    use crate::flow::sample::OdeSolver;

    /// Analytic curved non-autonomous affine ODE:
    ///
    /// `dx_i / dt = v_i(x, t) = a_i * x_i + b0_i + b1_i * t`
    ///
    /// with non-zero spatial slope `a_i != 0` and non-zero temporal drift `b1_i != 0`
    /// (so BOTH `v · ∇_x u` AND `∂_t u` are simultaneously non-zero!).
    ///
    /// Closed-form endpoint-anchored average velocity:
    /// `u*_i(x_t, r, t) = phi(a_i * (t - r)) * (v_i(x_t, t) + b1_i / a_i) - b1_i / a_i`,
    /// where `phi(z) = (1 - exp(-z)) / z` (with `phi(0) = 1`).
    struct CurvedAffineField {
        a: Vec<f64>,
        b0: Vec<f64>,
        b1: Vec<f64>,
    }

    impl CurvedAffineField {
        fn phi(z: f64) -> f64 {
            if z.abs() < 1e-7_f64 {
                1.0_f64 - 0.5_f64 * z + (z * z) / 6.0_f64 - (z * z * z) / 24.0_f64
            } else {
                (1.0_f64 - (-z).exp()) / z
            }
        }

        fn v_exact(&self, x: &[f32], t: f32) -> Vec<f32> {
            let tf = t as f64;
            (0..self.a.len())
                .map(|i| (self.a[i] * (x[i] as f64) + self.b0[i] + self.b1[i] * tf) as f32)
                .collect()
        }

        /// Particular solution `p_i(t) = -(b0_i / a_i) - (b1_i / a_i^2) - (b1_i / a_i) * t`.
        fn particular(&self, i: usize, t: f64) -> f64 {
            let ai = self.a[i];
            -(self.b0[i] / ai) - (self.b1[i] / (ai * ai)) - (self.b1[i] / ai) * t
        }

        /// Exact ODE flow map `Phi_{t0 -> t1}(x0)`.
        fn flow_map(&self, x0: &[f32], t0: f32, t1: f32) -> Vec<f32> {
            let dt = (t1 as f64) - (t0 as f64);
            (0..self.a.len())
                .map(|i| {
                    let p0 = self.particular(i, t0 as f64);
                    let p1 = self.particular(i, t1 as f64);
                    (((x0[i] as f64) - p0) * (self.a[i] * dt).exp() + p1) as f32
                })
                .collect()
        }
    }

    impl MeanFlowField for CurvedAffineField {
        fn eval_u(&self, x: &[f32], r: f32, t: f32) -> Vec<f32> {
            let rf = r as f64;
            let tf = t as f64;
            let span = tf - rf;
            (0..self.a.len())
                .map(|i| {
                    let ai = self.a[i];
                    let vi = ai * (x[i] as f64) + self.b0[i] + self.b1[i] * tf;
                    let ratio = self.b1[i] / ai;
                    (Self::phi(ai * span) * (vi + ratio) - ratio) as f32
                })
                .collect()
        }
    }

    /// Start-anchored forward semigroup wrapper for [`CurvedAffineField`]:
    /// `u_fwd(x_r, r, t) = (Phi_{r -> t}(x_r) - x_r) / (t - r)`.
    struct ForwardCurvedAffineField<'a>(&'a CurvedAffineField);

    impl<'a> MeanFlowField for ForwardCurvedAffineField<'a> {
        fn eval_u(&self, x: &[f32], r: f32, t: f32) -> Vec<f32> {
            let span = (t as f64) - (r as f64);
            if span.abs() < 1e-7_f64 {
                return self.0.v_exact(x, r);
            }
            let x_t = self.0.flow_map(x, r, t);
            x_t.iter()
                .zip(x.iter())
                .map(|(&xt, &xr)| (((xt as f64) - (xr as f64)) / span) as f32)
                .collect()
        }
    }

    /// Curved time-varying ODE `dx/dt = b(t)` with closed-form antiderivative `B(t)`
    /// (strongly curved polynomial + trigonometric velocity, zero spatial slope).
    struct CurvedTimeField;

    impl CurvedTimeField {
        fn v_exact(t: f32) -> [f32; 4] {
            let tf = t as f64;
            let pi = std::f64::consts::PI;
            [
                (3.0_f64 * tf * tf) as f32,
                (pi * (pi * tf).cos()) as f32,
                (-2.0_f64 * pi * (pi * tf).sin()) as f32,
                (4.0_f64 * tf.powi(3) - 2.0_f64 * tf + 0.5_f64) as f32,
            ]
        }

        fn antideriv(t: f64) -> [f64; 4] {
            let pi = std::f64::consts::PI;
            [
                t.powi(3),
                (pi * t).sin(),
                2.0_f64 * (pi * t).cos(),
                t.powi(4) - t * t + 0.5_f64 * t,
            ]
        }
    }

    impl MeanFlowField for CurvedTimeField {
        fn eval_u(&self, x: &[f32], r: f32, t: f32) -> Vec<f32> {
            assert_eq!(x.len(), 4);
            let span = (t as f64) - (r as f64);
            if span.abs() < 1e-7_f64 {
                return Self::v_exact(t).to_vec();
            }
            let bt = Self::antideriv(t as f64);
            let br = Self::antideriv(r as f64);
            (0..4).map(|i| ((bt[i] - br[i]) / span) as f32).collect()
        }
    }

    #[test]
    fn test_sample_r_t_pair_bounds_and_flow_ratio() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let cfg = MeanFlowConfig {
            flow_ratio: 0.3_f32,
            ..Default::default()
        };
        let n = 4000usize;
        let mut eq_count = 0usize;
        for _ in 0..n {
            let (r, t) = sample_r_t_pair(&mut rng, &cfg);
            assert!(r.is_finite() && t.is_finite());
            assert!(r >= 0.0_f32 && r <= t && t <= 1.0_f32, "invalid pair ({r}, {t})");
            if (t - r).abs() < 1e-7_f32 {
                eq_count += 1;
            }
        }
        let emp = (eq_count as f32) / (n as f32);
        assert!(
            (emp - 0.3_f32).abs() < 0.04_f32,
            "empirical flow_ratio {emp} drifted from 0.30"
        );

        // Edge case: flow_ratio == 1.0 always collapses to r == t.
        let cfg_fm = MeanFlowConfig {
            flow_ratio: 1.0_f32,
            ..Default::default()
        };
        for _ in 0..32 {
            let (r, t) = sample_r_t_pair(&mut rng, &cfg_fm);
            assert_eq!(r, t);
        }
    }

    #[test]
    fn test_exact_meanflow_pde_and_flow_matching_reduction() {
        let field = CurvedAffineField {
            a: vec![0.85_f64, -1.15_f64, 0.55_f64, -0.7_f64],
            b0: vec![0.4_f64, -0.6_f64, 1.1_f64, -0.25_f64],
            b1: vec![-1.3_f64, 0.9_f64, -0.8_f64, 1.4_f64],
        };
        let x0 = vec![0.7_f32, -1.2_f32, 0.35_f32, 1.45_f32];

        // 1. Verify exact MeanFlow PDE residual < 1e-4 across interior and near-boundary pairs.
        let pairs = [
            (0.0_f32, 0.5_f32),
            (0.15_f32, 0.72_f32),
            (0.25_f32, 0.95_f32),
            (0.0_f32, 1.0_f32),
            (0.6_f32, 0.62_f32),
        ];
        for &(r, t) in &pairs {
            let x_t = field.flow_map(&x0, 0.0_f32, t);
            let v_t = field.v_exact(&x_t, t);
            let u_exact = field.eval_u(&x_t, r, t);
            let jvp = compute_directional_jvp(&field, &x_t, &v_t, r, t, 3e-3_f32);
            let u_tgt = meanflow_target(&v_t, r, t, &jvp, 0.0_f32);

            let max_err = u_exact
                .iter()
                .zip(u_tgt.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4_f32,
                "MeanFlow PDE residual too large at (r={r}, t={t}): max_err={max_err:.3e}"
            );
        }

        // 2. Verify exact bit-for-bit reduction to Rectified Flow (u_tgt == v) when r == t.
        let t_eq = 0.43_f32;
        let x_eq = field.flow_map(&x0, 0.0_f32, t_eq);
        let v_eq = field.v_exact(&x_eq, t_eq);
        let jvp_eq = compute_directional_jvp(&field, &x_eq, &v_eq, t_eq, t_eq, 1e-3_f32);
        let u_tgt_eq = meanflow_target(&v_eq, t_eq, t_eq, &jvp_eq, 10.0_f32);
        assert_eq!(u_tgt_eq, v_eq, "r == t must reduce identically to v");
        let u_eq = field.eval_u(&x_eq, t_eq, t_eq);
        for i in 0..v_eq.len() {
            assert!((u_eq[i] - v_eq[i]).abs() < 1e-6_f32);
        }
    }

    #[test]
    fn test_exact_semigroup_composition() {
        let field = CurvedAffineField {
            a: vec![0.9_f64, -1.1_f64, 0.65_f64, -0.45_f64],
            b0: vec![-0.5_f64, 0.8_f64, 0.3_f64, -1.0_f64],
            b1: vec![1.2_f64, -0.75_f64, 1.5_f64, 0.6_f64],
        };
        let x0 = vec![-0.8_f32, 1.1_f32, 0.4_f32, -0.3_f32];
        let r = 0.12_f32;
        let s = 0.47_f32;
        let t = 0.89_f32;

        let x_s = field.flow_map(&x0, 0.0_f32, s);
        let x_t = field.flow_map(&x0, 0.0_f32, t);

        let u_rt = field.eval_u(&x_t, r, t);
        let u_rs = field.eval_u(&x_s, r, s);
        let u_st = field.eval_u(&x_t, s, t);

        for i in 0..x0.len() {
            let lhs = (t - r) * u_rt[i];
            let rhs = (s - r) * u_rs[i] + (t - s) * u_st[i];
            assert!(
                (lhs - rhs).abs() < 1e-5_f32,
                "semigroup mismatch at dim {i}: lhs={lhs:.6} vs rhs={rhs:.6}"
            );
        }
    }

    #[test]
    fn test_one_step_sampler_reproduces_curved_ode_beating_euler() {
        // Part A: Strongly curved ODE `v(x, t) = b(t)` where 1-step MeanFlow is exact
        // and 1-step Euler incurs huge curvature error.
        let x0 = vec![0.25_f32, -0.5_f32, 1.1_f32, -0.75_f32];
        let b0 = CurvedTimeField::antideriv(0.0_f64);
        let b1 = CurvedTimeField::antideriv(1.0_f64);
        let x1_exact: Vec<f32> = (0..4)
            .map(|i| ((x0[i] as f64) + b1[i] - b0[i]) as f32)
            .collect();

        let v0 = CurvedTimeField::v_exact(0.0_f32);
        let x1_euler: Vec<f32> = (0..4).map(|i| x0[i] + v0[i]).collect();

        let x1_mf_1step = sample_meanflow_field(&CurvedTimeField, &x0, 1);
        let x1_mf_4step = sample_meanflow_field(&CurvedTimeField, &x0, 4);

        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&u, &v)| (u - v).powi(2))
                .sum::<f32>()
                .sqrt()
        };
        let err_euler = l2(&x1_euler, &x1_exact);
        let err_mf1 = l2(&x1_mf_1step, &x1_exact);
        let err_mf4 = l2(&x1_mf_4step, &x1_exact);

        assert!(
            err_euler > 1.0_f32,
            "expected large 1-step Euler curvature error, got {err_euler}"
        );
        assert!(
            err_mf1 < 1e-5_f32,
            "1-step MeanFlow failed to reproduce exact curved ODE endpoint: err={err_mf1:.3e}"
        );
        assert!(
            err_mf4 < 1e-5_f32,
            "4-step MeanFlow semigroup failed: err={err_mf4:.3e}"
        );

        // Part B: State-dependent curved affine ODE `v(x, t) = a * x + b0 + b1 * t`.
        let affine = CurvedAffineField {
            a: vec![1.1_f64, -1.2_f64, 0.8_f64, -0.9_f64],
            b0: vec![0.5_f64, -0.4_f64, 0.7_f64, 0.2_f64],
            b1: vec![1.6_f64, -1.4_f64, -1.1_f64, 1.3_f64],
        };
        let x1_aff_exact = affine.flow_map(&x0, 0.0_f32, 1.0_f32);
        let v0_aff = affine.v_exact(&x0, 0.0_f32);
        let x1_aff_euler: Vec<f32> = (0..4).map(|i| x0[i] + v0_aff[i]).collect();

        // Forward 1-step semigroup reproduces x(1) from x(0) with near-zero error.
        let fwd_field = ForwardCurvedAffineField(&affine);
        let x1_aff_mf = sample_meanflow_field(&fwd_field, &x0, 1);
        assert!(l2(&x1_aff_euler, &x1_aff_exact) > 1.0_f32);
        assert!(l2(&x1_aff_mf, &x1_aff_exact) < 1e-5_f32);

        // Exact backward 1-step & 3-step semigroup on endpoint-anchored `affine` recovers x(0) from x(1).
        let x0_rec_1 = sample_meanflow_field_backward(&affine, &x1_aff_exact, 1);
        let x0_rec_3 = sample_meanflow_field_backward(&affine, &x1_aff_exact, 3);
        assert!(l2(&x0_rec_1, &x0) < 1e-5_f32);
        assert!(l2(&x0_rec_3, &x0) < 1e-5_f32);
    }

    #[test]
    fn test_adaptive_loss_and_span_adapter_gradients() {
        let u_pred = vec![0.4_f32, -0.8_f32, 1.2_f32, -0.3_f32];
        let u_tgt = vec![0.1_f32, -0.2_f32, 0.7_f32, 0.2_f32];

        // p == 0 reduces to standard MSE.
        let (l0, mse0, g0) = adaptive_meanflow_loss_and_grad(&u_pred, &u_tgt, 0.0_f32, 1e-3_f32);
        assert!((l0 - mse0).abs() < 1e-6_f32);
        for i in 0..4 {
            let expected_g = 2.0_f32 * (u_pred[i] - u_tgt[i]) / 4.0_f32;
            assert!((g0[i] - expected_g).abs() < 1e-6_f32);
        }

        // p == 1 applies stop-grad weight w = 1 / (||e||^2 + c).
        let (l1, mse1, g1) = adaptive_meanflow_loss_and_grad(&u_pred, &u_tgt, 1.0_f32, 1e-3_f32);
        let sq: f32 = u_pred
            .iter()
            .zip(u_tgt.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        let w = 1.0_f32 / (sq + 1e-3_f32);
        assert!((l1 - w * mse1).abs() < 1e-6_f32);
        for i in 0..4 {
            assert!((g1[i] - w * g0[i]).abs() < 1e-6_f32);
        }

        // SpanModulationAdapter finite-difference gradient check.
        let mut adapter = SpanModulationAdapter::new(4, 3, 6, 99);
        // Perturb w2/b2 slightly so all upstream gradients are non-zero.
        for (idx, v) in adapter.w2.iter_mut().enumerate() {
            *v = 0.07_f32 * ((idx as f32) * 0.31_f32).sin();
        }
        for (idx, v) in adapter.b2.iter_mut().enumerate() {
            *v = 0.05_f32 * ((idx as f32) * 0.57_f32).cos();
        }

        let v_base = vec![0.3_f32, -0.5_f32, 0.8_f32, -0.2_f32, -0.6_f32, 0.9_f32, 0.1_f32, 0.4_f32];
        let d_out = vec![-0.4_f32, 0.7_f32, -0.2_f32, 0.5_f32, 0.3_f32, -0.8_f32, 0.6_f32, -0.1_f32];
        let (r, t) = (0.18_f32, 0.81_f32);

        let (_y, cache) = adapter.forward(&v_base, r, t);
        let mut grads = SpanModulationGrads::zeros_for(&adapter);
        let d_v = adapter.backward(&v_base, &cache, &d_out, &mut grads);

        let eval = |ad: &SpanModulationAdapter, vb: &[f32]| -> f64 {
            let (out, _) = ad.forward(vb, r, t);
            out.iter()
                .zip(d_out.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum()
        };
        let eps = 1e-3_f32;
        for i in 0..v_base.len() {
            let mut vp = v_base.clone();
            let mut vm = v_base.clone();
            vp[i] += eps;
            vm[i] -= eps;
            let num = (eval(&adapter, &vp) - eval(&adapter, &vm)) / (2.0_f64 * eps as f64);
            assert!((num - d_v[i] as f64).abs() < 1e-3_f64);
        }
        for i in 0..adapter.w1.len().min(8) {
            let orig = adapter.w1[i];
            adapter.w1[i] = orig + eps;
            let lp = eval(&adapter, &v_base);
            adapter.w1[i] = orig - eps;
            let lm = eval(&adapter, &v_base);
            adapter.w1[i] = orig;
            let num = (lp - lm) / (2.0_f64 * eps as f64);
            assert!((num - grads.dw1[i] as f64).abs() < 1e-3_f64);
        }
        for i in 0..adapter.w2.len().min(8) {
            let orig = adapter.w2[i];
            adapter.w2[i] = orig + eps;
            let lp = eval(&adapter, &v_base);
            adapter.w2[i] = orig - eps;
            let lm = eval(&adapter, &v_base);
            adapter.w2[i] = orig;
            let num = (lp - lm) / (2.0_f64 * eps as f64);
            assert!((num - grads.dw2[i] as f64).abs() < 1e-3_f64);
        }
    }

    #[test]
    fn test_flow_transformer_meanflow_train_and_one_step_sample_smoke() {
        let cfg = FlowConfig {
            latent_channels: 2,
            latent_h: 4,
            latent_w: 4,
            patch_size: 2, // 4 image tokens, patch_dim = 8
            text_dim: 6,
            max_text_tokens: 8,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 2, // head_dim = 8 (divisible by 4 for 2D RoPE)
            mlp_intermediate: 24,
            time_embed_dim: 8,
            rms_norm_eps: 1e-6_f32,
            rope_theta: 10_000.0_f32,
            vae_scaling_factor: 0.18215_f32,
            ..FlowConfig::pilot()
        };

        let mut model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
        model.init_weights(1234);
        // Slightly perturb patch_out so JVP is non-trivial even on step 0.
        for (i, w) in model.patch_out.weight.iter_mut().enumerate() {
            *w = 0.05_f32 * ((i as f32) * 0.23_f32).sin();
        }

        let mut opt = FlowAdamW::new(&model, FlowAdamWConfig::default());
        let mut ema = FlowEma::new(&model, 0.99_f32);
        let mut grad = FlowGradients::zeros_for(&model);

        let batch = 2usize;
        let l_text = 3usize;
        let n_img = cfg.num_image_tokens();
        let pd = cfg.patch_dim();
        let td = cfg.text_dim;

        let mut rng = rand::rngs::StdRng::seed_from_u64(2025);
        let x1_clean: Vec<f32> = (0..batch * n_img * pd)
            .map(|_| rng.gen_range(-1.0_f32..1.0_f32))
            .collect();
        let text_cond: Vec<f32> = (0..batch * l_text * td)
            .map(|_| rng.gen_range(-1.0_f32..1.0_f32))
            .collect();
        let pooled_cond: Vec<f32> = (0..batch * td)
            .map(|_| rng.gen_range(-1.0_f32..1.0_f32))
            .collect();
        let drop_mask = [false, true];
        let input = FlowBatchInput {
            x1_clean: &x1_clean,
            text_cond: &text_cond,
            pooled_cond: &pooled_cond,
            drop_mask: &drop_mask,
            ref_latents: None,
            batch,
            l_text,
        };

        let mf_cfg = MeanFlowConfig::default();
        let (metrics, grad_norm) = meanflow_train_step(
            &mut model,
            &mut opt,
            Some(&mut ema),
            &mut grad,
            &input,
            &mf_cfg,
            &mut rng,
        )
        .unwrap();

        assert!(metrics.loss.is_finite() && metrics.loss >= 0.0_f32);
        assert!(metrics.raw_mse.is_finite() && metrics.raw_mse >= 0.0_f32);
        assert!(metrics.mean_span.is_finite() && metrics.mean_span >= 0.0_f32);
        assert!(metrics.jvp_rms.is_finite() && metrics.jvp_rms >= 0.0_f32);
        assert!(grad_norm.is_finite() && grad_norm > 0.0_f32);

        // Test 1-step (1-NFE) and 2-step MeanFlow latent sampling.
        let text_1 = &text_cond[..l_text * td];
        let pooled_1 = &pooled_cond[..td];
        for &steps in &[1_usize, 2_usize] {
            let sc = FlowSampleConfig {
                steps,
                cfg_scale: 2.0_f32,
                time_shift: 1.0_f32,
                solver: OdeSolver::Euler,
                seed: 77,
                unconditional: false,
            };
            let latents =
                sample_meanflow_latents(&ema.shadow, text_1, pooled_1, l_text, None, &sc).unwrap();
            assert_eq!(
                latents.len(),
                cfg.latent_channels * cfg.latent_h * cfg.latent_w
            );
            assert!(latents.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn test_forward_start_meanflow_pde_adapter_ot_and_json_roundtrip() {
        // 1. Exact start-anchored forward MeanFlow PDE residual < 1e-4 across interior
        //    and boundary pairs (including r = 0.0 -> 3-point forward boundary stencil).
        let affine = CurvedAffineField {
            a: vec![0.85_f64, -1.15_f64, 0.55_f64, -0.7_f64],
            b0: vec![0.4_f64, -0.6_f64, 1.1_f64, -0.25_f64],
            b1: vec![-1.3_f64, 0.9_f64, -0.8_f64, 1.4_f64],
        };
        let fwd = ForwardCurvedAffineField(&affine);
        let x0 = vec![0.7_f32, -1.2_f32, 0.35_f32, 1.45_f32];
        let pairs = [
            (0.0_f32, 1.0_f32),
            (0.0_f32, 0.5_f32),
            (0.15_f32, 0.72_f32),
            (0.25_f32, 0.95_f32),
            (0.60_f32, 0.62_f32),
        ];
        for &(r, t) in &pairs {
            let x_r = affine.flow_map(&x0, 0.0_f32, r);
            let v_r = affine.v_exact(&x_r, r);
            let u_exact = fwd.eval_u(&x_r, r, t);
            let jvp = compute_forward_directional_jvp(&fwd, &x_r, &v_r, r, t, 3e-3_f32);
            let u_tgt = meanflow_forward_target(&v_r, r, t, &jvp, 0.0_f32);
            let max_err = u_exact
                .iter()
                .zip(u_tgt.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4_f32,
                "ForwardStart MeanFlow PDE residual too large at (r={r}, t={t}): {max_err:.3e}"
            );
        }

        // Exact reduction to Rectified Flow at r == t.
        let x_eq = affine.flow_map(&x0, 0.0_f32, 0.42_f32);
        let v_eq = affine.v_exact(&x_eq, 0.42_f32);
        let jvp_eq = compute_forward_directional_jvp(&fwd, &x_eq, &v_eq, 0.42_f32, 0.42_f32, 1e-3_f32);
        assert_eq!(meanflow_forward_target(&v_eq, 0.42_f32, 0.42_f32, &jvp_eq, 10.0_f32), v_eq);

        // 2. Verify `meanflow_train_step_with_options` with `SpanModulationAdapter` + `sinkhorn_ot_eps > 0`
        //    under BOTH ForwardStart (default) and BackwardEnd anchors.
        let cfg = FlowConfig {
            latent_channels: 2,
            latent_h: 4,
            latent_w: 4,
            patch_size: 2,
            text_dim: 6,
            max_text_tokens: 8,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 2,
            mlp_intermediate: 24,
            time_embed_dim: 8,
            rms_norm_eps: 1e-6_f32,
            rope_theta: 10_000.0_f32,
            vae_scaling_factor: 0.18215_f32,
            ..FlowConfig::pilot()
        };
        let mut model = FlowImageTransformer::from_config(cfg.clone()).unwrap();
        model.init_weights(4242);
        for (i, w) in model.patch_out.weight.iter_mut().enumerate() {
            *w = 0.05_f32 * ((i as f32) * 0.19_f32).sin();
        }
        let mut opt = FlowAdamW::new(&model, FlowAdamWConfig { lr: 2e-3_f32, ..Default::default() });
        let mut ema = FlowEma::new(&model, 0.99_f32);
        let mut grad = FlowGradients::zeros_for(&model);
        let mut adapter = SpanModulationAdapter::new(cfg.patch_dim(), 4, 16, 0xA11CE);
        let init_w2 = adapter.w2.clone();

        let batch = 4usize;
        let l_text = 3usize;
        let n_img = cfg.num_image_tokens();
        let pd = cfg.patch_dim();
        let td = cfg.text_dim;
        let mut rng = rand::rngs::StdRng::seed_from_u64(9988);
        let x1_clean: Vec<f32> = (0..batch * n_img * pd).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let text_cond: Vec<f32> = (0..batch * l_text * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let pooled_cond: Vec<f32> = (0..batch * td).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let drop_mask = [false, false, true, false];
        let input = FlowBatchInput {
            x1_clean: &x1_clean,
            text_cond: &text_cond,
            pooled_cond: &pooled_cond,
            drop_mask: &drop_mask,
            ref_latents: None,
            batch,
            l_text,
        };

        // Default config uses ForwardStart anchor.
        let mf_fwd = MeanFlowConfig::default();
        assert_eq!(mf_fwd.anchor, MeanFlowAnchor::ForwardStart);
        let (m_fwd, gn_fwd) = meanflow_train_step_with_options(
            &mut model,
            &mut opt,
            Some(&mut ema),
            &mut grad,
            &input,
            &mf_fwd,
            Some(&mut adapter),
            5e-3_f32,
            0.1_f32,
            &mut rng,
        )
        .unwrap();
        assert!(m_fwd.loss.is_finite() && m_fwd.raw_mse.is_finite());
        assert!(gn_fwd.is_finite() && gn_fwd > 0.0_f32);
        assert_ne!(adapter.w2, init_w2, "SpanModulationAdapter weights must be updated");

        // BackwardEnd anchor still works cleanly.
        let mf_bwd = MeanFlowConfig {
            anchor: MeanFlowAnchor::BackwardEnd,
            ..Default::default()
        };
        let (m_bwd, gn_bwd) = meanflow_train_step_with_options(
            &mut model,
            &mut opt,
            Some(&mut ema),
            &mut grad,
            &input,
            &mf_bwd,
            Some(&mut adapter),
            5e-3_f32,
            0.1_f32,
            &mut rng,
        )
        .unwrap();
        assert!(m_bwd.loss.is_finite() && gn_bwd.is_finite() && gn_bwd > 0.0_f32);

        // 3. JSON sidecar save/load roundtrip.
        let tmp = std::env::temp_dir().join(format!(
            "klearu_span_adapter_test_{}.json",
            std::process::id()
        ));
        adapter.save_json(&tmp).unwrap();
        let loaded = SpanModulationAdapter::load_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.patch_dim, adapter.patch_dim);
        assert_eq!(loaded.num_freqs, adapter.num_freqs);
        assert_eq!(loaded.hidden_dim, adapter.hidden_dim);
        assert_eq!(loaded.w1, adapter.w1);
        assert_eq!(loaded.b1, adapter.b1);
        assert_eq!(loaded.w2, adapter.w2);
        assert_eq!(loaded.b2, adapter.b2);

        // 4. Sample with loaded adapter for 1-step & 2-step under ForwardStart and BackwardEnd.
        for &anchor in &[MeanFlowAnchor::ForwardStart, MeanFlowAnchor::BackwardEnd] {
            for &steps in &[1_usize, 2_usize] {
                let sc = FlowSampleConfig {
                    steps,
                    cfg_scale: 2.0_f32,
                    time_shift: 1.0_f32,
                    solver: OdeSolver::Euler,
                    seed: 123,
                    unconditional: false,
                };
                let lat = sample_meanflow_latents_with_adapter(
                    &ema.shadow,
                    &text_cond[..l_text * td],
                    &pooled_cond[..td],
                    l_text,
                    None,
                    &sc,
                    Some(&loaded),
                    anchor,
                )
                .unwrap();
                assert_eq!(lat.len(), cfg.latent_channels * cfg.latent_h * cfg.latent_w);
                assert!(lat.iter().all(|v| v.is_finite()));
            }
        }
    }

    // ========================================================================
    // Empirical A/B Benchmark (System M MeanFlow vs Standard & SOTA Rectified Flow)
    // Run with:
    //   cargo test --release -p klearu-image --lib benchmark_meanflow_vs_rectified_flow_ab -- --ignored --nocapture
    // ========================================================================

    struct SpanAdapterAdamW {
        m_w1: Vec<f32>,
        v_w1: Vec<f32>,
        m_b1: Vec<f32>,
        v_b1: Vec<f32>,
        m_w2: Vec<f32>,
        v_w2: Vec<f32>,
        m_b2: Vec<f32>,
        v_b2: Vec<f32>,
        step: usize,
        lr: f32,
        wd: f32,
    }

    impl SpanAdapterAdamW {
        fn new(ad: &SpanModulationAdapter, lr: f32, wd: f32) -> Self {
            Self {
                m_w1: vec![0.0; ad.w1.len()],
                v_w1: vec![0.0; ad.w1.len()],
                m_b1: vec![0.0; ad.b1.len()],
                v_b1: vec![0.0; ad.b1.len()],
                m_w2: vec![0.0; ad.w2.len()],
                v_w2: vec![0.0; ad.w2.len()],
                m_b2: vec![0.0; ad.b2.len()],
                v_b2: vec![0.0; ad.b2.len()],
                step: 0,
                lr,
                wd,
            }
        }

        fn step(&mut self, ad: &mut SpanModulationAdapter, g: &SpanModulationGrads, scale: f32) {
            self.step += 1;
            let b1 = 0.9_f32;
            let b2 = 0.999_f32;
            let eps = 1e-8_f32;
            let bc1 = 1.0_f32 - b1.powi(self.step as i32);
            let bc2 = 1.0_f32 - b2.powi(self.step as i32);
            let lr = self.lr;
            let wd = self.wd;

            let upd = |p: &mut [f32], gr: &[f32], m: &mut [f32], v: &mut [f32], decay: f32| {
                for i in 0..p.len() {
                    let gi = gr[i] * scale;
                    m[i] = b1 * m[i] + (1.0 - b1) * gi;
                    v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                    let mh = m[i] / bc1;
                    let vh = v[i] / bc2;
                    p[i] -= lr * (mh / (vh.sqrt() + eps) + decay * p[i]);
                }
            };
            upd(&mut ad.w1, &g.dw1, &mut self.m_w1, &mut self.v_w1, wd);
            upd(&mut ad.b1, &g.db1, &mut self.m_b1, &mut self.v_b1, 0.0);
            upd(&mut ad.w2, &g.dw2, &mut self.m_w2, &mut self.v_w2, wd);
            upd(&mut ad.b2, &g.db2, &mut self.m_b2, &mut self.v_b2, 0.0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn meanflow_backward_step_with_span_adapter(
        model: &FlowImageTransformer,
        adapter: &SpanModulationAdapter,
        grad: &mut FlowGradients,
        span_grads: &mut SpanModulationGrads,
        input: &FlowBatchInput<'_>,
        x0_noise: &[f32],
        r_batch: &[f32],
        t_batch: &[f32],
        cfg: &MeanFlowConfig,
        start_anchored: bool,
        use_r_as_model_t: bool,
    ) -> Result<MeanFlowMetrics> {
        let batch = input.batch;
        let per_ex = input.x1_clean.len() / batch;

        // State x_anchor at `r` (start-anchored forward semigroup) or `t` (endpoint-anchored).
        let anchor_ts: &[f32] = if start_anchored { r_batch } else { t_batch };
        let (x_anc, v_inst) = build_rectified_flow_targets(input.x1_clean, x0_noise, anchor_ts, batch);
        let t_model: Vec<f32> = r_batch
            .iter()
            .zip(t_batch.iter())
            .map(|(&r, &t)| {
                if use_r_as_model_t {
                    r.clamp(0.0_f32, 1.0_f32)
                } else {
                    (0.5_f32 * (r + t)).clamp(0.0_f32, 1.0_f32)
                }
            })
            .collect();

        let cache = flow_forward_train(
            model,
            &x_anc,
            &t_model,
            input.text_cond,
            input.pooled_cond,
            input.drop_mask,
            input.ref_latents,
            batch,
            input.l_text,
        )?;

        let mut u_preds = Vec::with_capacity(batch);
        let mut scaches = Vec::with_capacity(batch);
        for b in 0..batch {
            let vb = &cache.v_pred[b * per_ex..(b + 1) * per_ex];
            let (ub, sc) = adapter.forward(vb, r_batch[b], t_batch[b]);
            u_preds.push(ub);
            scaches.push(sc);
        }

        #[derive(Clone, Copy)]
        enum Plan {
            Zero,
            Central { h: f32 },
            Forward { hf: f32 },
            Backward { hb: f32 },
        }

        let h = cfg.jvp_eps.abs().max(1e-6_f32);
        let mut plans = Vec::with_capacity(batch);
        let mut need_plus = false;
        let mut need_minus = false;
        let mut flow_count = 0usize;
        let mut span_sum = 0.0_f64;

        let mut x_plus = x_anc.clone();
        let mut tm_plus = t_model.clone();
        let mut r_plus = r_batch.to_vec();
        let mut t_plus = t_batch.to_vec();

        let mut x_minus = x_anc.clone();
        let mut tm_minus = t_model.clone();
        let mut r_minus = r_batch.to_vec();
        let mut t_minus = t_batch.to_vec();

        for b in 0..batch {
            let r = r_batch[b];
            let t = t_batch[b];
            let span = t - r;
            span_sum += span as f64;
            if span <= 1e-7_f32 {
                flow_count += 1;
                plans.push(Plan::Zero);
                continue;
            }
            let base = b * per_ex;
            if start_anchored {
                // Differentiate along (x_r + h*v, r + h, t) with 0 <= r +/- h <= t.
                if r + h <= t && r - h >= 0.0_f32 {
                    need_plus = true;
                    need_minus = true;
                    for i in 0..per_ex {
                        x_plus[base + i] = x_anc[base + i] + h * v_inst[base + i];
                        x_minus[base + i] = x_anc[base + i] - h * v_inst[base + i];
                    }
                    r_plus[b] = r + h;
                    r_minus[b] = r - h;
                    tm_plus[b] = if use_r_as_model_t {
                        r_plus[b]
                    } else {
                        0.5_f32 * (r_plus[b] + t)
                    };
                    tm_minus[b] = if use_r_as_model_t {
                        r_minus[b]
                    } else {
                        0.5_f32 * (r_minus[b] + t)
                    };
                    plans.push(Plan::Central { h });
                } else {
                    let room_above = (t - r).max(0.0_f32);
                    let room_below = r.max(0.0_f32);
                    if room_above >= room_below && room_above >= 1e-6_f32 {
                        let hf = h.min(room_above);
                        need_plus = true;
                        for i in 0..per_ex {
                            x_plus[base + i] = x_anc[base + i] + hf * v_inst[base + i];
                        }
                        r_plus[b] = r + hf;
                        tm_plus[b] = if use_r_as_model_t {
                            r_plus[b]
                        } else {
                            0.5_f32 * (r_plus[b] + t)
                        };
                        plans.push(Plan::Forward { hf });
                    } else if room_below >= 1e-6_f32 {
                        let hb = h.min(room_below);
                        need_minus = true;
                        for i in 0..per_ex {
                            x_minus[base + i] = x_anc[base + i] - hb * v_inst[base + i];
                        }
                        r_minus[b] = r - hb;
                        tm_minus[b] = if use_r_as_model_t {
                            r_minus[b]
                        } else {
                            0.5_f32 * (r_minus[b] + t)
                        };
                        plans.push(Plan::Backward { hb });
                    } else {
                        plans.push(Plan::Zero);
                    }
                }
            } else {
                // Endpoint-anchored: differentiate along (x_t + h*v, r, t + h) with r <= t +/- h <= 1.
                if t + h <= 1.0_f32 && t - h >= r {
                    need_plus = true;
                    need_minus = true;
                    for i in 0..per_ex {
                        x_plus[base + i] = x_anc[base + i] + h * v_inst[base + i];
                        x_minus[base + i] = x_anc[base + i] - h * v_inst[base + i];
                    }
                    t_plus[b] = t + h;
                    t_minus[b] = t - h;
                    tm_plus[b] = (0.5_f32 * (r + t_plus[b])).clamp(0.0_f32, 1.0_f32);
                    tm_minus[b] = (0.5_f32 * (r + t_minus[b])).clamp(0.0_f32, 1.0_f32);
                    plans.push(Plan::Central { h });
                } else {
                    let room_above = (1.0_f32 - t).max(0.0_f32);
                    let room_below = (t - r).max(0.0_f32);
                    if room_above >= room_below && room_above >= 1e-6_f32 {
                        let hf = h.min(room_above);
                        need_plus = true;
                        for i in 0..per_ex {
                            x_plus[base + i] = x_anc[base + i] + hf * v_inst[base + i];
                        }
                        t_plus[b] = t + hf;
                        tm_plus[b] = (0.5_f32 * (r + t_plus[b])).clamp(0.0_f32, 1.0_f32);
                        plans.push(Plan::Forward { hf });
                    } else if room_below >= 1e-6_f32 {
                        let hb = h.min(room_below);
                        need_minus = true;
                        for i in 0..per_ex {
                            x_minus[base + i] = x_anc[base + i] - hb * v_inst[base + i];
                        }
                        t_minus[b] = t - hb;
                        tm_minus[b] = (0.5_f32 * (r + t_minus[b])).clamp(0.0_f32, 1.0_f32);
                        plans.push(Plan::Backward { hb });
                    } else {
                        plans.push(Plan::Zero);
                    }
                }
            }
        }

        let v_plus = if need_plus {
            Some(model.forward(
                &x_plus,
                &tm_plus,
                input.text_cond,
                input.pooled_cond,
                input.drop_mask,
                input.ref_latents,
                batch,
                input.l_text,
            )?)
        } else {
            None
        };
        let v_minus = if need_minus {
            Some(model.forward(
                &x_minus,
                &tm_minus,
                input.text_cond,
                input.pooled_cond,
                input.drop_mask,
                input.ref_latents,
                batch,
                input.l_text,
            )?)
        } else {
            None
        };

        let mut v_eff = vec![0.0_f32; cache.v_pred.len()];
        let mut loss_sum = 0.0_f64;
        let mut raw_mse_sum = 0.0_f64;
        let mut jvp_sq_sum = 0.0_f64;
        let mut jvp_elem_count = 0usize;
        let mut jvp_buf = vec![0.0_f32; per_ex];

        for b in 0..batch {
            let base = b * per_ex;
            let v_base_b = &cache.v_pred[base..base + per_ex];
            let u_pred_b = &u_preds[b];
            let v_b = &v_inst[base..base + per_ex];

            match plans[b] {
                Plan::Zero => jvp_buf.fill(0.0_f32),
                Plan::Central { h: hc } => {
                    let vp = &v_plus.as_ref().unwrap()[base..base + per_ex];
                    let vm = &v_minus.as_ref().unwrap()[base..base + per_ex];
                    let (up, _) = adapter.forward(vp, r_plus[b], t_plus[b]);
                    let (um, _) = adapter.forward(vm, r_minus[b], t_minus[b]);
                    let inv_2h = 0.5_f32 / hc;
                    for i in 0..per_ex {
                        let j = (up[i] - um[i]) * inv_2h;
                        jvp_buf[i] = j;
                        jvp_sq_sum += (j as f64) * (j as f64);
                    }
                    jvp_elem_count += per_ex;
                }
                Plan::Forward { hf } => {
                    let vp = &v_plus.as_ref().unwrap()[base..base + per_ex];
                    let (up, _) = adapter.forward(vp, r_plus[b], t_plus[b]);
                    let inv_h = 1.0_f32 / hf;
                    for i in 0..per_ex {
                        let j = (up[i] - u_pred_b[i]) * inv_h;
                        jvp_buf[i] = j;
                        jvp_sq_sum += (j as f64) * (j as f64);
                    }
                    jvp_elem_count += per_ex;
                }
                Plan::Backward { hb } => {
                    let vm = &v_minus.as_ref().unwrap()[base..base + per_ex];
                    let (um, _) = adapter.forward(vm, r_minus[b], t_minus[b]);
                    let inv_h = 1.0_f32 / hb;
                    for i in 0..per_ex {
                        let j = (u_pred_b[i] - um[i]) * inv_h;
                        jvp_buf[i] = j;
                        jvp_sq_sum += (j as f64) * (j as f64);
                    }
                    jvp_elem_count += per_ex;
                }
            }

            // Start-anchored PDE: u = v + (t - r) * D_{(v,1)_r} u  (flip jvp sign for meanflow_target)
            let u_tgt_b = if start_anchored {
                let neg_jvp: Vec<f32> = jvp_buf.iter().map(|&j| -j).collect();
                meanflow_target(v_b, r_batch[b], t_batch[b], &neg_jvp, cfg.jvp_clip)
            } else {
                meanflow_target(v_b, r_batch[b], t_batch[b], &jvp_buf, cfg.jvp_clip)
            };

            let (w_loss_b, raw_mse_b, d_u_b) =
                adaptive_meanflow_loss_and_grad(u_pred_b, &u_tgt_b, cfg.adaptive_p, cfg.adaptive_c);
            loss_sum += w_loss_b as f64;
            raw_mse_sum += raw_mse_b as f64;

            let d_v_base_b = adapter.backward(v_base_b, &scaches[b], &d_u_b, span_grads);
            let half_per = 0.5_f32 * (per_ex as f32);
            for i in 0..per_ex {
                v_eff[base + i] = v_base_b[i] - half_per * d_v_base_b[i];
            }
        }

        let _ = flow_backward(
            model,
            &cache,
            &x_anc,
            input.text_cond,
            input.pooled_cond,
            input.drop_mask,
            input.ref_latents,
            &v_eff,
            grad,
        )?;

        let inv_b = 1.0_f64 / (batch as f64);
        let jvp_rms = if jvp_elem_count > 0 {
            (jvp_sq_sum / (jvp_elem_count as f64)).sqrt() as f32
        } else {
            0.0_f32
        };
        Ok(MeanFlowMetrics {
            loss: (loss_sum * inv_b) as f32,
            raw_mse: (raw_mse_sum * inv_b) as f32,
            mean_span: (span_sum * inv_b) as f32,
            jvp_rms,
            flow_fraction: (flow_count as f32) / (batch as f32),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_meanflow_with_adapter_latents(
        model: &FlowImageTransformer,
        adapter: &SpanModulationAdapter,
        text_cond: &[f32],
        pooled_cond: &[f32],
        l_text: usize,
        cfg: &FlowSampleConfig,
        use_r_as_model_t: bool,
    ) -> Result<Vec<f32>> {
        let mcfg = &model.config;
        let n_img = mcfg.num_image_tokens();
        let pd = mcfg.patch_dim();
        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let mut x = sample_standard_normal(n_img * pd, &mut rng);
        let schedule = flow_time_schedule(cfg.steps, cfg.time_shift);

        for k in 0..cfg.steps {
            let r = schedule[k];
            let t = schedule[k + 1];
            let dt = t - r;
            let t_in = if use_r_as_model_t {
                r.clamp(0.0_f32, 1.0_f32)
            } else {
                (0.5_f32 * (r + t)).clamp(0.0_f32, 1.0_f32)
            };

            let u = if (cfg.cfg_scale - 1.0).abs() < 1e-6 {
                let v_c = model.forward(&x, &[t_in], text_cond, pooled_cond, &[false], None, 1, l_text)?;
                adapter.forward(&v_c, r, t).0
            } else {
                let n = x.len();
                let mut x2 = Vec::with_capacity(2 * n);
                x2.extend_from_slice(&x);
                x2.extend_from_slice(&x);
                let mut text2 = Vec::with_capacity(2 * text_cond.len());
                text2.extend_from_slice(text_cond);
                text2.extend_from_slice(text_cond);
                let mut pooled2 = Vec::with_capacity(2 * pooled_cond.len());
                pooled2.extend_from_slice(pooled_cond);
                pooled2.extend_from_slice(pooled_cond);
                let v_both = model.forward(
                    &x2,
                    &[t_in, t_in],
                    &text2,
                    &pooled2,
                    &[false, true],
                    None,
                    2,
                    l_text,
                )?;
                let (vc, vu) = v_both.split_at(n);
                let (uc, _) = adapter.forward(vc, r, t);
                let (uu, _) = adapter.forward(vu, r, t);
                let s = cfg.cfg_scale;
                (0..n).map(|i| uu[i] + s * (uc[i] - uu[i])).collect()
            };
            for (xi, &ui) in x.iter_mut().zip(u.iter()) {
                *xi += dt * ui;
            }
        }
        unpatchify_latents(mcfg, &x, 1)
    }

    #[test]
    #[ignore]
    fn benchmark_meanflow_vs_rectified_flow_ab() {
        use std::time::Instant;
        use crate::flow::backward::{
            flow_train_step_with_aux, pair_noise_sinkhorn_ot, FlowAuxConfig,
        };
        use crate::flow::checkpoint::FlowDataset;
        use crate::optim::OptimizerKind;
        use crate::flow::sample::sample_flow_latents;

        // First sanity-check the start-anchored forward MeanFlow PDE sign on ForwardCurvedAffineField.
        {
            let affine = CurvedAffineField {
                a: vec![0.85_f64, -1.15_f64, 0.55_f64, -0.7_f64],
                b0: vec![0.4_f64, -0.6_f64, 1.1_f64, -0.25_f64],
                b1: vec![-1.3_f64, 0.9_f64, -0.8_f64, 1.4_f64],
            };
            let fwd = ForwardCurvedAffineField(&affine);
            let x0 = vec![0.7_f32, -1.2_f32, 0.35_f32, 1.45_f32];
            let (r, t) = (0.2_f32, 0.85_f32);
            let x_r = affine.flow_map(&x0, 0.0, r);
            let v_r = affine.v_exact(&x_r, r);
            let u_exact = fwd.eval_u(&x_r, r, t);
            let h = 2e-3_f32;
            let xp: Vec<f32> = x_r.iter().zip(v_r.iter()).map(|(&x, &v)| x + h * v).collect();
            let xm: Vec<f32> = x_r.iter().zip(v_r.iter()).map(|(&x, &v)| x - h * v).collect();
            let up = fwd.eval_u(&xp, r + h, t);
            let um = fwd.eval_u(&xm, r - h, t);
            let jvp_r: Vec<f32> = up.iter().zip(um.iter()).map(|(&a, &b)| (a - b) / (2.0 * h)).collect();
            let max_err = u_exact
                .iter()
                .enumerate()
                .map(|(i, &ue)| (ue - (v_r[i] + (t - r) * jvp_r[i])).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err < 1e-4, "start-anchored forward MeanFlow PDE check failed: {max_err:.3e}");
        }

        // Exact architecture & dataset matching `sota_ab_benchmark_adamw_vs_zolotarev_ot_sigreg`.
        let cfg = FlowConfig {
            latent_channels: 4,
            latent_h: 4,
            latent_w: 4,
            patch_size: 1, // 16 image tokens, patch_dim = 4 (64D latent)
            text_dim: 16,
            max_text_tokens: 8,
            hidden_size: 32,
            num_layers: 4,
            num_heads: 4,
            mlp_intermediate: 64,
            time_embed_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            vae_scaling_factor: 1.0,
            ..FlowConfig::pilot()
        };

        let n_examples = 32usize;
        let l_text = 4usize;
        let batch_size = 8usize;
        let steps = 100usize;
        let ds = FlowDataset::synthetic_classes(&cfg, n_examples, l_text, false, 2026);

        let per_lat = cfg.latent_channels * cfg.latent_h * cfg.latent_w;
        let mut class_protos = vec![vec![0.0_f32; per_lat]; 4];
        let mut class_counts = [0_usize; 4];
        for i in 0..n_examples {
            let cls = i % 4;
            class_counts[cls] += 1;
            for k in 0..per_lat {
                class_protos[cls][k] += ds.latents[i * per_lat + k];
            }
        }
        for cls in 0..4 {
            for v in &mut class_protos[cls] {
                *v /= class_counts[cls] as f32;
            }
        }

        // Fixed validation batch for instantaneous boundary velocity MSE (r == t).
        let val_idxs: Vec<usize> = (0..8).collect();
        let (val_x1, val_txt, val_pool, _) = ds.gather_batch(&cfg, &val_idxs, &[false; 8]).unwrap();
        let mut val_rng = rand::rngs::StdRng::seed_from_u64(0xBEEF_1234);
        let val_noise = sample_standard_normal(val_x1.len(), &mut val_rng);
        let val_ts: Vec<f32> = (0..8).map(|i| 0.1 + 0.1 * (i as f32)).collect();
        let (val_xt, val_vt) = build_rectified_flow_targets(&val_x1, &val_noise, &val_ts, 8);

        let eval_val_mse = |m: &FlowImageTransformer, adapter: Option<&SpanModulationAdapter>| -> f32 {
            let mut vp = m
                .forward(&val_xt, &val_ts, &val_txt, &val_pool, &[false; 8], None, 8, l_text)
                .unwrap();
            if let Some(ad) = adapter {
                let per_ex = vp.len() / 8;
                for b in 0..8 {
                    let (u, _) = ad.forward(&vp[b * per_ex..(b + 1) * per_ex], val_ts[b], val_ts[b]);
                    vp[b * per_ex..(b + 1) * per_ex].copy_from_slice(&u);
                }
            }
            vp.iter()
                .zip(val_vt.iter())
                .map(|(&p, &t)| (p - t).powi(2))
                .sum::<f32>()
                / vp.len() as f32
        };

        let mut base_init = FlowImageTransformer::from_config(cfg.clone()).unwrap();
        base_init.init_weights(777);
        let init_mse = eval_val_mse(&base_init, None);

        let eval_seeds = [11_u64, 22, 33, 44, 55, 66]; // 4 classes x 6 seeds = 24 samples

        #[derive(Clone, Copy)]
        enum SamplerKind {
            RfEuler,
            RfHeun,
            MeanFlowMidpoint,
            MeanFlowAdapterMidpoint,
            MeanFlowAdapterStartR,
        }

        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt()
        };

        struct NfeEval {
            mean_l2: f32,
            cls_acc: f32,
            ms_per_sample: f64,
            samples: Vec<Vec<f32>>,
        }

        let eval_sampler = |model: &FlowImageTransformer,
                            adapter: Option<&SpanModulationAdapter>,
                            sampler: SamplerKind,
                            nfe: usize,
                            cfg_scale: f32|
         -> NfeEval {
            let mut l2_sum = 0.0_f64;
            let mut correct = 0usize;
            let mut samples = Vec::with_capacity(4 * eval_seeds.len());
            let t0 = Instant::now();
            for cls in 0..4 {
                let txt = &ds.text_embeds[cls * l_text * cfg.text_dim..(cls + 1) * l_text * cfg.text_dim];
                let pool = &ds.pooled_embeds[cls * cfg.text_dim..(cls + 1) * cfg.text_dim];
                for &seed in &eval_seeds {
                    let gen = match sampler {
                        SamplerKind::RfEuler => {
                            let sc = FlowSampleConfig {
                                steps: nfe,
                                cfg_scale,
                                time_shift: 1.0,
                                solver: OdeSolver::Euler,
                                seed,
                                unconditional: false,
                            };
                            sample_flow_latents(model, txt, pool, l_text, None, &sc).unwrap()
                        }
                        SamplerKind::RfHeun => {
                            // Heun uses 2 NFE/step; for 1-NFE fall back to 1-step Euler.
                            let (steps_s, solver) = if nfe < 2 {
                                (1, OdeSolver::Euler)
                            } else {
                                (nfe / 2, OdeSolver::Heun)
                            };
                            let sc = FlowSampleConfig {
                                steps: steps_s,
                                cfg_scale,
                                time_shift: 1.0,
                                solver,
                                seed,
                                unconditional: false,
                            };
                            sample_flow_latents(model, txt, pool, l_text, None, &sc).unwrap()
                        }
                        SamplerKind::MeanFlowMidpoint => {
                            let sc = FlowSampleConfig {
                                steps: nfe,
                                cfg_scale,
                                time_shift: 1.0,
                                solver: OdeSolver::Euler,
                                seed,
                                unconditional: false,
                            };
                            sample_meanflow_latents_with_adapter(
                                model,
                                txt,
                                pool,
                                l_text,
                                None,
                                &sc,
                                None,
                                MeanFlowAnchor::BackwardEnd,
                            )
                            .unwrap()
                        }
                        SamplerKind::MeanFlowAdapterMidpoint => {
                            let sc = FlowSampleConfig {
                                steps: nfe,
                                cfg_scale,
                                time_shift: 1.0,
                                solver: OdeSolver::Euler,
                                seed,
                                unconditional: false,
                            };
                            sample_meanflow_with_adapter_latents(
                                model,
                                adapter.unwrap(),
                                txt,
                                pool,
                                l_text,
                                &sc,
                                false,
                            )
                            .unwrap()
                        }
                        SamplerKind::MeanFlowAdapterStartR => {
                            let sc = FlowSampleConfig {
                                steps: nfe,
                                cfg_scale,
                                time_shift: 1.0,
                                solver: OdeSolver::Euler,
                                seed,
                                unconditional: false,
                            };
                            sample_meanflow_with_adapter_latents(
                                model,
                                adapter.unwrap(),
                                txt,
                                pool,
                                l_text,
                                &sc,
                                true,
                            )
                            .unwrap()
                        }
                    };
                    let d_tgt = l2(&gen, &class_protos[cls]);
                    let best_cls = (0..4)
                        .min_by(|&a, &b| {
                            l2(&gen, &class_protos[a]).total_cmp(&l2(&gen, &class_protos[b]))
                        })
                        .unwrap();
                    if best_cls == cls {
                        correct += 1;
                    }
                    l2_sum += d_tgt as f64;
                    samples.push(gen);
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let total = samples.len();
            NfeEval {
                mean_l2: (l2_sum / total as f64) as f32,
                cls_acc: (correct as f32) / (total as f32),
                ms_per_sample: elapsed_ms / (total as f64),
                samples,
            }
        };

        #[derive(Clone, Copy)]
        enum ArmMode {
            RectifiedFlow {
                kind: OptimizerKind,
                lr: f32,
                ot_eps: f32,
            },
            MeanFlowMidpoint {
                kind: OptimizerKind,
                lr: f32,
                ot_eps: f32,
                adaptive_p: f32,
            },
            MeanFlowSpanAdapter {
                kind: OptimizerKind,
                lr: f32,
                adapter_lr: f32,
                ot_eps: f32,
                adaptive_p: f32,
                start_anchored: bool,
                use_r_as_model_t: bool,
            },
        }

        let arms: Vec<(&str, ArmMode, Vec<(&str, SamplerKind)>)> = vec![
            (
                "1. RF (AdamW, indep)",
                ArmMode::RectifiedFlow {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    ot_eps: 0.0,
                },
                vec![
                    ("1a. RF (AdamW, indep) [Euler]", SamplerKind::RfEuler),
                    ("1b. RF (AdamW, indep) [Heun]", SamplerKind::RfHeun),
                ],
            ),
            (
                "2a. RF + OT(0.1) (AdamW)",
                ArmMode::RectifiedFlow {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    ot_eps: 0.1,
                },
                vec![("2a. RF + OT(0.1) (AdamW) [Euler]", SamplerKind::RfEuler)],
            ),
            (
                "2b. SOTA RF (ZoloMuon + OT(0.1))",
                ArmMode::RectifiedFlow {
                    kind: OptimizerKind::ZolotarevMuon,
                    lr: 1.5e-2,
                    ot_eps: 0.1,
                },
                vec![
                    ("2b. SOTA RF (ZoloMuon + OT(0.1)) [Euler]", SamplerKind::RfEuler),
                    ("2c. SOTA RF (ZoloMuon + OT(0.1)) [Heun]", SamplerKind::RfHeun),
                ],
            ),
            (
                "3. MeanFlow (midpoint, p=1.0, AdamW)",
                ArmMode::MeanFlowMidpoint {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    ot_eps: 0.0,
                    adaptive_p: 1.0,
                },
                vec![("3. MeanFlow (midpoint, p=1.0, AdamW)", SamplerKind::MeanFlowMidpoint)],
            ),
            (
                "4a. MeanFlow + OT(0.1) (midpoint, p=1.0, AdamW)",
                ArmMode::MeanFlowMidpoint {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    ot_eps: 0.1,
                    adaptive_p: 1.0,
                },
                vec![("4a. MeanFlow + OT(0.1) (midpoint, p=1.0, AdamW)", SamplerKind::MeanFlowMidpoint)],
            ),
            (
                "4b. MeanFlow + OT(0.1) (midpoint, p=1.0, ZoloMuon)",
                ArmMode::MeanFlowMidpoint {
                    kind: OptimizerKind::ZolotarevMuon,
                    lr: 1.5e-2,
                    ot_eps: 0.1,
                    adaptive_p: 1.0,
                },
                vec![("4b. MeanFlow + OT(0.1) (midpoint, p=1.0, ZoloMuon)", SamplerKind::MeanFlowMidpoint)],
            ),
            (
                "5a. MeanFlow + SpanAdapter (end-anc, t_mid, AdamW)",
                ArmMode::MeanFlowSpanAdapter {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    adapter_lr: 3e-3,
                    ot_eps: 0.0,
                    adaptive_p: 1.0,
                    start_anchored: false,
                    use_r_as_model_t: false,
                },
                vec![("5a. MeanFlow + SpanAdapter (end-anc, t_mid, AdamW)", SamplerKind::MeanFlowAdapterMidpoint)],
            ),
            (
                "5b. MeanFlow + SpanAdapter + OT(0.1) (end-anc, t_mid, AdamW)",
                ArmMode::MeanFlowSpanAdapter {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    adapter_lr: 3e-3,
                    ot_eps: 0.1,
                    adaptive_p: 1.0,
                    start_anchored: false,
                    use_r_as_model_t: false,
                },
                vec![("5b. MeanFlow + SpanAdapter + OT(0.1) (end-anc, t_mid, AdamW)", SamplerKind::MeanFlowAdapterMidpoint)],
            ),
            (
                "6a. [Diag] Fwd-MeanFlow + SpanAdapter (start-anc x_r, t=r, AdamW)",
                ArmMode::MeanFlowSpanAdapter {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    adapter_lr: 3e-3,
                    ot_eps: 0.0,
                    adaptive_p: 1.0,
                    start_anchored: true,
                    use_r_as_model_t: true,
                },
                vec![("6a. [Diag] Fwd-MeanFlow + SpanAdapter (start-anc, AdamW)", SamplerKind::MeanFlowAdapterStartR)],
            ),
            (
                "6b. [Diag] Fwd-MeanFlow + SpanAdapter + OT(0.1) (start-anc, AdamW)",
                ArmMode::MeanFlowSpanAdapter {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    adapter_lr: 3e-3,
                    ot_eps: 0.1,
                    adaptive_p: 1.0,
                    start_anchored: true,
                    use_r_as_model_t: true,
                },
                vec![("6b. [Diag] Fwd-MeanFlow + SpanAdapter + OT(0.1) (start-anc, AdamW)", SamplerKind::MeanFlowAdapterStartR)],
            ),
            (
                "6c. [Diag] Fwd-MeanFlow + SpanAdapter + OT(0.1) (start-anc, p=0.0)",
                ArmMode::MeanFlowSpanAdapter {
                    kind: OptimizerKind::AdamW,
                    lr: 3e-3,
                    adapter_lr: 3e-3,
                    ot_eps: 0.1,
                    adaptive_p: 0.0,
                    start_anchored: true,
                    use_r_as_model_t: true,
                },
                vec![("6c. [Diag] Fwd-MeanFlow + SpanAdapter + OT(0.1) (p=0.0, AdamW)", SamplerKind::MeanFlowAdapterStartR)],
            ),
            (
                "6d. [Diag] Fwd-MeanFlow + SpanAdapter + OT(0.1) (start-anc, ZoloMuon)",
                ArmMode::MeanFlowSpanAdapter {
                    kind: OptimizerKind::ZolotarevMuon,
                    lr: 1.5e-2,
                    adapter_lr: 3e-3,
                    ot_eps: 0.1,
                    adaptive_p: 1.0,
                    start_anchored: true,
                    use_r_as_model_t: true,
                },
                vec![("6d. [Diag] Fwd-MeanFlow + SpanAdapter + OT(0.1) (ZoloMuon)", SamplerKind::MeanFlowAdapterStartR)],
            ),
        ];

        println!("\n================================================================================");
        println!("EXPERIMENT 1A: System M (MeanFlow) vs Standard & SOTA Rectified Flow (100 steps)");
        println!(
            "Dataset: FlowDataset::synthetic_classes(n={n_examples}, 4 classes, 4x4x4=64D) | batch={batch_size} | init_val_mse={init_mse:.4}"
        );
        println!("Eval: 4 classes x {} seeds = {} samples per NFE", eval_seeds.len(), 4 * eval_seeds.len());
        println!("================================================================================\n");

        struct TrainedArm {
            model: FlowImageTransformer,
            adapter: Option<SpanModulationAdapter>,
            val_mse: f32,
            train_ms_per_step: f64,
            evals: Vec<(&'static str, SamplerKind)>,
        }

        let mut trained: Vec<TrainedArm> = Vec::with_capacity(arms.len());
        for (_arm_name, mode, samplers) in arms {
            let mut model = base_init.clone();
            let mut grad = FlowGradients::zeros_for(&model);
            let mut rng = rand::rngs::StdRng::seed_from_u64(0x507A_2026);
            let mut adapter_opt: Option<(SpanModulationAdapter, SpanModulationGrads, SpanAdapterAdamW)> =
                None;

            let (kind, lr) = match mode {
                ArmMode::RectifiedFlow { kind, lr, .. } => (kind, lr),
                ArmMode::MeanFlowMidpoint { kind, lr, .. } => (kind, lr),
                ArmMode::MeanFlowSpanAdapter { kind, lr, adapter_lr, .. } => {
                    let ad = SpanModulationAdapter::new(cfg.patch_dim(), 4, 32, 0xA11CE);
                    let ag = SpanModulationGrads::zeros_for(&ad);
                    let ao = SpanAdapterAdamW::new(&ad, adapter_lr, 0.01);
                    adapter_opt = Some((ad, ag, ao));
                    (kind, lr)
                }
            };

            let mut opt = FlowAdamW::with_kind(
                &model,
                FlowAdamWConfig {
                    lr,
                    weight_decay: 0.01,
                    clip_norm: 2.0,
                    ..Default::default()
                },
                kind,
            );
            let aux_cfg = FlowAuxConfig::default();

            let t_train = Instant::now();
            for step in 0..steps {
                let start = (step * batch_size) % n_examples;
                let idxs: Vec<usize> = (0..batch_size).map(|k| (start + k) % n_examples).collect();
                let drop_mask: Vec<bool> = (0..batch_size).map(|k| (step + k) % 10 == 0).collect();
                let (x1, txt, pool, _) = ds.gather_batch(&cfg, &idxs, &[false; 8]).unwrap();
                let input = FlowBatchInput {
                    x1_clean: &x1,
                    text_cond: &txt,
                    pooled_cond: &pool,
                    drop_mask: &drop_mask,
                    ref_latents: None,
                    batch: batch_size,
                    l_text,
                };
                match mode {
                    ArmMode::RectifiedFlow { ot_eps, .. } => {
                        flow_train_step_with_aux(
                            &mut model,
                            &mut opt,
                            None,
                            &mut grad,
                            &input,
                            &aux_cfg,
                            None,
                            ot_eps,
                            &mut rng,
                        )
                        .unwrap();
                    }
                    ArmMode::MeanFlowMidpoint { ot_eps, adaptive_p, .. } => {
                        let mf_cfg = MeanFlowConfig {
                            flow_ratio: 0.25,
                            adaptive_p,
                            anchor: MeanFlowAnchor::BackwardEnd,
                            ..Default::default()
                        };
                        if ot_eps <= 0.0 {
                            meanflow_train_step(
                                &mut model,
                                &mut opt,
                                None,
                                &mut grad,
                                &input,
                                &mf_cfg,
                                &mut rng,
                            )
                            .unwrap();
                        } else {
                            let (r_b, t_b) = sample_r_t_batch(batch_size, &mut rng, &mf_cfg);
                            let x0_raw = sample_standard_normal(x1.len(), &mut rng);
                            let x0_ot = pair_noise_sinkhorn_ot(&x1, &x0_raw, batch_size, ot_eps as f64);
                            grad.zero_inplace();
                            meanflow_backward_step(
                                &model,
                                &mut grad,
                                &input,
                                &x0_ot,
                                &r_b,
                                &t_b,
                                &mf_cfg,
                            )
                            .unwrap();
                            grad.average_and_clip(1.0, opt.config.clip_norm);
                            opt.step(&mut model, &grad);
                        }
                    }
                    ArmMode::MeanFlowSpanAdapter {
                        ot_eps,
                        adaptive_p,
                        start_anchored,
                        use_r_as_model_t,
                        ..
                    } => {
                        let mf_cfg = MeanFlowConfig {
                            flow_ratio: 0.25,
                            adaptive_p,
                            ..Default::default()
                        };
                        let (r_b, t_b) = sample_r_t_batch(batch_size, &mut rng, &mf_cfg);
                        let x0_raw = sample_standard_normal(x1.len(), &mut rng);
                        let x0 = if ot_eps > 0.0 {
                            pair_noise_sinkhorn_ot(&x1, &x0_raw, batch_size, ot_eps as f64)
                        } else {
                            x0_raw
                        };
                        let (ad, ag, ao) = adapter_opt.as_mut().unwrap();
                        grad.zero_inplace();
                        ag.zero();
                        meanflow_backward_step_with_span_adapter(
                            &model,
                            ad,
                            &mut grad,
                            ag,
                            &input,
                            &x0,
                            &r_b,
                            &t_b,
                            &mf_cfg,
                            start_anchored,
                            use_r_as_model_t,
                        )
                        .unwrap();
                        grad.average_and_clip(1.0, opt.config.clip_norm);
                        opt.step(&mut model, &grad);
                        ao.step(ad, ag, 1.0_f32 / (batch_size as f32));
                    }
                }
            }
            let train_ms_per_step = (t_train.elapsed().as_secs_f64() * 1000.0) / (steps as f64);
            let adapter = adapter_opt.map(|(a, _, _)| a);
            let val_mse = eval_val_mse(&model, adapter.as_ref());
            trained.push(TrainedArm {
                model,
                adapter,
                val_mse,
                train_ms_per_step,
                evals: samplers,
            });
        }

        for &cfg_scale in &[2.0_f32, 1.0_f32] {
            println!("--- CFG Scale = {cfg_scale:.1} ---");
            println!(
                "{:<66} | {:>7} | {:>7} | {:>11} | {:>11} | {:>11} | {:>11} | {:>7} | {:>18}",
                "Arm",
                "valMSE",
                "ms/stp",
                "1-NFE L2/Acc",
                "2-NFE L2/Acc",
                "4-NFE L2/Acc",
                "8-NFE L2/Acc",
                "1v8Drft",
                "ms/smp (1/2/4/8)"
            );
            println!("{}", "-".repeat(172));

            for arm in &trained {
                for &(name, sampler) in &arm.evals {
                    let e1 = eval_sampler(&arm.model, arm.adapter.as_ref(), sampler, 1, cfg_scale);
                    let e2 = eval_sampler(&arm.model, arm.adapter.as_ref(), sampler, 2, cfg_scale);
                    let e4 = eval_sampler(&arm.model, arm.adapter.as_ref(), sampler, 4, cfg_scale);
                    let e8 = eval_sampler(&arm.model, arm.adapter.as_ref(), sampler, 8, cfg_scale);

                    let drift_1v8: f32 = (e1
                        .samples
                        .iter()
                        .zip(e8.samples.iter())
                        .map(|(a, b)| l2(a, b) as f64)
                        .sum::<f64>()
                        / e1.samples.len() as f64) as f32;

                    println!(
                        "{:<66} | {:>7.4} | {:>7.2} | {:>5.2}/{:>4.0}% | {:>5.2}/{:>4.0}% | {:>5.2}/{:>4.0}% | {:>5.2}/{:>4.0}% | {:>7.3} | {:>4.2}/{:>4.2}/{:>4.2}/{:>4.2}",
                        name,
                        arm.val_mse,
                        arm.train_ms_per_step,
                        e1.mean_l2,
                        e1.cls_acc * 100.0,
                        e2.mean_l2,
                        e2.cls_acc * 100.0,
                        e4.mean_l2,
                        e4.cls_acc * 100.0,
                        e8.mean_l2,
                        e8.cls_acc * 100.0,
                        drift_1v8,
                        e1.ms_per_sample,
                        e2.ms_per_sample,
                        e4.ms_per_sample,
                        e8.ms_per_sample,
                    );
                }
            }
            println!();
        }
    }
}
