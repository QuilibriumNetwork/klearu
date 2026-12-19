//! Batched CFG ODE sampler (Euler & 2nd-order Heun) for [`FlowImageTransformer`].
//!
//! Integrates the Rectified-Flow probability flow ODE from pure noise `t = 0`
//! to clean continuous VAE latents `t = 1`:
//!
//!   `dx / dt = v_θ(x_t, t, cond)`
//!
//! When `cfg_scale != 1.0`, conditional and unconditional velocity predictions
//! are evaluated in a single batched `B = 2` forward pass (`drop_mask = [false, true]`)
//! so BLAS contractions achieve higher arithmetic intensity on CPU.

use rand::SeedableRng;

use crate::error::{ImageGenError, Result};
use crate::flow::backward::sample_standard_normal;
use crate::flow::model::{patchify_latents, unpatchify_latents, FlowImageTransformer};

/// ODE integration scheme for Rectified-Flow sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdeSolver {
    /// 1st-order Euler method (1 NFE per step).
    Euler,
    /// 2nd-order Heun predictor-corrector (2 NFE per step; sharper at low step counts).
    Heun,
}

/// Configuration for [`sample_flow_latents`].
#[derive(Debug, Clone)]
pub struct FlowSampleConfig {
    /// Number of ODE integration steps (typical: 15–30 for Euler, 10–20 for Heun).
    pub steps: usize,
    /// Classifier-free guidance scale (`1.0` disables CFG; typical: `3.0–7.0`).
    pub cfg_scale: f32,
    /// SD3/Flux time-shift factor (`1.0` = uniform; `> 1.0` concentrates steps near high noise `t → 0`).
    pub time_shift: f32,
    /// ODE integrator.
    pub solver: OdeSolver,
    /// Deterministic RNG seed for initial Gaussian noise `x_0 ~ N(0, I)`.
    pub seed: u64,
    /// Force purely unconditional generation (`drop_mask = [true]`, `B = 1`).
    pub unconditional: bool,
}

impl Default for FlowSampleConfig {
    fn default() -> Self {
        Self {
            steps: 20,
            cfg_scale: 4.0,
            time_shift: 1.0,
            solver: OdeSolver::Heun,
            seed: 42,
            unconditional: false,
        }
    }
}

/// Build the monotonically increasing time grid `t_0 = 0.0, ..., t_steps = 1.0`
/// using the SD3/Flux noise-level time shift (`sigma = 1 - t`):
///
///   `t'(u) = u / (u + shift * (1 - u))`
///
/// For `shift == 1.0`, `t'(u) = u` (uniform). For `shift > 1.0`, more steps are
/// allocated near `t = 0` (high noise / global structure).
pub fn flow_time_schedule(steps: usize, time_shift: f32) -> Vec<f32> {
    let shift = if time_shift > 0.0 { time_shift } else { 1.0 };
    let mut sched = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let u = k as f32 / steps as f32;
        let t = if k == 0 {
            0.0
        } else if k == steps {
            1.0
        } else {
            u / (u + shift * (1.0 - u))
        };
        sched.push(t);
    }
    sched
}

/// Evaluate velocity `v_θ(x, t)` with optional batched `B = 2` CFG.
#[allow(clippy::too_many_arguments)]
pub fn eval_velocity_cfg(
    model: &FlowImageTransformer,
    x_patches: &[f32],
    t: f32,
    text_cond: &[f32],
    pooled_cond: &[f32],
    l_text: usize,
    ref_patches: Option<&[f32]>,
    cfg: &FlowSampleConfig,
) -> Result<Vec<f32>> {
    if cfg.unconditional {
        return model.forward(
            x_patches,
            &[t],
            text_cond,
            pooled_cond,
            &[true],
            ref_patches,
            1,
            l_text,
        );
    }
    if (cfg.cfg_scale - 1.0).abs() < 1e-6 {
        return model.forward(
            x_patches,
            &[t],
            text_cond,
            pooled_cond,
            &[false],
            ref_patches,
            1,
            l_text,
        );
    }

    // Batched B = 2 CFG evaluation: slot 0 = conditional, slot 1 = unconditional.
    let n = x_patches.len();
    let mut x2 = Vec::with_capacity(2 * n);
    x2.extend_from_slice(x_patches);
    x2.extend_from_slice(x_patches);

    let mut text2 = Vec::with_capacity(2 * text_cond.len());
    text2.extend_from_slice(text_cond);
    text2.extend_from_slice(text_cond);

    let mut pooled2 = Vec::with_capacity(2 * pooled_cond.len());
    pooled2.extend_from_slice(pooled_cond);
    pooled2.extend_from_slice(pooled_cond);

    let ref2 = ref_patches.map(|rp| {
        let mut buf = Vec::with_capacity(2 * rp.len());
        buf.extend_from_slice(rp);
        buf.extend_from_slice(rp);
        buf
    });

    let v_both = model.forward(
        &x2,
        &[t, t],
        &text2,
        &pooled2,
        &[false, true],
        ref2.as_deref(),
        2,
        l_text,
    )?;

    let (v_cond, v_uncond) = v_both.split_at(n);
    let s = cfg.cfg_scale;
    let mut v_out = vec![0.0_f32; n];
    for i in 0..n {
        v_out[i] = v_uncond[i] + s * (v_cond[i] - v_uncond[i]);
    }
    Ok(v_out)
}

/// Sample continuous NCHW latents `[C, H, W]` (already scaled by `vae_scaling_factor`)
/// from a trained [`FlowImageTransformer`].
///
/// - `text_cond`: `[l_text, text_dim]`
/// - `pooled_cond`: `[text_dim]`
/// - `ref_latent_nchw`: optional `[C, H, W]` clean/marked-up reference image latent
///   for native in-context image editing.
///
/// To decode to RGB with `AutoencoderKL`, divide every element by
/// `model.config.vae_scaling_factor` and pass `[1, C, H, W]` into `vae.decode`.
pub fn sample_flow_latents(
    model: &FlowImageTransformer,
    text_cond: &[f32],
    pooled_cond: &[f32],
    l_text: usize,
    ref_latent_nchw: Option<&[f32]>,
    cfg: &FlowSampleConfig,
) -> Result<Vec<f32>> {
    if cfg.steps == 0 {
        return Err(ImageGenError::Config("sample steps must be > 0".into()));
    }
    let mcfg = &model.config;
    let n_img = mcfg.num_image_tokens();
    let pd = mcfg.patch_dim();

    let ref_patches = match ref_latent_nchw {
        Some(r) => Some(patchify_latents(mcfg, r, 1)?),
        None => None,
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
    let mut x = sample_standard_normal(n_img * pd, &mut rng);
    let schedule = flow_time_schedule(cfg.steps, cfg.time_shift);

    for k in 0..cfg.steps {
        let t0 = schedule[k];
        let t1 = schedule[k + 1];
        let dt = t1 - t0;

        let v0 = eval_velocity_cfg(
            model,
            &x,
            t0,
            text_cond,
            pooled_cond,
            l_text,
            ref_patches.as_deref(),
            cfg,
        )?;

        match cfg.solver {
            OdeSolver::Euler => {
                for (xi, &vi) in x.iter_mut().zip(v0.iter()) {
                    *xi += dt * vi;
                }
            }
            OdeSolver::Heun => {
                let mut x_pred = vec![0.0_f32; x.len()];
                for i in 0..x.len() {
                    x_pred[i] = x[i] + dt * v0[i];
                }
                let v1 = eval_velocity_cfg(
                    model,
                    &x_pred,
                    t1,
                    text_cond,
                    pooled_cond,
                    l_text,
                    ref_patches.as_deref(),
                    cfg,
                )?;
                let half_dt = 0.5 * dt;
                for i in 0..x.len() {
                    x[i] += half_dt * (v0[i] + v1[i]);
                }
            }
        }
    }

    unpatchify_latents(mcfg, &x, 1)
}
