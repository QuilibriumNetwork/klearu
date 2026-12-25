//! **Phase 4A — 3D Spatiotemporal Video MeanFlow (`FlowVideoTransformer3d` + `vae3d` Bridge).**
//!
//! Extends Klearu's continuous-latent Rectified-Flow / MeanFlow architecture to
//! full 3D spatiotemporal video latents `[B, C, T, H, W]` with:
//!
//! 1. **[`FlowVideo3dConfig`]**: 3D tubelet patching `(patch_t, patch_h, patch_w)`,
//!    Wan 16-channel spatiotemporal latent presets ([`FlowVideo3dConfig::pilot_wan_vae3d_config`]),
//!    and full support for all [`ExoticMlpType`] variants (`SwiGlu`, `ZeroWeightEtf`,
//!    `Symplectic`, and `PortHamiltonian`), plus optional `LdrOperator`,
//!    `NonAbelianCayleyRotor`, `CompactWy`, and tropical sparse attention.
//! 2. **Exact 3D Axial RoPE `(t, y, x)`** ([`compute_rope_3d_tables`]): splits
//!    `head_dim` cleanly into 3 even frequency axes `(d_t, d_h, d_w)` with
//!    spatially symmetric `d_h == d_w` (matching Wan's `(44, 42, 42)` at
//!    `head_dim = 128`), placing text conditioning tokens at `(0, 0, 0)` and
//!    video tubelets at `(1 + t, 1 + y, 1 + x)` (V-JEPA 2 / Wan convention),
//!    paired with exact invertible 3D tubelet [`patchify_video_3d`] /
//!    [`unpatchify_video_3d`].
//! 3. **[`FlowVideoTransformer3d`]**: composes [`FlowLinear`], [`FlowRmsNorm`],
//!    and [`FlowBlock`] with PixArt-α AdaLN-Single timestep conditioning,
//!    per-head QK-Norm, 3D RoPE, joint text+video bidirectional SDPA, cached
//!    [`FlowVideoTransformer3d::forward_train`], exact analytical
//!    [`FlowVideoTransformer3d::backward`], and decoupled [`Video3dAdamW`].
//! 4. **Start-Anchored Forward MeanFlow + 1-Hodge Curl-Free Regularization +
//!    Brenier 1-Step OT Coupling**:
//!    - [`video3d_meanflow_train_step`] combining Geng et al. (2025) Start-Anchored
//!      Forward MeanFlow, optional Log-Sinkhorn OT mini-batch pairing
//!      (`pair_noise_sinkhorn_ot`), optional 1-Hodge curl-free spatial-frame
//!      regularization (`klearu_accel::hodge::project_curl_free`), and optional
//!      [`Video3dBrenierCoupler`] (`crate::brenier::IcnnPotential`).
//!    - [`sample_video3d_meanflow_latents`] supporting true **1-NFE**, **2-NFE**,
//!      and **N-step** semigroup video generation with batched `B = 2` CFG.
//! 5. **Direct `klearu-diffusion::vae3d` Video Actualization Bridge**:
//!    [`decode_video3d_latents_with_vae3d`] decoding `[C, T, H, W]` latents
//!    through [`klearu_diffusion::vae3d::WanVae`] directly to validated RGB
//!    video frames `[3, T_px, H_px, W_px]`.

use klearu_accel::etf::ZeroWeightEtfMlp;
use klearu_accel::hodge::{project_curl_free, EdgeField2d};
use klearu_accel::ldr::LdrOperator;
use klearu_accel::wy::CompactWy;
use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_atrans_b, sgemm_row_major};
use klearu_diffusion::vae3d::{Vol, WanVae, WanVaeConfig};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::brenier::{train_brenier_from_ot_pairs, IcnnConfig, IcnnPotential};
use crate::error::{ImageGenError, Result};
use crate::exotic_arch::{NonAbelianCayleyRotor, SymplecticStack};
use crate::flow::backward::{
    build_rectified_flow_targets, pair_noise_sinkhorn_ot, sample_standard_normal,
};
use crate::flow::meanflow::{
    adaptive_meanflow_loss_and_grad, meanflow_forward_target, meanflow_target, sample_r_t_batch,
    MeanFlowAnchor, MeanFlowConfig, MeanFlowField, MeanFlowMetrics, SpanModulationAdapter,
    SpanModulationCache, SpanModulationGrads,
};
use crate::flow::model::{
    apply_rope_head_major_backward_inplace, apply_rope_head_major_inplace,
    bidirectional_sdpa_forward, rms_norm_gamma_forward, rms_norm_unit_forward, sigmoid, silu,
    sinusoidal_timesteps, ExoticMlpType, FlowBlock, FlowLinear, FlowRmsNorm,
};
use crate::flow::optim::{FlowAdamWConfig, FlowBlockGrad, FlowLinearGrad};
use crate::flow::sample::flow_time_schedule;
use crate::port_hamiltonian::{PortHamiltonianCache, PortHamiltonianConfig, PortHamiltonianStack};
use crate::sparse_attention::{
    tropical_bidirectional_attention_backward, tropical_bidirectional_attention_forward,
    TropicalBidirectionalOut,
};

/// Default RMSNorm epsilon shared across [`FlowVideoTransformer3d`].
pub const VIDEO3D_RMS_NORM_EPS: f32 = 1e-6_f32;

/// Convenience alias for `klearu_diffusion::vae3d::WanVae`.
pub type Vae3d = WanVae;

/// Convenience alias for `klearu_diffusion::vae3d::WanVaeConfig`.
pub type Vae3dConfig = WanVaeConfig;

// ============================================================================
// 1. Configuration (`FlowVideo3dConfig`)
// ============================================================================

/// Architecture configuration for [`FlowVideoTransformer3d`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FlowVideo3dConfig {
    /// Continuous 3D VAE latent channels (e.g. `16` for Wan 2.1, `48` for Wan 2.2).
    pub latent_channels: usize,
    /// Latent temporal frame count `T`.
    pub latent_t: usize,
    /// Latent spatial grid height `H`.
    pub latent_h: usize,
    /// Latent spatial grid width `W`.
    pub latent_w: usize,
    /// Temporal tubelet patch size `p_t`.
    pub patch_t: usize,
    /// Spatial tubelet patch height `p_h`.
    pub patch_h: usize,
    /// Spatial tubelet patch width `p_w`.
    pub patch_w: usize,
    /// Transformer hidden width `d`.
    pub hidden_size: usize,
    /// Number of bidirectional spatiotemporal transformer blocks.
    pub num_layers: usize,
    /// Number of attention heads (`head_dim = hidden_size / num_heads`, even and `>= 6`).
    pub num_heads: usize,
    /// MLP intermediate width `m` (SwiGLU / Symplectic hidden width).
    pub mlp_intermediate: usize,
    /// External continuous text conditioning dimension (e.g. `768` for CLIP-L / UMT5 proj).
    pub text_dim: usize,
    /// Sinusoidal timestep embedding dimension before the 2-layer timestep MLP.
    pub time_embed_dim: usize,
    /// 3D axial RoPE base frequency (`theta`).
    pub rope_theta: f32,
    /// Exotic MLP variant (`SwiGlu`, `ZeroWeightEtf`, `Symplectic`, or `PortHamiltonian`).
    #[serde(default)]
    pub mlp_type: ExoticMlpType,
    /// Half-rank `k` of optional per-block non-Abelian `SO(d)` Cayley rotor (`0` = disabled).
    #[serde(default)]
    pub cayley_rotor_rank: usize,
    /// Displacement rank `alpha` of optional LDR FFT attention output projection (`0` = dense).
    #[serde(default)]
    pub ldr_proj_rank: usize,
    /// Rank `k` of optional Compact WY Householder outlier-alignment preconditioner (`0` = disabled).
    #[serde(default)]
    pub wy_precond_rank: usize,
    /// Tropical `(max, +)` zero-multiply attention candidate top-k cap (`0` = dense attention).
    #[serde(default)]
    pub tropical_attn_topk: usize,
}

/// Split an even `head_dim >= 6` into 3 positive even axial RoPE dimensions `(d_t, d_h, d_w)`
/// summing to `head_dim` with exact spatial symmetry `d_h == d_w`.
///
/// Matches Wan 2.1 / Wan 2.2's `(44, 42, 42)` split at `head_dim = 128`.
#[inline]
pub fn rope_3d_axis_dims(head_dim: usize) -> (usize, usize, usize) {
    let total_pairs = head_dim / 2;
    let base_pairs = total_pairs / 3;
    let rem = total_pairs % 3;
    match rem {
        0 => (2 * base_pairs, 2 * base_pairs, 2 * base_pairs),
        1 => (2 * (base_pairs + 1), 2 * base_pairs, 2 * base_pairs),
        _ => (2 * base_pairs, 2 * (base_pairs + 1), 2 * (base_pairs + 1)),
    }
}

impl FlowVideo3dConfig {
    /// Tiny CPU configuration for fast deterministic tests and gradient checks.
    pub fn tiny_test_config() -> Self {
        Self {
            latent_channels: 4,
            latent_t: 2,
            latent_h: 4,
            latent_w: 4,
            patch_t: 1,
            patch_h: 2,
            patch_w: 2,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 2,
            mlp_intermediate: 24,
            text_dim: 8,
            time_embed_dim: 8,
            rope_theta: 10_000.0,
            mlp_type: ExoticMlpType::SwiGlu,
            cayley_rotor_rank: 0,
            ldr_proj_rank: 0,
            wy_precond_rank: 0,
            tropical_attn_topk: 0,
        }
    }

    /// Pilot Wan `vae3d` video configuration matching 16-channel spatiotemporal latents
    /// (`[16, 4, 16, 16]` -> 13 pixel frames at 128×128 under Wan 2.1's 4× temporal / 8× spatial VAE).
    pub fn pilot_wan_vae3d_config() -> Self {
        Self {
            latent_channels: 16,
            latent_t: 4,
            latent_h: 16,
            latent_w: 16,
            patch_t: 1,
            patch_h: 2,
            patch_w: 2,
            hidden_size: 256,
            num_layers: 8,
            num_heads: 4,
            mlp_intermediate: 704,
            text_dim: 768,
            time_embed_dim: 256,
            rope_theta: 10_000.0,
            mlp_type: ExoticMlpType::SwiGlu,
            cayley_rotor_rank: 0,
            ldr_proj_rank: 0,
            wy_precond_rank: 0,
            tropical_attn_topk: 0,
        }
    }

    /// Flattened scalar dimension of one 3D spatiotemporal tubelet `C * p_t * p_h * p_w`.
    #[inline]
    pub fn patch_dim(&self) -> usize {
        self.latent_channels * self.patch_t * self.patch_h * self.patch_w
    }

    /// Temporal tubelet grid length `T / p_t`.
    #[inline]
    pub fn grid_t(&self) -> usize {
        self.latent_t / self.patch_t
    }

    /// Spatial tubelet grid height `H / p_h`.
    #[inline]
    pub fn grid_h(&self) -> usize {
        self.latent_h / self.patch_h
    }

    /// Spatial tubelet grid width `W / p_w`.
    #[inline]
    pub fn grid_w(&self) -> usize {
        self.latent_w / self.patch_w
    }

    /// Total number of 3D video tubelet tokens `grid_t * grid_h * grid_w`.
    #[inline]
    pub fn num_video_tokens(&self) -> usize {
        self.grid_t() * self.grid_h() * self.grid_w()
    }

    /// Per-head channel width `hidden_size / num_heads`.
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// True when attention `o_proj` is replaced by a Low-Displacement-Rank FFT operator.
    #[inline]
    pub fn use_ldr_o_proj(&self) -> bool {
        self.ldr_proj_rank > 0 && self.hidden_size.is_power_of_two()
    }

    /// Validate all structural dimensions, 3D RoPE axis constraints, and exotic MLP invariants.
    pub fn validate(&self) -> Result<()> {
        if self.latent_channels == 0
            || self.latent_t == 0
            || self.latent_h == 0
            || self.latent_w == 0
        {
            return Err(ImageGenError::Config(
                "latent_channels, latent_t, latent_h, and latent_w must be > 0".into(),
            ));
        }
        if self.patch_t == 0 || self.patch_h == 0 || self.patch_w == 0 {
            return Err(ImageGenError::Config(
                "patch_t, patch_h, and patch_w must be > 0".into(),
            ));
        }
        if !self.latent_t.is_multiple_of(self.patch_t)
            || !self.latent_h.is_multiple_of(self.patch_h)
            || !self.latent_w.is_multiple_of(self.patch_w)
        {
            return Err(ImageGenError::Config(format!(
                "latent volume {}x{}x{} must be divisible by tubelet patch {}x{}x{}",
                self.latent_t,
                self.latent_h,
                self.latent_w,
                self.patch_t,
                self.patch_h,
                self.patch_w
            )));
        }
        if self.hidden_size == 0
            || self.num_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_heads)
        {
            return Err(ImageGenError::Config(
                "hidden_size must be a non-zero multiple of num_heads".into(),
            ));
        }
        let dh = self.head_dim();
        if dh < 6 || !dh.is_multiple_of(2) {
            return Err(ImageGenError::Config(format!(
                "3D axial RoPE requires even head_dim >= 6, got {dh}"
            )));
        }
        if self.time_embed_dim == 0 || !self.time_embed_dim.is_multiple_of(2) {
            return Err(ImageGenError::Config(
                "time_embed_dim must be a positive even integer".into(),
            ));
        }
        if self.text_dim == 0 || self.num_layers == 0 || self.mlp_intermediate == 0 {
            return Err(ImageGenError::Config(
                "text_dim, num_layers, and mlp_intermediate must be > 0".into(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0_f32 {
            return Err(ImageGenError::Config(format!(
                "rope_theta must be finite and > 0, got {}",
                self.rope_theta
            )));
        }
        match self.mlp_type {
            ExoticMlpType::SwiGlu => {}
            ExoticMlpType::ZeroWeightEtf { num_bases, .. } => {
                if self.hidden_size < 4 || !self.hidden_size.is_power_of_two() {
                    return Err(ImageGenError::Config(format!(
                        "ZeroWeightEtf MLP requires power-of-two hidden_size >= 4, got {}",
                        self.hidden_size
                    )));
                }
                if num_bases == 0 {
                    return Err(ImageGenError::Config(
                        "ZeroWeightEtf MLP requires num_bases >= 1".into(),
                    ));
                }
            }
            ExoticMlpType::Symplectic { num_layers, dt } => {
                if !self.hidden_size.is_multiple_of(2) {
                    return Err(ImageGenError::Config(format!(
                        "Symplectic MLP requires even hidden_size, got {}",
                        self.hidden_size
                    )));
                }
                if num_layers == 0 || !dt.is_finite() || dt == 0.0 {
                    return Err(ImageGenError::Config(format!(
                        "Symplectic MLP requires num_layers >= 1 and finite non-zero dt, got num_layers={num_layers}, dt={dt}"
                    )));
                }
            }
            ExoticMlpType::PortHamiltonian {
                num_layers,
                skew_rank,
                diss_rank,
                dt,
            } => {
                if num_layers == 0 {
                    return Err(ImageGenError::Config(
                        "PortHamiltonian MLP requires num_layers >= 1".into(),
                    ));
                }
                if !dt.is_finite() || dt <= 0.0 {
                    return Err(ImageGenError::Config(format!(
                        "PortHamiltonian MLP requires finite dt > 0, got {dt}"
                    )));
                }
                if skew_rank > self.hidden_size || diss_rank > self.hidden_size {
                    return Err(ImageGenError::Config(format!(
                        "PortHamiltonian MLP requires skew_rank ({skew_rank}) and diss_rank ({diss_rank}) <= hidden_size ({})",
                        self.hidden_size
                    )));
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// 2. Exact 3D Axial RoPE `(t, y, x)` & Invertible 3D Tubelet Patchify
// ============================================================================

/// Precompute exact 3D axial RoPE `(cos, sin)` tables of shape `[S, head_dim]`
/// for joint token layout `[text(l_text), video(grid_t * grid_h * grid_w)]`.
///
/// - `head_dim` is split cleanly into 3 positive even axes `(d_t, d_h, d_w)`
///   with `d_t + d_h + d_w == head_dim` and `d_h == d_w`.
/// - Text / conditioning tokens receive `(0, 0, 0)` (exact identity rotation,
///   avoiding spurious positional decay between prompt tokens and video tubelets).
/// - Video tubelet `(gt, gy, gx)` receives `(1 + gt, 1 + gy, 1 + gx)`
///   (matching V-JEPA 2 / Wan 3D RoPE conventions).
pub fn compute_rope_3d_tables(cfg: &FlowVideo3dConfig, l_text: usize) -> (Vec<f32>, Vec<f32>) {
    let gt = cfg.grid_t();
    let gh = cfg.grid_h();
    let gw = cfg.grid_w();
    let n_vid = gt * gh * gw;
    let seq_len = l_text + n_vid;
    let dh = cfg.head_dim();
    let (d_t, d_h, d_w) = rope_3d_axis_dims(dh);
    debug_assert_eq!(d_t + d_h + d_w, dh);

    let inv_freq = |axis_dim: usize| -> Vec<f32> {
        let pairs = axis_dim / 2;
        (0..pairs)
            .map(|j| cfg.rope_theta.powf(-(2.0_f32 * j as f32) / (axis_dim as f32)))
            .collect()
    };
    let inv_t = inv_freq(d_t);
    let inv_h = inv_freq(d_h);
    let inv_w = inv_freq(d_w);

    let mut cos = vec![0.0_f32; seq_len * dh];
    let mut sin = vec![0.0_f32; seq_len * dh];

    let mut fill_pos = |pos: usize, t_coord: usize, y_coord: usize, x_coord: usize| {
        let base = pos * dh;
        let tf = t_coord as f32;
        let yf = y_coord as f32;
        let xf = x_coord as f32;

        for (j, &w_freq) in inv_t.iter().enumerate() {
            let (s, c) = (tf * w_freq).sin_cos();
            cos[base + 2 * j] = c;
            cos[base + 2 * j + 1] = c;
            sin[base + 2 * j] = s;
            sin[base + 2 * j + 1] = s;
        }
        let off_h = base + d_t;
        for (j, &w_freq) in inv_h.iter().enumerate() {
            let (s, c) = (yf * w_freq).sin_cos();
            cos[off_h + 2 * j] = c;
            cos[off_h + 2 * j + 1] = c;
            sin[off_h + 2 * j] = s;
            sin[off_h + 2 * j + 1] = s;
        }
        let off_w = off_h + d_h;
        for (j, &w_freq) in inv_w.iter().enumerate() {
            let (s, c) = (xf * w_freq).sin_cos();
            cos[off_w + 2 * j] = c;
            cos[off_w + 2 * j + 1] = c;
            sin[off_w + 2 * j] = s;
            sin[off_w + 2 * j + 1] = s;
        }
    };

    for pos in 0..l_text {
        fill_pos(pos, 0, 0, 0);
    }
    for it in 0..gt {
        for iy in 0..gh {
            for ix in 0..gw {
                let tok = (it * gh + iy) * gw + ix;
                fill_pos(l_text + tok, 1 + it, 1 + iy, 1 + ix);
            }
        }
    }
    (cos, sin)
}

/// Convert batched 3D video latents `[B, C, T, H, W]` into 3D tubelet tokens
/// `[B, N_vid, patch_dim]` (`N_vid = grid_t * grid_h * grid_w`,
/// `patch_dim = C * patch_t * patch_h * patch_w`).
pub fn patchify_video_3d(
    cfg: &FlowVideo3dConfig,
    latents_bcthw: &[f32],
    batch: usize,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    let c = cfg.latent_channels;
    let t = cfg.latent_t;
    let h = cfg.latent_h;
    let w = cfg.latent_w;
    let pt = cfg.patch_t;
    let ph = cfg.patch_h;
    let pw = cfg.patch_w;
    let vol_elems = c * t * h * w;
    let expected = batch * vol_elems;
    if latents_bcthw.len() != expected {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("{expected} BCTHW video latent floats"),
            got: format!("{}", latents_bcthw.len()),
        });
    }

    let gt = cfg.grid_t();
    let gh = cfg.grid_h();
    let gw = cfg.grid_w();
    let n_vid = gt * gh * gw;
    let pd = cfg.patch_dim();
    let mut out = vec![0.0_f32; batch * n_vid * pd];

    for b in 0..batch {
        let src_b = &latents_bcthw[b * vol_elems..(b + 1) * vol_elems];
        let dst_b = &mut out[b * n_vid * pd..(b + 1) * n_vid * pd];
        for it in 0..gt {
            for iy in 0..gh {
                for ix in 0..gw {
                    let tok_idx = (it * gh + iy) * gw + ix;
                    let tok = &mut dst_b[tok_idx * pd..(tok_idx + 1) * pd];
                    let mut k = 0;
                    for ci in 0..c {
                        let c_off = ci * t * h * w;
                        for dt in 0..pt {
                            let tt = it * pt + dt;
                            let t_off = c_off + tt * h * w;
                            for dy in 0..ph {
                                let yy = iy * ph + dy;
                                let y_off = t_off + yy * w;
                                for dx in 0..pw {
                                    let xx = ix * pw + dx;
                                    tok[k] = src_b[y_off + xx];
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Exact inverse of [`patchify_video_3d`]: `[B, N_vid, patch_dim]` -> `[B, C, T, H, W]`.
pub fn unpatchify_video_3d(
    cfg: &FlowVideo3dConfig,
    patches: &[f32],
    batch: usize,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    let c = cfg.latent_channels;
    let t = cfg.latent_t;
    let h = cfg.latent_h;
    let w = cfg.latent_w;
    let pt = cfg.patch_t;
    let ph = cfg.patch_h;
    let pw = cfg.patch_w;
    let gt = cfg.grid_t();
    let gh = cfg.grid_h();
    let gw = cfg.grid_w();
    let n_vid = gt * gh * gw;
    let pd = cfg.patch_dim();
    let expected = batch * n_vid * pd;
    if patches.len() != expected {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("{expected} video tubelet floats"),
            got: format!("{}", patches.len()),
        });
    }

    let vol_elems = c * t * h * w;
    let mut out = vec![0.0_f32; batch * vol_elems];
    for b in 0..batch {
        let src_b = &patches[b * n_vid * pd..(b + 1) * n_vid * pd];
        let dst_b = &mut out[b * vol_elems..(b + 1) * vol_elems];
        for it in 0..gt {
            for iy in 0..gh {
                for ix in 0..gw {
                    let tok_idx = (it * gh + iy) * gw + ix;
                    let tok = &src_b[tok_idx * pd..(tok_idx + 1) * pd];
                    let mut k = 0;
                    for ci in 0..c {
                        let c_off = ci * t * h * w;
                        for dt in 0..pt {
                            let tt = it * pt + dt;
                            let t_off = c_off + tt * h * w;
                            for dy in 0..ph {
                                let yy = iy * ph + dy;
                                let y_off = t_off + yy * w;
                                for dx in 0..pw {
                                    let xx = ix * pw + dx;
                                    dst_b[y_off + xx] = tok[k];
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 3. FlowVideoTransformer3d + Forward Cache + Exact Analytical Backprop + AdamW
// ============================================================================

fn build_video3d_block(cfg: &FlowVideo3dConfig, seed: u64) -> Result<FlowBlock> {
    let d = cfg.hidden_size;
    let dh = cfg.head_dim();
    let m = cfg.mlp_intermediate;
    let (o_proj, o_proj_ldr) = if cfg.use_ldr_o_proj() {
        let alpha = cfg.ldr_proj_rank;
        (
            FlowLinear::new(0, 0, false),
            Some(LdrOperator::new(
                d,
                alpha,
                vec![0.0; alpha * d],
                vec![0.0; alpha * d],
            )),
        )
    } else {
        (FlowLinear::new(d, d, false), None)
    };
    let cayley_rotor = if cfg.cayley_rotor_rank > 0 {
        Some(NonAbelianCayleyRotor::identity(d, cfg.cayley_rotor_rank))
    } else {
        None
    };
    let (mlp_gu, mlp_down, etf_mlp, symplectic, ph_mlp) = match cfg.mlp_type {
        ExoticMlpType::SwiGlu => (
            FlowLinear::new(d, 2 * m, false),
            FlowLinear::new(m, d, false),
            None,
            None,
            None,
        ),
        ExoticMlpType::ZeroWeightEtf { num_bases, top_k } => (
            FlowLinear::new(0, 0, false),
            FlowLinear::new(0, 0, false),
            Some(ZeroWeightEtfMlp::new(d, num_bases, top_k)),
            None,
            None,
        ),
        ExoticMlpType::Symplectic { num_layers, dt } => (
            FlowLinear::new(0, 0, false),
            FlowLinear::new(0, 0, false),
            None,
            Some(SymplecticStack::new(
                num_layers,
                d,
                m.max(1),
                dt,
                seed.wrapping_add(0x57B9_1EC7_A123_4567),
            )),
            None,
        ),
        ExoticMlpType::PortHamiltonian {
            num_layers,
            skew_rank,
            diss_rank,
            dt,
        } => {
            let ph_cfg = PortHamiltonianConfig {
                d_model: d,
                skew_rank,
                diss_rank,
                port_dim: 0,
                dt,
                substeps: 2,
            };
            let stack = PortHamiltonianStack::new(
                num_layers,
                ph_cfg,
                seed.wrapping_add(0x9077_4A11_1041_A123),
            )?;
            (
                FlowLinear::new(0, 0, false),
                FlowLinear::new(0, 0, false),
                None,
                None,
                Some(stack),
            )
        }
    };
    Ok(FlowBlock {
        adaln_bias: vec![0.0; 6 * d],
        qkv_proj: FlowLinear::new(d, 3 * d, false),
        q_norm: FlowRmsNorm::new(dh, VIDEO3D_RMS_NORM_EPS),
        k_norm: FlowRmsNorm::new(dh, VIDEO3D_RMS_NORM_EPS),
        o_proj,
        o_proj_ldr,
        cayley_rotor,
        attn_wy: None,
        mlp_gu,
        mlp_down,
        etf_mlp,
        symplectic,
        ph_mlp,
    })
}

/// 3D Spatiotemporal Continuous-Latent Video MeanFlow / Rectified-Flow Transformer.
#[derive(Clone)]
pub struct FlowVideoTransformer3d {
    pub config: FlowVideo3dConfig,
    /// Continuous 3D tubelet patch projection: `patch_dim -> d`.
    pub patch_in: FlowLinear,
    /// External text conditioning projection: `text_dim -> d` + RMSNorm.
    pub text_in: FlowLinear,
    pub text_in_norm: FlowRmsNorm,
    /// Learned unconditional replacement for dropped text sequence tokens `[d]`.
    pub null_text_embed: Vec<f32>,
    /// Global pooled text embedding projection: `text_dim -> d`.
    pub pooled_in: FlowLinear,
    /// Learned unconditional replacement for dropped pooled text embedding `[d]`.
    pub null_pooled_embed: Vec<f32>,
    /// Two-layer sinusoidal timestep MLP: `time_embed_dim -> d -> d`.
    pub t_mlp1: FlowLinear,
    pub t_mlp2: FlowLinear,
    /// PixArt-α shared AdaLN-Single projection: `SiLU(c) -> [6*d]`.
    pub shared_adaln: FlowLinear,
    /// Stack of bidirectional spatiotemporal DiT/Flux blocks (reusing [`FlowBlock`]).
    pub blocks: Vec<FlowBlock>,
    /// Final AdaLN modulation: `SiLU(c) -> [2*d]` (`shift_f, scale_f`, zero-init).
    pub final_adaln: FlowLinear,
    /// Final 3D tubelet velocity head: `d -> patch_dim` (zero-init).
    pub patch_out: FlowLinear,
}

/// Cached per-block activations saved by [`FlowVideoTransformer3d::forward_train`].
pub struct Video3dBlockCache {
    pub u1: Vec<f32>,
    pub inv1: Vec<f32>,
    pub h1: Vec<f32>,
    pub q_pre_norm: Vec<f32>,
    pub q_norm_invs: Vec<f32>,
    pub k_pre_norm: Vec<f32>,
    pub k_norm_invs: Vec<f32>,
    pub q_rot: Vec<f32>,
    pub k_rot: Vec<f32>,
    pub v_h: Vec<f32>,
    pub attn_w: Vec<f32>,
    pub tropical_attn: Option<TropicalBidirectionalOut>,
    pub attn_pre_o: Vec<f32>,
    pub cayley_in: Vec<f32>,
    pub o_out: Vec<f32>,
    pub u2: Vec<f32>,
    pub inv2: Vec<f32>,
    pub h2: Vec<f32>,
    pub gu: Vec<f32>,
    pub swiglu: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub ph_caches: Option<Vec<PortHamiltonianCache>>,
}

/// Full forward activation cache for exact analytical backpropagation through
/// [`FlowVideoTransformer3d`].
pub struct Video3dForwardCache {
    pub batch: usize,
    pub l_text: usize,
    pub seq_len: usize,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub t_freq: Vec<f32>,
    pub t_h1_pre: Vec<f32>,
    pub t_h1: Vec<f32>,
    pub c: Vec<f32>,
    pub c_silu: Vec<f32>,
    pub mod_shared: Vec<f32>,
    pub text_pre_norm: Vec<f32>,
    pub text_norm_invs: Vec<f32>,
    pub blocks: Vec<Video3dBlockCache>,
    pub u_final: Vec<f32>,
    pub inv_final: Vec<f32>,
    pub h_final: Vec<f32>,
    pub final_mod: Vec<f32>,
    pub v_pred: Vec<f32>,
}

/// Parameter-aligned gradient (or AdamW moment) buffers for [`FlowVideoTransformer3d`].
#[derive(Clone)]
pub struct Video3dGrads {
    pub patch_in: FlowLinearGrad,
    pub text_in: FlowLinearGrad,
    pub text_in_norm_gamma: Vec<f32>,
    pub null_text_embed: Vec<f32>,
    pub pooled_in: FlowLinearGrad,
    pub null_pooled_embed: Vec<f32>,
    pub t_mlp1: FlowLinearGrad,
    pub t_mlp2: FlowLinearGrad,
    pub shared_adaln: FlowLinearGrad,
    pub blocks: Vec<FlowBlockGrad>,
    pub final_adaln: FlowLinearGrad,
    pub patch_out: FlowLinearGrad,
}

impl Video3dGrads {
    /// Allocate zero-initialized gradient buffers mirroring `model`.
    pub fn zeros_for(model: &FlowVideoTransformer3d) -> Self {
        Self {
            patch_in: FlowLinearGrad::zeros_for(&model.patch_in),
            text_in: FlowLinearGrad::zeros_for(&model.text_in),
            text_in_norm_gamma: vec![0.0; model.text_in_norm.gamma.len()],
            null_text_embed: vec![0.0; model.null_text_embed.len()],
            pooled_in: FlowLinearGrad::zeros_for(&model.pooled_in),
            null_pooled_embed: vec![0.0; model.null_pooled_embed.len()],
            t_mlp1: FlowLinearGrad::zeros_for(&model.t_mlp1),
            t_mlp2: FlowLinearGrad::zeros_for(&model.t_mlp2),
            shared_adaln: FlowLinearGrad::zeros_for(&model.shared_adaln),
            blocks: model.blocks.iter().map(FlowBlockGrad::zeros_for).collect(),
            final_adaln: FlowLinearGrad::zeros_for(&model.final_adaln),
            patch_out: FlowLinearGrad::zeros_for(&model.patch_out),
        }
    }

    fn for_each_slice(&self, mut f: impl FnMut(&[f32])) {
        fn visit_lin(l: &FlowLinearGrad, f: &mut impl FnMut(&[f32])) {
            f(&l.weight);
            if let Some(ref b) = l.bias {
                f(b);
            }
        }
        visit_lin(&self.patch_in, &mut f);
        visit_lin(&self.text_in, &mut f);
        f(&self.text_in_norm_gamma);
        f(&self.null_text_embed);
        visit_lin(&self.pooled_in, &mut f);
        f(&self.null_pooled_embed);
        visit_lin(&self.t_mlp1, &mut f);
        visit_lin(&self.t_mlp2, &mut f);
        visit_lin(&self.shared_adaln, &mut f);
        for blk in &self.blocks {
            f(&blk.adaln_bias);
            visit_lin(&blk.qkv_proj, &mut f);
            f(&blk.q_norm_gamma);
            f(&blk.k_norm_gamma);
            visit_lin(&blk.o_proj, &mut f);
            if let Some(ref dg) = blk.o_proj_ldr_dg {
                f(dg);
            }
            if let Some(ref dh) = blk.o_proj_ldr_dh {
                f(dh);
            }
            if let Some(ref du) = blk.cayley_du {
                f(du);
            }
            if let Some(ref dv) = blk.cayley_dv {
                f(dv);
            }
            visit_lin(&blk.mlp_gu, &mut f);
            visit_lin(&blk.mlp_down, &mut f);
            if let Some(ref etf) = blk.etf_mlp {
                f(&etf.d_gate_scale);
                f(&etf.d_gate_bias);
                f(&etf.d_out_scale);
            }
            if let Some(ref symp) = blk.symplectic {
                for sb in symp {
                    f(&sb.dw_v);
                    f(&sb.db_v);
                    f(&sb.dw_t);
                    f(&sb.db_t);
                }
            }
            if let Some(ref ph) = blk.ph_mlp {
                for pb in ph {
                    f(&pb.d_u_j);
                    f(&pb.d_v_j);
                    f(&pb.d_l_r);
                    f(&pb.d_h_raw);
                    f(&pb.d_alpha);
                    f(&pb.d_b);
                }
            }
        }
        visit_lin(&self.final_adaln, &mut f);
        visit_lin(&self.patch_out, &mut f);
    }

    fn for_each_slice_mut(&mut self, mut f: impl FnMut(&mut [f32])) {
        fn visit_lin(l: &mut FlowLinearGrad, f: &mut impl FnMut(&mut [f32])) {
            f(&mut l.weight);
            if let Some(ref mut b) = l.bias {
                f(b);
            }
        }
        visit_lin(&mut self.patch_in, &mut f);
        visit_lin(&mut self.text_in, &mut f);
        f(&mut self.text_in_norm_gamma);
        f(&mut self.null_text_embed);
        visit_lin(&mut self.pooled_in, &mut f);
        f(&mut self.null_pooled_embed);
        visit_lin(&mut self.t_mlp1, &mut f);
        visit_lin(&mut self.t_mlp2, &mut f);
        visit_lin(&mut self.shared_adaln, &mut f);
        for blk in &mut self.blocks {
            f(&mut blk.adaln_bias);
            visit_lin(&mut blk.qkv_proj, &mut f);
            f(&mut blk.q_norm_gamma);
            f(&mut blk.k_norm_gamma);
            visit_lin(&mut blk.o_proj, &mut f);
            if let Some(ref mut dg) = blk.o_proj_ldr_dg {
                f(dg);
            }
            if let Some(ref mut dh) = blk.o_proj_ldr_dh {
                f(dh);
            }
            if let Some(ref mut du) = blk.cayley_du {
                f(du);
            }
            if let Some(ref mut dv) = blk.cayley_dv {
                f(dv);
            }
            visit_lin(&mut blk.mlp_gu, &mut f);
            visit_lin(&mut blk.mlp_down, &mut f);
            if let Some(ref mut etf) = blk.etf_mlp {
                f(&mut etf.d_gate_scale);
                f(&mut etf.d_gate_bias);
                f(&mut etf.d_out_scale);
            }
            if let Some(ref mut symp) = blk.symplectic {
                for sb in symp.iter_mut() {
                    f(&mut sb.dw_v);
                    f(&mut sb.db_v);
                    f(&mut sb.dw_t);
                    f(&mut sb.db_t);
                }
            }
            if let Some(ref mut ph) = blk.ph_mlp {
                for pb in ph.iter_mut() {
                    f(&mut pb.d_u_j);
                    f(&mut pb.d_v_j);
                    f(&mut pb.d_l_r);
                    f(&mut pb.d_h_raw);
                    f(&mut pb.d_alpha);
                    f(&mut pb.d_b);
                }
            }
        }
        visit_lin(&mut self.final_adaln, &mut f);
        visit_lin(&mut self.patch_out, &mut f);
    }

    /// Zero all gradient buffers in place without reallocating.
    pub fn zero_inplace(&mut self) {
        self.for_each_slice_mut(|s| {
            if s.len() >= 32_768 {
                s.par_chunks_mut(8192).for_each(|c| c.fill(0.0));
            } else {
                s.fill(0.0);
            }
        });
    }

    /// Compute global L2 norm across all gradient buffers in `f64`.
    pub fn global_norm(&self) -> f32 {
        let mut sum_sq = 0.0_f64;
        self.for_each_slice(|s| {
            let partial: f64 = if s.len() >= 32_768 {
                s.par_chunks(8192)
                    .map(|c| c.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>())
                    .sum()
            } else {
                s.iter().map(|&v| (v as f64) * (v as f64)).sum()
            };
            sum_sq += partial;
        });
        sum_sq.sqrt() as f32
    }

    /// Divide gradients by `divisor`, compute pre-clip L2 norm, and clip to `max_norm` if `> 0`.
    pub fn average_and_clip(&mut self, divisor: f32, max_norm: f32) -> f32 {
        let inv = if divisor > 0.0 { 1.0 / divisor } else { 1.0 };
        if (inv - 1.0).abs() > 1e-7 {
            self.for_each_slice_mut(|s| scale_slice(s, inv));
        }
        let norm = self.global_norm();
        if max_norm > 0.0 && norm > max_norm && norm.is_finite() {
            let clip = max_norm / (norm + 1e-6);
            self.for_each_slice_mut(|s| scale_slice(s, clip));
        }
        norm
    }
}

impl FlowVideoTransformer3d {
    /// Construct an uninitialized [`FlowVideoTransformer3d`] from `config`.
    pub fn from_config(config: FlowVideo3dConfig) -> Result<Self> {
        config.validate()?;
        let d = config.hidden_size;
        let pd = config.patch_dim();
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            blocks.push(build_video3d_block(
                &config,
                (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            )?);
        }
        Ok(Self {
            patch_in: FlowLinear::new(pd, d, true),
            text_in: FlowLinear::new(config.text_dim, d, true),
            text_in_norm: FlowRmsNorm::new(d, VIDEO3D_RMS_NORM_EPS),
            null_text_embed: vec![0.0; d],
            pooled_in: FlowLinear::new(config.text_dim, d, true),
            null_pooled_embed: vec![0.0; d],
            t_mlp1: FlowLinear::new(config.time_embed_dim, d, true),
            t_mlp2: FlowLinear::new(d, d, true),
            shared_adaln: FlowLinear::new(d, 6 * d, true),
            blocks,
            final_adaln: FlowLinear::new(d, 2 * d, true),
            patch_out: FlowLinear::new(d, pd, true),
            config,
        })
    }

    /// Standard DiT / Flux AdaLN-Zero initialization across all standard and exotic block variants.
    pub fn init_weights(&mut self, seed: u64) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let gauss = |rng: &mut rand::rngs::StdRng, std: f32| -> f32 {
            let u1 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
            let u2 = rng.gen::<f32>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            z.clamp(-3.0, 3.0) * std
        };
        let fill_linear = |rng: &mut rand::rngs::StdRng, lin: &mut FlowLinear, std: f32| {
            for w in &mut lin.weight {
                *w = gauss(rng, std);
            }
            if let Some(ref mut b) = lin.bias {
                b.fill(0.0);
            }
        };

        let xavier = |in_f: usize, out_f: usize| (2.0 / (in_f + out_f) as f32).sqrt();
        let depth_scale = (2.0 * self.config.num_layers as f32).sqrt().recip();

        let p_std = xavier(self.patch_in.in_features, self.patch_in.out_features);
        fill_linear(&mut rng, &mut self.patch_in, p_std);

        let t_std = xavier(self.text_in.in_features, self.text_in.out_features);
        fill_linear(&mut rng, &mut self.text_in, t_std);
        self.text_in_norm.gamma.fill(1.0);
        for v in &mut self.null_text_embed {
            *v = gauss(&mut rng, 0.02);
        }

        fill_linear(&mut rng, &mut self.pooled_in, t_std);
        for v in &mut self.null_pooled_embed {
            *v = gauss(&mut rng, 0.02);
        }

        fill_linear(&mut rng, &mut self.t_mlp1, 0.02);
        fill_linear(&mut rng, &mut self.t_mlp2, 0.02);

        // DiT AdaLN-Zero: blocks start as identity and initial velocity is 0.
        self.shared_adaln.weight.fill(0.0);
        if let Some(ref mut b) = self.shared_adaln.bias {
            b.fill(0.0);
        }
        self.final_adaln.weight.fill(0.0);
        if let Some(ref mut b) = self.final_adaln.bias {
            b.fill(0.0);
        }
        self.patch_out.weight.fill(0.0);
        if let Some(ref mut b) = self.patch_out.bias {
            b.fill(0.0);
        }

        let d = self.config.hidden_size;
        let m = self.config.mlp_intermediate;
        let qkv_std = xavier(d, d);
        let o_std = qkv_std * depth_scale;
        let gu_std = xavier(d, m);
        let down_std = xavier(m, d) * depth_scale;
        for (bi, blk) in self.blocks.iter_mut().enumerate() {
            blk.attn_wy = None;
            blk.adaln_bias.fill(0.0);
            fill_linear(&mut rng, &mut blk.qkv_proj, qkv_std);
            blk.q_norm.gamma.fill(1.0);
            blk.k_norm.gamma.fill(1.0);
            fill_linear(&mut rng, &mut blk.o_proj, o_std);
            if let Some(ref mut ldr) = blk.o_proj_ldr {
                let s =
                    (0.3 * depth_scale / (d as f32 * (ldr.alpha.max(1) as f32).sqrt())).sqrt();
                for w in ldr.g_mut() {
                    *w = gauss(&mut rng, s);
                }
                for w in ldr.h_mut() {
                    *w = gauss(&mut rng, s);
                }
            }
            if let Some(ref mut rotor) = blk.cayley_rotor {
                let rseed =
                    seed.wrapping_add((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                *rotor = NonAbelianCayleyRotor::new(d, rotor.rank, rseed);
            }
            fill_linear(&mut rng, &mut blk.mlp_gu, gu_std);
            fill_linear(&mut rng, &mut blk.mlp_down, down_std);
            if let Some(ref mut etf) = blk.etf_mlp {
                for w in etf.gate_scale_mut() {
                    *w = 1.0 + gauss(&mut rng, 0.05);
                }
                for w in etf.gate_bias_mut() {
                    *w = gauss(&mut rng, 0.02);
                }
                for w in etf.out_scale_mut() {
                    *w = depth_scale * (1.0 + gauss(&mut rng, 0.05));
                }
            }
            if let Some(ref mut symp) = blk.symplectic {
                if !symp.blocks.is_empty() {
                    let nl = symp.blocks.len();
                    let hd = symp.blocks[0].hidden_dim;
                    let dt = symp.blocks[0].dt;
                    let sseed =
                        seed.wrapping_add((bi as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
                    *symp = SymplecticStack::new(nl, d, hd, dt, sseed);
                }
            }
            if let Some(ref mut ph) = blk.ph_mlp {
                if !ph.blocks.is_empty() {
                    let nl = ph.blocks.len();
                    let ph_cfg = ph.blocks[0].config.clone();
                    let pseed =
                        seed.wrapping_add((bi as u64 + 1).wrapping_mul(0x9077_4A11_1041_A123));
                    *ph = PortHamiltonianStack::new(nl, ph_cfg, pseed)
                        .expect("validated PortHamiltonianConfig in init_weights");
                }
            }
        }
        if self.config.wy_precond_rank > 0 {
            self.apply_wy_preconditioning(self.config.wy_precond_rank);
        }
    }

    /// Fit and fold a rank-`rank` Compact WY Householder outlier-alignment preconditioner
    /// (`W' = W Q`, `X' = X Q`) into every block's fused `qkv_proj`.
    pub fn apply_wy_preconditioning(&mut self, rank: usize) {
        let d = self.config.hidden_size;
        self.config.wy_precond_rank = rank;
        let mut tmp = vec![0.0_f32; 3 * d * d];
        for blk in &mut self.blocks {
            if let Some(old_wy) = blk.attn_wy.take() {
                if old_wy.k > 0 {
                    old_wy.apply(&blk.qkv_proj.weight, 3 * d, &mut tmp);
                    blk.qkv_proj.weight.copy_from_slice(&tmp);
                }
            }
            if rank == 0 {
                continue;
            }
            let wy = CompactWy::fit_outlier_alignment(&blk.qkv_proj.weight, 3 * d, d, rank);
            if wy.k > 0 {
                wy.apply_right(&blk.qkv_proj.weight, 3 * d, &mut tmp);
                blk.qkv_proj.weight.copy_from_slice(&tmp);
                blk.attn_wy = Some(wy);
            }
        }
    }

    /// Total scalar trainable parameter count.
    pub fn param_count(&self) -> usize {
        let block_sum: usize = self.blocks.iter().map(FlowBlock::param_count).sum();
        self.patch_in.param_count()
            + self.text_in.param_count()
            + self.text_in_norm.param_count()
            + self.null_text_embed.len()
            + self.pooled_in.param_count()
            + self.null_pooled_embed.len()
            + self.t_mlp1.param_count()
            + self.t_mlp2.param_count()
            + self.shared_adaln.param_count()
            + block_sum
            + self.final_adaln.param_count()
            + self.patch_out.param_count()
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_inputs(
        &self,
        x_patches: &[f32],
        timesteps: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        batch: usize,
        l_text: usize,
    ) -> Result<()> {
        self.config.validate()?;
        if batch == 0 {
            return Err(ImageGenError::Config("batch size must be > 0".into()));
        }
        if l_text == 0 {
            return Err(ImageGenError::Config("l_text must be > 0".into()));
        }
        let n_vid = self.config.num_video_tokens();
        let pd = self.config.patch_dim();
        let td = self.config.text_dim;
        let check = |got: usize, exp: usize, name: &str| -> Result<()> {
            if got != exp {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("{name}: {exp}"),
                    got: format!("{got}"),
                });
            }
            Ok(())
        };
        check(x_patches.len(), batch * n_vid * pd, "x_patches")?;
        check(timesteps.len(), batch, "timesteps")?;
        check(text_cond.len(), batch * l_text * td, "text_cond")?;
        check(pooled_cond.len(), batch * td, "pooled_cond")?;
        check(drop_mask.len(), batch, "drop_mask")?;
        Ok(())
    }

    /// Batched inference forward pass returning predicted tubelet velocities `[batch * N_vid, patch_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x_patches: &[f32],
        timesteps: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        batch: usize,
        l_text: usize,
    ) -> Result<Vec<f32>> {
        let cache = self.forward_train(
            x_patches,
            timesteps,
            text_cond,
            pooled_cond,
            drop_mask,
            batch,
            l_text,
        )?;
        Ok(cache.v_pred)
    }

    /// Cached batched forward pass saving all intermediate activations required for exact
    /// analytical reverse-mode backpropagation ([`Self::backward`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train(
        &self,
        x_patches: &[f32],
        timesteps: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        batch: usize,
        l_text: usize,
    ) -> Result<Video3dForwardCache> {
        self.validate_inputs(
            x_patches,
            timesteps,
            text_cond,
            pooled_cond,
            drop_mask,
            batch,
            l_text,
        )?;

        let cfg = &self.config;
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let m = cfg.mlp_intermediate;
        let pd = cfg.patch_dim();
        let n_vid = cfg.num_video_tokens();
        let s = l_text + n_vid;
        let bs = batch * s;
        let bh_total = batch * h;

        // 1. PixArt-α AdaLN-Single conditioning vector c = t_mlp(t) + pooled_text (or null).
        let t_freq = sinusoidal_timesteps(timesteps, cfg.time_embed_dim);
        let mut t_h1_pre = vec![0.0_f32; batch * d];
        self.t_mlp1.forward(&t_freq, batch, &mut t_h1_pre);
        let t_h1: Vec<f32> = t_h1_pre.iter().map(|&v| silu(v)).collect();
        let mut t_emb = vec![0.0_f32; batch * d];
        self.t_mlp2.forward(&t_h1, batch, &mut t_emb);

        let mut pooled_proj = vec![0.0_f32; batch * d];
        self.pooled_in.forward(pooled_cond, batch, &mut pooled_proj);

        let mut c = vec![0.0_f32; batch * d];
        for b in 0..batch {
            let te = &t_emb[b * d..(b + 1) * d];
            let pe = if drop_mask[b] {
                &self.null_pooled_embed[..]
            } else {
                &pooled_proj[b * d..(b + 1) * d]
            };
            let dst = &mut c[b * d..(b + 1) * d];
            for j in 0..d {
                dst[j] = te[j] + pe[j];
            }
        }
        let c_silu: Vec<f32> = c.iter().map(|&v| silu(v)).collect();

        let mut mod_shared = vec![0.0_f32; batch * 6 * d];
        self.shared_adaln.forward(&c_silu, batch, &mut mod_shared);

        let mut final_mod = vec![0.0_f32; batch * 2 * d];
        self.final_adaln.forward(&c_silu, batch, &mut final_mod);

        // 2. Joint token sequence x [B, S, d] = [text(l_text), video(n_vid)].
        let mut text_pre_norm = vec![0.0_f32; batch * l_text * d];
        self.text_in
            .forward(text_cond, batch * l_text, &mut text_pre_norm);
        let (text_normed, text_norm_invs) =
            rms_norm_gamma_forward(&text_pre_norm, &self.text_in_norm, batch * l_text);

        let mut vid_emb = vec![0.0_f32; batch * n_vid * d];
        self.patch_in.forward(x_patches, batch * n_vid, &mut vid_emb);

        let mut x = vec![0.0_f32; bs * d];
        for b in 0..batch {
            let x_b = &mut x[b * s * d..(b + 1) * s * d];
            if drop_mask[b] {
                for t in 0..l_text {
                    x_b[t * d..(t + 1) * d].copy_from_slice(&self.null_text_embed);
                }
            } else {
                let src = &text_normed[b * l_text * d..(b + 1) * l_text * d];
                x_b[0..l_text * d].copy_from_slice(src);
            }
            let vid_src = &vid_emb[b * n_vid * d..(b + 1) * n_vid * d];
            x_b[l_text * d..s * d].copy_from_slice(vid_src);
        }

        // 3. Exact 3D axial RoPE table.
        let (rope_cos, rope_sin) = compute_rope_3d_tables(cfg, l_text);

        // 4. Bidirectional 3D spatiotemporal DiT/Flux blocks.
        let mut block_caches = Vec::with_capacity(cfg.num_layers);
        let mut mod_l = vec![0.0_f32; batch * 6 * d];
        let mut qkv = vec![0.0_f32; bs * 3 * d];

        for blk in &self.blocks {
            for b in 0..batch {
                let ms = &mod_shared[b * 6 * d..(b + 1) * 6 * d];
                let dst = &mut mod_l[b * 6 * d..(b + 1) * 6 * d];
                for k in 0..6 * d {
                    dst[k] = ms[k] + blk.adaln_bias[k];
                }
            }

            // Attention sub-block.
            let x_in = x;
            let (u1, inv1) = rms_norm_unit_forward(&x_in, bs, d, VIDEO3D_RMS_NORM_EPS);
            let mut h1 = modulate_batch(&u1, &mod_l, batch, s, d, 0, d);
            if let Some(ref wy) = blk.attn_wy {
                let mut h1_rot = vec![0.0_f32; bs * d];
                wy.apply_inverse(&h1, bs, &mut h1_rot);
                h1 = h1_rot;
            }

            blk.qkv_proj.forward(&h1, bs, &mut qkv);

            let mut q_pre_norm = vec![0.0_f32; bh_total * s * dh];
            let mut k_pre_norm = vec![0.0_f32; bh_total * s * dh];
            let mut v_h = vec![0.0_f32; bh_total * s * dh];
            split_qkv_to_head_major(
                &qkv,
                &mut q_pre_norm,
                &mut k_pre_norm,
                &mut v_h,
                batch,
                s,
                h,
                dh,
            );

            // Per-head QK-Norm + 3D axial RoPE.
            let (mut q_rot, q_norm_invs) =
                rms_norm_gamma_forward(&q_pre_norm, &blk.q_norm, bh_total * s);
            let (mut k_rot, k_norm_invs) =
                rms_norm_gamma_forward(&k_pre_norm, &blk.k_norm, bh_total * s);
            apply_rope_head_major_inplace(&mut q_rot, &rope_cos, &rope_sin, bh_total, s, dh);
            apply_rope_head_major_inplace(&mut k_rot, &rope_cos, &rope_sin, bh_total, s, dh);

            // Joint text+video bidirectional SDPA (dense or tropical-pruned).
            let (attn_w, tropical_attn, attn_h) =
                if cfg.tropical_attn_topk > 0 && s > cfg.tropical_attn_topk {
                    let trop = tropical_bidirectional_attention_forward(
                        &q_rot,
                        &k_rot,
                        &v_h,
                        bh_total,
                        s,
                        dh,
                        cfg.tropical_attn_topk,
                        l_text,
                    );
                    let ah = trop.attn_h.clone();
                    (Vec::new(), Some(trop), ah)
                } else {
                    let (aw, ah) = bidirectional_sdpa_forward(&q_rot, &k_rot, &v_h, bh_total, s, dh);
                    (aw, None, ah)
                };

            let mut attn_pre_o = vec![0.0_f32; bs * d];
            merge_head_major(&attn_h, &mut attn_pre_o, batch, s, h, dh);

            let mut o_raw = vec![0.0_f32; bs * d];
            if let Some(ref ldr) = blk.o_proj_ldr {
                ldr.forward_batch(&attn_pre_o, bs, &mut o_raw);
            } else {
                blk.o_proj.forward(&attn_pre_o, bs, &mut o_raw);
            }

            let (cayley_in, o_out) = if let Some(ref rotor) = blk.cayley_rotor {
                let mut rotated = vec![0.0_f32; bs * d];
                rotor.forward(&o_raw, bs, &mut rotated);
                (o_raw, rotated)
            } else {
                (Vec::new(), o_raw)
            };

            let x_mid = gated_residual_add(&x_in, &o_out, &mod_l, batch, s, d, 2 * d);

            // MLP sub-block (SwiGLU, ZeroWeightEtf, Symplectic, or PortHamiltonian).
            let (u2, inv2) = rms_norm_unit_forward(&x_mid, bs, d, VIDEO3D_RMS_NORM_EPS);
            let h2 = modulate_batch(&u2, &mod_l, batch, s, d, 3 * d, 4 * d);

            let (gu, swiglu, mlp_out, ph_caches) = if let Some(ref etf) = blk.etf_mlp {
                let mut out = vec![0.0_f32; bs * d];
                etf.forward_batch(&h2, bs, &mut out);
                (Vec::new(), Vec::new(), out, None)
            } else if let Some(ref symp) = blk.symplectic {
                let y_final = symp.forward_final_only(&h2, bs);
                (Vec::new(), Vec::new(), y_final, None)
            } else if let Some(ref ph) = blk.ph_mlp {
                let (y_final, caches) = ph.forward_batch(&h2, None, bs);
                (Vec::new(), Vec::new(), y_final, Some(caches))
            } else {
                let mut gu = vec![0.0_f32; bs * 2 * m];
                blk.mlp_gu.forward(&h2, bs, &mut gu);
                let swiglu = swiglu_forward(&gu, bs, m);
                let mut mlp_out = vec![0.0_f32; bs * d];
                blk.mlp_down.forward(&swiglu, bs, &mut mlp_out);
                (gu, swiglu, mlp_out, None)
            };

            x = gated_residual_add(&x_mid, &mlp_out, &mod_l, batch, s, d, 5 * d);

            block_caches.push(Video3dBlockCache {
                u1,
                inv1,
                h1,
                q_pre_norm,
                q_norm_invs,
                k_pre_norm,
                k_norm_invs,
                q_rot,
                k_rot,
                v_h,
                attn_w,
                tropical_attn,
                attn_pre_o,
                cayley_in,
                o_out,
                u2,
                inv2,
                h2,
                gu,
                swiglu,
                mlp_out,
                ph_caches,
            });
        }

        // 5. Final AdaLN + velocity head on video tubelet tokens only.
        let mut x_final_vid = vec![0.0_f32; batch * n_vid * d];
        for b in 0..batch {
            let src = &x[(b * s + l_text) * d..(b + 1) * s * d];
            let dst = &mut x_final_vid[b * n_vid * d..(b + 1) * n_vid * d];
            dst.copy_from_slice(src);
        }
        let (u_final, inv_final) =
            rms_norm_unit_forward(&x_final_vid, batch * n_vid, d, VIDEO3D_RMS_NORM_EPS);
        let h_final = modulate_batch_2d(&u_final, &final_mod, batch, n_vid, d);

        let mut v_pred = vec![0.0_f32; batch * n_vid * pd];
        self.patch_out.forward(&h_final, batch * n_vid, &mut v_pred);

        Ok(Video3dForwardCache {
            batch,
            l_text,
            seq_len: s,
            rope_cos,
            rope_sin,
            t_freq,
            t_h1_pre,
            t_h1,
            c,
            c_silu,
            mod_shared,
            text_pre_norm,
            text_norm_invs,
            blocks: block_caches,
            u_final,
            inv_final,
            h_final,
            final_mod,
            v_pred,
        })
    }

    /// Exact analytical reverse-mode backpropagation given upstream gradient
    /// `grad_v_pred = ∂L / ∂v_pred` (`[batch * N_vid, patch_dim]`), returning freshly
    /// allocated [`Video3dGrads`].
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        cache: &Video3dForwardCache,
        x_patches: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        grad_v_pred: &[f32],
    ) -> Result<Video3dGrads> {
        let mut grad = Video3dGrads::zeros_for(self);
        self.backward_into(
            cache,
            x_patches,
            text_cond,
            pooled_cond,
            drop_mask,
            grad_v_pred,
            &mut grad,
        )?;
        Ok(grad)
    }

    /// Convenience MSE loss + exact analytical [`Video3dGrads`] backward pass.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_mse(
        &self,
        cache: &Video3dForwardCache,
        x_patches: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        v_target: &[f32],
    ) -> Result<(f32, Video3dGrads)> {
        if v_target.len() != cache.v_pred.len() {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("v_target: {}", cache.v_pred.len()),
                got: format!("{}", v_target.len()),
            });
        }
        let n_elem = cache.v_pred.len();
        let scale = 2.0_f32 / (n_elem as f32);
        let mut sq_sum = 0.0_f64;
        let mut grad_v_pred = vec![0.0_f32; n_elem];
        for i in 0..n_elem {
            let diff = cache.v_pred[i] - v_target[i];
            sq_sum += (diff as f64) * (diff as f64);
            grad_v_pred[i] = diff * scale;
        }
        let loss = (sq_sum / (n_elem as f64)) as f32;
        let grad = self.backward(
            cache,
            x_patches,
            text_cond,
            pooled_cond,
            drop_mask,
            &grad_v_pred,
        )?;
        Ok((loss, grad))
    }

    /// Exact analytical reverse-mode backpropagation accumulating into `grad` in place.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_into(
        &self,
        cache: &Video3dForwardCache,
        x_patches: &[f32],
        text_cond: &[f32],
        pooled_cond: &[f32],
        drop_mask: &[bool],
        grad_v_pred: &[f32],
        grad: &mut Video3dGrads,
    ) -> Result<()> {
        let cfg = &self.config;
        let batch = cache.batch;
        let l_text = cache.l_text;
        let s = cache.seq_len;
        let bs = batch * s;
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let m = cfg.mlp_intermediate;
        let n_vid = cfg.num_video_tokens();
        let pd = cfg.patch_dim();
        let bh_total = batch * h;

        if grad_v_pred.len() != cache.v_pred.len() {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("grad_v_pred: {}", cache.v_pred.len()),
                got: format!("{}", grad_v_pred.len()),
            });
        }
        if x_patches.len() != batch * n_vid * pd {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("x_patches: {}", batch * n_vid * pd),
                got: format!("{}", x_patches.len()),
            });
        }
        if text_cond.len() != batch * l_text * cfg.text_dim
            || pooled_cond.len() != batch * cfg.text_dim
            || drop_mask.len() != batch
        {
            return Err(ImageGenError::Config(
                "conditioning/drop_mask lengths do not match forward cache".into(),
            ));
        }

        // 1. Final velocity head + final AdaLN backward.
        let mut grad_h_final = vec![0.0_f32; batch * n_vid * d];
        linear_backward(
            &self.patch_out,
            &cache.h_final,
            grad_v_pred,
            batch * n_vid,
            &mut grad.patch_out,
            Some(&mut grad_h_final),
        );

        let mut grad_final_mod = vec![0.0_f32; batch * 2 * d];
        let mut grad_u_final = vec![0.0_f32; batch * n_vid * d];
        for b in 0..batch {
            let scale_f = &cache.final_mod[b * 2 * d + d..(b + 1) * 2 * d];
            let (g_shift, g_scale) = grad_final_mod[b * 2 * d..(b + 1) * 2 * d].split_at_mut(d);
            for i in 0..n_vid {
                let row = b * n_vid + i;
                let gh = &grad_h_final[row * d..(row + 1) * d];
                let uf = &cache.u_final[row * d..(row + 1) * d];
                let gu = &mut grad_u_final[row * d..(row + 1) * d];
                for j in 0..d {
                    g_shift[j] += gh[j];
                    g_scale[j] += gh[j] * uf[j];
                    gu[j] = gh[j] * (1.0 + scale_f[j]);
                }
            }
        }
        let grad_x_final_vid =
            rms_norm_unit_backward(&cache.u_final, &cache.inv_final, &grad_u_final, batch * n_vid, d);

        // Scatter video-token gradients into full sequence grad_x [B*S, d].
        let mut grad_x = vec![0.0_f32; bs * d];
        for b in 0..batch {
            let dst = &mut grad_x[(b * s + l_text) * d..(b + 1) * s * d];
            let src = &grad_x_final_vid[b * n_vid * d..(b + 1) * n_vid * d];
            dst.copy_from_slice(src);
        }

        // 2. Reverse pass through all transformer blocks.
        let mut grad_mod_shared = vec![0.0_f32; batch * 6 * d];
        let mut mod_l = vec![0.0_f32; batch * 6 * d];
        let mut grad_mod_l = vec![0.0_f32; batch * 6 * d];

        let mut grad_mlp_out = vec![0.0_f32; bs * d];
        let is_swiglu = matches!(cfg.mlp_type, ExoticMlpType::SwiGlu);
        let mut grad_swiglu = if is_swiglu {
            vec![0.0_f32; bs * m]
        } else {
            Vec::new()
        };
        let mut grad_gu = if is_swiglu {
            vec![0.0_f32; bs * 2 * m]
        } else {
            Vec::new()
        };
        let mut grad_h2 = vec![0.0_f32; bs * d];
        let mut grad_u2 = vec![0.0_f32; bs * d];
        let mut grad_o_out = vec![0.0_f32; bs * d];
        let mut grad_attn_pre_o = vec![0.0_f32; bs * d];
        let mut grad_attn_h = vec![0.0_f32; bh_total * s * dh];
        let mut grad_qkv = vec![0.0_f32; bs * 3 * d];
        let mut grad_h1 = vec![0.0_f32; bs * d];
        let mut grad_u1 = vec![0.0_f32; bs * d];

        for l in (0..cfg.num_layers).rev() {
            let blk = &self.blocks[l];
            let bc = &cache.blocks[l];
            let bg = &mut grad.blocks[l];

            for b in 0..batch {
                let ms = &cache.mod_shared[b * 6 * d..(b + 1) * 6 * d];
                let dst = &mut mod_l[b * 6 * d..(b + 1) * 6 * d];
                for k in 0..6 * d {
                    dst[k] = ms[k] + blk.adaln_bias[k];
                }
            }
            grad_mod_l.fill(0.0);

            // ---- MLP sub-block backward ----
            for b in 0..batch {
                let gate_mlp = &mod_l[b * 6 * d + 5 * d..(b + 1) * 6 * d];
                let g_gate_mlp = &mut grad_mod_l[b * 6 * d + 5 * d..(b + 1) * 6 * d];
                for t in 0..s {
                    let row = b * s + t;
                    let gx = &grad_x[row * d..(row + 1) * d];
                    let mo = &bc.mlp_out[row * d..(row + 1) * d];
                    let gmo = &mut grad_mlp_out[row * d..(row + 1) * d];
                    for j in 0..d {
                        gmo[j] = gx[j] * gate_mlp[j];
                        g_gate_mlp[j] += gx[j] * mo[j];
                    }
                }
            }

            if let Some(ref etf) = blk.etf_mlp {
                let etf_g = bg.etf_mlp.as_mut().expect("FlowBlockGrad missing etf_mlp");
                etf.backward_batch(&bc.h2, &grad_mlp_out, bs, &mut grad_h2, etf_g);
            } else if let Some(ref symp) = blk.symplectic {
                let (dx, s_grads) = symp.backward_o1_memory(&bc.mlp_out, &grad_mlp_out, bs);
                grad_h2.copy_from_slice(&dx);
                let dst_symp = bg
                    .symplectic
                    .as_mut()
                    .expect("FlowBlockGrad missing symplectic");
                for (dst, src) in dst_symp.iter_mut().zip(s_grads.iter()) {
                    for (a, &b) in dst.dw_v.iter_mut().zip(src.dw_v.iter()) {
                        *a += b;
                    }
                    for (a, &b) in dst.db_v.iter_mut().zip(src.db_v.iter()) {
                        *a += b;
                    }
                    for (a, &b) in dst.dw_t.iter_mut().zip(src.dw_t.iter()) {
                        *a += b;
                    }
                    for (a, &b) in dst.db_t.iter_mut().zip(src.db_t.iter()) {
                        *a += b;
                    }
                }
            } else if let Some(ref ph) = blk.ph_mlp {
                let ph_c = bc
                    .ph_caches
                    .as_ref()
                    .expect("Video3dBlockCache missing ph_caches");
                let (dx, _du, ph_grads) = ph.backward_batch(ph_c, &grad_mlp_out);
                grad_h2.copy_from_slice(&dx);
                let dst_ph = bg.ph_mlp.as_mut().expect("FlowBlockGrad missing ph_mlp");
                for (dst, src) in dst_ph.iter_mut().zip(ph_grads.iter()) {
                    dst.add_assign(src);
                }
            } else {
                linear_backward(
                    &blk.mlp_down,
                    &bc.swiglu,
                    &grad_mlp_out,
                    bs,
                    &mut bg.mlp_down,
                    Some(&mut grad_swiglu),
                );
                swiglu_backward(&bc.gu, &grad_swiglu, &mut grad_gu, bs, m);
                linear_backward(
                    &blk.mlp_gu,
                    &bc.h2,
                    &grad_gu,
                    bs,
                    &mut bg.mlp_gu,
                    Some(&mut grad_h2),
                );
            }

            // AdaLN2 modulate backward.
            for b in 0..batch {
                let scale_mlp = &mod_l[b * 6 * d + 4 * d..b * 6 * d + 5 * d];
                let (g_shift_mlp, g_scale_mlp) =
                    grad_mod_l[b * 6 * d + 3 * d..b * 6 * d + 5 * d].split_at_mut(d);
                for t in 0..s {
                    let row = b * s + t;
                    let gh = &grad_h2[row * d..(row + 1) * d];
                    let u2 = &bc.u2[row * d..(row + 1) * d];
                    let gu = &mut grad_u2[row * d..(row + 1) * d];
                    for j in 0..d {
                        g_shift_mlp[j] += gh[j];
                        g_scale_mlp[j] += gh[j] * u2[j];
                        gu[j] = gh[j] * (1.0 + scale_mlp[j]);
                    }
                }
            }
            let grad_x_mid_branch = rms_norm_unit_backward(&bc.u2, &bc.inv2, &grad_u2, bs, d);
            for (gx, &gb) in grad_x.iter_mut().zip(grad_x_mid_branch.iter()) {
                *gx += gb;
            }

            // ---- Attention sub-block backward ----
            for b in 0..batch {
                let gate_msa = &mod_l[b * 6 * d + 2 * d..b * 6 * d + 3 * d];
                let g_gate_msa = &mut grad_mod_l[b * 6 * d + 2 * d..b * 6 * d + 3 * d];
                for t in 0..s {
                    let row = b * s + t;
                    let gx = &grad_x[row * d..(row + 1) * d];
                    let oo = &bc.o_out[row * d..(row + 1) * d];
                    let goo = &mut grad_o_out[row * d..(row + 1) * d];
                    for j in 0..d {
                        goo[j] = gx[j] * gate_msa[j];
                        g_gate_msa[j] += gx[j] * oo[j];
                    }
                }
            }

            let grad_o_pre_rotor = if let Some(ref rotor) = blk.cayley_rotor {
                let (dx, du, dv) = rotor.backward(&bc.cayley_in, &grad_o_out, bs);
                let dst_du = bg
                    .cayley_du
                    .as_mut()
                    .expect("FlowBlockGrad missing cayley_du");
                let dst_dv = bg
                    .cayley_dv
                    .as_mut()
                    .expect("FlowBlockGrad missing cayley_dv");
                for (a, &b) in dst_du.iter_mut().zip(du.iter()) {
                    *a += b;
                }
                for (a, &b) in dst_dv.iter_mut().zip(dv.iter()) {
                    *a += b;
                }
                Some(dx)
            } else {
                None
            };
            let grad_o_in: &[f32] = grad_o_pre_rotor.as_deref().unwrap_or(&grad_o_out);

            if let Some(ref ldr) = blk.o_proj_ldr {
                let dg = bg
                    .o_proj_ldr_dg
                    .as_mut()
                    .expect("FlowBlockGrad missing o_proj_ldr_dg");
                let dh_ldr = bg
                    .o_proj_ldr_dh
                    .as_mut()
                    .expect("FlowBlockGrad missing o_proj_ldr_dh");
                ldr.backward_batch(&bc.attn_pre_o, grad_o_in, bs, &mut grad_attn_pre_o, dg, dh_ldr);
            } else {
                linear_backward(
                    &blk.o_proj,
                    &bc.attn_pre_o,
                    grad_o_in,
                    bs,
                    &mut bg.o_proj,
                    Some(&mut grad_attn_pre_o),
                );
            }

            split_single_to_head_major(&grad_attn_pre_o, &mut grad_attn_h, batch, s, h, dh);

            let (mut grad_q, mut grad_k, grad_v) = if let Some(ref trop_cache) = bc.tropical_attn {
                tropical_bidirectional_attention_backward(
                    &bc.q_rot,
                    &bc.k_rot,
                    &bc.v_h,
                    trop_cache,
                    &grad_attn_h,
                    bh_total,
                    s,
                    dh,
                )
            } else {
                bidirectional_sdpa_backward(
                    &bc.q_rot,
                    &bc.k_rot,
                    &bc.v_h,
                    &bc.attn_w,
                    &grad_attn_h,
                    bh_total,
                    s,
                    dh,
                )
            };

            apply_rope_head_major_backward_inplace(
                &mut grad_q,
                &cache.rope_cos,
                &cache.rope_sin,
                bh_total,
                s,
                dh,
            );
            apply_rope_head_major_backward_inplace(
                &mut grad_k,
                &cache.rope_cos,
                &cache.rope_sin,
                bh_total,
                s,
                dh,
            );

            let grad_q_pre = rms_norm_gamma_backward(
                &bc.q_pre_norm,
                &bc.q_norm_invs,
                &blk.q_norm.gamma,
                &grad_q,
                bh_total * s,
                &mut bg.q_norm_gamma,
            );
            let grad_k_pre = rms_norm_gamma_backward(
                &bc.k_pre_norm,
                &bc.k_norm_invs,
                &blk.k_norm.gamma,
                &grad_k,
                bh_total * s,
                &mut bg.k_norm_gamma,
            );

            merge_qkv_from_head_major(&grad_q_pre, &grad_k_pre, &grad_v, &mut grad_qkv, batch, s, h, dh);

            linear_backward(
                &blk.qkv_proj,
                &bc.h1,
                &grad_qkv,
                bs,
                &mut bg.qkv_proj,
                Some(&mut grad_h1),
            );

            if let Some(ref wy) = blk.attn_wy {
                let mut unrot = vec![0.0_f32; bs * d];
                wy.apply(&grad_h1, bs, &mut unrot);
                grad_h1.copy_from_slice(&unrot);
            }

            // AdaLN1 modulate backward.
            for b in 0..batch {
                let scale_msa = &mod_l[b * 6 * d + d..b * 6 * d + 2 * d];
                let (g_shift_msa, g_scale_msa) =
                    grad_mod_l[b * 6 * d..b * 6 * d + 2 * d].split_at_mut(d);
                for t in 0..s {
                    let row = b * s + t;
                    let gh = &grad_h1[row * d..(row + 1) * d];
                    let u1 = &bc.u1[row * d..(row + 1) * d];
                    let gu = &mut grad_u1[row * d..(row + 1) * d];
                    for j in 0..d {
                        g_shift_msa[j] += gh[j];
                        g_scale_msa[j] += gh[j] * u1[j];
                        gu[j] = gh[j] * (1.0 + scale_msa[j]);
                    }
                }
            }
            let grad_x_in_branch = rms_norm_unit_backward(&bc.u1, &bc.inv1, &grad_u1, bs, d);
            for (gx, &gb) in grad_x.iter_mut().zip(grad_x_in_branch.iter()) {
                *gx += gb;
            }

            for b in 0..batch {
                let gml = &grad_mod_l[b * 6 * d..(b + 1) * 6 * d];
                let gms = &mut grad_mod_shared[b * 6 * d..(b + 1) * 6 * d];
                for k in 0..6 * d {
                    bg.adaln_bias[k] += gml[k];
                    gms[k] += gml[k];
                }
            }
        }

        // 3. Input embedding projections backward.
        let mut grad_vid_emb = vec![0.0_f32; batch * n_vid * d];
        for b in 0..batch {
            let src = &grad_x[(b * s + l_text) * d..(b + 1) * s * d];
            grad_vid_emb[b * n_vid * d..(b + 1) * n_vid * d].copy_from_slice(src);
        }
        linear_backward(
            &self.patch_in,
            x_patches,
            &grad_vid_emb,
            batch * n_vid,
            &mut grad.patch_in,
            None,
        );

        let mut grad_text_normed = vec![0.0_f32; batch * l_text * d];
        for b in 0..batch {
            let src_b = &grad_x[b * s * d..(b * s + l_text) * d];
            if drop_mask[b] {
                for t in 0..l_text {
                    let row = &src_b[t * d..(t + 1) * d];
                    for j in 0..d {
                        grad.null_text_embed[j] += row[j];
                    }
                }
            } else {
                grad_text_normed[b * l_text * d..(b + 1) * l_text * d].copy_from_slice(src_b);
            }
        }
        let grad_text_pre = rms_norm_gamma_backward(
            &cache.text_pre_norm,
            &cache.text_norm_invs,
            &self.text_in_norm.gamma,
            &grad_text_normed,
            batch * l_text,
            &mut grad.text_in_norm_gamma,
        );
        linear_backward(
            &self.text_in,
            text_cond,
            &grad_text_pre,
            batch * l_text,
            &mut grad.text_in,
            None,
        );

        // 4. Conditioning branch backward.
        let mut grad_c_silu = vec![0.0_f32; batch * d];
        linear_backward(
            &self.shared_adaln,
            &cache.c_silu,
            &grad_mod_shared,
            batch,
            &mut grad.shared_adaln,
            Some(&mut grad_c_silu),
        );
        let mut grad_c_silu_final = vec![0.0_f32; batch * d];
        linear_backward(
            &self.final_adaln,
            &cache.c_silu,
            &grad_final_mod,
            batch,
            &mut grad.final_adaln,
            Some(&mut grad_c_silu_final),
        );
        for (g1, &g2) in grad_c_silu.iter_mut().zip(grad_c_silu_final.iter()) {
            *g1 += g2;
        }

        let grad_c: Vec<f32> = grad_c_silu
            .iter()
            .zip(cache.c.iter())
            .map(|(&gc, &cv)| gc * dsilu(cv))
            .collect();

        let mut grad_pooled_proj = vec![0.0_f32; batch * d];
        for b in 0..batch {
            let gc = &grad_c[b * d..(b + 1) * d];
            if drop_mask[b] {
                for j in 0..d {
                    grad.null_pooled_embed[j] += gc[j];
                }
            } else {
                grad_pooled_proj[b * d..(b + 1) * d].copy_from_slice(gc);
            }
        }
        linear_backward(
            &self.pooled_in,
            pooled_cond,
            &grad_pooled_proj,
            batch,
            &mut grad.pooled_in,
            None,
        );

        let mut grad_t_h1 = vec![0.0_f32; batch * d];
        linear_backward(
            &self.t_mlp2,
            &cache.t_h1,
            &grad_c,
            batch,
            &mut grad.t_mlp2,
            Some(&mut grad_t_h1),
        );
        let grad_t_h1_pre: Vec<f32> = grad_t_h1
            .iter()
            .zip(cache.t_h1_pre.iter())
            .map(|(&g, &x)| g * dsilu(x))
            .collect();
        linear_backward(
            &self.t_mlp1,
            &cache.t_freq,
            &grad_t_h1_pre,
            batch,
            &mut grad.t_mlp1,
            None,
        );

        Ok(())
    }
}

/// Decoupled AdamW optimizer for [`FlowVideoTransformer3d`].
///
/// Applies decoupled weight decay strictly to 2D linear weights (and LDR/Symplectic/
/// Port-Hamiltonian matrix factors), never to biases, RMSNorm gammas, `adaln_bias`,
/// Cayley rotors, ETF scale parameters, or learned null embeddings.
pub struct Video3dAdamW {
    pub config: FlowAdamWConfig,
    pub m: Video3dGrads,
    pub v: Video3dGrads,
    pub step: u64,
}

impl Video3dAdamW {
    /// Allocate AdamW moment state matching `model`.
    pub fn new(model: &FlowVideoTransformer3d, config: FlowAdamWConfig) -> Self {
        Self {
            config,
            m: Video3dGrads::zeros_for(model),
            v: Video3dGrads::zeros_for(model),
            step: 0,
        }
    }

    /// Perform one bias-corrected decoupled AdamW update on `model`.
    pub fn step(&mut self, model: &mut FlowVideoTransformer3d, grad: &Video3dGrads) {
        self.step += 1;
        let mut cfg = self.config.clone();
        let s_i32 = self.step.min(i32::MAX as u64) as i32;
        let bc1 = 1.0_f32 - cfg.beta1.powi(s_i32);
        let bc2 = 1.0_f32 - cfg.beta2.powi(s_i32);
        let lr_t = cfg.lr * bc2.sqrt() / bc1;
        cfg.eps *= bc2.sqrt();

        update_linear(&mut model.patch_in, &grad.patch_in, &mut self.m.patch_in, &mut self.v.patch_in, &cfg, lr_t);
        update_linear(&mut model.text_in, &grad.text_in, &mut self.m.text_in, &mut self.v.text_in, &cfg, lr_t);
        update_buf(&mut model.text_in_norm.gamma, &grad.text_in_norm_gamma, &mut self.m.text_in_norm_gamma, &mut self.v.text_in_norm_gamma, &cfg, lr_t, false);
        update_buf(&mut model.null_text_embed, &grad.null_text_embed, &mut self.m.null_text_embed, &mut self.v.null_text_embed, &cfg, lr_t, false);
        update_linear(&mut model.pooled_in, &grad.pooled_in, &mut self.m.pooled_in, &mut self.v.pooled_in, &cfg, lr_t);
        update_buf(&mut model.null_pooled_embed, &grad.null_pooled_embed, &mut self.m.null_pooled_embed, &mut self.v.null_pooled_embed, &cfg, lr_t, false);
        update_linear(&mut model.t_mlp1, &grad.t_mlp1, &mut self.m.t_mlp1, &mut self.v.t_mlp1, &cfg, lr_t);
        update_linear(&mut model.t_mlp2, &grad.t_mlp2, &mut self.m.t_mlp2, &mut self.v.t_mlp2, &cfg, lr_t);
        update_linear(&mut model.shared_adaln, &grad.shared_adaln, &mut self.m.shared_adaln, &mut self.v.shared_adaln, &cfg, lr_t);

        for i in 0..model.blocks.len() {
            let b = &mut model.blocks[i];
            let bg = &grad.blocks[i];
            let mb = &mut self.m.blocks[i];
            let vb = &mut self.v.blocks[i];
            update_buf(&mut b.adaln_bias, &bg.adaln_bias, &mut mb.adaln_bias, &mut vb.adaln_bias, &cfg, lr_t, false);
            update_linear(&mut b.qkv_proj, &bg.qkv_proj, &mut mb.qkv_proj, &mut vb.qkv_proj, &cfg, lr_t);
            update_buf(&mut b.q_norm.gamma, &bg.q_norm_gamma, &mut mb.q_norm_gamma, &mut vb.q_norm_gamma, &cfg, lr_t, false);
            update_buf(&mut b.k_norm.gamma, &bg.k_norm_gamma, &mut mb.k_norm_gamma, &mut vb.k_norm_gamma, &cfg, lr_t, false);

            if let Some(ref mut ldr) = b.o_proj_ldr {
                update_buf(
                    ldr.g_mut(),
                    bg.o_proj_ldr_dg.as_ref().expect("missing o_proj_ldr_dg"),
                    mb.o_proj_ldr_dg.as_mut().expect("missing m.o_proj_ldr_dg"),
                    vb.o_proj_ldr_dg.as_mut().expect("missing v.o_proj_ldr_dg"),
                    &cfg,
                    lr_t,
                    true,
                );
                update_buf(
                    ldr.h_mut(),
                    bg.o_proj_ldr_dh.as_ref().expect("missing o_proj_ldr_dh"),
                    mb.o_proj_ldr_dh.as_mut().expect("missing m.o_proj_ldr_dh"),
                    vb.o_proj_ldr_dh.as_mut().expect("missing v.o_proj_ldr_dh"),
                    &cfg,
                    lr_t,
                    true,
                );
            } else {
                update_linear(&mut b.o_proj, &bg.o_proj, &mut mb.o_proj, &mut vb.o_proj, &cfg, lr_t);
            }

            if let Some(ref mut rotor) = b.cayley_rotor {
                update_buf(
                    &mut rotor.u,
                    bg.cayley_du.as_ref().expect("missing cayley_du"),
                    mb.cayley_du.as_mut().expect("missing m.cayley_du"),
                    vb.cayley_du.as_mut().expect("missing v.cayley_du"),
                    &cfg,
                    lr_t,
                    false,
                );
                update_buf(
                    &mut rotor.v,
                    bg.cayley_dv.as_ref().expect("missing cayley_dv"),
                    mb.cayley_dv.as_mut().expect("missing m.cayley_dv"),
                    vb.cayley_dv.as_mut().expect("missing v.cayley_dv"),
                    &cfg,
                    lr_t,
                    false,
                );
            }

            if let Some(ref mut etf) = b.etf_mlp {
                let eg = bg.etf_mlp.as_ref().expect("missing etf_mlp grad");
                let em = mb.etf_mlp.as_mut().expect("missing m.etf_mlp");
                let ev = vb.etf_mlp.as_mut().expect("missing v.etf_mlp");
                update_buf(etf.gate_scale_mut(), &eg.d_gate_scale, &mut em.d_gate_scale, &mut ev.d_gate_scale, &cfg, lr_t, false);
                update_buf(etf.gate_bias_mut(), &eg.d_gate_bias, &mut em.d_gate_bias, &mut ev.d_gate_bias, &cfg, lr_t, false);
                update_buf(etf.out_scale_mut(), &eg.d_out_scale, &mut em.d_out_scale, &mut ev.d_out_scale, &cfg, lr_t, false);
            } else if let Some(ref mut symp) = b.symplectic {
                let sg = bg.symplectic.as_ref().expect("missing symplectic grad");
                let sm = mb.symplectic.as_mut().expect("missing m.symplectic");
                let sv = vb.symplectic.as_mut().expect("missing v.symplectic");
                for l in 0..symp.blocks.len() {
                    update_buf(&mut symp.blocks[l].w_v, &sg[l].dw_v, &mut sm[l].dw_v, &mut sv[l].dw_v, &cfg, lr_t, true);
                    update_buf(&mut symp.blocks[l].b_v, &sg[l].db_v, &mut sm[l].db_v, &mut sv[l].db_v, &cfg, lr_t, false);
                    update_buf(&mut symp.blocks[l].w_t, &sg[l].dw_t, &mut sm[l].dw_t, &mut sv[l].dw_t, &cfg, lr_t, true);
                    update_buf(&mut symp.blocks[l].b_t, &sg[l].db_t, &mut sm[l].db_t, &mut sv[l].db_t, &cfg, lr_t, false);
                }
            } else if let Some(ref mut ph) = b.ph_mlp {
                let pg = bg.ph_mlp.as_ref().expect("missing ph_mlp grad");
                let pm = mb.ph_mlp.as_mut().expect("missing m.ph_mlp");
                let pv = vb.ph_mlp.as_mut().expect("missing v.ph_mlp");
                for l in 0..ph.blocks.len() {
                    let pb = &mut ph.blocks[l];
                    update_buf(&mut pb.u_j, &pg[l].d_u_j, &mut pm[l].d_u_j, &mut pv[l].d_u_j, &cfg, lr_t, true);
                    update_buf(&mut pb.v_j, &pg[l].d_v_j, &mut pm[l].d_v_j, &mut pv[l].d_v_j, &cfg, lr_t, true);
                    update_buf(&mut pb.l_r, &pg[l].d_l_r, &mut pm[l].d_l_r, &mut pv[l].d_l_r, &cfg, lr_t, true);
                    update_buf(&mut pb.h_raw, &pg[l].d_h_raw, &mut pm[l].d_h_raw, &mut pv[l].d_h_raw, &cfg, lr_t, false);
                    update_buf(&mut pb.alpha, &pg[l].d_alpha, &mut pm[l].d_alpha, &mut pv[l].d_alpha, &cfg, lr_t, false);
                    if !pb.b_port.is_empty() {
                        update_buf(&mut pb.b_port, &pg[l].d_b, &mut pm[l].d_b, &mut pv[l].d_b, &cfg, lr_t, true);
                    }
                }
            } else {
                update_linear(&mut b.mlp_gu, &bg.mlp_gu, &mut mb.mlp_gu, &mut vb.mlp_gu, &cfg, lr_t);
                update_linear(&mut b.mlp_down, &bg.mlp_down, &mut mb.mlp_down, &mut vb.mlp_down, &cfg, lr_t);
            }
        }

        update_linear(&mut model.final_adaln, &grad.final_adaln, &mut self.m.final_adaln, &mut self.v.final_adaln, &cfg, lr_t);
        update_linear(&mut model.patch_out, &grad.patch_out, &mut self.m.patch_out, &mut self.v.patch_out, &cfg, lr_t);
    }
}

// ============================================================================
// 4. 1-Hodge Curl-Free Spatial-Frame Regularization + Brenier 1-Step OT Coupler
//    + Start-Anchored Forward MeanFlow Training & 1/2/N-Step Sampling
// ============================================================================

/// Compute exact 1-Hodge rotational curl energy and its exact analytical gradient w.r.t.
/// patchified 3D video velocities `u_patches [batch * N_vid, patch_dim]`.
///
/// For each batch item, frame `t ∈ 0..T`, and paired latent channel `(2p, 2p+1)`,
/// constructs the staggered spatial 1-form `f = E(u_x, u_y)` on the open `H × W` grid
/// and projects onto the curl-free gradient subspace `f_cf = P_grad f` via
/// [`klearu_accel::hodge::project_curl_free`].
///
/// Because `P_grad` is an exact orthogonal projection (`(I - P_grad)^T (I - P_grad) = I - P_grad`),
/// the rotational curl energy
/// ```text
/// L_hodge(u) = (1 / (2 * N_edges)) * sum ||f - P_grad f||_2^2
/// ```
/// has the **exact** analytical gradient
/// ```text
/// ∇_u L_hodge(u) = (1 / N_edges) * E^T (f - P_grad f)
/// ```
/// with zero adjoint CG solve required.
pub fn hodge_curl_free_loss_and_grad_video3d(
    cfg: &FlowVideo3dConfig,
    u_patches: &[f32],
    batch: usize,
    max_cg_iters: usize,
    tol: f64,
) -> Result<(f32, Vec<f32>)> {
    cfg.validate()?;
    let c = cfg.latent_channels;
    let t = cfg.latent_t;
    let h = cfg.latent_h;
    let w = cfg.latent_w;
    let num_pairs = c / 2;

    if batch == 0 || num_pairs == 0 || h < 2 || w < 2 {
        return Ok((0.0_f32, vec![0.0_f32; u_patches.len()]));
    }

    let u_bcthw = unpatchify_video_3d(cfg, u_patches, batch)?;
    let vol_elems = c * t * h * w;
    let hw = w - 1;
    let vh = h - 1;
    let nh = h * hw;
    let nv = vh * w;
    let edges_per_field = nh + nv;
    let total_fields = batch * t * num_pairs;
    let total_edges = (total_fields * edges_per_field) as f64;
    let inv_total_edges = 1.0_f64 / total_edges;

    let mut grad_bcthw = vec![0.0_f32; u_bcthw.len()];
    let mut sq_sum = 0.0_f64;

    for b in 0..batch {
        let src_b = &u_bcthw[b * vol_elems..(b + 1) * vol_elems];
        let dst_b = &mut grad_bcthw[b * vol_elems..(b + 1) * vol_elems];
        for ti in 0..t {
            for p in 0..num_pairs {
                let cx = 2 * p;
                let cy = 2 * p + 1;
                let off_x = (cx * t + ti) * h * w;
                let off_y = (cy * t + ti) * h * w;

                let mut horiz = vec![0.0_f64; nh];
                for r in 0..h {
                    for col in 0..hw {
                        let a = src_b[off_x + r * w + col] as f64;
                        let b_val = src_b[off_x + r * w + col + 1] as f64;
                        horiz[r * hw + col] = 0.5_f64 * (a + b_val);
                    }
                }
                let mut vert = vec![0.0_f64; nv];
                for r in 0..vh {
                    for col in 0..w {
                        let a = src_b[off_y + r * w + col] as f64;
                        let b_val = src_b[off_y + (r + 1) * w + col] as f64;
                        vert[r * w + col] = 0.5_f64 * (a + b_val);
                    }
                }

                let f = EdgeField2d::new(h, w, horiz, vert).map_err(ImageGenError::Config)?;
                let f_cf = project_curl_free(&f, max_cg_iters.max(16), tol.max(1e-13));
                let f_rot = f.sub(&f_cf);
                sq_sum += f_rot.dot(&f_rot);

                // Exact pullback E^T ((1 / N_edges) * f_rot).
                let scale = 0.5_f64 * inv_total_edges;
                for r in 0..h {
                    for col in 0..hw {
                        let g = (f_rot.horiz[r * hw + col] * scale) as f32;
                        dst_b[off_x + r * w + col] += g;
                        dst_b[off_x + r * w + col + 1] += g;
                    }
                }
                for r in 0..vh {
                    for col in 0..w {
                        let g = (f_rot.vert[r * w + col] * scale) as f32;
                        dst_b[off_y + r * w + col] += g;
                        dst_b[off_y + (r + 1) * w + col] += g;
                    }
                }
            }
        }
    }

    let loss = (0.5_f64 * sq_sum * inv_total_edges) as f32;
    let grad_patches = patchify_video_3d(cfg, &grad_bcthw, batch)?;
    Ok((loss, grad_patches))
}

/// Optional 1-step [`IcnnPotential`] Brenier OT latent pre-coupler mapping Gaussian noise
/// in spatially-pooled (or spatiotemporally-pooled) latent space with zero curvature along
/// the McCann Wasserstein-2 geodesic.
///
/// Decomposes any clip `z ∈ [C, T, H, W]` orthogonally into its pooled projection
/// `m = P(z)` and zero-mean spatial detail `z - P^+(m)`, transports `m` via
/// `m' = (1 - α) m + α ∇ψ_θ(m)`, and reconstructs `z' = (z - P^+(m)) + P^+(m')`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Video3dBrenierCoupler {
    /// Strictly strongly convex Input-Convex Neural Network Brenier potential `ψ_θ`.
    pub potential: IcnnPotential,
    /// When `true`, pools over `(T, H, W)` (`dim == latent_channels`); when `false`,
    /// pools spatially over `(H, W)` per frame (`dim == latent_channels * latent_t`).
    pub pool_time: bool,
    /// McCann displacement interpolation weight `α ∈ [0, 1]` (`1.0` = full 1-step Brenier map).
    pub blend_alpha: f32,
}

impl Video3dBrenierCoupler {
    /// Construct a new Brenier latent pre-coupler matched to `cfg`.
    pub fn new(
        cfg: &FlowVideo3dConfig,
        hidden_dim: usize,
        num_layers: usize,
        pool_time: bool,
        seed: u64,
    ) -> Result<Self> {
        cfg.validate()?;
        let dim = if pool_time {
            cfg.latent_channels
        } else {
            cfg.latent_channels * cfg.latent_t
        };
        let icnn_cfg = IcnnConfig {
            dim,
            hidden_dim: hidden_dim.max(8),
            num_layers: num_layers.max(2),
            strong_convexity: 0.25_f32,
            softplus_beta: 2.0_f32,
        };
        let potential = IcnnPotential::new(icnn_cfg, seed)?;
        Ok(Self {
            potential,
            pool_time,
            blend_alpha: 1.0_f32,
        })
    }

    /// Expected reduced latent dimension `d_red` for volume shape `(c, t)`.
    #[inline]
    pub fn expected_dim(&self, c: usize, t: usize) -> usize {
        if self.pool_time {
            c
        } else {
            c * t
        }
    }

    /// Compute orthogonal mean projection `P(z) ∈ R^{d_red}` of a single `[C, T, H, W]` volume.
    pub fn pool_latent_cthw(
        &self,
        z_cthw: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let expected = c * t * h * w;
        if z_cthw.len() != expected {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("{expected} CTHW latent floats"),
                got: format!("{}", z_cthw.len()),
            });
        }
        let dim = self.expected_dim(c, t);
        if self.potential.cfg.dim != dim {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("Video3dBrenierCoupler dim == {dim}"),
                got: format!("{}", self.potential.cfg.dim),
            });
        }

        let mut pooled = vec![0.0_f32; dim];
        if self.pool_time {
            let stride = t * h * w;
            let inv = 1.0_f64 / (stride as f64);
            for ci in 0..c {
                let slice = &z_cthw[ci * stride..(ci + 1) * stride];
                let sum: f64 = slice.iter().map(|&v| v as f64).sum();
                pooled[ci] = (sum * inv) as f32;
            }
        } else {
            let hw = h * w;
            let inv = 1.0_f64 / (hw as f64);
            for ci in 0..c {
                for ti in 0..t {
                    let off = (ci * t + ti) * hw;
                    let sum: f64 = z_cthw[off..off + hw].iter().map(|&v| v as f64).sum();
                    pooled[ci * t + ti] = (sum * inv) as f32;
                }
            }
        }
        Ok(pooled)
    }

    /// Apply 1-step zero-curvature Brenier OT coupling to a single `[C, T, H, W]` latent.
    pub fn couple_latent_cthw(
        &self,
        z_cthw: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let m0 = self.pool_latent_cthw(z_cthw, c, t, h, w)?;
        let alpha = self.blend_alpha.clamp(0.0_f32, 1.0_f32);
        let m1 = self.potential.displacement_interpolate(&m0, alpha);
        let mut out = z_cthw.to_vec();
        if self.pool_time {
            let stride = t * h * w;
            for ci in 0..c {
                let delta = m1[ci] - m0[ci];
                for v in &mut out[ci * stride..(ci + 1) * stride] {
                    *v += delta;
                }
            }
        } else {
            let hw = h * w;
            for ci in 0..c {
                for ti in 0..t {
                    let delta = m1[ci * t + ti] - m0[ci * t + ti];
                    let off = (ci * t + ti) * hw;
                    for v in &mut out[off..off + hw] {
                        *v += delta;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Exact Monge–Ampère change-of-variables log-determinant `ln det ∇^2 ψ_θ(P(z))`
    /// in reduced latent space.
    pub fn monge_ampere_log_det(
        &self,
        z_cthw: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<f64> {
        let m0 = self.pool_latent_cthw(z_cthw, c, t, h, w)?;
        Ok(self.potential.monge_ampere_log_det(&m0))
    }

    /// Apply 1-step Brenier OT coupling to a batch of patchified video latents `[B, N_vid, patch_dim]`.
    pub fn couple_noise_patches(
        &self,
        cfg: &FlowVideo3dConfig,
        x0_patches: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>> {
        let c = cfg.latent_channels;
        let t = cfg.latent_t;
        let h = cfg.latent_h;
        let w = cfg.latent_w;
        let vol_elems = c * t * h * w;
        let bcthw = unpatchify_video_3d(cfg, x0_patches, batch)?;
        let mut out_bcthw = Vec::with_capacity(bcthw.len());
        for b in 0..batch {
            let coupled =
                self.couple_latent_cthw(&bcthw[b * vol_elems..(b + 1) * vol_elems], c, t, h, w)?;
            out_bcthw.extend_from_slice(&coupled);
        }
        patchify_video_3d(cfg, &out_bcthw, batch)
    }

    /// Fit the 1-step Brenier OT map `T_θ(P(x_0)) ≈ P(x_1)` on paired noise and clean
    /// patchified video latents (with optional Log-Sinkhorn OT pairing when `sinkhorn_eps > 0`).
    ///
    /// Returns `(initial_mse, final_mse)` in reduced latent space.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_from_paired_latents(
        &mut self,
        cfg: &FlowVideo3dConfig,
        x0_patches: &[f32],
        x1_patches: &[f32],
        batch: usize,
        sinkhorn_eps: f64,
        lr: f32,
        steps: usize,
    ) -> Result<(f32, f32)> {
        let c = cfg.latent_channels;
        let t = cfg.latent_t;
        let h = cfg.latent_h;
        let w = cfg.latent_w;
        let vol_elems = c * t * h * w;
        let x0_bcthw = unpatchify_video_3d(cfg, x0_patches, batch)?;
        let x1_bcthw = unpatchify_video_3d(cfg, x1_patches, batch)?;

        let dim = self.expected_dim(c, t);
        let mut p0 = Vec::with_capacity(batch * dim);
        let mut p1 = Vec::with_capacity(batch * dim);
        for b in 0..batch {
            let s0 = self.pool_latent_cthw(&x0_bcthw[b * vol_elems..(b + 1) * vol_elems], c, t, h, w)?;
            let s1 = self.pool_latent_cthw(&x1_bcthw[b * vol_elems..(b + 1) * vol_elems], c, t, h, w)?;
            p0.extend_from_slice(&s0);
            p1.extend_from_slice(&s1);
        }
        let p0_paired = if sinkhorn_eps > 0.0 && batch > 1 {
            pair_noise_sinkhorn_ot(&p1, &p0, batch, sinkhorn_eps)
        } else {
            p0
        };
        Ok(train_brenier_from_ot_pairs(
            &mut self.potential,
            &p0_paired,
            &p1,
            batch,
            lr,
            steps,
        ))
    }
}

/// Adapter exposing a single-clip conditioned [`FlowVideoTransformer3d`] as a
/// [`MeanFlowField`] for direct use with `compute_forward_directional_jvp` and
/// `sample_meanflow_field`.
pub struct Video3dMeanFlowWrapper<'a> {
    pub model: &'a FlowVideoTransformer3d,
    pub text_cond: &'a [f32],
    pub pooled_cond: &'a [f32],
    pub drop_cond: bool,
    pub l_text: usize,
    pub span_adapter: Option<&'a SpanModulationAdapter>,
    pub anchor: MeanFlowAnchor,
}

impl<'a> MeanFlowField for Video3dMeanFlowWrapper<'a> {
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
                1,
                self.l_text,
            )
            .expect("Video3dMeanFlowWrapper::eval_u: FlowVideoTransformer3d::forward failed");
        if let Some(adapter) = self.span_adapter {
            adapter.forward(&base, r, t).0
        } else {
            base
        }
    }
}

/// Batched inputs for one 3D spatiotemporal video MeanFlow training step.
pub struct Video3dBatchInput<'a> {
    /// Clean patchified video latents `x_1`, shape `[batch * N_vid, patch_dim]`.
    pub x1_clean: &'a [f32],
    /// Text conditioning tokens, shape `[batch * l_text, text_dim]`.
    pub text_cond: &'a [f32],
    /// Global pooled text conditioning vectors, shape `[batch, text_dim]`.
    pub pooled_cond: &'a [f32],
    /// Per-example CFG dropout mask (`true` => learned null embeddings), shape `[batch]`.
    pub drop_mask: &'a [bool],
    /// Batch size `B`.
    pub batch: usize,
    /// Number of text conditioning tokens `L_t`.
    pub l_text: usize,
}

/// Optional training regularizers and OT coupling for [`video3d_meanflow_train_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Video3dMeanFlowOptions {
    /// Log-Sinkhorn OT mini-batch noise pairing temperature (`<= 0.0` disables).
    pub sinkhorn_ot_eps: f32,
    /// Weight on exact 1-Hodge curl-free spatial-frame velocity regularizer (`<= 0.0` disables).
    pub hodge_curl_weight: f32,
    /// Maximum CG iterations for the 1-Hodge curl-free projector.
    pub hodge_cg_iters: usize,
    /// Relative residual tolerance for the 1-Hodge CG projector.
    pub hodge_cg_tol: f64,
    /// Optional learning rate for `SpanModulationAdapter` (`<= 0.0` uses `opt.config.lr`).
    pub span_lr: f32,
}

impl Default for Video3dMeanFlowOptions {
    fn default() -> Self {
        Self {
            sinkhorn_ot_eps: 0.0_f32,
            hodge_curl_weight: 0.0_f32,
            hodge_cg_iters: 128,
            hodge_cg_tol: 1e-10,
            span_lr: 0.0_f32,
        }
    }
}

/// Scalar training diagnostics returned by [`video3d_meanflow_train_step`].
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct Video3dMeanFlowMetrics {
    /// Core MeanFlow metrics (`loss`, `raw_mse`, `mean_span`, `jvp_rms`, `flow_fraction`).
    pub meanflow: MeanFlowMetrics,
    /// Unweighted 1-Hodge spatial rotational curl energy `0.5 * mean(||f - P_grad f||^2)`.
    pub hodge_curl_loss: f32,
    /// Total scalar loss `meanflow.loss + hodge_curl_weight * hodge_curl_loss`.
    pub total_loss: f32,
    /// Pre-clip global gradient L2 norm.
    pub grad_norm: f32,
}

/// One full batched Start-Anchored Forward MeanFlow training step for
/// [`FlowVideoTransformer3d`], supporting:
/// - Geng et al. (2025) Start-Anchored Forward MeanFlow (or BackwardEnd via `mf_cfg.anchor`),
/// - Optional [`Video3dBrenierCoupler`] 1-step ICNN OT noise pre-coupling,
/// - Optional Log-Sinkhorn mini-batch OT noise pairing (`options.sinkhorn_ot_eps > 0`),
/// - Optional 1-Hodge curl-free spatial-frame regularization (`options.hodge_curl_weight > 0`),
/// - Optional [`SpanModulationAdapter`] joint residual span conditioning.
#[allow(clippy::too_many_arguments)]
pub fn video3d_meanflow_train_step(
    model: &mut FlowVideoTransformer3d,
    opt: &mut Video3dAdamW,
    grad: &mut Video3dGrads,
    input: &Video3dBatchInput<'_>,
    mf_cfg: &MeanFlowConfig,
    options: &Video3dMeanFlowOptions,
    mut span_adapter: Option<&mut SpanModulationAdapter>,
    brenier_coupler: Option<&Video3dBrenierCoupler>,
    rng: &mut impl Rng,
) -> Result<Video3dMeanFlowMetrics> {
    mf_cfg.validate()?;
    model.config.validate()?;
    if input.batch == 0 {
        return Err(ImageGenError::Config("batch size must be > 0".into()));
    }
    if !options.hodge_curl_weight.is_finite() || options.hodge_curl_weight < 0.0_f32 {
        return Err(ImageGenError::Config(format!(
            "hodge_curl_weight must be finite and >= 0, got {}",
            options.hodge_curl_weight
        )));
    }
    let pd = model.config.patch_dim();
    let per_ex = model.config.num_video_tokens() * pd;
    let batch = input.batch;
    if input.x1_clean.len() != batch * per_ex {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("x1_clean: {}", batch * per_ex),
            got: format!("{}", input.x1_clean.len()),
        });
    }
    if let Some(ad) = span_adapter.as_deref() {
        if ad.patch_dim != pd {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("SpanModulationAdapter.patch_dim == {pd}"),
                got: format!("{}", ad.patch_dim),
            });
        }
    }

    // 1. Sample (r, t) intervals and Gaussian noise (+ optional Brenier & Log-Sinkhorn OT coupling).
    let (r_batch, t_batch) = sample_r_t_batch(batch, rng, mf_cfg);
    let x0_raw = sample_standard_normal(input.x1_clean.len(), rng);
    let x0_pre = if let Some(coupler) = brenier_coupler {
        coupler.couple_noise_patches(&model.config, &x0_raw, batch)?
    } else {
        x0_raw
    };
    let x0_noise = if options.sinkhorn_ot_eps > 0.0_f32 && options.sinkhorn_ot_eps.is_finite() {
        pair_noise_sinkhorn_ot(
            input.x1_clean,
            &x0_pre,
            batch,
            options.sinkhorn_ot_eps as f64,
        )
    } else {
        x0_pre
    };

    let is_forward = matches!(mf_cfg.anchor, MeanFlowAnchor::ForwardStart);
    let anchor_ts: &[f32] = if is_forward { &r_batch } else { &t_batch };
    let (x_anc, v_inst) = build_rectified_flow_targets(input.x1_clean, &x0_noise, anchor_ts, batch);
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

    // 2. Primary cached forward pass.
    let cache = model.forward_train(
        &x_anc,
        &t_model,
        input.text_cond,
        input.pooled_cond,
        input.drop_mask,
        batch,
        input.l_text,
    )?;

    let mut u_pred_all = vec![0.0_f32; cache.v_pred.len()];
    let mut scaches: Vec<SpanModulationCache> = Vec::new();
    if let Some(ad) = span_adapter.as_deref() {
        scaches.reserve(batch);
        for b in 0..batch {
            let base = b * per_ex;
            let (ub, sc) = ad.forward(&cache.v_pred[base..base + per_ex], r_batch[b], t_batch[b]);
            u_pred_all[base..base + per_ex].copy_from_slice(&ub);
            scaches.push(sc);
        }
    } else {
        u_pred_all.copy_from_slice(&cache.v_pred);
    }

    // 3. Batched stop-gradient directional JVP probes (at most 2 batched forward passes).
    #[derive(Clone, Copy)]
    enum JvpPlan {
        Zero,
        Central { h: f32 },
        Forward3Pt { h: f32 },
        Forward1Pt { hf: f32 },
        Backward3Pt { h: f32 },
        Backward1Pt { hb: f32 },
    }

    let h = mf_cfg.jvp_eps.abs().max(1e-6_f32);
    let mut plans = Vec::with_capacity(batch);
    let mut need_a = false;
    let mut need_b = false;
    let mut flow_count = 0usize;
    let mut span_sum = 0.0_f64;

    let mut x_a = x_anc.clone();
    let mut tm_a = t_model.clone();
    let mut r_a = r_batch.clone();
    let mut t_a = t_batch.clone();

    let mut x_b = x_anc.clone();
    let mut tm_b = t_model.clone();
    let mut r_b = r_batch.clone();
    let mut t_b = t_batch.clone();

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
            (
                r + h <= t && r - h >= 0.0_f32,
                (t - r).max(0.0_f32),
                r.max(0.0_f32),
            )
        } else {
            (
                t + h <= 1.0_f32 && t - h >= r,
                (1.0_f32 - t).max(0.0_f32),
                (t - r).max(0.0_f32),
            )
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
            batch,
            input.l_text,
        )?)
    } else {
        None
    };

    // 4. Assemble MeanFlow adaptive loss + exact gradient w.r.t. u_pred_all.
    let mut grad_u_all = vec![0.0_f32; u_pred_all.len()];
    let mut loss_sum = 0.0_f64;
    let mut raw_mse_sum = 0.0_f64;
    let mut jvp_sq_sum = 0.0_f64;
    let mut jvp_elem_count = 0usize;
    let mut jvp_buf = vec![0.0_f32; per_ex];
    let inv_b_f32 = 1.0_f32 / (batch as f32);

    let ad_ref = span_adapter.as_deref();
    for b in 0..batch {
        let base = b * per_ex;
        let u_pred_b = &u_pred_all[base..base + per_ex];
        let v_b = &v_inst[base..base + per_ex];

        let eval_mod = |raw: &[f32], rp: f32, tp: f32| -> Vec<f32> {
            if let Some(ad) = ad_ref {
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
                let ua = eval_mod(
                    &v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex],
                    r_a[b],
                    t_a[b],
                );
                let ub = eval_mod(
                    &v_probe_b.as_ref().expect("v_probe_b missing")[base..base + per_ex],
                    r_b[b],
                    t_b[b],
                );
                let inv_2h = 0.5_f32 / hc;
                for i in 0..per_ex {
                    let j = (ua[i] - ub[i]) * inv_2h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Forward3Pt { h: hc } => {
                let u1 = eval_mod(
                    &v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex],
                    r_a[b],
                    t_a[b],
                );
                let u2 = eval_mod(
                    &v_probe_b.as_ref().expect("v_probe_b missing")[base..base + per_ex],
                    r_b[b],
                    t_b[b],
                );
                let inv_2h = 0.5_f32 / hc;
                for i in 0..per_ex {
                    let j = (-3.0_f32 * u_pred_b[i] + 4.0_f32 * u1[i] - u2[i]) * inv_2h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Forward1Pt { hf } => {
                let ua = eval_mod(
                    &v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex],
                    r_a[b],
                    t_a[b],
                );
                let inv_h = 1.0_f32 / hf;
                for i in 0..per_ex {
                    let j = (ua[i] - u_pred_b[i]) * inv_h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Backward3Pt { h: hc } => {
                let u1 = eval_mod(
                    &v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex],
                    r_a[b],
                    t_a[b],
                );
                let u2 = eval_mod(
                    &v_probe_b.as_ref().expect("v_probe_b missing")[base..base + per_ex],
                    r_b[b],
                    t_b[b],
                );
                let inv_2h = 0.5_f32 / hc;
                for i in 0..per_ex {
                    let j = (3.0_f32 * u_pred_b[i] - 4.0_f32 * u1[i] + u2[i]) * inv_2h;
                    jvp_buf[i] = j;
                    jvp_sq_sum += (j as f64) * (j as f64);
                }
                jvp_elem_count += per_ex;
            }
            JvpPlan::Backward1Pt { hb } => {
                let ua = eval_mod(
                    &v_probe_a.as_ref().expect("v_probe_a missing")[base..base + per_ex],
                    r_a[b],
                    t_a[b],
                );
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
            meanflow_forward_target(v_b, r_batch[b], t_batch[b], &jvp_buf, mf_cfg.jvp_clip)
        } else {
            meanflow_target(v_b, r_batch[b], t_batch[b], &jvp_buf, mf_cfg.jvp_clip)
        };
        let (w_loss_b, raw_mse_b, d_u_b) =
            adaptive_meanflow_loss_and_grad(u_pred_b, &u_tgt_b, mf_cfg.adaptive_p, mf_cfg.adaptive_c);
        loss_sum += w_loss_b as f64;
        raw_mse_sum += raw_mse_b as f64;
        for i in 0..per_ex {
            grad_u_all[base + i] = d_u_b[i] * inv_b_f32;
        }
    }

    // 5. Optional exact 1-Hodge curl-free spatial-frame velocity regularizer.
    let hodge_curl_loss = if options.hodge_curl_weight > 0.0_f32 {
        let (hl, d_hodge) = hodge_curl_free_loss_and_grad_video3d(
            &model.config,
            &u_pred_all,
            batch,
            options.hodge_cg_iters,
            options.hodge_cg_tol,
        )?;
        let hw = options.hodge_curl_weight;
        for (g, &dh_g) in grad_u_all.iter_mut().zip(d_hodge.iter()) {
            *g += hw * dh_g;
        }
        hl
    } else {
        0.0_f32
    };

    // 6. Optional SpanModulationAdapter backward + full FlowVideoTransformer3d backward.
    let (grad_v_pred, span_grads_opt) = if let Some(ad) = span_adapter.as_deref() {
        let mut sg = SpanModulationGrads::zeros_for(ad);
        let mut gv = vec![0.0_f32; grad_u_all.len()];
        for b in 0..batch {
            let base = b * per_ex;
            let d_v_b = ad.backward(
                &cache.v_pred[base..base + per_ex],
                &scaches[b],
                &grad_u_all[base..base + per_ex],
                &mut sg,
            );
            gv[base..base + per_ex].copy_from_slice(&d_v_b);
        }
        (gv, Some(sg))
    } else {
        (grad_u_all, None)
    };

    grad.zero_inplace();
    model.backward_into(
        &cache,
        &x_anc,
        input.text_cond,
        input.pooled_cond,
        input.drop_mask,
        &grad_v_pred,
        grad,
    )?;

    let grad_norm = grad.average_and_clip(1.0_f32, opt.config.clip_norm);
    opt.step(model, grad);

    if let (Some(ad), Some(mut sg)) = (span_adapter.as_deref_mut(), span_grads_opt) {
        let eff_lr = if options.span_lr > 0.0_f32 && options.span_lr.is_finite() {
            options.span_lr
        } else {
            opt.config.lr
        };
        sg.average_and_clip(1.0_f32, opt.config.clip_norm);
        sg.sgd_step(ad, eff_lr);
    }

    let inv_b = 1.0_f64 / (batch as f64);
    let mf_loss = (loss_sum * inv_b) as f32;
    let jvp_rms = if jvp_elem_count > 0 {
        (jvp_sq_sum / (jvp_elem_count as f64)).sqrt() as f32
    } else {
        0.0_f32
    };
    let meanflow = MeanFlowMetrics {
        loss: mf_loss,
        raw_mse: (raw_mse_sum * inv_b) as f32,
        mean_span: (span_sum * inv_b) as f32,
        jvp_rms,
        flow_fraction: (flow_count as f32) / (batch as f32),
    };
    let total_loss = mf_loss + options.hodge_curl_weight * hodge_curl_loss;

    Ok(Video3dMeanFlowMetrics {
        meanflow,
        hodge_curl_loss,
        total_loss,
        grad_norm,
    })
}

/// Configuration for [`sample_video3d_meanflow_latents`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Video3dSampleConfig {
    /// Number of semigroup integration steps (`1` = true 1-NFE, `2` = 2-NFE, `N` = N-step).
    pub steps: usize,
    /// Classifier-free guidance scale (`1.0` disables CFG; `!= 1.0` runs batched `B = 2` CFG).
    pub cfg_scale: f32,
    /// SD3/Flux time-shift factor (`1.0` = uniform schedule).
    pub time_shift: f32,
    /// Deterministic PRNG seed for initial Gaussian noise `x_0 ~ N(0, I)`.
    pub seed: u64,
    /// Force purely unconditional generation (`drop_mask = [true]`, `B = 1`).
    pub unconditional: bool,
    /// MeanFlow anchoring convention (`ForwardStart` by default).
    pub anchor: MeanFlowAnchor,
}

impl Default for Video3dSampleConfig {
    fn default() -> Self {
        Self {
            steps: 1,
            cfg_scale: 1.0_f32,
            time_shift: 1.0_f32,
            seed: 42,
            unconditional: false,
            anchor: MeanFlowAnchor::ForwardStart,
        }
    }
}

impl Video3dSampleConfig {
    /// True 1-NFE single-step semigroup video generation config.
    pub fn one_step(seed: u64) -> Self {
        Self {
            steps: 1,
            seed,
            ..Self::default()
        }
    }

    /// 2-NFE two-step semigroup video generation config with optional CFG.
    pub fn two_step(seed: u64, cfg_scale: f32) -> Self {
        Self {
            steps: 2,
            cfg_scale,
            seed,
            ..Self::default()
        }
    }
}

/// Evaluate predicted 3D video velocity with optional batched `B = 2` classifier-free guidance.
#[allow(clippy::too_many_arguments)]
pub fn eval_video3d_velocity_cfg(
    model: &FlowVideoTransformer3d,
    x_patches: &[f32],
    t: f32,
    text_cond: &[f32],
    pooled_cond: &[f32],
    l_text: usize,
    cfg: &Video3dSampleConfig,
) -> Result<Vec<f32>> {
    if cfg.unconditional {
        return model.forward(x_patches, &[t], text_cond, pooled_cond, &[true], 1, l_text);
    }
    if (cfg.cfg_scale - 1.0_f32).abs() < 1e-6_f32 {
        return model.forward(x_patches, &[t], text_cond, pooled_cond, &[false], 1, l_text);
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

    let v_both = model.forward(
        &x2,
        &[t, t],
        &text2,
        &pooled2,
        &[false, true],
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

/// Sample continuous 3D video latents `[C, T, H, W]` from a MeanFlow-trained
/// [`FlowVideoTransformer3d`] in `cfg.steps` semigroup jumps (supporting true
/// **1-NFE**, **2-NFE**, and **N-step** generation) with optional CFG, optional
/// [`SpanModulationAdapter`], and optional 1-step [`Video3dBrenierCoupler`] OT pre-coupling.
#[allow(clippy::too_many_arguments)]
pub fn sample_video3d_meanflow_latents(
    model: &FlowVideoTransformer3d,
    text_cond: &[f32],
    pooled_cond: &[f32],
    l_text: usize,
    cfg: &Video3dSampleConfig,
    span_adapter: Option<&SpanModulationAdapter>,
    brenier_coupler: Option<&Video3dBrenierCoupler>,
) -> Result<Vec<f32>> {
    model.config.validate()?;
    if cfg.steps == 0 {
        return Err(ImageGenError::Config(
            "Video3dSampleConfig.steps must be >= 1".into(),
        ));
    }
    let mcfg = &model.config;
    let n_vid = mcfg.num_video_tokens();
    let pd = mcfg.patch_dim();
    if let Some(ad) = span_adapter {
        if ad.patch_dim != pd {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("SpanModulationAdapter.patch_dim == {pd}"),
                got: format!("{}", ad.patch_dim),
            });
        }
    }

    let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
    let x0_raw = sample_standard_normal(n_vid * pd, &mut rng);
    let mut x = if let Some(coupler) = brenier_coupler {
        coupler.couple_noise_patches(mcfg, &x0_raw, 1)?
    } else {
        x0_raw
    };

    let schedule = flow_time_schedule(cfg.steps, cfg.time_shift);
    for k in 0..cfg.steps {
        let r = schedule[k];
        let t = schedule[k + 1];
        let dt = t - r;
        let t_in = match cfg.anchor {
            MeanFlowAnchor::ForwardStart => r.clamp(0.0_f32, 1.0_f32),
            MeanFlowAnchor::BackwardEnd => (0.5_f32 * (r + t)).clamp(0.0_f32, 1.0_f32),
        };
        let v_base =
            eval_video3d_velocity_cfg(model, &x, t_in, text_cond, pooled_cond, l_text, cfg)?;
        let u = if let Some(ad) = span_adapter {
            ad.forward(&v_base, r, t).0
        } else {
            v_base
        };
        for (xi, &ui) in x.iter_mut().zip(u.iter()) {
            *xi += dt * ui;
        }
    }

    unpatchify_video_3d(mcfg, &x, 1)
}

// ============================================================================
// 5. Direct `klearu-diffusion::vae3d` Video Actualization Bridge
// ============================================================================

/// Decoded RGB video clip produced by [`decode_video3d_latents_with_vae3d`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedVideo3d {
    /// Decoded RGB video tensor in `[-1.0, 1.0]`, layout `[3, num_frames, height, width]`.
    pub rgb_cthw: Vec<f32>,
    /// Output color channels (`3` for RGB).
    pub channels: usize,
    /// Number of decoded pixel frames `T_px = 1 + (T_lat - 1) * temporal_compression`.
    pub num_frames: usize,
    /// Decoded pixel frame height `H_px = H_lat * spatial_compression`.
    pub height: usize,
    /// Decoded pixel frame width `W_px = W_lat * spatial_compression`.
    pub width: usize,
}

impl DecodedVideo3d {
    /// Convert `[3, T_px, H_px, W_px]` floats in `[-1, 1]` into `num_frames` interleaved
    /// `[H_px, W_px, 3]` `u8` RGB frames in `[0, 255]`.
    pub fn to_u8_rgb_frames(&self) -> Vec<Vec<u8>> {
        let hw = self.height * self.width;
        let plane = self.num_frames * hw;
        let mut frames = Vec::with_capacity(self.num_frames);
        for f in 0..self.num_frames {
            let mut rgb = vec![0u8; hw * self.channels];
            for p in 0..hw {
                for ch in 0..self.channels {
                    let v = self.rgb_cthw[ch * plane + f * hw + p];
                    let scaled = ((v * 0.5_f32 + 0.5_f32).clamp(0.0_f32, 1.0_f32) * 255.0_f32)
                        .round() as u8;
                    rgb[p * self.channels + ch] = scaled;
                }
            }
            frames.push(rgb);
        }
        frames
    }
}

/// Decode 3D spatiotemporal video latents `[C, T, H, W]` directly through
/// [`klearu_diffusion::vae3d::WanVae`] into actual RGB video frames `[3, T_px, H_px, W_px]`
/// with exact dimension, channel, and finiteness validation.
///
/// Automatically applies per-channel denormalization `z * latents_std + latents_mean`
/// when `vae.cfg.latents_mean` and `vae.cfg.latents_std` are populated with length `c`.
pub fn decode_video3d_latents_with_vae3d(
    vae: &WanVae,
    latents_cthw: &[f32],
    c: usize,
    t: usize,
    h: usize,
    w: usize,
) -> Result<DecodedVideo3d> {
    if c == 0 || t == 0 || h == 0 || w == 0 {
        return Err(ImageGenError::Config(format!(
            "latent dimensions [c={c}, t={t}, h={h}, w={w}] must all be > 0"
        )));
    }
    if c != vae.cfg.z_dim {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("latent channels == vae.cfg.z_dim ({})", vae.cfg.z_dim),
            got: format!("{c}"),
        });
    }
    let expected = c * t * h * w;
    if latents_cthw.len() != expected {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("{expected} CTHW latent floats"),
            got: format!("{}", latents_cthw.len()),
        });
    }
    if latents_cthw.iter().any(|v| !v.is_finite()) {
        return Err(ImageGenError::Config(
            "decode_video3d_latents_with_vae3d received non-finite latent values".into(),
        ));
    }

    // Apply per-channel Wan latent denormalization when configured on the VAE.
    let z_data = if vae.cfg.latents_mean.len() == c && vae.cfg.latents_std.len() == c {
        let plane = t * h * w;
        let mut denorm = vec![0.0_f32; expected];
        for ci in 0..c {
            let mean = vae.cfg.latents_mean[ci];
            let std = vae.cfg.latents_std[ci];
            if !mean.is_finite() || !std.is_finite() {
                return Err(ImageGenError::Config(format!(
                    "non-finite VAE latent normalization stats at channel {ci}"
                )));
            }
            let src = &latents_cthw[ci * plane..(ci + 1) * plane];
            let dst = &mut denorm[ci * plane..(ci + 1) * plane];
            for (o, &v) in dst.iter_mut().zip(src.iter()) {
                *o = v * std + mean;
            }
        }
        denorm
    } else {
        latents_cthw.to_vec()
    };

    let vol = Vol::new(z_data, c, t, h, w);
    let decoded = vae.decode(&vol);

    let expected_t = vae.decoded_frame_count(t);
    let expected_h = h * vae.cfg.spatial_compression();
    let expected_w = w * vae.cfg.spatial_compression();
    if decoded.c != 3
        || decoded.t != expected_t
        || decoded.h != expected_h
        || decoded.w != expected_w
        || decoded.data.len() != 3 * expected_t * expected_h * expected_w
    {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("[3, {expected_t}, {expected_h}, {expected_w}] RGB video"),
            got: format!(
                "[{}, {}, {}, {}] (len={})",
                decoded.c,
                decoded.t,
                decoded.h,
                decoded.w,
                decoded.data.len()
            ),
        });
    }
    if decoded.data.iter().any(|v| !v.is_finite()) {
        return Err(ImageGenError::Config(
            "vae3d::WanVae::decode produced non-finite RGB pixels".into(),
        ));
    }

    Ok(DecodedVideo3d {
        rgb_cthw: decoded.data,
        channels: decoded.c,
        num_frames: decoded.t,
        height: decoded.h,
        width: decoded.w,
    })
}

// ============================================================================
// Internal vectorized backward & optimizer helpers
// ============================================================================

#[inline]
fn dsilu(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

fn scale_slice(s: &mut [f32], factor: f32) {
    if s.len() >= 32_768 {
        s.par_chunks_mut(8192).for_each(|c| {
            for v in c {
                *v *= factor;
            }
        });
    } else {
        for v in s {
            *v *= factor;
        }
    }
}

fn update_linear(
    lin: &mut FlowLinear,
    grad: &FlowLinearGrad,
    m: &mut FlowLinearGrad,
    v: &mut FlowLinearGrad,
    cfg: &FlowAdamWConfig,
    lr_t: f32,
) {
    update_buf(&mut lin.weight, &grad.weight, &mut m.weight, &mut v.weight, cfg, lr_t, true);
    if let (Some(pb), Some(gb), Some(mb), Some(vb)) = (
        lin.bias.as_mut(),
        grad.bias.as_ref(),
        m.bias.as_mut(),
        v.bias.as_mut(),
    ) {
        update_buf(pb, gb, mb, vb, cfg, lr_t, false);
    }
}

fn update_buf(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    cfg: &FlowAdamWConfig,
    lr_t: f32,
    decay: bool,
) {
    debug_assert_eq!(param.len(), grad.len());
    debug_assert_eq!(param.len(), m.len());
    debug_assert_eq!(param.len(), v.len());
    let beta1 = cfg.beta1;
    let beta2 = cfg.beta2;
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    let eps = cfg.eps;
    let decay_mul = 1.0 - cfg.lr * if decay { cfg.weight_decay } else { 0.0 };

    if param.len() >= 16_384 {
        const CHUNK: usize = 8192;
        param
            .par_chunks_mut(CHUNK)
            .zip(grad.par_chunks(CHUNK))
            .zip(m.par_chunks_mut(CHUNK))
            .zip(v.par_chunks_mut(CHUNK))
            .for_each(|(((pc, gc), mc), vc)| {
                for i in 0..pc.len() {
                    let g = gc[i];
                    let mi = beta1 * mc[i] + one_m_b1 * g;
                    let vi = beta2 * vc[i] + one_m_b2 * g * g;
                    mc[i] = mi;
                    vc[i] = vi;
                    pc[i] = pc[i] * decay_mul - lr_t * mi / (vi.sqrt() + eps);
                }
            });
    } else {
        for i in 0..param.len() {
            let g = grad[i];
            let mi = beta1 * m[i] + one_m_b1 * g;
            let vi = beta2 * v[i] + one_m_b2 * g * g;
            m[i] = mi;
            v[i] = vi;
            param[i] = param[i] * decay_mul - lr_t * mi / (vi.sqrt() + eps);
        }
    }
}

fn linear_backward(
    lin: &FlowLinear,
    x: &[f32],
    grad_y: &[f32],
    n_rows: usize,
    grad_lin: &mut FlowLinearGrad,
    grad_x: Option<&mut [f32]>,
) {
    let in_f = lin.in_features;
    let out_f = lin.out_features;
    debug_assert_eq!(x.len(), n_rows * in_f);
    debug_assert_eq!(grad_y.len(), n_rows * out_f);
    if n_rows == 0 {
        return;
    }
    sgemm_atrans_b(out_f, in_f, n_rows, 1.0, grad_y, x, 1.0, &mut grad_lin.weight);
    if let Some(ref mut gb) = grad_lin.bias {
        for row in grad_y.chunks_exact(out_f) {
            for (b_slot, &gv) in gb.iter_mut().zip(row.iter()) {
                *b_slot += gv;
            }
        }
    }
    if let Some(gx) = grad_x {
        debug_assert_eq!(gx.len(), n_rows * in_f);
        sgemm_row_major(
            n_rows,
            in_f,
            out_f,
            1.0,
            grad_y,
            out_f,
            &lin.weight,
            in_f,
            0.0,
            gx,
            in_f,
        );
    }
}

fn modulate_batch(
    u: &[f32],
    mod_l: &[f32],
    batch: usize,
    s: usize,
    d: usize,
    shift_off: usize,
    scale_off: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; batch * s * d];
    for b in 0..batch {
        let shift = &mod_l[b * 6 * d + shift_off..b * 6 * d + shift_off + d];
        let scale = &mod_l[b * 6 * d + scale_off..b * 6 * d + scale_off + d];
        let u_b = &u[b * s * d..(b + 1) * s * d];
        let o_b = &mut out[b * s * d..(b + 1) * s * d];
        if s * d >= 16_384 {
            o_b.par_chunks_mut(d)
                .zip(u_b.par_chunks(d))
                .for_each(|(dst, src)| {
                    for j in 0..d {
                        dst[j] = src[j] * (1.0 + scale[j]) + shift[j];
                    }
                });
        } else {
            for (dst, src) in o_b.chunks_mut(d).zip(u_b.chunks(d)) {
                for j in 0..d {
                    dst[j] = src[j] * (1.0 + scale[j]) + shift[j];
                }
            }
        }
    }
    out
}

fn modulate_batch_2d(
    u: &[f32],
    final_mod: &[f32],
    batch: usize,
    n_vid: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; batch * n_vid * d];
    for b in 0..batch {
        let shift = &final_mod[b * 2 * d..b * 2 * d + d];
        let scale = &final_mod[b * 2 * d + d..(b + 1) * 2 * d];
        let u_b = &u[b * n_vid * d..(b + 1) * n_vid * d];
        let o_b = &mut out[b * n_vid * d..(b + 1) * n_vid * d];
        for (dst, src) in o_b.chunks_mut(d).zip(u_b.chunks(d)) {
            for j in 0..d {
                dst[j] = src[j] * (1.0 + scale[j]) + shift[j];
            }
        }
    }
    out
}

fn gated_residual_add(
    x: &[f32],
    branch: &[f32],
    mod_l: &[f32],
    batch: usize,
    s: usize,
    d: usize,
    gate_off: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; batch * s * d];
    for b in 0..batch {
        let gate = &mod_l[b * 6 * d + gate_off..b * 6 * d + gate_off + d];
        let x_b = &x[b * s * d..(b + 1) * s * d];
        let br_b = &branch[b * s * d..(b + 1) * s * d];
        let o_b = &mut out[b * s * d..(b + 1) * s * d];
        if s * d >= 16_384 {
            o_b.par_chunks_mut(d)
                .zip(x_b.par_chunks(d))
                .zip(br_b.par_chunks(d))
                .for_each(|((dst, xs), br)| {
                    for j in 0..d {
                        dst[j] = xs[j] + gate[j] * br[j];
                    }
                });
        } else {
            for ((dst, xs), br) in o_b.chunks_mut(d).zip(x_b.chunks(d)).zip(br_b.chunks(d)) {
                for j in 0..d {
                    dst[j] = xs[j] + gate[j] * br[j];
                }
            }
        }
    }
    out
}

fn swiglu_forward(gu: &[f32], bs: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; bs * m];
    if bs * m >= 16_384 {
        out.par_chunks_mut(m)
            .zip(gu.par_chunks(2 * m))
            .for_each(|(dst, row)| {
                let (gate, up) = row.split_at(m);
                for k in 0..m {
                    dst[k] = silu(gate[k]) * up[k];
                }
            });
    } else {
        for (dst, row) in out.chunks_mut(m).zip(gu.chunks(2 * m)) {
            let (gate, up) = row.split_at(m);
            for k in 0..m {
                dst[k] = silu(gate[k]) * up[k];
            }
        }
    }
    out
}

fn swiglu_backward(gu: &[f32], grad_out: &[f32], grad_gu: &mut [f32], bs: usize, m: usize) {
    if bs * m >= 16_384 {
        grad_gu
            .par_chunks_mut(2 * m)
            .zip(gu.par_chunks(2 * m))
            .zip(grad_out.par_chunks(m))
            .for_each(|((ggu, row), go)| {
                let (gate, up) = row.split_at(m);
                let (gg, gup) = ggu.split_at_mut(m);
                for k in 0..m {
                    let g = gate[k];
                    let sig = sigmoid(g);
                    let silu_g = g * sig;
                    let dsilu_g = sig * (1.0 + g * (1.0 - sig));
                    gg[k] = go[k] * up[k] * dsilu_g;
                    gup[k] = go[k] * silu_g;
                }
            });
    } else {
        for ((ggu, row), go) in grad_gu
            .chunks_mut(2 * m)
            .zip(gu.chunks(2 * m))
            .zip(grad_out.chunks(m))
        {
            let (gate, up) = row.split_at(m);
            let (gg, gup) = ggu.split_at_mut(m);
            for k in 0..m {
                let g = gate[k];
                let sig = sigmoid(g);
                let silu_g = g * sig;
                let dsilu_g = sig * (1.0 + g * (1.0 - sig));
                gg[k] = go[k] * up[k] * dsilu_g;
                gup[k] = go[k] * silu_g;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn split_qkv_to_head_major(
    qkv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    batch: usize,
    s: usize,
    h: usize,
    dh: usize,
) {
    let d = h * dh;
    for b in 0..batch {
        for t in 0..s {
            let src = &qkv[(b * s + t) * 3 * d..(b * s + t + 1) * 3 * d];
            for hi in 0..h {
                let dst_off = ((b * h + hi) * s + t) * dh;
                q[dst_off..dst_off + dh].copy_from_slice(&src[hi * dh..(hi + 1) * dh]);
                k[dst_off..dst_off + dh].copy_from_slice(&src[d + hi * dh..d + (hi + 1) * dh]);
                v[dst_off..dst_off + dh]
                    .copy_from_slice(&src[2 * d + hi * dh..2 * d + (hi + 1) * dh]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_qkv_from_head_major(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    qkv: &mut [f32],
    batch: usize,
    s: usize,
    h: usize,
    dh: usize,
) {
    let d = h * dh;
    for b in 0..batch {
        for t in 0..s {
            let dst = &mut qkv[(b * s + t) * 3 * d..(b * s + t + 1) * 3 * d];
            for hi in 0..h {
                let src_off = ((b * h + hi) * s + t) * dh;
                dst[hi * dh..(hi + 1) * dh].copy_from_slice(&q[src_off..src_off + dh]);
                dst[d + hi * dh..d + (hi + 1) * dh].copy_from_slice(&k[src_off..src_off + dh]);
                dst[2 * d + hi * dh..2 * d + (hi + 1) * dh]
                    .copy_from_slice(&v[src_off..src_off + dh]);
            }
        }
    }
}

fn merge_head_major(
    head_buf: &[f32],
    out: &mut [f32],
    batch: usize,
    s: usize,
    h: usize,
    dh: usize,
) {
    let d = h * dh;
    for b in 0..batch {
        for t in 0..s {
            let dst = &mut out[(b * s + t) * d..(b * s + t + 1) * d];
            for hi in 0..h {
                let src_off = ((b * h + hi) * s + t) * dh;
                dst[hi * dh..(hi + 1) * dh].copy_from_slice(&head_buf[src_off..src_off + dh]);
            }
        }
    }
}

fn split_single_to_head_major(
    src_flat: &[f32],
    head_buf: &mut [f32],
    batch: usize,
    s: usize,
    h: usize,
    dh: usize,
) {
    let d = h * dh;
    for b in 0..batch {
        for t in 0..s {
            let src = &src_flat[(b * s + t) * d..(b * s + t + 1) * d];
            for hi in 0..h {
                let dst_off = ((b * h + hi) * s + t) * dh;
                head_buf[dst_off..dst_off + dh].copy_from_slice(&src[hi * dh..(hi + 1) * dh]);
            }
        }
    }
}

fn rms_norm_unit_backward(
    u: &[f32],
    invs: &[f32],
    grad_u: &[f32],
    n_rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut grad_x = vec![0.0_f32; n_rows * dim];
    let inv_d = 1.0 / dim as f64;
    if n_rows * dim >= 16_384 {
        grad_x
            .par_chunks_mut(dim)
            .zip(u.par_chunks(dim))
            .zip(grad_u.par_chunks(dim))
            .zip(invs.par_iter())
            .for_each(|(((gx, ur), gur), &inv)| {
                let mut dot = 0.0_f64;
                for j in 0..dim {
                    dot += (gur[j] as f64) * (ur[j] as f64);
                }
                let coeff = (dot * inv_d) as f32;
                for j in 0..dim {
                    gx[j] = inv * (gur[j] - ur[j] * coeff);
                }
            });
    } else {
        for r in 0..n_rows {
            let ur = &u[r * dim..(r + 1) * dim];
            let gur = &grad_u[r * dim..(r + 1) * dim];
            let gx = &mut grad_x[r * dim..(r + 1) * dim];
            let inv = invs[r];
            let mut dot = 0.0_f64;
            for j in 0..dim {
                dot += (gur[j] as f64) * (ur[j] as f64);
            }
            let coeff = (dot * inv_d) as f32;
            for j in 0..dim {
                gx[j] = inv * (gur[j] - ur[j] * coeff);
            }
        }
    }
    grad_x
}

fn rms_norm_gamma_backward(
    x: &[f32],
    invs: &[f32],
    gamma: &[f32],
    grad_y: &[f32],
    n_rows: usize,
    grad_gamma: &mut [f32],
) -> Vec<f32> {
    let dim = gamma.len();
    debug_assert_eq!(x.len(), n_rows * dim);
    debug_assert_eq!(grad_y.len(), n_rows * dim);
    debug_assert_eq!(invs.len(), n_rows);
    debug_assert_eq!(grad_gamma.len(), dim);

    let mut grad_x = vec![0.0_f32; n_rows * dim];
    let inv_d = 1.0 / dim as f64;

    if n_rows * dim >= 16_384 {
        let local_gg: Vec<f32> = grad_x
            .par_chunks_mut(dim)
            .zip(x.par_chunks(dim))
            .zip(grad_y.par_chunks(dim))
            .zip(invs.par_iter())
            .fold(
                || vec![0.0_f32; dim],
                |mut gg, (((gx, xr), gyr), &inv)| {
                    let mut dot = 0.0_f64;
                    for j in 0..dim {
                        let u_j = xr[j] * inv;
                        let gy = gyr[j];
                        gg[j] += gy * u_j;
                        dot += (gy as f64) * (gamma[j] as f64) * (u_j as f64);
                    }
                    let coeff = (dot * inv_d) as f32;
                    for j in 0..dim {
                        let u_j = xr[j] * inv;
                        gx[j] = inv * (gyr[j] * gamma[j] - u_j * coeff);
                    }
                    gg
                },
            )
            .reduce(
                || vec![0.0_f32; dim],
                |mut a, b| {
                    for (av, &bv) in a.iter_mut().zip(b.iter()) {
                        *av += bv;
                    }
                    a
                },
            );
        for (gg, &lv) in grad_gamma.iter_mut().zip(local_gg.iter()) {
            *gg += lv;
        }
    } else {
        for r in 0..n_rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let gyr = &grad_y[r * dim..(r + 1) * dim];
            let gx = &mut grad_x[r * dim..(r + 1) * dim];
            let inv = invs[r];
            let mut dot = 0.0_f64;
            for j in 0..dim {
                let u_j = xr[j] * inv;
                let gy = gyr[j];
                grad_gamma[j] += gy * u_j;
                dot += (gy as f64) * (gamma[j] as f64) * (u_j as f64);
            }
            let coeff = (dot * inv_d) as f32;
            for j in 0..dim {
                let u_j = xr[j] * inv;
                gx[j] = inv * (gyr[j] * gamma[j] - u_j * coeff);
            }
        }
    }
    grad_x
}

#[allow(clippy::too_many_arguments)]
fn bidirectional_sdpa_backward(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    attn_w: &[f32],
    grad_out: &[f32],
    bh_total: usize,
    seq_len: usize,
    dh: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let inv_sqrt_dh = 1.0_f32 / (dh as f32).sqrt();
    let mut grad_q = vec![0.0_f32; bh_total * seq_len * dh];
    let mut grad_k = vec![0.0_f32; bh_total * seq_len * dh];
    let mut grad_v = vec![0.0_f32; bh_total * seq_len * dh];

    grad_q
        .par_chunks_mut(seq_len * dh)
        .zip(grad_k.par_chunks_mut(seq_len * dh))
        .zip(grad_v.par_chunks_mut(seq_len * dh))
        .enumerate()
        .for_each(|(bh, ((gq, gk), gv))| {
            let q = &q_h[bh * seq_len * dh..(bh + 1) * seq_len * dh];
            let k = &k_h[bh * seq_len * dh..(bh + 1) * seq_len * dh];
            let v = &v_h[bh * seq_len * dh..(bh + 1) * seq_len * dh];
            let aw = &attn_w[bh * seq_len * seq_len..(bh + 1) * seq_len * seq_len];
            let go = &grad_out[bh * seq_len * dh..(bh + 1) * seq_len * dh];

            sgemm_atrans_b(seq_len, dh, seq_len, 1.0, aw, go, 0.0, gv);

            let mut grad_scores = vec![0.0_f32; seq_len * seq_len];
            sgemm_a_btrans(seq_len, seq_len, dh, go, v, &mut grad_scores);

            for t in 0..seq_len {
                let aw_row = &aw[t * seq_len..(t + 1) * seq_len];
                let gs_row = &mut grad_scores[t * seq_len..(t + 1) * seq_len];
                let mut dot = 0.0_f64;
                for j in 0..seq_len {
                    dot += (gs_row[j] as f64) * (aw_row[j] as f64);
                }
                let dot_f = dot as f32;
                for j in 0..seq_len {
                    gs_row[j] = aw_row[j] * (gs_row[j] - dot_f) * inv_sqrt_dh;
                }
            }

            sgemm_row_major(
                seq_len,
                dh,
                seq_len,
                1.0,
                &grad_scores,
                seq_len,
                k,
                dh,
                0.0,
                gq,
                dh,
            );
            sgemm_atrans_b(seq_len, dh, seq_len, 1.0, &grad_scores, q, 0.0, gk);
        });

    (grad_q, grad_k, grad_v)
}

// ============================================================================
// 6. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::meanflow::compute_forward_directional_jvp;

    /// Perturb AdaLN-Zero / zero-initialized weights so EVERY parameter receives a
    /// non-zero analytical gradient on step 0 for finite-difference verification.
    fn init_nonzero_video3d(cfg: FlowVideo3dConfig, seed: u64) -> FlowVideoTransformer3d {
        let mut model = FlowVideoTransformer3d::from_config(cfg).unwrap();
        model.init_weights(seed);
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A);
        let fill = |buf: &mut [f32], rng: &mut rand::rngs::StdRng, scale: f32| {
            for v in buf.iter_mut() {
                *v = rng.gen_range(-scale..scale);
            }
        };
        fill(&mut model.shared_adaln.weight, &mut rng, 0.25);
        fill(model.shared_adaln.bias.as_mut().unwrap(), &mut rng, 0.25);
        fill(&mut model.final_adaln.weight, &mut rng, 0.25);
        fill(model.final_adaln.bias.as_mut().unwrap(), &mut rng, 0.25);
        fill(&mut model.patch_out.weight, &mut rng, 0.25);
        fill(model.patch_out.bias.as_mut().unwrap(), &mut rng, 0.25);
        fill(model.patch_in.bias.as_mut().unwrap(), &mut rng, 0.15);
        fill(model.text_in.bias.as_mut().unwrap(), &mut rng, 0.15);
        fill(model.pooled_in.bias.as_mut().unwrap(), &mut rng, 0.15);
        fill(model.t_mlp1.bias.as_mut().unwrap(), &mut rng, 0.15);
        fill(model.t_mlp2.bias.as_mut().unwrap(), &mut rng, 0.15);
        for blk in &mut model.blocks {
            fill(&mut blk.adaln_bias, &mut rng, 0.25);
            for g in &mut blk.q_norm.gamma {
                *g = rng.gen_range(0.7..1.3);
            }
            for g in &mut blk.k_norm.gamma {
                *g = rng.gen_range(0.7..1.3);
            }
        }
        for g in &mut model.text_in_norm.gamma {
            *g = rng.gen_range(0.7..1.3);
        }
        model
    }

    #[test]
    fn test_video3d_patchify_unpatchify_and_3d_rope_exact() {
        // 1. Validate preset configs including Wan 16-channel pilot config.
        let pilot = FlowVideo3dConfig::pilot_wan_vae3d_config();
        pilot.validate().unwrap();
        assert_eq!(pilot.latent_channels, 16);
        assert_eq!(pilot.patch_dim(), 64);
        assert_eq!(pilot.num_video_tokens(), 4 * 8 * 8);

        // Verify Wan's exact (44, 42, 42) 3D RoPE split at head_dim = 128 and general even head_dims.
        assert_eq!(rope_3d_axis_dims(128), (44, 42, 42));
        for &dh in &[6usize, 8, 12, 16, 24, 32, 64, 128] {
            let (dt, dy, dx) = rope_3d_axis_dims(dh);
            assert!(dt >= 2 && dy >= 2 && dx >= 2);
            assert_eq!(dt % 2, 0);
            assert_eq!(dy % 2, 0);
            assert_eq!(dx % 2, 0);
            assert_eq!(dy, dx, "spatial RoPE axes must be symmetric for dh={dh}");
            assert_eq!(dt + dy + dx, dh);
        }

        // 2. Exact bit-for-bit patchify <-> unpatchify roundtrip across multiple tubelet shapes.
        for &(pt, ph, pw) in &[(1usize, 1usize, 1usize), (1, 2, 2), (2, 2, 2)] {
            let mut cfg = FlowVideo3dConfig::tiny_test_config();
            cfg.latent_t = 4;
            cfg.latent_h = 4;
            cfg.latent_w = 4;
            cfg.patch_t = pt;
            cfg.patch_h = ph;
            cfg.patch_w = pw;
            cfg.validate().unwrap();

            let batch = 2;
            let n = batch * cfg.latent_channels * cfg.latent_t * cfg.latent_h * cfg.latent_w;
            let orig: Vec<f32> = (0..n).map(|i| (i as f32) * 0.0625 - 4.0).collect();
            let patches = patchify_video_3d(&cfg, &orig, batch).unwrap();
            assert_eq!(patches.len(), batch * cfg.num_video_tokens() * cfg.patch_dim());
            let recon = unpatchify_video_3d(&cfg, &patches, batch).unwrap();
            assert_eq!(orig, recon, "3D patchify/unpatchify failed for ({pt},{ph},{pw})");
        }

        // 3. Exact 3D axial RoPE properties: text (0,0,0) identity, norm preservation,
        //    transpose-orthogonality, and exact 3D relative-position inner product invariance.
        let mut cfg = FlowVideo3dConfig::tiny_test_config();
        cfg.latent_t = 3;
        cfg.latent_h = 6;
        cfg.latent_w = 6;
        cfg.patch_t = 1;
        cfg.patch_h = 2;
        cfg.patch_w = 2; // grid (3, 3, 3)
        cfg.hidden_size = 24;
        cfg.num_heads = 2; // head_dim = 12 -> (4, 4, 4)
        cfg.validate().unwrap();

        let l_text = 3;
        let dh = cfg.head_dim();
        let s = l_text + cfg.num_video_tokens();
        let (cos, sin) = compute_rope_3d_tables(&cfg, l_text);
        assert_eq!(cos.len(), s * dh);
        assert_eq!(sin.len(), s * dh);

        // Text tokens at (0, 0, 0) must be exact identity rotation.
        for pos in 0..l_text {
            for k in 0..dh {
                assert!((cos[pos * dh + k] - 1.0).abs() < 1e-7);
                assert!(sin[pos * dh + k].abs() < 1e-7);
            }
        }

        // Apply 3D RoPE to random q, k vectors replicated at every sequence position.
        let mut rng = rand::rngs::StdRng::seed_from_u64(314159);
        let q0: Vec<f32> = (0..dh).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let k0: Vec<f32> = (0..dh).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let mut q_seq = vec![0.0_f32; s * dh];
        let mut k_seq = vec![0.0_f32; s * dh];
        for pos in 0..s {
            q_seq[pos * dh..(pos + 1) * dh].copy_from_slice(&q0);
            k_seq[pos * dh..(pos + 1) * dh].copy_from_slice(&k0);
        }
        let q_orig = q_seq.clone();
        apply_rope_head_major_inplace(&mut q_seq, &cos, &sin, 1, s, dh);
        apply_rope_head_major_inplace(&mut k_seq, &cos, &sin, 1, s, dh);

        // Exact norm preservation at every token position.
        let norm0: f32 = q0.iter().map(|v| v * v).sum::<f32>().sqrt();
        for pos in 0..s {
            let n_pos: f32 = q_seq[pos * dh..(pos + 1) * dh]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            assert!((n_pos - norm0).abs() < 1e-5, "RoPE broke norm at pos {pos}");
        }

        // Exact 3D relative-position equivariance:
        // <R(t1,y1,x1) q0, R(t2,y2,x2) k0> == <R(t1+1,y1+1,x1+1) q0, R(t2+1,y2+1,x2+1) k0>.
        let tok_pos = |t: usize, y: usize, x: usize| l_text + (t * 3 + y) * 3 + x;
        let dot_at = |p1: usize, p2: usize| -> f32 {
            q_seq[p1 * dh..(p1 + 1) * dh]
                .iter()
                .zip(k_seq[p2 * dh..(p2 + 1) * dh].iter())
                .map(|(a, b)| a * b)
                .sum()
        };
        let ip_a = dot_at(tok_pos(0, 0, 1), tok_pos(1, 1, 0));
        let ip_b = dot_at(tok_pos(1, 1, 2), tok_pos(2, 2, 1));
        assert!(
            (ip_a - ip_b).abs() < 1e-5,
            "3D RoPE violated relative-displacement equivariance: {ip_a} vs {ip_b}"
        );

        // Distinct coordinates must produce distinct inner products.
        let ip_diff = dot_at(tok_pos(0, 0, 0), tok_pos(2, 1, 2));
        assert!((ip_a - ip_diff).abs() > 1e-3);

        // Exact inverse via backward RoPE.
        let mut q_round = q_seq.clone();
        apply_rope_head_major_backward_inplace(&mut q_round, &cos, &sin, 1, s, dh);
        let max_inv_err = q_round
            .iter()
            .zip(q_orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_inv_err < 1e-5, "RoPE inverse err = {max_inv_err}");
    }

    #[test]
    fn test_video3d_central_finite_difference_gradients_swiglu_and_port_hamiltonian() {
        let variants = [
            ("SwiGlu", ExoticMlpType::SwiGlu),
            (
                "PortHamiltonian",
                ExoticMlpType::PortHamiltonian {
                    num_layers: 2,
                    skew_rank: 4,
                    diss_rank: 4,
                    dt: 0.15,
                },
            ),
        ];

        for (label, mlp_type) in variants {
            let mut cfg = FlowVideo3dConfig::tiny_test_config();
            cfg.mlp_type = mlp_type;
            let mut model = init_nonzero_video3d(cfg.clone(), 1337);

            let batch = 2;
            let l_text = 2;
            let n_vid = cfg.num_video_tokens();
            let pd = cfg.patch_dim();
            let td = cfg.text_dim;

            let mut rng = rand::rngs::StdRng::seed_from_u64(4242);
            let x_patches: Vec<f32> = (0..batch * n_vid * pd)
                .map(|_| rng.gen_range(-0.8..0.8))
                .collect();
            let v_target: Vec<f32> = (0..batch * n_vid * pd)
                .map(|_| rng.gen_range(-0.8..0.8))
                .collect();
            let text_cond: Vec<f32> = (0..batch * l_text * td)
                .map(|_| rng.gen_range(-0.8..0.8))
                .collect();
            let pooled_cond: Vec<f32> = (0..batch * td)
                .map(|_| rng.gen_range(-0.8..0.8))
                .collect();
            let timesteps = vec![0.23_f32, 0.77_f32];
            // Mixed drop mask exercises BOTH conditioned and null embedding gradient paths.
            let drop_mask = vec![false, true];

            let cache = model
                .forward_train(
                    &x_patches,
                    &timesteps,
                    &text_cond,
                    &pooled_cond,
                    &drop_mask,
                    batch,
                    l_text,
                )
                .unwrap();
            let (_loss, grad) = model
                .backward_mse(
                    &cache,
                    &x_patches,
                    &text_cond,
                    &pooled_cond,
                    &drop_mask,
                    &v_target,
                )
                .unwrap();

            let eval_loss = |m: &FlowVideoTransformer3d| -> f64 {
                let v = m
                    .forward(
                        &x_patches,
                        &timesteps,
                        &text_cond,
                        &pooled_cond,
                        &drop_mask,
                        batch,
                        l_text,
                    )
                    .unwrap();
                v.iter()
                    .zip(v_target.iter())
                    .map(|(&p, &t)| ((p - t) as f64).powi(2))
                    .sum::<f64>()
                    / (v.len() as f64)
            };

            let eps = 1e-3_f32;
            macro_rules! check_param {
                ($name:expr, $param:expr, $analyt:expr) => {{
                    let len = $param.len();
                    let step = (len / 4).max(1);
                    let mut max_mag = 0.0_f64;
                    for idx in (0..len).step_by(step).take(5) {
                        let orig = $param[idx];
                        $param[idx] = orig + eps;
                        let lp = eval_loss(&model);
                        $param[idx] = orig - eps;
                        let lm = eval_loss(&model);
                        $param[idx] = orig;

                        let num = (lp - lm) / (2.0 * eps as f64);
                        let ana = $analyt[idx] as f64;
                        let abs_err = (num - ana).abs();
                        max_mag = max_mag.max(ana.abs());
                        assert!(
                            abs_err < 2e-3,
                            "[{label}] grad mismatch in {}[{idx}]: ana={ana:.6}, num={num:.6}, abs={abs_err:.6}",
                            $name
                        );
                    }
                    assert!(
                        max_mag > 1e-6,
                        "[{label}] parameter {} received near-zero gradient ({max_mag:.3e})",
                        $name
                    );
                }};
            }

            check_param!("patch_in.weight", model.patch_in.weight, grad.patch_in.weight);
            check_param!("patch_in.bias", model.patch_in.bias.as_mut().unwrap(), grad.patch_in.bias.as_ref().unwrap());
            check_param!("text_in.weight", model.text_in.weight, grad.text_in.weight);
            check_param!("text_in.bias", model.text_in.bias.as_mut().unwrap(), grad.text_in.bias.as_ref().unwrap());
            check_param!("text_in_norm.gamma", model.text_in_norm.gamma, grad.text_in_norm_gamma);
            check_param!("null_text_embed", model.null_text_embed, grad.null_text_embed);
            check_param!("pooled_in.weight", model.pooled_in.weight, grad.pooled_in.weight);
            check_param!("pooled_in.bias", model.pooled_in.bias.as_mut().unwrap(), grad.pooled_in.bias.as_ref().unwrap());
            check_param!("null_pooled_embed", model.null_pooled_embed, grad.null_pooled_embed);
            check_param!("t_mlp1.weight", model.t_mlp1.weight, grad.t_mlp1.weight);
            check_param!("t_mlp1.bias", model.t_mlp1.bias.as_mut().unwrap(), grad.t_mlp1.bias.as_ref().unwrap());
            check_param!("t_mlp2.weight", model.t_mlp2.weight, grad.t_mlp2.weight);
            check_param!("t_mlp2.bias", model.t_mlp2.bias.as_mut().unwrap(), grad.t_mlp2.bias.as_ref().unwrap());
            check_param!("shared_adaln.weight", model.shared_adaln.weight, grad.shared_adaln.weight);
            check_param!("shared_adaln.bias", model.shared_adaln.bias.as_mut().unwrap(), grad.shared_adaln.bias.as_ref().unwrap());
            check_param!("final_adaln.weight", model.final_adaln.weight, grad.final_adaln.weight);
            check_param!("final_adaln.bias", model.final_adaln.bias.as_mut().unwrap(), grad.final_adaln.bias.as_ref().unwrap());
            check_param!("patch_out.weight", model.patch_out.weight, grad.patch_out.weight);
            check_param!("patch_out.bias", model.patch_out.bias.as_mut().unwrap(), grad.patch_out.bias.as_ref().unwrap());

            for l in 0..cfg.num_layers {
                check_param!(format!("blk[{l}].adaln_bias"), model.blocks[l].adaln_bias, grad.blocks[l].adaln_bias);
                check_param!(format!("blk[{l}].qkv_proj.weight"), model.blocks[l].qkv_proj.weight, grad.blocks[l].qkv_proj.weight);
                check_param!(format!("blk[{l}].q_norm.gamma"), model.blocks[l].q_norm.gamma, grad.blocks[l].q_norm_gamma);
                check_param!(format!("blk[{l}].k_norm.gamma"), model.blocks[l].k_norm.gamma, grad.blocks[l].k_norm_gamma);
                check_param!(format!("blk[{l}].o_proj.weight"), model.blocks[l].o_proj.weight, grad.blocks[l].o_proj.weight);

                if model.blocks[l].ph_mlp.is_some() {
                    let ph_len = model.blocks[l].ph_mlp.as_ref().unwrap().blocks.len();
                    for pb_idx in 0..ph_len {
                        check_param!(
                            format!("blk[{l}].ph[{pb_idx}].u_j"),
                            model.blocks[l].ph_mlp.as_mut().unwrap().blocks[pb_idx].u_j,
                            grad.blocks[l].ph_mlp.as_ref().unwrap()[pb_idx].d_u_j
                        );
                        check_param!(
                            format!("blk[{l}].ph[{pb_idx}].v_j"),
                            model.blocks[l].ph_mlp.as_mut().unwrap().blocks[pb_idx].v_j,
                            grad.blocks[l].ph_mlp.as_ref().unwrap()[pb_idx].d_v_j
                        );
                        check_param!(
                            format!("blk[{l}].ph[{pb_idx}].l_r"),
                            model.blocks[l].ph_mlp.as_mut().unwrap().blocks[pb_idx].l_r,
                            grad.blocks[l].ph_mlp.as_ref().unwrap()[pb_idx].d_l_r
                        );
                        check_param!(
                            format!("blk[{l}].ph[{pb_idx}].h_raw"),
                            model.blocks[l].ph_mlp.as_mut().unwrap().blocks[pb_idx].h_raw,
                            grad.blocks[l].ph_mlp.as_ref().unwrap()[pb_idx].d_h_raw
                        );
                        check_param!(
                            format!("blk[{l}].ph[{pb_idx}].alpha"),
                            model.blocks[l].ph_mlp.as_mut().unwrap().blocks[pb_idx].alpha,
                            grad.blocks[l].ph_mlp.as_ref().unwrap()[pb_idx].d_alpha
                        );
                    }
                } else {
                    check_param!(format!("blk[{l}].mlp_gu.weight"), model.blocks[l].mlp_gu.weight, grad.blocks[l].mlp_gu.weight);
                    check_param!(format!("blk[{l}].mlp_down.weight"), model.blocks[l].mlp_down.weight, grad.blocks[l].mlp_down.weight);
                }
            }
        }

        // Also verify exact analytical gradient of the 1-Hodge spatial curl-free regularizer!
        let cfg = FlowVideo3dConfig::tiny_test_config();
        let mut rng = rand::rngs::StdRng::seed_from_u64(9001);
        let mut u: Vec<f32> = (0..cfg.num_video_tokens() * cfg.patch_dim())
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();
        let (h_loss, h_grad) = hodge_curl_free_loss_and_grad_video3d(&cfg, &u, 1, 200, 1e-12).unwrap();
        assert!(h_loss > 1e-4, "random spatial field should have non-zero curl energy");
        let eps = 1e-3_f32;
        for idx in (0..u.len()).step_by(7).take(12) {
            let orig = u[idx];
            u[idx] = orig + eps;
            let (lp, _) = hodge_curl_free_loss_and_grad_video3d(&cfg, &u, 1, 200, 1e-12).unwrap();
            u[idx] = orig - eps;
            let (lm, _) = hodge_curl_free_loss_and_grad_video3d(&cfg, &u, 1, 200, 1e-12).unwrap();
            u[idx] = orig;
            let num = (lp - lm) as f64 / (2.0 * eps as f64);
            let ana = h_grad[idx] as f64;
            assert!(
                (num - ana).abs() < 2e-4,
                "1-Hodge grad mismatch at [{idx}]: ana={ana:.6}, num={num:.6}"
            );
        }
    }

    #[test]
    fn test_video3d_start_anchored_meanflow_train_and_1step_2step_sample() {
        let cfg = FlowVideo3dConfig::tiny_test_config();
        let mut model = FlowVideoTransformer3d::from_config(cfg.clone()).unwrap();
        model.init_weights(777);

        let batch = 3;
        let l_text = 2;
        let n_vid = cfg.num_video_tokens();
        let pd = cfg.patch_dim();
        let td = cfg.text_dim;

        let mut rng = rand::rngs::StdRng::seed_from_u64(2026);
        let x1_clean: Vec<f32> = (0..batch * n_vid * pd)
            .map(|i| {
                let b = i / (n_vid * pd);
                let local = i % (n_vid * pd);
                2.5_f32 * ((local as f32) * 0.27 + (b as f32) * 0.4).sin() + 1.2_f32
            })
            .collect();
        let text_cond: Vec<f32> = (0..batch * l_text * td)
            .map(|_| rng.gen_range(-0.5..0.5))
            .collect();
        let pooled_cond: Vec<f32> = (0..batch * td)
            .map(|_| rng.gen_range(-0.5..0.5))
            .collect();
        let drop_mask = vec![false, false, true];

        // Fit optional 1-step Brenier ICNN latent OT pre-coupler on paired noise -> clean latents.
        let mut brenier = Video3dBrenierCoupler::new(&cfg, 16, 2, false, 555).unwrap();
        let x0_fit = sample_standard_normal(x1_clean.len(), &mut rng);
        let (init_ot_mse, final_ot_mse) = brenier
            .fit_from_paired_latents(&cfg, &x0_fit, &x1_clean, batch, 0.1, 2e-2, 40)
            .unwrap();
        assert!(
            final_ot_mse < init_ot_mse,
            "Brenier coupler OT MSE should decrease: {init_ot_mse:.4} -> {final_ot_mse:.4}"
        );

        let mut opt = Video3dAdamW::new(
            &model,
            FlowAdamWConfig {
                lr: 1.5e-2,
                weight_decay: 0.0,
                clip_norm: 2.0,
                ..FlowAdamWConfig::default()
            },
        );
        let mut grad = Video3dGrads::zeros_for(&model);
        let mf_cfg = MeanFlowConfig {
            flow_ratio: 0.35,
            jvp_eps: 1e-3,
            adaptive_p: 0.25,
            adaptive_c: 1e-2,
            jvp_clip: 5.0,
            anchor: MeanFlowAnchor::ForwardStart,
            ..MeanFlowConfig::default()
        };
        let options = Video3dMeanFlowOptions {
            sinkhorn_ot_eps: 0.1,
            hodge_curl_weight: 0.25,
            hodge_cg_iters: 128,
            hodge_cg_tol: 1e-10,
            span_lr: 0.0,
        };
        let input = Video3dBatchInput {
            x1_clean: &x1_clean,
            text_cond: &text_cond,
            pooled_cond: &pooled_cond,
            drop_mask: &drop_mask,
            batch,
            l_text,
        };

        // Fixed deterministic evaluation probe at t = 0.5 before vs after MeanFlow training.
        let probe_ts = vec![0.5_f32; batch];
        let x0_eval = brenier.couple_noise_patches(&cfg, &x0_fit, batch).unwrap();
        let (x_eval, v_eval_tgt) =
            build_rectified_flow_targets(&x1_clean, &x0_eval, &probe_ts, batch);
        let eval_probe_mse = |m: &FlowVideoTransformer3d| -> f32 {
            let pred = m
                .forward(
                    &x_eval,
                    &probe_ts,
                    &text_cond,
                    &pooled_cond,
                    &drop_mask,
                    batch,
                    l_text,
                )
                .unwrap();
            let sq: f64 = pred
                .iter()
                .zip(v_eval_tgt.iter())
                .map(|(&p, &t)| ((p - t) as f64).powi(2))
                .sum();
            (sq / (pred.len() as f64)) as f32
        };
        let probe_mse_before = eval_probe_mse(&model);

        // Run Start-Anchored Forward MeanFlow training steps with Log-Sinkhorn OT + 1-Hodge curl reg!
        let mut early_mse = 0.0_f32;
        let mut late_mse = 0.0_f32;
        let mut saw_positive_hodge = false;
        let total_steps = 48;
        for step in 0..total_steps {
            let m = video3d_meanflow_train_step(
                &mut model,
                &mut opt,
                &mut grad,
                &input,
                &mf_cfg,
                &options,
                None,
                Some(&brenier),
                &mut rng,
            )
            .unwrap();
            assert!(m.meanflow.loss.is_finite());
            assert!(m.meanflow.raw_mse.is_finite());
            assert!(m.hodge_curl_loss.is_finite() && m.hodge_curl_loss >= 0.0);
            assert!(m.total_loss.is_finite());
            assert!(m.grad_norm.is_finite());
            if m.hodge_curl_loss > 1e-6 {
                saw_positive_hodge = true;
            }
            if step < 4 {
                early_mse += m.meanflow.raw_mse;
            }
            if step >= total_steps - 4 {
                late_mse += m.meanflow.raw_mse;
            }
        }
        let probe_mse_after = eval_probe_mse(&model);
        assert!(
            saw_positive_hodge,
            "1-Hodge curl-free regularizer should activate once model velocities are non-zero"
        );
        assert!(
            late_mse < early_mse * 0.75,
            "Start-Anchored Forward MeanFlow raw MSE should drop substantially: early={:.4} -> late={:.4}",
            early_mse / 4.0,
            late_mse / 4.0
        );
        assert!(
            probe_mse_after < probe_mse_before * 0.65,
            "Fixed-probe MeanFlow velocity MSE should drop substantially: before={probe_mse_before:.4} -> after={probe_mse_after:.4}"
        );

        // Verify Video3dMeanFlowWrapper works directly with compute_forward_directional_jvp.
        let wrapper = Video3dMeanFlowWrapper {
            model: &model,
            text_cond: &text_cond[..l_text * td],
            pooled_cond: &pooled_cond[..td],
            drop_cond: false,
            l_text,
            span_adapter: None,
            anchor: MeanFlowAnchor::ForwardStart,
        };
        let jvp = compute_forward_directional_jvp(
            &wrapper,
            &x1_clean[..n_vid * pd],
            &x0_fit[..n_vid * pd],
            0.25,
            0.85,
            1e-3,
        );
        assert_eq!(jvp.len(), n_vid * pd);
        assert!(jvp.iter().all(|v| v.is_finite()));

        // Verify true 1-NFE, 2-NFE (with CFG), and 4-step semigroup sampling.
        let expected_vol_len = cfg.latent_channels * cfg.latent_t * cfg.latent_h * cfg.latent_w;
        let lat_1nfe = sample_video3d_meanflow_latents(
            &model,
            &text_cond[..l_text * td],
            &pooled_cond[..td],
            l_text,
            &Video3dSampleConfig::one_step(99),
            None,
            Some(&brenier),
        )
        .unwrap();
        let lat_1nfe_repeat = sample_video3d_meanflow_latents(
            &model,
            &text_cond[..l_text * td],
            &pooled_cond[..td],
            l_text,
            &Video3dSampleConfig::one_step(99),
            None,
            Some(&brenier),
        )
        .unwrap();
        assert_eq!(lat_1nfe.len(), expected_vol_len);
        assert!(lat_1nfe.iter().all(|v| v.is_finite()));
        assert_eq!(lat_1nfe, lat_1nfe_repeat, "1-NFE sampling must be deterministic");

        let lat_2nfe_cfg = sample_video3d_meanflow_latents(
            &model,
            &text_cond[..l_text * td],
            &pooled_cond[..td],
            l_text,
            &Video3dSampleConfig::two_step(99, 2.5),
            None,
            Some(&brenier),
        )
        .unwrap();
        assert_eq!(lat_2nfe_cfg.len(), expected_vol_len);
        assert!(lat_2nfe_cfg.iter().all(|v| v.is_finite()));
        let diff_1_2: f32 = lat_1nfe
            .iter()
            .zip(lat_2nfe_cfg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff_1_2 > 1e-4, "1-NFE vs 2-NFE+CFG samples should differ");

        let log_det = brenier
            .monge_ampere_log_det(&lat_1nfe, cfg.latent_channels, cfg.latent_t, cfg.latent_h, cfg.latent_w)
            .unwrap();
        assert!(log_det.is_finite());
    }

    #[test]
    fn test_video3d_decode_bridge_with_tiny_vae3d() {
        // Construct a tiny Wan 2.2-shaped 3D causal VAE matching klearu-diffusion::vae3d.
        let vae_cfg = WanVaeConfig::from_json(
            r#"{
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": 4,
                "dim_mult": [1, 2, 4, 4],
                "num_res_blocks": 1,
                "attn_scales": [],
                "temperal_downsample": [false, true, true],
                "in_channels": 12,
                "out_channels": 12,
                "patch_size": 2,
                "is_residual": true,
                "latents_mean": [0.0, 0.0, 0.0, 0.0],
                "latents_std": [1.0, 1.0, 1.0, 1.0]
            }"#,
        )
        .unwrap();
        let mut vae = WanVae::new(vae_cfg);

        // Seed tiny deterministic weights so decoded RGB video frames are non-trivial.
        let seed_slice = |buf: &mut [f32], phase: f32, scale: f32| {
            for (i, v) in buf.iter_mut().enumerate() {
                *v = ((i as f32 * 0.37 + phase).sin()) * scale;
            }
        };
        seed_slice(&mut vae.post_quant_conv.weight, 0.1, 0.25);
        seed_slice(&mut vae.decoder.conv_in.weight, 0.5, 0.15);
        seed_slice(&mut vae.decoder.conv_out.weight, 0.9, 0.2);
        if let Some(ref mut b) = vae.decoder.conv_out.bias {
            seed_slice(b, 1.3, 0.1);
        }

        // Match FlowVideoTransformer3d directly to tiny WanVae's [4, 2, 2, 2] latent volume.
        let mut cfg = FlowVideo3dConfig::tiny_test_config();
        cfg.latent_channels = 4;
        cfg.latent_t = 2; // decodes to 1 + 4 * (2 - 1) = 5 RGB frames!
        cfg.latent_h = 2; // decodes to 2 * 16 = 32 px!
        cfg.latent_w = 2; // decodes to 2 * 16 = 32 px!
        cfg.patch_t = 1;
        cfg.patch_h = 1;
        cfg.patch_w = 1;
        let model = init_nonzero_video3d(cfg.clone(), 4242);

        let l_text = 2;
        let text_cond = vec![0.25_f32; l_text * cfg.text_dim];
        let pooled_cond = vec![-0.15_f32; cfg.text_dim];

        // End-to-end: FlowVideoTransformer3d -> sample_video3d_meanflow_latents (1-NFE) -> WanVae::decode!
        let latents = sample_video3d_meanflow_latents(
            &model,
            &text_cond,
            &pooled_cond,
            l_text,
            &Video3dSampleConfig::one_step(123),
            None,
            None,
        )
        .unwrap();
        assert_eq!(latents.len(), 4 * 2 * 2 * 2);

        let video = decode_video3d_latents_with_vae3d(&vae, &latents, 4, 2, 2, 2).unwrap();
        assert_eq!(video.channels, 3);
        assert_eq!(video.num_frames, 5);
        assert_eq!(video.height, 32);
        assert_eq!(video.width, 32);
        assert_eq!(video.rgb_cthw.len(), 3 * 5 * 32 * 32);
        assert!(video.rgb_cthw.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        let max_abs = video
            .rgb_cthw
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        assert!(max_abs > 1e-4, "decoded RGB video should be non-zero");

        let frames_u8 = video.to_u8_rgb_frames();
        assert_eq!(frames_u8.len(), 5);
        assert!(frames_u8.iter().all(|f| f.len() == 32 * 32 * 3));

        // Verify exact validation errors for channel mismatch, length mismatch, and NaN latents.
        assert!(decode_video3d_latents_with_vae3d(&vae, &latents, 3, 2, 2, 2).is_err());
        assert!(decode_video3d_latents_with_vae3d(&vae, &latents[..8], 4, 2, 2, 2).is_err());
        let mut bad_latents = latents.clone();
        bad_latents[0] = f32::NAN;
        assert!(decode_video3d_latents_with_vae3d(&vae, &bad_latents, 4, 2, 2, 2).is_err());
    }
}
