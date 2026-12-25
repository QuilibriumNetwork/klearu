//! Batched forward cache, analytical backward pass, and Rectified-Flow
//! training step for [`FlowImageTransformer`].
//!
//! Objective (Rectified Flow / Flow Matching):
//!   - Sample `u ~ N(0, 1)`, `t = sigmoid(u)` (logit-normal, clamped to `[1e-4, 1-1e-4]`)
//!   - Sample Gaussian noise `x_0 ~ N(0, I)` of shape `[B * N_img, patch_dim]`
//!   - Linear interpolation: `x_t = (1 - t) * x_0 + t * x_1`
//!   - Target velocity:      `v*  = x_1 - x_0`
//!   - Loss:                 `L   = mean((v_pred(x_t, t, cond) - v*)^2)`
//!
//! Every matrix multiply operates on full batched matrices `[B * S, d]` via
//! BLAS (`sgemm_a_btrans`, `sgemm_atrans_b`, `sgemm_row_major`), and
//! attention / norms / activations parallelize across `B * H` heads or rows
//! via Rayon.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_atrans_b, sgemm_row_major};
use rand::Rng;
use rayon::prelude::*;

use crate::error::{ImageGenError, Result};
use crate::flow::model::{
    apply_rope_head_major_backward_inplace, apply_rope_head_major_inplace,
    bidirectional_sdpa_forward, rms_norm_gamma_forward, rms_norm_unit_forward, sigmoid, silu,
    sinusoidal_timesteps, ExoticMlpType, FlowImageTransformer, FlowLinear,
};
use crate::flow::optim::{FlowAdamW, FlowEma, FlowGradients, FlowLinearGrad};
use crate::jepa::{LogSinkhornBridge, SigRegEtfConfig, SigRegEtfLoss, SinkhornConfig};
use crate::port_hamiltonian::PortHamiltonianCache;
use crate::sparse_attention::{
    tropical_bidirectional_attention_backward, tropical_bidirectional_attention_forward,
    TropicalBidirectionalOut,
};

/// Configuration for optional auxiliary SOTA training regularizers applied
/// during Rectified-Flow backpropagation.
///
/// All fields default to disabled (`0.0` / `None`), preserving 100% identical
/// backward-compatible behavior with standard Rectified-Flow MSE training.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FlowAuxConfig {
    /// Weight on SIGReg-ETF isotropic Gaussianity regularization applied to
    /// final target-token hidden states before `final_adaln` (`0.0` = disabled).
    pub sigreg_weight: f32,
    /// Weight on REPA (Representation Alignment) cosine-similarity loss applied
    /// at `repa_layer` (`0.0` = disabled).
    pub repa_weight: f32,
    /// 0-indexed transformer block whose output target-token hidden states are
    /// aligned against `repa_targets` (`None` defaults to `num_layers / 2`).
    pub repa_layer: Option<usize>,
}

/// Scalar loss breakdown returned by [`flow_backward_with_aux`] and
/// [`flow_train_step_with_aux`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FlowAuxMetrics {
    pub mse_loss: f32,
    pub sigreg_loss: f32,
    pub repa_loss: f32,
    pub total_loss: f32,
}

/// Batched inputs for one Rectified-Flow training step.
pub struct FlowBatchInput<'a> {
    /// Clean patchified target latents `x_1`, shape `[batch * N_img, patch_dim]`.
    pub x1_clean: &'a [f32],
    /// Pretrained text conditioning tokens, shape `[batch * l_text, text_dim]`.
    pub text_cond: &'a [f32],
    /// Global pooled text conditioning vectors, shape `[batch, text_dim]`.
    pub pooled_cond: &'a [f32],
    /// Per-example CFG conditioning dropout mask (`true` → use learned null embeddings), shape `[batch]`.
    pub drop_mask: &'a [bool],
    /// Optional clean/marked-up in-context reference image patches, shape `[batch * N_img, patch_dim]`.
    pub ref_latents: Option<&'a [f32]>,
    /// Batch size `B`.
    pub batch: usize,
    /// Number of text conditioning tokens per example `L_t`.
    pub l_text: usize,
}

/// Cached per-block activations saved by [`flow_forward_train`] for [`flow_backward`].
pub struct FlowBlockCache {
    pub u1: Vec<f32>,           // [B*S, d]
    pub inv1: Vec<f32>,         // [B*S]
    pub h1: Vec<f32>,           // [B*S, d] (post optional Compact WY rotation X Q)
    pub q_pre_norm: Vec<f32>,   // [B*H, S, dh]
    pub q_norm_invs: Vec<f32>,  // [B*H*S]
    pub k_pre_norm: Vec<f32>,   // [B*H, S, dh]
    pub k_norm_invs: Vec<f32>,  // [B*H*S]
    pub q_rot: Vec<f32>,        // [B*H, S, dh]
    pub k_rot: Vec<f32>,        // [B*H, S, dh]
    pub v_h: Vec<f32>,          // [B*H, S, dh]
    pub attn_w: Vec<f32>,       // [B*H, S, S] (empty when tropical_attn is Some)
    pub tropical_attn: Option<TropicalBidirectionalOut>,
    pub attn_pre_o: Vec<f32>,   // [B*S, d]
    pub cayley_in: Vec<f32>,    // [B*S, d] pre-rotor o_out (empty when cayley_rotor is None)
    pub o_out: Vec<f32>,        // [B*S, d] post-rotor output
    pub u2: Vec<f32>,           // [B*S, d]
    pub inv2: Vec<f32>,         // [B*S]
    pub h2: Vec<f32>,           // [B*S, d]
    pub gu: Vec<f32>,           // [B*S, 2*m] (empty for ETF / Symplectic / PortHamiltonian)
    pub swiglu: Vec<f32>,       // [B*S, m] (empty for ETF / Symplectic / PortHamiltonian)
    pub mlp_out: Vec<f32>,      // [B*S, d] (also serves as final state for Symplectic O(1) backprop)
    pub ph_caches: Option<Vec<PortHamiltonianCache>>,
    pub x_out_img: Vec<f32>,    // [B*N_img, d] post-block target-image token hidden states (for REPA)
}

/// Full forward cache for [`FlowImageTransformer`].
pub struct FlowForwardCache {
    pub batch: usize,
    pub l_text: usize,
    pub has_ref: bool,
    pub seq_len: usize,
    pub rope_cos: Vec<f32>,        // [S, dh]
    pub rope_sin: Vec<f32>,        // [S, dh]
    pub t_freq: Vec<f32>,          // [B, time_embed_dim]
    pub t_h1_pre: Vec<f32>,        // [B, d]
    pub t_h1: Vec<f32>,            // [B, d]
    pub c: Vec<f32>,               // [B, d]
    pub c_silu: Vec<f32>,          // [B, d]
    pub mod_shared: Vec<f32>,      // [B, 6*d]
    pub text_pre_norm: Vec<f32>,   // [B*l_text, d]
    pub text_norm_invs: Vec<f32>,  // [B*l_text]
    pub blocks: Vec<FlowBlockCache>,
    pub x_final_img: Vec<f32>,     // [B*N_img, d] pre-final_adaln target-image hidden states (for SIGReg-ETF)
    pub u_final: Vec<f32>,         // [B*N_img, d]
    pub inv_final: Vec<f32>,       // [B*N_img]
    pub h_final: Vec<f32>,         // [B*N_img, d]
    pub final_mod: Vec<f32>,       // [B, 2*d]
    pub v_pred: Vec<f32>,          // [B*N_img, patch_dim]
}

#[allow(clippy::too_many_arguments)]
fn validate_inputs(
    model: &FlowImageTransformer,
    x_t: &[f32],
    timesteps: &[f32],
    text_cond: &[f32],
    pooled_cond: &[f32],
    drop_mask: &[bool],
    ref_latents: Option<&[f32]>,
    batch: usize,
    l_text: usize,
) -> Result<()> {
    let cfg = &model.config;
    if batch == 0 {
        return Err(ImageGenError::Config("batch size must be > 0".into()));
    }
    if l_text == 0 || l_text > cfg.max_text_tokens {
        return Err(ImageGenError::Config(format!(
            "l_text {l_text} must be in 1..={}",
            cfg.max_text_tokens
        )));
    }
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let td = cfg.text_dim;
    let check = |got: usize, exp: usize, name: &str| -> Result<()> {
        if got != exp {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("{name}: {exp}"),
                got: format!("{got}"),
            });
        }
        Ok(())
    };
    check(x_t.len(), batch * n_img * pd, "x_t")?;
    check(timesteps.len(), batch, "timesteps")?;
    check(text_cond.len(), batch * l_text * td, "text_cond")?;
    check(pooled_cond.len(), batch * td, "pooled_cond")?;
    check(drop_mask.len(), batch, "drop_mask")?;
    if let Some(r) = ref_latents {
        check(r.len(), batch * n_img * pd, "ref_latents")?;
    }
    Ok(())
}

/// Forward pass saving all activations required for exact analytical backprop.
#[allow(clippy::too_many_arguments)]
pub fn flow_forward_train(
    model: &FlowImageTransformer,
    x_t: &[f32],
    timesteps: &[f32],
    text_cond: &[f32],
    pooled_cond: &[f32],
    drop_mask: &[bool],
    ref_latents: Option<&[f32]>,
    batch: usize,
    l_text: usize,
) -> Result<FlowForwardCache> {
    validate_inputs(
        model,
        x_t,
        timesteps,
        text_cond,
        pooled_cond,
        drop_mask,
        ref_latents,
        batch,
        l_text,
    )?;

    let cfg = &model.config;
    let d = cfg.hidden_size;
    let h = cfg.num_heads;
    let dh = cfg.head_dim();
    let m = cfg.mlp_intermediate;
    let pd = cfg.patch_dim();
    let n_img = cfg.num_image_tokens();
    let has_ref = ref_latents.is_some();
    let l_ref = if has_ref { n_img } else { 0 };
    let s = l_text + l_ref + n_img;
    let bs = batch * s;
    let bh_total = batch * h;

    // 1. Conditioning vector c = t_mlp(t) + pooled_text (or null_pooled_embed when dropped).
    let t_freq = sinusoidal_timesteps(timesteps, cfg.time_embed_dim);
    let mut t_h1_pre = vec![0.0_f32; batch * d];
    model.t_mlp1.forward(&t_freq, batch, &mut t_h1_pre);
    let t_h1: Vec<f32> = t_h1_pre.iter().map(|&v| silu(v)).collect();
    let mut t_emb = vec![0.0_f32; batch * d];
    model.t_mlp2.forward(&t_h1, batch, &mut t_emb);

    let mut pooled_proj = vec![0.0_f32; batch * d];
    model.pooled_in.forward(pooled_cond, batch, &mut pooled_proj);

    let mut c = vec![0.0_f32; batch * d];
    for b in 0..batch {
        let te = &t_emb[b * d..(b + 1) * d];
        let pe = if drop_mask[b] {
            &model.null_pooled_embed[..]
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
    model.shared_adaln.forward(&c_silu, batch, &mut mod_shared);

    let mut final_mod = vec![0.0_f32; batch * 2 * d];
    model.final_adaln.forward(&c_silu, batch, &mut final_mod);

    // 2. Build joint token sequence x [B, S, d] = [text(L_t), ref(L_ref), target(N_img)].
    let mut text_pre_norm = vec![0.0_f32; batch * l_text * d];
    model.text_in.forward(text_cond, batch * l_text, &mut text_pre_norm);
    let (text_normed, text_norm_invs) =
        rms_norm_gamma_forward(&text_pre_norm, &model.text_in_norm, batch * l_text);

    let mut tgt_emb = vec![0.0_f32; batch * n_img * d];
    model.patch_in.forward(x_t, batch * n_img, &mut tgt_emb);

    let ref_emb = if let Some(ref_p) = ref_latents {
        let mut buf = vec![0.0_f32; batch * n_img * d];
        model.patch_in.forward(ref_p, batch * n_img, &mut buf);
        Some(buf)
    } else {
        None
    };

    let mut x = vec![0.0_f32; bs * d];
    for b in 0..batch {
        let x_b = &mut x[b * s * d..(b + 1) * s * d];
        // Text prefix
        if drop_mask[b] {
            for t in 0..l_text {
                x_b[t * d..(t + 1) * d].copy_from_slice(&model.null_text_embed);
            }
        } else {
            let src = &text_normed[b * l_text * d..(b + 1) * l_text * d];
            x_b[0..l_text * d].copy_from_slice(src);
        }
        // Optional in-context reference image patches
        if let Some(ref re) = ref_emb {
            let src = &re[b * n_img * d..(b + 1) * n_img * d];
            for i in 0..n_img {
                let dst = &mut x_b[(l_text + i) * d..(l_text + i + 1) * d];
                let s_row = &src[i * d..(i + 1) * d];
                for j in 0..d {
                    dst[j] = s_row[j] + model.ref_type_embed[j];
                }
            }
        }
        // Noisy target image patches
        let tgt_src = &tgt_emb[b * n_img * d..(b + 1) * n_img * d];
        x_b[(l_text + l_ref) * d..s * d].copy_from_slice(tgt_src);
    }

    // 3. 2D RoPE table.
    let (rope_cos, rope_sin) = cfg.rope_2d_cos_sin(l_text, has_ref);

    // 4. Bidirectional DiT/Flux blocks.
    let mut block_caches = Vec::with_capacity(cfg.num_layers);
    let mut mod_l = vec![0.0_f32; batch * 6 * d];
    let mut qkv = vec![0.0_f32; bs * 3 * d];

    for blk in &model.blocks {
        // mod_l[b, k] = mod_shared[b, k] + blk.adaln_bias[k]
        for b in 0..batch {
            let ms = &mod_shared[b * 6 * d..(b + 1) * 6 * d];
            let dst = &mut mod_l[b * 6 * d..(b + 1) * 6 * d];
            for k in 0..6 * d {
                dst[k] = ms[k] + blk.adaln_bias[k];
            }
        }

        // Attention sub-block
        let x_in = x;
        let (u1, inv1) = rms_norm_unit_forward(&x_in, bs, d, cfg.rms_norm_eps);
        let mut h1 = modulate_batch(&u1, &mod_l, batch, s, d, 0, d);
        if let Some(ref wy) = blk.attn_wy {
            let mut h1_rot = vec![0.0_f32; bs * d];
            wy.apply_inverse(&h1, bs, &mut h1_rot);
            h1 = h1_rot;
        }

        blk.qkv_proj.forward(&h1, bs, &mut qkv);

        // Split [B*S, 3*d] -> head-major q_pre_norm, k_pre_norm, v_h [B*H, S, dh]
        let mut q_pre_norm = vec![0.0_f32; bh_total * s * dh];
        let mut k_pre_norm = vec![0.0_f32; bh_total * s * dh];
        let mut v_h = vec![0.0_f32; bh_total * s * dh];
        split_qkv_to_head_major(&qkv, &mut q_pre_norm, &mut k_pre_norm, &mut v_h, batch, s, h, dh);

        // Per-head QK-Norm + 2D RoPE
        let (mut q_rot, q_norm_invs) =
            rms_norm_gamma_forward(&q_pre_norm, &blk.q_norm, bh_total * s);
        let (mut k_rot, k_norm_invs) =
            rms_norm_gamma_forward(&k_pre_norm, &blk.k_norm, bh_total * s);
        apply_rope_head_major_inplace(&mut q_rot, &rope_cos, &rope_sin, bh_total, s, dh);
        apply_rope_head_major_inplace(&mut k_rot, &rope_cos, &rope_sin, bh_total, s, dh);

        // Bidirectional SDPA (dense or tropical-pruned)
        let (attn_w, tropical_attn, attn_h) = if cfg.tropical_attn_topk > 0 && s > cfg.tropical_attn_topk {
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

        // Merge heads -> [B*S, d]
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

        // MLP sub-block (ZeroWeightEtf, Symplectic O(1)-memory, PortHamiltonian, or SwiGLU)
        let (u2, inv2) = rms_norm_unit_forward(&x_mid, bs, d, cfg.rms_norm_eps);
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

        let mut x_out_img = vec![0.0_f32; batch * n_img * d];
        for b in 0..batch {
            let src = &x[(b * s + l_text + l_ref) * d..(b + 1) * s * d];
            let dst = &mut x_out_img[b * n_img * d..(b + 1) * n_img * d];
            dst.copy_from_slice(src);
        }

        block_caches.push(FlowBlockCache {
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
            x_out_img,
        });
    }

    // 5. Final AdaLN + velocity head on target image tokens ONLY.
    let mut x_final_img = vec![0.0_f32; batch * n_img * d];
    for b in 0..batch {
        let src = &x[(b * s + l_text + l_ref) * d..(b + 1) * s * d];
        let dst = &mut x_final_img[b * n_img * d..(b + 1) * n_img * d];
        dst.copy_from_slice(src);
    }
    let (u_final, inv_final) =
        rms_norm_unit_forward(&x_final_img, batch * n_img, d, cfg.rms_norm_eps);
    let h_final = modulate_batch_2d(&u_final, &final_mod, batch, n_img, d);

    let mut v_pred = vec![0.0_f32; batch * n_img * pd];
    model.patch_out.forward(&h_final, batch * n_img, &mut v_pred);

    Ok(FlowForwardCache {
        batch,
        l_text,
        has_ref,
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
        x_final_img,
        u_final,
        inv_final,
        h_final,
        final_mod,
        v_pred,
    })
}

fn cached_sigreg_etf(dim: usize) -> Arc<SigRegEtfLoss> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<SigRegEtfLoss>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(
        guard
            .entry(dim)
            .or_insert_with(|| Arc::new(SigRegEtfLoss::new(SigRegEtfConfig::new(dim)))),
    )
}

/// Compute exact REPA negative cosine-similarity alignment loss
/// `mean_r (1 - cos_eps(P h_r, z_r))` and its exact analytical gradient w.r.t.
/// the projected slice `P h` (`[n_tokens, teacher_dim]`), where
/// `P: R^{hidden_dim} -> R^{teacher_dim}` is the orthogonal prefix slice projection
/// (`1 <= teacher_dim <= hidden_dim`).
pub fn repa_cosine_loss_and_grad(
    hidden: &[f32],
    teacher: &[f32],
    n_tokens: usize,
    hidden_dim: usize,
    teacher_dim: usize,
) -> (f32, Vec<f32>) {
    debug_assert_eq!(hidden.len(), n_tokens * hidden_dim);
    debug_assert_eq!(teacher.len(), n_tokens * teacher_dim);
    debug_assert!(teacher_dim >= 1 && teacher_dim <= hidden_dim);
    if n_tokens == 0 {
        return (0.0, Vec::new());
    }
    const NORM_EPS: f64 = 1e-12;
    let inv_n = 1.0 / (n_tokens as f64);
    let mut loss_sum = 0.0_f64;
    let mut grad = vec![0.0_f32; n_tokens * teacher_dim];

    for r in 0..n_tokens {
        let u = &hidden[r * hidden_dim..r * hidden_dim + teacher_dim];
        let z = &teacher[r * teacher_dim..(r + 1) * teacher_dim];
        let mut u_sq = 0.0_f64;
        let mut z_sq = 0.0_f64;
        let mut dot = 0.0_f64;
        for j in 0..teacher_dim {
            let uj = u[j] as f64;
            let zj = z[j] as f64;
            u_sq += uj * uj;
            z_sq += zj * zj;
            dot += uj * zj;
        }
        let norm_u = (u_sq + NORM_EPS).sqrt();
        let norm_z = (z_sq + NORM_EPS).sqrt();
        let inv_u = 1.0 / norm_u;
        let inv_z = 1.0 / norm_z;
        let cos = dot * inv_u * inv_z;
        loss_sum += 1.0 - cos;

        let g_row = &mut grad[r * teacher_dim..(r + 1) * teacher_dim];
        let coeff_u = inv_n * cos * inv_u * inv_u;
        let coeff_z = inv_n * inv_u * inv_z;
        for j in 0..teacher_dim {
            let uj = u[j] as f64;
            let zj = z[j] as f64;
            g_row[j] = (coeff_u * uj - coeff_z * zj) as f32;
        }
    }
    ((loss_sum * inv_n) as f32, grad)
}

/// Exact analytical backward pass accumulating gradients into `grad`.
///
/// Returns the scalar Rectified-Flow MSE loss `mean((v_pred - v_target)^2)`.
/// Caller is responsible for zeroing `grad` before accumulation or calling
/// multiple times across gradient-accumulation microbatches.
#[allow(clippy::too_many_arguments)]
pub fn flow_backward(
    model: &FlowImageTransformer,
    cache: &FlowForwardCache,
    x_t: &[f32],
    text_cond: &[f32],
    pooled_cond: &[f32],
    drop_mask: &[bool],
    ref_latents: Option<&[f32]>,
    v_target: &[f32],
    grad: &mut FlowGradients,
) -> Result<f32> {
    let metrics = flow_backward_with_aux(
        model,
        cache,
        x_t,
        text_cond,
        pooled_cond,
        drop_mask,
        ref_latents,
        v_target,
        grad,
        &FlowAuxConfig::default(),
        None,
    )?;
    Ok(metrics.mse_loss)
}

/// Exact analytical backward pass with optional **SIGReg-ETF** latent Gaussianity
/// regularization and **REPA** intermediate representation alignment.
///
/// - When `aux_cfg.sigreg_weight > 0.0`, applies [`SigRegEtfLoss`] to the final
///   target-token hidden states `cache.x_final_img` (before `final_adaln`) and
///   injects `sigreg_weight * d_sigreg` directly into `dh` before backpropagating
///   through the transformer blocks.
/// - When `aux_cfg.repa_weight > 0.0` and `repa_targets` (`[B * N_img, teacher_dim]`,
///   `1 <= teacher_dim <= hidden_size`) is provided, evaluates exact negative cosine
///   similarity `1 - cos(P h_l, z_teacher)` at block `repa_layer` (default
///   `num_layers / 2`) and injects its exact analytical gradient into `dh` at that
///   block during reverse propagation.
#[allow(clippy::too_many_arguments)]
pub fn flow_backward_with_aux(
    model: &FlowImageTransformer,
    cache: &FlowForwardCache,
    x_t: &[f32],
    text_cond: &[f32],
    pooled_cond: &[f32],
    drop_mask: &[bool],
    ref_latents: Option<&[f32]>,
    v_target: &[f32],
    grad: &mut FlowGradients,
    aux_cfg: &FlowAuxConfig,
    repa_targets: Option<&[f32]>,
) -> Result<FlowAuxMetrics> {
    let cfg = &model.config;
    let batch = cache.batch;
    let l_text = cache.l_text;
    let s = cache.seq_len;
    let bs = batch * s;
    let d = cfg.hidden_size;
    let h = cfg.num_heads;
    let dh = cfg.head_dim();
    let m = cfg.mlp_intermediate;
    let n_img = cfg.num_image_tokens();
    let pd = cfg.patch_dim();
    let l_ref = if cache.has_ref { n_img } else { 0 };
    let bh_total = batch * h;

    if v_target.len() != cache.v_pred.len() {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("v_target: {}", cache.v_pred.len()),
            got: format!("{}", v_target.len()),
        });
    }
    if ref_latents.is_some() != cache.has_ref {
        return Err(ImageGenError::Config(
            "ref_latents presence must match forward cache".into(),
        ));
    }
    if aux_cfg.sigreg_weight < 0.0 || !aux_cfg.sigreg_weight.is_finite() {
        return Err(ImageGenError::Config(format!(
            "sigreg_weight must be finite and >= 0, got {}",
            aux_cfg.sigreg_weight
        )));
    }
    if aux_cfg.repa_weight < 0.0 || !aux_cfg.repa_weight.is_finite() {
        return Err(ImageGenError::Config(format!(
            "repa_weight must be finite and >= 0, got {}",
            aux_cfg.repa_weight
        )));
    }

    let repa_setup: Option<(usize, usize, &[f32])> = if aux_cfg.repa_weight > 0.0 {
        if let Some(targets) = repa_targets {
            let n_tokens = batch * n_img;
            if n_tokens == 0 || targets.is_empty() || !targets.len().is_multiple_of(n_tokens) {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("repa_targets: positive multiple of {n_tokens} (B * N_img)"),
                    got: format!("{}", targets.len()),
                });
            }
            let teacher_dim = targets.len() / n_tokens;
            if teacher_dim > d {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("repa teacher_dim <= hidden_size ({d})"),
                    got: format!("{teacher_dim}"),
                });
            }
            let layer_idx = aux_cfg.repa_layer.unwrap_or(cfg.num_layers / 2);
            if layer_idx >= cfg.num_layers {
                return Err(ImageGenError::Config(format!(
                    "repa_layer {layer_idx} out of range for num_layers={}",
                    cfg.num_layers
                )));
            }
            Some((layer_idx, teacher_dim, targets))
        } else {
            None
        }
    } else {
        None
    };

    // 1. MSE loss and dL / dv_pred.
    let n_elem = cache.v_pred.len();
    let mut sq_sum = 0.0_f64;
    let scale = 2.0_f32 / (n_elem as f32);
    let mut grad_v_pred = vec![0.0_f32; n_elem];
    for i in 0..n_elem {
        let diff = cache.v_pred[i] - v_target[i];
        sq_sum += (diff as f64) * (diff as f64);
        grad_v_pred[i] = diff * scale;
    }
    let mse_loss = (sq_sum / n_elem as f64) as f32;

    // 2. Final velocity head + final AdaLN backward.
    let mut grad_h_final = vec![0.0_f32; batch * n_img * d];
    linear_backward(
        &model.patch_out,
        &cache.h_final,
        &grad_v_pred,
        batch * n_img,
        &mut grad.patch_out,
        Some(&mut grad_h_final),
    );
    debug_assert_eq!(pd, model.patch_out.out_features);

    let mut grad_final_mod = vec![0.0_f32; batch * 2 * d];
    let mut grad_u_final = vec![0.0_f32; batch * n_img * d];
    for b in 0..batch {
        let scale_f = &cache.final_mod[b * 2 * d + d..(b + 1) * 2 * d];
        let (g_shift, g_scale) = grad_final_mod[b * 2 * d..(b + 1) * 2 * d].split_at_mut(d);
        for i in 0..n_img {
            let row = b * n_img + i;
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
    let mut grad_x_final_img =
        rms_norm_unit_backward(&cache.u_final, &cache.inv_final, &grad_u_final, batch * n_img, d);

    // 2b. Optional SIGReg-ETF isotropic Gaussianity regularization on final target-token hidden states.
    let sigreg_loss = if aux_cfg.sigreg_weight > 0.0 {
        let sigreg = cached_sigreg_etf(d);
        let (sl, d_sigreg) = sigreg.loss_and_grad(&cache.x_final_img, batch * n_img);
        let w = aux_cfg.sigreg_weight;
        for (g, &ds) in grad_x_final_img.iter_mut().zip(d_sigreg.iter()) {
            *g += w * ds;
        }
        sl
    } else {
        0.0
    };

    // Scatter target-image gradients into full sequence grad_x [B*S, d].
    let mut grad_x = vec![0.0_f32; bs * d];
    for b in 0..batch {
        let dst = &mut grad_x[(b * s + l_text + l_ref) * d..(b + 1) * s * d];
        let src = &grad_x_final_img[b * n_img * d..(b + 1) * n_img * d];
        dst.copy_from_slice(src);
    }

    // 3. Reverse pass through all transformer blocks.
    let mut repa_loss = 0.0_f32;
    let mut grad_mod_shared = vec![0.0_f32; batch * 6 * d];
    let mut mod_l = vec![0.0_f32; batch * 6 * d];
    let mut grad_mod_l = vec![0.0_f32; batch * 6 * d];

    // Reusable per-block scratch buffers.
    let mut grad_mlp_out = vec![0.0_f32; bs * d];
    let is_swiglu = matches!(cfg.mlp_type, ExoticMlpType::SwiGlu);
    let mut grad_swiglu = if is_swiglu { vec![0.0_f32; bs * m] } else { Vec::new() };
    let mut grad_gu = if is_swiglu { vec![0.0_f32; bs * 2 * m] } else { Vec::new() };
    let mut grad_h2 = vec![0.0_f32; bs * d];
    let mut grad_u2 = vec![0.0_f32; bs * d];
    let mut grad_o_out = vec![0.0_f32; bs * d];
    let mut grad_attn_pre_o = vec![0.0_f32; bs * d];
    let mut grad_attn_h = vec![0.0_f32; bh_total * s * dh];
    let mut grad_qkv = vec![0.0_f32; bs * 3 * d];
    let mut grad_h1 = vec![0.0_f32; bs * d];
    let mut grad_u1 = vec![0.0_f32; bs * d];

    for l in (0..cfg.num_layers).rev() {
        let blk = &model.blocks[l];
        let bc = &cache.blocks[l];
        let bg = &mut grad.blocks[l];

        // Optional REPA alignment gradient injected into output target tokens of block `l`.
        if let Some((repa_layer, teacher_dim, targets)) = repa_setup {
            if l == repa_layer {
                let (rl, d_repa) = repa_cosine_loss_and_grad(
                    &bc.x_out_img,
                    targets,
                    batch * n_img,
                    d,
                    teacher_dim,
                );
                repa_loss = rl;
                let rw = aux_cfg.repa_weight;
                for b in 0..batch {
                    for i in 0..n_img {
                        let seq_row = b * s + l_text + l_ref + i;
                        let img_row = b * n_img + i;
                        let dst = &mut grad_x[seq_row * d..seq_row * d + teacher_dim];
                        let src = &d_repa[img_row * teacher_dim..(img_row + 1) * teacher_dim];
                        for j in 0..teacher_dim {
                            dst[j] += rw * src[j];
                        }
                    }
                }
            }
        }

        for b in 0..batch {
            let ms = &cache.mod_shared[b * 6 * d..(b + 1) * 6 * d];
            let dst = &mut mod_l[b * 6 * d..(b + 1) * 6 * d];
            for k in 0..6 * d {
                dst[k] = ms[k] + blk.adaln_bias[k];
            }
        }
        grad_mod_l.fill(0.0);

        // ---- MLP sub-block backward (ZeroWeightEtf, Symplectic O(1)-memory, or SwiGLU) ----
        // x = x_mid + gate_mlp * mlp_out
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
            let dst_symp = bg.symplectic.as_mut().expect("FlowBlockGrad missing symplectic");
            for (dst, src) in dst_symp.iter_mut().zip(s_grads.iter()) {
                for (a, &b) in dst.dw_v.iter_mut().zip(src.dw_v.iter()) { *a += b; }
                for (a, &b) in dst.db_v.iter_mut().zip(src.db_v.iter()) { *a += b; }
                for (a, &b) in dst.dw_t.iter_mut().zip(src.dw_t.iter()) { *a += b; }
                for (a, &b) in dst.db_t.iter_mut().zip(src.db_t.iter()) { *a += b; }
            }
        } else if let Some(ref ph) = blk.ph_mlp {
            let ph_c = bc.ph_caches.as_ref().expect("FlowBlockCache missing ph_caches");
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

        // AdaLN2 modulate backward: h2 = u2 * (1 + scale_mlp) + shift_mlp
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
        // grad_x now becomes grad_x_mid = grad_x (residual) + grad_x_mid_branch
        for (gx, &gb) in grad_x.iter_mut().zip(grad_x_mid_branch.iter()) {
            *gx += gb;
        }

        // ---- Attention sub-block backward ----
        // x_mid = x_in + gate_msa * o_out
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

        // Optional non-Abelian SO(d) Cayley rotor backward
        let grad_o_pre_rotor = if let Some(ref rotor) = blk.cayley_rotor {
            let (dx, du, dv) = rotor.backward(&bc.cayley_in, &grad_o_out, bs);
            let dst_du = bg.cayley_du.as_mut().expect("FlowBlockGrad missing cayley_du");
            let dst_dv = bg.cayley_dv.as_mut().expect("FlowBlockGrad missing cayley_dv");
            for (a, &b) in dst_du.iter_mut().zip(du.iter()) { *a += b; }
            for (a, &b) in dst_dv.iter_mut().zip(dv.iter()) { *a += b; }
            Some(dx)
        } else {
            None
        };
        let grad_o_in: &[f32] = grad_o_pre_rotor.as_deref().unwrap_or(&grad_o_out);

        if let Some(ref ldr) = blk.o_proj_ldr {
            let dg = bg.o_proj_ldr_dg.as_mut().expect("FlowBlockGrad missing o_proj_ldr_dg");
            let dh = bg.o_proj_ldr_dh.as_mut().expect("FlowBlockGrad missing o_proj_ldr_dh");
            ldr.backward_batch(&bc.attn_pre_o, grad_o_in, bs, &mut grad_attn_pre_o, dg, dh);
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
            // Forward applied H1' = H1 Q (`apply_inverse`), so exact adjoint is (dL/dH1') Q^T (`apply`).
            let mut unrot = vec![0.0_f32; bs * d];
            wy.apply(&grad_h1, bs, &mut unrot);
            grad_h1.copy_from_slice(&unrot);
        }

        // AdaLN1 modulate backward: h1 = u1 * (1 + scale_msa) + shift_msa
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

        // Accumulate block modulation gradients into per-block bias and shared AdaLN.
        for b in 0..batch {
            let gml = &grad_mod_l[b * 6 * d..(b + 1) * 6 * d];
            let gms = &mut grad_mod_shared[b * 6 * d..(b + 1) * 6 * d];
            for k in 0..6 * d {
                bg.adaln_bias[k] += gml[k];
                gms[k] += gml[k];
            }
        }
    }

    // 4. Input embedding projections backward.
    // 4a. Target noisy image patches -> patch_in
    let mut grad_tgt_emb = vec![0.0_f32; batch * n_img * d];
    for b in 0..batch {
        let src = &grad_x[(b * s + l_text + l_ref) * d..(b + 1) * s * d];
        grad_tgt_emb[b * n_img * d..(b + 1) * n_img * d].copy_from_slice(src);
    }
    linear_backward(
        &model.patch_in,
        x_t,
        &grad_tgt_emb,
        batch * n_img,
        &mut grad.patch_in,
        None,
    );

    // 4b. Optional reference image patches -> ref_type_embed + patch_in
    if let Some(ref_p) = ref_latents {
        let mut grad_ref_emb = vec![0.0_f32; batch * n_img * d];
        for b in 0..batch {
            let src = &grad_x[(b * s + l_text) * d..(b * s + l_text + n_img) * d];
            grad_ref_emb[b * n_img * d..(b + 1) * n_img * d].copy_from_slice(src);
            for i in 0..n_img {
                let row = &src[i * d..(i + 1) * d];
                for j in 0..d {
                    grad.ref_type_embed[j] += row[j];
                }
            }
        }
        linear_backward(
            &model.patch_in,
            ref_p,
            &grad_ref_emb,
            batch * n_img,
            &mut grad.patch_in,
            None,
        );
    }

    // 4c. Text prefix -> null_text_embed (dropped) or text_in_norm + text_in (kept)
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
        &model.text_in_norm.gamma,
        &grad_text_normed,
        batch * l_text,
        &mut grad.text_in_norm_gamma,
    );
    linear_backward(
        &model.text_in,
        text_cond,
        &grad_text_pre,
        batch * l_text,
        &mut grad.text_in,
        None,
    );

    // 5. Conditioning branch backward: shared_adaln + final_adaln -> SiLU(c) -> t_mlp + pooled_in/null_pooled.
    let mut grad_c_silu = vec![0.0_f32; batch * d];
    linear_backward(
        &model.shared_adaln,
        &cache.c_silu,
        &grad_mod_shared,
        batch,
        &mut grad.shared_adaln,
        Some(&mut grad_c_silu),
    );
    let mut grad_c_silu_final = vec![0.0_f32; batch * d];
    linear_backward(
        &model.final_adaln,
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

    // Pooled text vs null pooled embed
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
        &model.pooled_in,
        pooled_cond,
        &grad_pooled_proj,
        batch,
        &mut grad.pooled_in,
        None,
    );

    // Timestep MLP: t_freq -> t_mlp1 -> SiLU -> t_mlp2 -> c
    let mut grad_t_h1 = vec![0.0_f32; batch * d];
    linear_backward(
        &model.t_mlp2,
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
        &model.t_mlp1,
        &cache.t_freq,
        &grad_t_h1_pre,
        batch,
        &mut grad.t_mlp1,
        None,
    );

    let total_loss =
        mse_loss + aux_cfg.sigreg_weight * sigreg_loss + aux_cfg.repa_weight * repa_loss;
    Ok(FlowAuxMetrics {
        mse_loss,
        sigreg_loss,
        repa_loss,
        total_loss,
    })
}

/// Reorder Gaussian noise `x0_noise` (`[batch, per_ex]`) to match clean targets
/// `x1_clean` (`[batch, per_ex]`) using stabilized Log-Sinkhorn Optimal Transport
/// ([`LogSinkhornBridge`]) with entropic temperature `eps > 0.0`.
///
/// Leaves `x1_clean` (and all conditioning/reference/REPA tensors) in their original
/// order and returns the optimally paired noise `x0_paired` via maximum-likelihood
/// Hungarian assignment on the Sinkhorn transport plan — straightening rectified-flow
/// trajectories while preserving the exact `N(0, I)` marginal distribution.
///
/// When `batch <= 1` or `eps <= 0.0`, returns `x0_noise.to_vec()` unchanged.
pub fn pair_noise_sinkhorn_ot(
    x1_clean: &[f32],
    x0_noise: &[f32],
    batch: usize,
    eps: f64,
) -> Vec<f32> {
    debug_assert_eq!(x1_clean.len(), x0_noise.len());
    if batch <= 1 || eps <= 0.0 || !eps.is_finite() {
        return x0_noise.to_vec();
    }
    let per_ex = x1_clean.len() / batch;
    if per_ex == 0 {
        return x0_noise.to_vec();
    }
    // Normalize squared-Euclidean cost by dimension so `eps` is resolution-invariant.
    let mut cost = LogSinkhornBridge::squared_euclidean_cost(x1_clean, x0_noise, batch, per_ex);
    let inv_dim = 1.0 / (per_ex as f64);
    for c in &mut cost {
        *c *= inv_dim;
    }
    let bridge = LogSinkhornBridge::new(SinkhornConfig {
        eps,
        max_iters: 500,
        tol: 1e-6,
        anneal_stages: 4,
    });
    let sol = bridge.solve_cost(&cost, batch);
    let perm = bridge.permutation_pairing(&sol);
    LogSinkhornBridge::apply_permutation(x0_noise, &perm, per_ex)
}

/// Sample logit-normal timesteps `t = sigmoid(u)`, `u ~ N(0, 1)`, clamped to `[1e-4, 1 - 1e-4]`.
/// (SD3 / Flux Rectified-Flow sampling focuses training capacity on the hard mid-trajectory.)
pub fn sample_logit_normal_timesteps(batch: usize, rng: &mut impl Rng) -> Vec<f32> {
    let mut out = Vec::with_capacity(batch);
    for _ in 0..batch {
        let u1 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
        let u2 = rng.gen::<f32>();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        out.push(sigmoid(z).clamp(1e-4, 1.0 - 1e-4));
    }
    out
}

/// Sample i.i.d. standard Gaussian `N(0, 1)` noise of length `len`.
pub fn sample_standard_normal(len: usize, rng: &mut impl Rng) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let u1 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
        let u2 = rng.gen::<f32>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if i + 1 < len {
            out.push(r * theta.sin());
        }
        i += 2;
    }
    out
}

/// Build Rectified-Flow noisy interpolation `x_t = (1 - t) * x_0 + t * x_1`
/// and velocity target `v_target = x_1 - x_0` for a batch of clean patches.
pub fn build_rectified_flow_targets(
    x1_clean: &[f32],
    x0_noise: &[f32],
    timesteps: &[f32],
    batch: usize,
) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(x1_clean.len(), x0_noise.len());
    debug_assert_eq!(timesteps.len(), batch);
    let per_ex = x1_clean.len() / batch;
    let mut x_t = vec![0.0_f32; x1_clean.len()];
    let mut v_target = vec![0.0_f32; x1_clean.len()];
    for b in 0..batch {
        let t = timesteps[b];
        let one_m_t = 1.0 - t;
        let base = b * per_ex;
        for i in 0..per_ex {
            let x0 = x0_noise[base + i];
            let x1 = x1_clean[base + i];
            x_t[base + i] = one_m_t * x0 + t * x1;
            v_target[base + i] = x1 - x0;
        }
    }
    (x_t, v_target)
}

/// One full Rectified-Flow training step on a single microbatch:
/// samples logit-normal `t` and Gaussian `x_0`, runs forward + backward, clips
/// gradients, steps `FlowAdamW`, and updates optional `FlowEma`.
///
/// Returns `(mse_loss, raw_grad_norm)`.
pub fn flow_train_step(
    model: &mut FlowImageTransformer,
    opt: &mut FlowAdamW,
    ema: Option<&mut FlowEma>,
    grad: &mut FlowGradients,
    input: &FlowBatchInput<'_>,
    rng: &mut impl Rng,
) -> Result<(f32, f32)> {
    let (metrics, grad_norm) = flow_train_step_with_aux(
        model,
        opt,
        ema,
        grad,
        input,
        &FlowAuxConfig::default(),
        None,
        0.0,
        rng,
    )?;
    Ok((metrics.mse_loss, grad_norm))
}

/// One full Rectified-Flow training step with optional **Log-Sinkhorn OT**
/// mini-batch noise coupling (`sinkhorn_ot_eps > 0.0`), **SIGReg-ETF** latent
/// Gaussianity regularization, and **REPA** intermediate representation alignment.
///
/// Returns `(FlowAuxMetrics, raw_grad_norm)`.
#[allow(clippy::too_many_arguments)]
pub fn flow_train_step_with_aux(
    model: &mut FlowImageTransformer,
    opt: &mut FlowAdamW,
    ema: Option<&mut FlowEma>,
    grad: &mut FlowGradients,
    input: &FlowBatchInput<'_>,
    aux_cfg: &FlowAuxConfig,
    repa_targets: Option<&[f32]>,
    sinkhorn_ot_eps: f32,
    rng: &mut impl Rng,
) -> Result<(FlowAuxMetrics, f32)> {
    let timesteps = sample_logit_normal_timesteps(input.batch, rng);
    let x0_raw = sample_standard_normal(input.x1_clean.len(), rng);
    let x0_noise = if sinkhorn_ot_eps > 0.0 {
        pair_noise_sinkhorn_ot(input.x1_clean, &x0_raw, input.batch, sinkhorn_ot_eps as f64)
    } else {
        x0_raw
    };
    let (x_t, v_target) =
        build_rectified_flow_targets(input.x1_clean, &x0_noise, &timesteps, input.batch);

    grad.zero_inplace();
    let cache = flow_forward_train(
        model,
        &x_t,
        &timesteps,
        input.text_cond,
        input.pooled_cond,
        input.drop_mask,
        input.ref_latents,
        input.batch,
        input.l_text,
    )?;
    let metrics = flow_backward_with_aux(
        model,
        &cache,
        &x_t,
        input.text_cond,
        input.pooled_cond,
        input.drop_mask,
        input.ref_latents,
        &v_target,
        grad,
        aux_cfg,
        repa_targets,
    )?;
    let grad_norm = grad.average_and_clip(1.0, opt.config.clip_norm);
    opt.step(model, grad);
    if let Some(e) = ema {
        e.update(model);
    }
    Ok((metrics, grad_norm))
}

// ============================================================================
// Internal vectorized helpers
// ============================================================================

#[inline]
fn dsilu(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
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
    // grad_W[out_f, in_f] += grad_y^T @ x
    sgemm_atrans_b(out_f, in_f, n_rows, 1.0, grad_y, x, 1.0, &mut grad_lin.weight);
    // grad_b[out_f] += sum_r grad_y[r, :]
    if let Some(ref mut gb) = grad_lin.bias {
        for row in grad_y.chunks_exact(out_f) {
            for (b_slot, &gv) in gb.iter_mut().zip(row.iter()) {
                *b_slot += gv;
            }
        }
    }
    // grad_x[n_rows, in_f] = grad_y @ W
    if let Some(gx) = grad_x {
        debug_assert_eq!(gx.len(), n_rows * in_f);
        sgemm_row_major(n_rows, in_f, out_f, 1.0, grad_y, out_f, &lin.weight, in_f, 0.0, gx, in_f);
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
    n_img: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; batch * n_img * d];
    for b in 0..batch {
        let shift = &final_mod[b * 2 * d..b * 2 * d + d];
        let scale = &final_mod[b * 2 * d + d..(b + 1) * 2 * d];
        let u_b = &u[b * n_img * d..(b + 1) * n_img * d];
        let o_b = &mut out[b * n_img * d..(b + 1) * n_img * d];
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

            // grad_v = aw^T @ go
            sgemm_atrans_b(seq_len, dh, seq_len, 1.0, aw, go, 0.0, gv);

            // grad_aw = go @ v^T
            let mut grad_scores = vec![0.0_f32; seq_len * seq_len];
            sgemm_a_btrans(seq_len, seq_len, dh, go, v, &mut grad_scores);

            // Full-row softmax backward in place: grad_scores = aw * (grad_aw - dot) * inv_sqrt_dh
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

            // grad_q = grad_scores @ k
            sgemm_row_major(seq_len, dh, seq_len, 1.0, &grad_scores, seq_len, k, dh, 0.0, gq, dh);
            // grad_k = grad_scores^T @ q
            sgemm_atrans_b(seq_len, dh, seq_len, 1.0, &grad_scores, q, 0.0, gk);
        });

    (grad_q, grad_k, grad_v)
}
