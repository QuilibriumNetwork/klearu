//! Checkpoint save/load for [`ImageTransformer`].
//!
//! Format: standard `.safetensors`. One tensor per param buffer. The
//! safetensors metadata includes a serialised [`ImageTransformerConfig`]
//! JSON, so the loader can reconstruct the model architecture from the
//! file alone (no side-channel config required).
//!
//! Optimizer state (AdamW's `m` and `v` buffers) lives in a separate
//! `.optim.safetensors` companion file when [`save_with_optimizer`] is
//! used. This keeps the model file portable (loadable for inference
//! without optimizer overhead) while still supporting resume.
//!
//! [`ImageTransformer`]: crate::model::ImageTransformer
//! [`ImageTransformerConfig`]: crate::model::ImageTransformerConfig

use std::collections::HashMap;
use std::path::Path;

use safetensors::{SafeTensors, tensor::TensorView, Dtype};

use crate::error::{ImageGenError, Result};
use crate::model::{ExoticMlpType, ImageTransformer, ImageTransformerConfig};
use crate::optim::{AdamW, LrSchedule};
use klearu_accel::wy::CompactWy;

// ---- Config serialization (manual to avoid pulling serde into model) ----

#[derive(serde::Serialize, serde::Deserialize)]
struct ConfigJson {
    vocab_text: usize,
    vocab_image: usize,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    mlp_intermediate: usize,
    max_text_len: usize,
    image_grid_h: usize,
    image_grid_w: usize,
    bos_token: u32,
    sep_image_token: u32,
    eos_token: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    #[serde(default)]
    stable_image_positions: bool,
    #[serde(default)]
    use_rope_2d: bool,
    #[serde(default)]
    mlp_type: ExoticMlpType,
    #[serde(default)]
    cayley_rotor_rank: usize,
    #[serde(default)]
    ldr_proj_rank: usize,
    #[serde(default)]
    wy_precond_rank: usize,
    #[serde(default)]
    tropical_attn_topk: usize,
}

impl From<&ImageTransformerConfig> for ConfigJson {
    fn from(c: &ImageTransformerConfig) -> Self {
        Self {
            vocab_text: c.vocab_text,
            vocab_image: c.vocab_image,
            hidden_size: c.hidden_size,
            num_layers: c.num_layers,
            num_heads: c.num_heads,
            mlp_intermediate: c.mlp_intermediate,
            max_text_len: c.max_text_len,
            image_grid_h: c.image_grid_h,
            image_grid_w: c.image_grid_w,
            bos_token: c.bos_token,
            sep_image_token: c.sep_image_token,
            eos_token: c.eos_token,
            rms_norm_eps: c.rms_norm_eps,
            rope_theta: c.rope_theta,
            stable_image_positions: c.stable_image_positions,
            use_rope_2d: c.use_rope_2d,
            mlp_type: c.mlp_type,
            cayley_rotor_rank: c.cayley_rotor_rank,
            ldr_proj_rank: c.ldr_proj_rank,
            wy_precond_rank: c.wy_precond_rank,
            tropical_attn_topk: c.tropical_attn_topk,
        }
    }
}

impl From<ConfigJson> for ImageTransformerConfig {
    fn from(c: ConfigJson) -> Self {
        Self {
            vocab_text: c.vocab_text,
            vocab_image: c.vocab_image,
            hidden_size: c.hidden_size,
            num_layers: c.num_layers,
            num_heads: c.num_heads,
            mlp_intermediate: c.mlp_intermediate,
            max_text_len: c.max_text_len,
            image_grid_h: c.image_grid_h,
            image_grid_w: c.image_grid_w,
            bos_token: c.bos_token,
            sep_image_token: c.sep_image_token,
            eos_token: c.eos_token,
            rms_norm_eps: c.rms_norm_eps,
            rope_theta: c.rope_theta,
            stable_image_positions: c.stable_image_positions,
            use_rope_2d: c.use_rope_2d,
            mlp_type: c.mlp_type,
            cayley_rotor_rank: c.cayley_rotor_rank,
            ldr_proj_rank: c.ldr_proj_rank,
            wy_precond_rank: c.wy_precond_rank,
            tropical_attn_topk: c.tropical_attn_topk,
        }
    }
}

/// Helper: turn an `[f32]` slice into bytes for safetensors. Safetensors
/// owns the byte data via the metadata header so we wrap the borrowed
/// bytes in a `Vec<u8>`.
fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v { out.extend_from_slice(&x.to_le_bytes()); }
    out
}

fn bytes_to_f32(bytes: &[u8], dtype: Dtype, n: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n);
    match dtype {
        Dtype::F32 => {
            if bytes.len() != n * 4 {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("{} f32 bytes", n * 4),
                    got: format!("{}", bytes.len()),
                });
            }
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        other => return Err(ImageGenError::Unsupported(format!("dtype {other:?}"))),
    }
    Ok(out)
}

/// Save just the model weights (no optimizer state) to `path`.
pub fn save_model(model: &ImageTransformer, path: &Path) -> Result<()> {
    let mut storage: HashMap<String, Vec<u8>> = HashMap::new();
    storage.insert("embed".into(), f32_to_bytes(&model.embed));
    storage.insert("pos_embed".into(), f32_to_bytes(&model.pos_embed));
    storage.insert("final_norm.gamma".into(), f32_to_bytes(&model.final_norm.gamma));
    storage.insert("lm_head.weight".into(), f32_to_bytes(&model.lm_head.weight));
    for (i, b) in model.blocks.iter().enumerate() {
        let p = format!("blocks.{i}.");
        storage.insert(format!("{p}norm_attn.gamma"), f32_to_bytes(&b.norm_attn.gamma));
        storage.insert(format!("{p}q_proj.weight"), f32_to_bytes(&b.q_proj.weight));
        storage.insert(format!("{p}k_proj.weight"), f32_to_bytes(&b.k_proj.weight));
        storage.insert(format!("{p}v_proj.weight"), f32_to_bytes(&b.v_proj.weight));
        if let Some(ref ldr) = b.o_proj_ldr {
            storage.insert(format!("{p}o_proj_ldr.g"), f32_to_bytes(ldr.g()));
            storage.insert(format!("{p}o_proj_ldr.h"), f32_to_bytes(ldr.h()));
        } else {
            storage.insert(format!("{p}o_proj.weight"), f32_to_bytes(&b.o_proj.weight));
        }
        if let Some(ref rotor) = b.cayley_rotor {
            storage.insert(format!("{p}cayley.u"), f32_to_bytes(&rotor.u));
            storage.insert(format!("{p}cayley.v"), f32_to_bytes(&rotor.v));
        }
        if let Some(ref wy) = b.attn_wy {
            if wy.k > 0 {
                storage.insert(format!("{p}attn_wy.y"), f32_to_bytes(&wy.y));
                storage.insert(format!("{p}attn_wy.t"), f32_to_bytes(&wy.t));
            }
        }
        storage.insert(format!("{p}norm_mlp.gamma"), f32_to_bytes(&b.norm_mlp.gamma));
        if let Some(ref etf) = b.etf_mlp {
            storage.insert(format!("{p}etf.gate_scale"), f32_to_bytes(etf.gate_scale()));
            storage.insert(format!("{p}etf.gate_bias"), f32_to_bytes(etf.gate_bias()));
            storage.insert(format!("{p}etf.out_scale"), f32_to_bytes(etf.out_scale()));
        } else if let Some(ref symp) = b.symplectic {
            for (l, sb) in symp.blocks.iter().enumerate() {
                storage.insert(format!("{p}symp.{l}.w_v"), f32_to_bytes(&sb.w_v));
                storage.insert(format!("{p}symp.{l}.b_v"), f32_to_bytes(&sb.b_v));
                storage.insert(format!("{p}symp.{l}.w_t"), f32_to_bytes(&sb.w_t));
                storage.insert(format!("{p}symp.{l}.b_t"), f32_to_bytes(&sb.b_t));
            }
        } else {
            storage.insert(format!("{p}mlp_gate.weight"), f32_to_bytes(&b.mlp_gate.weight));
            storage.insert(format!("{p}mlp_up.weight"), f32_to_bytes(&b.mlp_up.weight));
            storage.insert(format!("{p}mlp_down.weight"), f32_to_bytes(&b.mlp_down.weight));
        }
    }
    write_safetensors(model, storage, path)
}

/// Save model + optimizer state to `path` and `path.with_extension("optim.safetensors")`.
pub fn save_with_optimizer(
    model: &ImageTransformer,
    optimizer: &AdamW,
    path: &Path,
) -> Result<()> {
    save_model(model, path)?;
    let optim_path = path.with_extension("optim.safetensors");
    let mut storage: HashMap<String, Vec<u8>> = HashMap::new();
    let dump = |s: &mut HashMap<String, Vec<u8>>, name: String, m: &[f32], v: &[f32]| {
        s.insert(format!("{name}.m"), f32_to_bytes(m));
        s.insert(format!("{name}.v"), f32_to_bytes(v));
    };
    dump(&mut storage, "embed".into(), &optimizer.m.embed, &optimizer.v.embed);
    dump(&mut storage, "pos_embed".into(), &optimizer.m.pos_embed, &optimizer.v.pos_embed);
    dump(&mut storage, "final_norm.gamma".into(),
         &optimizer.m.final_norm_gamma, &optimizer.v.final_norm_gamma);
    dump(&mut storage, "lm_head.weight".into(),
         &optimizer.m.lm_head_w, &optimizer.v.lm_head_w);
    for (i, (mb, vb)) in optimizer.m.blocks.iter().zip(optimizer.v.blocks.iter()).enumerate() {
        let p = format!("blocks.{i}.");
        dump(&mut storage, format!("{p}norm_attn.gamma"), &mb.norm_attn_gamma, &vb.norm_attn_gamma);
        dump(&mut storage, format!("{p}q_proj.weight"), &mb.q_proj_w, &vb.q_proj_w);
        dump(&mut storage, format!("{p}k_proj.weight"), &mb.k_proj_w, &vb.k_proj_w);
        dump(&mut storage, format!("{p}v_proj.weight"), &mb.v_proj_w, &vb.v_proj_w);
        if let (Some(mg), Some(vg), Some(mh), Some(vh)) = (
            mb.o_proj_ldr_dg.as_ref(),
            vb.o_proj_ldr_dg.as_ref(),
            mb.o_proj_ldr_dh.as_ref(),
            vb.o_proj_ldr_dh.as_ref(),
        ) {
            dump(&mut storage, format!("{p}o_proj_ldr.g"), mg, vg);
            dump(&mut storage, format!("{p}o_proj_ldr.h"), mh, vh);
        } else {
            dump(&mut storage, format!("{p}o_proj.weight"), &mb.o_proj_w, &vb.o_proj_w);
        }
        if let (Some(mu), Some(vu), Some(mv), Some(vv)) = (
            mb.cayley_du.as_ref(),
            vb.cayley_du.as_ref(),
            mb.cayley_dv.as_ref(),
            vb.cayley_dv.as_ref(),
        ) {
            dump(&mut storage, format!("{p}cayley.u"), mu, vu);
            dump(&mut storage, format!("{p}cayley.v"), mv, vv);
        }
        dump(&mut storage, format!("{p}norm_mlp.gamma"), &mb.norm_mlp_gamma, &vb.norm_mlp_gamma);
        if let (Some(me), Some(ve)) = (mb.etf_mlp.as_ref(), vb.etf_mlp.as_ref()) {
            dump(&mut storage, format!("{p}etf.gate_scale"), &me.d_gate_scale, &ve.d_gate_scale);
            dump(&mut storage, format!("{p}etf.gate_bias"), &me.d_gate_bias, &ve.d_gate_bias);
            dump(&mut storage, format!("{p}etf.out_scale"), &me.d_out_scale, &ve.d_out_scale);
        } else if let (Some(ms), Some(vs)) = (mb.symplectic.as_ref(), vb.symplectic.as_ref()) {
            for (l, (msb, vsb)) in ms.iter().zip(vs.iter()).enumerate() {
                dump(&mut storage, format!("{p}symp.{l}.w_v"), &msb.dw_v, &vsb.dw_v);
                dump(&mut storage, format!("{p}symp.{l}.b_v"), &msb.db_v, &vsb.db_v);
                dump(&mut storage, format!("{p}symp.{l}.w_t"), &msb.dw_t, &vsb.dw_t);
                dump(&mut storage, format!("{p}symp.{l}.b_t"), &msb.db_t, &vsb.db_t);
            }
        } else {
            dump(&mut storage, format!("{p}mlp_gate.weight"), &mb.mlp_gate_w, &vb.mlp_gate_w);
            dump(&mut storage, format!("{p}mlp_up.weight"), &mb.mlp_up_w, &vb.mlp_up_w);
            dump(&mut storage, format!("{p}mlp_down.weight"), &mb.mlp_down_w, &vb.mlp_down_w);
        }
    }
    // Optimizer step counter and optional LR schedule go in metadata.
    let mut metadata: HashMap<String, String> = vec![
        ("optimizer_step".to_string(), optimizer.step.to_string()),
        ("lr".to_string(), optimizer.config.lr.to_string()),
        ("beta1".to_string(), optimizer.config.beta1.to_string()),
        ("beta2".to_string(), optimizer.config.beta2.to_string()),
        ("eps".to_string(), optimizer.config.eps.to_string()),
        ("weight_decay".to_string(), optimizer.config.weight_decay.to_string()),
    ].into_iter().collect();
    if let LrSchedule::Cosine {
        base_lr,
        min_lr,
        warmup_steps,
        total_steps,
    } = optimizer.schedule
    {
        metadata.insert("lr_schedule".to_string(), "cosine".to_string());
        metadata.insert("base_lr".to_string(), base_lr.to_string());
        metadata.insert("min_lr".to_string(), min_lr.to_string());
        metadata.insert("warmup_steps".to_string(), warmup_steps.to_string());
        metadata.insert("total_steps".to_string(), total_steps.to_string());
    }
    write_safetensors_with_metadata(storage, &optim_path, Some(metadata))?;
    Ok(())
}

/// Load model weights from `path`. Reconstructs the architecture from
/// the file's metadata (`klearu_image_config` key holds the JSON).
pub fn load_model(path: &Path) -> Result<ImageTransformer> {
    let bytes = std::fs::read(path)?;
    let st = SafeTensors::deserialize(&bytes)?;
    // Recover config from metadata.
    let (_, raw_meta) = SafeTensors::read_metadata(&bytes)?;
    let metadata = raw_meta.metadata().clone().unwrap_or_default();
    let cfg_json = metadata.get("klearu_image_config")
        .ok_or_else(|| ImageGenError::MissingTensor("metadata.klearu_image_config".into()))?;
    let cfg: ConfigJson = serde_json::from_str(cfg_json)
        .map_err(|e| ImageGenError::Config(format!("config parse: {e}")))?;
    let mut model = ImageTransformer::from_config(cfg.into());
    model.conditioning = metadata.get("conditioning").map(|s| serde_json::from_str(s))
        .transpose().map_err(|e| ImageGenError::Config(format!("conditioning: {e}")))?
        .unwrap_or_default();
    fill_model_from_st(&mut model, &st)?;
    Ok(model)
}

/// Load model + optimizer. Returns the trained-up AdamW state.
pub fn load_with_optimizer(path: &Path) -> Result<(ImageTransformer, AdamW)> {
    let model = load_model(path)?;
    let optim_path = path.with_extension("optim.safetensors");
    let bytes = std::fs::read(&optim_path)?;
    let st = SafeTensors::deserialize(&bytes)?;
    let (_, raw_meta) = SafeTensors::read_metadata(&bytes)?;
    let metadata = raw_meta.metadata().clone().unwrap_or_default();
    let opt_cfg = crate::optim::AdamWConfig {
        lr: metadata.get("lr").and_then(|s| s.parse().ok()).unwrap_or(3e-4),
        beta1: metadata.get("beta1").and_then(|s| s.parse().ok()).unwrap_or(0.9),
        beta2: metadata.get("beta2").and_then(|s| s.parse().ok()).unwrap_or(0.95),
        eps: metadata.get("eps").and_then(|s| s.parse().ok()).unwrap_or(1e-8),
        weight_decay: metadata.get("weight_decay").and_then(|s| s.parse().ok()).unwrap_or(0.1),
    };
    let schedule = match metadata.get("lr_schedule").map(|s| s.as_str()) {
        Some("cosine") => LrSchedule::Cosine {
            base_lr: metadata
                .get("base_lr")
                .and_then(|s| s.parse().ok())
                .unwrap_or(opt_cfg.lr),
            min_lr: metadata
                .get("min_lr")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0),
            warmup_steps: metadata
                .get("warmup_steps")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            total_steps: metadata
                .get("total_steps")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
        },
        _ => LrSchedule::Constant,
    };
    let mut opt = AdamW::with_schedule(&model, opt_cfg, schedule);
    opt.step = metadata.get("optimizer_step").and_then(|s| s.parse().ok()).unwrap_or(0);
    fill_optimizer_from_st(&mut opt, &st)?;
    Ok((model, opt))
}

fn fill_model_from_st(model: &mut ImageTransformer, st: &SafeTensors) -> Result<()> {
    fill_vec(st, "embed", &mut model.embed)?;
    fill_vec(st, "pos_embed", &mut model.pos_embed)?;
    fill_vec(st, "final_norm.gamma", &mut model.final_norm.gamma)?;
    fill_vec(st, "lm_head.weight", &mut model.lm_head.weight)?;
    let d = model.config.hidden_size;
    for (i, b) in model.blocks.iter_mut().enumerate() {
        let p = format!("blocks.{i}.");
        fill_vec(st, &format!("{p}norm_attn.gamma"), &mut b.norm_attn.gamma)?;
        fill_vec(st, &format!("{p}q_proj.weight"), &mut b.q_proj.weight)?;
        fill_vec(st, &format!("{p}k_proj.weight"), &mut b.k_proj.weight)?;
        fill_vec(st, &format!("{p}v_proj.weight"), &mut b.v_proj.weight)?;
        if let Some(ref mut ldr) = b.o_proj_ldr {
            fill_slice(st, &format!("{p}o_proj_ldr.g"), ldr.g_mut())?;
            fill_slice(st, &format!("{p}o_proj_ldr.h"), ldr.h_mut())?;
        } else {
            fill_vec(st, &format!("{p}o_proj.weight"), &mut b.o_proj.weight)?;
        }
        if let Some(ref mut rotor) = b.cayley_rotor {
            fill_vec(st, &format!("{p}cayley.u"), &mut rotor.u)?;
            fill_vec(st, &format!("{p}cayley.v"), &mut rotor.v)?;
        }
        if let Ok(ty) = st.tensor(&format!("{p}attn_wy.y")) {
            let n_y = ty.data().len() / 4;
            if d > 0 && n_y % d == 0 && n_y > 0 {
                let k = n_y / d;
                let y = bytes_to_f32(ty.data(), ty.dtype(), n_y)?;
                let mut t = vec![0.0_f32; k * k];
                fill_vec(st, &format!("{p}attn_wy.t"), &mut t)?;
                b.attn_wy = Some(CompactWy { y, t, dim: d, k });
            }
        }
        fill_vec(st, &format!("{p}norm_mlp.gamma"), &mut b.norm_mlp.gamma)?;
        if let Some(ref mut etf) = b.etf_mlp {
            fill_slice(st, &format!("{p}etf.gate_scale"), etf.gate_scale_mut())?;
            fill_slice(st, &format!("{p}etf.gate_bias"), etf.gate_bias_mut())?;
            fill_slice(st, &format!("{p}etf.out_scale"), etf.out_scale_mut())?;
        } else if let Some(ref mut symp) = b.symplectic {
            for (l, sb) in symp.blocks.iter_mut().enumerate() {
                fill_vec(st, &format!("{p}symp.{l}.w_v"), &mut sb.w_v)?;
                fill_vec(st, &format!("{p}symp.{l}.b_v"), &mut sb.b_v)?;
                fill_vec(st, &format!("{p}symp.{l}.w_t"), &mut sb.w_t)?;
                fill_vec(st, &format!("{p}symp.{l}.b_t"), &mut sb.b_t)?;
            }
        } else {
            fill_vec(st, &format!("{p}mlp_gate.weight"), &mut b.mlp_gate.weight)?;
            fill_vec(st, &format!("{p}mlp_up.weight"), &mut b.mlp_up.weight)?;
            fill_vec(st, &format!("{p}mlp_down.weight"), &mut b.mlp_down.weight)?;
        }
    }
    Ok(())
}

fn fill_optimizer_from_st(opt: &mut AdamW, st: &SafeTensors) -> Result<()> {
    fill_pair(st, "embed", &mut opt.m.embed, &mut opt.v.embed)?;
    fill_pair(st, "pos_embed", &mut opt.m.pos_embed, &mut opt.v.pos_embed)?;
    fill_pair(st, "final_norm.gamma", &mut opt.m.final_norm_gamma, &mut opt.v.final_norm_gamma)?;
    fill_pair(st, "lm_head.weight", &mut opt.m.lm_head_w, &mut opt.v.lm_head_w)?;
    let nb = opt.m.blocks.len();
    for i in 0..nb {
        let p = format!("blocks.{i}.");
        let (mb, vb) = (&mut opt.m.blocks[i], &mut opt.v.blocks[i]);
        fill_pair(st, &format!("{p}norm_attn.gamma"), &mut mb.norm_attn_gamma, &mut vb.norm_attn_gamma)?;
        fill_pair(st, &format!("{p}q_proj.weight"), &mut mb.q_proj_w, &mut vb.q_proj_w)?;
        fill_pair(st, &format!("{p}k_proj.weight"), &mut mb.k_proj_w, &mut vb.k_proj_w)?;
        fill_pair(st, &format!("{p}v_proj.weight"), &mut mb.v_proj_w, &mut vb.v_proj_w)?;
        if let (Some(mg), Some(vg), Some(mh), Some(vh)) = (
            mb.o_proj_ldr_dg.as_mut(),
            vb.o_proj_ldr_dg.as_mut(),
            mb.o_proj_ldr_dh.as_mut(),
            vb.o_proj_ldr_dh.as_mut(),
        ) {
            fill_pair(st, &format!("{p}o_proj_ldr.g"), mg, vg)?;
            fill_pair(st, &format!("{p}o_proj_ldr.h"), mh, vh)?;
        } else {
            fill_pair(st, &format!("{p}o_proj.weight"), &mut mb.o_proj_w, &mut vb.o_proj_w)?;
        }
        if let (Some(mu), Some(vu), Some(mv), Some(vv)) = (
            mb.cayley_du.as_mut(),
            vb.cayley_du.as_mut(),
            mb.cayley_dv.as_mut(),
            vb.cayley_dv.as_mut(),
        ) {
            fill_pair(st, &format!("{p}cayley.u"), mu, vu)?;
            fill_pair(st, &format!("{p}cayley.v"), mv, vv)?;
        }
        fill_pair(st, &format!("{p}norm_mlp.gamma"), &mut mb.norm_mlp_gamma, &mut vb.norm_mlp_gamma)?;
        if let (Some(me), Some(ve)) = (mb.etf_mlp.as_mut(), vb.etf_mlp.as_mut()) {
            fill_pair(st, &format!("{p}etf.gate_scale"), &mut me.d_gate_scale, &mut ve.d_gate_scale)?;
            fill_pair(st, &format!("{p}etf.gate_bias"), &mut me.d_gate_bias, &mut ve.d_gate_bias)?;
            fill_pair(st, &format!("{p}etf.out_scale"), &mut me.d_out_scale, &mut ve.d_out_scale)?;
        } else if let (Some(ms), Some(vs)) = (mb.symplectic.as_mut(), vb.symplectic.as_mut()) {
            for (l, (msb, vsb)) in ms.iter_mut().zip(vs.iter_mut()).enumerate() {
                fill_pair(st, &format!("{p}symp.{l}.w_v"), &mut msb.dw_v, &mut vsb.dw_v)?;
                fill_pair(st, &format!("{p}symp.{l}.b_v"), &mut msb.db_v, &mut vsb.db_v)?;
                fill_pair(st, &format!("{p}symp.{l}.w_t"), &mut msb.dw_t, &mut vsb.dw_t)?;
                fill_pair(st, &format!("{p}symp.{l}.b_t"), &mut msb.db_t, &mut vsb.db_t)?;
            }
        } else {
            fill_pair(st, &format!("{p}mlp_gate.weight"), &mut mb.mlp_gate_w, &mut vb.mlp_gate_w)?;
            fill_pair(st, &format!("{p}mlp_up.weight"), &mut mb.mlp_up_w, &mut vb.mlp_up_w)?;
            fill_pair(st, &format!("{p}mlp_down.weight"), &mut mb.mlp_down_w, &mut vb.mlp_down_w)?;
        }
    }
    Ok(())
}

fn fill_slice(st: &SafeTensors, name: &str, dst: &mut [f32]) -> Result<()> {
    let t = st.tensor(name)
        .map_err(|_| ImageGenError::MissingTensor(name.to_string()))?;
    let parsed = bytes_to_f32(t.data(), t.dtype(), dst.len())?;
    dst.copy_from_slice(&parsed);
    Ok(())
}

fn fill_vec(st: &SafeTensors, name: &str, dst: &mut Vec<f32>) -> Result<()> {
    fill_slice(st, name, dst.as_mut_slice())
}

fn fill_pair(st: &SafeTensors, base: &str, m: &mut Vec<f32>, v: &mut Vec<f32>) -> Result<()> {
    fill_vec(st, &format!("{base}.m"), m)?;
    fill_vec(st, &format!("{base}.v"), v)?;
    Ok(())
}

fn write_safetensors(
    model: &ImageTransformer,
    storage: HashMap<String, Vec<u8>>,
    path: &Path,
) -> Result<()> {
    let cfg_json = serde_json::to_string(&ConfigJson::from(&model.config))
        .map_err(|e| ImageGenError::Config(format!("config serialize: {e}")))?;
    let mut metadata: HashMap<String, String> = HashMap::new();
    metadata.insert("klearu_image_config".to_string(), cfg_json);
    metadata.insert("conditioning".into(), serde_json::to_string(&model.conditioning)
        .map_err(|e| ImageGenError::Config(e.to_string()))?);
    metadata.insert("klearu_image_version".to_string(), "0.1.0".to_string());
    write_safetensors_with_metadata(storage, path, Some(metadata))
}

fn write_safetensors_with_metadata(
    storage: HashMap<String, Vec<u8>>,
    path: &Path,
    metadata: Option<HashMap<String, String>>,
) -> Result<()> {
    // Build TensorView entries. Each view describes a 1-D tensor (we
    // flatten to vectors at write-time — the model's shape information
    // is implicit in the config).
    let mut views: Vec<(String, TensorView)> = Vec::with_capacity(storage.len());
    for (name, bytes) in storage.iter() {
        let n = bytes.len() / 4;
        let view = TensorView::new(Dtype::F32, vec![n], bytes.as_slice())
            .map_err(|e| ImageGenError::Unsupported(format!("tensor view: {e}")))?;
        views.push((name.clone(), view));
    }
    safetensors::serialize_to_file(views, &metadata, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grad::Gradients;
    use crate::optim::AdamWConfig;

    fn tiny_cfg() -> ImageTransformerConfig {
        ImageTransformerConfig {
            vocab_text: 100, vocab_image: 16,
            hidden_size: 16, num_layers: 1, num_heads: 4,
            mlp_intermediate: 32, max_text_len: 4,
            image_grid_h: 2, image_grid_w: 2,
            bos_token: 100, sep_image_token: 101, eos_token: 102,
            rms_norm_eps: 1e-5, rope_theta: 10_000.0,
            stable_image_positions: false,
            use_rope_2d: false,
            ..ImageTransformerConfig::baseline_50m()
        }
    }

    #[test]
    fn legacy_config_defaults_to_absolute_positions() {
        let mut json = serde_json::to_value(ConfigJson::from(&tiny_cfg())).unwrap();
        let obj = json.as_object_mut().unwrap();
        obj.remove("stable_image_positions");
        obj.remove("use_rope_2d");
        obj.remove("mlp_type");
        obj.remove("cayley_rotor_rank");
        obj.remove("ldr_proj_rank");
        obj.remove("wy_precond_rank");
        obj.remove("tropical_attn_topk");
        let parsed: ConfigJson = serde_json::from_value(json).unwrap();
        assert!(!parsed.stable_image_positions);
        assert!(!parsed.use_rope_2d);
        assert_eq!(parsed.mlp_type, ExoticMlpType::SwiGlu);
        assert_eq!(parsed.cayley_rotor_rank, 0);
        assert_eq!(parsed.ldr_proj_rank, 0);
        assert_eq!(parsed.wy_precond_rank, 0);
        assert_eq!(parsed.tropical_attn_topk, 0);
    }

    #[test]
    fn model_round_trip() {
        let cfg = tiny_cfg();
        let mut model = ImageTransformer::from_config(cfg.clone());
        // Put recognizable values in.
        for (i, w) in model.embed.iter_mut().enumerate() { *w = i as f32 * 0.01; }
        for (i, w) in model.lm_head.weight.iter_mut().enumerate() { *w = -(i as f32) * 0.02; }
        for b in model.blocks.iter_mut() {
            for (i, w) in b.q_proj.weight.iter_mut().enumerate() { *w = i as f32 * 0.001; }
        }
        let tmp = std::env::temp_dir().join("klearu_image_ckpt_test.safetensors");
        save_model(&model, &tmp).expect("save");
        let loaded = load_model(&tmp).expect("load");
        // Verify identical.
        assert_eq!(loaded.embed, model.embed);
        assert_eq!(loaded.lm_head.weight, model.lm_head.weight);
        assert_eq!(loaded.blocks[0].q_proj.weight, model.blocks[0].q_proj.weight);
        // Config preserved.
        assert_eq!(loaded.config.hidden_size, cfg.hidden_size);
        assert_eq!(loaded.config.num_layers, cfg.num_layers);
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn optimizer_round_trip() {
        let cfg = tiny_cfg();
        let mut model = ImageTransformer::from_config(cfg.clone());
        for w in model.embed.iter_mut() { *w = 0.1; }
        let mut opt = AdamW::new(&model, AdamWConfig::default());
        // Take one step to populate m and v.
        let mut grad = Gradients::zeros_for(&model);
        for g in grad.embed.iter_mut() { *g = 0.05; }
        opt.step(&mut model, &grad);

        let tmp = std::env::temp_dir().join("klearu_image_opt_test.safetensors");
        save_with_optimizer(&model, &opt, &tmp).expect("save");
        let (m2, o2) = load_with_optimizer(&tmp).expect("load");
        assert_eq!(m2.embed[0], model.embed[0], "model weights round-trip");
        assert!((o2.m.embed[0] - opt.m.embed[0]).abs() < 1e-7,
            "optimizer m round-trip: {} vs {}", o2.m.embed[0], opt.m.embed[0]);
        assert_eq!(o2.step, opt.step, "step counter round-trip");
        std::fs::remove_file(&tmp).ok();
        std::fs::remove_file(tmp.with_extension("optim.safetensors")).ok();
    }
}
