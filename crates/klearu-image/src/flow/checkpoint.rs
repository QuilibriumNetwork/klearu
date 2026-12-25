//! Atomic `.safetensors` checkpoint I/O (model + optional EMA + companion optimizer)
//! and packed continuous-latent dataset loader ([`FlowDataset`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rand::{Rng, SeedableRng};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};

use crate::error::{ImageGenError, Result};
use crate::flow::model::{patchify_latents, FlowConfig, FlowImageTransformer, FlowLinear};
use crate::flow::optim::{FlowAdamW, FlowAdamWConfig, FlowEma, FlowGradients, FlowLinearGrad};
use crate::optim::LrSchedule;
use klearu_accel::wy::CompactWy;

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8], dtype: Dtype, n: usize) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            if bytes.len() != n * 4 {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("{} f32 bytes", n * 4),
                    got: format!("{}", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        Dtype::F16 => {
            if bytes.len() != n * 2 {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("{} f16 bytes", n * 2),
                    got: format!("{}", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(2) {
                out.push(half::f16::from_le_bytes([c[0], c[1]]).to_f32());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            if bytes.len() != n * 2 {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("{} bf16 bytes", n * 2),
                    got: format!("{}", bytes.len()),
                });
            }
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(2) {
                out.push(half::bf16::from_le_bytes([c[0], c[1]]).to_f32());
            }
            Ok(out)
        }
        other => Err(ImageGenError::Unsupported(format!("unsupported dtype {other:?}"))),
    }
}

/// Write bytes atomically via `<path>.tmp` then rename.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn optim_path_for(model_path: &Path) -> PathBuf {
    let s = model_path.to_string_lossy();
    if let Some(stem) = s.strip_suffix(".safetensors") {
        PathBuf::from(format!("{stem}.optim.safetensors"))
    } else {
        PathBuf::from(format!("{s}.optim.safetensors"))
    }
}

fn collect_model_tensors(
    model: &FlowImageTransformer,
    prefix: &str,
    out: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
) {
    fn push(
        out: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        name: String,
        shape: Vec<usize>,
        data: &[f32],
    ) {
        out.push((format!("{prefix}{name}"), shape, f32_to_bytes(data)));
    }
    fn push_lin(
        out: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        name: &str,
        lin: &FlowLinear,
    ) {
        push(
            out,
            prefix,
            format!("{name}.weight"),
            vec![lin.out_features, lin.in_features],
            &lin.weight,
        );
        if let Some(ref b) = lin.bias {
            push(out, prefix, format!("{name}.bias"), vec![lin.out_features], b);
        }
    }

    let d = model.config.hidden_size;
    let dh = model.config.head_dim();
    push_lin(out, prefix, "patch_in", &model.patch_in);
    push(out, prefix, "ref_type_embed".into(), vec![d], &model.ref_type_embed);
    push_lin(out, prefix, "text_in", &model.text_in);
    push(out, prefix, "text_in_norm.gamma".into(), vec![d], &model.text_in_norm.gamma);
    push(out, prefix, "null_text_embed".into(), vec![d], &model.null_text_embed);
    push_lin(out, prefix, "pooled_in", &model.pooled_in);
    push(out, prefix, "null_pooled_embed".into(), vec![d], &model.null_pooled_embed);
    push_lin(out, prefix, "t_mlp1", &model.t_mlp1);
    push_lin(out, prefix, "t_mlp2", &model.t_mlp2);
    push_lin(out, prefix, "shared_adaln", &model.shared_adaln);

    for (i, blk) in model.blocks.iter().enumerate() {
        push(out, prefix, format!("blk.{i}.adaln_bias"), vec![6 * d], &blk.adaln_bias);
        push_lin(out, prefix, &format!("blk.{i}.qkv_proj"), &blk.qkv_proj);
        push(out, prefix, format!("blk.{i}.q_norm.gamma"), vec![dh], &blk.q_norm.gamma);
        push(out, prefix, format!("blk.{i}.k_norm.gamma"), vec![dh], &blk.k_norm.gamma);
        if let Some(ref ldr) = blk.o_proj_ldr {
            push(out, prefix, format!("blk.{i}.o_proj_ldr.g"), vec![ldr.alpha, ldr.n], ldr.g());
            push(out, prefix, format!("blk.{i}.o_proj_ldr.h"), vec![ldr.alpha, ldr.n], ldr.h());
        } else {
            push_lin(out, prefix, &format!("blk.{i}.o_proj"), &blk.o_proj);
        }
        if let Some(ref rotor) = blk.cayley_rotor {
            push(out, prefix, format!("blk.{i}.cayley.u"), vec![rotor.dim, rotor.rank], &rotor.u);
            push(out, prefix, format!("blk.{i}.cayley.v"), vec![rotor.dim, rotor.rank], &rotor.v);
        }
        if let Some(ref wy) = blk.attn_wy {
            if wy.k > 0 {
                push(out, prefix, format!("blk.{i}.attn_wy.y"), vec![wy.dim, wy.k], &wy.y);
                push(out, prefix, format!("blk.{i}.attn_wy.t"), vec![wy.k, wy.k], &wy.t);
            }
        }
        if let Some(ref etf) = blk.etf_mlp {
            let atoms = etf.num_atoms();
            push(out, prefix, format!("blk.{i}.etf.gate_scale"), vec![atoms], etf.gate_scale());
            push(out, prefix, format!("blk.{i}.etf.gate_bias"), vec![atoms], etf.gate_bias());
            push(out, prefix, format!("blk.{i}.etf.out_scale"), vec![atoms], etf.out_scale());
        } else if let Some(ref symp) = blk.symplectic {
            for (l, sb) in symp.blocks.iter().enumerate() {
                let half_d = sb.half_dim();
                push(out, prefix, format!("blk.{i}.symp.{l}.w_v"), vec![sb.hidden_dim, half_d], &sb.w_v);
                push(out, prefix, format!("blk.{i}.symp.{l}.b_v"), vec![sb.hidden_dim], &sb.b_v);
                push(out, prefix, format!("blk.{i}.symp.{l}.w_t"), vec![sb.hidden_dim, half_d], &sb.w_t);
                push(out, prefix, format!("blk.{i}.symp.{l}.b_t"), vec![sb.hidden_dim], &sb.b_t);
            }
        } else if let Some(ref ph) = blk.ph_mlp {
            for (k, pb) in ph.blocks.iter().enumerate() {
                let dm = pb.config.d_model;
                let rs = pb.config.skew_rank;
                let rd = pb.config.diss_rank;
                let pm = pb.config.port_dim;
                push(out, prefix, format!("blocks.{i}.ph.{k}.u_j"), vec![dm, rs], &pb.u_j);
                push(out, prefix, format!("blocks.{i}.ph.{k}.v_j"), vec![dm, rs], &pb.v_j);
                push(out, prefix, format!("blocks.{i}.ph.{k}.l_r"), vec![dm, rd], &pb.l_r);
                push(out, prefix, format!("blocks.{i}.ph.{k}.h_raw"), vec![dm], &pb.h_raw);
                push(out, prefix, format!("blocks.{i}.ph.{k}.alpha"), vec![dm], &pb.alpha);
                push(out, prefix, format!("blocks.{i}.ph.{k}.b_port"), vec![dm, pm], &pb.b_port);
            }
        } else {
            push_lin(out, prefix, &format!("blk.{i}.mlp_gu"), &blk.mlp_gu);
            push_lin(out, prefix, &format!("blk.{i}.mlp_down"), &blk.mlp_down);
        }
    }

    push_lin(out, prefix, "final_adaln", &model.final_adaln);
    push_lin(out, prefix, "patch_out", &model.patch_out);
}

fn load_model_tensors(
    st: &SafeTensors<'_>,
    prefix: &str,
    model: &mut FlowImageTransformer,
) -> Result<()> {
    let read = |name: &str, expected: usize| -> Result<Vec<f32>> {
        let full = format!("{prefix}{name}");
        let view = st
            .tensor(&full)
            .map_err(|e| ImageGenError::Unsupported(format!("missing tensor {full}: {e}")))?;
        bytes_to_f32(view.data(), view.dtype(), expected)
    };
    let load_lin = |name: &str, lin: &mut FlowLinear| -> Result<()> {
        lin.weight = read(&format!("{name}.weight"), lin.out_features * lin.in_features)?;
        if let Some(ref mut b) = lin.bias {
            *b = read(&format!("{name}.bias"), lin.out_features)?;
        }
        Ok(())
    };

    let d = model.config.hidden_size;
    let dh = model.config.head_dim();
    load_lin("patch_in", &mut model.patch_in)?;
    model.ref_type_embed = read("ref_type_embed", d)?;
    load_lin("text_in", &mut model.text_in)?;
    model.text_in_norm.gamma = read("text_in_norm.gamma", d)?;
    model.null_text_embed = read("null_text_embed", d)?;
    load_lin("pooled_in", &mut model.pooled_in)?;
    model.null_pooled_embed = read("null_pooled_embed", d)?;
    load_lin("t_mlp1", &mut model.t_mlp1)?;
    load_lin("t_mlp2", &mut model.t_mlp2)?;
    load_lin("shared_adaln", &mut model.shared_adaln)?;

    for (i, blk) in model.blocks.iter_mut().enumerate() {
        blk.adaln_bias = read(&format!("blk.{i}.adaln_bias"), 6 * d)?;
        load_lin(&format!("blk.{i}.qkv_proj"), &mut blk.qkv_proj)?;
        blk.q_norm.gamma = read(&format!("blk.{i}.q_norm.gamma"), dh)?;
        blk.k_norm.gamma = read(&format!("blk.{i}.k_norm.gamma"), dh)?;
        if let Some(ref mut ldr) = blk.o_proj_ldr {
            let g_len = ldr.g().len();
            let h_len = ldr.h().len();
            ldr.g_mut().copy_from_slice(&read(&format!("blk.{i}.o_proj_ldr.g"), g_len)?);
            ldr.h_mut().copy_from_slice(&read(&format!("blk.{i}.o_proj_ldr.h"), h_len)?);
        } else {
            load_lin(&format!("blk.{i}.o_proj"), &mut blk.o_proj)?;
        }
        if let Some(ref mut rotor) = blk.cayley_rotor {
            rotor.u = read(&format!("blk.{i}.cayley.u"), rotor.u.len())?;
            rotor.v = read(&format!("blk.{i}.cayley.v"), rotor.v.len())?;
        }
        let wy_y_name = format!("{prefix}blk.{i}.attn_wy.y");
        if let Ok(vy) = st.tensor(&wy_y_name) {
            let sh = vy.shape();
            if sh.len() == 2 && sh[0] == d && sh[1] > 0 {
                let k = sh[1];
                let y = bytes_to_f32(vy.data(), vy.dtype(), d * k)?;
                let t = read(&format!("blk.{i}.attn_wy.t"), k * k)?;
                blk.attn_wy = Some(CompactWy { y, t, dim: d, k });
            }
        }
        if let Some(ref mut etf) = blk.etf_mlp {
            let atoms = etf.num_atoms();
            etf.gate_scale_mut().copy_from_slice(&read(&format!("blk.{i}.etf.gate_scale"), atoms)?);
            etf.gate_bias_mut().copy_from_slice(&read(&format!("blk.{i}.etf.gate_bias"), atoms)?);
            etf.out_scale_mut().copy_from_slice(&read(&format!("blk.{i}.etf.out_scale"), atoms)?);
        } else if let Some(ref mut symp) = blk.symplectic {
            for (l, sb) in symp.blocks.iter_mut().enumerate() {
                sb.w_v = read(&format!("blk.{i}.symp.{l}.w_v"), sb.w_v.len())?;
                sb.b_v = read(&format!("blk.{i}.symp.{l}.b_v"), sb.b_v.len())?;
                sb.w_t = read(&format!("blk.{i}.symp.{l}.w_t"), sb.w_t.len())?;
                sb.b_t = read(&format!("blk.{i}.symp.{l}.b_t"), sb.b_t.len())?;
            }
        } else if let Some(ref mut ph) = blk.ph_mlp {
            for (k, pb) in ph.blocks.iter_mut().enumerate() {
                pb.u_j = read(&format!("blocks.{i}.ph.{k}.u_j"), pb.u_j.len())?;
                pb.v_j = read(&format!("blocks.{i}.ph.{k}.v_j"), pb.v_j.len())?;
                pb.l_r = read(&format!("blocks.{i}.ph.{k}.l_r"), pb.l_r.len())?;
                pb.h_raw = read(&format!("blocks.{i}.ph.{k}.h_raw"), pb.h_raw.len())?;
                pb.alpha = read(&format!("blocks.{i}.ph.{k}.alpha"), pb.alpha.len())?;
                pb.b_port = read(&format!("blocks.{i}.ph.{k}.b_port"), pb.b_port.len())?;
            }
        } else {
            load_lin(&format!("blk.{i}.mlp_gu"), &mut blk.mlp_gu)?;
            load_lin(&format!("blk.{i}.mlp_down"), &mut blk.mlp_down)?;
        }
    }

    load_lin("final_adaln", &mut model.final_adaln)?;
    load_lin("patch_out", &mut model.patch_out)?;
    Ok(())
}

fn collect_grad_tensors(
    g: &FlowGradients,
    prefix: &str,
    out: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
) {
    fn push(
        out: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        name: String,
        data: &[f32],
    ) {
        out.push((format!("{prefix}{name}"), vec![data.len()], f32_to_bytes(data)));
    }
    fn push_lin(
        out: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        name: &str,
        lin: &FlowLinearGrad,
    ) {
        push(out, prefix, format!("{name}.weight"), &lin.weight);
        if let Some(ref b) = lin.bias {
            push(out, prefix, format!("{name}.bias"), b);
        }
    }

    push_lin(out, prefix, "patch_in", &g.patch_in);
    push(out, prefix, "ref_type_embed".into(), &g.ref_type_embed);
    push_lin(out, prefix, "text_in", &g.text_in);
    push(out, prefix, "text_in_norm.gamma".into(), &g.text_in_norm_gamma);
    push(out, prefix, "null_text_embed".into(), &g.null_text_embed);
    push_lin(out, prefix, "pooled_in", &g.pooled_in);
    push(out, prefix, "null_pooled_embed".into(), &g.null_pooled_embed);
    push_lin(out, prefix, "t_mlp1", &g.t_mlp1);
    push_lin(out, prefix, "t_mlp2", &g.t_mlp2);
    push_lin(out, prefix, "shared_adaln", &g.shared_adaln);

    for (i, blk) in g.blocks.iter().enumerate() {
        push(out, prefix, format!("blk.{i}.adaln_bias"), &blk.adaln_bias);
        push_lin(out, prefix, &format!("blk.{i}.qkv_proj"), &blk.qkv_proj);
        push(out, prefix, format!("blk.{i}.q_norm.gamma"), &blk.q_norm_gamma);
        push(out, prefix, format!("blk.{i}.k_norm.gamma"), &blk.k_norm_gamma);
        if let (Some(dg), Some(dh)) = (blk.o_proj_ldr_dg.as_ref(), blk.o_proj_ldr_dh.as_ref()) {
            push(out, prefix, format!("blk.{i}.o_proj_ldr.g"), dg);
            push(out, prefix, format!("blk.{i}.o_proj_ldr.h"), dh);
        } else {
            push_lin(out, prefix, &format!("blk.{i}.o_proj"), &blk.o_proj);
        }
        if let (Some(du), Some(dv)) = (blk.cayley_du.as_ref(), blk.cayley_dv.as_ref()) {
            push(out, prefix, format!("blk.{i}.cayley.u"), du);
            push(out, prefix, format!("blk.{i}.cayley.v"), dv);
        }
        if let Some(ref etf) = blk.etf_mlp {
            push(out, prefix, format!("blk.{i}.etf.gate_scale"), &etf.d_gate_scale);
            push(out, prefix, format!("blk.{i}.etf.gate_bias"), &etf.d_gate_bias);
            push(out, prefix, format!("blk.{i}.etf.out_scale"), &etf.d_out_scale);
        } else if let Some(ref symp) = blk.symplectic {
            for (l, sb) in symp.iter().enumerate() {
                push(out, prefix, format!("blk.{i}.symp.{l}.w_v"), &sb.dw_v);
                push(out, prefix, format!("blk.{i}.symp.{l}.b_v"), &sb.db_v);
                push(out, prefix, format!("blk.{i}.symp.{l}.w_t"), &sb.dw_t);
                push(out, prefix, format!("blk.{i}.symp.{l}.b_t"), &sb.db_t);
            }
        } else if let Some(ref ph) = blk.ph_mlp {
            for (k, pb) in ph.iter().enumerate() {
                push(out, prefix, format!("blocks.{i}.ph.{k}.u_j"), &pb.d_u_j);
                push(out, prefix, format!("blocks.{i}.ph.{k}.v_j"), &pb.d_v_j);
                push(out, prefix, format!("blocks.{i}.ph.{k}.l_r"), &pb.d_l_r);
                push(out, prefix, format!("blocks.{i}.ph.{k}.h_raw"), &pb.d_h_raw);
                push(out, prefix, format!("blocks.{i}.ph.{k}.alpha"), &pb.d_alpha);
                push(out, prefix, format!("blocks.{i}.ph.{k}.b_port"), &pb.d_b);
            }
        } else {
            push_lin(out, prefix, &format!("blk.{i}.mlp_gu"), &blk.mlp_gu);
            push_lin(out, prefix, &format!("blk.{i}.mlp_down"), &blk.mlp_down);
        }
    }

    push_lin(out, prefix, "final_adaln", &g.final_adaln);
    push_lin(out, prefix, "patch_out", &g.patch_out);
}

fn load_grad_tensors(st: &SafeTensors<'_>, prefix: &str, g: &mut FlowGradients) -> Result<()> {
    let read = |name: &str, expected: usize| -> Result<Vec<f32>> {
        let full = format!("{prefix}{name}");
        let view = st
            .tensor(&full)
            .map_err(|e| ImageGenError::Unsupported(format!("missing optim tensor {full}: {e}")))?;
        bytes_to_f32(view.data(), view.dtype(), expected)
    };
    let load_lin = |name: &str, lin: &mut FlowLinearGrad| -> Result<()> {
        lin.weight = read(&format!("{name}.weight"), lin.weight.len())?;
        if let Some(ref mut b) = lin.bias {
            *b = read(&format!("{name}.bias"), b.len())?;
        }
        Ok(())
    };

    load_lin("patch_in", &mut g.patch_in)?;
    g.ref_type_embed = read("ref_type_embed", g.ref_type_embed.len())?;
    load_lin("text_in", &mut g.text_in)?;
    g.text_in_norm_gamma = read("text_in_norm.gamma", g.text_in_norm_gamma.len())?;
    g.null_text_embed = read("null_text_embed", g.null_text_embed.len())?;
    load_lin("pooled_in", &mut g.pooled_in)?;
    g.null_pooled_embed = read("null_pooled_embed", g.null_pooled_embed.len())?;
    load_lin("t_mlp1", &mut g.t_mlp1)?;
    load_lin("t_mlp2", &mut g.t_mlp2)?;
    load_lin("shared_adaln", &mut g.shared_adaln)?;

    for (i, blk) in g.blocks.iter_mut().enumerate() {
        blk.adaln_bias = read(&format!("blk.{i}.adaln_bias"), blk.adaln_bias.len())?;
        load_lin(&format!("blk.{i}.qkv_proj"), &mut blk.qkv_proj)?;
        blk.q_norm_gamma = read(&format!("blk.{i}.q_norm.gamma"), blk.q_norm_gamma.len())?;
        blk.k_norm_gamma = read(&format!("blk.{i}.k_norm.gamma"), blk.k_norm_gamma.len())?;
        if let (Some(dg), Some(dh)) = (blk.o_proj_ldr_dg.as_mut(), blk.o_proj_ldr_dh.as_mut()) {
            *dg = read(&format!("blk.{i}.o_proj_ldr.g"), dg.len())?;
            *dh = read(&format!("blk.{i}.o_proj_ldr.h"), dh.len())?;
        } else {
            load_lin(&format!("blk.{i}.o_proj"), &mut blk.o_proj)?;
        }
        if let (Some(du), Some(dv)) = (blk.cayley_du.as_mut(), blk.cayley_dv.as_mut()) {
            *du = read(&format!("blk.{i}.cayley.u"), du.len())?;
            *dv = read(&format!("blk.{i}.cayley.v"), dv.len())?;
        }
        if let Some(ref mut etf) = blk.etf_mlp {
            etf.d_gate_scale = read(&format!("blk.{i}.etf.gate_scale"), etf.d_gate_scale.len())?;
            etf.d_gate_bias = read(&format!("blk.{i}.etf.gate_bias"), etf.d_gate_bias.len())?;
            etf.d_out_scale = read(&format!("blk.{i}.etf.out_scale"), etf.d_out_scale.len())?;
        } else if let Some(ref mut symp) = blk.symplectic {
            for (l, sb) in symp.iter_mut().enumerate() {
                sb.dw_v = read(&format!("blk.{i}.symp.{l}.w_v"), sb.dw_v.len())?;
                sb.db_v = read(&format!("blk.{i}.symp.{l}.b_v"), sb.db_v.len())?;
                sb.dw_t = read(&format!("blk.{i}.symp.{l}.w_t"), sb.dw_t.len())?;
                sb.db_t = read(&format!("blk.{i}.symp.{l}.b_t"), sb.db_t.len())?;
            }
        } else if let Some(ref mut ph) = blk.ph_mlp {
            for (k, pb) in ph.iter_mut().enumerate() {
                pb.d_u_j = read(&format!("blocks.{i}.ph.{k}.u_j"), pb.d_u_j.len())?;
                pb.d_v_j = read(&format!("blocks.{i}.ph.{k}.v_j"), pb.d_v_j.len())?;
                pb.d_l_r = read(&format!("blocks.{i}.ph.{k}.l_r"), pb.d_l_r.len())?;
                pb.d_h_raw = read(&format!("blocks.{i}.ph.{k}.h_raw"), pb.d_h_raw.len())?;
                pb.d_alpha = read(&format!("blocks.{i}.ph.{k}.alpha"), pb.d_alpha.len())?;
                pb.d_b = read(&format!("blocks.{i}.ph.{k}.b_port"), pb.d_b.len())?;
            }
        } else {
            load_lin(&format!("blk.{i}.mlp_gu"), &mut blk.mlp_gu)?;
            load_lin(&format!("blk.{i}.mlp_down"), &mut blk.mlp_down)?;
        }
    }

    load_lin("final_adaln", &mut g.final_adaln)?;
    load_lin("patch_out", &mut g.patch_out)?;
    Ok(())
}

/// Atomically save [`FlowImageTransformer`] (and optional [`FlowEma`] shadow weights)
/// to a single self-contained `.safetensors` file.
pub fn save_flow_model(
    model: &FlowImageTransformer,
    ema: Option<&FlowEma>,
    path: &Path,
) -> Result<()> {
    let mut owned = Vec::new();
    collect_model_tensors(model, "", &mut owned);
    let mut metadata = HashMap::new();
    metadata.insert("format".into(), "klearu-flow-v1".into());
    metadata.insert(
        "config_json".into(),
        serde_json::to_string(&model.config)
            .map_err(|e| ImageGenError::Config(format!("serialize FlowConfig: {e}")))?,
    );
    if let Some(e) = ema {
        collect_model_tensors(&e.shadow, "ema.", &mut owned);
        metadata.insert("has_ema".into(), "true".into());
        metadata.insert("ema_decay".into(), format!("{}", e.decay));
        metadata.insert("ema_updates".into(), format!("{}", e.updates));
    } else {
        metadata.insert("has_ema".into(), "false".into());
    }

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(name, shape, data)| {
            let tv = TensorView::new(Dtype::F32, shape.clone(), data)
                .map_err(|e| ImageGenError::Unsupported(format!("TensorView {name}: {e}")))?;
            Ok((name.as_str(), tv))
        })
        .collect::<Result<Vec<_>>>()?;

    let serialized = safetensors::serialize(views, &Some(metadata))
        .map_err(|e| ImageGenError::Unsupported(format!("safetensors serialize: {e}")))?;
    write_atomic(path, &serialized)
}

/// Load a [`FlowImageTransformer`] (and optional embedded [`FlowEma`]) from `.safetensors`.
pub fn load_flow_model(path: &Path) -> Result<(FlowImageTransformer, Option<FlowEma>)> {
    let bytes = std::fs::read(path)?;
    let (_, header) = SafeTensors::read_metadata(&bytes)
        .map_err(|e| ImageGenError::Unsupported(format!("read_metadata: {e}")))?;
    let meta = header
        .metadata()
        .as_ref()
        .ok_or_else(|| ImageGenError::Config("checkpoint missing safetensors metadata".into()))?;
    let cfg_json = meta
        .get("config_json")
        .ok_or_else(|| ImageGenError::Config("checkpoint missing config_json".into()))?;
    let cfg: FlowConfig = serde_json::from_str(cfg_json)
        .map_err(|e| ImageGenError::Config(format!("parse FlowConfig: {e}")))?;

    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| ImageGenError::Unsupported(format!("safetensors deserialize: {e}")))?;
    let mut model = FlowImageTransformer::from_config(cfg.clone())?;
    load_model_tensors(&st, "", &mut model)?;

    let ema = if meta.get("has_ema").map(String::as_str) == Some("true") {
        let mut shadow = FlowImageTransformer::from_config(cfg)?;
        load_model_tensors(&st, "ema.", &mut shadow)?;
        let decay = meta
            .get("ema_decay")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.995);
        let updates = meta
            .get("ema_updates")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        Some(FlowEma {
            shadow,
            decay,
            updates,
        })
    } else {
        None
    };

    Ok((model, ema))
}

#[derive(serde::Serialize, serde::Deserialize)]
struct OptimMetaJson {
    step: u64,
    config: FlowAdamWConfig,
    schedule: ScheduleJson,
}

#[derive(serde::Serialize, serde::Deserialize)]
enum ScheduleJson {
    Constant,
    Cosine {
        base_lr: f32,
        min_lr: f32,
        warmup_steps: u64,
        total_steps: u64,
    },
}

impl From<&LrSchedule> for ScheduleJson {
    fn from(s: &LrSchedule) -> Self {
        match *s {
            LrSchedule::Constant => Self::Constant,
            LrSchedule::Cosine {
                base_lr,
                min_lr,
                warmup_steps,
                total_steps,
            } => Self::Cosine {
                base_lr,
                min_lr,
                warmup_steps,
                total_steps,
            },
        }
    }
}

impl From<ScheduleJson> for LrSchedule {
    fn from(s: ScheduleJson) -> Self {
        match s {
            ScheduleJson::Constant => Self::Constant,
            ScheduleJson::Cosine {
                base_lr,
                min_lr,
                warmup_steps,
                total_steps,
            } => Self::Cosine {
                base_lr,
                min_lr,
                warmup_steps,
                total_steps,
            },
        }
    }
}

/// Atomically save model (+ optional EMA) to `path` and AdamW state to `<stem>.optim.safetensors`.
pub fn save_flow_with_optimizer(
    model: &FlowImageTransformer,
    ema: Option<&FlowEma>,
    opt: &FlowAdamW,
    path: &Path,
) -> Result<()> {
    save_flow_model(model, ema, path)?;

    let mut owned = Vec::new();
    collect_grad_tensors(&opt.m, "m.", &mut owned);
    collect_grad_tensors(&opt.v, "v.", &mut owned);

    let meta_json = OptimMetaJson {
        step: opt.step,
        config: opt.config.clone(),
        schedule: (&opt.schedule).into(),
    };
    let mut metadata = HashMap::new();
    metadata.insert("format".into(), "klearu-flow-optim-v1".into());
    metadata.insert(
        "optim_json".into(),
        serde_json::to_string(&meta_json)
            .map_err(|e| ImageGenError::Config(format!("serialize optim meta: {e}")))?,
    );

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(name, shape, data)| {
            let tv = TensorView::new(Dtype::F32, shape.clone(), data)
                .map_err(|e| ImageGenError::Unsupported(format!("TensorView {name}: {e}")))?;
            Ok((name.as_str(), tv))
        })
        .collect::<Result<Vec<_>>>()?;

    let serialized = safetensors::serialize(views, &Some(metadata))
        .map_err(|e| ImageGenError::Unsupported(format!("optim serialize: {e}")))?;
    write_atomic(&optim_path_for(path), &serialized)
}

/// Load model, optional EMA, and companion optimizer state (if `.optim.safetensors` exists).
pub fn load_flow_with_optimizer(
    path: &Path,
    default_cfg: FlowAdamWConfig,
    default_schedule: LrSchedule,
) -> Result<(FlowImageTransformer, Option<FlowEma>, FlowAdamW)> {
    let (model, ema) = load_flow_model(path)?;
    let opt_path = optim_path_for(path);
    if !opt_path.exists() {
        let opt = FlowAdamW::with_schedule(&model, default_cfg, default_schedule);
        return Ok((model, ema, opt));
    }

    let bytes = std::fs::read(&opt_path)?;
    let (_, header) = SafeTensors::read_metadata(&bytes)
        .map_err(|e| ImageGenError::Unsupported(format!("optim read_metadata: {e}")))?;
    let meta = header
        .metadata()
        .as_ref()
        .ok_or_else(|| ImageGenError::Config("optim file missing metadata".into()))?;
    let optim_json = meta
        .get("optim_json")
        .ok_or_else(|| ImageGenError::Config("optim file missing optim_json".into()))?;
    let parsed: OptimMetaJson = serde_json::from_str(optim_json)
        .map_err(|e| ImageGenError::Config(format!("parse optim_json: {e}")))?;

    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| ImageGenError::Unsupported(format!("optim deserialize: {e}")))?;
    let mut opt = FlowAdamW::with_schedule(&model, parsed.config, parsed.schedule.into());
    opt.step = parsed.step;
    load_grad_tensors(&st, "m.", &mut opt.m)?;
    load_grad_tensors(&st, "v.", &mut opt.v)?;
    Ok((model, ema, opt))
}

// ============================================================================
// Packed continuous-latent + CLIP-embedding training corpus (FlowDataset)
// ============================================================================

/// Packed dataset of pre-encoded continuous VAE latents and frozen text
/// encoder embeddings stored in a single `.safetensors` file.
///
/// Expected tensor layout:
///   - `latents`:       `[N, C, H, W]` (f32 / f16 / bf16, scaled by `vae_scaling_factor`)
///   - `text_embeds`:   `[N, L_t, D_t]` (f32 / f16 / bf16)
///   - `pooled_embeds`: `[N, D_t]` (f32 / f16 / bf16)
///   - `latents_hflip`: optional `[N, C, H, W]` horizontally flipped continuous latents
///   - `ref_latents`:   optional `[N, C, H, W]` source/reference latents for in-context editing
#[derive(Clone)]
pub struct FlowDataset {
    pub num_examples: usize,
    pub latent_channels: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    pub l_text: usize,
    pub text_dim: usize,
    pub latents: Vec<f32>,
    pub latents_hflip: Option<Vec<f32>>,
    pub text_embeds: Vec<f32>,
    pub pooled_embeds: Vec<f32>,
    pub ref_latents: Option<Vec<f32>>,
}

impl FlowDataset {
    /// Load a packed continuous-latent dataset from `.safetensors`.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| ImageGenError::Unsupported(format!("dataset deserialize: {e}")))?;

        let lat_view = st
            .tensor("latents")
            .map_err(|e| ImageGenError::Config(format!("dataset missing 'latents': {e}")))?;
        let ls = lat_view.shape();
        if ls.len() != 4 {
            return Err(ImageGenError::ShapeMismatch {
                expected: "[N, C, H, W]".into(),
                got: format!("{ls:?}"),
            });
        }
        let (n, c, h, w) = (ls[0], ls[1], ls[2], ls[3]);
        let latents = bytes_to_f32(lat_view.data(), lat_view.dtype(), n * c * h * w)?;

        let txt_view = st
            .tensor("text_embeds")
            .map_err(|e| ImageGenError::Config(format!("dataset missing 'text_embeds': {e}")))?;
        let ts = txt_view.shape();
        if ts.len() != 3 || ts[0] != n {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("[{n}, L_t, D_t]"),
                got: format!("{ts:?}"),
            });
        }
        let (l_text, text_dim) = (ts[1], ts[2]);
        let text_embeds = bytes_to_f32(txt_view.data(), txt_view.dtype(), n * l_text * text_dim)?;

        let pool_view = st
            .tensor("pooled_embeds")
            .map_err(|e| ImageGenError::Config(format!("dataset missing 'pooled_embeds': {e}")))?;
        let ps = pool_view.shape();
        if ps != [n, text_dim] {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("[{n}, {text_dim}]"),
                got: format!("{ps:?}"),
            });
        }
        let pooled_embeds = bytes_to_f32(pool_view.data(), pool_view.dtype(), n * text_dim)?;

        let latents_hflip = if let Ok(v) = st.tensor("latents_hflip") {
            if v.shape() != [n, c, h, w] {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("[{n}, {c}, {h}, {w}]"),
                    got: format!("{:?}", v.shape()),
                });
            }
            Some(bytes_to_f32(v.data(), v.dtype(), n * c * h * w)?)
        } else {
            None
        };

        let ref_latents = if let Ok(v) = st.tensor("ref_latents") {
            if v.shape() != [n, c, h, w] {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("[{n}, {c}, {h}, {w}]"),
                    got: format!("{:?}", v.shape()),
                });
            }
            Some(bytes_to_f32(v.data(), v.dtype(), n * c * h * w)?)
        } else {
            None
        };

        Ok(Self {
            num_examples: n,
            latent_channels: c,
            latent_h: h,
            latent_w: w,
            l_text,
            text_dim,
            latents,
            latents_hflip,
            text_embeds,
            pooled_embeds,
            ref_latents,
        })
    }

    /// Atomically save this dataset to `.safetensors`.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut owned = vec![
            (
                "latents".to_string(),
                vec![
                    self.num_examples,
                    self.latent_channels,
                    self.latent_h,
                    self.latent_w,
                ],
                f32_to_bytes(&self.latents),
            ),
            (
                "text_embeds".to_string(),
                vec![self.num_examples, self.l_text, self.text_dim],
                f32_to_bytes(&self.text_embeds),
            ),
            (
                "pooled_embeds".to_string(),
                vec![self.num_examples, self.text_dim],
                f32_to_bytes(&self.pooled_embeds),
            ),
        ];
        if let Some(ref hf) = self.latents_hflip {
            owned.push((
                "latents_hflip".to_string(),
                vec![
                    self.num_examples,
                    self.latent_channels,
                    self.latent_h,
                    self.latent_w,
                ],
                f32_to_bytes(hf),
            ));
        }
        if let Some(ref rl) = self.ref_latents {
            owned.push((
                "ref_latents".to_string(),
                vec![
                    self.num_examples,
                    self.latent_channels,
                    self.latent_h,
                    self.latent_w,
                ],
                f32_to_bytes(rl),
            ));
        }
        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape, data)| {
                let tv = TensorView::new(Dtype::F32, shape.clone(), data)
                    .map_err(|e| ImageGenError::Unsupported(format!("dataset TensorView {name}: {e}")))?;
                Ok((name.as_str(), tv))
            })
            .collect::<Result<Vec<_>>>()?;
        let serialized = safetensors::serialize(views, &None)
            .map_err(|e| ImageGenError::Unsupported(format!("dataset serialize: {e}")))?;
        write_atomic(path, &serialized)
    }

    /// Generate a deterministic synthetic 4-class continuous-latent dataset for
    /// instant CPU training/overfit/conditioning tests without external files.
    pub fn synthetic_classes(
        cfg: &FlowConfig,
        num_examples: usize,
        l_text: usize,
        with_ref: bool,
        seed: u64,
    ) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let c = cfg.latent_channels;
        let h = cfg.latent_h;
        let w = cfg.latent_w;
        let td = cfg.text_dim;
        let per_lat = c * h * w;

        let mut latents = vec![0.0_f32; num_examples * per_lat];
        let mut text_embeds = vec![0.0_f32; num_examples * l_text * td];
        let mut pooled_embeds = vec![0.0_f32; num_examples * td];
        let mut ref_latents = if with_ref {
            Some(vec![0.0_f32; num_examples * per_lat])
        } else {
            None
        };

        // 4 distinct class prototype text directions.
        let mut class_text = vec![0.0_f32; 4 * td];
        for v in &mut class_text {
            *v = rng.gen_range(-1.0_f32..1.0_f32);
        }

        for i in 0..num_examples {
            let cls = i % 4;
            let lat_i = &mut latents[i * per_lat..(i + 1) * per_lat];
            for ch in 0..c {
                for y in 0..h {
                    for x in 0..w {
                        let fy = y as f32 / (h.max(1) as f32) - 0.5;
                        let fx = x as f32 / (w.max(1) as f32) - 0.5;
                        let val = match cls {
                            0 => (fy * 3.14).cos() * (if ch % 2 == 0 { 1.0 } else { -0.5 }),
                            1 => (fx * 3.14).sin() * (if ch % 2 == 0 { -0.8 } else { 1.0 }),
                            2 => ((fx * fx + fy * fy).sqrt() * 4.0).cos() * 0.9,
                            _ => (fx + fy) * (if ch % 2 == 0 { 1.2 } else { -1.2 }),
                        };
                        lat_i[ch * h * w + y * w + x] = val + rng.gen_range(-0.05_f32..0.05_f32);
                    }
                }
            }
            if let Some(ref mut rl) = ref_latents {
                let dst = &mut rl[i * per_lat..(i + 1) * per_lat];
                for (d_v, &s_v) in dst.iter_mut().zip(lat_i.iter()) {
                    *d_v = 0.7 * s_v + rng.gen_range(-0.1_f32..0.1_f32);
                }
            }

            let proto = &class_text[cls * td..(cls + 1) * td];
            pooled_embeds[i * td..(i + 1) * td].copy_from_slice(proto);
            for t in 0..l_text {
                let dst = &mut text_embeds[(i * l_text + t) * td..(i * l_text + t + 1) * td];
                let pos_scale = 1.0 - 0.5 * (t as f32 / l_text.max(1) as f32);
                for j in 0..td {
                    dst[j] = proto[j] * pos_scale + rng.gen_range(-0.02_f32..0.02_f32);
                }
            }
        }

        Self {
            num_examples,
            latent_channels: c,
            latent_h: h,
            latent_w: w,
            l_text,
            text_dim: td,
            latents,
            latents_hflip: None,
            text_embeds,
            pooled_embeds,
            ref_latents,
        }
    }

    /// Gather a microbatch of patchified clean latents, text embeddings, pooled
    /// embeddings, and optional reference latents.
    #[allow(clippy::type_complexity)]
    pub fn gather_batch(
        &self,
        cfg: &FlowConfig,
        indices: &[usize],
        hflip_flags: &[bool],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>)> {
        let batch = indices.len();
        if hflip_flags.len() != batch {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("hflip_flags len {batch}"),
                got: format!("{}", hflip_flags.len()),
            });
        }
        let c = self.latent_channels;
        let h = self.latent_h;
        let w = self.latent_w;
        let per_lat = c * h * w;
        let per_txt = self.l_text * self.text_dim;

        let mut nchw = vec![0.0_f32; batch * per_lat];
        let mut text = vec![0.0_f32; batch * per_txt];
        let mut pooled = vec![0.0_f32; batch * self.text_dim];
        let mut ref_nchw = self.ref_latents.as_ref().map(|_| vec![0.0_f32; batch * per_lat]);

        for (b, (&idx, &flip)) in indices.iter().zip(hflip_flags.iter()).enumerate() {
            if idx >= self.num_examples {
                return Err(ImageGenError::Config(format!(
                    "dataset index {idx} out of range {}",
                    self.num_examples
                )));
            }
            let dst_l = &mut nchw[b * per_lat..(b + 1) * per_lat];
            if flip {
                if let Some(ref hf) = self.latents_hflip {
                    dst_l.copy_from_slice(&hf[idx * per_lat..(idx + 1) * per_lat]);
                } else {
                    // Fallback: flip horizontally directly in latent space.
                    hflip_nchw_single(&self.latents[idx * per_lat..(idx + 1) * per_lat], dst_l, c, h, w);
                }
            } else {
                dst_l.copy_from_slice(&self.latents[idx * per_lat..(idx + 1) * per_lat]);
            }

            text[b * per_txt..(b + 1) * per_txt]
                .copy_from_slice(&self.text_embeds[idx * per_txt..(idx + 1) * per_txt]);
            pooled[b * self.text_dim..(b + 1) * self.text_dim]
                .copy_from_slice(&self.pooled_embeds[idx * self.text_dim..(idx + 1) * self.text_dim]);

            if let (Some(ref rl), Some(ref mut dst_r)) = (&self.ref_latents, &mut ref_nchw) {
                let src = &rl[idx * per_lat..(idx + 1) * per_lat];
                let dst = &mut dst_r[b * per_lat..(b + 1) * per_lat];
                if flip {
                    hflip_nchw_single(src, dst, c, h, w);
                } else {
                    dst.copy_from_slice(src);
                }
            }
        }

        let x1_patches = patchify_latents(cfg, &nchw, batch)?;
        let ref_patches = match ref_nchw {
            Some(ref r) => Some(patchify_latents(cfg, r, batch)?),
            None => None,
        };
        Ok((x1_patches, text, pooled, ref_patches))
    }
}

fn hflip_nchw_single(src: &[f32], dst: &mut [f32], c: usize, h: usize, w: usize) {
    for ci in 0..c {
        for y in 0..h {
            let row_off = ci * h * w + y * w;
            for x in 0..w {
                dst[row_off + x] = src[row_off + (w - 1 - x)];
            }
        }
    }
}
