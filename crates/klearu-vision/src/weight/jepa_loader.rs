//! Native `.safetensors` weight loaders for LeJEPA, I-JEPA, and V-JEPA 2 models.
//!
//! Supports all four public Hugging Face JEPA checkpoints directly with zero
//! Python conversion:
//! - `OK-AI/lejepa-vitb16-pretrain-in1k` (`model_type: "vitv2"`, 156 tensors)
//! - `facebook/ijepa_vith14_1k` (`model_type: "ijepa"`, 517 tensors)
//! - `facebook/vjepa2-vitl-fpc64-256` (`model_type: "vjepa2"`, 587 tensors)
//! - `facebook/vjepa2-vitg-fpc64-256` (`model_type: "vjepa2"`, 843 tensors)

use std::path::{Path, PathBuf};

use crate::error::{Result, VisionError};
use crate::model::jepa::{
    IJepaConfig, IJepaModel, JepaBlock, JepaConfig, JepaLinear, JepaModel, JepaQkvProj,
    LeJepaConfig, LeJepaModel, SigRegProjector, VJepa2Config, VJepa2Model,
};

use super::loader::{load_1d_into_vec, load_2d_into_store, SafeTensorsFile};

/// Auto-detect JEPA architecture from `config.json` (`model_type`) and load weights
/// from all `.safetensors` files in `model_dir`.
pub fn load_jepa_from_dir(model_dir: &Path) -> Result<JepaModel> {
    let config_str = std::fs::read_to_string(model_dir.join("config.json"))?;
    match JepaConfig::from_hf_config(&config_str)? {
        JepaConfig::LeJepa(_) => Ok(JepaModel::LeJepa(load_lejepa_model(model_dir)?)),
        JepaConfig::IJepa(_) => Ok(JepaModel::IJepa(load_ijepa_model(model_dir)?)),
        JepaConfig::VJepa2(_) => Ok(JepaModel::VJepa2(load_vjepa2_model(model_dir)?)),
    }
}

fn collect_safetensors_files(model_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(model_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            files.push(path);
        }
    }
    if files.is_empty() {
        return Err(VisionError::WeightLoad(format!(
            "No .safetensors files found in {}",
            model_dir.display()
        )));
    }
    files.sort();
    Ok(files)
}

fn load_linear_weight(lin: &mut JepaLinear, data: &[f32], shape: &[usize]) -> Result<()> {
    let lb = lin.as_dense_mut()?;
    load_2d_into_store(&mut lb.weights, data, shape)
}

fn load_linear_bias(lin: &mut JepaLinear, data: &[f32], shape: &[usize]) -> Result<()> {
    let lb = lin.as_dense_mut()?;
    load_1d_into_vec(&mut lb.bias, data, shape)
}

// ===========================================================================
// 1. LeJEPA Loader (`OK-AI/lejepa-vitb16-pretrain-in1k`, `model_type: "vitv2"`)
// ===========================================================================

/// Load a [`LeJepaModel`] (including its 3-layer SIGReg Projector MLP if present).
pub fn load_lejepa_model(model_dir: &Path) -> Result<LeJepaModel> {
    let config_str = std::fs::read_to_string(model_dir.join("config.json"))?;
    let config = LeJepaConfig::from_hf_config(&config_str)?;
    let st_files = collect_safetensors_files(model_dir)?;

    tracing::info!(
        "Loading LeJEPA: embed_dim={}, depth={}, heads={}, patch_size={}, img_size={}",
        config.embed_dim,
        config.depth,
        config.num_heads,
        config.patch_size,
        config.image_size,
    );

    let mut model = LeJepaModel::new(config);

    // Pre-scan headers to instantiate the 3-layer SIGReg Projector MLP with exact tensor shapes.
    let mut proj_dims: [Option<(usize, usize)>; 3] = [None, None, None];
    let mut opened = Vec::with_capacity(st_files.len());
    for st_path in &st_files {
        let st = SafeTensorsFile::open(st_path)?;
        for (name, info) in &st.tensors {
            let stripped = name.strip_prefix("backbone.").unwrap_or(name);
            if info.shape.len() == 2 {
                match stripped {
                    "cva_module_proj.mlp.0.weight" => {
                        proj_dims[0] = Some((info.shape[0], info.shape[1]));
                    }
                    "cva_module_proj.mlp.2.weight" => {
                        proj_dims[1] = Some((info.shape[0], info.shape[1]));
                    }
                    "cva_module_proj.mlp.4.weight" => {
                        proj_dims[2] = Some((info.shape[0], info.shape[1]));
                    }
                    _ => {}
                }
            }
        }
        opened.push(st);
    }

    if let [Some((h1, in_d)), Some((h2, h1_b)), Some((out_d, h2_b))] = proj_dims {
        if h1 == h1_b && h2 == h2_b {
            tracing::info!(
                "Detected SIGReg Projector MLP: {in_d} -> {h1} -> {h2} -> {out_d}"
            );
            model.sigreg_proj = Some(SigRegProjector::new(in_d, h1, h2, out_d));
        }
    }

    let mut loaded = 0usize;
    let mut skipped = 0usize;
    for st in &opened {
        for (name, info) in &st.tensors {
            let data = st.tensor_to_f32(name)?;
            if load_lejepa_weight(&mut model, name, &data, &info.shape)? {
                loaded += 1;
            } else {
                tracing::debug!("Skipping unrecognized LeJEPA tensor: {name}");
                skipped += 1;
            }
        }
    }
    tracing::info!("Loaded LeJEPA weights: {loaded} tensors ({skipped} skipped)");
    Ok(model)
}

fn load_lejepa_weight(
    model: &mut LeJepaModel,
    raw_name: &str,
    data: &[f32],
    shape: &[usize],
) -> Result<bool> {
    let name = raw_name.strip_prefix("backbone.").unwrap_or(raw_name);
    match name {
        "patch_embed.proj.weight" => {
            let expected = model.patch_embed.proj.weight.len();
            if data.len() != expected {
                return Err(VisionError::ShapeMismatch {
                    expected: format!("[{expected} total]"),
                    got: format!("[{} total] (shape {shape:?})", data.len()),
                });
            }
            model.patch_embed.proj.weight.copy_from_slice(data);
            return Ok(true);
        }
        "patch_embed.proj.bias" => {
            load_1d_into_vec(
                model.patch_embed.proj.bias.as_mut().unwrap(),
                data,
                shape,
            )?;
            return Ok(true);
        }
        "cls_token" => {
            let dim = model.config.embed_dim;
            if data.len() != dim {
                return Err(VisionError::ShapeMismatch {
                    expected: format!("[..., {dim}]"),
                    got: format!("{shape:?}"),
                });
            }
            model.cls_token.copy_from_slice(data);
            return Ok(true);
        }
        "pos_embed" => {
            let expected = model.pos_embed.len();
            if data.len() != expected {
                return Err(VisionError::ShapeMismatch {
                    expected: format!("[{expected} total]"),
                    got: format!("[{} total] (shape {shape:?})", data.len()),
                });
            }
            model.pos_embed.copy_from_slice(data);
            return Ok(true);
        }
        "norm.weight" => {
            load_1d_into_vec(&mut model.norm.weight, data, shape)?;
            return Ok(true);
        }
        "norm.bias" => {
            load_1d_into_vec(&mut model.norm.bias, data, shape)?;
            return Ok(true);
        }
        "cva_module_proj.mlp.0.weight" => {
            if let Some(ref mut p) = model.sigreg_proj {
                load_linear_weight(&mut p.fc0, data, shape)?;
                return Ok(true);
            }
            return Ok(false);
        }
        "cva_module_proj.mlp.0.bias" => {
            if let Some(ref mut p) = model.sigreg_proj {
                load_linear_bias(&mut p.fc0, data, shape)?;
                return Ok(true);
            }
            return Ok(false);
        }
        "cva_module_proj.mlp.2.weight" => {
            if let Some(ref mut p) = model.sigreg_proj {
                load_linear_weight(&mut p.fc1, data, shape)?;
                return Ok(true);
            }
            return Ok(false);
        }
        "cva_module_proj.mlp.2.bias" => {
            if let Some(ref mut p) = model.sigreg_proj {
                load_linear_bias(&mut p.fc1, data, shape)?;
                return Ok(true);
            }
            return Ok(false);
        }
        "cva_module_proj.mlp.4.weight" => {
            if let Some(ref mut p) = model.sigreg_proj {
                load_linear_weight(&mut p.fc2, data, shape)?;
                return Ok(true);
            }
            return Ok(false);
        }
        "cva_module_proj.mlp.4.bias" => {
            if let Some(ref mut p) = model.sigreg_proj {
                load_linear_bias(&mut p.fc2, data, shape)?;
                return Ok(true);
            }
            return Ok(false);
        }
        _ => {}
    }

    if let Some(rest) = name.strip_prefix("blocks.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(idx) = rest[..dot].parse::<usize>() {
                if idx < model.blocks.len() {
                    let suffix = &rest[dot + 1..];
                    return load_lejepa_block_weight(&mut model.blocks[idx], suffix, data, shape);
                }
            }
        }
    }

    Ok(false)
}

fn load_lejepa_block_weight(
    block: &mut JepaBlock,
    suffix: &str,
    data: &[f32],
    shape: &[usize],
) -> Result<bool> {
    match suffix {
        "norm1.weight" => load_1d_into_vec(&mut block.norm1.weight, data, shape)?,
        "norm1.bias" => load_1d_into_vec(&mut block.norm1.bias, data, shape)?,
        "norm2.weight" => load_1d_into_vec(&mut block.norm2.weight, data, shape)?,
        "norm2.bias" => load_1d_into_vec(&mut block.norm2.bias, data, shape)?,
        "attn.qkv.weight" => {
            if let JepaQkvProj::Fused(ref mut qkv) = block.attn.qkv {
                load_linear_weight(qkv, data, shape)?;
            } else {
                return Err(VisionError::WeightLoad("Expected fused QKV for LeJEPA".into()));
            }
        }
        "attn.qkv.bias" => {
            if let JepaQkvProj::Fused(ref mut qkv) = block.attn.qkv {
                load_linear_bias(qkv, data, shape)?;
            } else {
                return Err(VisionError::WeightLoad("Expected fused QKV for LeJEPA".into()));
            }
        }
        "attn.proj.weight" => load_linear_weight(&mut block.attn.proj, data, shape)?,
        "attn.proj.bias" => load_linear_bias(&mut block.attn.proj, data, shape)?,
        "mlp.fc1.weight" => load_linear_weight(&mut block.mlp_fc1, data, shape)?,
        "mlp.fc1.bias" => load_linear_bias(&mut block.mlp_fc1, data, shape)?,
        "mlp.fc2.weight" => load_linear_weight(&mut block.mlp_fc2, data, shape)?,
        "mlp.fc2.bias" => load_linear_bias(&mut block.mlp_fc2, data, shape)?,
        _ => return Ok(false),
    }
    Ok(true)
}

// ===========================================================================
// 2. I-JEPA Loader (`facebook/ijepa_vith14_1k`, `model_type: "ijepa"`)
// ===========================================================================

/// Load an [`IJepaModel`] from a Hugging Face checkpoint directory.
pub fn load_ijepa_model(model_dir: &Path) -> Result<IJepaModel> {
    let config_str = std::fs::read_to_string(model_dir.join("config.json"))?;
    let config = IJepaConfig::from_hf_config(&config_str)?;
    let st_files = collect_safetensors_files(model_dir)?;

    tracing::info!(
        "Loading I-JEPA: hidden={}, layers={}, heads={}, inter={}, patch_size={}, img_size={}",
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.intermediate_size,
        config.patch_size,
        config.image_size,
    );

    let mut model = IJepaModel::new(config);
    let mut loaded = 0usize;
    let mut skipped = 0usize;

    for st_path in &st_files {
        let st = SafeTensorsFile::open(st_path)?;
        for (name, info) in &st.tensors {
            let data = st.tensor_to_f32(name)?;
            if load_ijepa_weight(&mut model, name, &data, &info.shape)? {
                loaded += 1;
            } else {
                tracing::debug!("Skipping unrecognized I-JEPA tensor: {name}");
                skipped += 1;
            }
        }
    }
    tracing::info!("Loaded I-JEPA weights: {loaded} tensors ({skipped} skipped)");
    Ok(model)
}

fn load_ijepa_weight(
    model: &mut IJepaModel,
    name: &str,
    data: &[f32],
    shape: &[usize],
) -> Result<bool> {
    match name {
        "embeddings.patch_embeddings.projection.weight" => {
            let expected = model.patch_embed.proj.weight.len();
            if data.len() != expected {
                return Err(VisionError::ShapeMismatch {
                    expected: format!("[{expected} total]"),
                    got: format!("[{} total] (shape {shape:?})", data.len()),
                });
            }
            model.patch_embed.proj.weight.copy_from_slice(data);
            return Ok(true);
        }
        "embeddings.patch_embeddings.projection.bias" => {
            load_1d_into_vec(
                model.patch_embed.proj.bias.as_mut().unwrap(),
                data,
                shape,
            )?;
            return Ok(true);
        }
        "embeddings.position_embeddings" => {
            let expected = model.pos_embed.len();
            if data.len() != expected {
                return Err(VisionError::ShapeMismatch {
                    expected: format!("[{expected} total]"),
                    got: format!("[{} total] (shape {shape:?})", data.len()),
                });
            }
            model.pos_embed.copy_from_slice(data);
            return Ok(true);
        }
        "layernorm.weight" => {
            load_1d_into_vec(&mut model.norm.weight, data, shape)?;
            return Ok(true);
        }
        "layernorm.bias" => {
            load_1d_into_vec(&mut model.norm.bias, data, shape)?;
            return Ok(true);
        }
        _ => {}
    }

    if let Some(rest) = name.strip_prefix("encoder.layer.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(idx) = rest[..dot].parse::<usize>() {
                if idx < model.blocks.len() {
                    let suffix = &rest[dot + 1..];
                    return load_ijepa_block_weight(&mut model.blocks[idx], suffix, data, shape);
                }
            }
        }
    }

    Ok(false)
}

fn load_ijepa_block_weight(
    block: &mut JepaBlock,
    suffix: &str,
    data: &[f32],
    shape: &[usize],
) -> Result<bool> {
    match suffix {
        "layernorm_before.weight" => load_1d_into_vec(&mut block.norm1.weight, data, shape)?,
        "layernorm_before.bias" => load_1d_into_vec(&mut block.norm1.bias, data, shape)?,
        "layernorm_after.weight" => load_1d_into_vec(&mut block.norm2.weight, data, shape)?,
        "layernorm_after.bias" => load_1d_into_vec(&mut block.norm2.bias, data, shape)?,
        "attention.attention.query.weight" => {
            if let JepaQkvProj::Split { ref mut query, .. } = block.attn.qkv {
                load_linear_weight(query, data, shape)?;
            }
        }
        "attention.attention.query.bias" => {
            if let JepaQkvProj::Split { ref mut query, .. } = block.attn.qkv {
                load_linear_bias(query, data, shape)?;
            }
        }
        "attention.attention.key.weight" => {
            if let JepaQkvProj::Split { ref mut key, .. } = block.attn.qkv {
                load_linear_weight(key, data, shape)?;
            }
        }
        "attention.attention.key.bias" => {
            if let JepaQkvProj::Split { ref mut key, .. } = block.attn.qkv {
                load_linear_bias(key, data, shape)?;
            }
        }
        "attention.attention.value.weight" => {
            if let JepaQkvProj::Split { ref mut value, .. } = block.attn.qkv {
                load_linear_weight(value, data, shape)?;
            }
        }
        "attention.attention.value.bias" => {
            if let JepaQkvProj::Split { ref mut value, .. } = block.attn.qkv {
                load_linear_bias(value, data, shape)?;
            }
        }
        "attention.output.dense.weight" => load_linear_weight(&mut block.attn.proj, data, shape)?,
        "attention.output.dense.bias" => load_linear_bias(&mut block.attn.proj, data, shape)?,
        "intermediate.dense.weight" => load_linear_weight(&mut block.mlp_fc1, data, shape)?,
        "intermediate.dense.bias" => load_linear_bias(&mut block.mlp_fc1, data, shape)?,
        "output.dense.weight" => load_linear_weight(&mut block.mlp_fc2, data, shape)?,
        "output.dense.bias" => load_linear_bias(&mut block.mlp_fc2, data, shape)?,
        _ => return Ok(false),
    }
    Ok(true)
}

// ===========================================================================
// 3. V-JEPA 2 Loader (`facebook/vjepa2-vitl-fpc64-256` & `vjepa2-vitg-fpc64-256`)
// ===========================================================================

/// Load a [`VJepa2Model`] (full 3D-tubelet encoder + 12-layer spatiotemporal predictor).
pub fn load_vjepa2_model(model_dir: &Path) -> Result<VJepa2Model> {
    let config_str = std::fs::read_to_string(model_dir.join("config.json"))?;
    let config = VJepa2Config::from_hf_config(&config_str)?;
    let st_files = collect_safetensors_files(model_dir)?;

    tracing::info!(
        "Loading V-JEPA 2: hidden={}, layers={}, heads={}, inter={}, pred={}d×{}L, patch={}, tubelet={}",
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.intermediate_size,
        config.pred_hidden_size,
        config.pred_num_hidden_layers,
        config.patch_size,
        config.tubelet_size,
    );

    let mut model = VJepa2Model::new(config);
    let mut loaded = 0usize;
    let mut skipped = 0usize;

    for st_path in &st_files {
        let st = SafeTensorsFile::open(st_path)?;
        for (name, info) in &st.tensors {
            let data = st.tensor_to_f32(name)?;
            if load_vjepa2_weight(&mut model, name, &data, &info.shape)? {
                loaded += 1;
            } else {
                tracing::debug!("Skipping unrecognized V-JEPA 2 tensor: {name}");
                skipped += 1;
            }
        }
    }
    tracing::info!("Loaded V-JEPA 2 weights: {loaded} tensors ({skipped} skipped)");
    Ok(model)
}

fn load_vjepa2_weight(
    model: &mut VJepa2Model,
    name: &str,
    data: &[f32],
    shape: &[usize],
) -> Result<bool> {
    match name {
        "encoder.embeddings.patch_embeddings.proj.weight" => {
            let expected = model.patch_embed.weight.len();
            if data.len() != expected {
                return Err(VisionError::ShapeMismatch {
                    expected: format!("[{expected} total]"),
                    got: format!("[{} total] (shape {shape:?})", data.len()),
                });
            }
            model.patch_embed.weight.copy_from_slice(data);
            return Ok(true);
        }
        "encoder.embeddings.patch_embeddings.proj.bias" => {
            load_1d_into_vec(&mut model.patch_embed.bias, data, shape)?;
            return Ok(true);
        }
        "encoder.layernorm.weight" => {
            load_1d_into_vec(&mut model.norm.weight, data, shape)?;
            return Ok(true);
        }
        "encoder.layernorm.bias" => {
            load_1d_into_vec(&mut model.norm.bias, data, shape)?;
            return Ok(true);
        }
        "predictor.embeddings.mask_tokens" => {
            let pdim = model.predictor.pred_hidden_size;
            if data.len() % pdim != 0 || data.is_empty() {
                return Err(VisionError::ShapeMismatch {
                    expected: format!("[num_mask_tokens, 1, 1, {pdim}]"),
                    got: format!("{shape:?}"),
                });
            }
            let n_tokens = data.len() / pdim;
            model.predictor.mask_tokens = (0..n_tokens)
                .map(|t| data[t * pdim..(t + 1) * pdim].to_vec())
                .collect();
            return Ok(true);
        }
        "predictor.embeddings.predictor_embeddings.weight" => {
            load_linear_weight(&mut model.predictor.embeddings, data, shape)?;
            return Ok(true);
        }
        "predictor.embeddings.predictor_embeddings.bias" => {
            load_linear_bias(&mut model.predictor.embeddings, data, shape)?;
            return Ok(true);
        }
        "predictor.layernorm.weight" => {
            load_1d_into_vec(&mut model.predictor.norm.weight, data, shape)?;
            return Ok(true);
        }
        "predictor.layernorm.bias" => {
            load_1d_into_vec(&mut model.predictor.norm.bias, data, shape)?;
            return Ok(true);
        }
        "predictor.proj.weight" => {
            load_linear_weight(&mut model.predictor.proj, data, shape)?;
            return Ok(true);
        }
        "predictor.proj.bias" => {
            load_linear_bias(&mut model.predictor.proj, data, shape)?;
            return Ok(true);
        }
        _ => {}
    }

    if let Some(rest) = name.strip_prefix("encoder.layer.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(idx) = rest[..dot].parse::<usize>() {
                if idx < model.blocks.len() {
                    let suffix = &rest[dot + 1..];
                    return load_vjepa2_block_weight(&mut model.blocks[idx], suffix, data, shape);
                }
            }
        }
    }

    if let Some(rest) = name.strip_prefix("predictor.layer.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(idx) = rest[..dot].parse::<usize>() {
                if idx < model.predictor.blocks.len() {
                    let suffix = &rest[dot + 1..];
                    return load_vjepa2_block_weight(
                        &mut model.predictor.blocks[idx],
                        suffix,
                        data,
                        shape,
                    );
                }
            }
        }
    }

    Ok(false)
}

fn load_vjepa2_block_weight(
    block: &mut JepaBlock,
    suffix: &str,
    data: &[f32],
    shape: &[usize],
) -> Result<bool> {
    match suffix {
        "norm1.weight" => load_1d_into_vec(&mut block.norm1.weight, data, shape)?,
        "norm1.bias" => load_1d_into_vec(&mut block.norm1.bias, data, shape)?,
        "norm2.weight" => load_1d_into_vec(&mut block.norm2.weight, data, shape)?,
        "norm2.bias" => load_1d_into_vec(&mut block.norm2.bias, data, shape)?,
        "attention.query.weight" => {
            if let JepaQkvProj::Split { ref mut query, .. } = block.attn.qkv {
                load_linear_weight(query, data, shape)?;
            }
        }
        "attention.query.bias" => {
            if let JepaQkvProj::Split { ref mut query, .. } = block.attn.qkv {
                load_linear_bias(query, data, shape)?;
            }
        }
        "attention.key.weight" => {
            if let JepaQkvProj::Split { ref mut key, .. } = block.attn.qkv {
                load_linear_weight(key, data, shape)?;
            }
        }
        "attention.key.bias" => {
            if let JepaQkvProj::Split { ref mut key, .. } = block.attn.qkv {
                load_linear_bias(key, data, shape)?;
            }
        }
        "attention.value.weight" => {
            if let JepaQkvProj::Split { ref mut value, .. } = block.attn.qkv {
                load_linear_weight(value, data, shape)?;
            }
        }
        "attention.value.bias" => {
            if let JepaQkvProj::Split { ref mut value, .. } = block.attn.qkv {
                load_linear_bias(value, data, shape)?;
            }
        }
        "attention.proj.weight" => load_linear_weight(&mut block.attn.proj, data, shape)?,
        "attention.proj.bias" => load_linear_bias(&mut block.attn.proj, data, shape)?,
        "mlp.fc1.weight" => load_linear_weight(&mut block.mlp_fc1, data, shape)?,
        "mlp.fc1.bias" => load_linear_bias(&mut block.mlp_fc1, data, shape)?,
        "mlp.fc2.weight" => load_linear_weight(&mut block.mlp_fc2, data, shape)?,
        "mlp.fc2.bias" => load_linear_bias(&mut block.mlp_fc2, data, shape)?,
        _ => return Ok(false),
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jepa_config_parsing_all_families() {
        let lejepa_json = r#"{
            "model_type": "vitv2",
            "image_size": 224,
            "patch_size": 16,
            "embed_dim": 768,
            "depth": 12,
            "num_heads": 12,
            "mlp_ratio": 4
        }"#;
        match JepaConfig::from_hf_config(lejepa_json).unwrap() {
            JepaConfig::LeJepa(c) => {
                assert_eq!(c.embed_dim, 768);
                assert_eq!(c.depth, 12);
                assert_eq!(c.mlp_hidden_dim, 3072);
            }
            _ => panic!("expected LeJepa"),
        }

        let ijepa_json = r#"{
            "model_type": "ijepa",
            "hidden_size": 1280,
            "image_size": 224,
            "intermediate_size": 5120,
            "layer_norm_eps": 1e-06,
            "num_attention_heads": 16,
            "num_channels": 3,
            "num_hidden_layers": 32,
            "patch_size": 14
        }"#;
        match JepaConfig::from_hf_config(ijepa_json).unwrap() {
            JepaConfig::IJepa(c) => {
                assert_eq!(c.hidden_size, 1280);
                assert_eq!(c.num_hidden_layers, 32);
                assert_eq!(c.num_patches(), 256);
            }
            _ => panic!("expected IJepa"),
        }

        let vjepa2_g_json = r#"{
            "model_type": "vjepa2",
            "crop_size": 256,
            "hidden_size": 1408,
            "image_size": 256,
            "in_chans": 3,
            "layer_norm_eps": 1e-06,
            "mlp_ratio": 4.363636363636363,
            "num_attention_heads": 22,
            "num_hidden_layers": 40,
            "patch_size": 16,
            "pred_hidden_size": 384,
            "pred_mlp_ratio": 4.0,
            "pred_num_attention_heads": 12,
            "pred_num_hidden_layers": 12,
            "pred_num_mask_tokens": 10,
            "tubelet_size": 2
        }"#;
        match JepaConfig::from_hf_config(vjepa2_g_json).unwrap() {
            JepaConfig::VJepa2(c) => {
                assert_eq!(c.hidden_size, 1408);
                assert_eq!(c.intermediate_size, 6144);
                assert_eq!(c.num_hidden_layers, 40);
                assert_eq!(c.pred_hidden_size, 384);
                assert_eq!(c.pred_intermediate_size, 1536);
            }
            _ => panic!("expected VJepa2"),
        }
    }
}
