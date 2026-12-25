use std::path::Path;

use klearu_accel::memory::ContiguousWeightStore;

use crate::config::LlmConfig;
use crate::error::{LlmError, Result};
use crate::model::block::AttentionLayer;
use crate::model::linear::Linear;
use crate::model::Model;

use super::name_map::{parse_weight_name, WeightTarget};
use super::safetensors::{Dtype, SafeTensorsFile};

/// Load a model from a HuggingFace model directory.
///
/// Expects `config.json` and one or more `.safetensors` files in the directory.
/// BF16 `Linear` weights are kept natively in BF16 (`ContiguousBf16WeightStore`)
/// for a 2× RAM and decode bandwidth reduction unless `KLEARU_LLM_FORCE_F32=1` is set.
pub fn load_model(model_dir: &Path) -> Result<Model> {
    let force_f32 = std::env::var("KLEARU_LLM_FORCE_F32")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    load_model_with_bf16(model_dir, !force_f32)
}

/// Load a model with all `Linear` weights materialized in FP32.
pub fn load_model_f32(model_dir: &Path) -> Result<Model> {
    load_model_with_bf16(model_dir, false)
}

/// Load a model from a HuggingFace directory, optionally keeping BF16 linear weights
/// natively in BF16 (`keep_bf16 = true`) instead of upcasting to FP32.
pub fn load_model_with_bf16(model_dir: &Path, keep_bf16: bool) -> Result<Model> {
    let config_path = model_dir.join("config.json");
    let config = LlmConfig::from_file(&config_path)?;

    if config.is_deepseek_v41() {
        let ds = crate::model::deepseek_v41::load_deepseek_v41_from_dir(
            model_dir, config, keep_bf16,
        )?;
        return Ok(Model::from_deepseek_v41(ds));
    }

    let arch_tag = if config.is_qwen35() {
        " (Qwen3.5)"
    } else if config.is_qwen3() {
        " (Qwen3)"
    } else if config.is_qwen2() {
        " (Qwen2)"
    } else {
        ""
    };

    tracing::info!(
        "Loading model: {} layers, hidden_size={}, vocab_size={}{}",
        config.num_layers,
        config.hidden_size,
        config.vocab_size,
        arch_tag
    );

    // Start with 0-byte Linear placeholders when keeping BF16 so we never peak-allocate
    // FP32 matrices before reading BF16 tensors.
    let mut model = if keep_bf16 {
        Model::new_for_loading(config)
    } else {
        Model::new(config)
    };

    let mut st_files = Vec::new();
    for entry in std::fs::read_dir(model_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            st_files.push(path);
        }
    }

    if st_files.is_empty() {
        return Err(LlmError::WeightLoad(
            "No .safetensors files found in model directory".into(),
        ));
    }

    st_files.sort();

    let mut bf16_linear_count = 0usize;
    let mut f32_linear_count = 0usize;

    for st_path in &st_files {
        tracing::info!("Loading weights from {:?}", st_path);
        let st = SafeTensorsFile::open(st_path)?;

        for (name, info) in st.tensors() {
            let target = match parse_weight_name(name) {
                Some(t) => t,
                None => {
                    tracing::debug!("Skipping unknown weight: {name}");
                    continue;
                }
            };

            if keep_bf16 && info.dtype == Dtype::BF16 && is_linear_target(&target) {
                let raw = st.tensor_data(name)?;
                if load_bf16_linear_into_model(&mut model, &target, raw, &info.shape)? {
                    bf16_linear_count += 1;
                }
                continue;
            }

            let data = st.tensor_to_f32(name)?;
            if is_linear_target(&target) {
                f32_linear_count += 1;
            }
            load_weight_into_model(&mut model, &target, &data, &info.shape)?;
        }
    }

    tracing::info!(
        "Loaded linear weights: {} native BF16, {} FP32",
        bf16_linear_count,
        f32_linear_count
    );

    Ok(model)
}

fn is_linear_target(target: &WeightTarget) -> bool {
    matches!(
        target,
        WeightTarget::LmHead
            | WeightTarget::LayerQProj(_)
            | WeightTarget::LayerKProj(_)
            | WeightTarget::LayerVProj(_)
            | WeightTarget::LayerOProj(_)
            | WeightTarget::LayerGateProj(_)
            | WeightTarget::LayerUpProj(_)
            | WeightTarget::LayerDownProj(_)
            | WeightTarget::LayerDeltaNetQKV(_)
            | WeightTarget::LayerDeltaNetZ(_)
            | WeightTarget::LayerDeltaNetA(_)
            | WeightTarget::LayerDeltaNetB(_)
            | WeightTarget::LayerDeltaNetOutProj(_)
    )
}

fn load_bf16_linear_into_model(
    model: &mut Model,
    target: &WeightTarget,
    raw_bytes: &[u8],
    shape: &[usize],
) -> Result<bool> {
    let linear_opt: Option<&mut Linear> = match target {
        WeightTarget::LmHead => model.lm_head.as_mut(),
        WeightTarget::LayerQProj(i) => Some(&mut get_standard_attn_mut(&mut model.layers[*i].attention, *i)?.q_proj),
        WeightTarget::LayerKProj(i) => Some(&mut get_standard_attn_mut(&mut model.layers[*i].attention, *i)?.k_proj),
        WeightTarget::LayerVProj(i) => Some(&mut get_standard_attn_mut(&mut model.layers[*i].attention, *i)?.v_proj),
        WeightTarget::LayerOProj(i) => Some(&mut get_standard_attn_mut(&mut model.layers[*i].attention, *i)?.o_proj),
        WeightTarget::LayerGateProj(i) => Some(&mut model.layers[*i].mlp.gate_proj),
        WeightTarget::LayerUpProj(i) => Some(&mut model.layers[*i].mlp.up_proj),
        WeightTarget::LayerDownProj(i) => Some(&mut model.layers[*i].mlp.down_proj),
        WeightTarget::LayerDeltaNetQKV(i) => Some(&mut get_deltanet_mut(&mut model.layers[*i].attention, *i)?.in_proj_qkv),
        WeightTarget::LayerDeltaNetZ(i) => Some(&mut get_deltanet_mut(&mut model.layers[*i].attention, *i)?.in_proj_z),
        WeightTarget::LayerDeltaNetA(i) => Some(&mut get_deltanet_mut(&mut model.layers[*i].attention, *i)?.in_proj_a),
        WeightTarget::LayerDeltaNetB(i) => Some(&mut get_deltanet_mut(&mut model.layers[*i].attention, *i)?.in_proj_b),
        WeightTarget::LayerDeltaNetOutProj(i) => Some(&mut get_deltanet_mut(&mut model.layers[*i].attention, *i)?.out_proj),
        _ => None,
    };

    let Some(linear) = linear_opt else {
        return Ok(false);
    };

    load_2d_bf16_into_linear(linear, raw_bytes, shape)?;
    Ok(true)
}

fn load_weight_into_model(
    model: &mut Model,
    target: &WeightTarget,
    data: &[f32],
    shape: &[usize],
) -> Result<()> {
    match target {
        WeightTarget::Embedding => {
            load_2d_into_store(&mut model.embedding.weights, data, shape)?;
        }
        WeightTarget::LmHead => {
            if let Some(ref mut head) = model.lm_head {
                load_2d_f32_into_linear(head, data, shape)?;
            }
        }
        WeightTarget::FinalNorm => {
            load_1d_into_vec(&mut model.final_norm.weight, data, shape)?;
        }
        WeightTarget::LayerAttnNorm(i) => {
            load_1d_into_vec(&mut model.layers[*i].attn_norm.weight, data, shape)?;
        }
        WeightTarget::LayerMlpNorm(i) => {
            load_1d_into_vec(&mut model.layers[*i].mlp_norm.weight, data, shape)?;
        }

        // Standard attention projections
        WeightTarget::LayerQProj(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut attn.q_proj, data, shape)?;
        }
        WeightTarget::LayerKProj(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut attn.k_proj, data, shape)?;
        }
        WeightTarget::LayerVProj(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut attn.v_proj, data, shape)?;
        }
        WeightTarget::LayerOProj(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut attn.o_proj, data, shape)?;
        }

        // Optional attention projection biases (Qwen2 / Qwen2.5)
        WeightTarget::LayerQBias(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            let mut bias = vec![0.0f32; attn.q_proj.out_features()];
            load_1d_into_vec(&mut bias, data, shape)?;
            attn.q_bias = Some(bias);
        }
        WeightTarget::LayerKBias(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            let mut bias = vec![0.0f32; attn.k_proj.out_features()];
            load_1d_into_vec(&mut bias, data, shape)?;
            attn.k_bias = Some(bias);
        }
        WeightTarget::LayerVBias(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            let mut bias = vec![0.0f32; attn.v_proj.out_features()];
            load_1d_into_vec(&mut bias, data, shape)?;
            attn.v_bias = Some(bias);
        }
        WeightTarget::LayerOBias(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            let mut bias = vec![0.0f32; attn.o_proj.out_features()];
            load_1d_into_vec(&mut bias, data, shape)?;
            attn.o_bias = Some(bias);
        }

        // Q/K RMSNorm (Qwen3 standard RMSNorm & Qwen3.5 one-plus RMSNorm)
        WeightTarget::LayerQNorm(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            let mut w = vec![0.0f32; attn.head_dim()];
            load_1d_into_vec(&mut w, data, shape)?;
            attn.q_norm_weight = Some(w);
        }
        WeightTarget::LayerKNorm(i) => {
            let attn = get_standard_attn_mut(&mut model.layers[*i].attention, *i)?;
            let mut w = vec![0.0f32; attn.head_dim()];
            load_1d_into_vec(&mut w, data, shape)?;
            attn.k_norm_weight = Some(w);
        }

        // MLP projections
        WeightTarget::LayerGateProj(i) => {
            load_2d_f32_into_linear(&mut model.layers[*i].mlp.gate_proj, data, shape)?;
        }
        WeightTarget::LayerUpProj(i) => {
            load_2d_f32_into_linear(&mut model.layers[*i].mlp.up_proj, data, shape)?;
        }
        WeightTarget::LayerDownProj(i) => {
            load_2d_f32_into_linear(&mut model.layers[*i].mlp.down_proj, data, shape)?;
        }

        // GatedDeltaNet weights
        WeightTarget::LayerDeltaNetQKV(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut dn.in_proj_qkv, data, shape)?;
        }
        WeightTarget::LayerDeltaNetZ(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut dn.in_proj_z, data, shape)?;
        }
        WeightTarget::LayerDeltaNetA(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut dn.in_proj_a, data, shape)?;
        }
        WeightTarget::LayerDeltaNetB(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut dn.in_proj_b, data, shape)?;
        }
        WeightTarget::LayerDeltaNetConv(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            let expected_len = dn.conv_dim * dn.kernel_size;
            if data.len() != expected_len {
                return Err(LlmError::ShapeMismatch {
                    expected: format!("[{} total elements]", expected_len),
                    got: format!("[{} total elements] (shape {:?})", data.len(), shape),
                });
            }
            dn.conv_weight.copy_from_slice(data);
        }
        WeightTarget::LayerDeltaNetDtBias(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_1d_into_vec(&mut dn.dt_bias, data, shape)?;
        }
        WeightTarget::LayerDeltaNetALog(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_1d_into_vec(&mut dn.a_log, data, shape)?;
        }
        WeightTarget::LayerDeltaNetNorm(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_1d_into_vec(&mut dn.norm_weight, data, shape)?;
        }
        WeightTarget::LayerDeltaNetOutProj(i) => {
            let dn = get_deltanet_mut(&mut model.layers[*i].attention, *i)?;
            load_2d_f32_into_linear(&mut dn.out_proj, data, shape)?;
        }
    }
    Ok(())
}

fn get_standard_attn_mut(
    layer: &mut AttentionLayer,
    layer_idx: usize,
) -> Result<&mut crate::model::attention::Attention> {
    match layer {
        AttentionLayer::Standard(ref mut attn) => Ok(attn),
        AttentionLayer::GatedDeltaNet(_) => Err(LlmError::WeightLoad(format!(
            "Expected Standard attention at layer {layer_idx}, got GatedDeltaNet"
        ))),
    }
}

fn get_deltanet_mut(
    layer: &mut AttentionLayer,
    layer_idx: usize,
) -> Result<&mut crate::model::gated_deltanet::GatedDeltaNet> {
    match layer {
        AttentionLayer::GatedDeltaNet(ref mut dn) => Ok(dn),
        AttentionLayer::Standard(_) => Err(LlmError::WeightLoad(format!(
            "Expected GatedDeltaNet at layer {layer_idx}, got Standard attention"
        ))),
    }
}

fn load_2d_bf16_into_linear(linear: &mut Linear, raw_bytes: &[u8], shape: &[usize]) -> Result<()> {
    if shape.len() != 2 {
        return Err(LlmError::ShapeMismatch {
            expected: "2D".into(),
            got: format!("{}D", shape.len()),
        });
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows != linear.out_features() || cols != linear.in_features() {
        return Err(LlmError::ShapeMismatch {
            expected: format!("[{}, {}]", linear.out_features(), linear.in_features()),
            got: format!("[{rows}, {cols}]"),
        });
    }
    let expected_bytes = rows * cols * 2;
    if raw_bytes.len() != expected_bytes {
        return Err(LlmError::ShapeMismatch {
            expected: format!("{expected_bytes} BF16 bytes"),
            got: format!("{} bytes", raw_bytes.len()),
        });
    }
    linear.load_bf16_le_bytes(raw_bytes);
    Ok(())
}

fn load_2d_f32_into_linear(linear: &mut Linear, data: &[f32], shape: &[usize]) -> Result<()> {
    if shape.len() != 2 {
        return Err(LlmError::ShapeMismatch {
            expected: "2D".into(),
            got: format!("{}D", shape.len()),
        });
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows != linear.out_features() || cols != linear.in_features() {
        return Err(LlmError::ShapeMismatch {
            expected: format!("[{}, {}]", linear.out_features(), linear.in_features()),
            got: format!("[{rows}, {cols}]"),
        });
    }
    let store = ContiguousWeightStore::from_row_major(rows, cols, data);
    linear.set_f32(store);
    Ok(())
}

fn load_2d_into_store(
    store: &mut ContiguousWeightStore,
    data: &[f32],
    shape: &[usize],
) -> Result<()> {
    if shape.len() != 2 {
        return Err(LlmError::ShapeMismatch {
            expected: "2D".into(),
            got: format!("{}D", shape.len()),
        });
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows != store.num_neurons() || cols != store.neuron_dim() {
        return Err(LlmError::ShapeMismatch {
            expected: format!("[{}, {}]", store.num_neurons(), store.neuron_dim()),
            got: format!("[{rows}, {cols}]"),
        });
    }
    for row in 0..rows {
        let src = &data[row * cols..(row + 1) * cols];
        store.set_weights(row, src);
    }
    Ok(())
}

fn load_1d_into_vec(vec: &mut [f32], data: &[f32], shape: &[usize]) -> Result<()> {
    if shape.len() != 1 {
        return Err(LlmError::ShapeMismatch {
            expected: "1D".into(),
            got: format!("{}D", shape.len()),
        });
    }
    if shape[0] != vec.len() {
        return Err(LlmError::ShapeMismatch {
            expected: format!("[{}]", vec.len()),
            got: format!("[{}]", shape[0]),
        });
    }
    vec.copy_from_slice(data);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_2d_into_store() {
        let mut store = ContiguousWeightStore::new(2, 3);
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        load_2d_into_store(&mut store, &data, &[2, 3]).unwrap();

        assert_eq!(&store.get_weights(0)[..3], &[1.0, 2.0, 3.0]);
        assert_eq!(&store.get_weights(1)[..3], &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_load_2d_shape_mismatch() {
        let mut store = ContiguousWeightStore::new(2, 3);
        let data = vec![1.0; 8];
        assert!(load_2d_into_store(&mut store, &data, &[2, 4]).is_err());
    }

    #[test]
    fn test_load_1d_into_vec() {
        let mut v = vec![0.0; 3];
        let data = vec![1.0, 2.0, 3.0];
        load_1d_into_vec(&mut v, &data, &[3]).unwrap();
        assert_eq!(v, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_load_1d_shape_mismatch() {
        let mut v = vec![0.0; 3];
        let data = vec![1.0, 2.0];
        assert!(load_1d_into_vec(&mut v, &data, &[2]).is_err());
    }

    #[test]
    fn test_load_2d_bf16_into_linear() {
        let mut lin = Linear::new_placeholder(3, 2);
        let vals = [1.0f32, -2.0, 3.5, 0.5, 4.0, -1.25];
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        load_2d_bf16_into_linear(&mut lin, &bytes, &[2, 3]).unwrap();
        assert!(lin.is_bf16());
        assert_eq!(lin.weights.total_elements(), 0);
        let mut out = vec![0.0f32; 2];
        lin.forward(&[1.0, 1.0, 1.0], &mut out);
        assert!((out[0] - 2.5).abs() < 0.05);
        assert!((out[1] - 3.25).abs() < 0.05);
    }

    #[test]
    fn test_load_qwen2_biases_and_qwen3_qk_norms() {
        let q2_cfg = LlmConfig {
            model_type: Some("qwen2".into()),
            vocab_size: 16,
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 32,
            num_layers: 1,
            max_seq_len: 16,
            ..LlmConfig::default()
        };
        let mut q2_model = Model::new_for_loading(q2_cfg);
        let q_bias = vec![0.1f32; 16];
        let k_bias = vec![-0.2f32; 8];
        let v_bias = vec![0.3f32; 8];
        let o_bias = vec![0.05f32; 16];
        load_weight_into_model(&mut q2_model, &WeightTarget::LayerQBias(0), &q_bias, &[16])
            .unwrap();
        load_weight_into_model(&mut q2_model, &WeightTarget::LayerKBias(0), &k_bias, &[8])
            .unwrap();
        load_weight_into_model(&mut q2_model, &WeightTarget::LayerVBias(0), &v_bias, &[8])
            .unwrap();
        load_weight_into_model(&mut q2_model, &WeightTarget::LayerOBias(0), &o_bias, &[16])
            .unwrap();
        // Shape mismatch should fail cleanly
        assert!(
            load_weight_into_model(&mut q2_model, &WeightTarget::LayerKBias(0), &q_bias, &[16])
                .is_err()
        );
        if let AttentionLayer::Standard(ref attn) = q2_model.layers[0].attention {
            assert_eq!(attn.q_bias.as_deref(), Some(q_bias.as_slice()));
            assert_eq!(attn.k_bias.as_deref(), Some(k_bias.as_slice()));
            assert_eq!(attn.v_bias.as_deref(), Some(v_bias.as_slice()));
            assert_eq!(attn.o_bias.as_deref(), Some(o_bias.as_slice()));
        } else {
            panic!("Expected Standard attention");
        }

        // Qwen3 non-square head_dim + standard Q/K RMSNorm loading
        let q3_cfg = LlmConfig {
            model_type: Some("qwen3".into()),
            vocab_size: 16,
            hidden_size: 32,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            intermediate_size: 64,
            num_layers: 1,
            max_seq_len: 16,
            rms_norm_eps: 1e-6,
            ..LlmConfig::default()
        };
        let mut q3_model = Model::new_for_loading(q3_cfg);
        let q_norm = vec![1.25f32; 16];
        let k_norm = vec![0.75f32; 16];
        load_weight_into_model(&mut q3_model, &WeightTarget::LayerQNorm(0), &q_norm, &[16])
            .unwrap();
        load_weight_into_model(&mut q3_model, &WeightTarget::LayerKNorm(0), &k_norm, &[16])
            .unwrap();
        if let AttentionLayer::Standard(ref attn) = q3_model.layers[0].attention {
            assert!(!attn.qk_norm_one_plus);
            assert_eq!(attn.q_norm_weight.as_deref(), Some(q_norm.as_slice()));
            assert_eq!(attn.k_norm_weight.as_deref(), Some(k_norm.as_slice()));
        } else {
            panic!("Expected Standard attention");
        }
    }
}
