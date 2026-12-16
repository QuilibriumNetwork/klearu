use klearu_dejavu::predictor::SparsityPredictor;

use crate::config::LlmConfig;
use crate::model::Model;
use crate::model::block::AttentionLayer;
use crate::sparse::predictor_store::PredictorStore;

/// Maximum per-layer `(input_hidden, normalized_targets)` training pairs kept
/// during calibration so predictor training scales cleanly to long corpora.
const MAX_SAMPLES_PER_LAYER: usize = 512;

/// Head and neuron importance scores plus real hidden-state training pairs
/// collected during calibration.
#[derive(Debug, Clone)]
pub struct CalibrationData {
    /// `[num_layers][num_heads]` -- mean L2 norm of each head's actual attention output.
    pub head_importance: Vec<Vec<f32>>,
    /// `[num_layers][intermediate_size]` -- mean absolute SwiGLU activation of each neuron.
    pub neuron_importance: Vec<Vec<f32>>,
    /// `[num_layers]` of `(normed_attn_input, normalized_head_norms)` samples for DejaVu predictor training.
    pub head_samples: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    /// `[num_layers]` of `(normed_mlp_input, normalized_neuron_acts)` samples for DejaVu predictor training.
    pub neuron_samples: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    pub num_samples: usize,
}

impl CalibrationData {
    pub fn new(config: &LlmConfig) -> Self {
        Self {
            head_importance: vec![vec![0.0; config.num_heads]; config.num_layers],
            neuron_importance: vec![vec![0.0; config.intermediate_size]; config.num_layers],
            head_samples: vec![Vec::new(); config.num_layers],
            neuron_samples: vec![Vec::new(); config.num_layers],
            num_samples: 0,
        }
    }

    /// Accumulate real per-head attention norms, per-neuron SwiGLU activations,
    /// and input hidden states from a calibration forward pass.
    pub fn calibrate_sequence(&mut self, model: &mut Model, token_ids: &[u32]) {
        let config = model.config.clone();
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;

        model.reset_kv_caches();

        let mut hidden = vec![0.0f32; hidden_size];
        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];
        let mut head_norms = vec![0.0f32; config.num_heads];
        let mut neuron_acts = vec![0.0f32; intermediate_size];

        for (pos, &token_id) in token_ids.iter().enumerate() {
            model.embedding.forward(token_id, &mut hidden);

            for layer_idx in 0..config.num_layers {
                norm_buf.copy_from_slice(&hidden);
                model.layers[layer_idx].attn_norm.forward(&mut norm_buf);

                match &model.layers[layer_idx].attention {
                    AttentionLayer::Standard(attn) => {
                        attn.forward_into_with_head_norms(
                            &norm_buf,
                            pos,
                            &model.rope,
                            model.kv_caches.layer_mut(layer_idx),
                            &mut attn_out,
                            &mut head_norms,
                        );
                        for (acc, &hn) in self.head_importance[layer_idx]
                            .iter_mut()
                            .zip(head_norms.iter())
                        {
                            *acc += hn;
                        }
                        if self.head_samples[layer_idx].len() < MAX_SAMPLES_PER_LAYER {
                            let target = normalize_scores(&head_norms);
                            self.head_samples[layer_idx].push((norm_buf.clone(), target));
                        }
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        let state = model
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing for linear attention layer");
                        dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                        // Linear-attention layers run dense; record per-slice norm as fallback.
                        let slice_len = (hidden_size / config.num_heads.max(1)).max(1);
                        for h in 0..config.num_heads {
                            let s = (h * slice_len).min(hidden_size);
                            let e = ((h + 1) * slice_len).min(hidden_size);
                            let l2 = attn_out[s..e].iter().map(|x| x * x).sum::<f32>().sqrt();
                            self.head_importance[layer_idx][h] += l2;
                        }
                    }
                };

                for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) {
                    *h += a;
                }

                norm_buf.copy_from_slice(&hidden);
                model.layers[layer_idx].mlp_norm.forward(&mut norm_buf);

                model.layers[layer_idx].mlp.forward_into_with_neuron_acts(
                    &norm_buf,
                    &mut mlp_out,
                    &mut gate_buf,
                    &mut up_buf,
                    &mut neuron_acts,
                );
                for (acc, &na) in self.neuron_importance[layer_idx]
                    .iter_mut()
                    .zip(neuron_acts.iter())
                {
                    *acc += na;
                }
                if self.neuron_samples[layer_idx].len() < MAX_SAMPLES_PER_LAYER {
                    let target = normalize_scores(&neuron_acts);
                    self.neuron_samples[layer_idx].push((norm_buf.clone(), target));
                }

                for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                    *h += m;
                }
            }

            self.num_samples += 1;
        }
    }

    /// Normalize accumulated importance by number of samples.
    pub fn finalize(&mut self) {
        if self.num_samples == 0 {
            return;
        }
        let inv = 1.0 / self.num_samples as f32;
        for layer in &mut self.head_importance {
            for v in layer.iter_mut() {
                *v *= inv;
            }
        }
        for layer in &mut self.neuron_importance {
            for v in layer.iter_mut() {
                *v *= inv;
            }
        }
    }

    /// Train DejaVu sparsity predictors from real `(hidden_state, importance)`
    /// calibration samples collected by [`Self::calibrate_sequence`] (falling
    /// back to aggregated `head_importance`/`neuron_importance` only when no
    /// hidden-state samples were recorded).
    pub fn train_predictors(
        &self,
        config: &LlmConfig,
        hidden_dim: usize,
        lr: f32,
        epochs: usize,
    ) -> PredictorStore {
        let input_dim = config.hidden_size;
        let mut store = PredictorStore::new(config.num_layers);
        let fallback_input = vec![1.0f32 / input_dim.max(1) as f32; input_dim];

        for layer_idx in 0..config.num_layers {
            // Train head predictor on actual hidden states when available.
            let mut head_pred = SparsityPredictor::new(
                input_dim,
                hidden_dim,
                config.num_heads,
                (layer_idx as u64) * 2,
            );
            let h_samples = &self.head_samples[layer_idx];
            if !h_samples.is_empty() {
                for _ in 0..epochs {
                    for (x, target) in h_samples {
                        head_pred.train_step(x, target, lr);
                    }
                }
            } else {
                let head_targets = normalize_scores(&self.head_importance[layer_idx]);
                for _ in 0..epochs {
                    head_pred.train_step(&fallback_input, &head_targets, lr);
                }
            }
            store.set_head_predictor(layer_idx, head_pred);

            // Train neuron predictor on actual hidden states when available.
            let mut neuron_pred = SparsityPredictor::new(
                input_dim,
                hidden_dim,
                config.intermediate_size,
                (layer_idx as u64) * 2 + 1,
            );
            let n_samples = &self.neuron_samples[layer_idx];
            if !n_samples.is_empty() {
                for _ in 0..epochs {
                    for (x, target) in n_samples {
                        neuron_pred.train_step(x, target, lr);
                    }
                }
            } else {
                let neuron_targets = normalize_scores(&self.neuron_importance[layer_idx]);
                for _ in 0..epochs {
                    neuron_pred.train_step(&fallback_input, &neuron_targets, lr);
                }
            }
            store.set_neuron_predictor(layer_idx, neuron_pred);
        }

        store
    }
}

/// Normalize scores to [0, 1] by dividing by max (or return zeros if max is 0).
fn normalize_scores(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().cloned().fold(0.0f32, f32::max);
    if max <= 0.0 {
        return vec![0.0; scores.len()];
    }
    scores.iter().map(|&s| s / max).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calibration_data_creation() {
        let config = LlmConfig {
            num_heads: 4,
            num_layers: 2,
            intermediate_size: 8,
            ..LlmConfig::default()
        };
        let data = CalibrationData::new(&config);
        assert_eq!(data.head_importance.len(), 2);
        assert_eq!(data.head_importance[0].len(), 4);
        assert_eq!(data.neuron_importance[0].len(), 8);
    }

    #[test]
    fn test_train_predictors() {
        let config = LlmConfig {
            num_heads: 4,
            num_layers: 2,
            intermediate_size: 8,
            hidden_size: 16,
            num_kv_heads: 2,
            head_dim: 4,
            ..LlmConfig::default()
        };
        let mut data = CalibrationData::new(&config);
        // Simulate some importance data
        data.head_importance[0] = vec![10.0, 5.0, 2.0, 1.0];
        data.head_importance[1] = vec![8.0, 6.0, 4.0, 2.0];
        data.neuron_importance[0] = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        data.neuron_importance[1] = vec![8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        data.num_samples = 10;
        data.finalize();

        let store = data.train_predictors(&config, 8, 0.01, 50);
        assert_eq!(store.num_layers(), 2);

        // Predictor should return valid indices
        let input = vec![0.1f32; 16];
        let heads = store.predict_heads(0, &input, 2);
        assert_eq!(heads.len(), 2);
        assert!(heads.iter().all(|&h| h < 4));
    }

    #[test]
    fn test_calibration_distinguishes_active_heads_and_neurons() {
        let config = LlmConfig {
            vocab_size: 8,
            hidden_size: 8,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 2,
            intermediate_size: 6,
            num_layers: 1,
            max_seq_len: 16,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };
        let mut model = Model::new(config.clone());
        model.layers[0].attn_norm.weight.fill(1.0);
        model.layers[0].mlp_norm.weight.fill(1.0);
        // Populate embeddings with non-zero vectors
        for tok in 0..4 {
            let emb: Vec<f32> = (0..8).map(|i| 0.5 + 0.1 * ((tok + i) as f32)).collect();
            model.embedding.weights.set_weights(tok, &emb);
        }
        // Make only head 2 active in attention (V for kv_head 1 = heads 2,3; Q only for head 2)
        if let AttentionLayer::Standard(ref mut attn) = model.layers[0].attention {
            for r in 4..6 {
                attn.q_proj.weights.set_weights(r, &[1.0; 8]);
            }
            for r in 2..4 {
                attn.k_proj.weights.set_weights(r, &[1.0; 8]);
                attn.v_proj.weights.set_weights(r, &[2.0; 8]);
            }
            for r in 0..8 {
                let mut w = vec![0.0; 8];
                w[4] = 0.5;
                w[5] = 0.5;
                attn.o_proj.weights.set_weights(r, &w);
            }
        }
        // Make only neurons 1 and 4 active in MLP
        for &n in &[1usize, 4usize] {
            model.layers[0].mlp.gate_proj.weights.set_weights(n, &[2.0; 8]);
            model.layers[0].mlp.up_proj.weights.set_weights(n, &[2.0; 8]);
        }

        let mut cal = CalibrationData::new(&config);
        cal.calibrate_sequence(&mut model, &[0, 1, 2, 3]);
        cal.finalize();

        // Real per-head importance: heads 2,3 (sharing kv_head 1 with non-zero V) > heads 0,1 (zero V)
        assert!(cal.head_importance[0][2] > 0.5, "active head 2 should have large importance");
        assert!(cal.head_importance[0][0] < 1e-6, "inactive head 0 should have zero importance");
        // Real per-neuron importance: neurons 1,4 > inactive neurons 0,2,3,5
        assert!(cal.neuron_importance[0][1] > 0.5);
        assert!(cal.neuron_importance[0][4] > 0.5);
        assert!(cal.neuron_importance[0][0] < 1e-6);
        assert!(cal.neuron_importance[0][2] < 1e-6);
        assert_eq!(cal.head_samples[0].len(), 4);
        assert_eq!(cal.neuron_samples[0].len(), 4);

        let store = cal.train_predictors(&config, 16, 0.05, 80);
        let probe = &cal.neuron_samples[0][0].0;
        let top_neurons = store.predict_neurons(0, probe, 2);
        assert!(top_neurons.contains(&1) && top_neurons.contains(&4),
            "trained neuron predictor should pick active neurons [1, 4], got {:?}", top_neurons);
    }

    #[test]
    fn test_calibration_finalize() {
        let config = LlmConfig {
            num_heads: 2,
            num_layers: 1,
            intermediate_size: 4,
            ..LlmConfig::default()
        };
        let mut data = CalibrationData::new(&config);
        data.head_importance[0] = vec![10.0, 20.0];
        data.neuron_importance[0] = vec![1.0, 2.0, 3.0, 4.0];
        data.num_samples = 5;

        data.finalize();

        assert!((data.head_importance[0][0] - 2.0).abs() < 1e-5);
        assert!((data.head_importance[0][1] - 4.0).abs() < 1e-5);
        assert!((data.neuron_importance[0][2] - 0.6).abs() < 1e-5);
    }
}
