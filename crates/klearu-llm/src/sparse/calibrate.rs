use klearu_dejavu::predictor::{PredictorAdamW, SparsityPredictor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::config::{LayerType, LlmConfig};
use crate::model::block::AttentionLayer;
use crate::model::Model;
use crate::sparse::predictor_store::PredictorStore;

/// Maximum per-layer `(input_hidden, raw_scores)` training pairs kept via
/// Algorithm R reservoir sampling so long corpora are represented uniformly.
const MAX_SAMPLES_PER_LAYER: usize = 2048;

/// Head and neuron importance scores plus real hidden-state training pairs
/// collected during calibration.
#[derive(Debug, Clone)]
pub struct CalibrationData {
    /// `[num_layers][num_heads]` -- mean L2 norm of each head's actual attention output.
    pub head_importance: Vec<Vec<f32>>,
    /// `[num_layers][intermediate_size]` -- mean residual-weighted SwiGLU importance
    /// `|silu(gate_i) * up_i| * ||W_down[:, i]||_2`.
    pub neuron_importance: Vec<Vec<f32>>,
    /// `[num_layers]` of `(normed_attn_input, raw_head_scores)` reservoir samples.
    pub head_samples: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    /// `[num_layers]` of `(normed_mlp_input, raw_neuron_scores)` reservoir samples.
    pub neuron_samples: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    /// Total tokens observed for each layer's head/neuron reservoirs.
    head_seen: Vec<u64>,
    neuron_seen: Vec<u64>,
    /// True if layer `i` is a non-gated full-attention layer eligible for head predictors.
    has_sparse_heads: Vec<bool>,
    pub num_samples: usize,
    finalized: bool,
    rng_seed: u64,
}

impl CalibrationData {
    pub fn new(config: &LlmConfig) -> Self {
        let has_sparse_heads = (0..config.num_layers)
            .map(|l| config.layer_type(l) == LayerType::FullAttention && !config.attn_output_gate)
            .collect();
        Self {
            head_importance: vec![vec![0.0; config.num_heads]; config.num_layers],
            neuron_importance: vec![vec![0.0; config.intermediate_size]; config.num_layers],
            head_samples: vec![Vec::new(); config.num_layers],
            neuron_samples: vec![Vec::new(); config.num_layers],
            head_seen: vec![0; config.num_layers],
            neuron_seen: vec![0; config.num_layers],
            has_sparse_heads,
            num_samples: 0,
            finalized: false,
            rng_seed: 0xD31A_F001,
        }
    }

    /// Accumulate real per-head attention norms, residual-weighted per-neuron SwiGLU
    /// importance (`|silu(gate_i) * up_i| * ||W_down[:, i]||_2`), and input hidden
    /// states from a calibration forward pass using Algorithm R reservoir sampling.
    pub fn calibrate_sequence(&mut self, model: &mut Model, token_ids: &[u32]) {
        // If `finalize()` was previously called, scale means back to running sums first.
        if self.finalized && self.num_samples > 0 {
            let n = self.num_samples as f32;
            for layer in &mut self.head_importance {
                for v in layer.iter_mut() {
                    *v *= n;
                }
            }
            for layer in &mut self.neuron_importance {
                for v in layer.iter_mut() {
                    *v *= n;
                }
            }
            self.finalized = false;
        }

        let config = model.config.clone();
        let hidden_size = config.hidden_size;
        let intermediate_size = config.intermediate_size;
        let mut rng = StdRng::seed_from_u64(self.rng_seed);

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
                        self.has_sparse_heads[layer_idx] = !attn.output_gate;
                        for (acc, &hn) in self.head_importance[layer_idx]
                            .iter_mut()
                            .zip(head_norms.iter())
                        {
                            *acc += hn;
                        }
                        if !attn.output_gate {
                            reservoir_push(
                                &mut self.head_samples[layer_idx],
                                &mut self.head_seen[layer_idx],
                                MAX_SAMPLES_PER_LAYER,
                                &mut rng,
                                || (norm_buf.clone(), head_norms.clone()),
                            );
                        }
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        self.has_sparse_heads[layer_idx] = false;
                        let state = model
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing for linear attention layer");
                        dn.forward_decode_into(&norm_buf, state, &mut attn_out);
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
                reservoir_push(
                    &mut self.neuron_samples[layer_idx],
                    &mut self.neuron_seen[layer_idx],
                    MAX_SAMPLES_PER_LAYER,
                    &mut rng,
                    || (norm_buf.clone(), neuron_acts.clone()),
                );

                for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                    *h += m;
                }
            }

            self.num_samples += 1;
        }

        self.rng_seed = rng.gen();
    }

    /// Normalize accumulated importance by number of samples.
    ///
    /// Idempotent: calling `finalize()` multiple times will NOT divide again.
    pub fn finalize(&mut self) {
        if self.finalized || self.num_samples == 0 {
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
        self.finalized = true;
    }

    /// Train DejaVu sparsity predictors with default target keep ratio `0.5` and batch size `16`.
    pub fn train_predictors(
        &self,
        config: &LlmConfig,
        hidden_dim: usize,
        lr: f32,
        epochs: usize,
    ) -> PredictorStore {
        self.train_predictors_with_options(config, hidden_dim, lr, epochs, 0.5, 16)
    }

    /// Train DejaVu sparsity predictors on binary top-`k` masks using positive-class
    /// weighted mini-batch AdamW (`SparsityPredictor::train_batch_adamw`).
    ///
    /// Skips head predictors for `GatedDeltaNet` and gated-attention layers (leaving
    /// them `None` so runtime cleanly falls back to dense).
    pub fn train_predictors_with_options(
        &self,
        config: &LlmConfig,
        hidden_dim: usize,
        lr: f32,
        epochs: usize,
        target_keep_ratio: f32,
        batch_size: usize,
    ) -> PredictorStore {
        let input_dim = config.hidden_size;
        let keep_ratio = target_keep_ratio.clamp(0.05, 0.95);
        let batch_size = batch_size.max(1);
        let mut store = PredictorStore::new(config.num_layers);
        let fallback_input = vec![1.0f32 / input_dim.max(1) as f32; input_dim];

        for layer_idx in 0..config.num_layers {
            // Skip head predictors for GatedDeltaNet / gated-attention layers.
            let train_heads = self
                .has_sparse_heads
                .get(layer_idx)
                .copied()
                .unwrap_or(config.layer_type(layer_idx) == LayerType::FullAttention && !config.attn_output_gate);

            if train_heads && config.num_heads > 0 {
                let mut head_pred = SparsityPredictor::new(
                    input_dim,
                    hidden_dim,
                    config.num_heads,
                    (layer_idx as u64) * 2,
                );
                let h_samples = &self.head_samples[layer_idx];
                let k_heads =
                    ((config.num_heads as f32 * keep_ratio).ceil() as usize).clamp(1, config.num_heads);
                if !h_samples.is_empty() {
                    let recall = train_single_predictor(
                        &mut head_pred,
                        h_samples,
                        k_heads,
                        lr,
                        epochs,
                        batch_size,
                    );
                    tracing::debug!(
                        layer = layer_idx,
                        k = k_heads,
                        recall = format_args!("{:.3}", recall),
                        "trained head predictor"
                    );
                } else {
                    let (mask, _) = top_k_binary_mask(&self.head_importance[layer_idx], k_heads);
                    let pos_weight = compute_pos_weight(k_heads, config.num_heads);
                    let mut opt = PredictorAdamW::new(&head_pred);
                    for _ in 0..epochs {
                        head_pred.train_batch_adamw(
                            &[&fallback_input],
                            &[&mask],
                            lr,
                            pos_weight,
                            &mut opt,
                        );
                    }
                }
                store.set_head_predictor(layer_idx, head_pred);
            }

            if config.intermediate_size > 0 {
                let mut neuron_pred = SparsityPredictor::new(
                    input_dim,
                    hidden_dim,
                    config.intermediate_size,
                    (layer_idx as u64) * 2 + 1,
                );
                let n_samples = &self.neuron_samples[layer_idx];
                let k_neurons = ((config.intermediate_size as f32 * keep_ratio).ceil() as usize)
                    .clamp(1, config.intermediate_size);
                if !n_samples.is_empty() {
                    let recall = train_single_predictor(
                        &mut neuron_pred,
                        n_samples,
                        k_neurons,
                        lr,
                        epochs,
                        batch_size,
                    );
                    tracing::debug!(
                        layer = layer_idx,
                        k = k_neurons,
                        recall = format_args!("{:.3}", recall),
                        "trained neuron predictor"
                    );
                } else {
                    let (mask, _) =
                        top_k_binary_mask(&self.neuron_importance[layer_idx], k_neurons);
                    let pos_weight = compute_pos_weight(k_neurons, config.intermediate_size);
                    let mut opt = PredictorAdamW::new(&neuron_pred);
                    for _ in 0..epochs {
                        neuron_pred.train_batch_adamw(
                            &[&fallback_input],
                            &[&mask],
                            lr,
                            pos_weight,
                            &mut opt,
                        );
                    }
                }
                store.set_neuron_predictor(layer_idx, neuron_pred);
            }
        }

        store
    }
}

fn reservoir_push<T, F: FnOnce() -> T>(
    buf: &mut Vec<T>,
    seen: &mut u64,
    cap: usize,
    rng: &mut StdRng,
    make: F,
) {
    *seen += 1;
    if buf.len() < cap {
        buf.push(make());
    } else {
        let slot = rng.gen_range(0..*seen) as usize;
        if slot < cap {
            buf[slot] = make();
        }
    }
}

/// Convert raw importance scores into a binary top-`k` target mask (1.0 for top-`k`
/// active indices, 0.0 otherwise) plus the sorted ground-truth top-`k` index set.
/// Avoids `score / max` outlier collapse when a single neuron is 100× larger.
fn top_k_binary_mask(scores: &[f32], k: usize) -> (Vec<f32>, Vec<usize>) {
    let n = scores.len();
    let mut mask = vec![0.0f32; n];
    if n == 0 || k == 0 {
        return (mask, Vec::new());
    }
    let mut indexed: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite() && *v > 0.0)
        .collect();
    if indexed.is_empty() {
        return (mask, Vec::new());
    }
    let take = k.min(indexed.len());
    if take < indexed.len() {
        indexed.select_nth_unstable_by(take, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        indexed.truncate(take);
    }
    let mut truth: Vec<usize> = indexed.into_iter().map(|(i, _)| i).collect();
    truth.sort_unstable();
    for &i in &truth {
        mask[i] = 1.0;
    }
    (mask, truth)
}

fn compute_pos_weight(k: usize, total: usize) -> f32 {
    if k == 0 || total == 0 || k >= total {
        return 1.0;
    }
    let p = k as f32 / total as f32;
    ((1.0 - p) / p).clamp(1.0, 10.0)
}

fn train_single_predictor(
    predictor: &mut SparsityPredictor,
    samples: &[(Vec<f32>, Vec<f32>)],
    k: usize,
    lr: f32,
    epochs: usize,
    batch_size: usize,
) -> f32 {
    let n = samples.len();
    if n == 0 {
        return 1.0;
    }
    let prepared: Vec<(&[f32], Vec<f32>, Vec<usize>)> = samples
        .iter()
        .map(|(x, raw_scores)| {
            let (mask, truth) = top_k_binary_mask(raw_scores, k);
            (x.as_slice(), mask, truth)
        })
        .collect();

    let pos_weight = compute_pos_weight(k, predictor.output_dim());
    let mut opt = PredictorAdamW::new(predictor);
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(0x5EED_A0A3);

    let mut batch_x: Vec<&[f32]> = Vec::with_capacity(batch_size);
    let mut batch_y: Vec<&[f32]> = Vec::with_capacity(batch_size);

    for _ in 0..epochs {
        // Fisher-Yates shuffle each epoch for better mini-batch SGD/AdamW convergence.
        for i in (1..n).rev() {
            let j = rng.gen_range(0..=i);
            order.swap(i, j);
        }
        for chunk in order.chunks(batch_size) {
            batch_x.clear();
            batch_y.clear();
            for &idx in chunk {
                batch_x.push(prepared[idx].0);
                batch_y.push(prepared[idx].1.as_slice());
            }
            predictor.train_batch_adamw(&batch_x, &batch_y, lr, pos_weight, &mut opt);
        }
    }

    let eval_x: Vec<&[f32]> = prepared.iter().map(|(x, _, _)| *x).collect();
    let eval_truth: Vec<Vec<usize>> = prepared.iter().map(|(_, _, t)| t.clone()).collect();
    predictor.eval_recall_at_k(&eval_x, &eval_truth, k)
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
    fn test_train_predictors_and_skip_deltanet_heads() {
        let config = LlmConfig {
            num_heads: 4,
            num_layers: 2,
            intermediate_size: 8,
            hidden_size: 16,
            num_kv_heads: 2,
            head_dim: 4,
            layer_types: Some(vec!["linear_attention".into(), "full_attention".into()]),
            ..LlmConfig::default()
        };
        let mut data = CalibrationData::new(&config);
        data.head_importance[1] = vec![8.0, 6.0, 4.0, 2.0];
        data.neuron_importance[0] = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        data.neuron_importance[1] = vec![8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        data.num_samples = 10;
        data.finalize();

        let store = data.train_predictors(&config, 8, 0.01, 50);
        assert_eq!(store.num_layers(), 2);

        let input = vec![0.1f32; 16];
        // Layer 0 is linear_attention (GatedDeltaNet) -> no head predictor!
        assert!(store.predict_heads(0, &input, 2).is_none());
        // Layer 1 is full_attention -> has head predictor
        let heads = store.predict_heads(1, &input, 2).unwrap();
        assert_eq!(heads.len(), 2);
        assert!(heads.iter().all(|&h| h < 4));
    }

    #[test]
    fn test_calibration_distinguishes_active_heads_and_neurons_weighted_by_down_norm() {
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
        for tok in 0..4 {
            let emb: Vec<f32> = (0..8).map(|i| 0.5 + 0.1 * ((tok + i) as f32)).collect();
            model.embedding.weights.set_weights(tok, &emb);
        }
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
        // Activate neurons 1, 3, 4 equally in gate/up, but give neuron 3 tiny down_proj norm
        // so down_proj column-norm weighting ranks [1, 4] ahead of 3!
        for &n in &[1usize, 3usize, 4usize] {
            model.layers[0].mlp.gate_proj.weights.set_weights(n, &[2.0; 8]);
            model.layers[0].mlp.up_proj.weights.set_weights(n, &[2.0; 8]);
        }
        for r in 0..8 {
            let mut dw = vec![0.0; 6];
            dw[1] = 2.0;
            dw[3] = 0.01;
            dw[4] = 2.0;
            model.layers[0].mlp.down_proj.weights.set_weights(r, &dw);
        }

        let mut cal = CalibrationData::new(&config);
        cal.calibrate_sequence(&mut model, &[0, 1, 2, 3]);
        cal.finalize();

        assert!(cal.head_importance[0][2] > 0.5);
        assert!(cal.head_importance[0][0] < 1e-6);
        assert!(cal.neuron_importance[0][1] > cal.neuron_importance[0][3] * 10.0);
        assert!(cal.neuron_importance[0][4] > cal.neuron_importance[0][3] * 10.0);

        let store = cal.train_predictors_with_options(&config, 16, 0.02, 80, 0.34, 4);
        let probe = &cal.neuron_samples[0][0].0;
        let top_neurons = store.predict_neurons(0, probe, 2).unwrap();
        assert!(
            top_neurons.contains(&1) && top_neurons.contains(&4),
            "trained neuron predictor should pick high down-weighted neurons [1, 4], got {:?}",
            top_neurons
        );
    }

    #[test]
    fn test_calibration_finalize_is_idempotent() {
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
        data.finalize(); // second call must be a no-op!

        assert!((data.head_importance[0][0] - 2.0).abs() < 1e-5);
        assert!((data.head_importance[0][1] - 4.0).abs() < 1e-5);
        assert!((data.neuron_importance[0][2] - 0.6).abs() < 1e-5);
    }
}
