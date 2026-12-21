pub mod calibrate;
pub mod predictor_store;
pub mod sparse_attention;
pub mod sparse_mlp;

/// Re-export predictor-free CATS/TEAL sparsity module under `sparse::cats_teal` as well.
pub use crate::cats_teal;

use klearu_accel::simd::axpy_simd;

use crate::config::LlmConfig;
use crate::model::attention::AttentionScratch;
use crate::model::block::AttentionLayer;
use crate::model::Model;

use predictor_store::PredictorStore;
use sparse_attention::SparseAttentionScratch;

/// Reusable scratch buffers for zero-allocation sparse decode across layers/tokens.
struct SparseDecodeScratch {
    norm_buf: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_out: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    pred_hidden: Vec<f32>,
    pred_logits: Vec<f32>,
    mlp_indices: Vec<usize>,
    mlp_acts: Vec<f32>,
    dense_attn_scratch: AttentionScratch,
    sparse_attn_scratch: SparseAttentionScratch,
}

impl SparseDecodeScratch {
    fn new(config: &LlmConfig) -> Self {
        let max_seq = if config.is_qwen35() {
            config.max_seq_len.min(8192)
        } else {
            config.max_seq_len
        };
        Self {
            norm_buf: vec![0.0; config.hidden_size],
            attn_out: vec![0.0; config.hidden_size],
            mlp_out: vec![0.0; config.hidden_size],
            gate_buf: vec![0.0; config.intermediate_size],
            up_buf: vec![0.0; config.intermediate_size],
            pred_hidden: Vec::new(),
            pred_logits: Vec::new(),
            mlp_indices: Vec::with_capacity(config.intermediate_size),
            mlp_acts: Vec::with_capacity(config.intermediate_size),
            dense_attn_scratch: AttentionScratch::new(
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                max_seq,
                config.is_qwen35(),
            ),
            sparse_attn_scratch: SparseAttentionScratch::new(
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                max_seq,
            ),
        }
    }
}

/// Model wrapper that applies DejaVu predictor-based sparsity during decode inference.
///
/// Uses explicit **keep ratios** in `[0.0, 1.0]` (`1.0` = keep 100% / dense,
/// `0.5` = keep 50% / true sparsity `0.5`). True sparsity is `1.0 - keep_ratio`.
pub struct SparseModel {
    pub model: Model,
    pub predictor_store: PredictorStore,
    /// Fraction of attention heads to KEEP in `[0.0, 1.0]` (`1.0` = dense / 0% sparse).
    pub head_keep_ratio: f32,
    /// Fraction of MLP neurons to KEEP in `[0.0, 1.0]` (`1.0` = dense / 0% sparse).
    pub neuron_keep_ratio: f32,
    scratch: SparseDecodeScratch,
}

impl SparseModel {
    /// Construct a `SparseModel` specifying keep ratios in `[0.0, 1.0]` (clamped).
    /// E.g., `head_keep_ratio = 0.5` keeps 50% of heads (true sparsity = 0.5).
    pub fn new(
        model: Model,
        predictor_store: PredictorStore,
        head_keep_ratio: f32,
        neuron_keep_ratio: f32,
    ) -> Self {
        let scratch = SparseDecodeScratch::new(&model.config);
        Self {
            model,
            predictor_store,
            head_keep_ratio: head_keep_ratio.clamp(0.0, 1.0),
            neuron_keep_ratio: neuron_keep_ratio.clamp(0.0, 1.0),
            scratch,
        }
    }

    /// Construct a `SparseModel` specifying true **sparsity** fractions (fraction skipped),
    /// where `keep_ratio = 1.0 - sparsity`.
    pub fn from_sparsity(
        model: Model,
        predictor_store: PredictorStore,
        head_sparsity: f32,
        neuron_sparsity: f32,
    ) -> Self {
        Self::new(
            model,
            predictor_store,
            1.0 - head_sparsity.clamp(0.0, 1.0),
            1.0 - neuron_sparsity.clamp(0.0, 1.0),
        )
    }

    /// True head sparsity (fraction of heads skipped = `1.0 - head_keep_ratio`).
    #[inline]
    pub fn head_sparsity(&self) -> f32 {
        1.0 - self.head_keep_ratio.clamp(0.0, 1.0)
    }

    /// True neuron sparsity (fraction of MLP neurons skipped = `1.0 - neuron_keep_ratio`).
    #[inline]
    pub fn neuron_sparsity(&self) -> f32 {
        1.0 - self.neuron_keep_ratio.clamp(0.0, 1.0)
    }

    /// Borrow the underlying model config.
    #[inline]
    pub fn config(&self) -> &LlmConfig {
        &self.model.config
    }

    /// Reset all KV caches and DeltaNet states.
    pub fn reset_kv_caches(&mut self) {
        self.model.reset_kv_caches();
    }

    /// Apply LM head to a post-final-norm hidden state.
    pub fn apply_lm_head(&self, hidden: &[f32]) -> Vec<f32> {
        self.model.apply_lm_head(hidden)
    }

    /// Dense batched prefill returning the post-final-norm hidden state of the last token.
    pub fn forward_prefill_hidden(&mut self, token_ids: &[u32]) -> Vec<f32> {
        self.model.forward_prefill_hidden(token_ids)
    }

    /// Sparse decode returning the post-final-norm hidden state (enabling steered generation).
    ///
    /// - Skips predictor execution entirely when `keep_ratio >= 1.0`.
    /// - Falls back to exact dense execution whenever a layer lacks a predictor (`None`)
    ///   or uses `GatedDeltaNet` / `output_gate` attention.
    /// - Uses pre-allocated scratch buffers across all layers and tokens.
    pub fn forward_decode_sparse_hidden(&mut self, token_id: u32, position: usize) -> Vec<f32> {
        let head_kr = self.head_keep_ratio.clamp(0.0, 1.0);
        let neuron_kr = self.neuron_keep_ratio.clamp(0.0, 1.0);

        if !self.predictor_store.is_calibrated() || (head_kr >= 1.0 && neuron_kr >= 1.0) {
            return self.model.forward_decode_hidden(token_id, position);
        }

        let num_layers = self.model.config.num_layers;
        let hidden_size = self.model.config.hidden_size;
        let num_heads = self.model.config.num_heads;
        let intermediate_size = self.model.config.intermediate_size;
        let kv_cfg = if self.model.kv_sparsity.enabled {
            Some(&self.model.kv_sparsity)
        } else {
            None
        };

        let mut hidden = vec![0.0f32; hidden_size];
        self.model.embedding.forward(token_id, &mut hidden);

        let scratch = &mut self.scratch;

        for layer_idx in 0..num_layers {
            scratch.norm_buf.copy_from_slice(&hidden);
            self.model.layers[layer_idx]
                .attn_norm
                .forward(&mut scratch.norm_buf);

            match &self.model.layers[layer_idx].attention {
                AttentionLayer::Standard(attn) => {
                    let sparse_heads = if attn.output_gate || head_kr >= 1.0 {
                        None
                    } else {
                        let k = ((num_heads as f32) * head_kr).ceil() as usize;
                        if k >= num_heads {
                            None
                        } else {
                            self.predictor_store.predict_heads_into(
                                layer_idx,
                                &scratch.norm_buf,
                                k,
                                &mut scratch.pred_hidden,
                                &mut scratch.pred_logits,
                            )
                        }
                    };

                    if let Some(ref head_indices) = sparse_heads {
                        sparse_attention::forward_sparse_into(
                            attn,
                            &scratch.norm_buf,
                            position,
                            &self.model.rope,
                            self.model.kv_caches.layer_mut(layer_idx),
                            head_indices,
                            kv_cfg,
                            &mut scratch.attn_out,
                            &mut scratch.sparse_attn_scratch,
                        );
                    } else {
                        attn.forward_into_buffered_with_kv_sparsity(
                            &scratch.norm_buf,
                            position,
                            &self.model.rope,
                            self.model.kv_caches.layer_mut(layer_idx),
                            &mut scratch.attn_out,
                            &mut scratch.dense_attn_scratch,
                            kv_cfg,
                        );
                    }
                }
                AttentionLayer::GatedDeltaNet(dn) => {
                    let state = self
                        .model
                        .deltanet_states
                        .layer_mut(layer_idx)
                        .expect("DeltaNet state missing for linear attention layer");
                    dn.forward_decode_into(&scratch.norm_buf, state, &mut scratch.attn_out);
                }
            }

            axpy_simd(&mut hidden, &scratch.attn_out, 1.0);

            scratch.norm_buf.copy_from_slice(&hidden);
            self.model.layers[layer_idx]
                .mlp_norm
                .forward(&mut scratch.norm_buf);

            let sparse_neurons = if neuron_kr >= 1.0 {
                None
            } else {
                let k = ((intermediate_size as f32) * neuron_kr).ceil() as usize;
                if k >= intermediate_size {
                    None
                } else {
                    self.predictor_store.predict_neurons_into(
                        layer_idx,
                        &scratch.norm_buf,
                        k,
                        &mut scratch.pred_hidden,
                        &mut scratch.pred_logits,
                    )
                }
            };

            if let Some(ref neuron_indices) = sparse_neurons {
                sparse_mlp::forward_sparse_into(
                    &self.model.layers[layer_idx].mlp,
                    &scratch.norm_buf,
                    neuron_indices,
                    &mut scratch.mlp_out,
                    &mut scratch.mlp_indices,
                    &mut scratch.mlp_acts,
                );
            } else {
                self.model.layers[layer_idx].mlp.forward_into(
                    &scratch.norm_buf,
                    &mut scratch.mlp_out,
                    &mut scratch.gate_buf,
                    &mut scratch.up_buf,
                );
            }

            axpy_simd(&mut hidden, &scratch.mlp_out, 1.0);
        }

        self.model.final_norm.forward(&mut hidden);
        hidden
    }

    /// Sparse decode: predict important heads/neurons, compute only those, and return logits.
    pub fn forward_decode_sparse(&mut self, token_id: u32, position: usize) -> Vec<f32> {
        let hidden = self.forward_decode_sparse_hidden(token_id, position);
        self.model.apply_lm_head(&hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LlmConfig;

    #[test]
    fn test_sparse_model_creation_and_clamping() {
        let config = LlmConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 32,
            num_layers: 2,
            max_seq_len: 16,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };
        let model = Model::new(config.clone());
        let store = PredictorStore::new(config.num_layers);
        let sparse = SparseModel::new(model, store, 1.5, -0.2);
        assert_eq!(sparse.head_keep_ratio, 1.0);
        assert_eq!(sparse.neuron_keep_ratio, 0.0);
        assert!((sparse.head_sparsity() - 0.0).abs() < 1e-6);
        assert!((sparse.neuron_sparsity() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_sparse_model_missing_layer_predictor_falls_back_to_exact_dense() {
        use klearu_dejavu::predictor::SparsityPredictor;

        let config = LlmConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 24,
            num_layers: 2,
            max_seq_len: 16,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };

        let init = |m: &mut Model| {
            for i in 0..config.vocab_size {
                let row: Vec<f32> = (0..config.hidden_size)
                    .map(|j| ((i * 5 + j * 3) as f32 * 0.13).sin() * 0.5)
                    .collect();
                m.embedding.weights.set_weights(i, &row);
            }
            m.final_norm.weight.fill(1.0);
            for (li, l) in m.layers.iter_mut().enumerate() {
                l.attn_norm.weight.fill(1.0);
                l.mlp_norm.weight.fill(1.0);
                if let AttentionLayer::Standard(ref mut a) = l.attention {
                    for r in 0..a.q_proj.out_features() {
                        let w: Vec<f32> = (0..16).map(|c| ((r + c + li) as f32 * 0.1).sin() * 0.2).collect();
                        a.q_proj.weights.set_weights(r, &w);
                    }
                    for r in 0..a.k_proj.out_features() {
                        let w: Vec<f32> = (0..16).map(|c| ((r * 2 + c + li) as f32 * 0.1).cos() * 0.2).collect();
                        a.k_proj.weights.set_weights(r, &w);
                        a.v_proj.weights.set_weights(r, &w);
                    }
                    for r in 0..16 {
                        let w: Vec<f32> = (0..16).map(|c| ((r * 3 + c) as f32 * 0.1).sin() * 0.2).collect();
                        a.o_proj.weights.set_weights(r, &w);
                    }
                }
                for r in 0..24 {
                    let w: Vec<f32> = (0..16).map(|c| ((r + c * 2) as f32 * 0.1).sin() * 0.2).collect();
                    l.mlp.gate_proj.weights.set_weights(r, &w);
                    l.mlp.up_proj.weights.set_weights(r, &w);
                }
                for r in 0..16 {
                    let w: Vec<f32> = (0..24).map(|c| ((r * 5 + c) as f32 * 0.1).cos() * 0.2).collect();
                    l.mlp.down_proj.weights.set_weights(r, &w);
                }
            }
        };

        let mut dense = Model::new(config.clone());
        let mut sparse_inner = Model::new(config.clone());
        init(&mut dense);
        init(&mut sparse_inner);

        // Install a predictor ONLY on layer 0 (with keep_ratio = 1.0 -> skips predictor)
        // and leave layer 1 with NO predictors (must trigger dense fallback, NOT heads [0..k]!).
        let mut store = PredictorStore::new(2);
        store.set_head_predictor(0, SparsityPredictor::new(16, 8, 4, 1));
        store.set_neuron_predictor(0, SparsityPredictor::new(16, 8, 24, 2));

        let mut sparse_full_keep = SparseModel::new(sparse_inner, store, 1.0, 1.0);
        let d_logits = dense.forward_decode(3, 0);
        let s_logits = sparse_full_keep.forward_decode_sparse(3, 0);
        for (a, b) in d_logits.iter().zip(s_logits.iter()) {
            assert!((a - b).abs() < 1e-5, "keep_ratio=1.0 must match dense: {a} vs {b}");
        }

        // Now set keep_ratio = 0.5 with ONLY a dummy predictor on layer 0's heads (missing
        // neuron predictors on both layers and head predictor on layer 1 -> those must run dense!).
        dense.reset_kv_caches();
        let mut sparse_inner2 = Model::new(config.clone());
        init(&mut sparse_inner2);
        let mut store2 = PredictorStore::new(2);
        // Set only layer 1's head predictor to None, layer 0's neuron predictor to None,
        // and layer 0's head predictor to a dummy predictor -> layer 1 must still be dense.
        store2.set_head_predictor(0, SparsityPredictor::new(16, 8, 4, 7));
        let mut sparse_partial = SparseModel::new(sparse_inner2, store2, 0.5, 0.5);
        let out = sparse_partial.forward_decode_sparse(3, 0);
        assert_eq!(out.len(), config.vocab_size);
        assert!(out.iter().all(|x| x.is_finite()));
    }
}
