use klearu_dejavu::predictor::SparsityPredictor;

use crate::config::SwinConfig;
use crate::layers::gelu_inplace;
use crate::model::swin::SwinModel;
use crate::sparse::calibrate::mean_token;
use crate::sparse::predictor_store::VisionPredictorStore;
use crate::sparse::sparse_mlp::forward_sparse_mlp_batch;

/// Swin Transformer model with SLIDE-based MLP sparsity.
///
/// Attention is kept fully dense (batched BLAS window attention with shifted
/// windows and relative position bias), while the MLP inside each `SwinBlock`
/// uses packed-weight batched sparse SGEMM.
///
/// Block indices are flattened across stages: block 0 is `stages[0].blocks[0]`, etc.
pub struct SparseSwinModel {
    pub model: SwinModel,
    pub predictors: VisionPredictorStore,
}

impl SparseSwinModel {
    pub fn new(model: SwinModel, predictors: VisionPredictorStore) -> Self {
        Self { model, predictors }
    }

    /// Build a hierarchical [`VisionPredictorStore`] matching Swin's per-stage
    /// `embed_dims[s]` and `mlp_hidden_dim(s)`.
    pub fn build_predictors(
        config: &SwinConfig,
        predictor_hidden: usize,
        neuron_sparsity: f32,
        seed: u64,
    ) -> VisionPredictorStore {
        let total_blocks: usize = config.depths.iter().sum();
        let mut mlp_predictors = Vec::with_capacity(total_blocks);
        let mut head_predictors = Vec::with_capacity(total_blocks);

        let mut flat_idx = 0u64;
        for s in 0..4 {
            let dim = config.embed_dims[s];
            let mlp_hidden = config.mlp_hidden_dim(s);
            let num_heads = config.num_heads[s];
            for _ in 0..config.depths[s] {
                mlp_predictors.push(SparsityPredictor::new(
                    dim,
                    predictor_hidden,
                    mlp_hidden,
                    seed + flat_idx,
                ));
                head_predictors.push(SparsityPredictor::new(
                    dim,
                    predictor_hidden,
                    num_heads,
                    seed + total_blocks as u64 + flat_idx,
                ));
                flat_idx += 1;
            }
        }

        VisionPredictorStore::from_predictors(
            mlp_predictors,
            head_predictors,
            neuron_sparsity,
            1.0,
            false,
        )
    }

    /// Forward pass with packed-weight sparse MLPs and dense BLAS window attention.
    pub fn forward(&self, image: &[f32]) -> Vec<f32> {
        let image_size = self.model.config.image_size;
        let dim0 = self.model.config.embed_dims[0];

        // ── Patch embedding ──────────────────────────────────────────
        let (grid_h, grid_w) = self.model.patch_embed.output_dims(image_size, image_size);
        let num_patches = grid_h * grid_w;
        let mut conv_out = vec![0.0f32; dim0 * num_patches];
        self.model
            .patch_embed
            .forward(image, image_size, image_size, &mut conv_out);

        // Transpose [C, H, W] → [H*W, C]
        let mut tokens = vec![0.0f32; num_patches * dim0];
        for c in 0..dim0 {
            for p in 0..num_patches {
                tokens[p * dim0 + c] = conv_out[c * num_patches + p];
            }
        }

        // Patch norm
        for t in 0..num_patches {
            self.model
                .patch_norm
                .forward(&mut tokens[t * dim0..(t + 1) * dim0]);
        }

        // ── Stages ───────────────────────────────────────────────────
        let mut h = grid_h;
        let mut w = grid_w;
        let mut dim = dim0;
        let mut block_idx: usize = 0;

        for s in 0..4 {
            if let Some(ref ds) = self.model.stages[s].downsample {
                tokens = ds.forward(&tokens, h, w, dim);
                h /= 2;
                w /= 2;
                dim *= 2;
            }

            let mlp_hidden = self.model.config.mlp_hidden_dim(s);

            for block in &self.model.stages[s].blocks {
                let n = h * w;

                // ── Attention (dense BLAS window attention) ──────────
                let mut normed1 = tokens.clone();
                for t in 0..n {
                    block.norm1.forward(&mut normed1[t * dim..(t + 1) * dim]);
                }
                let attn_out = if block.shift_size > 0 {
                    block.attn.forward_shifted(&normed1, h, w, block.shift_size)
                } else {
                    block.attn.forward(&normed1, h, w)
                };
                for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
                    *x += a;
                }

                // ── Post-attention norm & Sparse/Dense MLP ───────────
                let mut normed2 = tokens.clone();
                for t in 0..n {
                    block.norm2.forward(&mut normed2[t * dim..(t + 1) * dim]);
                }

                let mlp_mean = mean_token(&normed2, n, dim);
                let active_neurons =
                    self.predictors
                        .select_neurons(block_idx, &mlp_mean, mlp_hidden);

                let mlp_out = if let Some(ref neurons) = active_neurons {
                    forward_sparse_mlp_batch(
                        &block.mlp_fc1,
                        &block.mlp_fc2,
                        &normed2,
                        n,
                        neurons,
                    )
                } else {
                    let mut hidden = block.mlp_fc1.forward_batch_alloc(&normed2, n);
                    gelu_inplace(&mut hidden);
                    block.mlp_fc2.forward_batch_alloc(&hidden, n)
                };
                for (x, m) in tokens.iter_mut().zip(mlp_out.iter()) {
                    *x += m;
                }

                block_idx += 1;
            }
        }

        // ── Global average pool + final norm + head ──────────────────
        let n = h * w;
        let mut pooled = mean_token(&tokens, n, dim);
        self.model.final_norm.forward(&mut pooled);

        let mut logits = vec![0.0f32; self.model.config.num_classes];
        self.model.head.forward(&pooled, &mut logits);
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SwinConfig;
    use crate::sparse::test_utils::{init_swin_nonzero, make_test_image};

    fn tiny_test_config() -> SwinConfig {
        SwinConfig {
            image_size: 56,
            in_channels: 3,
            patch_size: 4,
            embed_dims: [8, 16, 32, 64],
            num_heads: [2, 2, 4, 8],
            depths: [2, 1, 1, 1], // depth=2 in stage 0 exercises shifted window too!
            window_size: 7,
            mlp_ratio: 2.0,
            num_classes: 5,
            layer_norm_eps: 1e-5,
        }
    }

    #[test]
    fn test_sparse_swin_nonzero_full_sparsity_matches_dense() {
        let config = tiny_test_config();

        let mut model_dense = SwinModel::new(config.clone());
        init_swin_nonzero(&mut model_dense, 909);

        let mut model_sparse = SwinModel::new(config.clone());
        init_swin_nonzero(&mut model_sparse, 909);

        let input = make_test_image(3 * 56 * 56, 29);
        let dense_out = model_dense.forward(&input);
        assert!(dense_out.iter().any(|&v| v.abs() > 1e-3));

        let predictors =
            SparseSwinModel::build_predictors(&config, 8, 1.0, 42).with_calibrated(true);
        let sparse_model = SparseSwinModel::new(model_sparse, predictors);
        let sparse_out = sparse_model.forward(&input);

        assert_eq!(dense_out.len(), sparse_out.len());
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - sparse_out[i]).abs() < 1e-4,
                "logit[{i}]: dense={}, sparse={}",
                dense_out[i],
                sparse_out[i]
            );
        }
    }

    #[test]
    fn test_sparse_swin_calibrated_pruning_runs() {
        let config = tiny_test_config();
        let mut model = SwinModel::new(config.clone());
        init_swin_nonzero(&mut model, 910);
        let predictors =
            SparseSwinModel::build_predictors(&config, 8, 0.5, 42).with_calibrated(true);
        assert_eq!(predictors.mlp_predictors.len(), 5);
        let sparse_model = SparseSwinModel::new(model, predictors);

        let input = make_test_image(3 * 56 * 56, 31);
        let logits = sparse_model.forward(&input);
        assert_eq!(logits.len(), 5);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
