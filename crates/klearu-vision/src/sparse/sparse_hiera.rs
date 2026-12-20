use klearu_dejavu::predictor::SparsityPredictor;

use crate::config::HieraConfig;
use crate::layers::gelu_inplace;
use crate::model::hiera::HieraModel;
use crate::sparse::calibrate::mean_token;
use crate::sparse::predictor_store::VisionPredictorStore;
use crate::sparse::sparse_attention::forward_sparse_attention;
use crate::sparse::sparse_mlp::forward_sparse_mlp_batch;

/// Hiera model with SLIDE-based sparsity for MLPs and attention heads.
///
/// Block indices are flattened across stages: stage 0 block 0 = index 0,
/// stage 0 block 1 = index 1, ..., stage 1 block 0 = sum(depths[0..1]), etc.
pub struct SparseHieraModel {
    pub model: HieraModel,
    pub predictors: VisionPredictorStore,
}

impl SparseHieraModel {
    pub fn new(model: HieraModel, predictors: VisionPredictorStore) -> Self {
        Self { model, predictors }
    }

    /// Build a `VisionPredictorStore` for Hiera with per-stage dimensions.
    ///
    /// Since Hiera has varying `embed_dims` and `num_heads` across stages, each
    /// block's predictor is constructed with the exact stage input/output dims.
    pub fn build_predictors(
        config: &HieraConfig,
        predictor_hidden: usize,
        neuron_sparsity: f32,
        head_sparsity: f32,
        seed: u64,
    ) -> VisionPredictorStore {
        let total_blocks: usize = config.depths.iter().sum();
        let mut mlp_predictors = Vec::with_capacity(total_blocks);
        let mut head_predictors = Vec::with_capacity(total_blocks);

        let mut flat_idx: u64 = 0;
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
            head_sparsity,
            false,
        )
    }

    /// Forward pass with sparse MLP and sparse attention heads.
    pub fn forward(&self, image: &[f32]) -> Vec<f32> {
        let features = self.forward_features(image);
        let mut logits = vec![0.0f32; self.model.config.num_classes];
        self.model.head.forward(&features, &mut logits);
        logits
    }

    /// Forward features with sparse blocks, returning pooled features before the head.
    pub fn forward_features(&self, image: &[f32]) -> Vec<f32> {
        let image_size = self.model.config.image_size;
        let dim0 = self.model.config.embed_dims[0];

        // Patch embedding (dense)
        let (grid_h, grid_w) = self.model.patch_embed.output_dims(image_size, image_size);
        let num_patches = grid_h * grid_w;
        let mut conv_out = vec![0.0f32; dim0 * num_patches];
        self.model
            .patch_embed
            .forward(image, image_size, image_size, &mut conv_out);

        // Transpose [C, H, W] -> [H*W, C]
        let mut tokens = vec![0.0f32; num_patches * dim0];
        for c in 0..dim0 {
            for p in 0..num_patches {
                tokens[p * dim0 + c] = conv_out[c * num_patches + p];
            }
        }

        let mut h = grid_h;
        let mut w = grid_w;
        let mut dim = dim0;

        let mut flat_block_idx = 0usize;

        for s in 0..4 {
            // Token merge (dense BLAS)
            if let Some(ref merge) = self.model.merges[s] {
                tokens = merge.forward(&tokens, h, w, dim);
                h /= 2;
                w /= 2;
                dim = self.model.config.embed_dims[s];
            }

            let seq_len = h * w;
            let mlp_hidden = self.model.config.mlp_hidden_dim(s);
            let num_heads = self.model.config.num_heads[s];

            for block in &self.model.stages[s] {
                // --- Pre-attention LayerNorm & Sparse/Dense Attention ---
                let mut normed1 = tokens.clone();
                for t in 0..seq_len {
                    block.norm1.forward(&mut normed1[t * dim..(t + 1) * dim]);
                }

                let attn_mean = mean_token(&normed1, seq_len, dim);
                let active_heads =
                    self.predictors
                        .select_heads(flat_block_idx, &attn_mean, num_heads);

                let attn_out = if let Some(ref heads) = active_heads {
                    forward_sparse_attention(&block.attn, &normed1, seq_len, heads)
                } else {
                    block.attn.forward(&normed1, seq_len)
                };
                for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
                    *x += a;
                }

                // --- Post-attention LayerNorm & Packed Sparse/Dense MLP ---
                let mut normed2 = tokens.clone();
                for t in 0..seq_len {
                    block.norm2.forward(&mut normed2[t * dim..(t + 1) * dim]);
                }

                let mlp_mean = mean_token(&normed2, seq_len, dim);
                let active_neurons =
                    self.predictors
                        .select_neurons(flat_block_idx, &mlp_mean, mlp_hidden);

                let mlp_out = if let Some(ref neurons) = active_neurons {
                    forward_sparse_mlp_batch(
                        &block.mlp_fc1,
                        &block.mlp_fc2,
                        &normed2,
                        seq_len,
                        neurons,
                    )
                } else {
                    let mut hidden = block.mlp_fc1.forward_batch_alloc(&normed2, seq_len);
                    gelu_inplace(&mut hidden);
                    block.mlp_fc2.forward_batch_alloc(&hidden, seq_len)
                };
                for (x, m) in tokens.iter_mut().zip(mlp_out.iter()) {
                    *x += m;
                }

                flat_block_idx += 1;
            }
        }

        // Global average pool
        let seq_len = h * w;
        let mut pooled = mean_token(&tokens, seq_len, dim);
        self.model.final_norm.forward(&mut pooled);
        pooled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::test_utils::{init_hiera_nonzero, make_test_image};

    fn tiny_test_config() -> HieraConfig {
        HieraConfig {
            image_size: 32,
            in_channels: 3,
            patch_size: 4,
            embed_dims: [8, 16, 32, 64],
            num_heads: [1, 2, 4, 8],
            depths: [1, 1, 1, 1],
            mask_unit_size: 8,
            mlp_ratio: 2.0,
            num_classes: 5,
        }
    }

    #[test]
    fn test_sparse_hiera_nonzero_full_sparsity_matches_dense() {
        let config = tiny_test_config();

        let mut model_dense = HieraModel::new(config.clone());
        init_hiera_nonzero(&mut model_dense, 1111);

        let mut model_sparse = HieraModel::new(config.clone());
        init_hiera_nonzero(&mut model_sparse, 1111);

        let input = make_test_image(3 * 32 * 32, 37);
        let dense_out = model_dense.forward(&input);
        assert!(dense_out.iter().any(|&v| v.abs() > 1e-3));

        let predictors =
            SparseHieraModel::build_predictors(&config, 8, 1.0, 1.0, 42).with_calibrated(true);
        let sparse_model = SparseHieraModel::new(model_sparse, predictors);
        let sparse_out = sparse_model.forward(&input);

        assert_eq!(dense_out.len(), sparse_out.len());
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - sparse_out[i]).abs() < 1e-4,
                "logit[{i}]: dense={}, sparse={}",
                dense_out[i],
                sparse_out[i],
            );
        }
    }

    #[test]
    fn test_sparse_hiera_calibrated_pruning_runs() {
        let config = tiny_test_config();
        let predictors =
            SparseHieraModel::build_predictors(&config, 8, 0.5, 0.5, 42).with_calibrated(true);
        let mut model = HieraModel::new(config);
        init_hiera_nonzero(&mut model, 1112);
        let sparse_model = SparseHieraModel::new(model, predictors);

        let input = make_test_image(3 * 32 * 32, 41);
        let logits = sparse_model.forward(&input);
        assert_eq!(logits.len(), 5);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_sparse_hiera_predictor_counts() {
        let config = tiny_test_config();
        let total_blocks: usize = config.depths.iter().sum();
        let predictors = SparseHieraModel::build_predictors(&config, 4, 0.5, 0.5, 42);

        assert_eq!(predictors.mlp_predictors.len(), total_blocks);
        assert_eq!(predictors.head_predictors.len(), total_blocks);
    }
}
