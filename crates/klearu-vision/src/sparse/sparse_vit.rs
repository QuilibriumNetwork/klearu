use crate::layers::gelu_inplace;
use crate::model::vit::{PoolType, ViTModel};
use crate::sparse::calibrate::mean_token;
use crate::sparse::predictor_store::VisionPredictorStore;
use crate::sparse::sparse_attention::{forward_attention_with_options, forward_sparse_attention};
use crate::sparse::sparse_mlp::forward_sparse_mlp_batch;
use crate::sparse::tome::{TomeConfig, merge_tokens, merge_tokens_by_features};

/// ViT / DINOv2 model with SLIDE-based sparsity and optional training-free
/// Token Merging (ToMe).
pub struct SparseViTModel {
    pub model: ViTModel,
    pub predictors: VisionPredictorStore,
    /// Optional training-free Bolya et al. (ICLR 2023) Token Merging configuration.
    pub tome: Option<TomeConfig>,
}

impl SparseViTModel {
    pub fn new(model: ViTModel, predictors: VisionPredictorStore) -> Self {
        Self {
            model,
            predictors,
            tome: None,
        }
    }

    /// Enable training-free Token Merging (ToMe) on this ViT / DINOv2 model.
    pub fn with_tome(mut self, tome: TomeConfig) -> Self {
        self.tome = Some(tome);
        self
    }

    /// Forward pass with sparse/dense BLAS attention, optional LayerScale (`ls1`/`ls2`),
    /// optional Token Merging (ToMe), and packed-weight sparse/dense BLAS MLP.
    pub fn forward(&self, image: &[f32]) -> Vec<f32> {
        let embed_dim = self.model.config.embed_dim;
        let image_size = self.model.config.image_size;

        let patch_tokens = self.model.patch_embed.forward(image, image_size, image_size);
        let num_patches = patch_tokens.len() / embed_dim;

        let (mut tokens, mut seq_len) = if self.model.pool_type == PoolType::Cls {
            let seq_len = 1 + num_patches;
            let mut tokens = vec![0.0f32; seq_len * embed_dim];
            tokens[..embed_dim].copy_from_slice(&self.model.cls_token);
            tokens[embed_dim..].copy_from_slice(&patch_tokens);
            (tokens, seq_len)
        } else {
            (patch_tokens, num_patches)
        };

        // Add position embedding
        for (t, p) in tokens.iter_mut().zip(self.model.pos_embed.iter()) {
            *t += p;
        }

        let mut token_sizes = vec![1.0f32; seq_len];

        // Transformer blocks (guarded cleanly for empty blocks)
        for (block_idx, block) in self.model.blocks.iter().enumerate() {
            if seq_len == 0 {
                break;
            }
            let mlp_hidden = block.mlp_fc1.out_features();

            // ── 1. Pre-attention LayerNorm ────────────────────────────────
            let mut normed1 = tokens.clone();
            for t in 0..seq_len {
                block
                    .norm1
                    .forward(&mut normed1[t * embed_dim..(t + 1) * embed_dim]);
            }

            // Head predictor uses pre-attention normalized mean token
            let attn_mean = mean_token(&normed1, seq_len, embed_dim);
            let active_heads =
                self.predictors
                    .select_heads(block_idx, &attn_mean, block.attn.num_heads);

            // Attention (dense or packed-sparse, with proportional bias if ToMe is enabled)
            let (mut attn_out, mean_keys) = if self.tome.is_some() {
                forward_attention_with_options(
                    &block.attn,
                    &normed1,
                    seq_len,
                    active_heads.as_deref(),
                    None,
                    Some(&token_sizes),
                    true,
                )
            } else if let Some(ref heads) = active_heads {
                (
                    forward_sparse_attention(&block.attn, &normed1, seq_len, heads),
                    None,
                )
            } else {
                (block.attn.forward(&normed1, seq_len), None)
            };

            // Apply LayerScale 1 if present (e.g. DINOv2)
            if let Some(ref ls1) = block.ls1 {
                for t in 0..seq_len {
                    ls1.forward(&mut attn_out[t * embed_dim..(t + 1) * embed_dim]);
                }
            }
            for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
                *x += a;
            }

            // ── 2. Optional Token Merging (Bolya et al., between Attn & MLP) ──
            if let Some(tome_cfg) = self.tome {
                seq_len = if let Some(ref keys) = mean_keys {
                    merge_tokens(
                        &mut tokens,
                        keys,
                        block.attn.head_dim,
                        embed_dim,
                        &mut token_sizes,
                        &tome_cfg,
                    )
                } else {
                    merge_tokens_by_features(&mut tokens, embed_dim, &mut token_sizes, &tome_cfg)
                };
            }

            // ── 3. Post-attention LayerNorm & MLP ─────────────────────────
            let mut normed2 = tokens.clone();
            for t in 0..seq_len {
                block
                    .norm2
                    .forward(&mut normed2[t * embed_dim..(t + 1) * embed_dim]);
            }

            // MLP predictor uses post-attention (pre-MLP) normalized mean token
            let mlp_mean = mean_token(&normed2, seq_len, embed_dim);
            let active_neurons =
                self.predictors
                    .select_neurons(block_idx, &mlp_mean, mlp_hidden);

            let mut mlp_out = if let Some(ref neurons) = active_neurons {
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

            // Apply LayerScale 2 if present (e.g. DINOv2)
            if let Some(ref ls2) = block.ls2 {
                for t in 0..seq_len {
                    ls2.forward(&mut mlp_out[t * embed_dim..(t + 1) * embed_dim]);
                }
            }
            for (x, m) in tokens.iter_mut().zip(mlp_out.iter()) {
                *x += m;
            }
        }

        // Final norm
        for t in 0..seq_len {
            self.model
                .norm
                .forward(&mut tokens[t * embed_dim..(t + 1) * embed_dim]);
        }

        // Pool
        let pooled = match self.model.pool_type {
            PoolType::Cls => {
                if seq_len > 0 {
                    tokens[..embed_dim].to_vec()
                } else {
                    vec![0.0f32; embed_dim]
                }
            }
            PoolType::Mean => {
                let mut avg = vec![0.0f32; embed_dim];
                let total_size: f32 = token_sizes.iter().sum();
                if total_size > 0.0 {
                    for t in 0..seq_len {
                        let w = token_sizes[t];
                        let tok = &tokens[t * embed_dim..(t + 1) * embed_dim];
                        for d in 0..embed_dim {
                            avg[d] += w * tok[d];
                        }
                    }
                    let inv = 1.0 / total_size;
                    for v in &mut avg {
                        *v *= inv;
                    }
                }
                avg
            }
        };

        let mut logits = vec![0.0f32; self.model.head.out_features()];
        self.model.head.forward(&pooled, &mut logits);
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ViTConfig;
    use crate::layers::LayerScale;
    use crate::sparse::test_utils::{init_vit_nonzero, make_test_image};

    fn tiny_vit_config(pool_type: PoolType) -> ViTConfig {
        ViTConfig {
            image_size: 32,
            in_channels: 3,
            patch_size: 8,
            embed_dim: 16,
            num_heads: 4,
            num_layers: 2,
            mlp_ratio: 2.0,
            num_classes: 5,
            layer_norm_eps: 1e-5,
            pool_type,
        }
    }

    #[test]
    fn test_sparse_vit_nonzero_with_layerscale_matches_dense() {
        // Test BOTH Cls and Mean pooling with non-zero weights AND DINOv2 ls1/ls2!
        for pool in [PoolType::Cls, PoolType::Mean] {
            let config = tiny_vit_config(pool);
            let mut dense_model = ViTModel::new(config);
            for block in &mut dense_model.blocks {
                block.ls1 = Some(LayerScale::new(16, 1.0));
                block.ls2 = Some(LayerScale::new(16, 1.0));
            }
            init_vit_nonzero(&mut dense_model, 101);

            let mut sparse_inner = ViTModel::new(config);
            for block in &mut sparse_inner.blocks {
                block.ls1 = Some(LayerScale::new(16, 1.0));
                block.ls2 = Some(LayerScale::new(16, 1.0));
            }
            init_vit_nonzero(&mut sparse_inner, 101);

            let input = make_test_image(3 * 32 * 32, 7);
            let dense_out = dense_model.forward(&input);
            assert!(
                dense_out.iter().any(|&v| v.abs() > 1e-3),
                "non-zero model must produce non-zero logits"
            );

            // Full keep (sparsity=1.0)
            let predictors = VisionPredictorStore::new(2, 16, 32, 4, 8, 1.0, 1.0, 42)
                .with_calibrated(true);
            let sparse_model = SparseViTModel::new(sparse_inner, predictors);
            let sparse_out = sparse_model.forward(&input);

            for i in 0..dense_out.len() {
                assert!(
                    (dense_out[i] - sparse_out[i]).abs() < 1e-4,
                    "pool={pool:?} logit[{i}]: dense={}, sparse={}",
                    dense_out[i],
                    sparse_out[i]
                );
            }
        }
    }

    #[test]
    fn test_sparse_vit_calibrated_pruning_and_empty_blocks() {
        let config = tiny_vit_config(PoolType::Cls);
        let mut model_dense = ViTModel::new(config);
        init_vit_nonzero(&mut model_dense, 202);
        let mut model_sparse = ViTModel::new(config);
        init_vit_nonzero(&mut model_sparse, 202);

        let input = make_test_image(3 * 32 * 32, 9);
        let dense_out = model_dense.forward(&input);

        // Calibrated 50% pruning runs cleanly and differs from dense
        let predictors = VisionPredictorStore::new(2, 16, 32, 4, 8, 0.5, 0.5, 42)
            .with_calibrated(true);
        let sparse_model = SparseViTModel::new(model_sparse, predictors);
        let sparse_out = sparse_model.forward(&input);
        assert_eq!(sparse_out.len(), 5);
        assert!(sparse_out.iter().all(|v| v.is_finite()));
        let max_diff = dense_out
            .iter()
            .zip(sparse_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-5, "50% pruning on non-zero weights should alter outputs");

        // Guard empty blocks
        let empty_cfg = ViTConfig {
            num_layers: 0,
            ..tiny_vit_config(PoolType::Cls)
        };
        let mut m0 = ViTModel::new(empty_cfg);
        init_vit_nonzero(&mut m0, 303);
        let mut m1 = ViTModel::new(empty_cfg);
        init_vit_nonzero(&mut m1, 303);
        let d0 = m0.forward(&input);
        let s0 = SparseViTModel::new(m1, VisionPredictorStore::new(0, 16, 32, 4, 8, 0.5, 0.5, 1))
            .forward(&input);
        for i in 0..d0.len() {
            assert!((d0[i] - s0[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn test_sparse_vit_tome_r0_identity_and_active_merging() {
        let config = tiny_vit_config(PoolType::Cls);
        let mut dense_m = ViTModel::new(config);
        init_vit_nonzero(&mut dense_m, 404);
        let mut tome_r0_m = ViTModel::new(config);
        init_vit_nonzero(&mut tome_r0_m, 404);
        let mut tome_r4_m = ViTModel::new(config);
        init_vit_nonzero(&mut tome_r4_m, 404);

        let input = make_test_image(3 * 32 * 32, 11);
        let dense_out = dense_m.forward(&input);

        // ToMe with r = 0 (uncalibrated store -> dense BLAS) must match dense identically!
        let preds0 = VisionPredictorStore::new(2, 16, 32, 4, 8, 1.0, 1.0, 42);
        let tome_r0 = SparseViTModel::new(tome_r0_m, preds0).with_tome(TomeConfig::new(0, true, 1));
        let r0_out = tome_r0.forward(&input);
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - r0_out[i]).abs() < 1e-4,
                "ToMe r=0 logit[{i}]: dense={}, tome={}",
                dense_out[i],
                r0_out[i]
            );
        }

        // ToMe with r = 4 (training-free, uncalibrated) runs cleanly and changes logits
        let preds4 = VisionPredictorStore::new(2, 16, 32, 4, 8, 1.0, 1.0, 42);
        let tome_r4 = SparseViTModel::new(tome_r4_m, preds4).with_tome(TomeConfig::new(4, true, 4));
        let r4_out = tome_r4.forward(&input);
        assert_eq!(r4_out.len(), 5);
        assert!(r4_out.iter().all(|v| v.is_finite()));
        let delta = dense_out
            .iter()
            .zip(r4_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(delta > 1e-5, "ToMe r=4 should merge tokens and alter logits");
    }
}
