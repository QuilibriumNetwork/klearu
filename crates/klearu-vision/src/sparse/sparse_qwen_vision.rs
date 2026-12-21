/// Sparse forward wrapper for the Qwen Vision Encoder.
///
/// Applies SLIDE-based sparsity to the transformer blocks:
/// - Packed-weight sparse attention via shared `sparse_attention::forward_sparse_attention`
/// - Packed-weight batched sparse MLP via `sparse_mlp::forward_sparse_mlp_batch`
///
/// Patch embedding, position embedding, and PatchMerger remain dense (batched BLAS).

use crate::layers::gelu_inplace;
use crate::model::qwen_vision::QwenVisionEncoder;
use crate::sparse::calibrate::mean_token;
use crate::sparse::predictor_store::VisionPredictorStore;
use crate::sparse::sparse_attention::forward_sparse_attention;
use crate::sparse::sparse_mlp::forward_sparse_mlp_batch;

/// Qwen Vision Encoder with SLIDE-based sparsity for MLPs and attention heads.
pub struct SparseQwenVisionEncoder {
    pub model: QwenVisionEncoder,
    pub predictors: VisionPredictorStore,
}

impl SparseQwenVisionEncoder {
    pub fn new(model: QwenVisionEncoder, predictors: VisionPredictorStore) -> Self {
        Self { model, predictors }
    }

    /// Forward pass with sparse transformer blocks.
    ///
    /// Input: `[in_channels, H, W]` (channel-first, H and W must be multiples of
    /// `patch_size * spatial_merge_size`).
    ///
    /// Returns: `[num_merged_tokens, out_hidden_size]` (flattened token embeddings).
    pub fn forward(&self, image: &[f32], h: usize, w: usize) -> Vec<f32> {
        let hidden = self.model.config.hidden_size;
        let tp = self.model.config.temporal_patch_size;

        // For single images, duplicate frame to fill temporal dimension
        // [C, H, W] -> [C*temporal, H, W]
        let temporal_input = if tp == 2 {
            let spatial = h * w;
            let c = self.model.config.in_channels;
            let mut dup = vec![0.0f32; c * tp * spatial];
            for ch in 0..c {
                for frame in 0..tp {
                    dup[(ch * tp + frame) * spatial..(ch * tp + frame + 1) * spatial]
                        .copy_from_slice(&image[ch * spatial..(ch + 1) * spatial]);
                }
            }
            dup
        } else {
            image.to_vec()
        };

        // Conv2d patch embedding
        let (grid_h, grid_w) = self.model.patch_embed.output_dims(h, w);
        let num_patches = grid_h * grid_w;
        let conv_channels = self.model.patch_embed.out_channels;
        let mut conv_out = vec![0.0f32; conv_channels * num_patches];
        self.model
            .patch_embed
            .forward(&temporal_input, h, w, &mut conv_out);

        // Transpose from [C, grid_h, grid_w] to [num_patches, hidden]
        let mut tokens = vec![0.0f32; num_patches * hidden];
        for c in 0..hidden {
            for p in 0..num_patches {
                tokens[p * hidden + c] = conv_out[c * num_patches + p];
            }
        }

        // Add position embeddings
        let pos_ids = compute_position_ids(
            grid_h,
            grid_w,
            self.model.config.num_position_embeddings,
        );
        for (p, &pos_id) in pos_ids.iter().enumerate() {
            let pos_offset = pos_id * hidden;
            for d in 0..hidden {
                tokens[p * hidden + d] += self.model.pos_embed[pos_offset + d];
            }
        }

        // Transformer blocks with sparsity (safely handles empty blocks)
        let seq_len = num_patches;

        for (block_idx, block) in self.model.blocks.iter().enumerate() {
            let mlp_hidden = block.mlp_fc1.out_features();

            // --- Pre-attention norm & Sparse/Dense Attention ---
            let mut normed1 = tokens.clone();
            for t in 0..seq_len {
                block
                    .norm1
                    .forward(&mut normed1[t * hidden..(t + 1) * hidden]);
            }

            let attn_mean = mean_token(&normed1, seq_len, hidden);
            let active_heads =
                self.predictors
                    .select_heads(block_idx, &attn_mean, block.attn.num_heads);

            let mut attn_out = if let Some(ref heads) = active_heads {
                forward_sparse_attention(&block.attn, &normed1, seq_len, heads)
            } else {
                block.attn.forward(&normed1, seq_len)
            };
            if let Some(ref ls1) = block.ls1 {
                for t in 0..seq_len {
                    ls1.forward(&mut attn_out[t * hidden..(t + 1) * hidden]);
                }
            }
            for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
                *x += a;
            }

            // --- Post-attention norm & Packed Sparse/Dense MLP ---
            let mut normed2 = tokens.clone();
            for t in 0..seq_len {
                block
                    .norm2
                    .forward(&mut normed2[t * hidden..(t + 1) * hidden]);
            }

            let mlp_mean = mean_token(&normed2, seq_len, hidden);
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
                let mut h_buf = block.mlp_fc1.forward_batch_alloc(&normed2, seq_len);
                gelu_inplace(&mut h_buf);
                block.mlp_fc2.forward_batch_alloc(&h_buf, seq_len)
            };
            if let Some(ref ls2) = block.ls2 {
                for t in 0..seq_len {
                    ls2.forward(&mut mlp_out[t * hidden..(t + 1) * hidden]);
                }
            }
            for (x, m) in tokens.iter_mut().zip(mlp_out.iter()) {
                *x += m;
            }
        }

        // PatchMerger (dense BLAS)
        self.model.merger.forward(&tokens, grid_h, grid_w, hidden)
    }
}

/// Compute position IDs for a grid of patches.
fn compute_position_ids(
    grid_h: usize,
    grid_w: usize,
    num_position_embeddings: usize,
) -> Vec<usize> {
    let base_size = (num_position_embeddings as f64).sqrt() as usize;
    let num_patches = grid_h * grid_w;
    let mut ids = Vec::with_capacity(num_patches);

    if grid_h <= base_size && grid_w <= base_size {
        let offset_y = (base_size - grid_h) / 2;
        let offset_x = (base_size - grid_w) / 2;
        for y in 0..grid_h {
            for x in 0..grid_w {
                let id = (offset_y + y) * base_size + (offset_x + x);
                ids.push(id.min(num_position_embeddings - 1));
            }
        }
    } else {
        for y in 0..grid_h {
            for x in 0..grid_w {
                let src_y = (y * base_size / grid_h).min(base_size - 1);
                let src_x = (x * base_size / grid_w).min(base_size - 1);
                ids.push(src_y * base_size + src_x);
            }
        }
    }

    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::QwenVisionConfig;
    use crate::sparse::test_utils::{init_qwen_vision_nonzero, make_test_image};

    fn tiny_config() -> QwenVisionConfig {
        QwenVisionConfig {
            hidden_size: 16,
            in_channels: 3,
            patch_size: 4,
            temporal_patch_size: 2,
            depth: 2,
            num_heads: 4,
            intermediate_size: 32,
            spatial_merge_size: 2,
            out_hidden_size: 32,
            num_position_embeddings: 64,
            layer_norm_eps: 1e-5,
        }
    }

    #[test]
    fn test_sparse_qwen_vision_nonzero_full_sparsity_matches_dense() {
        let config = tiny_config();

        let mut model_dense = QwenVisionEncoder::new(config.clone());
        init_qwen_vision_nonzero(&mut model_dense, 1212);

        let mut model_sparse = QwenVisionEncoder::new(config);
        init_qwen_vision_nonzero(&mut model_sparse, 1212);

        let input = make_test_image(3 * 16 * 16, 43);
        let dense_out = model_dense.forward(&input, 16, 16);
        assert!(dense_out.iter().any(|&v| v.abs() > 1e-3));

        let predictors =
            VisionPredictorStore::new(2, 16, 32, 4, 8, 1.0, 1.0, 42).with_calibrated(true);
        let sparse_model = SparseQwenVisionEncoder::new(model_sparse, predictors);
        let sparse_out = sparse_model.forward(&input, 16, 16);

        assert_eq!(dense_out.len(), sparse_out.len());
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - sparse_out[i]).abs() < 1e-4,
                "output[{i}]: dense={}, sparse={}",
                dense_out[i],
                sparse_out[i],
            );
        }
    }

    #[test]
    fn test_sparse_qwen_vision_calibrated_pruning_runs() {
        let config = tiny_config();
        let mut model = QwenVisionEncoder::new(config);
        init_qwen_vision_nonzero(&mut model, 1213);

        let predictors =
            VisionPredictorStore::new(2, 16, 32, 4, 8, 0.5, 0.5, 42).with_calibrated(true);
        let sparse_model = SparseQwenVisionEncoder::new(model, predictors);

        let input = make_test_image(3 * 16 * 16, 47);
        let output = sparse_model.forward(&input, 16, 16);

        assert_eq!(output.len(), 4 * 32);
        assert!(output.iter().all(|v| v.is_finite()));
    }
}
