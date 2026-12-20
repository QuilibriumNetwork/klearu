use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_accel::simd::{dense_dot_dense_simd, sparse_dot_dense_simd};

use crate::layers::SwiGluMlp;
use crate::model::eva02::EVA02Model;
use crate::model::vit::PoolType;
use crate::sparse::calibrate::mean_token;
use crate::sparse::predictor_store::VisionPredictorStore;
use crate::sparse::sparse_mlp::{
    pack_selected_rows, pack_transposed_columns, sanitize_active_indices,
};

/// EVA-02 model with SLIDE-based sparsity for SwiGLU MLPs and 2D RoPE attention.
///
/// Attention uses batched BLAS SGEMM with full 2D RoPE preservation, while MLP
/// sparsity uses packed-weight batched SGEMM on `gate_proj`, `up_proj`, and `down_proj`.
pub struct SparseEVA02Model {
    pub model: EVA02Model,
    pub predictors: VisionPredictorStore,
}

impl SparseEVA02Model {
    pub fn new(model: EVA02Model, predictors: VisionPredictorStore) -> Self {
        Self { model, predictors }
    }

    /// Forward pass with dense 2D-RoPE attention and packed-weight sparse SwiGLU MLP.
    pub fn forward(&self, image: &[f32]) -> Vec<f32> {
        let embed_dim = self.model.config.embed_dim;
        let image_size = self.model.config.image_size;

        let patch_tokens = self.model.patch_embed.forward(image, image_size, image_size);
        let num_patches = patch_tokens.len() / embed_dim;

        let has_cls = self.model.config.pool_type == PoolType::Cls;
        let (mut tokens, seq_len) = if has_cls {
            let seq_len = 1 + num_patches;
            let mut tokens = vec![0.0f32; seq_len * embed_dim];
            tokens[..embed_dim].copy_from_slice(&self.model.cls_token);
            tokens[embed_dim..].copy_from_slice(&patch_tokens);
            (tokens, seq_len)
        } else {
            (patch_tokens, num_patches)
        };

        // Add position embedding
        if !self.model.pos_embed.is_empty() {
            for (t, p) in tokens.iter_mut().zip(self.model.pos_embed.iter()) {
                *t += p;
            }
        }

        // Preserve 2D RoPE (matches EVA02Model::forward_features!)
        let grid_size = self.model.config.image_size / self.model.config.patch_size;
        let rope_arg = self
            .model
            .rope
            .as_ref()
            .map(|r| (r, grid_size, grid_size, has_cls));

        // Transformer blocks with 2D RoPE attention and sparse SwiGLU MLP
        for (block_idx, block) in self.model.blocks.iter().enumerate() {
            let mlp_hidden = block.mlp.gate_proj.out_features();

            // --- Dense attention with 2D RoPE + sub-norm ---
            // x = x + sub_norm(attn_rope(norm1(x)))
            let mut normed1 = tokens.clone();
            for t in 0..seq_len {
                block
                    .norm1
                    .forward(&mut normed1[t * embed_dim..(t + 1) * embed_dim]);
            }
            let mut attn_out = block.attn.forward_with_rope(&normed1, seq_len, rope_arg);
            for t in 0..seq_len {
                block
                    .sub_norm
                    .forward(&mut attn_out[t * embed_dim..(t + 1) * embed_dim]);
            }
            for (x, a) in tokens.iter_mut().zip(attn_out.iter()) {
                *x += a;
            }

            // --- Post-attention LayerNorm & Sparse/Dense SwiGLU MLP ---
            // x = x + sparse_swiglu(norm2(x))
            let mut normed2 = tokens.clone();
            for t in 0..seq_len {
                block
                    .norm2
                    .forward(&mut normed2[t * embed_dim..(t + 1) * embed_dim]);
            }

            // MLP predictor receives post-attention normalized mean token
            let mlp_mean = mean_token(&normed2, seq_len, embed_dim);
            let active_neurons =
                self.predictors
                    .select_neurons(block_idx, &mlp_mean, mlp_hidden);

            let mlp_out = if let Some(ref neurons) = active_neurons {
                forward_sparse_swiglu_batch(&block.mlp, &normed2, seq_len, neurons)
            } else {
                block.mlp.forward_batch_alloc(&normed2, seq_len)
            };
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
        let pooled = match self.model.config.pool_type {
            PoolType::Cls => tokens[..embed_dim].to_vec(),
            PoolType::Mean => mean_token(&tokens, seq_len, embed_dim),
        };

        // Classification head
        let mut logits = vec![0.0f32; self.model.head.out_features()];
        self.model.head.forward(&pooled, &mut logits);
        logits
    }
}

/// Block-level batched sparse SwiGLU MLP using packed-weight BLAS SGEMM:
///
/// 1. Deduplicates & sorts `active_neurons` ascending (`K = active.len()`).
/// 2. Packs `W_gate[active, :]`, `W_up[active, :]` (`[K, D]`), and `W_down_T[active, :]` (`[K, D]`) ONCE per block.
/// 3. Computes `gate = X @ W_gate_packed^T + b_gate_packed` and `up = X @ W_up_packed^T + b_up_packed` via `sgemm_nt`.
/// 4. Applies `SiLU(gate) * up` in-place.
/// 5. Computes `out = hidden @ W_down_packed_T + b_down` via `sgemm_nn`.
pub fn forward_sparse_swiglu_batch(
    mlp: &SwiGluMlp,
    input: &[f32],
    seq_len: usize,
    active_neurons: &[usize],
) -> Vec<f32> {
    let d_in = mlp.gate_proj.in_features();
    let h = mlp
        .gate_proj
        .out_features()
        .min(mlp.up_proj.out_features())
        .min(mlp.down_proj.in_features());
    let d_out = mlp.down_proj.out_features();
    debug_assert_eq!(input.len(), seq_len * d_in);

    if seq_len == 0 || d_out == 0 {
        return Vec::new();
    }

    let active = sanitize_active_indices(active_neurons, h);
    let k = active.len();
    if k == 0 {
        let mut output = vec![0.0f32; seq_len * d_out];
        for t in 0..seq_len {
            output[t * d_out..(t + 1) * d_out].copy_from_slice(&mlp.down_proj.bias);
        }
        return output;
    }

    let (w_gate, b_gate) = pack_selected_rows(&mlp.gate_proj, &active);
    let (w_up, b_up) = pack_selected_rows(&mlp.up_proj, &active);

    let mut gate = vec![0.0f32; seq_len * k];
    sgemm_nt(seq_len, k, d_in, 1.0, input, d_in, &w_gate, d_in, 0.0, &mut gate, k);

    let mut up = vec![0.0f32; seq_len * k];
    sgemm_nt(seq_len, k, d_in, 1.0, input, d_in, &w_up, d_in, 0.0, &mut up, k);

    // Add packed biases and compute SiLU(gate) * up in one pass
    for t in 0..seq_len {
        let g_row = &mut gate[t * k..(t + 1) * k];
        let u_row = &up[t * k..(t + 1) * k];
        for si in 0..k {
            let g = g_row[si] + b_gate[si];
            let u = u_row[si] + b_up[si];
            g_row[si] = (g / (1.0 + (-g).exp())) * u;
        }
    }

    let w_down_t = pack_transposed_columns(&mlp.down_proj, &active);
    let mut output = vec![0.0f32; seq_len * d_out];
    sgemm_nn(seq_len, d_out, k, 1.0, &gate, k, &w_down_t, d_out, 0.0, &mut output, d_out);

    for t in 0..seq_len {
        let row = &mut output[t * d_out..(t + 1) * d_out];
        for (o, &b) in row.iter_mut().zip(mlp.down_proj.bias.iter()) {
            *o += b;
        }
    }

    output
}

/// Single-token sparse SwiGLU MLP forward using SIMD kernels.
pub fn forward_sparse_swiglu(
    mlp: &SwiGluMlp,
    input: &[f32],
    active_neurons: &[usize],
) -> Vec<f32> {
    let h = mlp
        .gate_proj
        .out_features()
        .min(mlp.up_proj.out_features())
        .min(mlp.down_proj.in_features());
    let out_dim = mlp.down_proj.out_features();
    let active = sanitize_active_indices(active_neurons, h);
    let k = active.len();

    if k == 0 {
        return mlp.down_proj.bias.clone();
    }

    let mut gate = vec![0.0f32; k];
    let mut up = vec![0.0f32; k];
    mlp.gate_proj.forward_sparse(input, &active, &mut gate);
    mlp.up_proj.forward_sparse(input, &active, &mut up);

    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = (*g / (1.0 + (-*g).exp())) * u;
    }

    let mut output = vec![0.0f32; out_dim];
    if k == h {
        for out_d in 0..out_dim {
            let w_row = mlp.down_proj.weights.get_weights(out_d);
            output[out_d] =
                dense_dot_dense_simd(&w_row[..h], &gate) + mlp.down_proj.bias[out_d];
        }
    } else {
        let indices_u32: Vec<u32> = active.iter().map(|&idx| idx as u32).collect();
        for out_d in 0..out_dim {
            let w_row = mlp.down_proj.weights.get_weights(out_d);
            output[out_d] =
                sparse_dot_dense_simd(&indices_u32, &gate, w_row) + mlp.down_proj.bias[out_d];
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ViTConfig;
    use crate::sparse::test_utils::{fill_linear_nonzero, init_eva02_nonzero, make_test_image};

    fn tiny_eva02_config() -> ViTConfig {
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
            pool_type: PoolType::Cls,
        }
    }

    #[test]
    fn test_packed_sparse_swiglu_matches_dense_and_single() {
        let mut mlp = SwiGluMlp::new(16, 24);
        let mut state = 999u64;
        fill_linear_nonzero(&mut mlp.gate_proj, &mut state, 0.35);
        fill_linear_nonzero(&mut mlp.up_proj, &mut state, 0.35);
        fill_linear_nonzero(&mut mlp.down_proj, &mut state, 0.25);

        let seq_len = 7;
        let input: Vec<f32> = (0..seq_len * 16).map(|i| (i as f32 * 0.17).sin()).collect();

        // Full keep packed vs dense
        let dense_out = mlp.forward_batch_alloc(&input, seq_len);
        let all: Vec<usize> = (0..24).collect();
        let packed_full = forward_sparse_swiglu_batch(&mlp, &input, seq_len, &all);
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - packed_full[i]).abs() < 1e-4,
                "full idx {i}: dense={}, packed={}",
                dense_out[i],
                packed_full[i]
            );
        }

        // Partial keep (unsorted + dupes) vs single-token
        let subset = vec![15, 2, 11, 2, 0, 23, 7, 15];
        let packed_sub = forward_sparse_swiglu_batch(&mlp, &input, seq_len, &subset);
        for t in 0..seq_len {
            let single = forward_sparse_swiglu(&mlp, &input[t * 16..(t + 1) * 16], &subset);
            for d in 0..16 {
                assert!(
                    (packed_sub[t * 16 + d] - single[d]).abs() < 1e-4,
                    "sub t={t} d={d}"
                );
            }
        }
    }

    #[test]
    fn test_sparse_eva02_nonzero_with_rope_matches_dense() {
        let config = tiny_eva02_config();
        let mut dense_model = EVA02Model::new(config);
        init_eva02_nonzero(&mut dense_model, 505);
        assert!(dense_model.rope.is_some());

        let mut sparse_inner = EVA02Model::new(config);
        init_eva02_nonzero(&mut sparse_inner, 505);

        let input = make_test_image(3 * 32 * 32, 13);
        let dense_out = dense_model.forward(&input);
        assert!(dense_out.iter().any(|&v| v.abs() > 1e-3));

        // Verify RoPE actually matters on this non-zero model!
        let mut no_rope_model = EVA02Model::new(config);
        init_eva02_nonzero(&mut no_rope_model, 505);
        no_rope_model.rope = None;
        let no_rope_out = no_rope_model.forward(&input);
        let rope_effect = dense_out
            .iter()
            .zip(no_rope_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            rope_effect > 1e-3,
            "2D RoPE must materially affect EVA-02 output (delta={rope_effect})"
        );

        let mlp_hidden = sparse_inner.blocks[0].mlp.gate_proj.out_features();
        let predictors = VisionPredictorStore::new(2, 16, mlp_hidden, 4, 8, 1.0, 1.0, 42)
            .with_calibrated(true);
        let sparse_model = SparseEVA02Model::new(sparse_inner, predictors);
        let sparse_out = sparse_model.forward(&input);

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
    fn test_sparse_eva02_calibrated_pruning_runs() {
        let config = tiny_eva02_config();
        let mut model = EVA02Model::new(config);
        init_eva02_nonzero(&mut model, 606);
        let mlp_hidden = model.blocks[0].mlp.gate_proj.out_features();
        let predictors = VisionPredictorStore::new(2, 16, mlp_hidden, 4, 8, 0.5, 1.0, 42)
            .with_calibrated(true);
        let sparse_model = SparseEVA02Model::new(model, predictors);

        let input = make_test_image(3 * 32 * 32, 17);
        let logits = sparse_model.forward(&input);
        assert_eq!(logits.len(), 5);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
