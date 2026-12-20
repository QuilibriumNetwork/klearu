use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_dejavu::predictor::SparsityPredictor;

use crate::config::ConvNextConfig;
use crate::layers::{GRN, LinearBias, gelu_inplace};
use crate::model::convnext::{ConvNextBlock, ConvNextModel};
use crate::sparse::calibrate::mean_token;
use crate::sparse::predictor_store::VisionPredictorStore;
use crate::sparse::sparse_mlp::{
    pack_selected_rows, pack_transposed_columns, sanitize_active_indices,
};

/// ConvNeXt model (V1 & V2) with SLIDE-based sparsity for the MLP (`fc1 -> GELU -> [GRN] -> fc2`) path.
///
/// ConvNeXt has NO attention, only depthwise Conv2d + pointwise MLP per block, so sparsity applies
/// exclusively to MLP neurons within each `ConvNextBlock`. Block indices are flattened across
/// all four hierarchical stages.
pub struct SparseConvNextModel {
    pub model: ConvNextModel,
    pub predictors: VisionPredictorStore,
}

impl SparseConvNextModel {
    pub fn new(model: ConvNextModel, predictors: VisionPredictorStore) -> Self {
        Self { model, predictors }
    }

    /// Build a hierarchical [`VisionPredictorStore`] matching ConvNeXt's per-stage
    /// `dims[s]` and `4 * dims[s]` MLP dimensions (with empty `head_predictors` since
    /// ConvNeXt has 0 attention heads).
    pub fn build_predictors(
        config: &ConvNextConfig,
        predictor_hidden: usize,
        neuron_sparsity: f32,
        seed: u64,
    ) -> VisionPredictorStore {
        let total_blocks: usize = config.depths.iter().sum();
        let mut mlp_predictors = Vec::with_capacity(total_blocks);

        let mut flat_idx = 0u64;
        for s in 0..4 {
            let dim = config.dims[s];
            let mlp_hidden = 4 * dim;
            for _ in 0..config.depths[s] {
                mlp_predictors.push(SparsityPredictor::new(
                    dim,
                    predictor_hidden,
                    mlp_hidden,
                    seed + flat_idx,
                ));
                flat_idx += 1;
            }
        }

        VisionPredictorStore::from_predictors(
            mlp_predictors,
            Vec::new(),
            neuron_sparsity,
            1.0,
            false,
        )
    }

    /// Forward pass with sparse MLP within each ConvNeXt block.
    pub fn forward(&self, image: &[f32]) -> Vec<f32> {
        let features = self.forward_features(image);
        let mut logits = vec![0.0f32; self.model.config.num_classes];
        self.model.head.forward(&features, &mut logits);
        logits
    }

    /// Forward pass to extract pooled features, with sparse MLPs.
    pub fn forward_features(&self, image: &[f32]) -> Vec<f32> {
        let image_size = 224; // Matches ConvNextModel::forward_features

        let (stem_h, stem_w) = self.model.stem_conv.output_dims(image_size, image_size);
        let mut features = vec![0.0f32; self.model.config.dims[0] * stem_h * stem_w];
        self.model
            .stem_conv
            .forward(image, image_size, image_size, &mut features);

        // Stem norm (channel-wise)
        self.model.stem_norm.forward_2d(&mut features, stem_h, stem_w);

        let mut h = stem_h;
        let mut w = stem_w;
        let mut dim = self.model.config.dims[0];
        let mut block_idx = 0usize;

        for s in 0..4 {
            // Downsample between stages (except first)
            if let Some(ref ds) = self.model.downsamples[s] {
                let (new_features, new_h, new_w) = ds.forward(&features, dim, h, w);
                features = new_features;
                h = new_h;
                w = new_w;
                dim = self.model.config.dims[s];
            }

            // Stage blocks with sparse MLP
            for block in &self.model.stages[s] {
                self.forward_block_sparse(block, &mut features, dim, h, w, block_idx);
                block_idx += 1;
            }
        }

        // Global average pool: [C, H, W] → [C]
        let spatial = h * w;
        let mut pooled = vec![0.0f32; dim];
        for c in 0..dim {
            let mut sum = 0.0f32;
            for p in 0..spatial {
                sum += features[c * spatial + p];
            }
            pooled[c] = sum / spatial as f32;
        }

        self.model.final_norm.forward(&mut pooled);
        pooled
    }

    /// Unified ConvNeXt V1 & V2 sparse/dense block forward (NO double computation).
    ///
    /// For ConvNeXt V2 (`block.grn.is_some()`), evaluates `fc1 + GELU` across ALL
    /// `spatial` positions first, applies **spatial** GRN across `H * W` (`forward_batch`
    /// or `forward_batch_sparse` without leaking `grn.beta` into pruned channels), and
    /// finally runs batched `fc2` via packed SGEMM.
    fn forward_block_sparse(
        &self,
        block: &ConvNextBlock,
        input: &mut [f32],
        dim: usize,
        h: usize,
        w: usize,
        block_idx: usize,
    ) {
        let spatial = h * w;
        let mlp_hidden = block.fc1.out_features();

        // Depthwise conv (dense)
        let mut conv_out = vec![0.0f32; dim * spatial];
        block.dwconv.forward(input, h, w, &mut conv_out);

        // Transpose [C, H*W] -> [spatial, dim] and apply LayerNorm per spatial position
        let mut tokens = vec![0.0f32; spatial * dim];
        for c in 0..dim {
            let src = &conv_out[c * spatial..(c + 1) * spatial];
            for p in 0..spatial {
                tokens[p * dim + c] = src[p];
            }
        }
        for p in 0..spatial {
            block.norm.forward(&mut tokens[p * dim..(p + 1) * dim]);
        }

        // Predictor input: spatial mean of normalized pre-MLP tokens
        let mean_tok = mean_token(&tokens, spatial, dim);
        let active_neurons = self
            .predictors
            .select_neurons(block_idx, &mean_tok, mlp_hidden);

        let mut mlp_out = if let Some(ref neurons) = active_neurons {
            forward_sparse_convnext_mlp_batch(
                &block.fc1,
                &block.fc2,
                block.grn.as_ref(),
                &tokens,
                spatial,
                neurons,
            )
        } else {
            let mut hidden = block.fc1.forward_batch_alloc(&tokens, spatial);
            gelu_inplace(&mut hidden);
            if let Some(ref grn) = block.grn {
                grn.forward_batch(&mut hidden, spatial);
            }
            block.fc2.forward_batch_alloc(&hidden, spatial)
        };

        // Optional LayerScale (ConvNeXt V1)
        if let Some(ref ls) = block.layer_scale {
            for p in 0..spatial {
                ls.forward(&mut mlp_out[p * dim..(p + 1) * dim]);
            }
        }

        // Residual scatter-add [spatial, dim] -> [C, H*W]
        for c in 0..dim {
            let dst = &mut input[c * spatial..(c + 1) * spatial];
            for p in 0..spatial {
                dst[p] += mlp_out[p * dim + c];
            }
        }
    }
}

/// Packed-weight batched sparse ConvNeXt MLP supporting optional spatial GRN (V2).
pub fn forward_sparse_convnext_mlp_batch(
    fc1: &LinearBias,
    fc2: &LinearBias,
    grn: Option<&GRN>,
    input: &[f32],
    spatial: usize,
    active_neurons: &[usize],
) -> Vec<f32> {
    let d_in = fc1.in_features();
    let h = fc1.out_features().min(fc2.in_features());
    let d_out = fc2.out_features();
    debug_assert_eq!(input.len(), spatial * d_in);

    if spatial == 0 || d_out == 0 {
        return Vec::new();
    }

    let active = sanitize_active_indices(active_neurons, h);
    let k = active.len();
    if k == 0 {
        let mut output = vec![0.0f32; spatial * d_out];
        for p in 0..spatial {
            output[p * d_out..(p + 1) * d_out].copy_from_slice(&fc2.bias);
        }
        return output;
    }

    // 1. Packed fc1 across ALL spatial pixels
    let (w1_packed, b1_packed) = pack_selected_rows(fc1, &active);
    let mut hidden = vec![0.0f32; spatial * k];
    sgemm_nt(
        spatial,
        k,
        d_in,
        1.0,
        input,
        d_in,
        &w1_packed,
        d_in,
        0.0,
        &mut hidden,
        k,
    );
    for p in 0..spatial {
        let row = &mut hidden[p * k..(p + 1) * k];
        for (o, &b) in row.iter_mut().zip(b1_packed.iter()) {
            *o += b;
        }
    }

    // 2. GELU activation
    gelu_inplace(&mut hidden);

    // 3. Optional ConvNeXt V2 spatial GRN over active subset (no beta leak into pruned channels!)
    if let Some(grn) = grn {
        grn.forward_batch_sparse(&mut hidden, spatial, &active);
    }

    // 4. Packed fc2 across ALL spatial pixels
    let w2_packed_t = pack_transposed_columns(fc2, &active);
    let mut output = vec![0.0f32; spatial * d_out];
    sgemm_nn(
        spatial,
        d_out,
        k,
        1.0,
        &hidden,
        k,
        &w2_packed_t,
        d_out,
        0.0,
        &mut output,
        d_out,
    );
    for p in 0..spatial {
        let row = &mut output[p * d_out..(p + 1) * d_out];
        for (o, &b) in row.iter_mut().zip(fc2.bias.iter()) {
            *o += b;
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ConvNextConfig;
    use crate::model::convnext::ConvNextModel;
    use crate::sparse::test_utils::{init_convnext_nonzero, make_test_image};

    fn tiny_test_config(is_v2: bool) -> ConvNextConfig {
        ConvNextConfig {
            in_channels: 3,
            dims: [4, 8, 12, 16],
            depths: [1, 1, 1, 1],
            num_classes: 5,
            layer_scale_init: 0.5,
            layer_norm_eps: 1e-6,
            is_v2,
        }
    }

    #[test]
    fn test_sparse_convnext_v1_and_v2_nonzero_match_dense() {
        for is_v2 in [false, true] {
            let config = tiny_test_config(is_v2);
            let mut dense_model = ConvNextModel::new(config.clone());
            init_convnext_nonzero(&mut dense_model, 707);

            let mut sparse_inner = ConvNextModel::new(config.clone());
            init_convnext_nonzero(&mut sparse_inner, 707);

            let input = make_test_image(3 * 224 * 224, 19);
            let dense_out = dense_model.forward(&input);
            assert!(
                dense_out.iter().any(|&v| v.abs() > 1e-3),
                "is_v2={is_v2}: dense output must be non-zero"
            );

            // Hierarchical predictors matching per-stage dims[s] and 4 * dims[s]
            let predictors = SparseConvNextModel::build_predictors(&config, 8, 1.0, 42)
                .with_calibrated(true);
            let sparse_model = SparseConvNextModel::new(sparse_inner, predictors);
            let sparse_out = sparse_model.forward(&input);

            assert_eq!(dense_out.len(), sparse_out.len());
            for i in 0..dense_out.len() {
                assert!(
                    (dense_out[i] - sparse_out[i]).abs() < 1e-4,
                    "is_v2={is_v2} logit[{i}]: dense={}, sparse={}",
                    dense_out[i],
                    sparse_out[i]
                );
            }
        }
    }

    #[test]
    fn test_sparse_convnext_v2_packed_full_and_pruned() {
        let config = tiny_test_config(true);
        let mut model = ConvNextModel::new(config.clone());
        init_convnext_nonzero(&mut model, 808);

        // Verify packed ConvNeXt V2 MLP with ALL neurons matches dense block MLP to < 1e-4
        let block = &model.stages[1][0]; // dim=8, hidden=32, non-zero GRN!
        let spatial = 16;
        let tokens: Vec<f32> = (0..spatial * 8)
            .map(|i| (i as f32 * 0.19).sin() * 0.9)
            .collect();

        let mut dense_h = block.fc1.forward_batch_alloc(&tokens, spatial);
        gelu_inplace(&mut dense_h);
        block.grn.as_ref().unwrap().forward_batch(&mut dense_h, spatial);
        let dense_out = block.fc2.forward_batch_alloc(&dense_h, spatial);

        let all: Vec<usize> = (0..32).collect();
        let packed_out = forward_sparse_convnext_mlp_batch(
            &block.fc1,
            &block.fc2,
            block.grn.as_ref(),
            &tokens,
            spatial,
            &all,
        );
        for i in 0..dense_out.len() {
            assert!(
                (dense_out[i] - packed_out[i]).abs() < 1e-4,
                "V2 packed full idx {i}: dense={}, packed={}",
                dense_out[i],
                packed_out[i]
            );
        }

        // Verify pruned channels NEVER leak grn.beta into sparse ConvNeXt V2 output!
        let active_half: Vec<usize> = (0..16).collect();
        let out_before = forward_sparse_convnext_mlp_batch(
            &block.fc1,
            &block.fc2,
            block.grn.as_ref(),
            &tokens,
            spatial,
            &active_half,
        );
        let mut modified_grn = GRN::new(32);
        modified_grn.gamma = block.grn.as_ref().unwrap().gamma.clone();
        modified_grn.beta = block.grn.as_ref().unwrap().beta.clone();
        for c in 16..32 {
            modified_grn.beta[c] = 1000.0;
        }
        let out_after = forward_sparse_convnext_mlp_batch(
            &block.fc1,
            &block.fc2,
            Some(&modified_grn),
            &tokens,
            spatial,
            &active_half,
        );
        assert_eq!(out_before, out_after, "pruned channel grn.beta must not leak into fc2");

        // Verify full end-to-end hierarchical 50% pruning runs cleanly without OOB panic!
        let predictors =
            SparseConvNextModel::build_predictors(&config, 8, 0.5, 42).with_calibrated(true);
        assert_eq!(predictors.mlp_predictors.len(), 4);
        assert!(predictors.head_predictors.is_empty());
        assert_eq!(predictors.mlp_predictors[0].input_dim(), 4);
        assert_eq!(predictors.mlp_predictors[0].output_dim(), 16);
        assert_eq!(predictors.mlp_predictors[3].input_dim(), 16);
        assert_eq!(predictors.mlp_predictors[3].output_dim(), 64);

        let sparse_model = SparseConvNextModel::new(model, predictors);
        let input = make_test_image(3 * 224 * 224, 23);
        let logits = sparse_model.forward(&input);
        assert_eq!(logits.len(), 5);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
