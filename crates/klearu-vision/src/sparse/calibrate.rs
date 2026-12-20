use klearu_dejavu::predictor::PredictorAdamW;

use super::predictor_store::VisionPredictorStore;

/// Per-block activation records for calibrating a [`VisionPredictorStore`].
///
/// Predictor input alignment:
/// - **Head predictor** receives the mean of `input` (pre-attention normalized tokens `norm1(x)`).
/// - **MLP predictor** receives the mean of `mlp_input` (post-attention normalized tokens `norm2(x_post_attn)`),
///   falling back to `input` when `mlp_input` is empty (e.g. attention-free blocks like ConvNeXt).
///
/// Neuron importance scoring:
/// - Uses **post-activation** magnitudes (`|gelu(fc1(x))|` or `|silu(gate(x)) * up(x)|`)
///   weighted by the down-projection column L2 norm `||W_down[:, n]||_2`!
pub struct BlockActivations {
    /// Pre-attention normalized input tokens (`norm1(x)`): `[seq_len, dim]`.
    pub input: Vec<f32>,
    /// Post-attention normalized input tokens (`norm2(x_post_attn)`): `[seq_len, dim]`.
    /// When empty, falls back to `input`.
    pub mlp_input: Vec<f32>,
    /// Post-activation MLP hidden activations (`gelu(fc1(x))` or `silu(gate(x)) * up(x)`):
    /// `[seq_len, mlp_hidden]`.
    pub mlp_post_activation: Vec<f32>,
    /// L2 norm of each column of `fc2` / `down_proj` (`||W_down[:, n]||_2`): `[mlp_hidden]`.
    /// When empty, defaults to `1.0` per neuron.
    pub mlp_down_col_norms: Vec<f32>,
    /// Attention output per head before output projection: `[num_heads, seq_len, head_dim]`.
    /// Empty when `num_heads == 0` (e.g. ConvNeXt).
    pub attn_head_outputs: Vec<f32>,
    /// Optional Frobenius norm of each head's column slice in `proj`: `[num_heads]`.
    /// When empty, defaults to `1.0` per head.
    pub attn_head_proj_norms: Vec<f32>,
    /// Block hidden dimension.
    pub dim: usize,
    /// MLP hidden (intermediate) dimension.
    pub mlp_hidden: usize,
    /// Number of attention heads (`0` for attention-free models like ConvNeXt).
    pub num_heads: usize,
    /// Sequence length (number of tokens / spatial positions).
    pub seq_len: usize,
}

/// Compute post-activation GELU neuron importance weighted by `||W_fc2[:, n]||_2`:
///
/// `score[n] = mean_t(|post_gelu[t, n]|) * down_col_norms[n]`.
pub fn compute_post_activation_neuron_importance(
    post_act: &[f32],
    seq_len: usize,
    mlp_hidden: usize,
    down_col_norms: &[f32],
) -> Vec<f32> {
    if seq_len == 0 || mlp_hidden == 0 {
        return vec![0.0f32; mlp_hidden];
    }
    debug_assert_eq!(post_act.len(), seq_len * mlp_hidden);

    let mut scores = vec![0.0f32; mlp_hidden];
    for t in 0..seq_len {
        let row = &post_act[t * mlp_hidden..(t + 1) * mlp_hidden];
        for n in 0..mlp_hidden {
            scores[n] += row[n].abs();
        }
    }
    let inv_seq = 1.0 / seq_len as f32;
    for (n, s) in scores.iter_mut().enumerate() {
        let col_norm = down_col_norms.get(n).copied().unwrap_or(1.0);
        *s = (*s * inv_seq) * col_norm;
    }
    scores
}

/// Compute SwiGLU post-activation neuron importance weighted by `||W_down[:, n]||_2`:
///
/// `score[n] = mean_t(|silu(gate[t, n]) * up[t, n]|) * down_col_norms[n]`.
pub fn compute_swiglu_neuron_importance(
    gate: &[f32],
    up: &[f32],
    seq_len: usize,
    mlp_hidden: usize,
    down_col_norms: &[f32],
) -> Vec<f32> {
    if seq_len == 0 || mlp_hidden == 0 {
        return vec![0.0f32; mlp_hidden];
    }
    debug_assert_eq!(gate.len(), seq_len * mlp_hidden);
    debug_assert_eq!(up.len(), seq_len * mlp_hidden);

    let mut scores = vec![0.0f32; mlp_hidden];
    for t in 0..seq_len {
        let base = t * mlp_hidden;
        for n in 0..mlp_hidden {
            let g = gate[base + n];
            let silu_g = g / (1.0 + (-g).exp());
            scores[n] += (silu_g * up[base + n]).abs();
        }
    }
    let inv_seq = 1.0 / seq_len as f32;
    for (n, s) in scores.iter_mut().enumerate() {
        let col_norm = down_col_norms.get(n).copied().unwrap_or(1.0);
        *s = (*s * inv_seq) * col_norm;
    }
    scores
}

/// Convert continuous importance scores into a binary top-`k` mask (`1.0` for top-`k`, `0.0` else).
pub fn make_top_k_binary_mask(scores: &[f32], k: usize) -> Vec<f32> {
    let n = scores.len();
    let mut mask = vec![0.0f32; n];
    if n == 0 || k == 0 {
        return mask;
    }
    if k >= n {
        mask.fill(1.0);
        return mask;
    }
    let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    let cmp = |a: &(usize, f32), b: &(usize, f32)| match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    };
    indexed.select_nth_unstable_by(k, cmp);
    for &(idx, _) in &indexed[..k] {
        mask[idx] = 1.0;
    }
    mask
}

/// Return ascending top-`k` indices for evaluation (e.g. `SparsityPredictor::eval_recall_at_k`).
pub fn top_k_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let n = scores.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }
    if k >= n {
        return (0..n).collect();
    }
    let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    let cmp = |a: &(usize, f32), b: &(usize, f32)| match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    };
    indexed.select_nth_unstable_by(k, cmp);
    let mut out: Vec<usize> = indexed[..k].iter().map(|&(i, _)| i).collect();
    out.sort_unstable();
    out
}

/// Compute mean token vector across `seq_len` tokens of width `dim`.
pub(crate) fn mean_token(tokens: &[f32], seq_len: usize, dim: usize) -> Vec<f32> {
    let mut mean = vec![0.0f32; dim];
    if seq_len == 0 || dim == 0 {
        return mean;
    }
    debug_assert_eq!(tokens.len(), seq_len * dim);
    for t in 0..seq_len {
        let row = &tokens[t * dim..(t + 1) * dim];
        for (m, &v) in mean.iter_mut().zip(row.iter()) {
            *m += v;
        }
    }
    let inv = 1.0 / seq_len as f32;
    for m in &mut mean {
        *m *= inv;
    }
    mean
}

/// Calibrate a [`VisionPredictorStore`] from recorded per-image block activations.
///
/// For each block:
/// - **MLP predictor**: trained with mini-batch AdamW (`train_batch_adamw`) and
///   positive-class weighted BCE on binary top-`k` post-activation neuron importance masks
///   (`|post_act| * ||W_down[:, n]||_2`), taking the **post-attention** normalized mean token.
/// - **Head predictor** (skipped cleanly when `num_heads == 0`, e.g. ConvNeXt): trained
///   with mini-batch AdamW on binary top-`k` head output norm masks weighted by projection
///   Frobenius norm, taking the **pre-attention** normalized mean token.
///
/// Marks `store.calibrated = true` upon completion.
pub fn calibrate_predictors(
    store: &mut VisionPredictorStore,
    all_activations: &[Vec<BlockActivations>],
    lr: f32,
    epochs: usize,
) {
    if all_activations.is_empty() || epochs == 0 {
        return;
    }
    let num_blocks = store.num_blocks();
    for acts in all_activations {
        assert_eq!(
            acts.len(),
            num_blocks,
            "calibration activation block count ({}) != store.num_blocks() ({num_blocks})",
            acts.len()
        );
    }

    let neuron_ratio = if store.neuron_sparsity.is_nan() {
        1.0
    } else {
        store.neuron_sparsity.clamp(0.0, 1.0)
    };
    let head_ratio = if store.head_sparsity.is_nan() {
        1.0
    } else {
        store.head_sparsity.clamp(0.0, 1.0)
    };

    const MINI_BATCH: usize = 32;

    for block_idx in 0..num_blocks {
        let num_samples = all_activations.len();
        let mlp_hidden = all_activations[0][block_idx].mlp_hidden;
        let num_heads = all_activations[0][block_idx].num_heads;

        // ── 1. Train MLP predictor with binary top-k targets + AdamW ──
        if mlp_hidden > 0 {
            let k_mlp = ((mlp_hidden as f32 * neuron_ratio).ceil() as usize)
                .max(1)
                .min(mlp_hidden);
            let pos_weight = if k_mlp < mlp_hidden {
                ((mlp_hidden - k_mlp) as f32 / k_mlp as f32).clamp(1.0, 20.0)
            } else {
                1.0
            };

            let mut mlp_inputs: Vec<Vec<f32>> = Vec::with_capacity(num_samples);
            let mut mlp_targets: Vec<Vec<f32>> = Vec::with_capacity(num_samples);

            for acts in all_activations {
                let act = &acts[block_idx];
                let src = if !act.mlp_input.is_empty() {
                    &act.mlp_input
                } else {
                    &act.input
                };
                mlp_inputs.push(mean_token(src, act.seq_len, act.dim));

                let scores = compute_post_activation_neuron_importance(
                    &act.mlp_post_activation,
                    act.seq_len,
                    act.mlp_hidden,
                    &act.mlp_down_col_norms,
                );
                mlp_targets.push(make_top_k_binary_mask(&scores, k_mlp));
            }

            let mut opt = PredictorAdamW::new(&store.mlp_predictors[block_idx]);
            for _ in 0..epochs {
                for chunk_start in (0..num_samples).step_by(MINI_BATCH) {
                    let chunk_end = (chunk_start + MINI_BATCH).min(num_samples);
                    let x_refs: Vec<&[f32]> = mlp_inputs[chunk_start..chunk_end]
                        .iter()
                        .map(|v| v.as_slice())
                        .collect();
                    let y_refs: Vec<&[f32]> = mlp_targets[chunk_start..chunk_end]
                        .iter()
                        .map(|v| v.as_slice())
                        .collect();
                    store.mlp_predictors[block_idx].train_batch_adamw(
                        &x_refs,
                        &y_refs,
                        lr,
                        pos_weight,
                        &mut opt,
                    );
                }
            }
        }

        // ── 2. Train Head predictor (guarded for num_heads == 0, e.g. ConvNeXt) ──
        if num_heads > 0
            && block_idx < store.head_predictors.len()
            && store.head_predictors[block_idx].output_dim() == num_heads
        {
            let k_head = ((num_heads as f32 * head_ratio).ceil() as usize)
                .max(1)
                .min(num_heads);
            let pos_weight = if k_head < num_heads {
                ((num_heads - k_head) as f32 / k_head as f32).clamp(1.0, 20.0)
            } else {
                1.0
            };

            let mut head_inputs: Vec<Vec<f32>> = Vec::with_capacity(num_samples);
            let mut head_targets: Vec<Vec<f32>> = Vec::with_capacity(num_samples);

            for acts in all_activations {
                let act = &acts[block_idx];
                head_inputs.push(mean_token(&act.input, act.seq_len, act.dim));

                let head_dim = act.dim / num_heads;
                let mut head_scores = vec![0.0f32; num_heads];
                for h in 0..num_heads {
                    let mut norm_sq = 0.0f32;
                    let base = h * act.seq_len * head_dim;
                    for &val in &act.attn_head_outputs[base..base + act.seq_len * head_dim] {
                        norm_sq += val * val;
                    }
                    let proj_norm = act.attn_head_proj_norms.get(h).copied().unwrap_or(1.0);
                    head_scores[h] = norm_sq.sqrt() * proj_norm;
                }
                head_targets.push(make_top_k_binary_mask(&head_scores, k_head));
            }

            let mut opt = PredictorAdamW::new(&store.head_predictors[block_idx]);
            for _ in 0..epochs {
                for chunk_start in (0..num_samples).step_by(MINI_BATCH) {
                    let chunk_end = (chunk_start + MINI_BATCH).min(num_samples);
                    let x_refs: Vec<&[f32]> = head_inputs[chunk_start..chunk_end]
                        .iter()
                        .map(|v| v.as_slice())
                        .collect();
                    let y_refs: Vec<&[f32]> = head_targets[chunk_start..chunk_end]
                        .iter()
                        .map(|v| v.as_slice())
                        .collect();
                    store.head_predictors[block_idx].train_batch_adamw(
                        &x_refs,
                        &y_refs,
                        lr,
                        pos_weight,
                        &mut opt,
                    );
                }
            }
        }
    }

    store.calibrated = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ViTConfig;
    use crate::model::vit::{PoolType, ViTModel};
    use crate::sparse::test_utils::init_vit_nonzero;

    #[test]
    fn test_calibrate_convnext_zero_heads_guard() {
        let mut store = VisionPredictorStore::new(2, 8, 16, 0, 8, 0.5, 1.0, 42);
        let block_acts: Vec<BlockActivations> = (0..2)
            .map(|_| BlockActivations {
                input: vec![0.1f32; 4 * 8],
                mlp_input: Vec::new(),
                mlp_post_activation: (0..4 * 16).map(|i| (i as f32 * 0.2).sin()).collect(),
                mlp_down_col_norms: vec![1.0f32; 16],
                attn_head_outputs: Vec::new(),
                attn_head_proj_norms: Vec::new(),
                dim: 8,
                mlp_hidden: 16,
                num_heads: 0,
                seq_len: 4,
            })
            .collect();

        // Must NOT divide by zero or panic when num_heads == 0!
        calibrate_predictors(&mut store, &[block_acts], 1e-2, 5);
        assert!(store.calibrated);
    }

    #[test]
    fn test_post_activation_and_swiglu_importance_weighting() {
        // Large negative pre-GELU would have huge |x|, whereas post-GELU is ~0!
        // Here we verify down_col_norms scales post-activation scores directly.
        let post_act = vec![
            0.01, 2.0, 1.0, // token 0
            0.01, 2.0, 1.0, // token 1
        ];
        let down_norms = vec![100.0, 0.25, 3.0];
        let scores = compute_post_activation_neuron_importance(&post_act, 2, 3, &down_norms);
        // n=0: 0.01 * 100 = 1.0; n=1: 2.0 * 0.25 = 0.5; n=2: 1.0 * 3.0 = 3.0
        assert!((scores[0] - 1.0).abs() < 1e-5);
        assert!((scores[1] - 0.5).abs() < 1e-5);
        assert!((scores[2] - 3.0).abs() < 1e-5);

        // SwiGLU: large negative gate -> silu(gate) ~ 0 regardless of large up
        let gate = vec![-10.0, 3.0];
        let up = vec![100.0, 2.0];
        let swiglu_scores = compute_swiglu_neuron_importance(&gate, &up, 1, 2, &[1.0, 1.0]);
        assert!(swiglu_scores[1] > swiglu_scores[0] * 10.0);
    }

    #[test]
    fn test_vit_record_activations_and_adamw_calibration_high_recall() {
        let config = ViTConfig {
            image_size: 16,
            in_channels: 3,
            patch_size: 8,
            embed_dim: 16,
            num_heads: 4,
            num_layers: 2,
            mlp_ratio: 2.0,
            num_classes: 5,
            layer_norm_eps: 1e-5,
            pool_type: PoolType::Cls,
        };
        let mut model = ViTModel::new(config);
        init_vit_nonzero(&mut model, 777);

        // Generate 8 distinct synthetic calibration images
        let mut all_acts = Vec::new();
        for img_idx in 0..8usize {
            let image: Vec<f32> = (0..3 * 16 * 16)
                .map(|i| ((i as f32 * 0.07) + (img_idx as f32 * 0.9)).sin())
                .collect();
            all_acts.push(model.record_block_activations(&image));
        }

        let mlp_hidden = model.blocks[0].mlp_fc1.out_features();
        let mut store = VisionPredictorStore::new(2, 16, mlp_hidden, 4, 16, 0.5, 0.5, 42);
        assert!(!store.calibrated);

        // Measure pre-calibration recall@k on block 0 MLP
        let k_mlp = mlp_hidden / 2;
        let mlp_inputs: Vec<Vec<f32>> = all_acts
            .iter()
            .map(|a| mean_token(&a[0].mlp_input, a[0].seq_len, a[0].dim))
            .collect();
        let true_top_k: Vec<Vec<usize>> = all_acts
            .iter()
            .map(|a| {
                let s = compute_post_activation_neuron_importance(
                    &a[0].mlp_post_activation,
                    a[0].seq_len,
                    a[0].mlp_hidden,
                    &a[0].mlp_down_col_norms,
                );
                top_k_indices(&s, k_mlp)
            })
            .collect();
        let x_refs: Vec<&[f32]> = mlp_inputs.iter().map(|v| v.as_slice()).collect();

        let recall_before = store.mlp_predictors[0].eval_recall_at_k(&x_refs, &true_top_k, k_mlp);

        calibrate_predictors(&mut store, &all_acts, 1e-2, 60);
        assert!(store.calibrated);

        let recall_after = store.mlp_predictors[0].eval_recall_at_k(&x_refs, &true_top_k, k_mlp);
        assert!(
            recall_after >= 0.85 && recall_after > recall_before,
            "AdamW calibration should achieve high recall@k: before={recall_before}, after={recall_after}"
        );
    }
}
