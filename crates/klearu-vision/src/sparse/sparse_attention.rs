use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_accel::simd::axpy_simd;

use crate::layers::RoPE2d;
use crate::model::vit::ViTSelfAttention;
use crate::sparse::sparse_mlp::sanitize_active_indices;

/// Head-level sparsity selection for attention.
///
/// Given predicted head importance scores, select the top-k heads and return
/// their indices in ascending order.
pub fn select_active_heads(
    importance_scores: &[f32],
    num_heads: usize,
    sparsity: f32,
) -> Vec<usize> {
    if num_heads == 0 || importance_scores.is_empty() {
        return Vec::new();
    }
    let ratio = if sparsity.is_nan() {
        1.0
    } else {
        sparsity.clamp(0.0, 1.0)
    };
    let k = ((num_heads as f32 * ratio).ceil() as usize)
        .max(1)
        .min(num_heads)
        .min(importance_scores.len());

    let mut indexed: Vec<(usize, f32)> = importance_scores
        .iter()
        .copied()
        .take(num_heads)
        .enumerate()
        .collect();
    indexed.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    });

    let mut selected: Vec<usize> = indexed.iter().take(k).map(|(i, _)| *i).collect();
    selected.sort_unstable();
    selected
}

/// Shared batched sparse self-attention for `ViTSelfAttention` (used by ViT, Hiera,
/// QwenVision, and EVA-02).
///
/// Actually sparsifies **both** QKV and `proj` projections by packing only the
/// `k * head_dim` rows of Q/K/V and `k * head_dim` columns of `proj` once per block,
/// running batched BLAS `sgemm_nt` / `sgemm_nn`, and using cache-friendly `axpy_simd`
/// for Weighted V accumulation.
pub fn forward_sparse_attention(
    attn: &ViTSelfAttention,
    input: &[f32],
    seq_len: usize,
    active_heads: &[usize],
) -> Vec<f32> {
    forward_attention_with_options(attn, input, seq_len, Some(active_heads), None, None, false).0
}

/// Shared batched sparse self-attention with optional 2D RoPE `(rope, grid_h, grid_w, has_cls)`.
pub fn forward_sparse_attention_with_rope(
    attn: &ViTSelfAttention,
    input: &[f32],
    seq_len: usize,
    active_heads: &[usize],
    rope_2d: Option<(&RoPE2d, usize, usize, bool)>,
) -> Vec<f32> {
    forward_attention_with_options(attn, input, seq_len, Some(active_heads), rope_2d, None, false).0
}

/// Unified batched self-attention supporting:
/// - Dense (`active_heads == None`) OR genuinely sparse packed QKV + packed `proj` (`active_heads == Some(...)`),
/// - Optional 2D RoPE `(rope, grid_h, grid_w, has_cls)`,
/// - Optional ToMe proportional attention (`+ ln(token_sizes[j])` logit bias),
/// - Optional mean-over-heads Key extraction (`[seq_len, head_dim]`) for Bolya et al. ToMe matching.
///
/// Returns `(proj_output [seq_len, dim], Option<mean_keys [seq_len, head_dim]>)`.
pub fn forward_attention_with_options(
    attn: &ViTSelfAttention,
    input: &[f32],
    seq_len: usize,
    active_heads: Option<&[usize]>,
    rope_2d: Option<(&RoPE2d, usize, usize, bool)>,
    token_sizes: Option<&[f32]>,
    return_mean_keys: bool,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let dim = attn.num_heads * attn.head_dim;
    debug_assert_eq!(input.len(), seq_len * dim);

    if seq_len == 0 || dim == 0 {
        return (
            Vec::new(),
            if return_mean_keys { Some(Vec::new()) } else { None },
        );
    }

    let log_sizes: Option<Vec<f32>> = token_sizes.map(|sizes| {
        debug_assert_eq!(sizes.len(), seq_len);
        sizes.iter().map(|&s| s.max(1e-6).ln()).collect()
    });

    match active_heads {
        None => forward_dense_with_options(
            attn,
            input,
            seq_len,
            rope_2d,
            log_sizes.as_deref(),
            return_mean_keys,
        ),
        Some(raw_heads) => forward_packed_sparse_with_options(
            attn,
            input,
            seq_len,
            raw_heads,
            rope_2d,
            log_sizes.as_deref(),
            return_mean_keys,
        ),
    }
}

fn forward_dense_with_options(
    attn: &ViTSelfAttention,
    input: &[f32],
    seq_len: usize,
    rope_2d: Option<(&RoPE2d, usize, usize, bool)>,
    log_sizes: Option<&[f32]>,
    return_mean_keys: bool,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let dim = attn.num_heads * attn.head_dim;
    let hd = attn.head_dim;
    let qkv_stride = 3 * dim;

    let mut qkv = attn.qkv.forward_batch_alloc(input, seq_len);

    if let Some((rope, grid_h, grid_w, has_cls)) = rope_2d {
        apply_rope_to_qkv(&mut qkv, seq_len, attn.num_heads, hd, dim, rope, grid_h, grid_w, has_cls);
    }

    let mean_keys = if return_mean_keys {
        Some(compute_mean_keys(&qkv, seq_len, attn.num_heads, hd, dim))
    } else {
        None
    };

    let scale = (hd as f32).powf(-0.5);
    let mut attn_output = vec![0.0f32; seq_len * dim];
    let mut scores = vec![0.0f32; seq_len * seq_len];

    for h in 0..attn.num_heads {
        let head_offset = h * hd;
        sgemm_nt(
            seq_len,
            seq_len,
            hd,
            scale,
            &qkv[head_offset..],
            qkv_stride,
            &qkv[dim + head_offset..],
            qkv_stride,
            0.0,
            &mut scores,
            seq_len,
        );

        apply_proportional_bias_and_softmax(&mut scores, seq_len, log_sizes);

        for qi in 0..seq_len {
            let out_row = &mut attn_output[qi * dim + head_offset..qi * dim + head_offset + hd];
            let score_row = &scores[qi * seq_len..(qi + 1) * seq_len];
            for (vi, &s) in score_row.iter().enumerate() {
                let v_base = vi * qkv_stride + 2 * dim + head_offset;
                axpy_simd(out_row, &qkv[v_base..v_base + hd], s);
            }
        }
    }

    let proj_out = attn.proj.forward_batch_alloc(&attn_output, seq_len);
    (proj_out, mean_keys)
}

fn forward_packed_sparse_with_options(
    attn: &ViTSelfAttention,
    input: &[f32],
    seq_len: usize,
    raw_heads: &[usize],
    rope_2d: Option<(&RoPE2d, usize, usize, bool)>,
    log_sizes: Option<&[f32]>,
    return_mean_keys: bool,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let dim = attn.num_heads * attn.head_dim;
    let hd = attn.head_dim;

    let active = sanitize_active_indices(raw_heads, attn.num_heads);
    let k_heads = active.len();
    if k_heads == 0 {
        let mut proj_out = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            proj_out[t * dim..(t + 1) * dim].copy_from_slice(&attn.proj.bias);
        }
        let mk = if return_mean_keys {
            Some(vec![0.0f32; seq_len * hd])
        } else {
            None
        };
        return (proj_out, mk);
    }

    let active_dim = k_heads * hd;
    let qkv_stride = 3 * active_dim;

    // 1. Pack only active Q, K, V rows ([3 * active_dim, dim]) + bias ONCE per block
    let (w_qkv_packed, b_qkv_packed) = pack_active_qkv(&attn.qkv, &active, hd, dim);

    // 2. Batched packed QKV projection: [seq_len, dim] @ [3 * active_dim, dim]^T + bias
    let mut qkv = vec![0.0f32; seq_len * qkv_stride];
    sgemm_nt(
        seq_len,
        qkv_stride,
        dim,
        1.0,
        input,
        dim,
        &w_qkv_packed,
        dim,
        0.0,
        &mut qkv,
        qkv_stride,
    );
    for t in 0..seq_len {
        let row = &mut qkv[t * qkv_stride..(t + 1) * qkv_stride];
        for (o, &b) in row.iter_mut().zip(b_qkv_packed.iter()) {
            *o += b;
        }
    }

    // 3. Optional 2D RoPE on packed Q & K
    if let Some((rope, grid_h, grid_w, has_cls)) = rope_2d {
        apply_rope_to_qkv(&mut qkv, seq_len, k_heads, hd, active_dim, rope, grid_h, grid_w, has_cls);
    }

    let mean_keys = if return_mean_keys {
        Some(compute_mean_keys(&qkv, seq_len, k_heads, hd, active_dim))
    } else {
        None
    };

    // 4. Per-active-head scaled dot-product attention + cache-friendly axpy_simd Weighted V
    let scale = (hd as f32).powf(-0.5);
    let mut attn_packed = vec![0.0f32; seq_len * active_dim];
    let mut scores = vec![0.0f32; seq_len * seq_len];

    for sh in 0..k_heads {
        let head_offset = sh * hd;
        sgemm_nt(
            seq_len,
            seq_len,
            hd,
            scale,
            &qkv[head_offset..],
            qkv_stride,
            &qkv[active_dim + head_offset..],
            qkv_stride,
            0.0,
            &mut scores,
            seq_len,
        );

        apply_proportional_bias_and_softmax(&mut scores, seq_len, log_sizes);

        for qi in 0..seq_len {
            let out_row =
                &mut attn_packed[qi * active_dim + head_offset..qi * active_dim + head_offset + hd];
            let score_row = &scores[qi * seq_len..(qi + 1) * seq_len];
            for (vi, &s) in score_row.iter().enumerate() {
                let v_base = vi * qkv_stride + 2 * active_dim + head_offset;
                axpy_simd(out_row, &qkv[v_base..v_base + hd], s);
            }
        }
    }

    // 5. Pack active columns of proj transposed: [active_dim, dim] ONCE per block
    let w_proj_packed_t = pack_active_proj_transposed(&attn.proj, &active, hd);

    // 6. Batched packed output projection: [seq_len, active_dim] @ [active_dim, dim] + proj.bias
    let mut proj_out = vec![0.0f32; seq_len * dim];
    sgemm_nn(
        seq_len,
        dim,
        active_dim,
        1.0,
        &attn_packed,
        active_dim,
        &w_proj_packed_t,
        dim,
        0.0,
        &mut proj_out,
        dim,
    );
    for t in 0..seq_len {
        let row = &mut proj_out[t * dim..(t + 1) * dim];
        for (o, &b) in row.iter_mut().zip(attn.proj.bias.iter()) {
            *o += b;
        }
    }

    (proj_out, mean_keys)
}

/// Pack active heads' Q, K, V rows from a fused `[3 * dim, dim]` QKV layer into
/// `[3 * active_dim, dim]` weights + `[3 * active_dim]` bias.
pub(crate) fn pack_active_qkv(
    qkv: &crate::layers::LinearBias,
    active_heads: &[usize],
    hd: usize,
    dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let k_heads = active_heads.len();
    let active_dim = k_heads * hd;
    let mut w_packed = vec![0.0f32; 3 * active_dim * dim];
    let mut b_packed = vec![0.0f32; 3 * active_dim];

    for part in 0..3 {
        let src_part_row = part * dim;
        let dst_part_row = part * active_dim;
        for (sh, &h) in active_heads.iter().enumerate() {
            for d in 0..hd {
                let src_r = src_part_row + h * hd + d;
                let dst_r = dst_part_row + sh * hd + d;
                w_packed[dst_r * dim..(dst_r + 1) * dim]
                    .copy_from_slice(qkv.weights.get_weights(src_r));
                b_packed[dst_r] = qkv.bias[src_r];
            }
        }
    }

    (w_packed, b_packed)
}

/// Pack active heads' columns from a `[dim, dim]` output projection `proj` into a
/// transposed `[active_dim, dim]` buffer for `sgemm_nn`.
pub(crate) fn pack_active_proj_transposed(
    proj: &crate::layers::LinearBias,
    active_heads: &[usize],
    hd: usize,
) -> Vec<f32> {
    let dim = proj.out_features();
    let k_heads = active_heads.len();
    let active_dim = k_heads * hd;
    let mut w_packed_t = vec![0.0f32; active_dim * dim];

    const TILE: usize = 32;
    for d0 in (0..dim).step_by(TILE) {
        let d_end = (d0 + TILE).min(dim);
        for out_d in d0..d_end {
            let src_row = proj.weights.get_weights(out_d);
            for (sh, &h) in active_heads.iter().enumerate() {
                let src_base = h * hd;
                let dst_base = sh * hd;
                for d in 0..hd {
                    w_packed_t[(dst_base + d) * dim + out_d] = src_row[src_base + d];
                }
            }
        }
    }

    w_packed_t
}

#[allow(clippy::too_many_arguments)]
fn apply_rope_to_qkv(
    qkv: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    hd: usize,
    active_dim: usize,
    rope: &RoPE2d,
    grid_h: usize,
    grid_w: usize,
    has_cls: bool,
) {
    let patch_start = usize::from(has_cls);
    let qkv_stride = 3 * active_dim;
    for sh in 0..num_heads {
        let head_offset = sh * hd;
        for row in 0..grid_h {
            for col in 0..grid_w {
                let t = patch_start + row * grid_w + col;
                if t >= seq_len {
                    continue;
                }
                let base = t * qkv_stride;
                let (q_part, k_part) = qkv[base..base + 2 * active_dim].split_at_mut(active_dim);
                rope.apply(
                    &mut q_part[head_offset..head_offset + hd],
                    &mut k_part[head_offset..head_offset + hd],
                    row,
                    col,
                );
            }
        }
    }
}

fn compute_mean_keys(
    qkv: &[f32],
    seq_len: usize,
    num_heads: usize,
    hd: usize,
    active_dim: usize,
) -> Vec<f32> {
    let qkv_stride = 3 * active_dim;
    let inv_h = 1.0 / num_heads.max(1) as f32;
    let mut mean_keys = vec![0.0f32; seq_len * hd];
    for t in 0..seq_len {
        let k_base = t * qkv_stride + active_dim;
        let dst = &mut mean_keys[t * hd..(t + 1) * hd];
        for h in 0..num_heads {
            let h_slice = &qkv[k_base + h * hd..k_base + (h + 1) * hd];
            for d in 0..hd {
                dst[d] += h_slice[d];
            }
        }
        for v in dst.iter_mut() {
            *v *= inv_h;
        }
    }
    mean_keys
}

fn apply_proportional_bias_and_softmax(
    scores: &mut [f32],
    seq_len: usize,
    log_sizes: Option<&[f32]>,
) {
    for qi in 0..seq_len {
        let row = &mut scores[qi * seq_len..(qi + 1) * seq_len];
        if let Some(ls) = log_sizes {
            for (s, &b) in row.iter_mut().zip(ls.iter()) {
                *s += b;
            }
        }
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_all_heads() {
        let scores = vec![1.0; 4];
        let selected = select_active_heads(&scores, 4, 1.0);
        assert_eq!(selected, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_select_top_half() {
        let scores = vec![0.1, 0.9, 0.3, 0.8];
        let selected = select_active_heads(&scores, 4, 0.5);
        assert_eq!(selected, vec![1, 3]);
    }

    #[test]
    fn test_select_minimum_one() {
        let scores = vec![0.5, 0.5, 0.5, 0.5];
        let selected = select_active_heads(&scores, 4, 0.0);
        assert_eq!(selected.len(), 1);
    }

    #[test]
    fn test_packed_sparse_attention_full_keep_matches_dense_with_rope() {
        let (dim, num_heads, grid) = (24, 4, 3);
        let seq_len = 1 + grid * grid; // CLS + 3x3 patches
        let mut attn = ViTSelfAttention::new(dim, num_heads);
        for r in 0..3 * dim {
            let row: Vec<f32> = (0..dim)
                .map(|c| ((r * dim + c) as f32 * 0.13 + 0.3).sin() * 0.3)
                .collect();
            attn.qkv.weights.set_weights(r, &row);
            attn.qkv.bias[r] = (r as f32 * 0.19).cos() * 0.1;
        }
        for r in 0..dim {
            let row: Vec<f32> = (0..dim)
                .map(|c| ((r * dim + c) as f32 * 0.23 + 0.1).cos() * 0.25)
                .collect();
            attn.proj.weights.set_weights(r, &row);
            attn.proj.bias[r] = (r as f32 * 0.29).sin() * 0.12;
        }

        let input: Vec<f32> = (0..seq_len * dim)
            .map(|i| (i as f32 * 0.17).sin() * 0.8)
            .collect();
        let rope = RoPE2d::new(grid, grid, dim / num_heads, 10000.0);
        let rope_arg = Some((&rope, grid, grid, true));

        let dense_no_rope = attn.forward(&input, seq_len);
        let all_heads: Vec<usize> = (0..num_heads).collect();
        let sparse_no_rope = forward_sparse_attention(&attn, &input, seq_len, &all_heads);
        for i in 0..dense_no_rope.len() {
            assert!(
                (dense_no_rope[i] - sparse_no_rope[i]).abs() < 1e-4,
                "no-rope idx {i}: dense={}, sparse={}",
                dense_no_rope[i],
                sparse_no_rope[i]
            );
        }

        let dense_rope = attn.forward_with_rope(&input, seq_len, rope_arg);
        let sparse_rope =
            forward_sparse_attention_with_rope(&attn, &input, seq_len, &all_heads, rope_arg);
        for i in 0..dense_rope.len() {
            assert!(
                (dense_rope[i] - sparse_rope[i]).abs() < 1e-4,
                "rope idx {i}: dense={}, sparse={}",
                dense_rope[i],
                sparse_rope[i]
            );
        }

        // Verify RoPE actually changes non-zero output!
        let max_rope_delta = dense_no_rope
            .iter()
            .zip(dense_rope.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_rope_delta > 1e-3, "RoPE should change attention output");
    }

    #[test]
    fn test_packed_sparse_attention_subset_matches_zeroed_inactive_heads() {
        let (dim, num_heads, seq_len) = (16, 4, 6);
        let mut attn = ViTSelfAttention::new(dim, num_heads);
        for r in 0..3 * dim {
            let row: Vec<f32> = (0..dim)
                .map(|c| ((r * dim + c) as f32 * 0.11).sin() * 0.35)
                .collect();
            attn.qkv.weights.set_weights(r, &row);
            attn.qkv.bias[r] = (r as f32 * 0.07).cos() * 0.2;
        }
        for r in 0..dim {
            let row: Vec<f32> = (0..dim)
                .map(|c| ((r * dim + c) as f32 * 0.17).cos() * 0.3)
                .collect();
            attn.proj.weights.set_weights(r, &row);
            attn.proj.bias[r] = (r as f32 * 0.13).sin() * 0.15;
        }
        let input: Vec<f32> = (0..seq_len * dim).map(|i| (i as f32 * 0.21).cos()).collect();

        // Reference: zero out inactive heads' columns in proj, then run dense!
        let active = vec![1, 3];
        let packed_out = forward_sparse_attention(&attn, &input, seq_len, &active);

        let hd = dim / num_heads;
        for r in 0..dim {
            let mut row = attn.proj.weights.get_weights(r).to_vec();
            for h in [0usize, 2] {
                for d in 0..hd {
                    row[h * hd + d] = 0.0;
                }
            }
            attn.proj.weights.set_weights(r, &row);
        }
        let ref_out = attn.forward(&input, seq_len);

        for i in 0..ref_out.len() {
            assert!(
                (packed_out[i] - ref_out[i]).abs() < 1e-4,
                "subset idx {i}: packed={}, ref={}",
                packed_out[i],
                ref_out[i]
            );
        }
    }

    #[test]
    fn test_proportional_attention_matches_unmerged_duplicate_tokens() {
        // Bolya et al. (ICLR 2023) exact mathematical invariant:
        // Merging two identical tokens t1 == t2 (size 1 + 1 -> size 2) and running
        // proportional attention (+ ln(size_j) bias on key logits) produces the
        // EXACT same attention output for token 0 as unmerged 3-token attention!
        let (dim, num_heads) = (16, 4);
        let mut attn = ViTSelfAttention::new(dim, num_heads);
        for r in 0..3 * dim {
            let row: Vec<f32> = (0..dim)
                .map(|c| ((r * dim + c) as f32 * 0.13 + 0.1).sin() * 0.4)
                .collect();
            attn.qkv.weights.set_weights(r, &row);
            attn.qkv.bias[r] = (r as f32 * 0.11).cos() * 0.1;
        }
        for r in 0..dim {
            let row: Vec<f32> = (0..dim)
                .map(|c| ((r * dim + c) as f32 * 0.19 + 0.2).cos() * 0.35)
                .collect();
            attn.proj.weights.set_weights(r, &row);
            attn.proj.bias[r] = (r as f32 * 0.17).sin() * 0.08;
        }

        let t0: Vec<f32> = (0..dim).map(|d| (d as f32 * 0.31).sin()).collect();
        let t1: Vec<f32> = (0..dim).map(|d| (d as f32 * 0.47 + 0.5).cos()).collect();

        // Unmerged: [t0, t1, t1] with uniform sizes [1, 1, 1]
        let mut unmerged = Vec::with_capacity(3 * dim);
        unmerged.extend_from_slice(&t0);
        unmerged.extend_from_slice(&t1);
        unmerged.extend_from_slice(&t1);

        // Merged: [t0, t1] with sizes [1.0, 2.0]
        let mut merged = Vec::with_capacity(2 * dim);
        merged.extend_from_slice(&t0);
        merged.extend_from_slice(&t1);
        let merged_sizes = [1.0f32, 2.0f32];

        // 1. Verify dense proportional attention (active_heads = None)
        let unmerged_dense = attn.forward(&unmerged, 3);
        let (merged_prop_dense, _) = forward_attention_with_options(
            &attn,
            &merged,
            2,
            None,
            None,
            Some(&merged_sizes),
            false,
        );
        let (merged_noprop_dense, _) =
            forward_attention_with_options(&attn, &merged, 2, None, None, None, false);

        for d in 0..dim {
            assert!(
                (unmerged_dense[d] - merged_prop_dense[d]).abs() < 1e-4,
                "dense prop d={d}: unmerged={}, merged_prop={}",
                unmerged_dense[d],
                merged_prop_dense[d]
            );
        }
        // Without proportional bias, output MUST differ!
        let noprop_delta = (0..dim)
            .map(|d| (unmerged_dense[d] - merged_noprop_dense[d]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            noprop_delta > 1e-4,
            "without proportional bias, merged duplicate should differ (delta={noprop_delta})"
        );

        // 2. Verify sparse packed proportional attention (active_heads = Some(&[0, 2]))
        let heads = [0usize, 2];
        let unmerged_sparse = forward_sparse_attention(&attn, &unmerged, 3, &heads);
        let (merged_prop_sparse, _) = forward_attention_with_options(
            &attn,
            &merged,
            2,
            Some(&heads),
            None,
            Some(&merged_sizes),
            false,
        );
        for d in 0..dim {
            assert!(
                (unmerged_sparse[d] - merged_prop_sparse[d]).abs() < 1e-4,
                "sparse prop d={d}: unmerged={}, merged_prop={}",
                unmerged_sparse[d],
                merged_prop_sparse[d]
            );
        }
    }
}
