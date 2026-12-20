//! Training-free Token Merging (ToMe) via Bipartite Soft Matching.
//!
//! Implements Bolya et al. (ICLR 2023), *"Token Merging: Your ViT But Faster"*:
//! 1. Partition patch tokens into alternating even/odd sets `A` and `B`
//!    (keeping token 0 untouched when `preserve_cls == true`).
//! 2. Compute cosine similarity between `A` and `B` via BLAS `sgemm_nt` on
//!    L2-normalized keys (or token features).
//! 3. Match each token `a in A` to its most similar token `b in B`.
//! 4. Select the top-`r` highest-similarity pairs and merge them with
//!    size-weighted averaging: `(s_a * x_a + s_b * x_b) / (s_a + s_b)`.
//! 5. Track per-token merge sizes `token_sizes` for proportional attention
//!    (`softmax(Q K^T / sqrt(d) + log(s))`).

use klearu_accel::blas::sgemm_nt;
use klearu_accel::simd::{axpy_simd, l2_norm_sq_simd};

/// Configuration for training-free Token Merging (ToMe).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TomeConfig {
    /// Number of token pairs `r` to merge per transformer block.
    /// Setting `0` disables merging (exact identity vs dense).
    pub tokens_to_merge_per_layer: usize,
    /// When `true`, token index `0` (CLS token) is never merged.
    pub preserve_cls: bool,
    /// Minimum total token count to retain (including CLS if preserved).
    pub min_tokens: usize,
}

impl TomeConfig {
    pub fn new(tokens_to_merge_per_layer: usize, preserve_cls: bool, min_tokens: usize) -> Self {
        Self {
            tokens_to_merge_per_layer,
            preserve_cls,
            min_tokens,
        }
    }
}

/// Perform one step of Bolya et al. (2023) bipartite soft matching token merging.
///
/// - `tokens`: `[seq_len, dim]` token embeddings, updated in-place to `[new_seq_len, dim]`.
/// - `metric`: `[seq_len, metric_dim]` similarity descriptors (e.g. mean attention keys
///   across heads, or `tokens` themselves).
/// - `token_sizes`: `[seq_len]` mass of each token (initially all `1.0`), updated in-place
///   to `[new_seq_len]` while conserving total mass `sum(token_sizes)`.
///
/// Returns `new_seq_len`.
pub fn merge_tokens(
    tokens: &mut Vec<f32>,
    metric: &[f32],
    metric_dim: usize,
    dim: usize,
    token_sizes: &mut Vec<f32>,
    config: &TomeConfig,
) -> usize {
    let seq_len = token_sizes.len();
    debug_assert_eq!(tokens.len(), seq_len * dim);
    debug_assert_eq!(metric.len(), seq_len * metric_dim);

    if config.tokens_to_merge_per_layer == 0 || seq_len <= config.min_tokens || dim == 0 || metric_dim == 0 {
        return seq_len;
    }

    let start = usize::from(config.preserve_cls && seq_len > 0);
    let num_patch = seq_len.saturating_sub(start);
    if num_patch < 2 {
        return seq_len;
    }

    // Partition patch tokens into alternating even (A) and odd (B) sets.
    let set_a: Vec<usize> = (start..seq_len).step_by(2).collect();
    let set_b: Vec<usize> = ((start + 1)..seq_len).step_by(2).collect();
    let na = set_a.len();
    let nb = set_b.len();
    if na == 0 || nb == 0 {
        return seq_len;
    }

    let r = config
        .tokens_to_merge_per_layer
        .min(na)
        .min(seq_len.saturating_sub(config.min_tokens));
    if r == 0 {
        return seq_len;
    }

    // L2-normalize metric vectors for sets A and B
    let norm_a = build_l2_normalized(metric, &set_a, metric_dim);
    let norm_b = build_l2_normalized(metric, &set_b, metric_dim);

    // Cosine similarity matrix sim[na, nb] = norm_a[na, metric_dim] @ norm_b[nb, metric_dim]^T
    let mut sim = vec![0.0f32; na * nb];
    sgemm_nt(
        na,
        nb,
        metric_dim,
        1.0,
        &norm_a,
        metric_dim,
        &norm_b,
        metric_dim,
        0.0,
        &mut sim,
        nb,
    );

    // For each a in A, find its best match b in B
    let mut best_matches: Vec<(usize, usize, f32)> = Vec::with_capacity(na);
    for ia in 0..na {
        let row = &sim[ia * nb..(ia + 1) * nb];
        let mut best_ib = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (ib, &score) in row.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_ib = ib;
            }
        }
        best_matches.push((ia, best_ib, best_score));
    }

    // Select top-r highest-similarity edges (deterministic tie-break on smaller ia)
    let cmp = |x: &(usize, usize, f32), y: &(usize, usize, f32)| {
        match (x.2.is_nan(), y.2.is_nan()) {
            (true, true) => x.0.cmp(&y.0),
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => y.2.total_cmp(&x.2).then_with(|| x.0.cmp(&y.0)),
        }
    };
    if r < best_matches.len() {
        best_matches.select_nth_unstable_by(r, cmp);
        best_matches.truncate(r);
    }

    // Mark which A tokens merge into which B slot
    let mut merge_target = vec![None::<usize>; na];
    for &(ia, ib, _) in &best_matches {
        merge_target[ia] = Some(ib);
    }

    // Accumulate size-weighted B destination tokens: dst_b = sum(s * x) / sum(s)
    let mut b_acc = vec![0.0f32; nb * dim];
    let mut b_size = vec![0.0f32; nb];
    for (ib, &tb) in set_b.iter().enumerate() {
        let sb = token_sizes[tb];
        b_size[ib] = sb;
        let dst = &mut b_acc[ib * dim..(ib + 1) * dim];
        let src = &tokens[tb * dim..(tb + 1) * dim];
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = v * sb;
        }
    }

    for (ia, target_opt) in merge_target.iter().enumerate() {
        if let Some(ib) = *target_opt {
            let ta = set_a[ia];
            let sa = token_sizes[ta];
            let dst = &mut b_acc[ib * dim..(ib + 1) * dim];
            let src = &tokens[ta * dim..(ta + 1) * dim];
            axpy_simd(dst, src, sa);
            b_size[ib] += sa;
        }
    }

    for ib in 0..nb {
        let s = b_size[ib];
        if s > 0.0 {
            let inv = 1.0 / s;
            let dst = &mut b_acc[ib * dim..(ib + 1) * dim];
            for v in dst.iter_mut() {
                *v *= inv;
            }
        }
    }

    // Assemble output: [optional CLS, unmerged A tokens, merged B tokens]
    let new_seq_len = seq_len - r;
    let mut new_tokens = Vec::with_capacity(new_seq_len * dim);
    let mut new_sizes = Vec::with_capacity(new_seq_len);

    if start == 1 {
        new_tokens.extend_from_slice(&tokens[..dim]);
        new_sizes.push(token_sizes[0]);
    }
    for (ia, target_opt) in merge_target.iter().enumerate() {
        if target_opt.is_none() {
            let ta = set_a[ia];
            new_tokens.extend_from_slice(&tokens[ta * dim..(ta + 1) * dim]);
            new_sizes.push(token_sizes[ta]);
        }
    }
    for ib in 0..nb {
        new_tokens.extend_from_slice(&b_acc[ib * dim..(ib + 1) * dim]);
        new_sizes.push(b_size[ib]);
    }

    debug_assert_eq!(new_sizes.len(), new_seq_len);
    debug_assert_eq!(new_tokens.len(), new_seq_len * dim);
    *tokens = new_tokens;
    *token_sizes = new_sizes;
    new_seq_len
}

/// Convenience wrapper using the token embeddings themselves as the cosine similarity metric.
pub fn merge_tokens_by_features(
    tokens: &mut Vec<f32>,
    dim: usize,
    token_sizes: &mut Vec<f32>,
    config: &TomeConfig,
) -> usize {
    let metric = tokens.clone();
    merge_tokens(tokens, &metric, dim, dim, token_sizes, config)
}

fn build_l2_normalized(metric: &[f32], indices: &[usize], metric_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; indices.len() * metric_dim];
    for (row_idx, &tok_idx) in indices.iter().enumerate() {
        let src = &metric[tok_idx * metric_dim..(tok_idx + 1) * metric_dim];
        let norm = l2_norm_sq_simd(src).sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            let dst = &mut out[row_idx * metric_dim..(row_idx + 1) * metric_dim];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v * inv;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tome_cls_preservation_and_exact_count_reduction() {
        let dim = 8;
        let seq_len = 17; // 1 CLS + 16 patches
        let cls_vec = vec![99.0, -42.0, 7.5, 3.25, -1.0, 2.0, 4.0, -8.0];
        let mut tokens = Vec::with_capacity(seq_len * dim);
        tokens.extend_from_slice(&cls_vec);
        for p in 0..16 {
            for d in 0..dim {
                tokens.push(((p * dim + d) as f32 * 0.21).sin());
            }
        }
        let mut sizes = vec![1.0f32; seq_len];

        let cfg = TomeConfig::new(4, true, 5);
        let new_len = merge_tokens_by_features(&mut tokens, dim, &mut sizes, &cfg);
        assert_eq!(new_len, 13);
        assert_eq!(sizes.len(), 13);
        assert_eq!(tokens.len(), 13 * dim);
        // CLS token untouched at index 0 with size 1.0
        assert_eq!(&tokens[..dim], &cls_vec[..]);
        assert!((sizes[0] - 1.0).abs() < 1e-6);
        // Total token mass conserved
        let total_mass: f32 = sizes.iter().sum();
        assert!((total_mass - 17.0).abs() < 1e-5, "mass={total_mass}");

        // Merge again repeatedly down to min_tokens = 5
        let len2 = merge_tokens_by_features(&mut tokens, dim, &mut sizes, &cfg);
        assert_eq!(len2, 9);
        let len3 = merge_tokens_by_features(&mut tokens, dim, &mut sizes, &cfg);
        assert_eq!(len3, 5);
        // Cannot go below min_tokens
        let len4 = merge_tokens_by_features(&mut tokens, dim, &mut sizes, &cfg);
        assert_eq!(len4, 5);
        assert_eq!(&tokens[..dim], &cls_vec[..]);
        assert!((sizes.iter().sum::<f32>() - 17.0).abs() < 1e-4);
    }

    #[test]
    fn test_tome_size_weighted_averaging_exact() {
        // 4 patches (no CLS): A = {0, 2}, B = {1, 3}.
        // Make token 0 identical in direction to token 1, and token 2 orthogonal to both.
        // With r = 1, token 0 MUST merge into token 1 with size-weighted average.
        let dim = 4;
        let mut tokens = vec![
            2.0, 0.0, 0.0, 0.0, // t0 (A[0], size 3.0)
            6.0, 0.0, 0.0, 0.0, // t1 (B[0], size 1.0)
            0.0, 1.0, 0.0, 0.0, // t2 (A[1], size 1.0)
            0.0, 0.0, 1.0, 0.0, // t3 (B[1], size 1.0)
        ];
        let mut sizes = vec![3.0, 1.0, 1.0, 1.0];
        let cfg = TomeConfig::new(1, false, 1);

        let new_len = merge_tokens_by_features(&mut tokens, dim, &mut sizes, &cfg);
        assert_eq!(new_len, 3);
        // Order: unmerged A (t2), then B[0] (merged t0+t1), then B[1] (t3)
        assert_eq!(&tokens[0..4], &[0.0, 1.0, 0.0, 0.0]);
        assert!((sizes[0] - 1.0).abs() < 1e-6);

        // Merged B[0]: (3.0 * [2,0,0,0] + 1.0 * [6,0,0,0]) / (3.0 + 1.0) = [3.0, 0, 0, 0], size 4.0
        assert!((tokens[4] - 3.0).abs() < 1e-5, "merged={}", tokens[4]);
        assert!((sizes[1] - 4.0).abs() < 1e-6);

        // B[1] untouched
        assert_eq!(&tokens[8..12], &[0.0, 0.0, 1.0, 0.0]);
        assert!((sizes[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_tome_r_zero_is_identity() {
        let dim = 6;
        let orig_tokens: Vec<f32> = (0..10 * dim).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut tokens = orig_tokens.clone();
        let mut sizes = vec![1.0f32; 10];
        let cfg = TomeConfig::new(0, true, 1);

        let new_len = merge_tokens_by_features(&mut tokens, dim, &mut sizes, &cfg);
        assert_eq!(new_len, 10);
        assert_eq!(tokens, orig_tokens);
        assert_eq!(sizes, vec![1.0f32; 10]);
    }
}
