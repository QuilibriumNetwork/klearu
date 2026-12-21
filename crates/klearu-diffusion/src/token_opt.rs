//! Diffusion token-level compute optimizations:
//!
//! - **Part A — ToMeSD ([`TomeSdConfig`], [`TomeSdPlan`])**:
//!   Training-free 2D-strided Token Merging + Unmerging for diffusion models
//!   (Bolya & Hoffman, CVPRW 2023). Partitions an `[N, H*W, D]` spatial token
//!   grid into strided destination tokens `dst` (`r % stride_h == 0 && c % stride_w == 0`)
//!   and remaining source tokens `src`, merges the top-`r` highest-cosine-similarity
//!   `src → dst` pairs, runs transformer blocks on the shorter `[N, H*W - r, D]`
//!   sequence, and unmerges back to `[N, H*W, D]`.
//!
//! - **Part B — ToCa / Delta-Token Selective Compute ([`TokenCacheConfig`], [`TokenDeltaCache`])**:
//!   Caches per-token inputs and outputs across denoising steps. On scheduled
//!   keyframe steps (`step % interval == 0`), runs full dense compute; on
//!   intermediate steps, scores each token by squared L2 input drift against the
//!   cached input, densely packs only the top-`k` most-changed tokens `[N, k, D]`
//!   for compute, and scatters the fresh outputs back into the cached feature map.

use klearu_accel::blas::sgemm_nt;
use klearu_accel::simd::{axpy_simd, l2_norm_sq_simd};

// ============================================================================
// Part A: ToMeSD (2D-strided Token Merging + Unmerging)
// ============================================================================

/// Configuration for 2D-strided diffusion Token Merging (ToMeSD).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TomeSdConfig {
    /// Fraction of total tokens to merge (typically `0.25`–`0.50`, max `0.75`
    /// for 2×2 stride). Values `<= 0.0` disable merging.
    pub ratio: f32,
    /// Vertical stride for selecting `dst` anchor tokens (default `2`).
    pub stride_h: usize,
    /// Horizontal stride for selecting `dst` anchor tokens (default `2`).
    pub stride_w: usize,
    /// Minimum sequence length to retain after merging.
    pub min_tokens: usize,
}

impl TomeSdConfig {
    pub const fn new(ratio: f32, stride_h: usize, stride_w: usize, min_tokens: usize) -> Self {
        Self {
            ratio,
            stride_h,
            stride_w,
            min_tokens,
        }
    }

    /// Build from environment variables:
    /// - `KLEARU_TOME_RATIO=<f32 in (0.0, 0.75]>` (off when unset or invalid)
    /// - `KLEARU_TOME_STRIDE=<usize, default 2>`
    pub fn from_env() -> Option<Self> {
        let ratio = std::env::var("KLEARU_TOME_RATIO")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && v > 0.0 && v <= 0.75)?;
        let stride = std::env::var("KLEARU_TOME_STRIDE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .max(1);
        Some(Self {
            ratio,
            stride_h: stride,
            stride_w: stride,
            min_tokens: 16,
        })
    }
}

/// Precomputed per-batch merge/unmerge plan for an `[n, h * w, dim]` token slab.
///
/// Every batch element merges the exact same number of tokens `r`, guaranteeing
/// a uniform `merged_len = seq_len - r` across the batch so downstream batched
/// attention and MLP layers operate on a single contiguous `[n, merged_len, dim]`
/// tensor.
#[derive(Debug, Clone)]
pub struct TomeSdPlan {
    n: usize,
    seq_len: usize,
    merged_len: usize,
    /// Shared geometric `dst` indices in `0..seq_len` (sorted ascending).
    dst_indices: Vec<usize>,
    /// Per-batch `src` token indices in `0..seq_len` that were NOT merged (sorted ascending).
    unmerged_src_indices: Vec<Vec<usize>>,
    /// Per-batch `(src_tok_idx, dst_pos)` pairs where `dst_pos` indexes `dst_indices`.
    merge_pairs: Vec<Vec<(usize, usize)>>,
    /// Per-batch count of tokens represented by each `dst` slot (`1 + merged_into_it`).
    dst_counts: Vec<Vec<usize>>,
}

impl TomeSdPlan {
    /// Build a 2D-strided token merging plan from `[n, h * w, dim]` token features.
    ///
    /// Returns `None` when merging is disabled or cannot reduce the token count
    /// (e.g. `ratio <= 0`, `seq_len <= min_tokens`, or `stride == 1`).
    pub fn build(
        tokens: &[f32],
        n: usize,
        h: usize,
        w: usize,
        dim: usize,
        cfg: &TomeSdConfig,
    ) -> Option<Self> {
        let seq_len = h.checked_mul(w)?;
        if n == 0
            || seq_len == 0
            || dim == 0
            || cfg.stride_h == 0
            || cfg.stride_w == 0
            || !cfg.ratio.is_finite()
            || cfg.ratio <= 0.0
        {
            return None;
        }
        assert_eq!(
            tokens.len(),
            n * seq_len * dim,
            "TomeSdPlan::build token buffer length mismatch"
        );

        // 2D stride partitioning: (r, c) is a `dst` anchor iff r % stride_h == 0 && c % stride_w == 0.
        let mut dst_indices = Vec::with_capacity(
            ((h + cfg.stride_h - 1) / cfg.stride_h) * ((w + cfg.stride_w - 1) / cfg.stride_w),
        );
        let mut src_indices = Vec::with_capacity(seq_len);
        for row in 0..h {
            let row_dst = row % cfg.stride_h == 0;
            let row_base = row * w;
            for col in 0..w {
                let idx = row_base + col;
                if row_dst && col % cfg.stride_w == 0 {
                    dst_indices.push(idx);
                } else {
                    src_indices.push(idx);
                }
            }
        }

        let n_dst = dst_indices.len();
        let n_src = src_indices.len();
        if n_dst == 0 || n_src == 0 {
            return None;
        }

        let r = ((seq_len as f32 * cfg.ratio).round() as usize)
            .min(n_src)
            .min(seq_len.saturating_sub(cfg.min_tokens));
        if r == 0 {
            return None;
        }
        let merged_len = seq_len - r;

        let mut unmerged_src_indices = Vec::with_capacity(n);
        let mut merge_pairs = Vec::with_capacity(n);
        let mut dst_counts = Vec::with_capacity(n);

        let mut sim = vec![0.0_f32; n_src * n_dst];
        let use_blas = n_src * n_dst * dim >= 512;

        for b in 0..n {
            let batch_tok = &tokens[b * seq_len * dim..(b + 1) * seq_len * dim];
            let norm_src = build_l2_normalized(batch_tok, &src_indices, dim);
            let norm_dst = build_l2_normalized(batch_tok, &dst_indices, dim);

            if use_blas {
                sgemm_nt(
                    n_src,
                    n_dst,
                    dim,
                    1.0,
                    &norm_src,
                    dim,
                    &norm_dst,
                    dim,
                    0.0,
                    &mut sim,
                    n_dst,
                );
            } else {
                for isrc in 0..n_src {
                    let s_row = &norm_src[isrc * dim..(isrc + 1) * dim];
                    let out_row = &mut sim[isrc * n_dst..(isrc + 1) * n_dst];
                    for idst in 0..n_dst {
                        let d_row = &norm_dst[idst * dim..(idst + 1) * dim];
                        let mut acc = 0.0_f32;
                        for d in 0..dim {
                            acc += s_row[d] * d_row[d];
                        }
                        out_row[idst] = acc;
                    }
                }
            }

            // Best destination match for each source token.
            let mut best: Vec<(usize, usize, f32)> = Vec::with_capacity(n_src);
            for isrc in 0..n_src {
                let row = &sim[isrc * n_dst..(isrc + 1) * n_dst];
                let mut best_idst = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for (idst, &score) in row.iter().enumerate() {
                    if score > best_score {
                        best_score = score;
                        best_idst = idst;
                    }
                }
                best.push((isrc, best_idst, best_score));
            }

            // Select top-r merges via linear-time partial selection (deterministic tie-break).
            let cmp = |a: &(usize, usize, f32), b: &(usize, usize, f32)| {
                match (a.2.is_nan(), b.2.is_nan()) {
                    (true, true) => a.0.cmp(&b.0),
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less,
                    (false, false) => b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)),
                }
            };
            if r < best.len() {
                best.select_nth_unstable_by(r, cmp);
                best.truncate(r);
            }

            let mut target_of_src = vec![None::<usize>; n_src];
            for &(isrc, idst, _) in &best {
                target_of_src[isrc] = Some(idst);
            }

            let mut pairs_b = Vec::with_capacity(r);
            let mut unmerged_b = Vec::with_capacity(n_src - r);
            let mut counts_b = vec![1usize; n_dst];
            for (isrc, &src_tok) in src_indices.iter().enumerate() {
                if let Some(dst_pos) = target_of_src[isrc] {
                    pairs_b.push((src_tok, dst_pos));
                    counts_b[dst_pos] += 1;
                } else {
                    unmerged_b.push(src_tok);
                }
            }
            debug_assert_eq!(pairs_b.len(), r);
            debug_assert_eq!(unmerged_b.len(), n_src - r);

            merge_pairs.push(pairs_b);
            unmerged_src_indices.push(unmerged_b);
            dst_counts.push(counts_b);
        }

        Some(Self {
            n,
            seq_len,
            merged_len,
            dst_indices,
            unmerged_src_indices,
            merge_pairs,
            dst_counts,
        })
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn merged_len(&self) -> usize {
        self.merged_len
    }

    #[inline]
    pub fn num_merged(&self) -> usize {
        self.seq_len - self.merged_len
    }

    #[inline]
    pub fn dst_indices(&self) -> &[usize] {
        &self.dst_indices
    }

    #[inline]
    pub fn unmerged_src_indices(&self, batch: usize) -> &[usize] {
        &self.unmerged_src_indices[batch]
    }

    #[inline]
    pub fn merge_pairs(&self, batch: usize) -> &[(usize, usize)] {
        &self.merge_pairs[batch]
    }

    #[inline]
    pub fn dst_counts(&self, batch: usize) -> &[usize] {
        &self.dst_counts[batch]
    }

    /// Compact `[n, seq_len, dim]` tokens into `[n, merged_len, dim]`.
    ///
    /// Layout per batch:
    /// - `0..n_dst`: each `dst` slot holds the exact mean of itself and all
    ///   `src` tokens merged into it.
    /// - `n_dst..merged_len`: all unmerged `src` tokens in ascending order.
    pub fn merge(&self, tokens: &[f32], dim: usize) -> Vec<f32> {
        assert_eq!(tokens.len(), self.n * self.seq_len * dim);
        let n_dst = self.dst_indices.len();
        let mut out = vec![0.0_f32; self.n * self.merged_len * dim];

        for b in 0..self.n {
            let src_b = &tokens[b * self.seq_len * dim..(b + 1) * self.seq_len * dim];
            let dst_b = &mut out[b * self.merged_len * dim..(b + 1) * self.merged_len * dim];

            // Seed each dst slot with its anchor token.
            for (dp, &dst_tok) in self.dst_indices.iter().enumerate() {
                let d_slice = &mut dst_b[dp * dim..(dp + 1) * dim];
                let s_slice = &src_b[dst_tok * dim..(dst_tok + 1) * dim];
                d_slice.copy_from_slice(s_slice);
            }

            // Sum merged src tokens into their assigned dst slot.
            for &(src_tok, dp) in &self.merge_pairs[b] {
                let d_slice = &mut dst_b[dp * dim..(dp + 1) * dim];
                let s_slice = &src_b[src_tok * dim..(src_tok + 1) * dim];
                axpy_simd(d_slice, s_slice, 1.0);
            }

            // Divide dst accumulators by cluster size to form exact means.
            for (dp, &cnt) in self.dst_counts[b].iter().enumerate() {
                if cnt > 1 {
                    let inv = 1.0 / (cnt as f32);
                    let d_slice = &mut dst_b[dp * dim..(dp + 1) * dim];
                    for v in d_slice.iter_mut() {
                        *v *= inv;
                    }
                }
            }

            // Append unmerged src tokens.
            for (u_pos, &src_tok) in self.unmerged_src_indices[b].iter().enumerate() {
                let out_pos = n_dst + u_pos;
                dst_b[out_pos * dim..(out_pos + 1) * dim]
                    .copy_from_slice(&src_b[src_tok * dim..(src_tok + 1) * dim]);
            }
        }

        out
    }

    /// Restore `[n, merged_len, dim]` tokens back to `[n, seq_len, dim]`.
    ///
    /// Scatters each `dst` token to its anchor slot AND to every `src` slot
    /// merged into it, and places unmerged `src` tokens back at their original
    /// positions.
    pub fn unmerge(&self, merged: &[f32], dim: usize) -> Vec<f32> {
        assert_eq!(merged.len(), self.n * self.merged_len * dim);
        let n_dst = self.dst_indices.len();
        let mut out = vec![0.0_f32; self.n * self.seq_len * dim];

        for b in 0..self.n {
            let m_b = &merged[b * self.merged_len * dim..(b + 1) * self.merged_len * dim];
            let o_b = &mut out[b * self.seq_len * dim..(b + 1) * self.seq_len * dim];

            for (dp, &dst_tok) in self.dst_indices.iter().enumerate() {
                let m_slice = &m_b[dp * dim..(dp + 1) * dim];
                o_b[dst_tok * dim..(dst_tok + 1) * dim].copy_from_slice(m_slice);
            }

            for &(src_tok, dp) in &self.merge_pairs[b] {
                let m_slice = &m_b[dp * dim..(dp + 1) * dim];
                o_b[src_tok * dim..(src_tok + 1) * dim].copy_from_slice(m_slice);
            }

            for (u_pos, &src_tok) in self.unmerged_src_indices[b].iter().enumerate() {
                let m_pos = n_dst + u_pos;
                let m_slice = &m_b[m_pos * dim..(m_pos + 1) * dim];
                o_b[src_tok * dim..(src_tok + 1) * dim].copy_from_slice(m_slice);
            }
        }

        out
    }

    /// Compute `out = orig + unmerge(merged_delta)` without allocating an
    /// intermediate unmerged buffer.
    ///
    /// Preserves fine high-frequency detail in `orig` when applying a residual
    /// block update computed on the merged token sequence.
    pub fn merge_residual_update(
        &self,
        orig: &[f32],
        merged_delta: &[f32],
        dim: usize,
        out: &mut [f32],
    ) {
        assert_eq!(orig.len(), self.n * self.seq_len * dim);
        assert_eq!(merged_delta.len(), self.n * self.merged_len * dim);
        assert_eq!(out.len(), self.n * self.seq_len * dim);

        out.copy_from_slice(orig);
        let n_dst = self.dst_indices.len();

        for b in 0..self.n {
            let m_b = &merged_delta[b * self.merged_len * dim..(b + 1) * self.merged_len * dim];
            let o_b = &mut out[b * self.seq_len * dim..(b + 1) * self.seq_len * dim];

            for (dp, &dst_tok) in self.dst_indices.iter().enumerate() {
                let d_slice = &m_b[dp * dim..(dp + 1) * dim];
                axpy_simd(&mut o_b[dst_tok * dim..(dst_tok + 1) * dim], d_slice, 1.0);
            }

            for &(src_tok, dp) in &self.merge_pairs[b] {
                let d_slice = &m_b[dp * dim..(dp + 1) * dim];
                axpy_simd(&mut o_b[src_tok * dim..(src_tok + 1) * dim], d_slice, 1.0);
            }

            for (u_pos, &src_tok) in self.unmerged_src_indices[b].iter().enumerate() {
                let m_pos = n_dst + u_pos;
                let d_slice = &m_b[m_pos * dim..(m_pos + 1) * dim];
                axpy_simd(&mut o_b[src_tok * dim..(src_tok + 1) * dim], d_slice, 1.0);
            }
        }
    }
}

fn build_l2_normalized(tokens: &[f32], indices: &[usize], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; indices.len() * dim];
    for (row_idx, &tok_idx) in indices.iter().enumerate() {
        let src = &tokens[tok_idx * dim..(tok_idx + 1) * dim];
        let norm = l2_norm_sq_simd(src).sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            let dst = &mut out[row_idx * dim..(row_idx + 1) * dim];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = v * inv;
            }
        }
    }
    out
}

// ============================================================================
// Part B: ToCa / Delta-Token Selective Compute
// ============================================================================

/// Configuration for ToCa (delta-token selective recomputation across steps).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenCacheConfig {
    /// Fraction of tokens to recompute on cached steps (`0.05..=0.95`).
    pub keep_ratio: f32,
    /// Run a full dense refresh every `interval` steps (default `3`; `<= 1` disables).
    pub interval: usize,
    /// Minimum number of active tokens to compute per batch item.
    pub min_tokens: usize,
}

impl TokenCacheConfig {
    pub const fn new(keep_ratio: f32, interval: usize, min_tokens: usize) -> Self {
        Self {
            keep_ratio,
            interval,
            min_tokens,
        }
    }

    /// Build from environment variables:
    /// - `KLEARU_TOCA_KEEP=<f32 in 0.05..=0.95>` (off when unset or out of range)
    /// - `KLEARU_TOCA_INTERVAL=<usize, default 3>`
    pub fn from_env() -> Option<Self> {
        let keep_ratio = std::env::var("KLEARU_TOCA_KEEP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && (0.05..=0.95).contains(&v))?;
        let interval = std::env::var("KLEARU_TOCA_INTERVAL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(3)
            .max(1);
        Some(Self {
            keep_ratio,
            interval,
            min_tokens: 16,
        })
    }
}

/// Stateful per-layer / per-model token delta cache for ToCa selective compute.
#[derive(Debug, Clone, Default)]
pub struct TokenDeltaCache {
    prev_in: Option<Vec<f32>>,
    prev_out: Option<Vec<f32>>,
    step: usize,
    last_total_tokens: usize,
    pub total_tokens_processed: usize,
    pub total_tokens_possible: usize,
}

impl TokenDeltaCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset all cached token state and counters (e.g. between generations).
    pub fn reset(&mut self) {
        self.prev_in = None;
        self.prev_out = None;
        self.step = 0;
        self.last_total_tokens = 0;
        self.total_tokens_processed = 0;
        self.total_tokens_possible = 0;
    }

    #[inline]
    pub fn step(&self) -> usize {
        self.step
    }

    /// Decide whether this step should compute all tokens densely (`None`) or
    /// only the top-`k` most-changed tokens per batch (`Some(active_indices)`).
    ///
    /// On `None`, the caller runs the full dense computation and calls
    /// [`Self::update_full`]. On `Some(active)`, each inner `Vec<usize>` has
    /// equal length `k` sorted ascending; the caller calls [`Self::gather_tokens`],
    /// evaluates the compute on `[n, k, dim]`, and calls [`Self::scatter_and_update`].
    pub fn select_active_tokens(
        &mut self,
        input: &[f32],
        n: usize,
        seq_len: usize,
        dim: usize,
        cfg: &TokenCacheConfig,
    ) -> Option<Vec<Vec<usize>>> {
        let expected = n * seq_len * dim;
        assert_eq!(input.len(), expected);
        self.last_total_tokens = n * seq_len;

        if n == 0
            || seq_len == 0
            || dim == 0
            || cfg.interval <= 1
            || !cfg.keep_ratio.is_finite()
            || cfg.keep_ratio <= 0.0
            || self.step == 0
            || self.step % cfg.interval == 0
        {
            return None;
        }

        let prev_in = self.prev_in.as_ref()?;
        let prev_out = self.prev_out.as_ref()?;
        if prev_in.len() != expected || prev_out.len() != expected {
            return None;
        }

        let k = ((seq_len as f32 * cfg.keep_ratio).ceil() as usize)
            .max(cfg.min_tokens)
            .min(seq_len);
        if k == 0 || k >= seq_len {
            return None;
        }

        let mut active = Vec::with_capacity(n);
        for b in 0..n {
            let b_off = b * seq_len * dim;
            let mut scores: Vec<(usize, f32)> = Vec::with_capacity(seq_len);
            for i in 0..seq_len {
                let off = b_off + i * dim;
                let cur = &input[off..off + dim];
                let old = &prev_in[off..off + dim];
                let mut sq = 0.0_f32;
                for (&x, &y) in cur.iter().zip(old.iter()) {
                    let d = x - y;
                    sq += d * d;
                }
                scores.push((i, sq));
            }

            // Pick top-k largest deltas (NaN prioritized first so corrupt tokens recompute).
            let cmp = |a: &(usize, f32), b: &(usize, f32)| {
                match (a.1.is_nan(), b.1.is_nan()) {
                    (true, true) => a.0.cmp(&b.0),
                    (true, false) => std::cmp::Ordering::Less,
                    (false, true) => std::cmp::Ordering::Greater,
                    (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
                }
            };
            if k < scores.len() {
                scores.select_nth_unstable_by(k, cmp);
                scores.truncate(k);
            }

            let mut idxs: Vec<usize> = scores.into_iter().map(|(i, _)| i).collect();
            idxs.sort_unstable();
            active.push(idxs);
        }

        Some(active)
    }

    /// Record full dense `(input, output)` after a keyframe step.
    pub fn update_full(&mut self, input: &[f32], output: &[f32]) {
        assert_eq!(input.len(), output.len());
        self.prev_in = Some(input.to_vec());
        self.prev_out = Some(output.to_vec());
        self.step += 1;
        self.total_tokens_processed += self.last_total_tokens;
        self.total_tokens_possible += self.last_total_tokens;
    }

    /// Pack active tokens from `[n, seq_len, dim]` densely into `[n, k, dim]`.
    pub fn gather_tokens(
        src: &[f32],
        active: &[Vec<usize>],
        seq_len: usize,
        dim: usize,
    ) -> Vec<f32> {
        gather_tokens(src, active, seq_len, dim)
    }

    /// Scatter freshly computed `active_out` (`[n, k, dim]`) into the cached
    /// output slab, update cached `prev_in` & `prev_out` for active indices,
    /// advance the step counter, and return the complete `[n, seq_len, dim]` output.
    pub fn scatter_and_update(
        &mut self,
        input: &[f32],
        active: &[Vec<usize>],
        active_out: &[f32],
        n: usize,
        seq_len: usize,
        dim: usize,
    ) -> Vec<f32> {
        assert_eq!(active.len(), n);
        let k = active.first().map_or(0, Vec::len);
        assert!(active.iter().all(|a| a.len() == k));
        assert_eq!(input.len(), n * seq_len * dim);
        assert_eq!(active_out.len(), n * k * dim);

        let prev_in = self
            .prev_in
            .as_mut()
            .expect("TokenDeltaCache::scatter_and_update called before update_full");
        let prev_out = self
            .prev_out
            .as_mut()
            .expect("TokenDeltaCache::scatter_and_update called before update_full");
        assert_eq!(prev_in.len(), n * seq_len * dim);
        assert_eq!(prev_out.len(), n * seq_len * dim);

        for (b, idxs) in active.iter().enumerate() {
            for (ai, &tok_idx) in idxs.iter().enumerate() {
                let full_off = (b * seq_len + tok_idx) * dim;
                let act_off = (b * k + ai) * dim;
                prev_in[full_off..full_off + dim]
                    .copy_from_slice(&input[full_off..full_off + dim]);
                prev_out[full_off..full_off + dim]
                    .copy_from_slice(&active_out[act_off..act_off + dim]);
            }
        }

        self.step += 1;
        self.total_tokens_processed += n * k;
        self.total_tokens_possible += n * seq_len;
        prev_out.clone()
    }
}

/// Free-function alias for [`TokenDeltaCache::gather_tokens`]: packs active
/// token indices from `[n, seq_len, dim]` densely into `[n, k, dim]`.
pub fn gather_tokens(src: &[f32], active: &[Vec<usize>], seq_len: usize, dim: usize) -> Vec<f32> {
    let n = active.len();
    let k = active.first().map_or(0, Vec::len);
    assert!(active.iter().all(|a| a.len() == k));
    assert_eq!(src.len(), n * seq_len * dim);

    let mut out = vec![0.0_f32; n * k * dim];
    for (b, idxs) in active.iter().enumerate() {
        for (ai, &tok_idx) in idxs.iter().enumerate() {
            let src_off = (b * seq_len + tok_idx) * dim;
            let dst_off = (b * k + ai) * dim;
            out[dst_off..dst_off + dim].copy_from_slice(&src[src_off..src_off + dim]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len());
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "mismatch at idx {i}: got={g}, expected={e}, diff={}",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn tomesd_exact_identity_on_constant_image() {
        let (n, h, w, dim) = (2, 8, 8, 16); // exercises BLAS sgemm_nt path (48 * 16 * 16 = 12288 >= 512)
        let seq_len = h * w;
        let mut tokens = vec![0.0_f32; n * seq_len * dim];
        for b in 0..n {
            for t in 0..seq_len {
                for d in 0..dim {
                    tokens[(b * seq_len + t) * dim + d] = (b as f32 + 1.0) * (d as f32 * 0.25 - 1.5);
                }
            }
        }

        let cfg = TomeSdConfig::new(0.5, 2, 2, 8);
        let plan = TomeSdPlan::build(&tokens, n, h, w, dim, &cfg).expect("plan should build");
        assert_eq!(plan.batch_size(), n);
        assert_eq!(plan.seq_len(), seq_len);
        assert_eq!(plan.merged_len(), seq_len / 2);
        assert_eq!(plan.num_merged(), seq_len / 2);

        let merged = plan.merge(&tokens, dim);
        assert_eq!(merged.len(), n * plan.merged_len() * dim);

        let restored = plan.unmerge(&merged, dim);
        assert_close(&restored, &tokens, 1e-5);
    }

    #[test]
    fn tomesd_lossless_on_tiled_2x2_patch_regions() {
        // Build a 4x4 grid of 2x2 identical blocks (8x8 = 64 tokens, 16 distinct orthogonal/well-separated cells).
        let (n, h, w, dim) = (1, 8, 8, 16);
        let seq_len = h * w;
        let mut tokens = vec![0.0_f32; seq_len * dim];
        for r in 0..h {
            for c in 0..w {
                let cell_id = (r / 2) * (w / 2) + (c / 2); // 0..16
                let tok = r * w + c;
                // Distinct one-hot-ish unit direction per 2x2 cell so every src matches its own cell's dst with cos=1.0!
                tokens[tok * dim + cell_id] = 2.0 + (cell_id as f32) * 0.1;
            }
        }

        // Merge all 48 src tokens (ratio = 0.75) into the 16 dst anchors -> 4x reduction, 100% lossless!
        let cfg = TomeSdConfig::new(0.75, 2, 2, 4);
        let plan = TomeSdPlan::build(&tokens, n, h, w, dim, &cfg).expect("plan should build");
        assert_eq!(plan.merged_len(), 16);
        assert_eq!(plan.dst_indices().len(), 16);
        assert!(plan.unmerged_src_indices(0).is_empty());
        assert!(plan.dst_counts(0).iter().all(|&c| c == 4));

        let merged = plan.merge(&tokens, dim);
        let restored = plan.unmerge(&merged, dim);
        assert_close(&restored, &tokens, 1e-6);
    }

    #[test]
    fn tomesd_batched_shape_invariants_and_residual_update() {
        // Small grid exercising scalar similarity fallback (< 512 ops) AND n=2 CFG batching.
        let (n, h, w, dim) = (2, 4, 4, 4); // n_src=12, n_dst=4, 12*4*4 = 192 < 512
        let seq_len = h * w;
        let mut tokens = Vec::with_capacity(n * seq_len * dim);
        for i in 0..(n * seq_len * dim) {
            tokens.push(((i as f32) * 0.37).sin() + 0.5);
        }

        let cfg = TomeSdConfig::new(0.5, 2, 2, 4);
        let plan = TomeSdPlan::build(&tokens, n, h, w, dim, &cfg).expect("plan should build");
        assert_eq!(plan.merged_len(), 8);
        for b in 0..n {
            // dst + merged_src + unmerged_src must partition 0..seq_len exactly once.
            let mut seen = vec![0usize; seq_len];
            for &idx in plan.dst_indices() {
                seen[idx] += 1;
            }
            for &(src_idx, _) in plan.merge_pairs(b) {
                seen[src_idx] += 1;
            }
            for &src_idx in plan.unmerged_src_indices(b) {
                seen[src_idx] += 1;
            }
            assert!(seen.iter().all(|&c| c == 1), "batch {b} partition invalid: {seen:?}");
            let total_mass: usize = plan.dst_counts(b).iter().sum::<usize>()
                + plan.unmerged_src_indices(b).len();
            assert_eq!(total_mass, seq_len);
        }

        // Zero residual delta must preserve original tokens bit-for-bit!
        let zero_delta = vec![0.0_f32; n * plan.merged_len() * dim];
        let mut out = vec![0.0_f32; tokens.len()];
        plan.merge_residual_update(&tokens, &zero_delta, dim, &mut out);
        assert_close(&out, &tokens, 0.0);

        // Constant residual delta `+3.0` adds `+3.0` to every single token!
        let const_delta = vec![3.0_f32; n * plan.merged_len() * dim];
        plan.merge_residual_update(&tokens, &const_delta, dim, &mut out);
        let expected: Vec<f32> = tokens.iter().map(|&v| v + 3.0).collect();
        assert_close(&out, &expected, 1e-6);
    }

    #[test]
    fn toca_exact_recovery_when_subset_of_tokens_changes() {
        let (n, seq_len, dim) = (2, 16, 4);
        let cfg = TokenCacheConfig::new(0.25, 3, 2); // k = 4 active tokens per batch, refresh every 3 steps
        let mut cache = TokenDeltaCache::new();

        // Pure token-wise nonlinear function: f(x) = 2 * x^2 - 0.5 * x + 1.0
        let eval_fn = |x: &[f32]| -> Vec<f32> {
            x.iter().map(|&v| 2.0 * v * v - 0.5 * v + 1.0).collect()
        };

        // Step 0: keyframe -> full dense compute.
        let x0: Vec<f32> = (0..(n * seq_len * dim))
            .map(|i| ((i as f32) * 0.13).cos())
            .collect();
        assert!(cache.select_active_tokens(&x0, n, seq_len, dim, &cfg).is_none());
        let y0 = eval_fn(&x0);
        cache.update_full(&x0, &y0);
        assert_eq!(cache.step(), 1);
        assert_eq!(cache.total_tokens_processed, n * seq_len);

        // Step 1: mutate ONLY 3 tokens in batch 0 and 4 tokens in batch 1 (<= k = 4)!
        // Because k=4 covers ALL mutated tokens, selective compute MUST be 100% EXACT!
        let mut x1 = x0.clone();
        let mutated_b0 = [2usize, 7, 13];
        let mutated_b1 = [0usize, 5, 9, 15];
        for &tok in &mutated_b0 {
            for d in 0..dim {
                x1[tok * dim + d] += 1.5;
            }
        }
        for &tok in &mutated_b1 {
            for d in 0..dim {
                x1[(seq_len + tok) * dim + d] -= 2.0;
            }
        }

        let active = cache
            .select_active_tokens(&x1, n, seq_len, dim, &cfg)
            .expect("step 1 should use selective tokens");
        assert_eq!(active.len(), n);
        assert_eq!(active[0].len(), 4);
        assert_eq!(active[1].len(), 4);
        // Active indices are sorted ascending and contain every mutated token!
        assert!(active[0].windows(2).all(|w| w[0] < w[1]));
        assert!(active[1].windows(2).all(|w| w[0] < w[1]));
        for &tok in &mutated_b0 {
            assert!(active[0].contains(&tok));
        }
        for &tok in &mutated_b1 {
            assert!(active[1].contains(&tok));
        }

        let packed_in = TokenDeltaCache::gather_tokens(&x1, &active, seq_len, dim);
        assert_eq!(packed_in.len(), n * 4 * dim);
        let packed_out = eval_fn(&packed_in);
        let y1_toca = cache.scatter_and_update(&x1, &active, &packed_out, n, seq_len, dim);
        let y1_exact = eval_fn(&x1);
        assert_close(&y1_toca, &y1_exact, 1e-6);

        // Step 2: also selective (2 % 3 != 0).
        let active2 = cache.select_active_tokens(&x1, n, seq_len, dim, &cfg);
        assert!(active2.is_some());
        let active2 = active2.unwrap();
        let packed2 = gather_tokens(&x1, &active2, seq_len, dim);
        let y2_toca = cache.scatter_and_update(&x1, &active2, &eval_fn(&packed2), n, seq_len, dim);
        assert_close(&y2_toca, &y1_exact, 1e-6);

        // Step 3: scheduled keyframe (3 % 3 == 0) -> returns None for full refresh!
        assert!(cache.select_active_tokens(&x1, n, seq_len, dim, &cfg).is_none());
        assert_eq!(cache.total_tokens_processed, n * seq_len + 2 * (n * 4));
        assert_eq!(cache.total_tokens_possible, 3 * (n * seq_len));
    }
}
