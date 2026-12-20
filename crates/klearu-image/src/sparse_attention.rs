//! Sparse self-attention kernels for `klearu-image`:
//!
//! 1. **2D Block-Sparse Attention** ([`BlockSparse2dConfig`], [`BlockSparse2dLayout`],
//!    [`block_sparse_2d_forward`], [`block_sparse_2d_backward`]):
//!    Structured sparsity for causal and hybrid `[text_prefix | 2D image grid]`
//!    sequences scaling cleanly to `32×32 = 1024` and `64×64 = 4096` grids.
//!    Every query attends to the pinned text prefix (`0..text_len`, causal inside
//!    text, full prefix for image tokens), and every image query `(r, c)` attends
//!    to its 2D local Chebyshev window (`|r' - r| <= R && |c' - c| <= R`) plus
//!    strided axial anchors (`r' % stride == 0 || c' % stride == 0`), respecting
//!    causality when `causal == true` or full bidirectional image attention when
//!    `causal == false`. Layouts and spatial query tiles are precomputed ONCE per
//!    sequence geometry and executed via Rayon-parallel tiled BLAS micro-GEMMs.
//!
//! 2. **Causal LSH-Routed Sparse Attention** ([`SparseAttnConfig`],
//!    [`sparse_attention_forward`], [`sparse_attention_backward`]):
//!    Batched BLAS random-projection hashing (`Q @ R^T`, `K @ R^T`) packed into
//!    `u64` codes, causal step-by-step FIFO insertion (so future keys never evict
//!    past keys), pinned text-prefix / sink tokens (eliminating prompt amnesia),
//!    generation-stamped collision counting (zero per-query `HashMap` allocations),
//!    `max_candidates` truncation ranked by multi-table collision count, and
//!    Rayon head-parallel forward and backward passes.
//!
//! 3. **Multi-Scale 2D HSS Attention** ([`Hss2dConfig`], [`Hss2dPlan`],
//!    [`hss_2d_attention_forward`], [`hss_2d_attention_forward_with_plan`]):
//!    Hierarchical Semiseparable (local-exact + mass-weighted far-field pooled)
//!    attention over `[text_prefix | h_grid × w_grid]`. Every visual tile attends
//!    at full resolution to pinned text tokens and its local 2D Chebyshev tile
//!    neighborhood, and represents every far-field tile by its mean `(K̄_b, V̄_b)`
//!    with exact additive log-multiplicity bias `+ln(m_b)` in the softmax logits.

use std::sync::Arc;

use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use klearu_core::config::HashFunctionType;
use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_atrans_b, sgemm_row_major};
use rayon::prelude::*;

use crate::error::{ImageGenError, Result};
use crate::model::{
    apply_rope_pairs_inplace, ImageBlock, ImageTransformer, ImageTransformerConfig, LinearNoBias,
    RmsNorm, RopeState,
};

// ============================================================================
// Shared head-layout & deterministic PRNG helpers
// ============================================================================

#[inline]
fn extract_head(x: &[f32], n: usize, d: usize, dh: usize, hi: usize, out: &mut [f32]) {
    let h_off = hi * dh;
    for t in 0..n {
        out[t * dh..(t + 1) * dh].copy_from_slice(&x[t * d + h_off..t * d + h_off + dh]);
    }
}

#[inline]
fn scatter_head(src: &[f32], n: usize, d: usize, dh: usize, hi: usize, out: &mut [f32]) {
    let h_off = hi * dh;
    for t in 0..n {
        out[t * d + h_off..t * d + h_off + dh].copy_from_slice(&src[t * dh..(t + 1) * dh]);
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic Box-Muller pair of standard normal floats `N(0, 1)`.
#[inline]
fn next_gaussian_pair(state: &mut u64) -> (f32, f32) {
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
    let u1 = ((splitmix64(state) >> 11) as f64 + 0.5) * INV_2_53;
    let u2 = ((splitmix64(state) >> 11) as f64) * INV_2_53;
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

// ============================================================================
// 1. 2D Block-Sparse Attention
// ============================================================================

/// Configuration for structured 2D block-sparse attention over
/// `[text_prefix (0..text_len) | 2D image grid (h_grid × w_grid)]` sequences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSparse2dConfig {
    /// Length of the pinned text prefix `0..text_len`.
    pub text_len: usize,
    /// Image token grid height (rows).
    pub h_grid: usize,
    /// Image token grid width (columns).
    pub w_grid: usize,
    /// 2D Chebyshev local window radius:
    /// image query `(r, c)` attends to all `(r', c')` with
    /// `|r' - r| <= window_radius && |c' - c| <= window_radius`.
    pub window_radius: usize,
    /// Strided axial anchor period: image query also attends to all `(r', c')`
    /// where `r' % stride == 0 || c' % stride == 0`. Set `0` to disable anchors.
    pub stride: usize,
    /// If `true`, image tokens obey causal masking (`kj <= qi`).
    /// If `false`, image tokens attend bidirectionally across the 2D grid
    /// (hybrid causal-text + bidirectional-image; pure bidirectional when `text_len == 0`).
    pub causal: bool,
}

impl Default for BlockSparse2dConfig {
    fn default() -> Self {
        Self {
            text_len: 64,
            h_grid: 16,
            w_grid: 16,
            window_radius: 3,
            stride: 4,
            causal: true,
        }
    }
}

impl BlockSparse2dConfig {
    /// Convenience constructor matching an `ImageTransformerConfig`'s 2D grid.
    pub fn from_model_cfg(
        cfg: &ImageTransformerConfig,
        text_len: usize,
        window_radius: usize,
        stride: usize,
        causal: bool,
    ) -> Self {
        Self {
            text_len,
            h_grid: cfg.image_grid_h,
            w_grid: cfg.image_grid_w,
            window_radius,
            stride,
            causal,
        }
    }
}

/// One spatial/sequential query tile sharing a compact union of candidate keys
/// for tiled BLAS micro-GEMM execution.
#[derive(Debug, Clone)]
struct BlockSparse2dTile {
    /// Sequence indices of queries owned by this tile (disjoint partition of `0..n`).
    queries: Vec<usize>,
    /// Sorted, deduplicated union of candidate keys across `queries`.
    union_keys: Vec<usize>,
    /// CSR offsets into `local_pos`, length `queries.len() + 1`.
    local_pos_offsets: Vec<usize>,
    /// For each query `a` in `queries`, indices into `union_keys` corresponding
    /// 1-to-1 with `layout.candidates_for(queries[a])`.
    local_pos: Vec<u32>,
}

/// Precomputed 2D block-sparse sparsity layout for a given `(n, BlockSparse2dConfig)`.
///
/// Build once per sequence geometry and reuse across all transformer layers and
/// all attention heads.
#[derive(Debug, Clone)]
pub struct BlockSparse2dLayout {
    pub n: usize,
    pub config: BlockSparse2dConfig,
    /// CSR row offsets into `col_indices`, length `n + 1`.
    pub row_offsets: Vec<usize>,
    /// Flat sorted candidate key indices per query.
    pub col_indices: Vec<usize>,
    tiles: Vec<BlockSparse2dTile>,
    max_tile_q: usize,
    max_tile_u: usize,
}

impl BlockSparse2dLayout {
    /// Precompute per-query candidate lists and spatial BLAS tiles once.
    pub fn build(n: usize, cfg: &BlockSparse2dConfig) -> Self {
        if n == 0 {
            return Self {
                n: 0,
                config: cfg.clone(),
                row_offsets: vec![0],
                col_indices: Vec::new(),
                tiles: Vec::new(),
                max_tile_q: 0,
                max_tile_u: 0,
            };
        }

        let eff_text = cfg.text_len.min(n);
        let img_start = eff_text;
        let has_grid = cfg.h_grid > 0 && cfg.w_grid > 0;
        let grid_total = if has_grid {
            cfg.h_grid.saturating_mul(cfg.w_grid)
        } else {
            0
        };
        let img_count = grid_total.min(n - img_start);
        let img_end = img_start + img_count;

        // Precompute sorted strided axial anchor indices inside the image grid once.
        let mut anchor_img_keys = Vec::new();
        if has_grid && cfg.stride > 0 && img_count > 0 {
            for idx in 0..img_count {
                let r = idx / cfg.w_grid;
                let c = idx % cfg.w_grid;
                if r % cfg.stride == 0 || c % cfg.stride == 0 {
                    anchor_img_keys.push(img_start + idx);
                }
            }
        }

        // Build exact CSR candidate lists per query using generation-stamped dedup.
        let mut row_offsets = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        row_offsets.push(0);

        let mut seen = vec![0u32; n];
        let mut stamp = 0u32;
        let mut row_buf = Vec::new();

        for qi in 0..n {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen.fill(0);
                stamp = 1;
            }
            row_buf.clear();

            if qi < eff_text {
                // Text prefix query: causal inside text `0..=qi`.
                row_buf.extend(0..=qi);
            } else if qi < img_end {
                // Image grid query `(r, c)`.
                let idx = qi - img_start;
                let r = idx / cfg.w_grid;
                let c = idx % cfg.w_grid;
                let max_kj = if cfg.causal { qi } else { img_end - 1 };

                // 1. Pinned full text prefix `0..eff_text`.
                for kj in 0..eff_text {
                    seen[kj] = stamp;
                    row_buf.push(kj);
                }

                // 2. 2D local Chebyshev window around `(r, c)`.
                let r_lo = r.saturating_sub(cfg.window_radius);
                let r_hi = r.saturating_add(cfg.window_radius).min(cfg.h_grid - 1);
                let c_lo = c.saturating_sub(cfg.window_radius);
                let c_hi = c.saturating_add(cfg.window_radius).min(cfg.w_grid - 1);
                for rp in r_lo..=r_hi {
                    let row_base = img_start + rp * cfg.w_grid;
                    for cp in c_lo..=c_hi {
                        let kj = row_base + cp;
                        if kj < img_end && kj <= max_kj && seen[kj] != stamp {
                            seen[kj] = stamp;
                            row_buf.push(kj);
                        }
                    }
                }

                // 3. Strided axial anchors (`r' % stride == 0 || c' % stride == 0`).
                for &kj in &anchor_img_keys {
                    if kj > max_kj {
                        break;
                    }
                    if seen[kj] != stamp {
                        seen[kj] = stamp;
                        row_buf.push(kj);
                    }
                }

                // Defensive self-inclusion (already covered by window since radius >= 0).
                if seen[qi] != stamp {
                    seen[qi] = stamp;
                    row_buf.push(qi);
                }
                row_buf.sort_unstable();
            } else {
                // Trailing tokens after the image grid (e.g. EOS).
                for kj in 0..eff_text {
                    seen[kj] = stamp;
                    row_buf.push(kj);
                }
                if img_count > 0 {
                    let last_idx = img_count - 1;
                    let r = last_idx / cfg.w_grid;
                    let c = last_idx % cfg.w_grid;
                    let r_lo = r.saturating_sub(cfg.window_radius);
                    let r_hi = r.saturating_add(cfg.window_radius).min(cfg.h_grid - 1);
                    let c_lo = c.saturating_sub(cfg.window_radius);
                    let c_hi = c.saturating_add(cfg.window_radius).min(cfg.w_grid - 1);
                    for rp in r_lo..=r_hi {
                        let row_base = img_start + rp * cfg.w_grid;
                        for cp in c_lo..=c_hi {
                            let kj = row_base + cp;
                            if kj < img_end && seen[kj] != stamp {
                                seen[kj] = stamp;
                                row_buf.push(kj);
                            }
                        }
                    }
                    for &kj in &anchor_img_keys {
                        if seen[kj] != stamp {
                            seen[kj] = stamp;
                            row_buf.push(kj);
                        }
                    }
                }
                let trail_end = if cfg.causal { qi + 1 } else { n };
                for kj in img_end..trail_end {
                    if seen[kj] != stamp {
                        seen[kj] = stamp;
                        row_buf.push(kj);
                    }
                }
                row_buf.sort_unstable();
            }

            col_indices.extend_from_slice(&row_buf);
            row_offsets.push(col_indices.len());
        }

        // Group queries into spatial 2D tiles (4×4 image tiles, 16-token text/trailing tiles)
        // so forward and backward execute contiguous BLAS micro-GEMMs over each tile's key union.
        const SEQ_TILE: usize = 16;
        const IMG_TILE_H: usize = 4;
        const IMG_TILE_W: usize = 4;

        let mut tile_groups: Vec<Vec<usize>> = Vec::new();

        // Text prefix tiles.
        let mut t = 0;
        while t < eff_text {
            let end = (t + SEQ_TILE).min(eff_text);
            tile_groups.push((t..end).collect());
            t = end;
        }

        // Image 2D spatial tiles.
        if has_grid && img_count > 0 {
            let active_rows = img_count.div_ceil(cfg.w_grid);
            let mut br = 0;
            while br < active_rows {
                let r_end = (br + IMG_TILE_H).min(active_rows);
                let mut bc = 0;
                while bc < cfg.w_grid {
                    let c_end = (bc + IMG_TILE_W).min(cfg.w_grid);
                    let mut group = Vec::with_capacity((r_end - br) * (c_end - bc));
                    for r in br..r_end {
                        for c in bc..c_end {
                            let kj = img_start + r * cfg.w_grid + c;
                            if kj < img_end {
                                group.push(kj);
                            }
                        }
                    }
                    if !group.is_empty() {
                        tile_groups.push(group);
                    }
                    bc = c_end;
                }
                br = r_end;
            }
        }

        // Trailing token tiles.
        let mut tr = img_end;
        while tr < n {
            let end = (tr + SEQ_TILE).min(n);
            tile_groups.push((tr..end).collect());
            tr = end;
        }

        let mut key_to_pos = vec![0u32; n];
        let mut tiles = Vec::with_capacity(tile_groups.len());
        let mut max_tile_q = 0usize;
        let mut max_tile_u = 0usize;

        for queries in tile_groups {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen.fill(0);
                stamp = 1;
            }
            let mut union_keys = Vec::new();
            let mut total_local = 0usize;
            for &qi in &queries {
                let row = &col_indices[row_offsets[qi]..row_offsets[qi + 1]];
                total_local += row.len();
                for &kj in row {
                    if seen[kj] != stamp {
                        seen[kj] = stamp;
                        union_keys.push(kj);
                    }
                }
            }
            union_keys.sort_unstable();
            for (pos, &kj) in union_keys.iter().enumerate() {
                key_to_pos[kj] = pos as u32;
            }

            let mut local_pos_offsets = Vec::with_capacity(queries.len() + 1);
            let mut local_pos = Vec::with_capacity(total_local);
            local_pos_offsets.push(0);
            for &qi in &queries {
                let row = &col_indices[row_offsets[qi]..row_offsets[qi + 1]];
                for &kj in row {
                    local_pos.push(key_to_pos[kj]);
                }
                local_pos_offsets.push(local_pos.len());
            }

            max_tile_q = max_tile_q.max(queries.len());
            max_tile_u = max_tile_u.max(union_keys.len());
            tiles.push(BlockSparse2dTile {
                queries,
                union_keys,
                local_pos_offsets,
                local_pos,
            });
        }

        Self {
            n,
            config: cfg.clone(),
            row_offsets,
            col_indices,
            tiles,
            max_tile_q,
            max_tile_u,
        }
    }

    /// Sorted candidate key indices for query `qi`.
    #[inline]
    pub fn candidates_for(&self, qi: usize) -> &[usize] {
        &self.col_indices[self.row_offsets[qi]..self.row_offsets[qi + 1]]
    }

    /// Total number of attended `(query, key)` pairs across the sequence.
    #[inline]
    pub fn total_pairs(&self) -> usize {
        self.col_indices.len()
    }

    /// Number of spatial query tiles in the precomputed layout.
    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.tiles.len()
    }

    /// Fraction of the full `n × n` attention matrix evaluated.
    #[inline]
    pub fn density(&self) -> f32 {
        if self.n == 0 {
            0.0
        } else {
            self.col_indices.len() as f32 / (self.n * self.n) as f32
        }
    }
}

/// Output and backward cache for [`block_sparse_2d_forward`].
pub struct BlockSparse2dOut {
    /// `[n, hidden_size]` — attention output before O projection.
    pub out_pre_o: Vec<f32>,
    /// Shared precomputed 2D block-sparse layout.
    pub layout: Arc<BlockSparse2dLayout>,
    /// `[num_heads]` flat softmax weights aligned 1-to-1 with `layout.col_indices`.
    pub attn_weights_per_head: Vec<Vec<f32>>,
}

/// 2D block-sparse multi-head self-attention forward using a precomputed layout.
///
/// Parallelized across heads with Rayon; each spatial tile executes contiguous
/// BLAS `sgemm` contractions over its gathered key/value union while masking
/// softmax strictly to each query's exact candidate set.
pub fn block_sparse_2d_forward_with_layout(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    model_cfg: &ImageTransformerConfig,
    layout: &Arc<BlockSparse2dLayout>,
) -> BlockSparse2dOut {
    let d = model_cfg.hidden_size;
    let h = model_cfg.num_heads;
    let dh = model_cfg.head_dim();
    debug_assert_eq!(d, h * dh);
    debug_assert_eq!(layout.n, n);
    debug_assert_eq!(q.len(), n * d);
    debug_assert_eq!(k.len(), n * d);
    debug_assert_eq!(v.len(), n * d);

    if n == 0 {
        return BlockSparse2dOut {
            out_pre_o: Vec::new(),
            layout: Arc::clone(layout),
            attn_weights_per_head: vec![Vec::new(); h],
        };
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let total_pairs = layout.total_pairs();
    let max_q = layout.max_tile_q;
    let max_u = layout.max_tile_u;

    let per_head: Vec<(Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|hi| {
            let mut qh = vec![0.0_f32; n * dh];
            let mut kh = vec![0.0_f32; n * dh];
            let mut vh = vec![0.0_f32; n * dh];
            extract_head(q, n, d, dh, hi, &mut qh);
            extract_head(k, n, d, dh, hi, &mut kh);
            extract_head(v, n, d, dh, hi, &mut vh);

            let mut oh = vec![0.0_f32; n * dh];
            let mut head_weights = vec![0.0_f32; total_pairs];

            // Reusable per-head tile scratch buffers (zero per-tile heap allocations).
            let mut q_tile = vec![0.0_f32; max_q * dh];
            let mut k_union = vec![0.0_f32; max_u * dh];
            let mut v_union = vec![0.0_f32; max_u * dh];
            let mut s_tile = vec![0.0_f32; max_q * max_u];
            let mut p_tile = vec![0.0_f32; max_q * max_u];
            let mut o_tile = vec![0.0_f32; max_q * dh];

            for tile in &layout.tiles {
                let bq = tile.queries.len();
                let mu = tile.union_keys.len();
                if bq == 0 || mu == 0 {
                    continue;
                }

                let qt = &mut q_tile[..bq * dh];
                for (a, &qi) in tile.queries.iter().enumerate() {
                    qt[a * dh..(a + 1) * dh].copy_from_slice(&qh[qi * dh..(qi + 1) * dh]);
                }

                let ku = &mut k_union[..mu * dh];
                let vu = &mut v_union[..mu * dh];
                for (p, &kj) in tile.union_keys.iter().enumerate() {
                    ku[p * dh..(p + 1) * dh].copy_from_slice(&kh[kj * dh..(kj + 1) * dh]);
                    vu[p * dh..(p + 1) * dh].copy_from_slice(&vh[kj * dh..(kj + 1) * dh]);
                }

                // S_tile[bq, mu] = Q_tile[bq, dh] @ K_union[mu, dh]^T
                let st = &mut s_tile[..bq * mu];
                sgemm_a_btrans(bq, mu, dh, qt, ku, st);

                // Exact per-query masked softmax strictly over each query's candidate list.
                let pt = &mut p_tile[..bq * mu];
                pt.fill(0.0);
                for (a, &qi) in tile.queries.iter().enumerate() {
                    let r_start = layout.row_offsets[qi];
                    let r_end = layout.row_offsets[qi + 1];
                    let aw = &mut head_weights[r_start..r_end];
                    let lpos =
                        &tile.local_pos[tile.local_pos_offsets[a]..tile.local_pos_offsets[a + 1]];
                    debug_assert_eq!(aw.len(), lpos.len());

                    let s_row = &st[a * mu..(a + 1) * mu];
                    let p_row = &mut pt[a * mu..(a + 1) * mu];

                    let mut max_s = f32::NEG_INFINITY;
                    for &pos in lpos {
                        let v = s_row[pos as usize] * scale;
                        if v > max_s {
                            max_s = v;
                        }
                    }
                    let mut sum = 0.0_f32;
                    for (idx, &pos) in lpos.iter().enumerate() {
                        let e = (s_row[pos as usize] * scale - max_s).exp();
                        aw[idx] = e;
                        sum += e;
                    }
                    if sum > 0.0 {
                        let inv = 1.0 / sum;
                        for (idx, &pos) in lpos.iter().enumerate() {
                            let w = aw[idx] * inv;
                            aw[idx] = w;
                            p_row[pos as usize] = w;
                        }
                    }
                }

                // O_tile[bq, dh] = P_tile[bq, mu] @ V_union[mu, dh]
                let ot = &mut o_tile[..bq * dh];
                sgemm_row_major(bq, dh, mu, 1.0, pt, mu, vu, dh, 0.0, ot, dh);

                for (a, &qi) in tile.queries.iter().enumerate() {
                    oh[qi * dh..(qi + 1) * dh].copy_from_slice(&ot[a * dh..(a + 1) * dh]);
                }
            }

            (oh, head_weights)
        })
        .collect();

    let mut out_pre_o = vec![0.0_f32; n * d];
    let mut attn_weights_per_head = Vec::with_capacity(h);
    for (hi, (oh, hw)) in per_head.into_iter().enumerate() {
        scatter_head(&oh, n, d, dh, hi, &mut out_pre_o);
        attn_weights_per_head.push(hw);
    }

    BlockSparse2dOut {
        out_pre_o,
        layout: Arc::clone(layout),
        attn_weights_per_head,
    }
}

/// 2D block-sparse multi-head self-attention forward.
///
/// Builds the [`BlockSparse2dLayout`] once for all heads and delegates to
/// [`block_sparse_2d_forward_with_layout`]. For multi-layer transformers, prefer
/// calling [`BlockSparse2dLayout::build`] once per sequence and reusing the
/// `Arc<BlockSparse2dLayout>` across all layers.
pub fn block_sparse_2d_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    model_cfg: &ImageTransformerConfig,
    sparse_cfg: &BlockSparse2dConfig,
) -> BlockSparse2dOut {
    let layout = Arc::new(BlockSparse2dLayout::build(n, sparse_cfg));
    block_sparse_2d_forward_with_layout(q, k, v, n, model_cfg, &layout)
}

/// Exact backward pass for [`block_sparse_2d_forward`].
///
/// Parallelized across heads with Rayon using tiled BLAS micro-GEMMs.
/// Returns `(grad_q, grad_k, grad_v)`, each `[n, hidden_size]`.
pub fn block_sparse_2d_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cache: &BlockSparse2dOut,
    grad_out_pre_o: &[f32],
    n: usize,
    cfg: &ImageTransformerConfig,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = cfg.hidden_size;
    let h = cfg.num_heads;
    let dh = cfg.head_dim();
    debug_assert_eq!(d, h * dh);
    debug_assert_eq!(cache.layout.n, n);
    debug_assert_eq!(q.len(), n * d);
    debug_assert_eq!(k.len(), n * d);
    debug_assert_eq!(v.len(), n * d);
    debug_assert_eq!(grad_out_pre_o.len(), n * d);

    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let layout = &cache.layout;
    let max_q = layout.max_tile_q;
    let max_u = layout.max_tile_u;

    let per_head: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|hi| {
            let mut qh = vec![0.0_f32; n * dh];
            let mut kh = vec![0.0_f32; n * dh];
            let mut vh = vec![0.0_f32; n * dh];
            let mut gh = vec![0.0_f32; n * dh];
            extract_head(q, n, d, dh, hi, &mut qh);
            extract_head(k, n, d, dh, hi, &mut kh);
            extract_head(v, n, d, dh, hi, &mut vh);
            extract_head(grad_out_pre_o, n, d, dh, hi, &mut gh);

            let mut gqh = vec![0.0_f32; n * dh];
            let mut gkh = vec![0.0_f32; n * dh];
            let mut gvh = vec![0.0_f32; n * dh];
            let head_weights = &cache.attn_weights_per_head[hi];

            // Reusable per-head tile scratch buffers.
            let mut q_tile = vec![0.0_f32; max_q * dh];
            let mut g_tile = vec![0.0_f32; max_q * dh];
            let mut k_union = vec![0.0_f32; max_u * dh];
            let mut v_union = vec![0.0_f32; max_u * dh];
            let mut p_tile = vec![0.0_f32; max_q * max_u];
            let mut dp_tile = vec![0.0_f32; max_q * max_u];
            let mut ds_tile = vec![0.0_f32; max_q * max_u];
            let mut dq_tile = vec![0.0_f32; max_q * dh];
            let mut dk_union = vec![0.0_f32; max_u * dh];
            let mut dv_union = vec![0.0_f32; max_u * dh];

            for tile in &layout.tiles {
                let bq = tile.queries.len();
                let mu = tile.union_keys.len();
                if bq == 0 || mu == 0 {
                    continue;
                }

                let qt = &mut q_tile[..bq * dh];
                let gt = &mut g_tile[..bq * dh];
                for (a, &qi) in tile.queries.iter().enumerate() {
                    qt[a * dh..(a + 1) * dh].copy_from_slice(&qh[qi * dh..(qi + 1) * dh]);
                    gt[a * dh..(a + 1) * dh].copy_from_slice(&gh[qi * dh..(qi + 1) * dh]);
                }

                let ku = &mut k_union[..mu * dh];
                let vu = &mut v_union[..mu * dh];
                for (p, &kj) in tile.union_keys.iter().enumerate() {
                    ku[p * dh..(p + 1) * dh].copy_from_slice(&kh[kj * dh..(kj + 1) * dh]);
                    vu[p * dh..(p + 1) * dh].copy_from_slice(&vh[kj * dh..(kj + 1) * dh]);
                }

                // Reconstruct sparse tile weights P_tile[bq, mu].
                let pt = &mut p_tile[..bq * mu];
                pt.fill(0.0);
                for (a, &qi) in tile.queries.iter().enumerate() {
                    let aw = &head_weights[layout.row_offsets[qi]..layout.row_offsets[qi + 1]];
                    let lpos =
                        &tile.local_pos[tile.local_pos_offsets[a]..tile.local_pos_offsets[a + 1]];
                    let p_row = &mut pt[a * mu..(a + 1) * mu];
                    for (idx, &pos) in lpos.iter().enumerate() {
                        p_row[pos as usize] = aw[idx];
                    }
                }

                // dV_union[mu, dh] = P_tile^T[mu, bq] @ G_tile[bq, dh]
                let dvu = &mut dv_union[..mu * dh];
                sgemm_atrans_b(mu, dh, bq, 1.0, pt, gt, 0.0, dvu);
                for (p, &kj) in tile.union_keys.iter().enumerate() {
                    let dst = &mut gvh[kj * dh..(kj + 1) * dh];
                    let src = &dvu[p * dh..(p + 1) * dh];
                    for di in 0..dh {
                        dst[di] += src[di];
                    }
                }

                // dP_tile[bq, mu] = G_tile[bq, dh] @ V_union[mu, dh]^T
                let dpt = &mut dp_tile[..bq * mu];
                sgemm_a_btrans(bq, mu, dh, gt, vu, dpt);

                // Softmax backward restricted to exact per-query candidate sets.
                let dst_scores = &mut ds_tile[..bq * mu];
                dst_scores.fill(0.0);
                for (a, &qi) in tile.queries.iter().enumerate() {
                    let aw = &head_weights[layout.row_offsets[qi]..layout.row_offsets[qi + 1]];
                    let lpos =
                        &tile.local_pos[tile.local_pos_offsets[a]..tile.local_pos_offsets[a + 1]];
                    let dp_row = &dpt[a * mu..(a + 1) * mu];
                    let ds_row = &mut dst_scores[a * mu..(a + 1) * mu];

                    let mut row_dot = 0.0_f32;
                    for (idx, &pos) in lpos.iter().enumerate() {
                        row_dot += aw[idx] * dp_row[pos as usize];
                    }
                    for (idx, &pos) in lpos.iter().enumerate() {
                        ds_row[pos as usize] = aw[idx] * (dp_row[pos as usize] - row_dot) * scale;
                    }
                }

                // dQ_tile[bq, dh] = dS_tile[bq, mu] @ K_union[mu, dh]
                let dqt = &mut dq_tile[..bq * dh];
                sgemm_row_major(bq, dh, mu, 1.0, dst_scores, mu, ku, dh, 0.0, dqt, dh);
                for (a, &qi) in tile.queries.iter().enumerate() {
                    gqh[qi * dh..(qi + 1) * dh].copy_from_slice(&dqt[a * dh..(a + 1) * dh]);
                }

                // dK_union[mu, dh] = dS_tile^T[mu, bq] @ Q_tile[bq, dh]
                let dku = &mut dk_union[..mu * dh];
                sgemm_atrans_b(mu, dh, bq, 1.0, dst_scores, qt, 0.0, dku);
                for (p, &kj) in tile.union_keys.iter().enumerate() {
                    let dst = &mut gkh[kj * dh..(kj + 1) * dh];
                    let src = &dku[p * dh..(p + 1) * dh];
                    for di in 0..dh {
                        dst[di] += src[di];
                    }
                }
            }

            (gqh, gkh, gvh)
        })
        .collect();

    let mut grad_q = vec![0.0_f32; n * d];
    let mut grad_k = vec![0.0_f32; n * d];
    let mut grad_v = vec![0.0_f32; n * d];
    for (hi, (gqh, gkh, gvh)) in per_head.iter().enumerate() {
        scatter_head(gqh, n, d, dh, hi, &mut grad_q);
        scatter_head(gkh, n, d, dh, hi, &mut grad_k);
        scatter_head(gvh, n, d, dh, hi, &mut grad_v);
    }
    (grad_q, grad_k, grad_v)
}

// ============================================================================
// 2. Causal LSH-Routed Sparse Attention (Batched BLAS Random-Projection Hash)
// ============================================================================

/// Configuration knobs for LSH-routed sparse attention.
#[derive(Debug, Clone)]
pub struct SparseAttnConfig {
    pub hash_function: HashFunctionType,
    pub num_hashes: usize,
    pub num_tables: usize,
    pub bucket_capacity: usize,
    /// Number of prefix / attention-sink tokens `0..pinned_prefix` always pinned
    /// into every causal query's candidate set so FIFO eviction can never drop
    /// the prompt prefix.
    pub pinned_prefix: usize,
    /// Maximum kept candidates per query (0 = uncapped). Mandatory tokens
    /// (`0..pinned_prefix.min(qi + 1)` and self `qi`) are always retained; the
    /// remaining budget is filled with the highest multi-table collision hits.
    pub max_candidates: usize,
    /// Random seed for the hash projections.
    pub seed: u64,
}

impl Default for SparseAttnConfig {
    fn default() -> Self {
        Self {
            hash_function: HashFunctionType::SimHash,
            num_hashes: 6,        // 2^6 = 64 buckets per table
            num_tables: 8,        // recall × tables
            bucket_capacity: 64,
            pinned_prefix: 4,     // attention sinks pinned by default
            max_candidates: 64,   // cap candidates by highest collision count
            seed: 0xa7c12b30_c4decafb,
        }
    }
}

impl SparseAttnConfig {
    pub fn with_pinned_prefix(mut self, pinned_prefix: usize) -> Self {
        self.pinned_prefix = pinned_prefix;
        self
    }

    pub fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }
}

/// Per-attention-call output of the LSH sparse SDPA. Returns the same shape
/// as `attention_out_pre_oproj` from the dense path so callers can drop it in
/// identically, plus per-head sorted candidate sets and softmax weights for
/// backward reuse.
pub struct SparseAttnOut {
    /// `[n_tokens, hidden_size]` — output before O projection.
    pub out_pre_o: Vec<f32>,
    /// `[num_heads][n_tokens]` — sorted kept key indices per head and query.
    pub candidates: Vec<Vec<Vec<usize>>>,
    /// `[num_heads][n_tokens]` — softmax weights aligned with `candidates`.
    pub attn_weights_per_head: Vec<Vec<Vec<f32>>>,
}

/// Cache-friendly causal FIFO hash tables per head.
enum CausalFifoTables {
    Flat {
        num_buckets: usize,
        cap: usize,
        data: Vec<u32>,
        len: Vec<u32>,
        head: Vec<u32>,
    },
    Lazy {
        num_buckets: usize,
        cap: usize,
        data: Vec<Vec<u32>>,
        head: Vec<u32>,
    },
}

impl CausalFifoTables {
    fn new(num_tables: usize, num_buckets: usize, cap: usize) -> Self {
        const FLAT_MAX_ELEMS: usize = 262_144; // 1 MiB per head
        let slots = num_tables.saturating_mul(num_buckets);
        let flat_elems = slots.saturating_mul(cap);
        if flat_elems <= FLAT_MAX_ELEMS {
            Self::Flat {
                num_buckets,
                cap,
                data: vec![0u32; flat_elems],
                len: vec![0u32; slots],
                head: vec![0u32; slots],
            }
        } else {
            Self::Lazy {
                num_buckets,
                cap,
                data: vec![Vec::new(); slots],
                head: vec![0u32; slots],
            }
        }
    }

    #[inline]
    fn insert(&mut self, table: usize, bucket: usize, key_id: u32) {
        match self {
            Self::Flat {
                num_buckets,
                cap,
                data,
                len,
                head,
            } => {
                let slot = table * *num_buckets + bucket;
                let c = *cap;
                let h = head[slot] as usize;
                data[slot * c + h] = key_id;
                head[slot] = if h + 1 == c { 0 } else { (h + 1) as u32 };
                if (len[slot] as usize) < c {
                    len[slot] += 1;
                }
            }
            Self::Lazy {
                num_buckets,
                cap,
                data,
                head,
            } => {
                let slot = table * *num_buckets + bucket;
                let buf = &mut data[slot];
                let c = *cap;
                if buf.len() < c {
                    buf.push(key_id);
                } else {
                    let h = head[slot] as usize;
                    buf[h] = key_id;
                    head[slot] = if h + 1 == c { 0 } else { (h + 1) as u32 };
                }
            }
        }
    }

    #[inline]
    fn bucket_slice(&self, table: usize, bucket: usize) -> &[u32] {
        match self {
            Self::Flat {
                num_buckets,
                cap,
                data,
                len,
                ..
            } => {
                let slot = table * *num_buckets + bucket;
                let base = slot * *cap;
                &data[base..base + len[slot] as usize]
            }
            Self::Lazy {
                num_buckets, data, ..
            } => &data[table * *num_buckets + bucket],
        }
    }
}

/// Fold a `u64` hash code down into `0..num_buckets` (`num_buckets` is power of 2).
#[inline]
fn code_to_bucket(code: u64, bucket_mask: usize, hash_bits: usize) -> usize {
    if hash_bits <= 16 {
        (code as usize) & bucket_mask
    } else {
        let folded = code ^ (code >> 16) ^ (code >> 32) ^ (code >> 48);
        (folded as usize) & bucket_mask
    }
}

/// Compute batched BLAS signed random-projection `u64` hash codes for all tokens
/// in one head: `proj[n, total_proj] = X[n, dh] @ R[total_proj, dh]^T`, then
/// pack `hash_bits` signs per table into `codes[n * num_tables]`.
fn compute_blas_hash_codes(
    qh: &[f32],
    kh: &[f32],
    n: usize,
    dh: usize,
    num_tables: usize,
    hash_bits: usize,
    seed: u64,
) -> (Vec<u64>, Vec<u64>) {
    let total_proj = num_tables * hash_bits;
    if total_proj == 0 || n == 0 {
        return (vec![0u64; n * num_tables], vec![0u64; n * num_tables]);
    }

    // Generate Gaussian random hyperplanes R[total_proj, dh] deterministically.
    let mut rng_state = seed;
    let total_r = total_proj * dh;
    let mut r_mat = vec![0.0_f32; total_r];
    let mut i = 0;
    while i + 1 < total_r {
        let (g0, g1) = next_gaussian_pair(&mut rng_state);
        r_mat[i] = g0;
        r_mat[i + 1] = g1;
        i += 2;
    }
    if i < total_r {
        r_mat[i] = next_gaussian_pair(&mut rng_state).0;
    }

    // Two batched BLAS SGEMMs replace all scalar branchy SimHash loops.
    let mut q_proj = vec![0.0_f32; n * total_proj];
    let mut k_proj = vec![0.0_f32; n * total_proj];
    sgemm_a_btrans(n, total_proj, dh, qh, &r_mat, &mut q_proj);
    sgemm_a_btrans(n, total_proj, dh, kh, &r_mat, &mut k_proj);

    // Branchless sign packing into `u64` codes per (token, table).
    let mut q_codes = vec![0u64; n * num_tables];
    let mut k_codes = vec![0u64; n * num_tables];
    for t in 0..n {
        let proj_t = t * total_proj;
        let code_t = t * num_tables;
        for tb in 0..num_tables {
            let base = proj_t + tb * hash_bits;
            let mut qc = 0u64;
            let mut kc = 0u64;
            for b in 0..hash_bits {
                qc |= ((q_proj[base + b] >= 0.0) as u64) << b;
                kc |= ((k_proj[base + b] >= 0.0) as u64) << b;
            }
            q_codes[code_t + tb] = qc;
            k_codes[code_t + tb] = kc;
        }
    }

    (q_codes, k_codes)
}

/// LSH-routed multi-head causal self-attention forward.
///
/// - Batched BLAS random-projection hashing (`Q @ R^T`, `K @ R^T`) packed into `u64`.
/// - Strictly causal step-by-step FIFO insertion (`insert(qi); query(qi);`) so
///   future keys never evict past keys.
/// - Always pins `0..pinned_prefix.min(qi + 1)` and self `qi` into every query's
///   candidate set (eliminating prompt amnesia).
/// - Uses a fixed generation-stamped counter scratch array (zero per-query `HashMap`s)
///   and caps candidates at `max_candidates` by highest multi-table hit count.
/// - Parallelized across all heads via Rayon.
pub fn sparse_attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    model_cfg: &ImageTransformerConfig,
    sparse_cfg: &SparseAttnConfig,
) -> SparseAttnOut {
    let d = model_cfg.hidden_size;
    let h = model_cfg.num_heads;
    let dh = model_cfg.head_dim();
    debug_assert_eq!(d, h * dh);
    debug_assert_eq!(q.len(), n * d);
    debug_assert_eq!(k.len(), n * d);
    debug_assert_eq!(v.len(), n * d);

    if n == 0 {
        return SparseAttnOut {
            out_pre_o: Vec::new(),
            candidates: vec![Vec::new(); h],
            attn_weights_per_head: vec![Vec::new(); h],
        };
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let num_tables = sparse_cfg.num_tables;
    let hash_bits = sparse_cfg.num_hashes.min(64);
    let bucket_bits = hash_bits.min(16);
    let num_buckets = 1usize << bucket_bits;
    let bucket_mask = num_buckets - 1;
    let bucket_cap = sparse_cfg.bucket_capacity.max(1);
    let pinned_prefix = sparse_cfg.pinned_prefix;
    let max_candidates = sparse_cfg.max_candidates;

    let per_head: Vec<(Vec<f32>, Vec<Vec<usize>>, Vec<Vec<f32>>)> = (0..h)
        .into_par_iter()
        .map(|hi| {
            // Contiguous head-major Q, K, V for cache-friendly BLAS & scoring.
            let mut qh = vec![0.0_f32; n * dh];
            let mut kh = vec![0.0_f32; n * dh];
            let mut vh = vec![0.0_f32; n * dh];
            extract_head(q, n, d, dh, hi, &mut qh);
            extract_head(k, n, d, dh, hi, &mut kh);
            extract_head(v, n, d, dh, hi, &mut vh);

            let head_seed = sparse_cfg
                .seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((hi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));

            let (q_codes, k_codes) =
                compute_blas_hash_codes(&qh, &kh, n, dh, num_tables, hash_bits, head_seed);

            let mut tables = CausalFifoTables::new(num_tables, num_buckets, bucket_cap);

            // Fixed generation-stamped scratch arrays (zero per-query HashMap allocs).
            let mut counts = vec![0u16; n];
            let mut gen = vec![0u32; n];
            let mut cur_gen = 0u32;
            let mut touched: Vec<usize> =
                Vec::with_capacity(n.min(num_tables.saturating_mul(bucket_cap)));

            let mut oh = vec![0.0_f32; n * dh];
            let mut head_cands: Vec<Vec<usize>> = Vec::with_capacity(n);
            let mut head_weights: Vec<Vec<f32>> = Vec::with_capacity(n);

            // Causal step-by-step loop: insert(qi) BEFORE query(qi).
            for qi in 0..n {
                let code_off = qi * num_tables;

                // 1. Insert key `qi` causally into every table's FIFO bucket.
                for tb in 0..num_tables {
                    let b = code_to_bucket(k_codes[code_off + tb], bucket_mask, hash_bits);
                    tables.insert(tb, b, qi as u32);
                }

                // 2. Query every table and accumulate multi-table collision counts.
                cur_gen = cur_gen.wrapping_add(1);
                if cur_gen == 0 {
                    gen.fill(0);
                    cur_gen = 1;
                }
                touched.clear();
                for tb in 0..num_tables {
                    let b = code_to_bucket(q_codes[code_off + tb], bucket_mask, hash_bits);
                    for &kj_u32 in tables.bucket_slice(tb, b) {
                        let kj = kj_u32 as usize;
                        debug_assert!(kj <= qi);
                        if gen[kj] != cur_gen {
                            gen[kj] = cur_gen;
                            counts[kj] = 1;
                            touched.push(kj);
                        } else {
                            counts[kj] = counts[kj].saturating_add(1);
                        }
                    }
                }

                // 3. Pin prefix/sink tokens `0..pin_end` + self `qi`; fill remaining
                //    `max_candidates` budget with highest collision-count hits.
                let pin_end = pinned_prefix.min(qi + 1);
                let has_extra_self = qi >= pin_end;
                let mandatory = pin_end + usize::from(has_extra_self);

                touched.retain(|&kj| kj >= pin_end && kj != qi);

                if max_candidates > 0 {
                    let extra_budget = max_candidates.saturating_sub(mandatory);
                    if touched.len() > extra_budget {
                        if extra_budget == 0 {
                            touched.clear();
                        } else {
                            touched.select_nth_unstable_by(extra_budget - 1, |&a, &b| {
                                counts[b].cmp(&counts[a]).then_with(|| b.cmp(&a))
                            });
                            touched.truncate(extra_budget);
                        }
                    }
                }

                let mut keep = Vec::with_capacity(mandatory + touched.len());
                keep.extend(0..pin_end);
                keep.extend_from_slice(&touched);
                if has_extra_self {
                    keep.push(qi);
                }
                keep.sort_unstable();

                // 4. Score kept candidates with scaled dot product.
                let q_row = &qh[qi * dh..(qi + 1) * dh];
                let m = keep.len();
                let mut scores = vec![0.0_f32; m];
                let mut max_s = f32::NEG_INFINITY;
                for (idx, &kj) in keep.iter().enumerate() {
                    let k_row = &kh[kj * dh..(kj + 1) * dh];
                    let mut s = 0.0_f32;
                    for di in 0..dh {
                        s += q_row[di] * k_row[di];
                    }
                    let scaled = s * scale;
                    scores[idx] = scaled;
                    if scaled > max_s {
                        max_s = scaled;
                    }
                }

                // 5. Softmax across kept candidates.
                let mut sum = 0.0_f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for s in scores.iter_mut() {
                        *s *= inv;
                    }
                }

                // 6. Weighted sum of V across kept candidates.
                let out_row = &mut oh[qi * dh..(qi + 1) * dh];
                for (idx, &kj) in keep.iter().enumerate() {
                    let w = scores[idx];
                    if w == 0.0 {
                        continue;
                    }
                    let v_row = &vh[kj * dh..(kj + 1) * dh];
                    for di in 0..dh {
                        out_row[di] += w * v_row[di];
                    }
                }

                head_weights.push(scores);
                head_cands.push(keep);
            }

            (oh, head_cands, head_weights)
        })
        .collect();

    let mut out_pre_o = vec![0.0_f32; n * d];
    let mut all_cands = Vec::with_capacity(h);
    let mut all_weights = Vec::with_capacity(h);
    for (hi, (oh, hc, hw)) in per_head.into_iter().enumerate() {
        scatter_head(&oh, n, d, dh, hi, &mut out_pre_o);
        all_cands.push(hc);
        all_weights.push(hw);
    }

    SparseAttnOut {
        out_pre_o,
        candidates: all_cands,
        attn_weights_per_head: all_weights,
    }
}

/// SDPA backward over the cached LSH candidate sets (parallelized across heads
/// with Rayon).
///
/// Straight-through approximation: unselected positions contribute zero weight
/// and therefore zero gradient; exact with respect to the fixed candidate graph.
/// Returns `(grad_q, grad_k, grad_v)`, each `[n, hidden_size]`.
pub fn sparse_attention_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cache: &SparseAttnOut,
    grad_out_pre_o: &[f32],
    n: usize,
    cfg: &ImageTransformerConfig,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = cfg.hidden_size;
    let h = cfg.num_heads;
    let dh = cfg.head_dim();
    debug_assert_eq!(d, h * dh);

    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();

    let per_head: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|hi| {
            let mut qh = vec![0.0_f32; n * dh];
            let mut kh = vec![0.0_f32; n * dh];
            let mut vh = vec![0.0_f32; n * dh];
            let mut gh = vec![0.0_f32; n * dh];
            extract_head(q, n, d, dh, hi, &mut qh);
            extract_head(k, n, d, dh, hi, &mut kh);
            extract_head(v, n, d, dh, hi, &mut vh);
            extract_head(grad_out_pre_o, n, d, dh, hi, &mut gh);

            let mut gqh = vec![0.0_f32; n * dh];
            let mut gkh = vec![0.0_f32; n * dh];
            let mut gvh = vec![0.0_f32; n * dh];
            let mut grad_attn = Vec::new();

            let head_cands = &cache.candidates[hi];
            let head_weights = &cache.attn_weights_per_head[hi];

            for qi in 0..n {
                let kept = &head_cands[qi];
                let aw = &head_weights[qi];
                debug_assert_eq!(kept.len(), aw.len());

                let g_row = &gh[qi * dh..(qi + 1) * dh];
                grad_attn.clear();
                grad_attn.reserve(kept.len());

                let mut row_dot = 0.0_f32;
                for (idx, &kj) in kept.iter().enumerate() {
                    let v_row = &vh[kj * dh..(kj + 1) * dh];
                    let mut s = 0.0_f32;
                    for di in 0..dh {
                        s += g_row[di] * v_row[di];
                    }
                    grad_attn.push(s);
                    row_dot += aw[idx] * s;

                    let w = aw[idx];
                    if w != 0.0 {
                        let gv_row = &mut gvh[kj * dh..(kj + 1) * dh];
                        for di in 0..dh {
                            gv_row[di] += w * g_row[di];
                        }
                    }
                }

                let q_row = &qh[qi * dh..(qi + 1) * dh];
                let gq_row = &mut gqh[qi * dh..(qi + 1) * dh];
                for (idx, &kj) in kept.iter().enumerate() {
                    let scaled = aw[idx] * (grad_attn[idx] - row_dot) * scale;
                    if scaled == 0.0 {
                        continue;
                    }
                    let k_row = &kh[kj * dh..(kj + 1) * dh];
                    let gk_row = &mut gkh[kj * dh..(kj + 1) * dh];
                    for di in 0..dh {
                        gq_row[di] += scaled * k_row[di];
                        gk_row[di] += scaled * q_row[di];
                    }
                }
            }

            (gqh, gkh, gvh)
        })
        .collect();

    let mut grad_q = vec![0.0_f32; n * d];
    let mut grad_k = vec![0.0_f32; n * d];
    let mut grad_v = vec![0.0_f32; n * d];
    for (hi, (gqh, gkh, gvh)) in per_head.iter().enumerate() {
        scatter_head(gqh, n, d, dh, hi, &mut grad_q);
        scatter_head(gkh, n, d, dh, hi, &mut grad_k);
        scatter_head(gvh, n, d, dh, hi, &mut grad_v);
    }

    (grad_q, grad_k, grad_v)
}

// ============================================================================
// Drop-in inference forward: uses the dense ImageTransformer's weights with
// sparse attention (either LSH-routed or 2D block-sparse).
// ============================================================================

fn linear_forward_local(w: &LinearNoBias, x: &[f32], n: usize, y: &mut [f32]) {
    sgemm_a_btrans(n, w.out_features, w.in_features, x, &w.weight, y);
}

fn rms_norm_inplace(x: &mut [f32], norm: &RmsNorm, n: usize) {
    let d = norm.gamma.len();
    for t in 0..n {
        let row = &mut x[t * d..(t + 1) * d];
        let mut s = 0.0_f64;
        for &v in row.iter() {
            s += (v as f64) * (v as f64);
        }
        let inv = ((s / d as f64) + norm.eps as f64).sqrt().recip() as f32;
        for (xi, &g) in row.iter_mut().zip(norm.gamma.iter()) {
            *xi = *xi * inv * g;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn block_forward_with_sdpa<F>(
    blk: &ImageBlock,
    x: &[f32],
    n: usize,
    cfg: &ImageTransformerConfig,
    rope_cs: Option<&(Vec<f32>, Vec<f32>)>,
    sdpa: F,
) -> Vec<f32>
where
    F: FnOnce(&[f32], &[f32], &[f32]) -> Vec<f32>,
{
    let d = cfg.hidden_size;
    let mp = cfg.mlp_intermediate;

    let mut xn1 = x.to_vec();
    rms_norm_inplace(&mut xn1, &blk.norm_attn, n);

    let mut q = vec![0.0_f32; n * d];
    let mut k = vec![0.0_f32; n * d];
    let mut v = vec![0.0_f32; n * d];
    linear_forward_local(&blk.q_proj, &xn1, n, &mut q);
    linear_forward_local(&blk.k_proj, &xn1, n, &mut k);
    linear_forward_local(&blk.v_proj, &xn1, n, &mut v);
    if let Some((cos, sin)) = rope_cs {
        apply_rope_pairs_inplace(&mut q, cos, sin, n, cfg.num_heads, cfg.head_dim());
        apply_rope_pairs_inplace(&mut k, cos, sin, n, cfg.num_heads, cfg.head_dim());
    }

    let out_pre_o = sdpa(&q, &k, &v);

    let mut o_out = vec![0.0_f32; n * d];
    linear_forward_local(&blk.o_proj, &out_pre_o, n, &mut o_out);
    let mut attn_residual = vec![0.0_f32; n * d];
    for i in 0..attn_residual.len() {
        attn_residual[i] = x[i] + o_out[i];
    }

    let mut xn2 = attn_residual.clone();
    rms_norm_inplace(&mut xn2, &blk.norm_mlp, n);
    let mut gate = vec![0.0_f32; n * mp];
    let mut up = vec![0.0_f32; n * mp];
    linear_forward_local(&blk.mlp_gate, &xn2, n, &mut gate);
    linear_forward_local(&blk.mlp_up, &xn2, n, &mut up);
    for i in 0..gate.len() {
        gate[i] = silu(gate[i]) * up[i];
    }
    let mut down = vec![0.0_f32; n * d];
    linear_forward_local(&blk.mlp_down, &gate, n, &mut down);
    let mut out = vec![0.0_f32; n * d];
    for i in 0..out.len() {
        out[i] = attn_residual[i] + down[i];
    }
    out
}

fn embed_sequence(
    model: &ImageTransformer,
    token_ids: &[u32],
) -> Result<(Vec<f32>, Option<(Vec<f32>, Vec<f32>)>)> {
    let cfg = &model.config;
    let n = token_ids.len();
    let d = cfg.hidden_size;
    if n == 0 || n > cfg.max_seq_len() {
        return Err(ImageGenError::ShapeMismatch {
            expected: format!("1..={} tokens", cfg.max_seq_len()),
            got: format!("{n}"),
        });
    }
    let unified = cfg.unified_vocab_size();
    let (positions, _) = cfg.position_indices(token_ids, 0, None)?;
    let rope_cs = if cfg.use_rope_2d {
        let (coords, _) = cfg.rope_2d_coords(token_ids, 0, RopeState::default())?;
        Some(cfg.rope_2d_cos_sin(&coords)?)
    } else {
        None
    };

    let mut x = vec![0.0_f32; n * d];
    for (i, &tid) in token_ids.iter().enumerate() {
        if (tid as usize) >= unified {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("token id < {unified}"),
                got: format!("id={tid}"),
            });
        }
        let eoff = (tid as usize) * d;
        let dst = &mut x[i * d..(i + 1) * d];
        if cfg.use_rope_2d {
            dst.copy_from_slice(&model.embed[eoff..eoff + d]);
        } else {
            let poff = positions[i] * d;
            for k in 0..d {
                dst[k] = model.embed[eoff + k] + model.pos_embed[poff + k];
            }
        }
    }
    Ok((x, rope_cs))
}

/// Forward pass of the dense `ImageTransformer` model, with attention layers
/// replaced by causal LSH-routed sparse attention. Automatically pins the
/// detected text prefix (up through `sep_image_token`) in addition to
/// `sparse_cfg.pinned_prefix` so FIFO eviction never drops prompt tokens.
pub fn forward_with_sparse_attention(
    model: &ImageTransformer,
    token_ids: &[u32],
    sparse_cfg: &SparseAttnConfig,
) -> Result<Vec<f32>> {
    let cfg = &model.config;
    let n = token_ids.len();
    let (mut x, rope_cs) = embed_sequence(model, token_ids)?;

    // Pin the text prompt prefix (inclusive of SEP) so FIFO never drops it.
    let detected_prefix = token_ids
        .iter()
        .position(|&t| t == cfg.sep_image_token)
        .map(|pos| pos + 1)
        .unwrap_or(0);
    let mut effective_cfg = sparse_cfg.clone();
    effective_cfg.pinned_prefix = effective_cfg.pinned_prefix.max(detected_prefix);

    for blk in &model.blocks {
        x = block_forward_with_sdpa(blk, &x, n, cfg, rope_cs.as_ref(), |q, k, v| {
            sparse_attention_forward(q, k, v, n, cfg, &effective_cfg).out_pre_o
        });
    }

    rms_norm_inplace(&mut x, &model.final_norm, n);
    let v = cfg.vocab_image;
    let mut logits = vec![0.0_f32; n * v];
    linear_forward_local(&model.lm_head, &x, n, &mut logits);
    Ok(logits)
}

/// Forward pass of the dense `ImageTransformer` model using 2D block-sparse
/// attention, precomputing the [`BlockSparse2dLayout`] ONCE across all blocks.
pub fn forward_with_block_sparse_2d_attention(
    model: &ImageTransformer,
    token_ids: &[u32],
    window_radius: usize,
    stride: usize,
    causal: bool,
) -> Result<Vec<f32>> {
    let cfg = &model.config;
    let n = token_ids.len();
    let (mut x, rope_cs) = embed_sequence(model, token_ids)?;

    let text_len = token_ids
        .iter()
        .position(|&t| t == cfg.sep_image_token)
        .map(|pos| pos + 1)
        .unwrap_or(n);
    let sparse_cfg = BlockSparse2dConfig::from_model_cfg(cfg, text_len, window_radius, stride, causal);
    let layout = Arc::new(BlockSparse2dLayout::build(n, &sparse_cfg));

    for blk in &model.blocks {
        x = block_forward_with_sdpa(blk, &x, n, cfg, rope_cs.as_ref(), |q, k, v| {
            block_sparse_2d_forward_with_layout(q, k, v, n, cfg, &layout).out_pre_o
        });
    }

    rms_norm_inplace(&mut x, &model.final_norm, n);
    let v = cfg.vocab_image;
    let mut logits = vec![0.0_f32; n * v];
    linear_forward_local(&model.lm_head, &x, n, &mut logits);
    Ok(logits)
}

// ============================================================================
// 3. Multi-Scale 2D HSS (Hierarchical Semiseparable) Attention
// ============================================================================

/// Text prefixes at or below this length attend to all visual tokens at full
/// resolution (`O(text_len * n)`), guaranteeing 100% lossless text conditioning.
const HSS_2D_TEXT_EXACT_THRESHOLD: usize = 512;

/// Configuration for Multi-Scale 2D HSS Attention over
/// `[text_prefix (0..text_len) | 2D image grid (h_grid × w_grid)]` sequences.
///
/// Each visual tile `(bh, bw)` of size `tile_h × tile_w` attends:
/// - **Exact** to all pinned text prefix tokens `0..text_len` (`bias = 0`),
/// - **Exact** to every token in its local 2D Chebyshev tile neighborhood
///   `|bh' - bh| <= local_radius_h && |bw' - bw| <= local_radius_w` (`bias = 0`),
/// - **Coarse mass-weighted** to every far-field tile `b` via its mean
///   `(K̄_b, V̄_b)` with additive logit bias `ln(m_b)`, where `m_b` is the
///   exact number of tokens in tile `b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hss2dConfig {
    /// Number of pinned text prefix tokens at indices `0..text_len`.
    pub text_len: usize,
    /// Image token grid height (rows).
    pub h_grid: usize,
    /// Image token grid width (columns).
    pub w_grid: usize,
    /// Spatial query tile & coarse far-field pool height (e.g. `4`).
    pub tile_h: usize,
    /// Spatial query tile & coarse far-field pool width (e.g. `4`).
    pub tile_w: usize,
    /// Chebyshev near-field radius in **tiles** along height (`1` => 3×3 tile neighborhood).
    pub local_radius_h: usize,
    /// Chebyshev near-field radius in **tiles** along width (`1` => 3×3 tile neighborhood).
    pub local_radius_w: usize,
    /// If `true`, text prefix queries `0..text_len` use causal masking (`kj <= qi`)
    /// for hybrid `[causal text | bidirectional 2D image]` models; if `false`,
    /// text queries attend bidirectionally to all text + visual tokens.
    pub causal_text: bool,
}

impl Default for Hss2dConfig {
    fn default() -> Self {
        Self {
            text_len: 0,
            h_grid: 16,
            w_grid: 16,
            tile_h: 4,
            tile_w: 4,
            local_radius_h: 1,
            local_radius_w: 1,
            causal_text: false,
        }
    }
}

impl Hss2dConfig {
    /// Convenience constructor matching an [`ImageTransformerConfig`]'s 2D grid.
    pub fn from_model_cfg(
        cfg: &ImageTransformerConfig,
        text_len: usize,
        tile_hw: usize,
        local_radius: usize,
    ) -> Self {
        let t = tile_hw.max(1);
        Self {
            text_len,
            h_grid: cfg.image_grid_h,
            w_grid: cfg.image_grid_w,
            tile_h: t,
            tile_w: t,
            local_radius_h: local_radius,
            local_radius_w: local_radius,
            causal_text: false,
        }
    }
}

/// One spatial 2D tile in an [`Hss2dPlan`].
#[derive(Debug, Clone)]
pub struct Hss2dBlock {
    /// Tile coordinates `(bh, bw)`.
    pub coord: (usize, usize),
    /// Exact sequence indices of image tokens belonging to this tile.
    pub members: Vec<usize>,
    /// Number of tokens in this tile (`members.len()`).
    pub mass: usize,
    /// Exact log-multiplicity bias `ln(mass as f32)` for far-field pooling.
    pub log_mass: f32,
}

/// Precomputed near/far block split for one query tile in an [`Hss2dPlan`].
#[derive(Debug, Clone)]
pub struct Hss2dQueryBlockPlan {
    /// Indices into [`Hss2dPlan::blocks`] evaluated at full resolution.
    pub near_blocks: Vec<usize>,
    /// Indices into [`Hss2dPlan::blocks`] represented by a single pooled token with `log_mass`.
    pub far_blocks: Vec<usize>,
    /// Flattened member token indices across `near_blocks` for fast gathering.
    pub near_tokens: Vec<usize>,
}

/// Precomputed 2D HSS attention topology for a given `(n, Hss2dConfig)`.
///
/// Build once per sequence geometry and reuse across all layers and heads.
#[derive(Debug, Clone)]
pub struct Hss2dPlan {
    pub n: usize,
    pub config: Hss2dConfig,
    pub eff_text: usize,
    pub img_start: usize,
    pub img_end: usize,
    pub nh: usize,
    pub nw: usize,
    pub blocks: Vec<Hss2dBlock>,
    pub query_plans: Vec<Hss2dQueryBlockPlan>,
    max_block_tokens: usize,
    max_eff_keys: usize,
}

impl Hss2dPlan {
    /// Precompute the 2D tile partition and per-tile near/far split once.
    pub fn build(n: usize, cfg: &Hss2dConfig) -> Self {
        let mut norm_cfg = *cfg;
        norm_cfg.tile_h = norm_cfg.tile_h.max(1);
        norm_cfg.tile_w = norm_cfg.tile_w.max(1);

        if n == 0 {
            return Self {
                n: 0,
                config: norm_cfg,
                eff_text: 0,
                img_start: 0,
                img_end: 0,
                nh: 0,
                nw: 0,
                blocks: Vec::new(),
                query_plans: Vec::new(),
                max_block_tokens: 0,
                max_eff_keys: 0,
            };
        }

        let eff_text = norm_cfg.text_len.min(n);
        let img_start = eff_text;
        let has_grid = norm_cfg.h_grid > 0 && norm_cfg.w_grid > 0;
        let grid_total = if has_grid {
            norm_cfg.h_grid.saturating_mul(norm_cfg.w_grid)
        } else {
            0
        };
        let img_count = grid_total.min(n - img_start);
        let img_end = img_start + img_count;
        let trailing = n - img_end;

        let mut blocks = Vec::new();
        let (nh, nw) = if has_grid && img_count > 0 {
            let active_rows = img_count.div_ceil(norm_cfg.w_grid);
            let nh = active_rows.div_ceil(norm_cfg.tile_h);
            let nw = norm_cfg.w_grid.div_ceil(norm_cfg.tile_w);
            blocks.reserve(nh * nw);
            for bh in 0..nh {
                let r0 = bh * norm_cfg.tile_h;
                let r1 = (r0 + norm_cfg.tile_h).min(active_rows);
                for bw in 0..nw {
                    let c0 = bw * norm_cfg.tile_w;
                    let c1 = (c0 + norm_cfg.tile_w).min(norm_cfg.w_grid);
                    let mut members = Vec::with_capacity((r1 - r0) * (c1 - c0));
                    for r in r0..r1 {
                        let row_base = img_start + r * norm_cfg.w_grid;
                        for c in c0..c1 {
                            let tok = row_base + c;
                            if tok < img_end {
                                members.push(tok);
                            }
                        }
                    }
                    if !members.is_empty() {
                        let mass = members.len();
                        blocks.push(Hss2dBlock {
                            coord: (bh, bw),
                            members,
                            mass,
                            log_mass: (mass as f32).ln(),
                        });
                    }
                }
            }
            (nh, nw)
        } else {
            (0, 0)
        };

        let mut query_plans = Vec::with_capacity(blocks.len());
        let mut max_block_tokens = 0usize;
        let mut max_eff_keys = 0usize;

        for qb in &blocks {
            let (qbh, qbw) = qb.coord;
            let mut near_blocks = Vec::new();
            let mut far_blocks = Vec::new();
            let mut near_tokens = Vec::new();

            for (bi, b) in blocks.iter().enumerate() {
                let (bh, bw) = b.coord;
                if bh.abs_diff(qbh) <= norm_cfg.local_radius_h
                    && bw.abs_diff(qbw) <= norm_cfg.local_radius_w
                {
                    near_blocks.push(bi);
                    near_tokens.extend_from_slice(&b.members);
                } else {
                    far_blocks.push(bi);
                }
            }

            let eff_k = eff_text + near_tokens.len() + far_blocks.len() + trailing;
            max_block_tokens = max_block_tokens.max(qb.mass);
            max_eff_keys = max_eff_keys.max(eff_k);

            query_plans.push(Hss2dQueryBlockPlan {
                near_blocks,
                far_blocks,
                near_tokens,
            });
        }

        Self {
            n,
            config: norm_cfg,
            eff_text,
            img_start,
            img_end,
            nh,
            nw,
            blocks,
            query_plans,
            max_block_tokens,
            max_eff_keys,
        }
    }

    /// Number of spatial tiles in the image grid partition.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Whether bidirectional text queries attend to all visual tokens exact.
    #[inline]
    pub fn text_uses_exact_visual(&self) -> bool {
        self.eff_text <= HSS_2D_TEXT_EXACT_THRESHOLD || self.blocks.is_empty()
    }

    /// Total effective `(query, key)` pairs evaluated by HSS attention.
    pub fn effective_pairs(&self) -> usize {
        let trailing = self.n.saturating_sub(self.img_end);
        let mut total = 0usize;
        for (b, qp) in self.blocks.iter().zip(&self.query_plans) {
            let mk = self.eff_text + qp.near_tokens.len() + qp.far_blocks.len() + trailing;
            total += b.mass * mk;
        }
        if self.eff_text > 0 {
            if self.config.causal_text {
                total += self.eff_text * (self.eff_text + 1) / 2;
            } else if self.text_uses_exact_visual() {
                total += self.eff_text * self.n;
            } else {
                total += self.eff_text * (self.eff_text + self.blocks.len() + trailing);
            }
        }
        if trailing > 0 {
            total += trailing * self.n;
        }
        total
    }

    /// Exact dense pairs `n^2` divided by effective HSS pairs evaluated.
    pub fn compression_ratio(&self) -> f32 {
        let eff = self.effective_pairs();
        if eff == 0 {
            1.0
        } else {
            ((self.n as f64) * (self.n as f64) / (eff as f64)) as f32
        }
    }
}

#[inline]
fn softmax_rows_with_optional_bias(scores: &mut [f32], rows: usize, cols: usize, bias: Option<&[f32]>) {
    for r in 0..rows {
        let row = &mut scores[r * cols..(r + 1) * cols];
        let mut max_v = f32::NEG_INFINITY;
        if let Some(b) = bias {
            for j in 0..cols {
                let v = row[j] + b[j];
                row[j] = v;
                if v > max_v {
                    max_v = v;
                }
            }
        } else {
            for &v in row.iter() {
                if v > max_v {
                    max_v = v;
                }
            }
        }
        let mut sum = 0.0_f32;
        for v in row.iter_mut() {
            *v = (*v - max_v).exp();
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

/// Multi-Scale 2D HSS self-attention forward using a precomputed [`Hss2dPlan`].
///
/// Inputs `q`, `k`, `v` are flat `[n, hidden_size]` (`[n, num_heads * head_dim]`),
/// matching [`block_sparse_2d_forward`] and [`sparse_attention_forward`].
/// Returns `out_pre_o` (`[n, hidden_size]`).
pub fn hss_2d_attention_forward_with_plan(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    model_cfg: &ImageTransformerConfig,
    plan: &Hss2dPlan,
) -> Vec<f32> {
    let d = model_cfg.hidden_size;
    let h = model_cfg.num_heads;
    let dh = model_cfg.head_dim();
    debug_assert_eq!(d, h * dh);
    debug_assert_eq!(plan.n, n);
    debug_assert_eq!(q.len(), n * d);
    debug_assert_eq!(k.len(), n * d);
    debug_assert_eq!(v.len(), n * d);

    if n == 0 {
        return Vec::new();
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let num_blocks = plan.blocks.len();
    let eff_text = plan.eff_text;
    let img_end = plan.img_end;
    let trailing = n - img_end;
    let max_q = plan.max_block_tokens;
    let max_k = plan.max_eff_keys;

    let per_head: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|hi| {
            let mut qh = vec![0.0_f32; n * dh];
            let mut kh = vec![0.0_f32; n * dh];
            let mut vh = vec![0.0_f32; n * dh];
            extract_head(q, n, d, dh, hi, &mut qh);
            extract_head(k, n, d, dh, hi, &mut kh);
            extract_head(v, n, d, dh, hi, &mut vh);

            // Step 1: exact per-tile mean pooling (K_coarse, V_coarse).
            let mut k_coarse = vec![0.0_f32; num_blocks * dh];
            let mut v_coarse = vec![0.0_f32; num_blocks * dh];
            for (bi, block) in plan.blocks.iter().enumerate() {
                let inv_m = 1.0_f32 / (block.mass as f32);
                let kc = &mut k_coarse[bi * dh..(bi + 1) * dh];
                let vc = &mut v_coarse[bi * dh..(bi + 1) * dh];
                for &tok in &block.members {
                    let ks = &kh[tok * dh..(tok + 1) * dh];
                    let vs = &vh[tok * dh..(tok + 1) * dh];
                    for di in 0..dh {
                        kc[di] += ks[di];
                        vc[di] += vs[di];
                    }
                }
                for di in 0..dh {
                    kc[di] *= inv_m;
                    vc[di] *= inv_m;
                }
            }

            let mut oh = vec![0.0_f32; n * dh];

            // Step 2: visual query tiles — pinned text + exact near tiles + mass-weighted far tiles.
            if num_blocks > 0 {
                let mut q_tile = vec![0.0_f32; max_q * dh];
                let mut k_eff = vec![0.0_f32; max_k * dh];
                let mut v_eff = vec![0.0_f32; max_k * dh];
                let mut bias = vec![0.0_f32; max_k];
                let mut scores = vec![0.0_f32; max_q * max_k];
                let mut o_tile = vec![0.0_f32; max_q * dh];

                // Pinned text prefix occupies columns `0..eff_text` for every visual tile.
                if eff_text > 0 {
                    k_eff[..eff_text * dh].copy_from_slice(&kh[..eff_text * dh]);
                    v_eff[..eff_text * dh].copy_from_slice(&vh[..eff_text * dh]);
                    bias[..eff_text].fill(0.0);
                }

                for (qb, qp) in plan.blocks.iter().zip(&plan.query_plans) {
                    let mq = qb.mass;
                    for (r, &tok) in qb.members.iter().enumerate() {
                        q_tile[r * dh..(r + 1) * dh]
                            .copy_from_slice(&qh[tok * dh..(tok + 1) * dh]);
                    }

                    let mut col = eff_text;
                    for &tok in &qp.near_tokens {
                        k_eff[col * dh..(col + 1) * dh]
                            .copy_from_slice(&kh[tok * dh..(tok + 1) * dh]);
                        v_eff[col * dh..(col + 1) * dh]
                            .copy_from_slice(&vh[tok * dh..(tok + 1) * dh]);
                        bias[col] = 0.0;
                        col += 1;
                    }
                    for &fb in &qp.far_blocks {
                        k_eff[col * dh..(col + 1) * dh]
                            .copy_from_slice(&k_coarse[fb * dh..(fb + 1) * dh]);
                        v_eff[col * dh..(col + 1) * dh]
                            .copy_from_slice(&v_coarse[fb * dh..(fb + 1) * dh]);
                        bias[col] = plan.blocks[fb].log_mass;
                        col += 1;
                    }
                    if trailing > 0 {
                        k_eff[col * dh..(col + trailing) * dh]
                            .copy_from_slice(&kh[img_end * dh..n * dh]);
                        v_eff[col * dh..(col + trailing) * dh]
                            .copy_from_slice(&vh[img_end * dh..n * dh]);
                        bias[col..col + trailing].fill(0.0);
                        col += trailing;
                    }
                    let mk = col;

                    let sc = &mut scores[..mq * mk];
                    sgemm_nt(
                        mq,
                        mk,
                        dh,
                        scale,
                        &q_tile[..mq * dh],
                        dh,
                        &k_eff[..mk * dh],
                        dh,
                        0.0,
                        sc,
                        mk,
                    );
                    softmax_rows_with_optional_bias(sc, mq, mk, Some(&bias[..mk]));
                    sgemm_nn(
                        mq,
                        dh,
                        mk,
                        1.0,
                        sc,
                        mk,
                        &v_eff[..mk * dh],
                        dh,
                        0.0,
                        &mut o_tile[..mq * dh],
                        dh,
                    );

                    for (r, &tok) in qb.members.iter().enumerate() {
                        oh[tok * dh..(tok + 1) * dh]
                            .copy_from_slice(&o_tile[r * dh..(r + 1) * dh]);
                    }
                }
            }

            // Step 3: text prefix queries `0..eff_text`.
            if eff_text > 0 {
                const Q_CHUNK: usize = 64;
                if plan.config.causal_text {
                    let mut sc_buf = vec![0.0_f32; Q_CHUNK.min(eff_text) * eff_text];
                    let mut t0 = 0;
                    while t0 < eff_text {
                        let t1 = (t0 + Q_CHUNK).min(eff_text);
                        let chunk = t1 - t0;
                        let mk = t1; // causal queries in `t0..t1` never see keys `>= t1`
                        let sc = &mut sc_buf[..chunk * mk];
                        sgemm_nt(
                            chunk,
                            mk,
                            dh,
                            scale,
                            &qh[t0 * dh..t1 * dh],
                            dh,
                            &kh[..mk * dh],
                            dh,
                            0.0,
                            sc,
                            mk,
                        );
                        for r in 0..chunk {
                            let qi = t0 + r;
                            let row = &mut sc[r * mk..(r + 1) * mk];
                            let mut max_v = f32::NEG_INFINITY;
                            for kj in 0..=qi {
                                if row[kj] > max_v {
                                    max_v = row[kj];
                                }
                            }
                            let mut sum = 0.0_f32;
                            for kj in 0..=qi {
                                let e = (row[kj] - max_v).exp();
                                row[kj] = e;
                                sum += e;
                            }
                            row[qi + 1..mk].fill(0.0);
                            if sum > 0.0 {
                                let inv = 1.0 / sum;
                                for kj in 0..=qi {
                                    row[kj] *= inv;
                                }
                            }
                        }
                        sgemm_nn(
                            chunk,
                            dh,
                            mk,
                            1.0,
                            sc,
                            mk,
                            &vh[..mk * dh],
                            dh,
                            0.0,
                            &mut oh[t0 * dh..t1 * dh],
                            dh,
                        );
                        t0 = t1;
                    }
                } else if plan.text_uses_exact_visual() {
                    let mut sc_buf = vec![0.0_f32; Q_CHUNK.min(eff_text) * n];
                    let mut t0 = 0;
                    while t0 < eff_text {
                        let t1 = (t0 + Q_CHUNK).min(eff_text);
                        let chunk = t1 - t0;
                        let sc = &mut sc_buf[..chunk * n];
                        sgemm_nt(
                            chunk,
                            n,
                            dh,
                            scale,
                            &qh[t0 * dh..t1 * dh],
                            dh,
                            &kh,
                            dh,
                            0.0,
                            sc,
                            n,
                        );
                        softmax_rows_with_optional_bias(sc, chunk, n, None);
                        sgemm_nn(
                            chunk,
                            dh,
                            n,
                            1.0,
                            sc,
                            n,
                            &vh,
                            dh,
                            0.0,
                            &mut oh[t0 * dh..t1 * dh],
                            dh,
                        );
                        t0 = t1;
                    }
                } else {
                    let mk = eff_text + num_blocks + trailing;
                    let mut k_txt = vec![0.0_f32; mk * dh];
                    let mut v_txt = vec![0.0_f32; mk * dh];
                    let mut b_txt = vec![0.0_f32; mk];
                    k_txt[..eff_text * dh].copy_from_slice(&kh[..eff_text * dh]);
                    v_txt[..eff_text * dh].copy_from_slice(&vh[..eff_text * dh]);
                    k_txt[eff_text * dh..(eff_text + num_blocks) * dh].copy_from_slice(&k_coarse);
                    v_txt[eff_text * dh..(eff_text + num_blocks) * dh].copy_from_slice(&v_coarse);
                    for (bi, b) in plan.blocks.iter().enumerate() {
                        b_txt[eff_text + bi] = b.log_mass;
                    }
                    if trailing > 0 {
                        let base = eff_text + num_blocks;
                        k_txt[base * dh..mk * dh].copy_from_slice(&kh[img_end * dh..n * dh]);
                        v_txt[base * dh..mk * dh].copy_from_slice(&vh[img_end * dh..n * dh]);
                    }

                    let mut sc_buf = vec![0.0_f32; Q_CHUNK.min(eff_text) * mk];
                    let mut t0 = 0;
                    while t0 < eff_text {
                        let t1 = (t0 + Q_CHUNK).min(eff_text);
                        let chunk = t1 - t0;
                        let sc = &mut sc_buf[..chunk * mk];
                        sgemm_nt(
                            chunk,
                            mk,
                            dh,
                            scale,
                            &qh[t0 * dh..t1 * dh],
                            dh,
                            &k_txt,
                            dh,
                            0.0,
                            sc,
                            mk,
                        );
                        softmax_rows_with_optional_bias(sc, chunk, mk, Some(&b_txt));
                        sgemm_nn(
                            chunk,
                            dh,
                            mk,
                            1.0,
                            sc,
                            mk,
                            &v_txt,
                            dh,
                            0.0,
                            &mut oh[t0 * dh..t1 * dh],
                            dh,
                        );
                        t0 = t1;
                    }
                }
            }

            // Step 4: exact attention for any trailing tokens after the 2D image grid (e.g. EOS).
            if trailing > 0 {
                let mut sc = vec![0.0_f32; trailing * n];
                sgemm_nt(
                    trailing,
                    n,
                    dh,
                    scale,
                    &qh[img_end * dh..n * dh],
                    dh,
                    &kh,
                    dh,
                    0.0,
                    &mut sc,
                    n,
                );
                softmax_rows_with_optional_bias(&mut sc, trailing, n, None);
                sgemm_nn(
                    trailing,
                    dh,
                    n,
                    1.0,
                    &sc,
                    n,
                    &vh,
                    dh,
                    0.0,
                    &mut oh[img_end * dh..n * dh],
                    dh,
                );
            }

            oh
        })
        .collect();

    let mut out_pre_o = vec![0.0_f32; n * d];
    for (hi, oh) in per_head.into_iter().enumerate() {
        scatter_head(&oh, n, d, dh, hi, &mut out_pre_o);
    }
    out_pre_o
}

/// Multi-Scale 2D HSS self-attention forward.
///
/// Builds [`Hss2dPlan`] once and delegates to [`hss_2d_attention_forward_with_plan`].
/// For multi-layer transformers, prefer building [`Hss2dPlan`] once per sequence
/// and reusing it across every layer.
pub fn hss_2d_attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    model_cfg: &ImageTransformerConfig,
    hss_cfg: &Hss2dConfig,
) -> Vec<f32> {
    let plan = Hss2dPlan::build(n, hss_cfg);
    hss_2d_attention_forward_with_plan(q, k, v, n, model_cfg, &plan)
}

/// Forward pass of the dense `ImageTransformer` model using Multi-Scale 2D HSS
/// attention, precomputing the [`Hss2dPlan`] ONCE across all blocks.
pub fn forward_with_hss_2d_attention(
    model: &ImageTransformer,
    token_ids: &[u32],
    tile_hw: usize,
    local_radius: usize,
    causal_text: bool,
) -> Result<Vec<f32>> {
    let cfg = &model.config;
    let n = token_ids.len();
    let (mut x, rope_cs) = embed_sequence(model, token_ids)?;

    let text_len = token_ids
        .iter()
        .position(|&t| t == cfg.sep_image_token)
        .map(|pos| pos + 1)
        .unwrap_or(n);
    let mut hss_cfg = Hss2dConfig::from_model_cfg(cfg, text_len, tile_hw, local_radius);
    hss_cfg.causal_text = causal_text;
    let plan = Hss2dPlan::build(n, &hss_cfg);

    for blk in &model.blocks {
        x = block_forward_with_sdpa(blk, &x, n, cfg, rope_cs.as_ref(), |q, k, v| {
            hss_2d_attention_forward_with_plan(q, k, v, n, cfg, &plan)
        });
    }

    rms_norm_inplace(&mut x, &model.final_norm, n);
    let v = cfg.vocab_image;
    let mut logits = vec![0.0_f32; n * v];
    linear_forward_local(&model.lm_head, &x, n, &mut logits);
    Ok(logits)
}

// ============================================================================
// 4. Tropical (max, +) Zero-Multiply Candidate-Pruned Attention
// ============================================================================

/// Filter a descending tropical key ranking `trop_ranked` into a sorted, deduplicated
/// candidate list keeping `0..pinned_prefix.min(max_kj + 1)` and `self_pos` pinned,
/// plus the highest-ranked tropical keys within `0..=max_kj`.
pub(crate) fn build_tropical_keep_list(
    trop_ranked: &[usize],
    max_kj: usize,
    pinned_prefix: usize,
    self_pos: Option<usize>,
    top_k: usize,
) -> Vec<usize> {
    let avail = max_kj + 1;
    if top_k == 0 || avail <= top_k {
        return (0..avail).collect();
    }
    let pin_end = pinned_prefix.min(avail);
    let has_extra_self = self_pos.is_some_and(|p| p >= pin_end && p <= max_kj);
    let mandatory = pin_end + usize::from(has_extra_self);
    let extra_budget = if top_k > mandatory {
        top_k - mandatory
    } else {
        top_k.min(avail.saturating_sub(mandatory))
    };

    let mut keep = Vec::with_capacity(mandatory + extra_budget);
    keep.extend(0..pin_end);
    if let Some(sp) = self_pos {
        if has_extra_self {
            keep.push(sp);
        }
    }
    let mut added = 0usize;
    for &kj in trop_ranked {
        if added >= extra_budget {
            break;
        }
        if kj <= max_kj && kj >= pin_end && self_pos != Some(kj) {
            keep.push(kj);
            added += 1;
        }
    }
    keep.sort_unstable();
    keep
}

/// Causal multi-head self-attention pruned via multiplication-free tropical `(max, +)`
/// candidate routing (`klearu_accel::tropical::tropical_attention_candidates`), preserving
/// causality, pinned text prefix `0..pinned_prefix`, and self-attention.
///
/// Returns [`SparseAttnOut`] directly compatible with [`sparse_attention_backward`] /
/// [`tropical_causal_attention_backward`].
pub fn tropical_causal_attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    model_cfg: &ImageTransformerConfig,
    top_k: usize,
    pinned_prefix: usize,
) -> SparseAttnOut {
    let d = model_cfg.hidden_size;
    let h = model_cfg.num_heads;
    let dh = model_cfg.head_dim();
    debug_assert_eq!(d, h * dh);
    debug_assert_eq!(q.len(), n * d);
    debug_assert_eq!(k.len(), n * d);
    debug_assert_eq!(v.len(), n * d);

    if n == 0 {
        return SparseAttnOut {
            out_pre_o: Vec::new(),
            candidates: vec![Vec::new(); h],
            attn_weights_per_head: vec![Vec::new(); h],
        };
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let do_prune = top_k > 0 && n > top_k;

    let per_head: Vec<(Vec<f32>, Vec<Vec<usize>>, Vec<Vec<f32>>)> = (0..h)
        .into_par_iter()
        .map(|hi| {
            let mut qh = vec![0.0_f32; n * dh];
            let mut kh = vec![0.0_f32; n * dh];
            let mut vh = vec![0.0_f32; n * dh];
            extract_head(q, n, d, dh, hi, &mut qh);
            extract_head(k, n, d, dh, hi, &mut kh);
            extract_head(v, n, d, dh, hi, &mut vh);

            // Score all causal pairs in one batched zero-multiply tropical pass per head.
            let ranked = if do_prune {
                klearu_accel::tropical::tropical_attention_candidates(&qh, &kh, n, n, dh, n)
            } else {
                Vec::new()
            };

            let mut oh = vec![0.0_f32; n * dh];
            let mut head_cands: Vec<Vec<usize>> = Vec::with_capacity(n);
            let mut head_weights: Vec<Vec<f32>> = Vec::with_capacity(n);

            for qi in 0..n {
                let keep = if do_prune && qi + 1 > top_k {
                    build_tropical_keep_list(&ranked[qi], qi, pinned_prefix, Some(qi), top_k)
                } else {
                    (0..=qi).collect()
                };

                let q_row = &qh[qi * dh..(qi + 1) * dh];
                let m = keep.len();
                let mut scores = vec![0.0_f32; m];
                let mut max_s = f32::NEG_INFINITY;
                for (idx, &kj) in keep.iter().enumerate() {
                    let k_row = &kh[kj * dh..(kj + 1) * dh];
                    let mut s = 0.0_f32;
                    for di in 0..dh {
                        s += q_row[di] * k_row[di];
                    }
                    let scaled = s * scale;
                    scores[idx] = scaled;
                    if scaled > max_s {
                        max_s = scaled;
                    }
                }
                let mut sum = 0.0_f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for s in scores.iter_mut() {
                        *s *= inv;
                    }
                }
                let out_row = &mut oh[qi * dh..(qi + 1) * dh];
                for (idx, &kj) in keep.iter().enumerate() {
                    let w = scores[idx];
                    if w == 0.0 {
                        continue;
                    }
                    let v_row = &vh[kj * dh..(kj + 1) * dh];
                    for di in 0..dh {
                        out_row[di] += w * v_row[di];
                    }
                }

                head_weights.push(scores);
                head_cands.push(keep);
            }

            (oh, head_cands, head_weights)
        })
        .collect();

    let mut out_pre_o = vec![0.0_f32; n * d];
    let mut all_cands = Vec::with_capacity(h);
    let mut all_weights = Vec::with_capacity(h);
    for (hi, (oh, hc, hw)) in per_head.into_iter().enumerate() {
        scatter_head(&oh, n, d, dh, hi, &mut out_pre_o);
        all_cands.push(hc);
        all_weights.push(hw);
    }

    SparseAttnOut {
        out_pre_o,
        candidates: all_cands,
        attn_weights_per_head: all_weights,
    }
}

/// Straight-through sparse backward for [`tropical_causal_attention_forward`].
#[inline]
pub fn tropical_causal_attention_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cache: &SparseAttnOut,
    grad_out_pre_o: &[f32],
    n: usize,
    cfg: &ImageTransformerConfig,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    sparse_attention_backward(q, k, v, cache, grad_out_pre_o, n, cfg)
}

/// Incremental single-head tropical causal attention for KV-cached [`crate::model::DecodeSession`].
/// Produces bit-identical candidates and outputs to [`tropical_causal_attention_forward`].
#[allow(clippy::too_many_arguments)]
pub fn tropical_causal_attention_decode_head(
    qh: &[f32],
    kh_cache: &[f32],
    vh_cache: &[f32],
    n: usize,
    past_len: usize,
    dh: usize,
    top_k: usize,
    pinned_prefix: usize,
    oh: &mut [f32],
) {
    let end = past_len + n;
    debug_assert_eq!(qh.len(), n * dh);
    debug_assert_eq!(kh_cache.len(), end * dh);
    debug_assert_eq!(vh_cache.len(), end * dh);
    debug_assert_eq!(oh.len(), n * dh);

    oh.fill(0.0);
    if n == 0 || end == 0 {
        return;
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let req_k = if n == 1 {
        (top_k + pinned_prefix + 1).min(end)
    } else {
        end
    };
    let ranked =
        klearu_accel::tropical::tropical_attention_candidates(qh, kh_cache, n, end, dh, req_k);

    for t in 0..n {
        let pos = past_len + t;
        let keep = if top_k > 0 && pos + 1 > top_k {
            build_tropical_keep_list(&ranked[t], pos, pinned_prefix, Some(pos), top_k)
        } else {
            (0..=pos).collect()
        };

        let q_row = &qh[t * dh..(t + 1) * dh];
        let mut scores = vec![0.0_f32; keep.len()];
        let mut max_s = f32::NEG_INFINITY;
        for (idx, &kj) in keep.iter().enumerate() {
            let k_row = &kh_cache[kj * dh..(kj + 1) * dh];
            let mut s = 0.0_f32;
            for di in 0..dh {
                s += q_row[di] * k_row[di];
            }
            let scaled = s * scale;
            scores[idx] = scaled;
            if scaled > max_s {
                max_s = scaled;
            }
        }
        let mut sum = 0.0_f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for s in scores.iter_mut() {
                *s *= inv;
            }
        }
        let out_row = &mut oh[t * dh..(t + 1) * dh];
        for (idx, &kj) in keep.iter().enumerate() {
            let w = scores[idx];
            if w == 0.0 {
                continue;
            }
            let v_row = &vh_cache[kj * dh..(kj + 1) * dh];
            for di in 0..dh {
                out_row[di] += w * v_row[di];
            }
        }
    }
}

/// Output and backward cache for [`tropical_bidirectional_attention_forward`].
pub struct TropicalBidirectionalOut {
    /// Head-major attention output `[bh_total, seq_len, dh]`.
    pub attn_h: Vec<f32>,
    /// `[bh_total][seq_len]` sorted kept key indices per head and query.
    pub candidates: Vec<Vec<Vec<usize>>>,
    /// `[bh_total][seq_len]` softmax weights aligned with `candidates`.
    pub weights: Vec<Vec<Vec<f32>>>,
}

/// Bidirectional multi-head attention pruned via multiplication-free tropical `(max, +)`
/// candidate routing over head-major `[bh_total, seq_len, dh]` tensors (for `FlowImageTransformer`).
///
/// Pins text prefix `0..pinned_prefix.min(seq_len)` and self-token `qi`, filling up to `top_k`
/// candidates with highest-scoring tropical keys.
#[allow(clippy::too_many_arguments)]
pub fn tropical_bidirectional_attention_forward(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    bh_total: usize,
    seq_len: usize,
    dh: usize,
    top_k: usize,
    pinned_prefix: usize,
) -> TropicalBidirectionalOut {
    debug_assert_eq!(q_h.len(), bh_total * seq_len * dh);
    debug_assert_eq!(k_h.len(), bh_total * seq_len * dh);
    debug_assert_eq!(v_h.len(), bh_total * seq_len * dh);

    if bh_total == 0 || seq_len == 0 {
        return TropicalBidirectionalOut {
            attn_h: Vec::new(),
            candidates: vec![Vec::new(); bh_total],
            weights: vec![Vec::new(); bh_total],
        };
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let do_prune = top_k > 0 && seq_len > top_k;
    let req_k = (top_k + pinned_prefix + 1).min(seq_len);

    let per_bh: Vec<(Vec<f32>, Vec<Vec<usize>>, Vec<Vec<f32>>)> = (0..bh_total)
        .into_par_iter()
        .map(|bh| {
            let base = bh * seq_len * dh;
            let q = &q_h[base..base + seq_len * dh];
            let k = &k_h[base..base + seq_len * dh];
            let v = &v_h[base..base + seq_len * dh];

            let ranked = if do_prune {
                klearu_accel::tropical::tropical_attention_candidates(
                    q, k, seq_len, seq_len, dh, req_k,
                )
            } else {
                Vec::new()
            };

            let mut oh = vec![0.0_f32; seq_len * dh];
            let mut bh_cands: Vec<Vec<usize>> = Vec::with_capacity(seq_len);
            let mut bh_weights: Vec<Vec<f32>> = Vec::with_capacity(seq_len);

            for qi in 0..seq_len {
                let keep = if do_prune {
                    build_tropical_keep_list(
                        &ranked[qi],
                        seq_len - 1,
                        pinned_prefix,
                        Some(qi),
                        top_k,
                    )
                } else {
                    (0..seq_len).collect()
                };

                let q_row = &q[qi * dh..(qi + 1) * dh];
                let mut scores = vec![0.0_f32; keep.len()];
                let mut max_s = f32::NEG_INFINITY;
                for (idx, &kj) in keep.iter().enumerate() {
                    let k_row = &k[kj * dh..(kj + 1) * dh];
                    let mut s = 0.0_f32;
                    for di in 0..dh {
                        s += q_row[di] * k_row[di];
                    }
                    let scaled = s * scale;
                    scores[idx] = scaled;
                    if scaled > max_s {
                        max_s = scaled;
                    }
                }
                let mut sum = 0.0_f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for s in scores.iter_mut() {
                        *s *= inv;
                    }
                }
                let out_row = &mut oh[qi * dh..(qi + 1) * dh];
                for (idx, &kj) in keep.iter().enumerate() {
                    let w = scores[idx];
                    if w == 0.0 {
                        continue;
                    }
                    let v_row = &v[kj * dh..(kj + 1) * dh];
                    for di in 0..dh {
                        out_row[di] += w * v_row[di];
                    }
                }

                bh_weights.push(scores);
                bh_cands.push(keep);
            }

            (oh, bh_cands, bh_weights)
        })
        .collect();

    let mut attn_h = Vec::with_capacity(bh_total * seq_len * dh);
    let mut candidates = Vec::with_capacity(bh_total);
    let mut weights = Vec::with_capacity(bh_total);
    for (oh, hc, hw) in per_bh {
        attn_h.extend_from_slice(&oh);
        candidates.push(hc);
        weights.push(hw);
    }

    TropicalBidirectionalOut {
        attn_h,
        candidates,
        weights,
    }
}

/// Straight-through sparse backward for [`tropical_bidirectional_attention_forward`].
/// Returns head-major `(grad_q_h, grad_k_h, grad_v_h)` of shape `[bh_total, seq_len, dh]`.
#[allow(clippy::too_many_arguments)]
pub fn tropical_bidirectional_attention_backward(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    cache: &TropicalBidirectionalOut,
    grad_out_h: &[f32],
    bh_total: usize,
    seq_len: usize,
    dh: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale = 1.0_f32 / (dh as f32).sqrt();
    let mut grad_q = vec![0.0_f32; bh_total * seq_len * dh];
    let mut grad_k = vec![0.0_f32; bh_total * seq_len * dh];
    let mut grad_v = vec![0.0_f32; bh_total * seq_len * dh];

    grad_q
        .par_chunks_mut(seq_len * dh)
        .zip(grad_k.par_chunks_mut(seq_len * dh))
        .zip(grad_v.par_chunks_mut(seq_len * dh))
        .enumerate()
        .for_each(|(bh, ((gqh, gkh), gvh))| {
            let base = bh * seq_len * dh;
            let q = &q_h[base..base + seq_len * dh];
            let k = &k_h[base..base + seq_len * dh];
            let v = &v_h[base..base + seq_len * dh];
            let go = &grad_out_h[base..base + seq_len * dh];
            let bh_cands = &cache.candidates[bh];
            let bh_weights = &cache.weights[bh];
            let mut grad_attn = Vec::new();

            for qi in 0..seq_len {
                let kept = &bh_cands[qi];
                let aw = &bh_weights[qi];
                let g_row = &go[qi * dh..(qi + 1) * dh];
                grad_attn.clear();
                grad_attn.reserve(kept.len());

                let mut row_dot = 0.0_f32;
                for (idx, &kj) in kept.iter().enumerate() {
                    let v_row = &v[kj * dh..(kj + 1) * dh];
                    let mut s = 0.0_f32;
                    for di in 0..dh {
                        s += g_row[di] * v_row[di];
                    }
                    grad_attn.push(s);
                    row_dot += aw[idx] * s;

                    let w = aw[idx];
                    if w != 0.0 {
                        let gv_row = &mut gvh[kj * dh..(kj + 1) * dh];
                        for di in 0..dh {
                            gv_row[di] += w * g_row[di];
                        }
                    }
                }

                let q_row = &q[qi * dh..(qi + 1) * dh];
                let gq_row = &mut gqh[qi * dh..(qi + 1) * dh];
                for (idx, &kj) in kept.iter().enumerate() {
                    let scaled = aw[idx] * (grad_attn[idx] - row_dot) * scale;
                    if scaled == 0.0 {
                        continue;
                    }
                    let k_row = &k[kj * dh..(kj + 1) * dh];
                    let gk_row = &mut gkh[kj * dh..(kj + 1) * dh];
                    for di in 0..dh {
                        gq_row[di] += scaled * k_row[di];
                        gk_row[di] += scaled * q_row[di];
                    }
                }
            }
        });

    (grad_q, grad_k, grad_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> ImageTransformerConfig {
        ImageTransformerConfig {
            vocab_text: 100,
            vocab_image: 16,
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            mlp_intermediate: 64,
            max_text_len: 8,
            image_grid_h: 4,
            image_grid_w: 4,
            bos_token: 100,
            sep_image_token: 101,
            eos_token: 102,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            stable_image_positions: false,
            use_rope_2d: false,
            ..ImageTransformerConfig::baseline_50m()
        }
    }

    /// Reference dense SDPA forward (supports causal, full bidirectional, and hybrid
    /// `[causal text 0..text_len | bidirectional image]`).
    fn dense_sdpa_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n: usize,
        cfg: &ImageTransformerConfig,
        causal_text_len: Option<usize>,
        causal: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let scale = 1.0_f32 / (dh as f32).sqrt();
        let mut out = vec![0.0_f32; n * d];
        let mut weights = vec![0.0_f32; h * n * n];

        for hi in 0..h {
            for qi in 0..n {
                let end_k = if causal {
                    qi + 1
                } else if let Some(tl) = causal_text_len {
                    if qi < tl { qi + 1 } else { n }
                } else {
                    n
                };
                let q_off = qi * d + hi * dh;
                let mut scores = vec![0.0_f32; end_k];
                let mut max_s = f32::NEG_INFINITY;
                for kj in 0..end_k {
                    let k_off = kj * d + hi * dh;
                    let mut s = 0.0_f32;
                    for di in 0..dh {
                        s += q[q_off + di] * k[k_off + di];
                    }
                    let sc = s * scale;
                    scores[kj] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum = 0.0_f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                for (kj, s) in scores.iter_mut().enumerate() {
                    *s *= inv;
                    weights[hi * n * n + qi * n + kj] = *s;
                }
                let out_off = qi * d + hi * dh;
                for (kj, &w) in scores.iter().enumerate() {
                    let v_off = kj * d + hi * dh;
                    for di in 0..dh {
                        out[out_off + di] += w * v[v_off + di];
                    }
                }
            }
        }
        (out, weights)
    }

    fn random_qkv(seed: u64, len: usize, scale: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut state = seed;
        let mut next = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
        };
        let q = (0..len).map(|_| next()).collect();
        let k = (0..len).map(|_| next()).collect();
        let v = (0..len).map(|_| next()).collect();
        (q, k, v)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (x, y) in a.iter().zip(b.iter()) {
            dot += (*x as f64) * (*y as f64);
            na += (*x as f64) * (*x as f64);
            nb += (*y as f64) * (*y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    // ------------------------------------------------------------------------
    // 2D Block-Sparse Attention tests
    // ------------------------------------------------------------------------

    #[test]
    fn block_sparse_2d_matches_dense_full_window_causal_and_bidirectional() {
        let cfg = tiny_cfg();
        let d = cfg.hidden_size;

        // 1. Causal [text_prefix (4) | 4x4 image grid (16)] = 20 tokens.
        let n_causal = 20;
        let (q, k, v) = random_qkv(101, n_causal * d, 0.5);
        let bs_causal = BlockSparse2dConfig {
            text_len: 4,
            h_grid: 4,
            w_grid: 4,
            window_radius: 4, // covers full 4x4 grid
            stride: 4,
            causal: true,
        };
        let out_sparse = block_sparse_2d_forward(&q, &k, &v, n_causal, &cfg, &bs_causal);
        let (out_dense, _) = dense_sdpa_reference(&q, &k, &v, n_causal, &cfg, None, true);
        let diff_causal = max_abs_diff(&out_sparse.out_pre_o, &out_dense);
        assert!(
            diff_causal < 1e-5,
            "causal full-window block_sparse_2d diverged from dense: max_diff={diff_causal}"
        );

        // 2. Pure bidirectional 4x4 image grid (text_len = 0, n = 16).
        let n_bidir = 16;
        let (qb, kb, vb) = random_qkv(202, n_bidir * d, 0.5);
        let bs_bidir = BlockSparse2dConfig {
            text_len: 0,
            h_grid: 4,
            w_grid: 4,
            window_radius: 4,
            stride: 0,
            causal: false,
        };
        let out_sparse_b = block_sparse_2d_forward(&qb, &kb, &vb, n_bidir, &cfg, &bs_bidir);
        let (out_dense_b, _) = dense_sdpa_reference(&qb, &kb, &vb, n_bidir, &cfg, None, false);
        let diff_bidir = max_abs_diff(&out_sparse_b.out_pre_o, &out_dense_b);
        assert!(
            diff_bidir < 1e-5,
            "bidirectional full-window block_sparse_2d diverged from dense: max_diff={diff_bidir}"
        );

        // 3. Hybrid [causal text (4) | full bidirectional 4x4 image (16)] = 20 tokens.
        let bs_hybrid = BlockSparse2dConfig {
            text_len: 4,
            h_grid: 4,
            w_grid: 4,
            window_radius: 4,
            stride: 4,
            causal: false,
        };
        let out_sparse_h = block_sparse_2d_forward(&q, &k, &v, n_causal, &cfg, &bs_hybrid);
        let (out_dense_h, _) = dense_sdpa_reference(&q, &k, &v, n_causal, &cfg, Some(4), false);
        let diff_hybrid = max_abs_diff(&out_sparse_h.out_pre_o, &out_dense_h);
        assert!(
            diff_hybrid < 1e-5,
            "hybrid full-window block_sparse_2d diverged from dense: max_diff={diff_hybrid}"
        );
    }

    #[test]
    fn block_sparse_2d_layout_structure_and_large_grid_scaling() {
        // Verify exact pinned text prefix, 2D local window, axial anchors, and causality.
        let bs_cfg = BlockSparse2dConfig {
            text_len: 6,
            h_grid: 8,
            w_grid: 8,
            window_radius: 1,
            stride: 4,
            causal: true,
        };
        let n = 6 + 64;
        let layout = BlockSparse2dLayout::build(n, &bs_cfg);
        assert_eq!(layout.n, n);
        assert!(layout.density() < 0.4, "expected sparse layout, got density={}", layout.density());

        // Text query qi=3 sees exactly 0..=3.
        assert_eq!(layout.candidates_for(3), &[0, 1, 2, 3]);

        // Image query at (r=5, c=5) -> qi = 6 + 5*8 + 5 = 51.
        let qi = 6 + 5 * 8 + 5;
        let cands = layout.candidates_for(qi);
        // Must contain entire text prefix 0..6.
        for t in 0..6 {
            assert!(cands.contains(&t), "missing text prefix {t}");
        }
        // Must contain local window neighbor (4, 6) = 6 + 38 = 44 (<= 51) and self (51).
        assert!(cands.contains(&(6 + 4 * 8 + 6)));
        assert!(cands.contains(&qi));
        // Must NOT contain future token (5, 6) = 52 in causal mode.
        assert!(!cands.contains(&52));
        // Must contain strided anchor (0, 7) = 6 + 7 = 13 (r' % 4 == 0) and (2, 4) = 6 + 20 = 26 (c' % 4 == 0).
        assert!(cands.contains(&(6 + 7)));
        assert!(cands.contains(&(6 + 2 * 8 + 4)));
        // Must NOT contain distant non-anchor (1, 1) = 6 + 9 = 15.
        assert!(!cands.contains(&(6 + 9)));

        // Verify layout precomputation scales cleanly to 32x32=1024 and 64x64=4096.
        let cfg_32 = BlockSparse2dConfig {
            text_len: 32,
            h_grid: 32,
            w_grid: 32,
            window_radius: 3,
            stride: 8,
            causal: true,
        };
        let l32 = BlockSparse2dLayout::build(32 + 1024, &cfg_32);
        assert!(l32.density() < 0.25, "32x32 density too high: {}", l32.density());

        let cfg_64 = BlockSparse2dConfig {
            text_len: 32,
            h_grid: 64,
            w_grid: 64,
            window_radius: 4,
            stride: 16,
            causal: false,
        };
        let l64 = BlockSparse2dLayout::build(32 + 4096, &cfg_64);
        assert!(l64.density() < 0.2, "64x64 density too high: {}", l64.density());
    }

    #[test]
    fn block_sparse_2d_backward_matches_finite_differences() {
        let cfg = ImageTransformerConfig {
            hidden_size: 16,
            num_heads: 2,
            image_grid_h: 4,
            image_grid_w: 4,
            ..tiny_cfg()
        };
        let d = cfg.hidden_size;
        let n = 3 + 16; // 3 text tokens + 4x4 image grid

        for causal in [true, false] {
            let bs_cfg = BlockSparse2dConfig {
                text_len: 3,
                h_grid: 4,
                w_grid: 4,
                window_radius: 1,
                stride: 2,
                causal,
            };
            let (mut q, mut k, mut v) = random_qkv(if causal { 777 } else { 888 }, n * d, 0.4);
            let (grad_out, _, _) = random_qkv(if causal { 999 } else { 1111 }, n * d, 0.3);

            let cache = block_sparse_2d_forward(&q, &k, &v, n, &cfg, &bs_cfg);
            let (gq, gk, gv) = block_sparse_2d_backward(&q, &k, &v, &cache, &grad_out, n, &cfg);

            let loss = |q_: &[f32], k_: &[f32], v_: &[f32]| -> f64 {
                let out = block_sparse_2d_forward_with_layout(q_, k_, v_, n, &cfg, &cache.layout);
                out.out_pre_o
                    .iter()
                    .zip(&grad_out)
                    .map(|(a, g)| (*a as f64) * (*g as f64))
                    .sum::<f64>()
            };

            // Optimal central-difference step for f32 forward arithmetic (~eps_mach^(1/3)).
            let eps = 5e-3_f32;
            let sample_indices = [0, 5, 17, 3 * d + 2, 10 * d + 9, (n - 1) * d + d - 1];
            for &idx in &sample_indices {
                // grad_q
                let orig = q[idx];
                q[idx] = orig + eps;
                let lp = loss(&q, &k, &v);
                q[idx] = orig - eps;
                let lm = loss(&q, &k, &v);
                q[idx] = orig;
                let num_q = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num_q - gq[idx]).abs() < 1e-3,
                    "causal={causal} grad_q[{idx}]: num={num_q} analytic={}",
                    gq[idx]
                );

                // grad_k
                let orig = k[idx];
                k[idx] = orig + eps;
                let lp = loss(&q, &k, &v);
                k[idx] = orig - eps;
                let lm = loss(&q, &k, &v);
                k[idx] = orig;
                let num_k = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num_k - gk[idx]).abs() < 1e-3,
                    "causal={causal} grad_k[{idx}]: num={num_k} analytic={}",
                    gk[idx]
                );

                // grad_v
                let orig = v[idx];
                v[idx] = orig + eps;
                let lp = loss(&q, &k, &v);
                v[idx] = orig - eps;
                let lm = loss(&q, &k, &v);
                v[idx] = orig;
                let num_v = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!(
                    (num_v - gv[idx]).abs() < 1e-3,
                    "causal={causal} grad_v[{idx}]: num={num_v} analytic={}",
                    gv[idx]
                );
            }
        }

        // Also verify full-window causal block_sparse_2d_backward matches dense backward
        // element-by-element across EVERY entry of grad_q, grad_k, grad_v (< 1e-5).
        let (q, k, v) = random_qkv(0x1234, n * d, 0.4);
        let (grad_out, _, _) = random_qkv(0x5678, n * d, 0.3);
        let bs_full = BlockSparse2dConfig {
            text_len: 3,
            h_grid: 4,
            w_grid: 4,
            window_radius: 4,
            stride: 4,
            causal: true,
        };
        let cache_full = block_sparse_2d_forward(&q, &k, &v, n, &cfg, &bs_full);
        let (gq_s, gk_s, gv_s) =
            block_sparse_2d_backward(&q, &k, &v, &cache_full, &grad_out, n, &cfg);
        let (dense_aw, _) = crate::attention::forward(&cfg, &q, &k, &v, n);
        let (gq_d, gk_d, gv_d) =
            crate::attention::backward(&cfg, &q, &k, &v, &dense_aw, &grad_out, n);
        assert!(max_abs_diff(&gq_s, &gq_d) < 1e-5, "full-window grad_q mismatch");
        assert!(max_abs_diff(&gk_s, &gk_d) < 1e-5, "full-window grad_k mismatch");
        assert!(max_abs_diff(&gv_s, &gv_d) < 1e-5, "full-window grad_v mismatch");
    }

    // ------------------------------------------------------------------------
    // Causal LSH Sparse Attention tests
    // ------------------------------------------------------------------------

    #[test]
    fn sparse_attention_runs_with_finite_output() {
        let cfg = tiny_cfg();
        let n = 20;
        let d = cfg.hidden_size;
        let (q, k, v) = random_qkv(1, n * d, 0.5);

        let sc = SparseAttnConfig::default();
        let out = sparse_attention_forward(&q, &k, &v, n, &cfg, &sc);
        assert_eq!(out.out_pre_o.len(), n * d);
        assert!(
            out.out_pre_o.iter().all(|x| x.is_finite()),
            "sparse attention produced NaN/Inf"
        );
        for hi in 0..cfg.num_heads {
            for qi in 0..n {
                let c = &out.candidates[hi][qi];
                assert!(!c.is_empty(), "head {hi} query {qi} has empty candidates");
                assert!(c.contains(&qi), "head {hi} query {qi} missing self");
                for &j in c {
                    assert!(j <= qi, "causal violation: head {hi} qi {qi} kj {j}");
                }
                let ws = &out.attn_weights_per_head[hi][qi];
                let sum: f32 = ws.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-4,
                    "head {hi} qi {qi}: softmax sum {sum}"
                );
            }
        }
    }

    #[test]
    fn lsh_prevents_causal_starvation_and_prompt_amnesia() {
        // Sequence length n = 128 is >> bucket_capacity = 4 with coarse buckets
        // (num_hashes = 1 => only 2 buckets per table!).
        // Old upfront-insert LSH evicted early keys with future keys, causing
        // early queries (e.g. qi = 5) to see ZERO past keys other than self, and
        // late queries (e.g. qi = 127) to forget the prompt prefix 0..8.
        let cfg = tiny_cfg();
        let d = cfg.hidden_size;
        let n = 128;
        let (q, k, v) = random_qkv(0xC0FFEE, n * d, 0.5);

        let pinned = 8;
        let max_cands = 16;
        let sc = SparseAttnConfig {
            num_hashes: 1,
            num_tables: 6,
            bucket_capacity: 4, // 32x smaller than sequence length n=128!
            pinned_prefix: pinned,
            max_candidates: max_cands,
            ..SparseAttnConfig::default()
        };
        let out = sparse_attention_forward(&q, &k, &v, n, &cfg, &sc);

        for hi in 0..cfg.num_heads {
            // 1. No causal starvation on early tokens: qi = 5 occurs BEFORE any
            //    future keys 6..128 are inserted, so early buckets have not overflowed
            //    due to future keys!
            let c5 = &out.candidates[hi][5];
            assert_eq!(c5, &[0, 1, 2, 3, 4, 5], "head {hi} early query starved");

            // 2. No prompt amnesia on late tokens (qi = 127): all pinned prompt
            //    tokens 0..8 and self 127 MUST remain present despite bucket_capacity=4!
            let c_last = &out.candidates[hi][n - 1];
            for p in 0..pinned {
                assert!(
                    c_last.contains(&p),
                    "head {hi} query {} forgot pinned prompt token {p}",
                    n - 1
                );
            }
            assert!(c_last.contains(&(n - 1)));
            // 3. max_candidates cap is honored!
            assert!(
                c_last.len() <= max_cands,
                "head {hi} exceeded max_candidates={max_cands}: got {}",
                c_last.len()
            );

            // 4. Causal step-by-step invariance: modifying future tokens 64..128
            //    must have ZERO effect on outputs and candidates for queries 0..64!
        }

        let mut q2 = q.clone();
        let mut k2 = k.clone();
        let mut v2 = v.clone();
        for x in &mut q2[64 * d..] {
            *x = -*x * 3.0 + 1.0;
        }
        for x in &mut k2[64 * d..] {
            *x = -*x * 3.0 - 1.0;
        }
        for x in &mut v2[64 * d..] {
            *x = -*x * 3.0 + 2.0;
        }
        let out2 = sparse_attention_forward(&q2, &k2, &v2, n, &cfg, &sc);
        assert_eq!(
            &out.out_pre_o[..64 * d],
            &out2.out_pre_o[..64 * d],
            "future tokens leaked into causal LSH buckets/outputs!"
        );
        for hi in 0..cfg.num_heads {
            assert_eq!(
                &out.candidates[hi][..64],
                &out2.candidates[hi][..64],
                "future tokens evicted or altered past LSH candidates!"
            );
        }
    }

    #[test]
    fn lsh_honors_collision_counts_and_max_candidates() {
        // Plant an exact-matching key at position `target_key = 17` for the final
        // query `qi = 39` (so it collides across ALL 16 tables!), surrounded by
        // random keys. With tight `max_candidates = 4`, collision-count ranking
        // must select `target_key` ahead of single-table random collisions.
        let cfg = tiny_cfg();
        let d = cfg.hidden_size;
        let n = 40;
        let (mut q, mut k, v) = random_qkv(0xBEEF_CAFE, n * d, 1.0);
        let target_key = 17;
        let last_q = n - 1;
        // Make k[target_key] identical to q[last_q] across all heads -> 16/16 table hits!
        for di in 0..d {
            k[target_key * d + di] = q[last_q * d + di];
        }
        // Make sure q[last_q] is non-zero in every head.
        for di in 0..d {
            if q[last_q * d + di].abs() < 0.05 {
                q[last_q * d + di] = 0.5;
                k[target_key * d + di] = 0.5;
            }
        }

        let sc = SparseAttnConfig {
            num_hashes: 4,
            num_tables: 16,
            bucket_capacity: 64,
            pinned_prefix: 1,
            max_candidates: 4,
            ..SparseAttnConfig::default()
        };
        let out = sparse_attention_forward(&q, &k, &v, n, &cfg, &sc);
        for hi in 0..cfg.num_heads {
            let cands = &out.candidates[hi][last_q];
            assert!(
                cands.len() <= 4,
                "head {hi} exceeded max_candidates=4: len={}",
                cands.len()
            );
            assert!(cands.contains(&0), "head {hi} missing pinned prefix 0");
            assert!(cands.contains(&last_q), "head {hi} missing self");
            assert!(
                cands.contains(&target_key),
                "head {hi} failed to prioritize highest-collision-count key {target_key}: got {cands:?}"
            );
        }
    }

    #[test]
    fn lsh_backward_matches_finite_differences_on_fixed_candidates() {
        // Verify sparse_attention_backward matches numerical finite differences
        // on the forward pass evaluated over the cached candidate graph.
        let cfg = ImageTransformerConfig {
            hidden_size: 16,
            num_heads: 2,
            ..tiny_cfg()
        };
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let scale = 1.0_f32 / (dh as f32).sqrt();
        let n = 10;

        let (mut q, mut k, mut v) = random_qkv(0x55AA_1234, n * d, 0.4);
        let (grad_out, _, _) = random_qkv(0xAA55_4321, n * d, 0.3);

        let sc = SparseAttnConfig {
            num_hashes: 3,
            num_tables: 6,
            bucket_capacity: 8,
            pinned_prefix: 2,
            max_candidates: 6,
            ..SparseAttnConfig::default()
        };
        let cache = sparse_attention_forward(&q, &k, &v, n, &cfg, &sc);
        let (gq, gk, gv) = sparse_attention_backward(&q, &k, &v, &cache, &grad_out, n, &cfg);

        // Loss evaluated on the fixed candidate sets (straight-through contract).
        let loss_fixed_cands = |q_: &[f32], k_: &[f32], v_: &[f32]| -> f32 {
            let mut out = vec![0.0_f32; n * d];
            for hi in 0..h {
                for qi in 0..n {
                    let kept = &cache.candidates[hi][qi];
                    let q_off = qi * d + hi * dh;
                    let mut scores = vec![0.0_f32; kept.len()];
                    let mut max_s = f32::NEG_INFINITY;
                    for (idx, &kj) in kept.iter().enumerate() {
                        let k_off = kj * d + hi * dh;
                        let mut s = 0.0_f32;
                        for di in 0..dh {
                            s += q_[q_off + di] * k_[k_off + di];
                        }
                        let sc_v = s * scale;
                        scores[idx] = sc_v;
                        if sc_v > max_s {
                            max_s = sc_v;
                        }
                    }
                    let mut sum = 0.0_f32;
                    for s in scores.iter_mut() {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let out_off = qi * d + hi * dh;
                    for (idx, &kj) in kept.iter().enumerate() {
                        let w = scores[idx] * inv;
                        let v_off = kj * d + hi * dh;
                        for di in 0..dh {
                            out[out_off + di] += w * v_[v_off + di];
                        }
                    }
                }
            }
            out.iter().zip(&grad_out).map(|(a, g)| a * g).sum::<f32>()
        };

        let eps = 1e-3_f32;
        for idx in [0, 3, d + 7, 5 * d + 2, (n - 1) * d + d - 1] {
            let orig = q[idx];
            q[idx] = orig + eps;
            let lp = loss_fixed_cands(&q, &k, &v);
            q[idx] = orig - eps;
            let lm = loss_fixed_cands(&q, &k, &v);
            q[idx] = orig;
            let num_q = (lp - lm) / (2.0 * eps);
            assert!(
                (num_q - gq[idx]).abs() < 1e-3,
                "LSH grad_q[{idx}]: num={num_q} analytic={}",
                gq[idx]
            );

            let orig = k[idx];
            k[idx] = orig + eps;
            let lp = loss_fixed_cands(&q, &k, &v);
            k[idx] = orig - eps;
            let lm = loss_fixed_cands(&q, &k, &v);
            k[idx] = orig;
            let num_k = (lp - lm) / (2.0 * eps);
            assert!(
                (num_k - gk[idx]).abs() < 1e-3,
                "LSH grad_k[{idx}]: num={num_k} analytic={}",
                gk[idx]
            );

            let orig = v[idx];
            v[idx] = orig + eps;
            let lp = loss_fixed_cands(&q, &k, &v);
            v[idx] = orig - eps;
            let lm = loss_fixed_cands(&q, &k, &v);
            v[idx] = orig;
            let num_v = (lp - lm) / (2.0 * eps);
            assert!(
                (num_v - gv[idx]).abs() < 1e-3,
                "LSH grad_v[{idx}]: num={num_v} analytic={}",
                gv[idx]
            );
        }
    }

    #[test]
    fn forward_with_sparse_attention_close_to_dense() {
        let cfg = tiny_cfg();
        let mut model = ImageTransformer::from_config(cfg.clone());
        model.init_random(7);

        let seq = vec![
            cfg.bos_token,
            5,
            6,
            cfg.sep_image_token,
            cfg.image_id_offset(),
            cfg.image_id_offset() + 1,
        ];
        let dense = model.forward(&seq).expect("dense");
        let sparse_cfg = SparseAttnConfig {
            num_tables: 32,
            num_hashes: 2,
            bucket_capacity: 64,
            max_candidates: 64,
            ..SparseAttnConfig::default()
        };
        let sparse = forward_with_sparse_attention(&model, &seq, &sparse_cfg).expect("sparse");
        assert_eq!(dense.len(), sparse.len());
        let cos = cosine_sim(&dense, &sparse);
        assert!(
            cos > 0.95,
            "sparse-attn forward should be close to dense at high recall: cos={cos}"
        );

        // Also verify full-window 2D block-sparse model forward matches dense exactly.
        let bs_logits =
            forward_with_block_sparse_2d_attention(&model, &seq, 4, 4, true).expect("bs2d");
        let diff = max_abs_diff(&dense, &bs_logits);
        assert!(
            diff < 1e-4,
            "full-window block-sparse model forward diverged from dense: diff={diff}"
        );
    }

    #[test]
    fn sparse_backward_matches_dense_at_high_recall() {
        let cfg = tiny_cfg();
        let n = 12;
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let scale = 1.0_f32 / (dh as f32).sqrt();

        let (q, k, v) = random_qkv(0xABCD_1234, n * d, 0.5);
        let (grad_out, _, _) = random_qkv(0x1234_ABCD, n * d, 0.2);

        let sc = SparseAttnConfig {
            num_tables: 32,
            num_hashes: 1,
            bucket_capacity: 128,
            max_candidates: 128,
            ..SparseAttnConfig::default()
        };
        let cache = sparse_attention_forward(&q, &k, &v, n, &cfg, &sc);
        let (gq_s, gk_s, gv_s) =
            sparse_attention_backward(&q, &k, &v, &cache, &grad_out, n, &cfg);

        let (_, dense_aw) = dense_sdpa_reference(&q, &k, &v, n, &cfg, None, true);
        let mut gq_d = vec![0.0_f32; n * d];
        let mut gk_d = vec![0.0_f32; n * d];
        let mut gv_d = vec![0.0_f32; n * d];
        for hi in 0..h {
            let aw_base = hi * n * n;
            for qi in 0..n {
                let out_off = qi * d + hi * dh;
                let mut grad_attn = vec![0.0_f32; n];
                for kj in 0..=qi {
                    let v_off = kj * d + hi * dh;
                    let mut sum = 0.0_f32;
                    for di in 0..dh {
                        sum += grad_out[out_off + di] * v[v_off + di];
                    }
                    grad_attn[kj] = sum;
                }
                for kj in 0..=qi {
                    let w = dense_aw[aw_base + qi * n + kj];
                    let v_off = kj * d + hi * dh;
                    for di in 0..dh {
                        gv_d[v_off + di] += w * grad_out[out_off + di];
                    }
                }
                let mut row_dot = 0.0_f32;
                for kj in 0..=qi {
                    row_dot += dense_aw[aw_base + qi * n + kj] * grad_attn[kj];
                }
                for kj in 0..=qi {
                    let aij = dense_aw[aw_base + qi * n + kj];
                    let scaled = aij * (grad_attn[kj] - row_dot) * scale;
                    let q_off = qi * d + hi * dh;
                    let k_off = kj * d + hi * dh;
                    for di in 0..dh {
                        gq_d[q_off + di] += scaled * k[k_off + di];
                        gk_d[k_off + di] += scaled * q[q_off + di];
                    }
                }
            }
        }

        let cq = cosine_sim(&gq_s, &gq_d);
        let ck = cosine_sim(&gk_s, &gk_d);
        let cv = cosine_sim(&gv_s, &gv_d);
        assert!(cq > 0.95, "grad_q cosine vs dense too low: {cq}");
        assert!(ck > 0.95, "grad_k cosine vs dense too low: {ck}");
        assert!(cv > 0.95, "grad_v cosine vs dense too low: {cv}");
    }

    #[test]
    fn sparse_attention_recovery_with_more_tables() {
        let cfg = tiny_cfg();
        let n = 16;
        let d = cfg.hidden_size;
        let (q, k, v) = random_qkv(42, n * d, 0.5);

        let sc = SparseAttnConfig {
            num_tables: 32,
            num_hashes: 2,
            bucket_capacity: 64,
            max_candidates: 64,
            ..SparseAttnConfig::default()
        };
        let out = sparse_attention_forward(&q, &k, &v, n, &cfg, &sc);
        let (dense, _) = dense_sdpa_reference(&q, &k, &v, n, &cfg, None, true);
        let cos = cosine_sim(&out.out_pre_o, &dense);
        assert!(
            cos > 0.95,
            "sparse vs dense cosine similarity {cos} too low with high-recall config"
        );
    }

    // ------------------------------------------------------------------------
    // Multi-Scale 2D HSS Attention tests
    // ------------------------------------------------------------------------

    #[test]
    fn hss_2d_exact_when_local_radius_covers_full_grid() {
        let cfg = tiny_cfg();
        let d = cfg.hidden_size;

        // 1. Pure bidirectional 8x8 image grid (text_len = 0).
        let (h_grid, w_grid) = (8, 8);
        let n = h_grid * w_grid;
        let (q, k, v) = random_qkv(0x4551_0001, n * d, 0.5);
        let hss_cfg = Hss2dConfig {
            text_len: 0,
            h_grid,
            w_grid,
            tile_h: 4,
            tile_w: 4,
            local_radius_h: 2,
            local_radius_w: 2,
            causal_text: false,
        };
        let plan = Hss2dPlan::build(n, &hss_cfg);
        assert!((plan.compression_ratio() - 1.0).abs() < 1e-6);
        let out_hss = hss_2d_attention_forward_with_plan(&q, &k, &v, n, &cfg, &plan);
        let (out_dense, _) = dense_sdpa_reference(&q, &k, &v, n, &cfg, None, false);
        let diff = max_abs_diff(&out_hss, &out_dense);
        assert!(diff < 1e-5, "full-radius 2D HSS diverged from dense: max_diff={diff}");

        // 2. Bidirectional [text_prefix (6) | 7x5 non-divisible image grid (35)] = 41 tokens.
        let n_txt = 6 + 7 * 5;
        let (qt, kt, vt) = random_qkv(0x4551_0002, n_txt * d, 0.5);
        let hss_txt = Hss2dConfig {
            text_len: 6,
            h_grid: 7,
            w_grid: 5,
            tile_h: 3,
            tile_w: 3,
            local_radius_h: 4,
            local_radius_w: 4,
            causal_text: false,
        };
        let out_hss_t = hss_2d_attention_forward(&qt, &kt, &vt, n_txt, &cfg, &hss_txt);
        let (out_dense_t, _) = dense_sdpa_reference(&qt, &kt, &vt, n_txt, &cfg, None, false);
        let diff_t = max_abs_diff(&out_hss_t, &out_dense_t);
        assert!(
            diff_t < 1e-5,
            "full-radius 2D HSS with text prefix diverged from dense: max_diff={diff_t}"
        );

        // 3. Hybrid [causal text (6) | bidirectional 7x5 image grid (35)].
        let mut hss_hybrid = hss_txt;
        hss_hybrid.causal_text = true;
        let out_hss_h = hss_2d_attention_forward(&qt, &kt, &vt, n_txt, &cfg, &hss_hybrid);
        let (out_dense_h, _) = dense_sdpa_reference(&qt, &kt, &vt, n_txt, &cfg, Some(6), false);
        let diff_h = max_abs_diff(&out_hss_h, &out_dense_h);
        assert!(
            diff_h < 1e-5,
            "full-radius hybrid causal-text 2D HSS diverged from dense: max_diff={diff_h}"
        );
    }

    #[test]
    fn hss_2d_exact_on_block_constant_far_field_keys_values() {
        let cfg = tiny_cfg();
        let d = cfg.hidden_size;

        // 1. 32x32 grid, 4x4 tiles (8x8 = 64 blocks), local_radius = 1 => > 5x compression!
        let hss_cfg = Hss2dConfig {
            text_len: 8,
            h_grid: 32,
            w_grid: 32,
            tile_h: 4,
            tile_w: 4,
            local_radius_h: 1,
            local_radius_w: 1,
            causal_text: false,
        };
        let n = hss_cfg.text_len + hss_cfg.h_grid * hss_cfg.w_grid;
        let plan = Hss2dPlan::build(n, &hss_cfg);
        assert!(
            plan.compression_ratio() > 4.0,
            "expected >4x compression on 32x32, got {:.2}x",
            plan.compression_ratio()
        );
        assert!(plan.query_plans.iter().any(|qp| !qp.far_blocks.is_empty()));

        // Arbitrary per-token Q; block-constant (K, V) inside each visual tile so
        // mass-weighted far-field pooling with `+ln(m_b)` must match dense EXACTLY.
        let (q, mut k, mut v) = random_qkv(0x4552_0001, n * d, 0.5);
        for block in &plan.blocks {
            let rep = block.members[0];
            let k_rep = k[rep * d..(rep + 1) * d].to_vec();
            let v_rep = v[rep * d..(rep + 1) * d].to_vec();
            for &tok in &block.members[1..] {
                k[tok * d..(tok + 1) * d].copy_from_slice(&k_rep);
                v[tok * d..(tok + 1) * d].copy_from_slice(&v_rep);
            }
        }

        let out_hss = hss_2d_attention_forward_with_plan(&q, &k, &v, n, &cfg, &plan);
        let (out_dense, _) = dense_sdpa_reference(&q, &k, &v, n, &cfg, None, false);
        let diff = max_abs_diff(&out_hss, &out_dense);
        assert!(
            diff < 1e-5,
            "block-constant 32x32 HSS diverged from dense (log_mass bias error?): max_diff={diff}"
        );

        // 2. Non-divisible 17x19 grid with unequal boundary tile masses (16, 12, 4, 3).
        let hss_nd = Hss2dConfig {
            text_len: 4,
            h_grid: 17,
            w_grid: 19,
            tile_h: 4,
            tile_w: 4,
            local_radius_h: 0,
            local_radius_w: 0,
            causal_text: false,
        };
        let n_nd = hss_nd.text_len + hss_nd.h_grid * hss_nd.w_grid;
        let plan_nd = Hss2dPlan::build(n_nd, &hss_nd);
        assert!(plan_nd.compression_ratio() > 6.0);
        let (qn, mut kn, mut vn) = random_qkv(0x4552_0002, n_nd * d, 0.5);
        for block in &plan_nd.blocks {
            let rep = block.members[0];
            let k_rep = kn[rep * d..(rep + 1) * d].to_vec();
            let v_rep = vn[rep * d..(rep + 1) * d].to_vec();
            for &tok in &block.members[1..] {
                kn[tok * d..(tok + 1) * d].copy_from_slice(&k_rep);
                vn[tok * d..(tok + 1) * d].copy_from_slice(&v_rep);
            }
        }
        let out_nd = hss_2d_attention_forward_with_plan(&qn, &kn, &vn, n_nd, &cfg, &plan_nd);
        let (dense_nd, _) = dense_sdpa_reference(&qn, &kn, &vn, n_nd, &cfg, None, false);
        let diff_nd = max_abs_diff(&out_nd, &dense_nd);
        assert!(
            diff_nd < 1e-5,
            "non-divisible block-constant HSS diverged from dense: max_diff={diff_nd}"
        );
    }

    #[test]
    fn hss_2d_smooth_field_high_fidelity_and_model_forward() {
        let cfg = tiny_cfg();
        let d = cfg.hidden_size;
        let hss_cfg = Hss2dConfig {
            text_len: 8,
            h_grid: 16,
            w_grid: 16,
            tile_h: 4,
            tile_w: 4,
            local_radius_h: 1,
            local_radius_w: 1,
            causal_text: false,
        };
        let n = hss_cfg.text_len + hss_cfg.h_grid * hss_cfg.w_grid;
        let (q, mut k, mut v) = random_qkv(0x4553_0001, n * d, 0.4);
        // Smooth 2D spatial field over visual tokens plus small high-frequency ripple.
        for r in 0..hss_cfg.h_grid {
            for c in 0..hss_cfg.w_grid {
                let tok = hss_cfg.text_len + r * hss_cfg.w_grid + c;
                let fy = r as f32 / hss_cfg.h_grid as f32;
                let fx = c as f32 / hss_cfg.w_grid as f32;
                for di in 0..d {
                    let phase = di as f32 * 0.23;
                    k[tok * d + di] =
                        0.6 * (std::f32::consts::TAU * (fy + phase)).sin()
                        + 0.4 * (std::f32::consts::TAU * (fx - phase)).cos()
                        + 0.03 * k[tok * d + di];
                    v[tok * d + di] =
                        0.5 * (std::f32::consts::TAU * (fx + fy + phase)).cos()
                        + 0.03 * v[tok * d + di];
                }
            }
        }

        let out_hss = hss_2d_attention_forward(&q, &k, &v, n, &cfg, &hss_cfg);
        let (out_dense, _) = dense_sdpa_reference(&q, &k, &v, n, &cfg, None, false);
        assert!(out_hss.iter().all(|x| x.is_finite()));
        // Text prefix queries must be 100% lossless exact (< 1e-5).
        let txt_diff = max_abs_diff(&out_hss[..hss_cfg.text_len * d], &out_dense[..hss_cfg.text_len * d]);
        assert!(txt_diff < 1e-5, "text query output not lossless exact: max_diff={txt_diff}");
        let cos = cosine_sim(&out_hss, &out_dense);
        assert!(cos > 0.995, "smooth-field 2D HSS cosine too low: {cos}");

        // End-to-end ImageTransformer wrapper check.
        let mut model = ImageTransformer::from_config(cfg.clone());
        model.init_random(13);
        let seq = vec![
            cfg.bos_token,
            5,
            6,
            cfg.sep_image_token,
            cfg.image_id_offset(),
            cfg.image_id_offset() + 1,
            cfg.image_id_offset() + 2,
            cfg.image_id_offset() + 3,
        ];
        let logits = forward_with_hss_2d_attention(&model, &seq, 2, 1, true).expect("hss2d");
        assert_eq!(logits.len(), seq.len() * cfg.vocab_image);
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn tropical_causal_and_bidirectional_forward_backward_and_decode_parity() {
        let cfg = ImageTransformerConfig {
            hidden_size: 16,
            num_heads: 2,
            ..tiny_cfg()
        };
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let n = 12;
        let top_k = 5;
        let pinned_prefix = 3;

        let (q, k, v) = random_qkv(0x7091_CA11, n * d, 0.5);
        let (grad_out, _, _) = random_qkv(0x7091_CA22, n * d, 0.3);

        // 1. Causal tropical attention preserves causality, pinned prefix, self, and matches decode_head.
        let causal_out =
            tropical_causal_attention_forward(&q, &k, &v, n, &cfg, top_k, pinned_prefix);
        for hi in 0..h {
            let mut qh = vec![0.0_f32; n * dh];
            let mut kh = vec![0.0_f32; n * dh];
            let mut vh = vec![0.0_f32; n * dh];
            extract_head(&q, n, d, dh, hi, &mut qh);
            extract_head(&k, n, d, dh, hi, &mut kh);
            extract_head(&v, n, d, dh, hi, &mut vh);

            for qi in 0..n {
                let cands = &causal_out.candidates[hi][qi];
                assert!(cands.iter().all(|&kj| kj <= qi), "causal violation at qi={qi}");
                assert!(cands.contains(&qi), "self token missing at qi={qi}");
                for p in 0..pinned_prefix.min(qi + 1) {
                    assert!(cands.contains(&p), "pinned prefix {p} missing at qi={qi}");
                }
                if qi + 1 > top_k {
                    assert_eq!(cands.len(), top_k, "expected top_k={top_k} cands at qi={qi}");
                }

                // Single-token decode step must match full causal forward bit-closely!
                let mut oh_step = vec![0.0_f32; dh];
                tropical_causal_attention_decode_head(
                    &qh[qi * dh..(qi + 1) * dh],
                    &kh[..(qi + 1) * dh],
                    &vh[..(qi + 1) * dh],
                    1,
                    qi,
                    dh,
                    top_k,
                    pinned_prefix,
                    &mut oh_step,
                );
                let ref_row = &causal_out.out_pre_o[qi * d + hi * dh..qi * d + (hi + 1) * dh];
                for di in 0..dh {
                    assert!(
                        (oh_step[di] - ref_row[di]).abs() < 1e-6,
                        "tropical decode parity mismatch hi={hi} qi={qi} di={di}"
                    );
                }
            }
        }
        let (gq, gk, gv) =
            tropical_causal_attention_backward(&q, &k, &v, &causal_out, &grad_out, n, &cfg);
        assert!(gq.iter().all(|x| x.is_finite()));
        assert!(gk.iter().all(|x| x.is_finite()));
        assert!(gv.iter().all(|x| x.is_finite()));

        // 2. Bidirectional tropical attention finite-difference backward on fixed candidate graph.
        let bh = 2;
        let seq_len = 10;
        let (mut q_h, mut k_h, mut v_h) = random_qkv(0xB1D1_0001, bh * seq_len * dh, 0.4);
        let (go_h, _, _) = random_qkv(0xB1D1_0002, bh * seq_len * dh, 0.3);
        let bi_out =
            tropical_bidirectional_attention_forward(&q_h, &k_h, &v_h, bh, seq_len, dh, 5, 2);
        let (bgq, bgk, bgv) =
            tropical_bidirectional_attention_backward(&q_h, &k_h, &v_h, &bi_out, &go_h, bh, seq_len, dh);

        let scale = 1.0_f32 / (dh as f32).sqrt();
        let eval_fixed = |qh_: &[f32], kh_: &[f32], vh_: &[f32]| -> f64 {
            let mut sum = 0.0_f64;
            for b in 0..bh {
                let base = b * seq_len * dh;
                for qi in 0..seq_len {
                    let kept = &bi_out.candidates[b][qi];
                    let q_row = &qh_[base + qi * dh..base + (qi + 1) * dh];
                    let mut sc = vec![0.0_f32; kept.len()];
                    let mut mx = f32::NEG_INFINITY;
                    for (idx, &kj) in kept.iter().enumerate() {
                        let k_row = &kh_[base + kj * dh..base + (kj + 1) * dh];
                        let s: f32 = (0..dh).map(|di| q_row[di] * k_row[di]).sum::<f32>() * scale;
                        sc[idx] = s;
                        if s > mx { mx = s; }
                    }
                    let mut denom = 0.0_f32;
                    for s in &mut sc { *s = (*s - mx).exp(); denom += *s; }
                    for s in &mut sc { *s /= denom; }
                    let go_row = &go_h[base + qi * dh..base + (qi + 1) * dh];
                    for (idx, &kj) in kept.iter().enumerate() {
                        let v_row = &vh_[base + kj * dh..base + (kj + 1) * dh];
                        for di in 0..dh {
                            sum += (sc[idx] as f64) * (v_row[di] as f64) * (go_row[di] as f64);
                        }
                    }
                }
            }
            sum
        };

        let eps = 2e-3_f32;
        for idx in [0, 7, seq_len * dh + 3, bh * seq_len * dh - 1] {
            let oq = q_h[idx];
            q_h[idx] = oq + eps;
            let lp = eval_fixed(&q_h, &k_h, &v_h);
            q_h[idx] = oq - eps;
            let lm = eval_fixed(&q_h, &k_h, &v_h);
            q_h[idx] = oq;
            let num = (lp - lm) / (2.0 * eps as f64);
            assert!((num - bgq[idx] as f64).abs() < 2e-3, "bi grad_q[{idx}] mismatch");

            let ok = k_h[idx];
            k_h[idx] = ok + eps;
            let lp = eval_fixed(&q_h, &k_h, &v_h);
            k_h[idx] = ok - eps;
            let lm = eval_fixed(&q_h, &k_h, &v_h);
            k_h[idx] = ok;
            let num = (lp - lm) / (2.0 * eps as f64);
            assert!((num - bgk[idx] as f64).abs() < 2e-3, "bi grad_k[{idx}] mismatch");

            let ov = v_h[idx];
            v_h[idx] = ov + eps;
            let lp = eval_fixed(&q_h, &k_h, &v_h);
            v_h[idx] = ov - eps;
            let lm = eval_fixed(&q_h, &k_h, &v_h);
            v_h[idx] = ov;
            let num = (lp - lm) / (2.0 * eps as f64);
            assert!((num - bgv[idx] as f64).abs() < 2e-3, "bi grad_v[{idx}] mismatch");
        }
    }
}
