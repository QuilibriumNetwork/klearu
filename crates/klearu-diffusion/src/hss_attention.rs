//! Multi-Scale Hierarchical Semiseparable (HSS) 2D/3D Attention for CPU inference.
//!
//! Approximates dense `O(N^2)` visual self-attention in `O(N * (M_near + N / B))`
//! time by splitting the `T × H × W` visual grid into `(tile_t, tile_h, tile_w)`
//! blocks and evaluating each query tile against:
//! 1. **Pinned text tokens** at full resolution (`bias = 0.0`),
//! 2. **Near-field visual blocks** within Chebyshev tile radius
//!    `(local_radius_t, local_radius_h, local_radius_w)` at full resolution (`bias = 0.0`),
//! 3. **Far-field visual blocks** pooled to a single block-mean `(K̄_b, V̄_b)` token
//!    with **exact additive log-multiplicity bias** `ln(m_b)` in the softmax logits:
//!
//!    ```text
//!    sum_{j in B} exp(q · k_j / sqrt(d)) ≈ m_b * exp(q · k̄_b / sqrt(d))
//!                                        = exp(q · k̄_b / sqrt(d) + ln(m_b))
//!    ```
//!
//! When keys and values are constant within each far-field block, HSS attention
//! recovers exact dense attention to floating-point machine precision even at
//! `> 4×`–`10×` pair compression and across non-divisible boundary tiles.
//!
//! Supports:
//! - 2D images (`grid_t = 1`: SDXL, Flux, HiDream, Krea 2) and 3D video (`grid_t >= 1`: Wan),
//! - Grouped-Query Attention (GQA: arbitrary `num_heads % num_kv_heads == 0`),
//! - Optional pinned text prefix (`text_at_end = false`, `[text | grid]`) or
//!   suffix (`text_at_end = true`, `[grid | text]`),
//! - Pure-CPU Rayon head parallelism and BLAS micro-GEMMs via `klearu_accel::blas`.

use klearu_accel::blas::{sgemm_nn, sgemm_nt};
use rayon::prelude::*;

/// Text lengths up to this threshold attend to all visual tokens at full
/// resolution (`O(text_len * seq_len)`), guaranteeing 100% lossless text
/// conditioning. Longer text sequences pool visual keys/values by block with
/// exact `log_mass` bias.
pub const TEXT_EXACT_THRESHOLD: usize = 512;

/// Configuration for Multi-Scale HSS 2D/3D attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HssAttentionConfig {
    /// Temporal grid dimension (`1` for 2D images, `>= 1` for 3D video).
    pub grid_t: usize,
    /// Spatial grid height.
    pub grid_h: usize,
    /// Spatial grid width.
    pub grid_w: usize,
    /// Number of pinned text tokens (`0` for pure visual self-attention).
    pub text_len: usize,
    /// Layout of text relative to visual tokens:
    /// - `false`: `[text | grid]` (Flux, HiDream, `klearu-image`),
    /// - `true`: `[grid | text]` (Krea 2).
    pub text_at_end: bool,
    /// Temporal tile / coarse-pool block size (e.g. `1` for 2D, `2` for 3D).
    pub tile_t: usize,
    /// Spatial height tile / coarse-pool block size (e.g. `4`).
    pub tile_h: usize,
    /// Spatial width tile / coarse-pool block size (e.g. `4`).
    pub tile_w: usize,
    /// Near-field Chebyshev radius in **tiles** along time.
    pub local_radius_t: usize,
    /// Near-field Chebyshev radius in **tiles** along height (`1` => 3×3 spatial tile neighborhood).
    pub local_radius_h: usize,
    /// Near-field Chebyshev radius in **tiles** along width (`1` => 3×3 spatial tile neighborhood).
    pub local_radius_w: usize,
}

impl HssAttentionConfig {
    /// Standard 2D image preset (`T = 1`, `4×4` spatial tiles, `3×3` exact tile neighborhood).
    pub fn image_2d(h: usize, w: usize, text_len: usize) -> Self {
        Self {
            grid_t: 1,
            grid_h: h,
            grid_w: w,
            text_len,
            text_at_end: false,
            tile_t: 1,
            tile_h: 4,
            tile_w: 4,
            local_radius_t: 0,
            local_radius_h: 1,
            local_radius_w: 1,
        }
    }

    /// Standard 3D video preset (`2×4×4` spatio-temporal tiles, `(1, 1, 1)` exact tile neighborhood).
    pub fn video_3d(t: usize, h: usize, w: usize) -> Self {
        Self {
            grid_t: t,
            grid_h: h,
            grid_w: w,
            text_len: 0,
            text_at_end: false,
            tile_t: 2,
            tile_h: 4,
            tile_w: 4,
            local_radius_t: 1,
            local_radius_h: 1,
            local_radius_w: 1,
        }
    }

    /// Builder helper to place text tokens at the end (`[grid | text]`) or start (`[text | grid]`).
    pub fn with_text_at_end(mut self, text_at_end: bool) -> Self {
        self.text_at_end = text_at_end;
        self
    }

    /// Builder helper to override `(tile_t, tile_h, tile_w)`.
    pub fn with_tiles(mut self, tile_t: usize, tile_h: usize, tile_w: usize) -> Self {
        self.tile_t = tile_t.max(1);
        self.tile_h = tile_h.max(1);
        self.tile_w = tile_w.max(1);
        self
    }

    /// Builder helper to override `(local_radius_t, local_radius_h, local_radius_w)`.
    pub fn with_local_radius(mut self, rt: usize, rh: usize, rw: usize) -> Self {
        self.local_radius_t = rt;
        self.local_radius_h = rh;
        self.local_radius_w = rw;
        self
    }

    /// Total sequence length `text_len + grid_t * grid_h * grid_w`.
    #[inline]
    pub fn total_seq_len(&self) -> usize {
        self.text_len
            .saturating_add(self.grid_t.saturating_mul(self.grid_h).saturating_mul(self.grid_w))
    }

    /// Parse `KLEARU_HSS_ATTN` for a `(t, h, w)` grid with optional text tokens.
    ///
    /// Accepted values:
    /// - unset / `"0"` / `"false"` / `"off"` / `"no"` -> `None`
    /// - `"1"` / `"true"` / `"on"` / `"yes"` -> default preset for `t == 1` or `t > 1`
    /// - `"<tile_hw>:<radius>"` (e.g. `"4:1"`) -> square spatial tiles and uniform radius
    /// - `"<tile_t>:<tile_hw>:<radius_t>:<radius_hw>"` -> separate temporal & spatial knobs
    /// - `"<tile_t>:<tile_h>:<tile_w>:<radius_t>:<radius_h>:<radius_w>"` -> full 3D control
    pub fn from_env_for_grid(
        t: usize,
        h: usize,
        w: usize,
        text_len: usize,
        text_at_end: bool,
    ) -> Option<Self> {
        Self::from_env_var_for_grid("KLEARU_HSS_ATTN", t, h, w, text_len, text_at_end)
    }

    /// Parse a named environment variable using the same syntax as [`Self::from_env_for_grid`].
    pub fn from_env_var_for_grid(
        var_name: &str,
        t: usize,
        h: usize,
        w: usize,
        text_len: usize,
        text_at_end: bool,
    ) -> Option<Self> {
        let raw = std::env::var(var_name).ok()?;
        Self::parse_env_spec(&raw, t, h, w, text_len, text_at_end)
    }

    /// Parse an HSS specification string without reading process environment variables.
    pub fn parse_env_spec(
        raw: &str,
        t: usize,
        h: usize,
        w: usize,
        text_len: usize,
        text_at_end: bool,
    ) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        let lower = s.to_ascii_lowercase();
        match lower.as_str() {
            "0" | "false" | "off" | "no" => return None,
            "1" | "true" | "on" | "yes" => {
                let mut cfg = if t <= 1 {
                    Self::image_2d(h, w, text_len)
                } else {
                    let mut c = Self::video_3d(t, h, w);
                    c.text_len = text_len;
                    c
                };
                cfg.grid_t = t;
                cfg.text_at_end = text_at_end;
                return Some(cfg);
            }
            _ => {}
        }

        let parts: Vec<usize> = s
            .split(':')
            .map(|p| p.trim().parse::<usize>().ok())
            .collect::<Option<Vec<_>>>()?;

        match parts.as_slice() {
            &[tile_hw, radius] => {
                let thw = tile_hw.max(1);
                let is_2d = t <= 1;
                Some(Self {
                    grid_t: t,
                    grid_h: h,
                    grid_w: w,
                    text_len,
                    text_at_end,
                    tile_t: if is_2d { 1 } else { 2 },
                    tile_h: thw,
                    tile_w: thw,
                    local_radius_t: if is_2d { 0 } else { radius },
                    local_radius_h: radius,
                    local_radius_w: radius,
                })
            }
            &[tile_t, tile_hw, radius_t, radius_hw] => {
                let thw = tile_hw.max(1);
                Some(Self {
                    grid_t: t,
                    grid_h: h,
                    grid_w: w,
                    text_len,
                    text_at_end,
                    tile_t: tile_t.max(1),
                    tile_h: thw,
                    tile_w: thw,
                    local_radius_t: radius_t,
                    local_radius_h: radius_hw,
                    local_radius_w: radius_hw,
                })
            }
            &[tile_t, tile_h, tile_w, radius_t, radius_h, radius_w] => Some(Self {
                grid_t: t,
                grid_h: h,
                grid_w: w,
                text_len,
                text_at_end,
                tile_t: tile_t.max(1),
                tile_h: tile_h.max(1),
                tile_w: tile_w.max(1),
                local_radius_t: radius_t,
                local_radius_h: radius_h,
                local_radius_w: radius_w,
            }),
            _ => None,
        }
    }
}

/// One spatio-temporal tile block in an [`HssPlan`].
#[derive(Debug, Clone)]
pub struct HssBlock {
    /// Block coordinates `(bt, bh, bw)` in tile space.
    pub coord: (usize, usize, usize),
    /// Exact flat sequence indices of visual tokens belonging to this block.
    pub members: Vec<usize>,
    /// Number of member tokens (`members.len()`).
    pub mass: usize,
    /// Exact log-multiplicity bias `ln(mass as f32)` added to far-field logits.
    pub log_mass: f32,
}

/// Precomputed near/far interaction split for one query block in [`HssPlan`].
#[derive(Debug, Clone)]
pub struct HssQueryBlockPlan {
    /// Indices into [`HssPlan::blocks`] attended at full token resolution.
    pub near_blocks: Vec<usize>,
    /// Indices into [`HssPlan::blocks`] attended via coarse block means with `log_mass`.
    pub far_blocks: Vec<usize>,
    /// Pre-flattened sequence indices of all member tokens in `near_blocks`.
    pub near_tokens: Vec<usize>,
}

/// Precomputed HSS grid partition and block-interaction topology.
///
/// Build once per `(T, H, W, text_len)` resolution and reuse across all
/// transformer blocks, denoising steps, and attention heads.
#[derive(Debug, Clone)]
pub struct HssPlan {
    pub config: HssAttentionConfig,
    /// Total sequence length `text_len + grid_t * grid_h * grid_w`.
    pub seq_len: usize,
    /// Number of visual tokens `grid_t * grid_h * grid_w`.
    pub grid_len: usize,
    /// Starting sequence index of the visual grid (`text_len` or `0`).
    pub grid_offset: usize,
    /// Starting sequence index of pinned text tokens (`0` or `grid_len`).
    pub text_offset: usize,
    /// Tile grid dimensions `(nt, nh, nw)`.
    pub nt: usize,
    pub nh: usize,
    pub nw: usize,
    /// Disjoint partition of the visual grid into `nt * nh * nw` blocks.
    pub blocks: Vec<HssBlock>,
    /// Per-query-block near/far split aligned 1-to-1 with `blocks`.
    pub query_plans: Vec<HssQueryBlockPlan>,
    max_block_tokens: usize,
    max_eff_keys: usize,
}

impl HssPlan {
    /// Build the spatio-temporal tile partition and near/far block lists once.
    pub fn build(mut config: HssAttentionConfig) -> Self {
        config.tile_t = config.tile_t.max(1);
        config.tile_h = config.tile_h.max(1);
        config.tile_w = config.tile_w.max(1);

        let grid_len = config
            .grid_t
            .saturating_mul(config.grid_h)
            .saturating_mul(config.grid_w);
        let seq_len = config.text_len.saturating_add(grid_len);
        let (text_offset, grid_offset) = if config.text_at_end {
            (grid_len, 0)
        } else {
            (0, config.text_len)
        };

        if grid_len == 0 {
            return Self {
                config,
                seq_len,
                grid_len: 0,
                grid_offset,
                text_offset,
                nt: 0,
                nh: 0,
                nw: 0,
                blocks: Vec::new(),
                query_plans: Vec::new(),
                max_block_tokens: 0,
                max_eff_keys: 0,
            };
        }

        let nt = config.grid_t.div_ceil(config.tile_t);
        let nh = config.grid_h.div_ceil(config.tile_h);
        let nw = config.grid_w.div_ceil(config.tile_w);
        let num_blocks = nt * nh * nw;

        let mut blocks = Vec::with_capacity(num_blocks);
        for bt in 0..nt {
            let t0 = bt * config.tile_t;
            let t1 = (t0 + config.tile_t).min(config.grid_t);
            for bh in 0..nh {
                let h0 = bh * config.tile_h;
                let h1 = (h0 + config.tile_h).min(config.grid_h);
                for bw in 0..nw {
                    let w0 = bw * config.tile_w;
                    let w1 = (w0 + config.tile_w).min(config.grid_w);
                    let cap = (t1 - t0) * (h1 - h0) * (w1 - w0);
                    let mut members = Vec::with_capacity(cap);
                    for t in t0..t1 {
                        for h in h0..h1 {
                            let row_base = grid_offset + (t * config.grid_h + h) * config.grid_w;
                            for w in w0..w1 {
                                members.push(row_base + w);
                            }
                        }
                    }
                    let mass = members.len();
                    blocks.push(HssBlock {
                        coord: (bt, bh, bw),
                        members,
                        mass,
                        log_mass: (mass as f32).ln(),
                    });
                }
            }
        }

        let mut query_plans = Vec::with_capacity(num_blocks);
        let mut max_block_tokens = 0usize;
        let mut max_eff_keys = 0usize;

        for qb in &blocks {
            let (qbt, qbh, qbw) = qb.coord;
            let mut near_blocks = Vec::new();
            let mut far_blocks = Vec::new();
            let mut near_tokens = Vec::new();

            for (bi, b) in blocks.iter().enumerate() {
                let (bt, bh, bw) = b.coord;
                if bt.abs_diff(qbt) <= config.local_radius_t
                    && bh.abs_diff(qbh) <= config.local_radius_h
                    && bw.abs_diff(qbw) <= config.local_radius_w
                {
                    near_blocks.push(bi);
                    near_tokens.extend_from_slice(&b.members);
                } else {
                    far_blocks.push(bi);
                }
            }

            let mk = config.text_len + near_tokens.len() + far_blocks.len();
            max_block_tokens = max_block_tokens.max(qb.mass);
            max_eff_keys = max_eff_keys.max(mk);

            query_plans.push(HssQueryBlockPlan {
                near_blocks,
                far_blocks,
                near_tokens,
            });
        }

        Self {
            config,
            seq_len,
            grid_len,
            grid_offset,
            text_offset,
            nt,
            nh,
            nw,
            blocks,
            query_plans,
            max_block_tokens,
            max_eff_keys,
        }
    }

    /// Number of spatio-temporal tiles (`nt * nh * nw`).
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Whether text queries attend to all visual tokens at full resolution.
    #[inline]
    pub fn text_uses_exact_visual(&self) -> bool {
        self.config.text_len <= TEXT_EXACT_THRESHOLD || self.blocks.is_empty()
    }

    /// Total effective `(query, key)` pairs evaluated across the full sequence.
    pub fn effective_pairs(&self) -> usize {
        let mut total = 0usize;
        for (b, qp) in self.blocks.iter().zip(&self.query_plans) {
            let mk = self.config.text_len + qp.near_tokens.len() + qp.far_blocks.len();
            total += b.mass * mk;
        }
        if self.config.text_len > 0 {
            let text_mk = if self.text_uses_exact_visual() {
                self.seq_len
            } else {
                self.config.text_len + self.blocks.len()
            };
            total += self.config.text_len * text_mk;
        }
        total
    }

    /// Ratio of exact dense attention pairs `N^2` to effective HSS pairs evaluated.
    pub fn compression_ratio(&self) -> f32 {
        let eff = self.effective_pairs();
        if eff == 0 {
            1.0
        } else {
            ((self.seq_len as f64) * (self.seq_len as f64) / (eff as f64)) as f32
        }
    }
}

struct KvHeadBuffers {
    /// Contiguous `[seq, head_dim]` keys for one KV head.
    k: Vec<f32>,
    /// Contiguous `[seq, head_dim]` values for one KV head.
    v: Vec<f32>,
    /// Exact block-mean keys `[num_blocks, head_dim]`.
    k_coarse: Vec<f32>,
    /// Exact block-mean values `[num_blocks, head_dim]`.
    v_coarse: Vec<f32>,
}

#[inline]
fn softmax_rows_inplace(scores: &mut [f32], rows: usize, cols: usize, bias: Option<&[f32]>) {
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

/// Multi-Scale HSS 2D/3D self-attention forward pass (pure CPU, BLAS + Rayon).
///
/// Layout conventions (flat LH matching Wan / Flux / HiDream / Krea 2 / SDXL):
/// - `q`: `[seq, num_heads * head_dim]`
/// - `k`: `[seq, num_kv_heads * head_dim]` (natively supports GQA when `num_kv_heads < num_heads`)
/// - `v`: `[seq, num_kv_heads * head_dim]`
/// - `out`: `[seq, num_heads * head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn hss_attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    plan: &HssPlan,
    out: &mut [f32],
) {
    let seq = plan.seq_len;
    assert!(num_heads > 0 && num_kv_heads > 0 && head_dim > 0);
    assert_eq!(
        num_heads % num_kv_heads,
        0,
        "num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
    );
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    assert_eq!(q.len(), seq * q_dim, "q length mismatch");
    assert_eq!(k.len(), seq * kv_dim, "k length mismatch");
    assert_eq!(v.len(), seq * kv_dim, "v length mismatch");
    assert_eq!(out.len(), seq * q_dim, "out length mismatch");

    if seq == 0 {
        return;
    }

    let d = head_dim;
    let num_blocks = plan.blocks.len();
    let heads_per_kv = num_heads / num_kv_heads;
    let scale = 1.0_f32 / (d as f32).sqrt();

    // Step 1 (per KV head, Rayon-parallel): extract contiguous K/V and pool block means.
    let kv_heads: Vec<KvHeadBuffers> = (0..num_kv_heads)
        .into_par_iter()
        .map(|kvh| {
            let h_off = kvh * d;
            let mut kh = vec![0.0_f32; seq * d];
            let mut vh = vec![0.0_f32; seq * d];
            for tok in 0..seq {
                let src = tok * kv_dim + h_off;
                kh[tok * d..(tok + 1) * d].copy_from_slice(&k[src..src + d]);
                vh[tok * d..(tok + 1) * d].copy_from_slice(&v[src..src + d]);
            }

            let mut k_coarse = vec![0.0_f32; num_blocks * d];
            let mut v_coarse = vec![0.0_f32; num_blocks * d];
            for (bi, block) in plan.blocks.iter().enumerate() {
                let inv_m = 1.0_f32 / (block.mass as f32);
                let kc = &mut k_coarse[bi * d..(bi + 1) * d];
                let vc = &mut v_coarse[bi * d..(bi + 1) * d];
                for &tok in &block.members {
                    let ks = &kh[tok * d..(tok + 1) * d];
                    let vs = &vh[tok * d..(tok + 1) * d];
                    for di in 0..d {
                        kc[di] += ks[di];
                        vc[di] += vs[di];
                    }
                }
                for di in 0..d {
                    kc[di] *= inv_m;
                    vc[di] *= inv_m;
                }
            }

            KvHeadBuffers {
                k: kh,
                v: vh,
                k_coarse,
                v_coarse,
            }
        })
        .collect();

    let text_len = plan.config.text_len;
    let text_off = plan.text_offset;
    let max_q = plan.max_block_tokens;
    let max_k = plan.max_eff_keys;

    // Step 2 & Step 3 (per Q head, Rayon-parallel across heads).
    let per_head: Vec<Vec<f32>> = (0..num_heads)
        .into_par_iter()
        .map(|hi| {
            let kvd = &kv_heads[hi / heads_per_kv];
            let h_off = hi * d;
            let mut oh = vec![0.0_f32; seq * d];

            // Step 2: visual query tiles.
            if num_blocks > 0 {
                let mut q_tile = vec![0.0_f32; max_q * d];
                let mut k_eff = vec![0.0_f32; max_k * d];
                let mut v_eff = vec![0.0_f32; max_k * d];
                let mut log_mass_bias = vec![0.0_f32; max_k];
                let mut scores = vec![0.0_f32; max_q * max_k];
                let mut o_tile = vec![0.0_f32; max_q * d];

                // Pre-populate pinned text keys/values once for all visual tiles (`bias = 0.0`).
                if text_len > 0 {
                    k_eff[..text_len * d]
                        .copy_from_slice(&kvd.k[text_off * d..(text_off + text_len) * d]);
                    v_eff[..text_len * d]
                        .copy_from_slice(&kvd.v[text_off * d..(text_off + text_len) * d]);
                    log_mass_bias[..text_len].fill(0.0);
                }

                for (qb, qp) in plan.blocks.iter().zip(&plan.query_plans) {
                    let mq = qb.mass;
                    for (r, &tok) in qb.members.iter().enumerate() {
                        let src = tok * q_dim + h_off;
                        q_tile[r * d..(r + 1) * d].copy_from_slice(&q[src..src + d]);
                    }

                    let mut col = text_len;
                    for &tok in &qp.near_tokens {
                        k_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.k[tok * d..(tok + 1) * d]);
                        v_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.v[tok * d..(tok + 1) * d]);
                        log_mass_bias[col] = 0.0;
                        col += 1;
                    }
                    for &fb in &qp.far_blocks {
                        k_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.k_coarse[fb * d..(fb + 1) * d]);
                        v_eff[col * d..(col + 1) * d]
                            .copy_from_slice(&kvd.v_coarse[fb * d..(fb + 1) * d]);
                        log_mass_bias[col] = plan.blocks[fb].log_mass;
                        col += 1;
                    }
                    let mk = col;

                    let sc = &mut scores[..mq * mk];
                    sgemm_nt(
                        mq,
                        mk,
                        d,
                        scale,
                        &q_tile[..mq * d],
                        d,
                        &k_eff[..mk * d],
                        d,
                        0.0,
                        sc,
                        mk,
                    );
                    softmax_rows_inplace(sc, mq, mk, Some(&log_mass_bias[..mk]));
                    sgemm_nn(
                        mq,
                        d,
                        mk,
                        1.0,
                        sc,
                        mk,
                        &v_eff[..mk * d],
                        d,
                        0.0,
                        &mut o_tile[..mq * d],
                        d,
                    );

                    for (r, &tok) in qb.members.iter().enumerate() {
                        oh[tok * d..(tok + 1) * d]
                            .copy_from_slice(&o_tile[r * d..(r + 1) * d]);
                    }
                }
            }

            // Step 3: text queries (exact over all tokens when `text_len <= TEXT_EXACT_THRESHOLD`,
            // or exact text + mass-weighted coarse visual blocks when `text_len` is huge).
            if text_len > 0 {
                const Q_CHUNK: usize = 64;
                let mut q_txt = vec![0.0_f32; Q_CHUNK.min(text_len) * d];

                if plan.text_uses_exact_visual() {
                    let mut sc_buf = vec![0.0_f32; Q_CHUNK.min(text_len) * seq];
                    let mut t0 = 0;
                    while t0 < text_len {
                        let t1 = (t0 + Q_CHUNK).min(text_len);
                        let chunk = t1 - t0;
                        for r in 0..chunk {
                            let tok = text_off + t0 + r;
                            let src = tok * q_dim + h_off;
                            q_txt[r * d..(r + 1) * d].copy_from_slice(&q[src..src + d]);
                        }
                        let sc = &mut sc_buf[..chunk * seq];
                        sgemm_nt(
                            chunk,
                            seq,
                            d,
                            scale,
                            &q_txt[..chunk * d],
                            d,
                            &kvd.k,
                            d,
                            0.0,
                            sc,
                            seq,
                        );
                        softmax_rows_inplace(sc, chunk, seq, None);
                        sgemm_nn(
                            chunk,
                            d,
                            seq,
                            1.0,
                            sc,
                            seq,
                            &kvd.v,
                            d,
                            0.0,
                            &mut oh[(text_off + t0) * d..(text_off + t1) * d],
                            d,
                        );
                        t0 = t1;
                    }
                } else {
                    let mk = text_len + num_blocks;
                    let mut k_txt = vec![0.0_f32; mk * d];
                    let mut v_txt = vec![0.0_f32; mk * d];
                    let mut b_txt = vec![0.0_f32; mk];
                    k_txt[..text_len * d]
                        .copy_from_slice(&kvd.k[text_off * d..(text_off + text_len) * d]);
                    v_txt[..text_len * d]
                        .copy_from_slice(&kvd.v[text_off * d..(text_off + text_len) * d]);
                    k_txt[text_len * d..mk * d].copy_from_slice(&kvd.k_coarse);
                    v_txt[text_len * d..mk * d].copy_from_slice(&kvd.v_coarse);
                    for (bi, b) in plan.blocks.iter().enumerate() {
                        b_txt[text_len + bi] = b.log_mass;
                    }

                    let mut sc_buf = vec![0.0_f32; Q_CHUNK.min(text_len) * mk];
                    let mut t0 = 0;
                    while t0 < text_len {
                        let t1 = (t0 + Q_CHUNK).min(text_len);
                        let chunk = t1 - t0;
                        for r in 0..chunk {
                            let tok = text_off + t0 + r;
                            let src = tok * q_dim + h_off;
                            q_txt[r * d..(r + 1) * d].copy_from_slice(&q[src..src + d]);
                        }
                        let sc = &mut sc_buf[..chunk * mk];
                        sgemm_nt(
                            chunk,
                            mk,
                            d,
                            scale,
                            &q_txt[..chunk * d],
                            d,
                            &k_txt,
                            d,
                            0.0,
                            sc,
                            mk,
                        );
                        softmax_rows_inplace(sc, chunk, mk, Some(&b_txt));
                        sgemm_nn(
                            chunk,
                            d,
                            mk,
                            1.0,
                            sc,
                            mk,
                            &v_txt,
                            d,
                            0.0,
                            &mut oh[(text_off + t0) * d..(text_off + t1) * d],
                            d,
                        );
                        t0 = t1;
                    }
                }
            }

            oh
        })
        .collect();

    // Scatter per-head outputs back to flat `[seq, num_heads * head_dim]` layout.
    out.par_chunks_mut(q_dim).enumerate().for_each(|(tok, out_row)| {
        for (hi, oh) in per_head.iter().enumerate() {
            out_row[hi * d..(hi + 1) * d].copy_from_slice(&oh[tok * d..(tok + 1) * d]);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// Naive exact dense GQA attention reference in flat `[seq, heads * head_dim]` layout.
    fn dense_gqa_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let heads_per_kv = num_heads / num_kv_heads;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let mut out = vec![0.0_f32; seq * q_dim];
        let mut scores = vec![0.0_f32; seq];

        for hi in 0..num_heads {
            let kvh = hi / heads_per_kv;
            for qi in 0..seq {
                let q_off = qi * q_dim + hi * head_dim;
                let mut max_s = f32::NEG_INFINITY;
                for kj in 0..seq {
                    let k_off = kj * kv_dim + kvh * head_dim;
                    let mut dot = 0.0_f32;
                    for di in 0..head_dim {
                        dot += q[q_off + di] * k[k_off + di];
                    }
                    let sc = dot * scale;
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
                let o_off = qi * q_dim + hi * head_dim;
                for (kj, &w_unnorm) in scores.iter().enumerate() {
                    let w = w_unnorm * inv;
                    let v_off = kj * kv_dim + kvh * head_dim;
                    for di in 0..head_dim {
                        out[o_off + di] += w * v[v_off + di];
                    }
                }
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (x, y) in a.iter().zip(b) {
            dot += (*x as f64) * (*y as f64);
            na += (*x as f64) * (*x as f64);
            nb += (*y as f64) * (*y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    #[test]
    fn hss_exact_when_local_radius_covers_full_grid() {
        let cases = [
            // Pure 2D image
            HssAttentionConfig::image_2d(8, 8, 0).with_local_radius(0, 4, 4),
            // 2D image with text prefix `[text | grid]`
            HssAttentionConfig::image_2d(7, 5, 10)
                .with_tiles(1, 3, 3)
                .with_local_radius(0, 4, 4),
            // 2D image with text suffix `[grid | text]` (Krea 2 layout)
            HssAttentionConfig::image_2d(7, 5, 10)
                .with_text_at_end(true)
                .with_tiles(1, 3, 3)
                .with_local_radius(0, 4, 4),
            // Non-divisible 3D video `(T=3, H=6, W=5)`
            HssAttentionConfig::video_3d(3, 6, 5)
                .with_tiles(2, 4, 4)
                .with_local_radius(4, 4, 4),
        ];

        for (ci, cfg) in cases.iter().enumerate() {
            let plan = HssPlan::build(*cfg);
            assert!(
                (plan.compression_ratio() - 1.0).abs() < 1e-6,
                "case {ci}: expected 1.0x compression when full grid is near, got {}",
                plan.compression_ratio()
            );

            let seq = plan.seq_len;
            let (nh, nkv, hd) = (4, 2, 16);
            let q = rand_vec(100 + ci as u64 * 3, seq * nh * hd, 0.5);
            let k = rand_vec(101 + ci as u64 * 3, seq * nkv * hd, 0.5);
            let v = rand_vec(102 + ci as u64 * 3, seq * nkv * hd, 0.5);

            let mut out = vec![0.0_f32; seq * nh * hd];
            hss_attention_forward(&q, &k, &v, nh, nkv, hd, &plan, &mut out);
            let dense = dense_gqa_reference(&q, &k, &v, seq, nh, nkv, hd);

            let diff = max_abs_diff(&out, &dense);
            assert!(
                diff < 1e-5,
                "case {ci}: full-radius HSS diverged from dense: max_diff={diff}"
            );
        }
    }

    #[test]
    fn hss_exact_on_block_constant_far_field_keys_values() {
        // 1. 32x32 2D grid with 4x4 tiles (8x8 = 64 blocks), radius 1 => >5x compression!
        let cfg = HssAttentionConfig::image_2d(32, 32, 12);
        let plan = HssPlan::build(cfg);
        assert!(
            plan.compression_ratio() > 4.0,
            "expected >4x compression on 32x32, got {:.2}x",
            plan.compression_ratio()
        );
        assert!(plan.query_plans.iter().any(|qp| !qp.far_blocks.is_empty()));

        let seq = plan.seq_len;
        let (nh, nkv, hd) = (4, 4, 16);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let q = rand_vec(0xA001, seq * q_dim, 0.5);
        let mut k = rand_vec(0xA002, seq * kv_dim, 0.5);
        let mut v = rand_vec(0xA003, seq * kv_dim, 0.5);

        // Make K and V constant within each visual block (while Q varies arbitrarily per token).
        for block in &plan.blocks {
            let rep = block.members[0];
            let k_rep = k[rep * kv_dim..(rep + 1) * kv_dim].to_vec();
            let v_rep = v[rep * kv_dim..(rep + 1) * kv_dim].to_vec();
            for &tok in &block.members[1..] {
                k[tok * kv_dim..(tok + 1) * kv_dim].copy_from_slice(&k_rep);
                v[tok * kv_dim..(tok + 1) * kv_dim].copy_from_slice(&v_rep);
            }
        }

        let mut out = vec![0.0_f32; seq * q_dim];
        hss_attention_forward(&q, &k, &v, nh, nkv, hd, &plan, &mut out);
        let dense = dense_gqa_reference(&q, &k, &v, seq, nh, nkv, hd);
        let diff = max_abs_diff(&out, &dense);
        assert!(
            diff < 1e-5,
            "block-constant 32x32 HSS diverged from dense (log_mass bias error?): max_diff={diff}"
        );

        // 2. Non-divisible 3D video `(T=5, H=11, W=9)` with unequal boundary block masses,
        //    radius `(0, 0, 0)` giving >15x compression and exact recovery!
        let cfg3d = HssAttentionConfig::video_3d(5, 11, 9)
            .with_tiles(2, 4, 4)
            .with_local_radius(0, 0, 0);
        let plan3d = HssPlan::build(cfg3d);
        assert!(
            plan3d.compression_ratio() > 8.0,
            "expected >8x compression on 3D non-divisible grid, got {:.2}x",
            plan3d.compression_ratio()
        );
        let seq3d = plan3d.seq_len;
        let q3 = rand_vec(0xB001, seq3d * q_dim, 0.5);
        let mut k3 = rand_vec(0xB002, seq3d * kv_dim, 0.5);
        let mut v3 = rand_vec(0xB003, seq3d * kv_dim, 0.5);
        for block in &plan3d.blocks {
            let rep = block.members[0];
            let k_rep = k3[rep * kv_dim..(rep + 1) * kv_dim].to_vec();
            let v_rep = v3[rep * kv_dim..(rep + 1) * kv_dim].to_vec();
            for &tok in &block.members[1..] {
                k3[tok * kv_dim..(tok + 1) * kv_dim].copy_from_slice(&k_rep);
                v3[tok * kv_dim..(tok + 1) * kv_dim].copy_from_slice(&v_rep);
            }
        }
        let mut out3 = vec![0.0_f32; seq3d * q_dim];
        hss_attention_forward(&q3, &k3, &v3, nh, nkv, hd, &plan3d, &mut out3);
        let dense3 = dense_gqa_reference(&q3, &k3, &v3, seq3d, nh, nkv, hd);
        let diff3 = max_abs_diff(&out3, &dense3);
        assert!(
            diff3 < 1e-5,
            "non-divisible 3D block-constant HSS diverged from dense: max_diff={diff3}"
        );

        // 3. Large text prefix (`text_len > TEXT_EXACT_THRESHOLD`) uses coarse visual
        //    blocks with `log_mass` bias and still recovers exact dense attention on
        //    block-constant visual keys/values.
        let cfg_big_txt = HssAttentionConfig::image_2d(8, 8, TEXT_EXACT_THRESHOLD + 8)
            .with_tiles(1, 4, 4)
            .with_local_radius(0, 0, 0);
        let plan_big = HssPlan::build(cfg_big_txt);
        assert!(!plan_big.text_uses_exact_visual());
        let seq_b = plan_big.seq_len;
        let (nh_b, nkv_b, hd_b) = (2, 1, 8);
        let q_b = rand_vec(0xC001, seq_b * nh_b * hd_b, 0.4);
        let mut k_b = rand_vec(0xC002, seq_b * nkv_b * hd_b, 0.4);
        let mut v_b = rand_vec(0xC003, seq_b * nkv_b * hd_b, 0.4);
        for block in &plan_big.blocks {
            let rep = block.members[0];
            let k_rep = k_b[rep * hd_b..(rep + 1) * hd_b].to_vec();
            let v_rep = v_b[rep * hd_b..(rep + 1) * hd_b].to_vec();
            for &tok in &block.members[1..] {
                k_b[tok * hd_b..(tok + 1) * hd_b].copy_from_slice(&k_rep);
                v_b[tok * hd_b..(tok + 1) * hd_b].copy_from_slice(&v_rep);
            }
        }
        let mut out_b = vec![0.0_f32; seq_b * nh_b * hd_b];
        hss_attention_forward(&q_b, &k_b, &v_b, nh_b, nkv_b, hd_b, &plan_big, &mut out_b);
        let dense_b = dense_gqa_reference(&q_b, &k_b, &v_b, seq_b, nh_b, nkv_b, hd_b);
        let diff_b = max_abs_diff(&out_b, &dense_b);
        assert!(
            diff_b < 1e-5,
            "large-text coarse-visual HSS diverged from dense: max_diff={diff_b}"
        );
    }

    #[test]
    fn hss_gqa_3d_video_and_text_layouts_high_fidelity() {
        // GQA: 8 query heads, 2 KV heads, head_dim = 16 on 3D video `(T=4, H=8, W=8)`.
        // Use `(1, 2, 2)` tiles with radius `(1, 1, 1)` so `4 × 4 × 4 = 64` blocks have
        // both near-field and far-field interactions across all 3 axes.
        let (nh, nkv, hd) = (8, 2, 16);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;

        for (text_len, text_at_end) in [(0usize, false), (12usize, false), (12usize, true)] {
            let mut cfg = HssAttentionConfig::video_3d(4, 8, 8)
                .with_tiles(1, 2, 2)
                .with_local_radius(1, 1, 1)
                .with_text_at_end(text_at_end);
            cfg.text_len = text_len;
            let plan = HssPlan::build(cfg);
            assert!(
                plan.query_plans.iter().any(|qp| !qp.far_blocks.is_empty()),
                "expected active far blocks"
            );
            assert!(plan.compression_ratio() > 1.5);

            let seq = plan.seq_len;
            let seed_base = (text_len as u64) * 100 + if text_at_end { 50 } else { 0 };
            let q = rand_vec(0xD001 + seed_base, seq * q_dim, 0.4);
            let mut k = rand_vec(0xD002 + seed_base, seq * kv_dim, 0.4);
            let mut v = rand_vec(0xD003 + seed_base, seq * kv_dim, 0.4);

            // Populate visual tokens with a smoothly varying 3D spatio-temporal field
            // plus small local detail (representative of real diffusion latents).
            for t in 0..cfg.grid_t {
                for h in 0..cfg.grid_h {
                    for w in 0..cfg.grid_w {
                        let tok = plan.grid_offset + (t * cfg.grid_h + h) * cfg.grid_w + w;
                        let ft = t as f32 / cfg.grid_t as f32;
                        let fh = h as f32 / cfg.grid_h as f32;
                        let fw = w as f32 / cfg.grid_w as f32;
                        for di in 0..kv_dim {
                            let ph = di as f32 * 0.19;
                            k[tok * kv_dim + di] = 0.5 * (std::f32::consts::TAU * (ft + ph)).sin()
                                + 0.4 * (std::f32::consts::TAU * (fh + fw - ph)).cos()
                                + 0.03 * k[tok * kv_dim + di];
                            v[tok * kv_dim + di] =
                                0.5 * (std::f32::consts::TAU * (ft + fh + fw + ph)).cos()
                                    + 0.03 * v[tok * kv_dim + di];
                        }
                    }
                }
            }

            let mut out = vec![0.0_f32; seq * q_dim];
            hss_attention_forward(&q, &k, &v, nh, nkv, hd, &plan, &mut out);
            assert!(out.iter().all(|x| x.is_finite()), "non-finite HSS output");

            let dense = dense_gqa_reference(&q, &k, &v, seq, nh, nkv, hd);
            let cos = cosine_sim(&out, &dense);
            assert!(
                cos > 0.995,
                "GQA 3D HSS (text_len={text_len}, text_at_end={text_at_end}) cosine too low: {cos}"
            );

            // Text queries must be 100% lossless exact (< 1e-5) for both prefix and suffix layouts!
            if text_len > 0 {
                let lo = plan.text_offset * q_dim;
                let hi = (plan.text_offset + text_len) * q_dim;
                let txt_diff = max_abs_diff(&out[lo..hi], &dense[lo..hi]);
                assert!(
                    txt_diff < 1e-5,
                    "text queries (text_at_end={text_at_end}) diverged from exact dense: {txt_diff}"
                );
            }
        }
    }

    #[test]
    fn parse_env_spec_formats() {
        assert_eq!(HssAttentionConfig::parse_env_spec("", 1, 32, 32, 0, false), None);
        assert_eq!(HssAttentionConfig::parse_env_spec("0", 1, 32, 32, 0, false), None);
        assert_eq!(HssAttentionConfig::parse_env_spec("false", 4, 16, 16, 0, false), None);

        let c_img = HssAttentionConfig::parse_env_spec("1", 1, 32, 32, 77, false).unwrap();
        assert_eq!(c_img, HssAttentionConfig::image_2d(32, 32, 77));

        let c_vid = HssAttentionConfig::parse_env_spec("1", 4, 16, 16, 0, false).unwrap();
        assert_eq!(c_vid, HssAttentionConfig::video_3d(4, 16, 16));

        let c_pair = HssAttentionConfig::parse_env_spec("8:2", 1, 64, 64, 128, true).unwrap();
        assert_eq!((c_pair.tile_t, c_pair.tile_h, c_pair.tile_w), (1, 8, 8));
        assert_eq!(
            (c_pair.local_radius_t, c_pair.local_radius_h, c_pair.local_radius_w),
            (0, 2, 2)
        );
        assert!(c_pair.text_at_end);

        let c_4 = HssAttentionConfig::parse_env_spec("2:4:1:2", 8, 32, 32, 0, false).unwrap();
        assert_eq!((c_4.tile_t, c_4.tile_h, c_4.tile_w), (2, 4, 4));
        assert_eq!((c_4.local_radius_t, c_4.local_radius_h, c_4.local_radius_w), (1, 2, 2));

        let c_6 = HssAttentionConfig::parse_env_spec("2:4:8:1:2:3", 8, 32, 32, 0, false).unwrap();
        assert_eq!((c_6.tile_t, c_6.tile_h, c_6.tile_w), (2, 4, 8));
        assert_eq!((c_6.local_radius_t, c_6.local_radius_h, c_6.local_radius_w), (1, 2, 3));

        assert_eq!(HssAttentionConfig::parse_env_spec("bad:spec", 1, 16, 16, 0, false), None);
    }
}
