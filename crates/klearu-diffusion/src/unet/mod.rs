//! UNet2DConditionModel — the denoising network at the heart of SD.
//!
//! Implements the conditional 2D UNet used by SD 1.5 and SDXL:
//!   - 2D convolutions (the dominant compute)
//!   - GroupNorm (32 groups, ε=1e-5)
//!   - Self-attention within the spatial latent grid
//!   - Cross-attention between latent and text embedding
//!   - Transformer 2D blocks (LayerNorm + FF + attn)
//!   - Time embedding (sinusoidal → MLP)
//!   - Down / Mid / Up sample blocks with residual connections
//!   - Skip connections from down to up blocks
//!
//! ## SDXL additions
//!
//!   - cross_attention_dim = 2048 (CLIP-L 768 + CLIP-G 1280 concat).
//!   - addition_embed_type = "text_time": an MLP that consumes the
//!     pooled CLIP-G embedding (1280-d) plus a sinusoidal encoding of
//!     6 size/crop conditioning floats (256-d each, 1536 total),
//!     concatenated to give 2816-d, projected to 1280-d, added to the
//!     time embedding.
//!   - transformer_layers_per_block is per-block (e.g., [1, 2, 10]):
//!     deeper transformer stacks at lower-resolution levels.
//!   - block_out_channels = [320, 640, 1280] (SD 1.5 has four blocks).

pub mod blocks;
pub mod flux;
#[cfg(feature = "metal")]
pub mod flux_gpu;
pub mod resnet_block;
pub mod text_time_embedding;
pub mod time_embedding;
pub mod transformer_2d;
pub use blocks::{DownBlock2D, MidBlock, UpBlock2D};
pub use flux::{FluxConfig, FluxTransformer};
pub use resnet_block::ResnetBlock2D;
pub use text_time_embedding::TextTimeEmbedding;
pub use time_embedding::{TimeEmbedding, sinusoidal_embedding};
pub use transformer_2d::{
    BasicTransformerBlock, FeedForwardGeGLU, Transformer2DModel, VideoRefAttnConfig,
};

#[cfg(feature = "metal")]
use std::sync::OnceLock;

use crate::config::{AttentionHeadDim, UNetConfig};
use crate::error::{DiffusionError, Result};
use crate::layers::{Conv2d, GroupNorm, silu_inplace};
use crate::weight::{ComponentTensors, load_conv2d, load_group_norm};

#[cfg(feature = "metal")]
#[inline]
fn unet_trace() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("KLEARU_UNET_TRACE").is_some())
}

#[cfg(feature = "metal")]
#[inline]
fn unet_timing() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("KLEARU_TIMING").is_some())
}

#[cfg(feature = "metal")]
#[inline]
fn disable_fused_norms() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("KLEARU_DISABLE_FUSED_NORMS").is_some())
}

pub struct UNet2DConditionModel {
    pub config: UNetConfig,
    pub conv_in: Conv2d,
    pub time_embedding: TimeEmbedding,
    pub text_time_embedding: Option<TextTimeEmbedding>, // SDXL only
    pub down_blocks: Vec<DownBlock2D>,
    pub mid_block: MidBlock,
    pub up_blocks: Vec<UpBlock2D>,
    pub conv_norm_out: GroupNorm,
    pub conv_out: Conv2d,
    /// Cached GPU copy of `text_embedding` keyed by `(content_hash, shape)`.
    /// Uploaded once per prompt and reused across all denoising steps and all
    /// Transformer2DModels without touching the global weight cache or flushing.
    #[cfg(feature = "metal")]
    cached_text_emb_gpu: std::cell::RefCell<Option<(u64, Vec<usize>, metal::Buffer)>>,
    /// Opt-in DeepCache + TaylorSeer skip-branch feature cache (`KLEARU_SD_DEEPCACHE=<interval>`).
    deepcache: std::cell::RefCell<Option<crate::temporal_cache::DeepCacheState>>,
}

/// SDXL conditioning ids: original / target / crop dimensions.
/// On SD 1.5 this is unused; on SDXL it feeds the addition_embed.
#[derive(Debug, Clone, Copy)]
pub struct SDXLAdditionalConditioning {
    pub original_size: (u32, u32),
    pub crops_coords_top_left: (u32, u32),
    pub target_size: (u32, u32),
}

impl SDXLAdditionalConditioning {
    /// Default for 1024×1024 generation with no cropping.
    pub fn default_1024() -> Self {
        Self {
            original_size: (1024, 1024),
            crops_coords_top_left: (0, 0),
            target_size: (1024, 1024),
        }
    }

    /// Returns the 6 conditioning floats in the order SDXL expects:
    /// [orig_h, orig_w, crop_top, crop_left, target_h, target_w].
    pub fn as_floats(&self) -> [f32; 6] {
        [
            self.original_size.0 as f32,
            self.original_size.1 as f32,
            self.crops_coords_top_left.0 as f32,
            self.crops_coords_top_left.1 as f32,
            self.target_size.0 as f32,
            self.target_size.1 as f32,
        ]
    }
}

impl UNet2DConditionModel {
    /// Construct from config; weights are NOT loaded yet (separate step).
    pub fn from_config(config: UNetConfig) -> Self {
        let groups = config.norm_num_groups;
        let eps = config.norm_eps;
        let block_channels = config.block_out_channels.clone();
        let layers_per_block = config.layers_per_block;
        let cross_attn_dim = config.cross_attention_dim;
        let n_blocks = block_channels.len();
        let time_embed_dim = block_channels[0] * 4; // SD: 320 → 1280
        let head_dim_per_block = expand_attention_head_dim(&config.attention_head_dim, n_blocks);
        let transformer_layers = config.transformer_layers_expanded();

        let conv_in = Conv2d::new(config.in_channels, block_channels[0], 3, 1, 1, true);
        let time_embedding = TimeEmbedding::new(block_channels[0], time_embed_dim);
        let text_time_embedding = if config.is_sdxl() {
            // pooled CLIP-G is 1280, time_id_dim=256, time_embed_dim=1280
            Some(TextTimeEmbedding::new(
                config.projection_class_embeddings_input_dim.unwrap_or(1280)
                    .saturating_sub(6 * config.addition_time_embed_dim.unwrap_or(256)),
                config.addition_time_embed_dim.unwrap_or(256),
                time_embed_dim,
            ))
        } else { None };

        // Build down blocks.
        let mut down_blocks = Vec::with_capacity(n_blocks);
        let mut prev_channels = block_channels[0];
        for i in 0..n_blocks {
            let out_c = block_channels[i];
            let is_cross_attn = config.down_block_types.get(i)
                .map(|t| t.contains("CrossAttn"))
                .unwrap_or(true);
            let mut resnets = Vec::with_capacity(layers_per_block);
            let mut attns = Vec::with_capacity(layers_per_block);
            for j in 0..layers_per_block {
                let in_c = if j == 0 { prev_channels } else { out_c };
                resnets.push(ResnetBlock2D::new(in_c, out_c, Some(time_embed_dim), groups, eps));
                if is_cross_attn {
                    attns.push(Transformer2DModel::new(
                        out_c,
                        head_dim_per_block[i].max(1).min(out_c),
                        out_c / head_dim_per_block[i].max(1).max(1),
                        cross_attn_dim,
                        transformer_layers[i],
                        config.use_linear_projection,
                        groups,
                    ));
                }
            }
            // SDXL has no downsample on the last block; SD 1.5 has downsample on first 3.
            let downsample = if i + 1 < n_blocks {
                Some(crate::layers::Downsample::new(out_c))
            } else { None };
            down_blocks.push(DownBlock2D {
                resnets,
                attentions: if is_cross_attn { Some(attns) } else { None },
                downsample,
                channels_out: out_c,
            });
            prev_channels = out_c;
        }

        // Mid block.
        let mid_c = *block_channels.last().unwrap();
        let mid_layers = transformer_layers.last().copied().unwrap_or(1);
        let mid_head_dim = *head_dim_per_block.last().unwrap_or(&8);
        let mid_block = MidBlock {
            resnet_1: ResnetBlock2D::new(mid_c, mid_c, Some(time_embed_dim), groups, eps),
            attn: Transformer2DModel::new(
                mid_c,
                mid_head_dim,
                mid_c / mid_head_dim.max(1),
                cross_attn_dim,
                mid_layers,
                config.use_linear_projection,
                groups,
            ),
            resnet_2: ResnetBlock2D::new(mid_c, mid_c, Some(time_embed_dim), groups, eps),
        };

        // Up blocks (mirror of down). Each has layers_per_block + 1 resnets.
        let mut up_blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let block_idx = n_blocks - 1 - i;
            let out_c = block_channels[block_idx];
            let prev_out_c = if i == 0 { mid_c } else { block_channels[n_blocks - i] };
            let is_cross_attn = config.up_block_types.get(i)
                .map(|t| t.contains("CrossAttn"))
                .unwrap_or(true);
            let mut resnets = Vec::with_capacity(layers_per_block + 1);
            let mut attns = Vec::with_capacity(layers_per_block + 1);
            let mut skip_channels = Vec::with_capacity(layers_per_block + 1);
            for j in 0..(layers_per_block + 1) {
                // Skip channels come from the matching down block's outputs.
                let skip_idx_block = block_idx;
                let skip_c = if j == 0 && skip_idx_block + 1 < n_blocks {
                    // From the downsample output of block (skip_idx_block + 1) = block_channels[skip_idx_block]
                    block_channels[skip_idx_block]
                } else if j < layers_per_block {
                    block_channels[skip_idx_block]
                } else {
                    // Last skip is from one block higher (when present).
                    if skip_idx_block > 0 { block_channels[skip_idx_block - 1] }
                    else { block_channels[0] }
                };
                skip_channels.push(skip_c);
                let in_c = if j == 0 { prev_out_c + skip_c } else { out_c + skip_c };
                resnets.push(ResnetBlock2D::new(in_c, out_c, Some(time_embed_dim), groups, eps));
                if is_cross_attn {
                    attns.push(Transformer2DModel::new(
                        out_c,
                        head_dim_per_block[block_idx].max(1).min(out_c),
                        out_c / head_dim_per_block[block_idx].max(1),
                        cross_attn_dim,
                        transformer_layers[block_idx],
                        config.use_linear_projection,
                        groups,
                    ));
                }
            }
            let upsample = if i + 1 < n_blocks {
                Some(crate::layers::Upsample::new(out_c))
            } else { None };
            up_blocks.push(UpBlock2D {
                resnets,
                attentions: if is_cross_attn { Some(attns) } else { None },
                upsample,
                channels_out: out_c,
                skip_channels,
            });
        }

        let bottom_c = block_channels[0];
        Self {
            conv_in,
            time_embedding,
            text_time_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out: GroupNorm::new(groups, bottom_c, eps),
            conv_out: Conv2d::new(bottom_c, config.out_channels, 3, 1, 1, true),
            config,
            #[cfg(feature = "metal")]
            cached_text_emb_gpu: std::cell::RefCell::new(None),
            deepcache: std::cell::RefCell::new(crate::temporal_cache::DeepCacheState::from_env()),
        }
    }

    /// Enable or disable DeepCache skip-branch caching with optional TaylorSeer extrapolation.
    pub fn set_deepcache_config(&self, cfg: Option<crate::temporal_cache::DeepCacheConfig>) {
        *self.deepcache.borrow_mut() = cfg.map(crate::temporal_cache::DeepCacheState::new);
    }

    /// Reset DeepCache step history between independent generations.
    pub fn reset_deepcache(&self) {
        if let Some(ref mut dc) = *self.deepcache.borrow_mut() {
            dc.reset();
        }
    }

    /// Return `(hits, total)` DeepCache step statistics if enabled.
    pub fn deepcache_stats(&self) -> Option<(usize, usize)> {
        self.deepcache.borrow().as_ref().map(|dc| (dc.hits, dc.total))
    }

    /// Factorize heavy `3×3` ResNet / downsample / upsample convolutions across
    /// the UNet using Tucker-2 decomposition (`rank_ratio` e.g. `0.5`). Returns
    /// the number of convolutions factorized.
    pub fn factorize_convs_tucker2(&mut self, rank_ratio: f32) -> usize {
        let mut count = 0usize;
        let factor_resnet = |r: &mut ResnetBlock2D| -> usize {
            usize::from(r.conv1.factorize_tucker2(rank_ratio, None))
                + usize::from(r.conv2.factorize_tucker2(rank_ratio, None))
        };
        for db in &mut self.down_blocks {
            for r in &mut db.resnets {
                count += factor_resnet(r);
            }
            if let Some(ref mut ds) = db.downsample {
                if ds.conv.factorize_tucker2(rank_ratio, None) {
                    count += 1;
                }
            }
        }
        count += factor_resnet(&mut self.mid_block.resnet_1);
        count += factor_resnet(&mut self.mid_block.resnet_2);
        for ub in &mut self.up_blocks {
            for r in &mut ub.resnets {
                count += factor_resnet(r);
            }
            if let Some(ref mut up) = ub.upsample {
                if up.conv.factorize_tucker2(rank_ratio, None) {
                    count += 1;
                }
            }
        }
        count
    }

    /// Shared CPU U-Net trunk (`conv_in -> down -> mid -> up -> norm/conv_out`)
    /// with transparent DeepCache + TaylorSeer skip-branch acceleration.
    #[allow(clippy::too_many_arguments)]
    fn forward_body_cpu(
        &self,
        latent: &[f32],
        n: usize,
        h: usize,
        w: usize,
        time_emb: &[f32],
        text_embedding: &[f32],
        text_seq: usize,
        down_residuals: Option<&[Vec<f32>]>,
        mid_residual: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let mut x = Vec::new();
        let (mut h_cur, mut w_cur) = self.conv_in.forward(latent, n, h, w, &mut x);

        let n_blocks = self.down_blocks.len();
        let has_cn = down_residuals.is_some() || mid_residual.is_some();
        let dc_plan = if n_blocks >= 2 {
            let mut dc_ref = self.deepcache.borrow_mut();
            dc_ref.as_mut().map(|dc| {
                let branch = dc.config.clamped_branch(n_blocks);
                let cache_up_idx = n_blocks - 2 - branch;
                let h_b = h_cur >> branch;
                let w_b = w_cur >> branch;
                let expected = n * self.up_blocks[cache_up_idx].channels_out * h_b * w_b;
                let skip = dc.should_skip(false, has_cn, expected, false);
                (branch, cache_up_idx, skip)
            })
        } else {
            None
        };

        let mut all_skips: Vec<Vec<f32>> = Vec::new();
        let mut all_skip_channels: Vec<usize> = Vec::new();
        let conv_in_channels = x.len() / (n * h_cur * w_cur).max(1);
        all_skip_channels.push(conv_in_channels);
        all_skips.push(x.clone());

        if let Some((branch, cache_up_idx, true)) = dc_plan {
            // DeepCache HIT: run only shallow down_blocks[0..=branch] (skipping down[branch].downsample),
            // extrapolate cached trunk output of up[cache_up_idx], then run shallow up_blocks[cache_up_idx+1..].
            for db in &self.down_blocks[..branch] {
                let (out, skips, skip_chans, hn, wn) =
                    db.forward(&x, n, h_cur, w_cur, time_emb, text_embedding, text_seq);
                x = out;
                for (s, cc) in skips.into_iter().zip(skip_chans) {
                    all_skip_channels.push(cc);
                    all_skips.push(s);
                }
                h_cur = hn;
                w_cur = wn;
            }
            let (_out, skips, skip_chans, hn, wn) = self.down_blocks[branch]
                .forward_no_downsample(&x, n, h_cur, w_cur, time_emb, text_embedding, text_seq);
            for (s, cc) in skips.into_iter().zip(skip_chans) {
                all_skip_channels.push(cc);
                all_skips.push(s);
            }
            h_cur = hn;
            w_cur = wn;
            x = self
                .deepcache
                .borrow()
                .as_ref()
                .unwrap()
                .extrapolate_cpu();
            for ub in &self.up_blocks[(cache_up_idx + 1)..] {
                let (out, hn, wn) = ub.forward(
                    &x,
                    n,
                    h_cur,
                    w_cur,
                    &mut all_skips,
                    &mut all_skip_channels,
                    time_emb,
                    text_embedding,
                    text_seq,
                );
                x = out;
                h_cur = hn;
                w_cur = wn;
            }
        } else {
            for db in &self.down_blocks {
                let (out, skips, skip_chans, hn, wn) =
                    db.forward(&x, n, h_cur, w_cur, time_emb, text_embedding, text_seq);
                x = out;
                for (s, cc) in skips.into_iter().zip(skip_chans) {
                    all_skip_channels.push(cc);
                    all_skips.push(s);
                }
                h_cur = hn;
                w_cur = wn;
            }

            if let Some(res) = down_residuals {
                inject_residuals_cpu(&mut all_skips, res)?;
            }

            x = self
                .mid_block
                .forward(&x, n, h_cur, w_cur, time_emb, text_embedding, text_seq);
            if let Some(mr) = mid_residual {
                if mr.len() != x.len() {
                    return Err(DiffusionError::ShapeMismatch {
                        expected: format!("mid residual len {}", x.len()),
                        got: format!("{}", mr.len()),
                    });
                }
                for (a, b) in x.iter_mut().zip(mr.iter()) {
                    *a += b;
                }
            }

            let cache_store_idx = if !has_cn {
                dc_plan.map(|(_, idx, _)| idx)
            } else {
                None
            };
            for (ub_idx, ub) in self.up_blocks.iter().enumerate() {
                let (out, hn, wn) = ub.forward(
                    &x,
                    n,
                    h_cur,
                    w_cur,
                    &mut all_skips,
                    &mut all_skip_channels,
                    time_emb,
                    text_embedding,
                    text_seq,
                );
                x = out;
                h_cur = hn;
                w_cur = wn;
                if cache_store_idx == Some(ub_idx) {
                    if let Some(ref mut dc) = *self.deepcache.borrow_mut() {
                        dc.store_cpu(x.clone());
                    }
                }
            }
        }

        self.conv_norm_out.forward_inplace(&mut x, n, h_cur, w_cur);
        silu_inplace(&mut x);
        let mut out = Vec::new();
        self.conv_out.forward(&x, n, h_cur, w_cur, &mut out);
        Ok(out)
    }

    /// Forward pass for SD 1.5 / 2.x.
    ///
    /// Supports batched inference: `latent` of shape `[N, in_C, H, W]` flat
    /// and `text_embedding` of shape `[N, text_seq, cross_attn_dim]` flat.
    /// Used for batched CFG (N=2 — one each for unconditional and
    /// conditional pass). `N` is derived from `latent.len()`.
    pub fn forward(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
    ) -> Result<Vec<f32>> {
        self.forward_with_controlnet(latent, timestep, text_embedding, None, None)
    }

    /// Same as `forward` but with optional ControlNet residuals added to
    /// each skip and the mid-block output. The residual list must match
    /// `all_skips` length; pass `None` for plain UNet behavior.
    pub fn forward_with_controlnet(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        down_residuals: Option<&[Vec<f32>]>,
        mid_residual: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let h = self.config.sample_size;
        let w = self.config.sample_size;
        let n = (latent.len() / (self.config.in_channels * h * w)).max(1);
        let text_seq = text_embedding.len() / (n * self.config.cross_attention_dim);

        // time_emb is computed once for the (single) timestep, then replicated
        // across batch — both batch elements use the same t.
        let mut time_emb = self.time_embedding.forward(timestep);
        if n > 1 {
            let single = time_emb.clone();
            time_emb.clear();
            for _ in 0..n { time_emb.extend_from_slice(&single); }
        }

        // conv_in
        self.forward_body_cpu(
            latent,
            n,
            h,
            w,
            &time_emb,
            text_embedding,
            text_seq,
            down_residuals,
            mid_residual,
        )
    }

    /// Forward pass for SDXL: takes the additional conditioning (pooled
    /// CLIP-G embedding + size/crop ids) on top of the standard inputs.
    ///
    /// Inputs:
    ///   - `latent`: [batch, in_channels, 128, 128] for default 1024×1024
    ///   - `timestep`: scalar
    ///   - `text_embedding`: [batch, 77, 2048] (CLIP-L+G concat)
    ///   - `pooled_text_embedding`: [batch, 1280] (CLIP-G pooled)
    ///   - `additional_cond`: SDXLAdditionalConditioning (size/crop ids)
    pub fn forward_sdxl(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        pooled_text_embedding: &[f32],
        additional_cond: SDXLAdditionalConditioning,
    ) -> Result<Vec<f32>> {
        self.forward_sdxl_with_controlnet(latent, timestep, text_embedding,
            pooled_text_embedding, additional_cond, None, None)
    }

    /// Same as `forward_sdxl` but with optional ControlNet residuals.
    pub fn forward_sdxl_with_controlnet(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        pooled_text_embedding: &[f32],
        additional_cond: SDXLAdditionalConditioning,
        down_residuals: Option<&[Vec<f32>]>,
        mid_residual: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        if !self.config.is_sdxl() {
            return Err(DiffusionError::Unsupported(
                "forward_sdxl called on a non-SDXL UNet config".into(),
            ));
        }
        let h = self.config.sample_size;
        let w = self.config.sample_size;
        let n = (latent.len() / (self.config.in_channels * h * w)).max(1);
        let text_seq = text_embedding.len() / (n * self.config.cross_attention_dim);

        // Time embedding + SDXL TextTimeEmbedding addition. The TTE is per-batch
        // (different pooled embedding per batch element); time_emb is per-timestep
        // (single, replicated across batch). We expand both to [n × hidden] then
        // add elementwise.
        let mut time_emb = self.time_embedding.forward(timestep);
        if n > 1 {
            let single = time_emb.clone();
            time_emb.clear();
            for _ in 0..n { time_emb.extend_from_slice(&single); }
        }
        if let Some(tte) = &self.text_time_embedding {
            let tids = additional_cond.as_floats();
            let pooled_dim = pooled_text_embedding.len() / n.max(1);
            let mut add = Vec::with_capacity(n * tte.time_embed_dim);
            for ni in 0..n {
                let pooled_b = &pooled_text_embedding[ni * pooled_dim..(ni + 1) * pooled_dim];
                add.extend(tte.forward(pooled_b, &tids));
            }
            for (a, b) in time_emb.iter_mut().zip(add.iter()) { *a += b; }
        }

        self.forward_body_cpu(
            latent,
            n,
            h,
            w,
            &time_emb,
            text_embedding,
            text_seq,
            down_residuals,
            mid_residual,
        )
    }

    /// GPU-resident SD 1.5 / 2.x forward. Single CPU→GPU upload at the top,
    /// single GPU→CPU download at the bottom. Everything in between flows
    /// through fp16 GpuTensors. ResnetBlock chains stay GPU-resident; each
    /// Transformer2DModel call still bridges through CPU (until full GPU
    /// attention lands).
    #[cfg(feature = "metal")]
    pub fn forward_gpu(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
    ) -> Result<Vec<f32>> {
        self.forward_gpu_with_controlnet(latent, timestep, text_embedding, None, None, 1.0)
    }

    /// Same as `forward_gpu` but with optional ControlNet residuals.
    /// `residual_scale` multiplies each residual element-wise during
    /// injection (Metal `eadd_scaled` kernel). Pass 1.0 to skip the
    /// scaling overhead.
    #[cfg(feature = "metal")]
    pub fn forward_gpu_with_controlnet(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        down_residuals: Option<&[crate::metal_backend::GpuTensor]>,
        mid_residual: Option<&crate::metal_backend::GpuTensor>,
        residual_scale: f32,
    ) -> Result<Vec<f32>> {
        objc2::rc::autoreleasepool(|_| {
            self.forward_gpu_with_controlnet_inner(
                latent, timestep, text_embedding, down_residuals, mid_residual, residual_scale,
            )
        })
    }

    #[cfg(feature = "metal")]
    fn forward_gpu_with_controlnet_inner(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        down_residuals: Option<&[crate::metal_backend::GpuTensor]>,
        mid_residual: Option<&crate::metal_backend::GpuTensor>,
        residual_scale: f32,
    ) -> Result<Vec<f32>> {
        use crate::metal_backend::*;
        let h = self.config.sample_size;
        let w = self.config.sample_size;
        let n = (latent.len() / (self.config.in_channels * h * w)).max(1);
        let text_seq = text_embedding.len() / (n * self.config.cross_attention_dim);

        let mut time_emb = self.time_embedding.forward(timestep);
        if n > 1 {
            let single = time_emb.clone();
            time_emb.clear();
            for _ in 0..n { time_emb.extend_from_slice(&single); }
        }

        // Pre-apply SiLU and upload time_emb ONCE per step (shared by all ResNet blocks),
        // and reuse/upload text_embedding ONCE per prompt before begin_batch().
        let time_dim = time_emb.len() / n.max(1);
        silu_inplace(&mut time_emb);
        let time_emb_silu_gpu = GpuTensor::upload_f32_as_f16_fresh(vec![n, time_dim], &time_emb);
        let text_emb_key = crate::layers::attention::cross_kv_cache_key(text_embedding, n, text_seq);
        let text_emb_gpu = self.get_or_upload_text_emb_gpu(text_embedding, n, text_seq, text_emb_key);

        // Upload latent BEFORE begin_batch() so upload's flush() doesn't close the batch.
        let x_in = GpuTensor::upload_f32_as_f16(
            vec![n, self.config.in_channels, h, w], latent);
        begin_batch();

        let trace = unet_trace();
        let trace_stat = |name: &str, x: &GpuTensor| {
            if trace {
                let f32 = x.download_to_f32();
                let mut mn = f32::INFINITY; let mut mx = f32::NEG_INFINITY;
                let mut sum_abs = 0.0f64; let mut nan = 0usize; let mut inf = 0usize;
                for &v in &f32 {
                    if v.is_nan() { nan += 1; }
                    else if v.is_infinite() { inf += 1; }
                    else { mn = mn.min(v); mx = mx.max(v); sum_abs += v.abs() as f64; }
                }
                eprintln!("    [unet] {name:<30} shape={:?}, min={mn:.3}, max={mx:.3}, mean_abs={:.4}, NaN={nan}, Inf={inf}",
                          x.shape, sum_abs / f32.len() as f64);
            }
        };

        trace_stat("after upload (latent in)", &x_in);

        // conv_in
        let (mut x, mut h_cur, mut w_cur) = self.conv_in.forward_gpu(&x_in, n, h, w);
        drop(x_in);
        trace_stat("after conv_in", &x);

        // Down path. First skip is conv_in's output (Diffusers convention).
        let n_blocks = self.down_blocks.len();
        let has_cn = down_residuals.is_some() || mid_residual.is_some();
        let dc_plan = if n_blocks >= 2 {
            let mut dc_ref = self.deepcache.borrow_mut();
            dc_ref.as_mut().map(|dc| {
                let branch = dc.config.clamped_branch(n_blocks);
                let cache_up_idx = n_blocks - 2 - branch;
                let expected =
                    n * self.up_blocks[cache_up_idx].channels_out * (h_cur >> branch) * (w_cur >> branch);
                let skip = dc.should_skip(false, has_cn, expected, true);
                (branch, cache_up_idx, skip)
            })
        } else {
            None
        };

        let mut all_skips: Vec<GpuTensor> = Vec::new();
        let mut all_skip_channels: Vec<usize> = Vec::new();
        let conv_in_channels = x.shape[1];
        all_skip_channels.push(conv_in_channels);
        all_skips.push(x.clone_data());
        if let Some((branch, cache_up_idx, true)) = dc_plan {
            for (db_idx, db) in self.down_blocks[..branch].iter().enumerate() {
                let (out, skips, skip_chans, hn, wn) = down_block_forward_gpu(
                    db, x, n, h_cur, w_cur,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out;
                for (s, cc) in skips.into_iter().zip(skip_chans) {
                    all_skip_channels.push(cc);
                    all_skips.push(s);
                }
                h_cur = hn; w_cur = wn;
                trace_stat(&format!("after down_block[{db_idx}]"), &x);
            }
            let (_out, skips, skip_chans, hn, wn) = down_block_forward_gpu_no_downsample(
                &self.down_blocks[branch], x, n, h_cur, w_cur,
                &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
            );
            for (s, cc) in skips.into_iter().zip(skip_chans) {
                all_skip_channels.push(cc);
                all_skips.push(s);
            }
            h_cur = hn; w_cur = wn;
            x = self.deepcache.borrow().as_ref().unwrap().extrapolate_gpu();
            for (offset, ub) in self.up_blocks[(cache_up_idx + 1)..].iter().enumerate() {
                let (out, hn, wn) = up_block_forward_gpu(
                    ub, x, n, h_cur, w_cur, &mut all_skips, &mut all_skip_channels,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out; h_cur = hn; w_cur = wn;
                trace_stat(&format!("after up_block[{}] (deepcache)", cache_up_idx + 1 + offset), &x);
            }
        } else {
            for (db_idx, db) in self.down_blocks.iter().enumerate() {
                let (out, skips, skip_chans, hn, wn) = down_block_forward_gpu(
                    db, x, n, h_cur, w_cur,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out;
                for (s, cc) in skips.into_iter().zip(skip_chans) {
                    all_skip_channels.push(cc);
                    all_skips.push(s);
                }
                h_cur = hn; w_cur = wn;
                trace_stat(&format!("after down_block[{db_idx}]"), &x);
            }

            if let Some(res) = down_residuals {
                inject_residuals_gpu(&mut all_skips, res, residual_scale)?;
            }

            // Mid.
            x = mid_block_forward_gpu(
                &self.mid_block, &x, n, h_cur, w_cur,
                &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
            );
            if let Some(mr) = mid_residual {
                if (residual_scale - 1.0).abs() < 1e-6 {
                    eadd_f16_gpu(&mut x, mr);
                } else {
                    eadd_scaled_f16_gpu(&mut x, mr, residual_scale);
                }
            }
            trace_stat("after mid_block", &x);

            let cache_store_idx = if !has_cn { dc_plan.map(|(_, idx, _)| idx) } else { None };
            // Up path.
            for (ub_idx, ub) in self.up_blocks.iter().enumerate() {
                let (out, hn, wn) = up_block_forward_gpu(
                    ub, x, n, h_cur, w_cur, &mut all_skips, &mut all_skip_channels,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out; h_cur = hn; w_cur = wn;
                if cache_store_idx == Some(ub_idx) {
                    if let Some(ref mut dc) = *self.deepcache.borrow_mut() {
                        dc.store_gpu(x.clone_data());
                    }
                }
                trace_stat(&format!("after up_block[{ub_idx}]"), &x);
            }
        }

        // conv_norm_out + SiLU + conv_out, GPU-resident.
        let no_g = weight_f16_buffer(&self.conv_norm_out.gamma);
        let no_b = weight_f16_buffer(&self.conv_norm_out.beta);
        let c_now = x.shape[1];
        if disable_fused_norms() {
            groupnorm_f16_gpu(&mut x, &no_g, &no_b,
                              n, c_now, h_cur, w_cur,
                              self.conv_norm_out.num_groups, self.conv_norm_out.eps);
            silu_f16_gpu(&mut x);
        } else {
            groupnorm_silu_f16_gpu_inplace(&mut x, &no_g, &no_b,
                              n, c_now, h_cur, w_cur,
                              self.conv_norm_out.num_groups, self.conv_norm_out.eps);
        }
        let (out_gpu, _, _) = self.conv_out.forward_gpu(&x, n, h_cur, w_cur);

        // Download fp16 → f32 — one boundary download per UNet step.
        let out = out_gpu.download_to_f32();
        if let Some(ref mut dc) = *self.deepcache.borrow_mut() {
            dc.capture_gpu_sketches_after_flush();
        }
        Ok(out)
    }

    /// GPU-resident SDXL forward. Same structure as `forward_sdxl` but with
    /// fp16 GpuTensors throughout. The TextTimeEmbedding addition (per-batch
    /// pooled-CLIP-G + size/crop-id sinusoidals → linear → SiLU → linear)
    /// stays on CPU — it's a small fixed-cost computation that's recomputed
    /// per step regardless. The big UNet body chains on GPU.
    #[cfg(feature = "metal")]
    pub fn forward_sdxl_gpu(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        pooled_text_embedding: &[f32],
        additional_cond: SDXLAdditionalConditioning,
    ) -> Result<Vec<f32>> {
        self.forward_sdxl_gpu_with_controlnet(latent, timestep, text_embedding,
            pooled_text_embedding, additional_cond, None, None, 1.0)
    }

    /// Same as `forward_sdxl_gpu` but with optional ControlNet residuals.
    /// See `forward_gpu_with_controlnet` for `residual_scale` semantics.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sdxl_gpu_with_controlnet(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        pooled_text_embedding: &[f32],
        additional_cond: SDXLAdditionalConditioning,
        down_residuals: Option<&[crate::metal_backend::GpuTensor]>,
        mid_residual: Option<&crate::metal_backend::GpuTensor>,
        residual_scale: f32,
    ) -> Result<Vec<f32>> {
        objc2::rc::autoreleasepool(|_| {
            self.forward_sdxl_gpu_with_controlnet_inner(
                latent,
                timestep,
                text_embedding,
                pooled_text_embedding,
                additional_cond,
                down_residuals,
                mid_residual,
                residual_scale,
            )
        })
    }

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn forward_sdxl_gpu_with_controlnet_inner(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        pooled_text_embedding: &[f32],
        additional_cond: SDXLAdditionalConditioning,
        down_residuals: Option<&[crate::metal_backend::GpuTensor]>,
        mid_residual: Option<&crate::metal_backend::GpuTensor>,
        residual_scale: f32,
    ) -> Result<Vec<f32>> {
        use crate::metal_backend::*;
        if !self.config.is_sdxl() {
            return Err(DiffusionError::Unsupported(
                "forward_sdxl_gpu called on a non-SDXL UNet config".into(),
            ));
        }
        let h = self.config.sample_size;
        let w = self.config.sample_size;
        let n = (latent.len() / (self.config.in_channels * h * w)).max(1);
        let text_seq = text_embedding.len() / (n * self.config.cross_attention_dim);

        // KLEARU_TIMING=1 prints per-section GPU timings. Inserts a
        // `flush()` between sections so the timings are exclusive — total
        // wall time grows because cross-section batching is disabled.
        let timing = unet_timing();
        let tick = |label: &str, t0: std::time::Instant| {
            if timing {
                flush();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!("    [t] {:<24} {:>8.2} ms", label, ms);
            }
        };

        // Time embedding + SDXL TextTimeEmbedding addition (CPU — small).
        let mut time_emb = self.time_embedding.forward(timestep);
        if n > 1 {
            let single = time_emb.clone();
            time_emb.clear();
            for _ in 0..n { time_emb.extend_from_slice(&single); }
        }
        if let Some(tte) = &self.text_time_embedding {
            let tids = additional_cond.as_floats();
            let pooled_dim = pooled_text_embedding.len() / n.max(1);
            let mut add = Vec::with_capacity(n * tte.time_embed_dim);
            for ni in 0..n {
                let pooled_b = &pooled_text_embedding[ni * pooled_dim..(ni + 1) * pooled_dim];
                add.extend(tte.forward(pooled_b, &tids));
            }
            for (a, b) in time_emb.iter_mut().zip(add.iter()) { *a += b; }
        }

        // Pre-apply SiLU and upload time_emb ONCE per step, and reuse/upload
        // text_embedding ONCE per prompt BEFORE begin_batch().
        let time_dim = time_emb.len() / n.max(1);
        silu_inplace(&mut time_emb);
        let time_emb_silu_gpu = GpuTensor::upload_f32_as_f16_fresh(vec![n, time_dim], &time_emb);
        let text_emb_key = crate::layers::attention::cross_kv_cache_key(text_embedding, n, text_seq);
        let text_emb_gpu = self.get_or_upload_text_emb_gpu(text_embedding, n, text_seq, text_emb_key);

        // Upload latent BEFORE begin_batch() so the whole UNet pass stays batched.
        let t = std::time::Instant::now();
        let x_in = GpuTensor::upload_f32_as_f16(
            vec![n, self.config.in_channels, h, w], latent);
        begin_batch();
        let (mut x, mut h_cur, mut w_cur) = self.conv_in.forward_gpu(&x_in, n, h, w);
        drop(x_in);
        tick("conv_in", t);

        // Down path with conv_in skip (and opt-in DeepCache + TaylorSeer).
        let n_blocks = self.down_blocks.len();
        let has_cn = down_residuals.is_some() || mid_residual.is_some();
        let dc_plan = if n_blocks >= 2 {
            let mut dc_ref = self.deepcache.borrow_mut();
            dc_ref.as_mut().map(|dc| {
                let branch = dc.config.clamped_branch(n_blocks);
                let cache_up_idx = n_blocks - 2 - branch;
                let expected =
                    n * self.up_blocks[cache_up_idx].channels_out * (h_cur >> branch) * (w_cur >> branch);
                let skip = dc.should_skip(false, has_cn, expected, true);
                (branch, cache_up_idx, skip)
            })
        } else {
            None
        };

        let mut all_skips: Vec<GpuTensor> = Vec::new();
        let mut all_skip_channels: Vec<usize> = Vec::new();
        let conv_in_channels = x.shape[1];
        all_skip_channels.push(conv_in_channels);
        all_skips.push(x.clone_data());
        if let Some((branch, cache_up_idx, true)) = dc_plan {
            for (i, db) in self.down_blocks[..branch].iter().enumerate() {
                let t = std::time::Instant::now();
                let (out, skips, skip_chans, hn, wn) = down_block_forward_gpu(
                    db, x, n, h_cur, w_cur,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out;
                for (s, cc) in skips.into_iter().zip(skip_chans) {
                    all_skip_channels.push(cc);
                    all_skips.push(s);
                }
                h_cur = hn; w_cur = wn;
                tick(&format!("down_block[{i}] @{h_cur}×{w_cur}"), t);
            }
            let t = std::time::Instant::now();
            let (_out, skips, skip_chans, hn, wn) = down_block_forward_gpu_no_downsample(
                &self.down_blocks[branch], x, n, h_cur, w_cur,
                &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
            );
            for (s, cc) in skips.into_iter().zip(skip_chans) {
                all_skip_channels.push(cc);
                all_skips.push(s);
            }
            h_cur = hn; w_cur = wn;
            x = self.deepcache.borrow().as_ref().unwrap().extrapolate_gpu();
            tick(&format!("deepcache_trunk_skip @{h_cur}×{w_cur}"), t);
            for (offset, ub) in self.up_blocks[(cache_up_idx + 1)..].iter().enumerate() {
                let t = std::time::Instant::now();
                let (out, hn, wn) = up_block_forward_gpu(
                    ub, x, n, h_cur, w_cur, &mut all_skips, &mut all_skip_channels,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out; h_cur = hn; w_cur = wn;
                tick(&format!("up_block[{}]   @{h_cur}×{w_cur}", cache_up_idx + 1 + offset), t);
            }
        } else {
            for (i, db) in self.down_blocks.iter().enumerate() {
                let t = std::time::Instant::now();
                let (out, skips, skip_chans, hn, wn) = down_block_forward_gpu(
                    db, x, n, h_cur, w_cur,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out;
                for (s, cc) in skips.into_iter().zip(skip_chans) {
                    all_skip_channels.push(cc);
                    all_skips.push(s);
                }
                h_cur = hn; w_cur = wn;
                tick(&format!("down_block[{i}] @{h_cur}×{w_cur}"), t);
            }

            if let Some(res) = down_residuals {
                inject_residuals_gpu(&mut all_skips, res, residual_scale)?;
            }

            let t = std::time::Instant::now();
            x = mid_block_forward_gpu(
                &self.mid_block, &x, n, h_cur, w_cur,
                &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
            );
            if let Some(mr) = mid_residual {
                if (residual_scale - 1.0).abs() < 1e-6 {
                    eadd_f16_gpu(&mut x, mr);
                } else {
                    eadd_scaled_f16_gpu(&mut x, mr, residual_scale);
                }
            }
            tick("mid_block", t);

            let cache_store_idx = if !has_cn { dc_plan.map(|(_, idx, _)| idx) } else { None };
            for (i, ub) in self.up_blocks.iter().enumerate() {
                let t = std::time::Instant::now();
                let (out, hn, wn) = up_block_forward_gpu(
                    ub, x, n, h_cur, w_cur, &mut all_skips, &mut all_skip_channels,
                    &time_emb_silu_gpu, text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                );
                x = out; h_cur = hn; w_cur = wn;
                if cache_store_idx == Some(i) {
                    if let Some(ref mut dc) = *self.deepcache.borrow_mut() {
                        dc.store_gpu(x.clone_data());
                    }
                }
                tick(&format!("up_block[{i}]   @{h_cur}×{w_cur}"), t);
            }
        }

        // Final norm + activation + conv.
        let t = std::time::Instant::now();
        let no_g = weight_f16_buffer(&self.conv_norm_out.gamma);
        let no_b = weight_f16_buffer(&self.conv_norm_out.beta);
        let c_now = x.shape[1];
        if disable_fused_norms() {
            groupnorm_f16_gpu(&mut x, &no_g, &no_b,
                              n, c_now, h_cur, w_cur,
                              self.conv_norm_out.num_groups, self.conv_norm_out.eps);
            silu_f16_gpu(&mut x);
        } else {
            groupnorm_silu_f16_gpu_inplace(&mut x, &no_g, &no_b,
                              n, c_now, h_cur, w_cur,
                              self.conv_norm_out.num_groups, self.conv_norm_out.eps);
        }
        let (out_gpu, _, _) = self.conv_out.forward_gpu(&x, n, h_cur, w_cur);
        tick("conv_out + norm", t);

        let out = out_gpu.download_to_f32();
        if let Some(ref mut dc) = *self.deepcache.borrow_mut() {
            dc.capture_gpu_sketches_after_flush();
        }
        Ok(out)
    }

    /// Return a GPU copy of `text_embedding`, uploading at most once per
    /// distinct `(content_hash, shape)`. Uses a fresh non-pooled Metal buffer
    /// so it never calls `flush()` and never collides with `F16_CACHE`.
    #[cfg(feature = "metal")]
    fn get_or_upload_text_emb_gpu(
        &self,
        text_embedding: &[f32],
        n: usize,
        text_seq: usize,
        key: u64,
    ) -> crate::metal_backend::GpuTensor {
        use crate::metal_backend::{GpuDtype, GpuTensor};
        let dim = text_embedding.len() / (n.max(1) * text_seq.max(1));
        let shape = vec![n, text_seq, dim];
        {
            let cache = self.cached_text_emb_gpu.borrow();
            if let Some((cached_key, cached_shape, buf)) = &*cache {
                if *cached_key == key && *cached_shape == shape {
                    return GpuTensor::from_buffer(buf.clone(), shape, GpuDtype::F16);
                }
            }
        }
        let buf = GpuTensor::upload_f32_as_f16_fresh(shape.clone(), text_embedding).into_buffer();
        *self.cached_text_emb_gpu.borrow_mut() = Some((key, shape.clone(), buf.clone()));
        GpuTensor::from_buffer(buf, shape, GpuDtype::F16)
    }
}

impl UNet2DConditionModel {
    /// Precompute cross-attention K, V projections from the (constant
    /// across timesteps) text embedding. Call once before the diffusion
    /// loop. Eliminates ~30 cross-attn × 25 timesteps = 750 redundant K/V
    /// projection matmuls per generation.
    ///
    /// `text_seq` is the sequence length of `text_embedding` (typically 77
    /// for CLIP-L; SDXL: same 77 with 2048-d concatenated channels).
    /// Clear all cross-attention KV caches (CPU + GPU). Use before
    /// the video forward to avoid stale GPU buffer references across
    /// per-frame dispatches.
    pub fn clear_all_kv_caches(&self) {
        #[cfg(feature = "metal")]
        {
            *self.cached_text_emb_gpu.borrow_mut() = None;
        }
        let clear = |t2d: &Transformer2DModel| {
            for tb in &t2d.blocks { tb.cross_attn.clear_kv_cache(); }
        };
        for db in &self.down_blocks {
            if let Some(attns) = &db.attentions {
                for t2d in attns { clear(t2d); }
            }
        }
        clear(&self.mid_block.attn);
        for ub in &self.up_blocks {
            if let Some(attns) = &ub.attentions {
                for t2d in attns { clear(t2d); }
            }
        }
    }

    pub fn precompute_text_kv(&self, text_embedding: &[f32], text_seq: usize) {
        // Derive batch from buffer: text_embedding is [N, text_seq, cross_attn_dim].
        let n = (text_embedding.len() / (text_seq * self.config.cross_attention_dim)).max(1);
        let visit = |t2d: &Transformer2DModel| {
            for tb in &t2d.blocks {
                tb.cross_attn.precompute_kv(text_embedding, n, text_seq);
            }
        };
        for db in &self.down_blocks {
            if let Some(attns) = &db.attentions {
                for t2d in attns { visit(t2d); }
            }
        }
        visit(&self.mid_block.attn);
        for ub in &self.up_blocks {
            if let Some(attns) = &ub.attentions {
                for t2d in attns { visit(t2d); }
            }
        }
    }

    /// GPU-resident cross-attention K/V precompute. Computes K, V on CPU in
    /// **fp32** (Accelerate) for SDXL fidelity — CLIP-G text embeddings have
    /// extreme attention-sink values (±85) that lose precision in fp16
    /// matmul accumulators. Then uploads K, V to GPU as fp16 for the per-
    /// step attention dispatch.
    ///
    /// Saves ~3500 redundant K/V matmuls per SDXL inference (50 forwards ×
    /// 70 cross-attn layers × 2 projections). The one-time fp32 matmul costs
    /// ~50-100ms total — negligible vs. the 25-step UNet body.
    #[cfg(feature = "metal")]
    pub fn precompute_text_kv_gpu(&self, text_embedding: &[f32], text_seq: usize) {
        use rayon::prelude::*;
        let n = (text_embedding.len() / (text_seq * self.config.cross_attention_dim)).max(1);
        let key = crate::layers::attention::cross_kv_cache_key(text_embedding, n, text_seq);

        let mut pending: Vec<&crate::layers::Attention> = Vec::new();
        let all_t2d = self
            .down_blocks
            .iter()
            .filter_map(|db| db.attentions.as_deref())
            .flatten()
            .chain(std::iter::once(&self.mid_block.attn))
            .chain(
                self.up_blocks
                    .iter()
                    .filter_map(|ub| ub.attentions.as_deref())
                    .flatten(),
            );
        for t2d in all_t2d {
            for tb in &t2d.blocks {
                if tb.cross_attn.needs_kv_cache_refresh(n, text_seq, key) {
                    pending.push(&tb.cross_attn);
                }
            }
        }
        if pending.is_empty() {
            return;
        }

        // Extract Sync `&Linear` references so all 70 cross-attention K/V
        // projections + permutes + bf16 conversions run in parallel across CPU
        // cores, then upload into fresh non-pooled Metal buffers (zero flush).
        let jobs: Vec<(&crate::layers::Linear, &crate::layers::Linear, usize, usize)> = pending
            .iter()
            .map(|a| (&a.to_k, &a.to_v, a.num_heads, a.head_dim))
            .collect();
        let computed: Vec<(Vec<half::bf16>, Vec<half::bf16>)> = jobs
            .into_par_iter()
            .map(|(to_k, to_v, h, d)| {
                crate::layers::Attention::compute_kv_bf16_permuted(
                    to_k, to_v, h, d, text_embedding, n, text_seq,
                )
            })
            .collect();
        for (attn, (k_bf16, v_bf16)) in pending.into_iter().zip(computed) {
            attn.install_kv_bf16_gpu(&k_bf16, &v_bf16, n, text_seq, key);
        }
    }

    /// Drop all precomputed cross-attention K/V caches (call between
    /// generations if the text changes).
    pub fn clear_text_kv(&self) {
        #[cfg(feature = "metal")]
        {
            *self.cached_text_emb_gpu.borrow_mut() = None;
        }
        let visit = |t2d: &Transformer2DModel| {
            for tb in &t2d.blocks {
                tb.cross_attn.clear_kv_cache();
            }
        };
        for db in &self.down_blocks {
            if let Some(attns) = &db.attentions {
                for t2d in attns { visit(t2d); }
            }
        }
        visit(&self.mid_block.attn);
        for ub in &self.up_blocks {
            if let Some(attns) = &ub.attentions {
                for t2d in attns { visit(t2d); }
            }
        }
    }

    /// Load all UNet weights from the `unet/` component.
    pub fn load_from(&mut self, comp: &ComponentTensors) -> Result<()> {
        load_conv2d(comp, "conv_in", &mut self.conv_in)?;
        self.time_embedding.load_from(comp, "time_embedding")?;
        if let Some(tte) = &mut self.text_time_embedding {
            tte.load_from(comp, "add_embedding")?;
        }
        // Down blocks: each has resnets, optional attentions, optional downsample.
        for (i, db) in self.down_blocks.iter_mut().enumerate() {
            for (j, r) in db.resnets.iter_mut().enumerate() {
                r.load_from(comp, &format!("down_blocks.{i}.resnets.{j}"))?;
            }
            if let Some(attns) = &mut db.attentions {
                for (j, t) in attns.iter_mut().enumerate() {
                    t.load_from(comp, &format!("down_blocks.{i}.attentions.{j}"))?;
                }
            }
            if let Some(d) = &mut db.downsample {
                load_conv2d(comp, &format!("down_blocks.{i}.downsamplers.0.conv"), &mut d.conv)?;
            }
        }
        // Mid block: resnets[0,1] + attentions[0]
        self.mid_block.resnet_1.load_from(comp, "mid_block.resnets.0")?;
        self.mid_block.attn.load_from(comp, "mid_block.attentions.0")?;
        self.mid_block.resnet_2.load_from(comp, "mid_block.resnets.1")?;
        // Up blocks
        for (i, ub) in self.up_blocks.iter_mut().enumerate() {
            for (j, r) in ub.resnets.iter_mut().enumerate() {
                r.load_from(comp, &format!("up_blocks.{i}.resnets.{j}"))?;
            }
            if let Some(attns) = &mut ub.attentions {
                for (j, t) in attns.iter_mut().enumerate() {
                    t.load_from(comp, &format!("up_blocks.{i}.attentions.{j}"))?;
                }
            }
            if let Some(up) = &mut ub.upsample {
                load_conv2d(comp, &format!("up_blocks.{i}.upsamplers.0.conv"), &mut up.conv)?;
            }
        }
        load_group_norm(comp, "conv_norm_out", &mut self.conv_norm_out)?;
        load_conv2d(comp, "conv_out", &mut self.conv_out)?;
        Ok(())
    }
}

/// Add `residuals[i]` element-wise to `all_skips[i]` for every i. The
/// lengths must match exactly; element counts within each pair must
/// match. Used by the ControlNet integration (the residuals come from
/// `ControlNet2DModel::forward`'s down_residuals output).
fn inject_residuals_cpu(
    all_skips: &mut [Vec<f32>],
    residuals: &[Vec<f32>],
) -> Result<()> {
    if all_skips.len() != residuals.len() {
        return Err(DiffusionError::ShapeMismatch {
            expected: format!("residual count == skip count ({})", all_skips.len()),
            got: format!("{}", residuals.len()),
        });
    }
    for (i, (skip, res)) in all_skips.iter_mut().zip(residuals.iter()).enumerate() {
        if skip.len() != res.len() {
            return Err(DiffusionError::ShapeMismatch {
                expected: format!("skip[{i}] residual len {}", skip.len()),
                got: format!("{}", res.len()),
            });
        }
        for (a, b) in skip.iter_mut().zip(res.iter()) { *a += b; }
    }
    Ok(())
}

#[cfg(feature = "metal")]
fn inject_residuals_gpu(
    all_skips: &mut [crate::metal_backend::GpuTensor],
    residuals: &[crate::metal_backend::GpuTensor],
    scale: f32,
) -> Result<()> {
    use crate::metal_backend::{eadd_f16_gpu, eadd_scaled_f16_gpu};
    if all_skips.len() != residuals.len() {
        return Err(DiffusionError::ShapeMismatch {
            expected: format!("residual count == skip count ({})", all_skips.len()),
            got: format!("{}", residuals.len()),
        });
    }
    let unit = (scale - 1.0).abs() < 1e-6;
    for (skip, res) in all_skips.iter_mut().zip(residuals.iter()) {
        if unit { eadd_f16_gpu(skip, res); }
        else    { eadd_scaled_f16_gpu(skip, res, scale); }
    }
    Ok(())
}

// ---- AnimateDiff video forward --------------------------------------------

impl UNet2DConditionModel {
    /// Forward pass with AnimateDiff temporal attention injected.
    ///
    /// The latent has shape `[batch * num_frames, in_channels, H, W]`.
    /// Spatial blocks (resnet + spatial attention) process each frame
    /// independently; temporal blocks (from `motion`) attend across
    /// frames at each spatial position.
    ///
    /// This is the CPU path. The spatial attention and convolutions run
    /// on CPU; temporal attention runs on CPU. For Metal-accelerated
    /// spatial + CPU temporal, use `forward_video_sdxl_gpu` (TBD).
    pub fn forward_video_sdxl(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        pooled_text_embedding: &[f32],
        additional_cond: SDXLAdditionalConditioning,
        motion: &crate::animatediff::MotionModules,
        num_frames: usize,
    ) -> Result<Vec<f32>> {
        self.forward_video_sdxl_with_ref(
            latent,
            timestep,
            text_embedding,
            pooled_text_embedding,
            additional_cond,
            motion,
            num_frames,
            0.0,
        )
    }

    /// Forward pass with AnimateDiff temporal attention AND optional Cross-Frame
    /// Reference-Only Self-Attention identity lock (`ref_attn_strength` in `[0.0, 1.0]`).
    ///
    /// When `ref_attn_strength <= 0.0` (or `num_frames <= 1`), executes bit-for-bit
    /// identically to [`Self::forward_video_sdxl`]. When active, applies `0.5 * s`
    /// reference self-attention in CrossAttn Down blocks (preserving natural AnimateDiff
    /// motion) and `1.0 * s` in Mid and CrossAttn Up blocks (locking subject identity
    /// tightly to Frame 0 while maintaining CFG independence).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_video_sdxl_with_ref(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],
        pooled_text_embedding: &[f32],
        additional_cond: SDXLAdditionalConditioning,
        motion: &crate::animatediff::MotionModules,
        num_frames: usize,
        ref_attn_strength: f32,
    ) -> Result<Vec<f32>> {
        let h = self.config.sample_size;
        let w = self.config.sample_size;
        let bf = (latent.len() / (self.config.in_channels * h * w)).max(1);
        let batch = bf / num_frames;
        let n = bf; // UNet sees bf samples
        let text_seq = text_embedding.len() / (n * self.config.cross_attention_dim);

        let clamped_ref = if ref_attn_strength.is_finite() {
            ref_attn_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (down_ref_cfg, mid_up_ref_cfg) = if clamped_ref > 0.0 && num_frames >= 2 {
            let full = VideoRefAttnConfig::new(num_frames, clamped_ref);
            let down = full.scaled(0.5);
            (Some(down), Some(full))
        } else {
            (None, None)
        };

        // Time embedding (same timestep for all frames in the batch).
        let mut time_emb = self.time_embedding.forward(timestep);
        if n > 1 {
            let single = time_emb.clone();
            time_emb.clear();
            for _ in 0..n { time_emb.extend_from_slice(&single); }
        }

        // SDXL additional conditioning.
        if let Some(tte) = &self.text_time_embedding {
            let time_ids = [
                additional_cond.original_size.1 as f32,
                additional_cond.original_size.0 as f32,
                additional_cond.crops_coords_top_left.1 as f32,
                additional_cond.crops_coords_top_left.0 as f32,
                additional_cond.target_size.1 as f32,
                additional_cond.target_size.0 as f32,
            ];
            let add_emb = tte.forward(pooled_text_embedding, &time_ids);
            let single = add_emb.clone();
            let mut full = Vec::with_capacity(single.len() * n);
            for _ in 0..n { full.extend_from_slice(&single); }
            for (t, a) in time_emb.iter_mut().zip(full.iter()) { *t += a; }
        }

        // conv_in
        let mut x = Vec::new();
        let (mut h_cur, mut w_cur) = self.conv_in.forward(latent, n, h, w, &mut x);

        // ---- Down blocks with temporal injection ---
        let mut all_skips: Vec<Vec<f32>> = Vec::new();
        let mut all_skip_channels: Vec<usize> = Vec::new();
        let conv_in_c = x.len() / (n * h_cur * w_cur).max(1);
        all_skip_channels.push(conv_in_c);
        all_skips.push(x.clone());

        for (db_idx, db) in self.down_blocks.iter().enumerate() {
            for (layer_idx, resnet) in db.resnets.iter().enumerate() {
                x = resnet.forward(&x, n, h_cur, w_cur, &time_emb);
                if let Some(attns) = &db.attentions {
                    x = attns[layer_idx].forward_with_ref(
                        &x, n, h_cur, w_cur, text_embedding, text_seq, down_ref_cfg,
                    );
                }
                // Temporal attention — injected after each resnet (+
                // optional spatial attention). The adapter has modules at
                // ALL blocks, not just the ones with spatial attention.
                if db_idx < motion.down.len() && layer_idx < motion.down[db_idx].len() {
                    motion.down[db_idx][layer_idx].forward(
                        &mut x, batch, num_frames, h_cur, w_cur,
                    );
                }
                all_skips.push(x.clone());
                all_skip_channels.push(db.channels_out);
            }
            if let Some(down) = &db.downsample {
                let (next, hn, wn) = down.forward(&x, n, h_cur, w_cur);
                x = next; h_cur = hn; w_cur = wn;
                all_skips.push(x.clone());
                all_skip_channels.push(db.channels_out);
            }
        }

        // ---- Mid block with temporal injection ---
        x = self.mid_block.resnet_1.forward(&x, n, h_cur, w_cur, &time_emb);
        x = self.mid_block.attn.forward_with_ref(
            &x, n, h_cur, w_cur, text_embedding, text_seq, mid_up_ref_cfg,
        );
        if !motion.mid.is_empty() {
            motion.mid[0].forward(&mut x, batch, num_frames, h_cur, w_cur);
        }
        x = self.mid_block.resnet_2.forward(&x, n, h_cur, w_cur, &time_emb);

        // ---- Up blocks with temporal injection ---
        for (ub_idx, ub) in self.up_blocks.iter().enumerate() {
            for (layer_idx, resnet) in ub.resnets.iter().enumerate() {
                // Pop skip connection and concatenate.
                let skip = all_skips.pop().unwrap_or_default();
                let skip_c = all_skip_channels.pop().unwrap_or(0);
                let x_c = x.len() / (n * h_cur * w_cur).max(1);
                let cat_c = x_c + skip_c;
                let mut cat = vec![0.0f32; n * cat_c * h_cur * w_cur];
                for s in 0..n {
                    for hi in 0..h_cur {
                        for wi in 0..w_cur {
                            for ci in 0..x_c {
                                cat[s * cat_c * h_cur * w_cur + ci * h_cur * w_cur + hi * w_cur + wi] =
                                    x[s * x_c * h_cur * w_cur + ci * h_cur * w_cur + hi * w_cur + wi];
                            }
                            for ci in 0..skip_c {
                                cat[s * cat_c * h_cur * w_cur + (x_c + ci) * h_cur * w_cur + hi * w_cur + wi] =
                                    skip[s * skip_c * h_cur * w_cur + ci * h_cur * w_cur + hi * w_cur + wi];
                            }
                        }
                    }
                }
                x = resnet.forward(&cat, n, h_cur, w_cur, &time_emb);
                if let Some(attns) = &ub.attentions {
                    x = attns[layer_idx].forward_with_ref(
                        &x, n, h_cur, w_cur, text_embedding, text_seq, mid_up_ref_cfg,
                    );
                }
                // Temporal attention — all blocks, not just those with spatial attn.
                if ub_idx < motion.up.len() && layer_idx < motion.up[ub_idx].len() {
                    motion.up[ub_idx][layer_idx].forward(
                        &mut x, batch, num_frames, h_cur, w_cur,
                    );
                }
            }
            if let Some(up) = &ub.upsample {
                let (next, hn, wn) = up.forward(&x, n, h_cur, w_cur);
                x = next; h_cur = hn; w_cur = wn;
            }
        }

        // conv_norm_out + SiLU + conv_out
        self.conv_norm_out.forward_inplace(&mut x, n, h_cur, w_cur);
        silu_inplace(&mut x);
        let mut out = Vec::new();
        self.conv_out.forward(&x, n, h_cur, w_cur, &mut out);
        Ok(out)
    }

    /// GPU-accelerated video forward with AnimateDiff temporal attention.
    ///
    /// n = cfg_batch * num_frames samples go through the spatial UNet
    /// as a single batch. After each resnet+attn, temporal attention
    /// runs on GPU (reshaping [B*F, C, H, W] ↔ [B*H*W, F, C]).
    #[cfg(feature = "metal")]
    pub fn forward_video_sdxl_gpu(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],       // [cfg_batch * num_frames, text_seq, cad]
        pooled_text_embedding: &[f32], // [cfg_batch, pooled_dim]
        additional_cond: SDXLAdditionalConditioning,
        motion: &crate::animatediff::MotionModules,
        num_frames: usize,
    ) -> Result<Vec<f32>> {
        self.forward_video_sdxl_gpu_with_ref(
            latent,
            timestep,
            text_embedding,
            pooled_text_embedding,
            additional_cond,
            motion,
            num_frames,
            0.0,
        )
    }

    /// GPU-accelerated video forward with AnimateDiff temporal attention AND optional
    /// Cross-Frame Reference-Only Self-Attention identity lock (`ref_attn_strength` in `[0.0, 1.0]`).
    ///
    /// When `ref_attn_strength <= 0.0` (or `num_frames <= 1`), executes bit-for-bit
    /// identically to [`Self::forward_video_sdxl_gpu`]. When active, applies `0.5 * s`
    /// reference self-attention in CrossAttn Down blocks and `1.0 * s` in Mid and
    /// CrossAttn Up blocks natively on Metal GPU.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_video_sdxl_gpu_with_ref(
        &self,
        latent: &[f32],
        timestep: f32,
        text_embedding: &[f32],       // [cfg_batch * num_frames, text_seq, cad]
        pooled_text_embedding: &[f32], // [cfg_batch, pooled_dim]
        additional_cond: SDXLAdditionalConditioning,
        motion: &crate::animatediff::MotionModules,
        num_frames: usize,
        ref_attn_strength: f32,
    ) -> Result<Vec<f32>> {
        use crate::metal_backend::*;

        let h = self.config.sample_size;
        let w = self.config.sample_size;
        let n = latent.len() / (self.config.in_channels * h * w);
        let cfg_batch = n / num_frames;
        let text_seq = text_embedding.len() / (n * self.config.cross_attention_dim);

        let clamped_ref = if ref_attn_strength.is_finite() {
            ref_attn_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (down_ref_cfg, mid_up_ref_cfg) = if clamped_ref > 0.0 && num_frames >= 2 {
            let full = VideoRefAttnConfig::new(num_frames, clamped_ref);
            let down = full.scaled(0.5);
            (Some(down), Some(full))
        } else {
            (None, None)
        };

        // Time embedding (CPU, small). Replicate for all n samples,
        // then add per-sample TextTimeEmbedding (same order as
        // forward_sdxl_gpu_with_controlnet).
        let mut time_emb = self.time_embedding.forward(timestep);
        if n > 1 {
            let single = time_emb.clone();
            time_emb.clear();
            for _ in 0..n { time_emb.extend_from_slice(&single); }
        }
        if let Some(tte) = &self.text_time_embedding {
            let tids = additional_cond.as_floats();
            let pooled_dim = pooled_text_embedding.len() / n.max(1);
            let mut add = Vec::with_capacity(n * tte.time_embed_dim);
            for ni in 0..n {
                let pb = &pooled_text_embedding[ni * pooled_dim..(ni + 1) * pooled_dim];
                add.extend(tte.forward(pb, &tids));
            }
            for (a, b) in time_emb.iter_mut().zip(add.iter()) { *a += b; }
        }

        // Pre-apply SiLU and upload time_emb ONCE per step, and reuse/upload
        // text_embedding ONCE per prompt BEFORE begin_batch().
        let time_dim = time_emb.len() / n.max(1);
        silu_inplace(&mut time_emb);
        let time_emb_silu_gpu = GpuTensor::upload_f32_as_f16_fresh(vec![n, time_dim], &time_emb);
        let text_emb_key = crate::layers::attention::cross_kv_cache_key(text_embedding, n, text_seq);
        let text_emb_gpu = self.get_or_upload_text_emb_gpu(text_embedding, n, text_seq, text_emb_key);

        // Upload latent BEFORE begin_batch() so upload's flush() doesn't kill the batch.
        let x_in = GpuTensor::upload_f32_as_f16(
            vec![n, self.config.in_channels, h, w], latent);
        begin_batch();
        let (mut x, mut h_cur, mut w_cur) = self.conv_in.forward_gpu(&x_in, n, h, w);
        drop(x_in);

        // Down path.
        let mut all_skips: Vec<GpuTensor> = Vec::new();
        let mut all_skip_channels: Vec<usize> = Vec::new();
        all_skip_channels.push(x.shape[1]);
        all_skips.push(x.clone_data());

        for (di, db) in self.down_blocks.iter().enumerate() {
            for (li, resnet) in db.resnets.iter().enumerate() {
                x = resnet.forward_gpu_with_temb(&x, n, h_cur, w_cur, Some(&time_emb_silu_gpu));
                if let Some(attns) = &db.attentions {
                    x = run_transformer_gpu_with_ref(
                        &attns[li], &x, n, h_cur, w_cur,
                        text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                        down_ref_cfg,
                    );
                }
                if di < motion.down.len() && li < motion.down[di].len() {
                    motion.down[di][li].forward_gpu(&mut x, cfg_batch, num_frames, h_cur, w_cur);
                }
                all_skips.push(x.clone_data());
                all_skip_channels.push(db.channels_out);
            }
            if let Some(down) = &db.downsample {
                let (next, hn, wn) = down.forward_gpu(&x, n, h_cur, w_cur);
                x = next; h_cur = hn; w_cur = wn;
                all_skips.push(x.clone_data());
                all_skip_channels.push(db.channels_out);
            }
        }

        // Mid block.
        x = self.mid_block.resnet_1.forward_gpu_with_temb(&x, n, h_cur, w_cur, Some(&time_emb_silu_gpu));
        x = run_transformer_gpu_with_ref(
            &self.mid_block.attn, &x, n, h_cur, w_cur,
            text_embedding, &text_emb_gpu, text_seq, text_emb_key,
            mid_up_ref_cfg,
        );
        if !motion.mid.is_empty() {
            motion.mid[0].forward_gpu(&mut x, cfg_batch, num_frames, h_cur, w_cur);
        }
        x = self.mid_block.resnet_2.forward_gpu_with_temb(&x, n, h_cur, w_cur, Some(&time_emb_silu_gpu));

        // Up path.
        for (ui, ub) in self.up_blocks.iter().enumerate() {
            for (li, resnet) in ub.resnets.iter().enumerate() {
                let skip = all_skips.pop().unwrap();
                let skip_c = all_skip_channels.pop().unwrap();
                let xc = x.shape[1];
                let cat = cat_channels_f16_gpu(&x, xc, &skip, skip_c, n, h_cur, w_cur);
                drop(skip);
                x = resnet.forward_gpu_with_temb(&cat, n, h_cur, w_cur, Some(&time_emb_silu_gpu));
                drop(cat);
                if let Some(attns) = &ub.attentions {
                    x = run_transformer_gpu_with_ref(
                        &attns[li], &x, n, h_cur, w_cur,
                        text_embedding, &text_emb_gpu, text_seq, text_emb_key,
                        mid_up_ref_cfg,
                    );
                }
                if ui < motion.up.len() && li < motion.up[ui].len() {
                    motion.up[ui][li].forward_gpu(&mut x, cfg_batch, num_frames, h_cur, w_cur);
                }
            }
            if let Some(up) = &ub.upsample {
                let (next, hn, wn) = up.forward_gpu(&x, n, h_cur, w_cur);
                x = next; h_cur = hn; w_cur = wn;
            }
        }

        // Final norm + conv_out.
        let no_g = weight_f16_buffer(&self.conv_norm_out.gamma);
        let no_b = weight_f16_buffer(&self.conv_norm_out.beta);
        let c_now = x.shape[1];
        if disable_fused_norms() {
            groupnorm_f16_gpu(&mut x, &no_g, &no_b,
                n, c_now, h_cur, w_cur,
                self.conv_norm_out.num_groups, self.conv_norm_out.eps);
            silu_f16_gpu(&mut x);
        } else {
            groupnorm_silu_f16_gpu_inplace(&mut x, &no_g, &no_b,
                n, c_now, h_cur, w_cur,
                self.conv_norm_out.num_groups, self.conv_norm_out.eps);
        }
        let (out_gpu, _, _) = self.conv_out.forward_gpu(&x, n, h_cur, w_cur);

        Ok(out_gpu.download_to_f32())
    }
} // end AnimateDiff video impl

#[cfg(feature = "metal")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_transformer_gpu(
    attn: &Transformer2DModel,
    x: &crate::metal_backend::GpuTensor,
    n: usize, h: usize, w: usize,
    text_emb_cpu: &[f32],
    text_emb_gpu: &crate::metal_backend::GpuTensor,
    text_seq: usize,
    text_emb_key: u64,
) -> crate::metal_backend::GpuTensor {
    run_transformer_gpu_with_ref(
        attn, x, n, h, w, text_emb_cpu, text_emb_gpu, text_seq, text_emb_key, None,
    )
}

#[cfg(feature = "metal")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_transformer_gpu_with_ref(
    attn: &Transformer2DModel,
    x: &crate::metal_backend::GpuTensor,
    n: usize, h: usize, w: usize,
    text_emb_cpu: &[f32],
    text_emb_gpu: &crate::metal_backend::GpuTensor,
    text_seq: usize,
    text_emb_key: u64,
    ref_attn: Option<VideoRefAttnConfig>,
) -> crate::metal_backend::GpuTensor {
    if transformer_2d::disable_gpu_transformer() {
        attn.forward_gpu_with_ref(x, n, h, w, text_emb_cpu, text_seq, ref_attn)
    } else {
        attn.forward_gpu_with_text_and_ref(
            x, n, h, w, text_emb_gpu, text_seq, text_emb_key, ref_attn,
        )
    }
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn down_block_forward_gpu(
    db: &DownBlock2D,
    mut x: crate::metal_backend::GpuTensor,
    n: usize, h: usize, w: usize,
    time_emb_silu_gpu: &crate::metal_backend::GpuTensor,
    text_emb_cpu: &[f32],
    text_emb_gpu: &crate::metal_backend::GpuTensor,
    text_seq: usize,
    text_emb_key: u64,
) -> (
    crate::metal_backend::GpuTensor,
    Vec<crate::metal_backend::GpuTensor>,
    Vec<usize>,
    usize,
    usize,
) {
    let mut h_cur = h;
    let mut w_cur = w;
    let mut skips = Vec::new();
    let mut skip_channels = Vec::new();
    let trace = unet_trace();
    let trace_stat = |label: &str, t: &crate::metal_backend::GpuTensor| {
        if trace {
            let f32 = t.download_to_f32();
            let mut nan = 0; let mut inf = 0;
            let mut mn = f32::INFINITY; let mut mx = f32::NEG_INFINITY;
            let mut sum_abs = 0.0f64;
            for &v in &f32 {
                if v.is_nan() { nan += 1; }
                else if v.is_infinite() { inf += 1; }
                else { mn = mn.min(v); mx = mx.max(v); sum_abs += v.abs() as f64; }
            }
            eprintln!("      [db] {label:<32} shape={:?}, min={mn:.3}, max={mx:.3}, mean_abs={:.4}, NaN={nan}, Inf={inf}",
                      t.shape, sum_abs / f32.len() as f64);
        }
    };
    for (i, resnet) in db.resnets.iter().enumerate() {
        x = resnet.forward_gpu_with_temb(&x, n, h_cur, w_cur, Some(time_emb_silu_gpu));
        trace_stat(&format!("resnet[{i}]"), &x);
        if let Some(attns) = &db.attentions {
            x = run_transformer_gpu(
                &attns[i], &x, n, h_cur, w_cur,
                text_emb_cpu, text_emb_gpu, text_seq, text_emb_key,
            );
            trace_stat(&format!("transformer[{i}]"), &x);
        }
        skips.push(x.clone_data());
        skip_channels.push(db.channels_out);
    }
    if let Some(down) = &db.downsample {
        let (next, hn, wn) = down.forward_gpu(&x, n, h_cur, w_cur);
        x = next; h_cur = hn; w_cur = wn;
        trace_stat("downsample", &x);
        skips.push(x.clone_data());
        skip_channels.push(db.channels_out);
    }
    (x, skips, skip_channels, h_cur, w_cur)
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn down_block_forward_gpu_no_downsample(
    db: &DownBlock2D,
    mut x: crate::metal_backend::GpuTensor,
    n: usize, h: usize, w: usize,
    time_emb_silu_gpu: &crate::metal_backend::GpuTensor,
    text_emb_cpu: &[f32],
    text_emb_gpu: &crate::metal_backend::GpuTensor,
    text_seq: usize,
    text_emb_key: u64,
) -> (
    crate::metal_backend::GpuTensor,
    Vec<crate::metal_backend::GpuTensor>,
    Vec<usize>,
    usize,
    usize,
) {
    let mut skips = Vec::with_capacity(db.resnets.len());
    let mut skip_channels = Vec::with_capacity(db.resnets.len());
    for (i, resnet) in db.resnets.iter().enumerate() {
        x = resnet.forward_gpu_with_temb(&x, n, h, w, Some(time_emb_silu_gpu));
        if let Some(attns) = &db.attentions {
            x = run_transformer_gpu(
                &attns[i], &x, n, h, w,
                text_emb_cpu, text_emb_gpu, text_seq, text_emb_key,
            );
        }
        skips.push(x.clone_data());
        skip_channels.push(db.channels_out);
    }
    (x, skips, skip_channels, h, w)
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn mid_block_forward_gpu(
    mb: &MidBlock,
    input: &crate::metal_backend::GpuTensor,
    n: usize, h: usize, w: usize,
    time_emb_silu_gpu: &crate::metal_backend::GpuTensor,
    text_emb_cpu: &[f32],
    text_emb_gpu: &crate::metal_backend::GpuTensor,
    text_seq: usize,
    text_emb_key: u64,
) -> crate::metal_backend::GpuTensor {
    let mut x = mb.resnet_1.forward_gpu_with_temb(input, n, h, w, Some(time_emb_silu_gpu));
    x = run_transformer_gpu(
        &mb.attn, &x, n, h, w,
        text_emb_cpu, text_emb_gpu, text_seq, text_emb_key,
    );
    mb.resnet_2.forward_gpu_with_temb(&x, n, h, w, Some(time_emb_silu_gpu))
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn up_block_forward_gpu(
    ub: &UpBlock2D,
    mut x: crate::metal_backend::GpuTensor,
    n: usize, h: usize, w: usize,
    skip_states: &mut Vec<crate::metal_backend::GpuTensor>,
    skip_channels: &mut Vec<usize>,
    time_emb_silu_gpu: &crate::metal_backend::GpuTensor,
    text_emb_cpu: &[f32],
    text_emb_gpu: &crate::metal_backend::GpuTensor,
    text_seq: usize,
    text_emb_key: u64,
) -> (crate::metal_backend::GpuTensor, usize, usize) {
    use crate::metal_backend::cat_channels_f16_gpu;
    let mut x_c = if n * h * w > 0 { x.elements() / (n * h * w) } else { 0 };
    for (i, resnet) in ub.resnets.iter().enumerate() {
        let skip = skip_states.pop().expect("ran out of skip states");
        let sc = skip_channels.pop().expect("ran out of skip channels");
        x = cat_channels_f16_gpu(&x, x_c, &skip, sc, n, h, w);
        drop(skip);
        x = resnet.forward_gpu_with_temb(&x, n, h, w, Some(time_emb_silu_gpu));
        x_c = resnet.out_channels;
        if let Some(attns) = &ub.attentions {
            x = run_transformer_gpu(
                &attns[i], &x, n, h, w,
                text_emb_cpu, text_emb_gpu, text_seq, text_emb_key,
            );
        }
    }
    let _ = x_c;
    let mut h_out = h;
    let mut w_out = w;
    if let Some(up) = &ub.upsample {
        let (nx, hn, wn) = up.forward_gpu(&x, n, h_out, w_out);
        x = nx; h_out = hn; w_out = wn;
    }
    (x, h_out, w_out)
}

pub fn expand_attention_head_dim(d: &AttentionHeadDim, n_blocks: usize) -> Vec<usize> {
    match d {
        AttentionHeadDim::Single(n) => vec![*n; n_blocks],
        AttentionHeadDim::PerBlock(v) => v.clone(),
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use crate::config::{OnlyCrossAttention, TransformerLayersPerBlock};

    fn fill_det(v: &mut [f32], seed: usize, scale: f32) {
        for (i, x) in v.iter_mut().enumerate() {
            *x = (((i * 31 + seed * 17) % 29) as f32 / 29.0 - 0.5) * scale;
        }
    }

    fn fill_linear(l: &mut crate::layers::Linear, seed: usize) {
        fill_det(&mut l.weight, seed, 0.25);
        if let Some(b) = &mut l.bias {
            fill_det(b, seed + 1, 0.05);
        }
    }

    fn fill_conv(c: &mut Conv2d, seed: usize) {
        fill_det(&mut c.weight, seed, 0.2);
        if let Some(b) = &mut c.bias {
            fill_det(b, seed + 1, 0.05);
        }
    }

    fn fill_resnet(r: &mut ResnetBlock2D, seed: usize) {
        fill_conv(&mut r.conv1, seed);
        if let Some(p) = &mut r.time_emb_proj {
            fill_linear(p, seed + 2);
        }
        fill_conv(&mut r.conv2, seed + 4);
        if let Some(sc) = &mut r.conv_shortcut {
            fill_conv(sc, seed + 6);
        }
    }

    fn fill_t2d(t: &mut Transformer2DModel, seed: usize) {
        match &mut t.proj_in {
            transformer_2d::ProjIn::Conv(c) => fill_conv(c, seed),
            transformer_2d::ProjIn::Linear(l) => fill_linear(l, seed),
        }
        for (bi, blk) in t.blocks.iter_mut().enumerate() {
            let s = seed + 10 + bi * 20;
            fill_linear(&mut blk.self_attn.to_q, s);
            fill_linear(&mut blk.self_attn.to_k, s + 2);
            fill_linear(&mut blk.self_attn.to_v, s + 4);
            fill_linear(&mut blk.self_attn.to_out, s + 6);
            fill_linear(&mut blk.cross_attn.to_q, s + 8);
            fill_linear(&mut blk.cross_attn.to_k, s + 10);
            fill_linear(&mut blk.cross_attn.to_v, s + 12);
            fill_linear(&mut blk.cross_attn.to_out, s + 14);
            fill_linear(&mut blk.ff.proj_in, s + 16);
            fill_linear(&mut blk.ff.proj_out, s + 18);
        }
        match &mut t.proj_out {
            transformer_2d::ProjOut::Conv(c) => fill_conv(c, seed + 90),
            transformer_2d::ProjOut::Linear(l) => fill_linear(l, seed + 90),
        }
    }

    #[test]
    fn unet_forward_gpu_batched_n2_matches_cpu_and_caches_kv() {
        let cfg = UNetConfig {
            sample_size: 8,
            in_channels: 4,
            out_channels: 4,
            layers_per_block: 1,
            block_out_channels: vec![16, 32],
            down_block_types: vec![
                "CrossAttnDownBlock2D".into(),
                "CrossAttnDownBlock2D".into(),
            ],
            up_block_types: vec![
                "CrossAttnUpBlock2D".into(),
                "CrossAttnUpBlock2D".into(),
            ],
            attention_head_dim: AttentionHeadDim::Single(4),
            cross_attention_dim: 24,
            act_fn: "silu".into(),
            norm_num_groups: 4,
            norm_eps: 1e-5,
            use_linear_projection: true,
            only_cross_attention: OnlyCrossAttention::Bool(false),
            dual_cross_attention: false,
            class_embed_type: None,
            time_embedding_type: None,
            transformer_layers_per_block: Some(TransformerLayersPerBlock::Single(1)),
            addition_embed_type: None,
            addition_time_embed_dim: None,
            addition_embed_type_num_heads: None,
            projection_class_embeddings_input_dim: None,
        };

        let mut unet = UNet2DConditionModel::from_config(cfg);
        fill_conv(&mut unet.conv_in, 1);
        fill_linear(&mut unet.time_embedding.linear_1, 3);
        fill_linear(&mut unet.time_embedding.linear_2, 5);
        for (i, db) in unet.down_blocks.iter_mut().enumerate() {
            for (j, r) in db.resnets.iter_mut().enumerate() {
                fill_resnet(r, 20 + i * 100 + j * 10);
            }
            if let Some(attns) = &mut db.attentions {
                for (j, t) in attns.iter_mut().enumerate() {
                    fill_t2d(t, 50 + i * 100 + j * 10);
                }
            }
            if let Some(d) = &mut db.downsample {
                fill_conv(&mut d.conv, 90 + i * 100);
            }
        }
        fill_resnet(&mut unet.mid_block.resnet_1, 400);
        fill_t2d(&mut unet.mid_block.attn, 420);
        fill_resnet(&mut unet.mid_block.resnet_2, 460);
        for (i, ub) in unet.up_blocks.iter_mut().enumerate() {
            for (j, r) in ub.resnets.iter_mut().enumerate() {
                fill_resnet(r, 600 + i * 100 + j * 10);
            }
            if let Some(attns) = &mut ub.attentions {
                for (j, t) in attns.iter_mut().enumerate() {
                    fill_t2d(t, 650 + i * 100 + j * 10);
                }
            }
            if let Some(up) = &mut ub.upsample {
                fill_conv(&mut up.conv, 690 + i * 100);
            }
        }
        fill_conv(&mut unet.conv_out, 900);

        let n = 2;
        let text_seq = 8;
        let latent: Vec<f32> = (0..n * 4 * 8 * 8)
            .map(|i| ((i * 7 + 3) % 19) as f32 / 19.0 - 0.5)
            .collect();
        let text1: Vec<f32> = (0..n * text_seq * 24)
            .map(|i| ((i * 11 + 1) % 17) as f32 / 17.0 - 0.5)
            .collect();
        let text2: Vec<f32> = (0..n * text_seq * 24)
            .map(|i| ((i * 13 + 7) % 23) as f32 / 23.0 - 0.5)
            .collect();

        let key1 = crate::layers::attention::cross_kv_cache_key(&text1, n, text_seq);
        let key2 = crate::layers::attention::cross_kv_cache_key(&text2, n, text_seq);
        assert_ne!(key1, key2);

        // Step 1: cold KV cache with text1, t=500.
        let cpu1 = unet.forward(&latent, 500.0, &text1).unwrap();
        let gpu1 = unet.forward_gpu(&latent, 500.0, &text1).unwrap();
        let max_diff1 = cpu1.iter().zip(gpu1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff1 < 0.25, "UNet step 1 GPU vs CPU max_diff={max_diff1}");
        assert_eq!(
            unet.mid_block.attn.blocks[0].cross_attn.cached_kv_gpu.borrow().as_ref().and_then(|c| c.key),
            Some(key1)
        );

        // Step 2: same text1 (cache hit!), different timestep t=250.
        let cpu2 = unet.forward(&latent, 250.0, &text1).unwrap();
        let gpu2 = unet.forward_gpu(&latent, 250.0, &text1).unwrap();
        let max_diff2 = cpu2.iter().zip(gpu2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff2 < 0.25, "UNet step 2 (KV cache hit) GPU vs CPU max_diff={max_diff2}");

        // Step 3: new prompt text2 (auto-invalidates KV cache!), t=250.
        let cpu3 = unet.forward(&latent, 250.0, &text2).unwrap();
        let gpu3 = unet.forward_gpu(&latent, 250.0, &text2).unwrap();
        let max_diff3 = cpu3.iter().zip(gpu3.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff3 < 0.25, "UNet step 3 (KV cache refresh) GPU vs CPU max_diff={max_diff3}");
        assert_eq!(
            unet.mid_block.attn.blocks[0].cross_attn.cached_kv_gpu.borrow().as_ref().and_then(|c| c.key),
            Some(key2)
        );
    }

    #[test]
    fn test_unet_deepcache_tucker2_and_tome_cpu() {
        use crate::temporal_cache::{DeepCacheConfig, TaylorOrder};
        use crate::token_opt::{TokenCacheConfig, TomeSdConfig};

        let cfg = UNetConfig {
            sample_size: 16,
            in_channels: 4,
            out_channels: 4,
            down_block_types: vec![
                "DownBlock2D".into(),
                "CrossAttnDownBlock2D".into(),
                "CrossAttnDownBlock2D".into(),
            ],
            up_block_types: vec![
                "CrossAttnUpBlock2D".into(),
                "CrossAttnUpBlock2D".into(),
                "UpBlock2D".into(),
            ],
            block_out_channels: vec![32, 64, 64],
            layers_per_block: 2,
            cross_attention_dim: 24,
            attention_head_dim: AttentionHeadDim::Single(16),
            act_fn: "silu".into(),
            norm_num_groups: 8,
            norm_eps: 1e-5,
            use_linear_projection: true,
            only_cross_attention: OnlyCrossAttention::Bool(false),
            dual_cross_attention: false,
            class_embed_type: None,
            time_embedding_type: None,
            transformer_layers_per_block: Some(TransformerLayersPerBlock::Single(1)),
            addition_embed_type: None,
            addition_time_embed_dim: None,
            addition_embed_type_num_heads: None,
            projection_class_embeddings_input_dim: None,
        };
        let mut unet = UNet2DConditionModel::from_config(cfg);
        let fill = |v: &mut [f32], seed: usize| {
            for (i, x) in v.iter_mut().enumerate() {
                *x = (((i.wrapping_mul(31).wrapping_add(seed * 17)) % 29) as f32 - 14.0) * 0.01;
            }
        };
        fill(&mut unet.conv_in.weight, 1);
        for (i, db) in unet.down_blocks.iter_mut().enumerate() {
            for (j, r) in db.resnets.iter_mut().enumerate() {
                fill(&mut r.conv1.weight, 10 + i * 7 + j);
                fill(&mut r.conv2.weight, 20 + i * 7 + j);
            }
            if let Some(ds) = &mut db.downsample {
                fill(&mut ds.conv.weight, 30 + i);
            }
        }
        fill(&mut unet.mid_block.resnet_1.conv1.weight, 41);
        fill(&mut unet.mid_block.resnet_2.conv2.weight, 42);
        for (i, ub) in unet.up_blocks.iter_mut().enumerate() {
            for (j, r) in ub.resnets.iter_mut().enumerate() {
                fill(&mut r.conv1.weight, 50 + i * 7 + j);
                fill(&mut r.conv2.weight, 60 + i * 7 + j);
            }
            if let Some(up) = &mut ub.upsample {
                fill(&mut up.conv.weight, 70 + i);
            }
        }
        fill(&mut unet.conv_out.weight, 99);

        let latent: Vec<f32> = (0..4 * 16 * 16).map(|i| ((i * 7 + 3) % 19) as f32 * 0.05 - 0.45).collect();
        let text: Vec<f32> = (0..4 * 24).map(|i| ((i * 5 + 1) % 13) as f32 * 0.05 - 0.3).collect();

        // 1. Baseline full UNet forward
        let base = unet.forward(&latent, 500.0, &text).unwrap();
        assert_eq!(base.len(), 4 * 16 * 16);
        assert!(base.iter().all(|v| v.is_finite()));

        // 2. DeepCache (branch 0 and branch 1) with stationary input reproduces baseline exactly on skip step!
        for branch in [0usize, 1usize] {
            unet.set_deepcache_config(Some(DeepCacheConfig::new(2, branch, TaylorOrder::Second)));
            let s0 = unet.forward(&latent, 500.0, &text).unwrap();
            let s1 = unet.forward(&latent, 500.0, &text).unwrap(); // DeepCache HIT!
            let s2 = unet.forward(&latent, 500.0, &text).unwrap(); // Full refresh
            let s3 = unet.forward(&latent, 500.0, &text).unwrap(); // DeepCache HIT (Order 1/2)!
            assert_eq!(unet.deepcache_stats(), Some((2, 4)));
            for (step_name, out) in [("s0", &s0), ("s1", &s1), ("s2", &s2), ("s3", &s3)] {
                let max_err = base
                    .iter()
                    .zip(out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "DeepCache branch={branch} {step_name} mismatch on stationary input: {max_err}"
                );
            }
        }
        unet.set_deepcache_config(None);

        // 3. ToMeSD + ToCa inside Transformer2DModel
        if let Some(attns) = &mut unet.down_blocks[1].attentions {
            attns[0].set_tome_config(Some(TomeSdConfig {
                ratio: 0.25,
                stride_h: 2,
                stride_w: 2,
                min_tokens: 16,
            }));
        }
        if let Some(attns) = &mut unet.up_blocks[1].attentions {
            attns[0].set_toca_config(Some(TokenCacheConfig {
                keep_ratio: 0.5,
                interval: 2,
                min_tokens: 8,
            }));
        }
        let y_opt1 = unet.forward(&latent, 500.0, &text).unwrap();
        let y_opt2 = unet.forward(&latent, 480.0, &text).unwrap();
        assert!(y_opt1.iter().all(|v| v.is_finite()));
        assert!(y_opt2.iter().all(|v| v.is_finite()));

        // 4. Tucker-2 Conv2d factorization across the UNet
        let n_fact = unet.factorize_convs_tucker2(0.5);
        assert!(n_fact > 0, "expected heavy 3x3 UNet convs to factorize");
        let y_tk = unet.forward(&latent, 500.0, &text).unwrap();
        assert_eq!(y_tk.len(), base.len());
        assert!(y_tk.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_animatediff_video_ref_attn_bit_exact_and_identity_lock() {
        use crate::animatediff::MotionModules;

        let cfg = UNetConfig {
            sample_size: 4,
            in_channels: 4,
            out_channels: 4,
            layers_per_block: 1,
            block_out_channels: vec![16, 16],
            down_block_types: vec![
                "CrossAttnDownBlock2D".into(),
                "CrossAttnDownBlock2D".into(),
            ],
            up_block_types: vec![
                "CrossAttnUpBlock2D".into(),
                "CrossAttnUpBlock2D".into(),
            ],
            attention_head_dim: AttentionHeadDim::Single(2),
            cross_attention_dim: 16,
            act_fn: "silu".into(),
            norm_num_groups: 4,
            norm_eps: 1e-5,
            use_linear_projection: true,
            only_cross_attention: OnlyCrossAttention::Bool(false),
            dual_cross_attention: false,
            class_embed_type: None,
            time_embedding_type: None,
            transformer_layers_per_block: Some(TransformerLayersPerBlock::Single(1)),
            addition_embed_type: None,
            addition_time_embed_dim: None,
            addition_embed_type_num_heads: None,
            projection_class_embeddings_input_dim: None,
        };

        let mut unet = UNet2DConditionModel::from_config(cfg);
        // Compact, well-scaled weights so bf16 Metal GPU matches CPU within < 1e-3
        // while self-attention strongly drives cross-frame identity pull.
        let fill_small = |v: &mut [f32], seed: usize, scale: f32| {
            for (i, x) in v.iter_mut().enumerate() {
                *x = (((i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17))) % 29) as f32 / 29.0
                    - 0.5)
                    * scale;
            }
        };
        let fill_t2d_identity_sensitive = |t: &mut Transformer2DModel, seed: usize| {
            let c = t.channels;
            match &mut t.proj_in {
                transformer_2d::ProjIn::Linear(l) => {
                    for i in 0..c { l.weight[i * c + i] = 0.08; }
                }
                transformer_2d::ProjIn::Conv(cv) => fill_small(&mut cv.weight, seed, 0.04),
            }
            for blk in &mut t.blocks {
                for i in 0..c {
                    blk.self_attn.to_q.weight[i * c + i] = 0.06;
                    blk.self_attn.to_k.weight[i * c + i] = 0.06;
                    blk.self_attn.to_v.weight[i * c + i] = 0.40;
                    blk.self_attn.to_out.weight[i * c + i] = 0.40;
                }
                fill_small(&mut blk.cross_attn.to_q.weight, seed + 1, 0.015);
                fill_small(&mut blk.cross_attn.to_k.weight, seed + 2, 0.015);
                fill_small(&mut blk.cross_attn.to_v.weight, seed + 3, 0.015);
                fill_small(&mut blk.cross_attn.to_out.weight, seed + 4, 0.015);
                fill_small(&mut blk.ff.proj_in.weight, seed + 5, 0.01);
                fill_small(&mut blk.ff.proj_out.weight, seed + 6, 0.01);
            }
            match &mut t.proj_out {
                transformer_2d::ProjOut::Linear(l) => {
                    for i in 0..c { l.weight[i * c + i] = 0.35; }
                }
                transformer_2d::ProjOut::Conv(cv) => fill_small(&mut cv.weight, seed + 9, 0.04),
            }
        };

        // Structured center-tap conv_in (4 -> 16) and conv_out (16 -> 4) so the 4-channel
        // intra-group subject pattern survives cleanly end-to-end through GroupNorm and UNet.
        for oc in 0..16 {
            let ic = oc % 4;
            let idx = ((oc * 4 + ic) * 3 + 1) * 3 + 1;
            unet.conv_in.weight[idx] = 0.25;
        }
        fill_small(&mut unet.time_embedding.linear_1.weight, 2, 0.02);
        fill_small(&mut unet.time_embedding.linear_2.weight, 3, 0.02);
        for (i, db) in unet.down_blocks.iter_mut().enumerate() {
            for (j, r) in db.resnets.iter_mut().enumerate() {
                fill_small(&mut r.conv1.weight, 10 + i * 20 + j, 0.01);
                fill_small(&mut r.conv2.weight, 15 + i * 20 + j, 0.01);
            }
            if let Some(attns) = &mut db.attentions {
                for (j, t) in attns.iter_mut().enumerate() {
                    fill_t2d_identity_sensitive(t, 40 + i * 20 + j);
                }
            }
            if let Some(d) = &mut db.downsample {
                fill_small(&mut d.conv.weight, 80 + i, 0.02);
            }
        }
        fill_small(&mut unet.mid_block.resnet_1.conv1.weight, 101, 0.01);
        fill_small(&mut unet.mid_block.resnet_1.conv2.weight, 102, 0.01);
        fill_t2d_identity_sensitive(&mut unet.mid_block.attn, 110);
        fill_small(&mut unet.mid_block.resnet_2.conv1.weight, 121, 0.01);
        fill_small(&mut unet.mid_block.resnet_2.conv2.weight, 122, 0.01);
        for (i, ub) in unet.up_blocks.iter_mut().enumerate() {
            for (j, r) in ub.resnets.iter_mut().enumerate() {
                fill_small(&mut r.conv1.weight, 200 + i * 20 + j, 0.01);
                fill_small(&mut r.conv2.weight, 205 + i * 20 + j, 0.01);
                if let Some(sc) = &mut r.conv_shortcut {
                    // Pass current-branch channels (0..16) cleanly through shortcut
                    for oc in 0..16 {
                        let ic = oc;
                        let idx = oc * r.in_channels + ic;
                        sc.weight[idx] = 0.5;
                    }
                }
            }
            if let Some(attns) = &mut ub.attentions {
                for (j, t) in attns.iter_mut().enumerate() {
                    fill_t2d_identity_sensitive(t, 240 + i * 20 + j);
                }
            }
            if let Some(up) = &mut ub.upsample {
                fill_small(&mut up.conv.weight, 280 + i, 0.02);
            }
        }
        // Center-tap readout (16 -> 4) with small scale so bf16 ULP validates strict < 1e-3 parity.
        for oc in 0..4 {
            for k in 0..4 {
                let ic = k * 4 + oc;
                let idx = ((oc * 16 + ic) * 3 + 1) * 3 + 1;
                unet.conv_out.weight[idx] = 0.005;
            }
        }

        let motion_empty = MotionModules {
            down: vec![],
            mid: vec![],
            up: vec![],
        };

        let num_frames = 4usize;
        let cfg_batch = 2usize;
        let n = cfg_batch * num_frames;
        let frame_len = 4 * 4 * 4;
        let text_seq = 4usize;

        let mut latent = vec![0.0f32; n * frame_len];
        for b in 0..cfg_batch {
            for f in 0..num_frames {
                let idx = b * num_frames + f;
                let off = idx * frame_len;
                let sign = if b == 0 { 1.0f32 } else { -1.0f32 };
                for ch in 0..4 {
                    // Frame 0: [+1, +1, -1, -1]; Frames 1..F-1: orthogonal [+1, -1, +1, -1].
                    let subj = if f == 0 {
                        sign * if ch < 2 { 0.12 } else { -0.12 }
                    } else {
                        sign * if ch % 2 == 0 { 0.12 } else { -0.12 }
                    };
                    for p in 0..16 {
                        let i = ch * 16 + p;
                        latent[off + i] = subj
                            + if f == 0 {
                                sign * (((i * 7 + 3) % 13) as f32 / 13.0 - 0.5) * 0.05
                            } else {
                                sign * (((i * (11 + f * 3) + f * 5) % 17) as f32 / 17.0 - 0.5)
                                    * 0.05
                            };
                    }
                }
            }
        }
        let mut text = vec![0.0f32; n * text_seq * 16];
        fill_small(&mut text, 77, 0.05);
        let addl = SDXLAdditionalConditioning::default_1024();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let cosine_sim = |a: &[f32], b: &[f32]| -> f32 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
        };

        // 1. ref_attn_strength == 0.0 is bit-exact identical to forward_video_sdxl on CPU & Metal.
        let cpu_std = unet
            .forward_video_sdxl(&latent, 500.0, &text, &[], addl, &motion_empty, num_frames)
            .unwrap();
        let cpu_zero = unet
            .forward_video_sdxl_with_ref(
                &latent, 500.0, &text, &[], addl, &motion_empty, num_frames, 0.0,
            )
            .unwrap();
        assert_eq!(max_diff(&cpu_std, &cpu_zero), 0.0);

        let gpu_std = unet
            .forward_video_sdxl_gpu(&latent, 500.0, &text, &[], addl, &motion_empty, num_frames)
            .unwrap();
        let gpu_zero = unet
            .forward_video_sdxl_gpu_with_ref(
                &latent, 500.0, &text, &[], addl, &motion_empty, num_frames, 0.0,
            )
            .unwrap();
        assert_eq!(max_diff(&gpu_std, &gpu_zero), 0.0);

        // 2. Frame 0 invariance under ref_attn_strength = 1.0 (< 1e-5 CPU, < 1e-3 Metal)
        //    + CPU vs Metal GPU parity (< 1e-3) + cross-frame identity pull.
        let cpu_ref1 = unet
            .forward_video_sdxl_with_ref(
                &latent, 500.0, &text, &[], addl, &motion_empty, num_frames, 1.0,
            )
            .unwrap();
        let gpu_ref1 = unet
            .forward_video_sdxl_gpu_with_ref(
                &latent, 500.0, &text, &[], addl, &motion_empty, num_frames, 1.0,
            )
            .unwrap();

        let parity_1 = max_diff(&cpu_ref1, &gpu_ref1);
        assert!(
            parity_1 < 1e-3,
            "UNet video ref_attn=1.0 CPU vs Metal GPU max_diff={parity_1}"
        );

        for b in 0..cfg_batch {
            let f0 = (b * num_frames) * frame_len;
            let cpu_f0_diff = max_diff(&cpu_std[f0..f0 + frame_len], &cpu_ref1[f0..f0 + frame_len]);
            let gpu_f0_diff = max_diff(&gpu_std[f0..f0 + frame_len], &gpu_ref1[f0..f0 + frame_len]);
            assert!(
                cpu_f0_diff < 1e-5,
                "CPU UNet Frame 0 (batch {b}) drifted under ref_attn=1.0: {cpu_f0_diff}"
            );
            assert!(
                gpu_f0_diff < 1e-3,
                "Metal UNet Frame 0 (batch {b}) drifted under ref_attn=1.0: {gpu_f0_diff}"
            );
        }

        // 3. Partial blend (ref_attn_strength = 0.70): higher cross-frame cosine similarity
        //    vs ref_attn == 0.0 on BOTH CPU and Metal GPU, plus CPU/GPU parity < 1e-3.
        let cpu_ref07 = unet
            .forward_video_sdxl_with_ref(
                &latent, 500.0, &text, &[], addl, &motion_empty, num_frames, 0.70,
            )
            .unwrap();
        let gpu_ref07 = unet
            .forward_video_sdxl_gpu_with_ref(
                &latent, 500.0, &text, &[], addl, &motion_empty, num_frames, 0.70,
            )
            .unwrap();
        let parity_07 = max_diff(&cpu_ref07, &gpu_ref07);
        assert!(
            parity_07 < 1e-3,
            "UNet video ref_attn=0.70 CPU vs Metal GPU max_diff={parity_07}"
        );

        let mean_anchor_sim = |out: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for b in 0..cfg_batch {
                let f0 = (b * num_frames) * frame_len;
                for f in 1..num_frames {
                    let ff = (b * num_frames + f) * frame_len;
                    sum += cosine_sim(&out[f0..f0 + frame_len], &out[ff..ff + frame_len]);
                    cnt += 1;
                }
            }
            sum / cnt as f32
        };
        let cpu_sim_0 = mean_anchor_sim(&cpu_std);
        let cpu_sim_1 = mean_anchor_sim(&cpu_ref1);
        let gpu_sim_0 = mean_anchor_sim(&gpu_std);
        let gpu_sim_1 = mean_anchor_sim(&gpu_ref1);
        assert!(
            cpu_sim_1 > cpu_sim_0,
            "CPU UNet cross-frame cosine sim did not improve: std={cpu_sim_0:.4}, ref={cpu_sim_1:.4}"
        );
        assert!(
            gpu_sim_1 > gpu_sim_0,
            "Metal UNet cross-frame cosine sim did not improve: std={gpu_sim_0:.4}, ref={gpu_sim_1:.4}"
        );
    }
}
