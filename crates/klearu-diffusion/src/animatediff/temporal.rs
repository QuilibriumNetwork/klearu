//! Temporal self-attention block for AnimateDiff.

use crate::layers::attention::Attention;
use crate::layers::group_norm::GroupNorm;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::linear::Linear;

/// One temporal transformer block: norm → self-attn → norm → ff.
pub struct TemporalTransformerBlock {
    pub norm1: LayerNorm,
    pub attn1: Attention,     // temporal self-attention
    pub norm2: LayerNorm,
    pub attn2: Attention,     // second temporal self-attention
    pub norm3: LayerNorm,
    pub ff_net_0: Linear,     // GEGLU: projects to 2×ff_inner, then splits
    pub ff_net_2: Linear,     // projects ff_inner back to inner_dim
    /// Learned positional embedding, shape `[max_frames, inner_dim]`.
    /// Loaded from `pos_embed.pe` in the adapter weights; replaces the
    /// sinusoidal table when present.
    pub pos_embed: Option<Vec<f32>>,
    pub pos_embed_max_frames: usize,
    pub inner_dim: usize,
    pub ff_inner_dim: usize,
}

impl TemporalTransformerBlock {
    pub fn new(inner_dim: usize, num_heads: usize, ff_inner_dim: usize) -> Self {
        let head_dim = inner_dim / num_heads;
        Self {
            norm1: LayerNorm::new(inner_dim, 1e-5),
            attn1: Attention::new(inner_dim, inner_dim, num_heads, head_dim, true),
            norm2: LayerNorm::new(inner_dim, 1e-5),
            attn2: Attention::new(inner_dim, inner_dim, num_heads, head_dim, true),
            norm3: LayerNorm::new(inner_dim, 1e-5),
            ff_net_0: Linear::new(inner_dim, ff_inner_dim * 2, true),
            ff_net_2: Linear::new(ff_inner_dim, inner_dim, true),
            pos_embed: None,
            pos_embed_max_frames: 0,
            inner_dim,
            ff_inner_dim,
        }
    }

    /// Forward on `[n_seq, num_frames, inner_dim]` flattened to
    /// `[n_seq * num_frames * inner_dim]`. Each of `n_seq` independent
    /// sequences attends across `num_frames`.
    pub fn forward(&self, x: &mut [f32], n_seq: usize, num_frames: usize) {
        let d = self.inner_dim;
        let total = n_seq * num_frames * d;
        assert_eq!(x.len(), total);

        // Helper: add learned/sinusoidal positional embedding to normalized tokens ONLY
        // (never to the residual stream `x`), matching Diffusers `BasicTransformerBlock`
        // (`norm_hidden_states = self.pos_embed(norm_hidden_states)` before `attn1` and `attn2`).
        let add_pe = |buf: &mut [f32]| {
            if let Some(pe) = &self.pos_embed {
                let max_f = self.pos_embed_max_frames;
                for s in 0..n_seq {
                    for f in 0..num_frames.min(max_f) {
                        let off = s * num_frames * d + f * d;
                        let pe_off = f * d;
                        for j in 0..d {
                            buf[off + j] += pe[pe_off + j];
                        }
                    }
                }
            }
        };

        // Norm1 + pos_embed + attn1 (temporal self-attention) + residual.
        let mut normed = x.to_vec();
        for i in 0..(n_seq * num_frames) {
            let off = i * d;
            self.norm1.forward_inplace(&mut normed[off..off + d]);
        }
        add_pe(&mut normed);
        let mut attn_out = vec![0.0f32; total];
        self.attn1.forward(
            &normed, &normed,
            n_seq, num_frames, num_frames,
            false, &mut attn_out,
        );
        for i in 0..total { x[i] += attn_out[i]; }

        // Norm2 + pos_embed + attn2 (second self-attention) + residual.
        let mut normed2 = x.to_vec();
        for i in 0..(n_seq * num_frames) {
            let off = i * d;
            self.norm2.forward_inplace(&mut normed2[off..off + d]);
        }
        add_pe(&mut normed2);
        let mut attn2_out = vec![0.0f32; total];
        self.attn2.forward(
            &normed2, &normed2,
            n_seq, num_frames, num_frames,
            false, &mut attn2_out,
        );
        for i in 0..total { x[i] += attn2_out[i]; }

        // Norm3 + GEGLU feedforward + residual.
        let residual: Vec<f32> = x.to_vec();
        for i in 0..(n_seq * num_frames) {
            let off = i * d;
            self.norm3.forward_inplace(&mut x[off..off + d]);
        }
        // Project to 2×ff_inner via GEGLU.
        let half = self.ff_inner_dim;
        let tokens = n_seq * num_frames;
        let mut projected = vec![0.0f32; tokens * half * 2];
        self.ff_net_0.forward_batch(x, &mut projected);
        // GEGLU split: val * GELU(gate)
        let mut gated = vec![0.0f32; tokens * half];
        for i in 0..tokens {
            for j in 0..half {
                let val = projected[i * half * 2 + j];
                let gate = projected[i * half * 2 + half + j];
                let gelu = gate * 0.5 * (1.0 + fast_erf(gate * std::f32::consts::FRAC_1_SQRT_2));
                gated[i * half + j] = val * gelu;
            }
        }
        // Project back to inner_dim.
        let mut ff_out = vec![0.0f32; total];
        self.ff_net_2.forward_batch(&gated, &mut ff_out);
        for i in 0..total {
            x[i] = residual[i] + ff_out[i]; // residual
        }
    }
}

impl TemporalTransformerBlock {
    #[cfg(feature = "metal")]
    pub fn forward_gpu(
        &self,
        x: &mut crate::metal_backend::GpuTensor,
        n_seq: usize,
        num_frames: usize,
    ) {
        use crate::metal_backend::*;
        let d = self.inner_dim;

        let pe_buf = self.pos_embed.as_deref().map(weight_f16_buffer);

        // norm1 + pos_embed + attn1 (fused QKV self-attn) + residual
        // Matches Diffusers `BasicTransformerBlock`: `pos_embed` is applied only to the
        // normalized copy entering `attn1` and `attn2`, never to the residual stream `x`.
        let n1_g = weight_f16_buffer(&self.norm1.gamma);
        let n1_b = weight_f16_buffer(&self.norm1.beta);
        let mut x_norm = layer_norm_f16_gpu_out(x, &n1_g, &n1_b, d, self.norm1.eps);
        if let Some(ref pe) = pe_buf {
            pos_embed_add_f16_gpu(&mut x_norm, pe, num_frames, self.pos_embed_max_frames, d);
        }
        let sa1 = self.attn1.forward_gpu_self(&x_norm, n_seq, num_frames);
        drop(x_norm);
        eadd_f16_gpu(x, &sa1);
        drop(sa1);

        // norm2 + pos_embed + attn2 (fused QKV self-attn) + residual
        let n2_g = weight_f16_buffer(&self.norm2.gamma);
        let n2_b = weight_f16_buffer(&self.norm2.beta);
        let mut x_norm2 = layer_norm_f16_gpu_out(x, &n2_g, &n2_b, d, self.norm2.eps);
        if let Some(ref pe) = pe_buf {
            pos_embed_add_f16_gpu(&mut x_norm2, pe, num_frames, self.pos_embed_max_frames, d);
        }
        let sa2 = self.attn2.forward_gpu_self(&x_norm2, n_seq, num_frames);
        drop(x_norm2);
        eadd_f16_gpu(x, &sa2);
        drop(sa2);

        // norm3 + GEGLU FF + residual
        let n3_g = weight_f16_buffer(&self.norm3.gamma);
        let n3_b = weight_f16_buffer(&self.norm3.beta);
        let x_norm3 = layer_norm_f16_gpu_out(x, &n3_g, &n3_b, d, self.norm3.eps);
        let projected = self.ff_net_0.forward_gpu(&x_norm3);
        drop(x_norm3);
        let tokens = n_seq * num_frames;
        let gated = geglu_split_f16_gpu(&projected, tokens, self.ff_inner_dim);
        drop(projected);
        let ff_out = self.ff_net_2.forward_gpu(&gated);
        drop(gated);
        eadd_f16_gpu(x, &ff_out);
    }
}

/// Fast erf approximation (Abramowitz & Stegun, max error ~1.5e-7).
fn fast_erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592
        + t * (-0.284496736
        + t * (1.421413741
        + t * (-1.453152027
        + t * 1.061405429))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// Full temporal transformer at one UNet injection site:
/// GroupNorm → proj_in → N blocks → proj_out, with sinusoidal pos-embed.
pub struct TemporalTransformer {
    pub norm: GroupNorm,
    /// True when the motion adapter loaded explicit `norm.weight`/`norm.bias`
    /// (AnimateDiff v1.5). False for adapters without an outer GroupNorm (SDXL
    /// beta), keeping CPU and GPU paths identical in both cases.
    pub has_norm: bool,
    pub proj_in: Linear,
    pub blocks: Vec<TemporalTransformerBlock>,
    pub proj_out: Linear,
    pub channels: usize,
    pub inner_dim: usize,
    pub pos_embed: Vec<f32>,
    pub max_frames: usize,
}

impl TemporalTransformer {
    pub fn new(
        channels: usize,
        inner_dim: usize,
        num_heads: usize,
        num_layers: usize,
        ff_inner_dim: usize,
        max_frames: usize,
    ) -> Self {
        let blocks = (0..num_layers)
            .map(|_| TemporalTransformerBlock::new(inner_dim, num_heads, ff_inner_dim))
            .collect();
        // proj_in/proj_out: identity matrix init. Many AnimateDiff
        // adapters don't include these weights (the 405-param SDXL beta
        // adapter has only block-level params). Zero-init would make
        // proj_in(x) = 0, collapsing all temporal information. Identity
        // init makes them pass-through when not overridden by adapter.
        let mut proj_in = Linear::new(channels, inner_dim, true);
        for i in 0..channels.min(inner_dim) {
            proj_in.weight[i * channels + i] = 1.0;
        }
        let mut proj_out = Linear::new(inner_dim, channels, true);
        for i in 0..inner_dim.min(channels) {
            proj_out.weight[i * inner_dim + i] = 1.0;
        }
        Self {
            norm: GroupNorm::new(32, channels, 1e-6),
            has_norm: false,
            proj_in,
            blocks,
            proj_out,
            channels,
            inner_dim,
            pos_embed: build_sinusoidal_pos_embed(max_frames, inner_dim),
            max_frames,
        }
    }

    /// Apply temporal attention to `x` of shape
    /// `[batch * num_frames, channels, h, w]`.
    pub fn forward(
        &self,
        x: &mut [f32],
        batch: usize,
        num_frames: usize,
        h: usize,
        w: usize,
    ) {
        let c = self.channels;
        let d = self.inner_dim;
        let bf = batch * num_frames;
        assert_eq!(x.len(), bf * c * h * w);

        // Apply outer 5D GroupNorm over [B, C, F, H, W] (matching Diffusers
        // `AnimateDiffTransformer3D`: permute [B, F, C, H, W] -> [B, C, F, H, W],
        // normalize across (C/G, F, H, W) jointly) and reshape to [B*H*W, F, C].
        let bhw = batch * h * w;
        let hw = h * w;
        let mut temporal = vec![0.0f32; bhw * num_frames * c];
        if self.has_norm {
            let fhw = num_frames * hw;
            let mut x_5d = vec![0.0f32; batch * c * fhw];
            for b in 0..batch {
                for f in 0..num_frames {
                    let src_s = b * num_frames + f;
                    for ci in 0..c {
                        let src_off = src_s * c * hw + ci * hw;
                        let dst_off = b * c * fhw + ci * fhw + f * hw;
                        x_5d[dst_off..dst_off + hw].copy_from_slice(&x[src_off..src_off + hw]);
                    }
                }
            }
            for b in 0..batch {
                let off = b * c * fhw;
                self.norm.forward_inplace(&mut x_5d[off..off + c * fhw], 1, num_frames * h, w);
            }
            for b in 0..batch {
                for hi in 0..h {
                    for wi in 0..w {
                        let sp = b * hw + hi * w + wi;
                        let hw_i = hi * w + wi;
                        for f in 0..num_frames {
                            let dst_base = sp * num_frames * c + f * c;
                            for ci in 0..c {
                                temporal[dst_base + ci] =
                                    x_5d[b * c * fhw + ci * fhw + f * hw + hw_i];
                            }
                        }
                    }
                }
            }
        } else {
            for b in 0..batch {
                for f in 0..num_frames {
                    let src_s = b * num_frames + f;
                    for hi in 0..h {
                        for wi in 0..w {
                            let sp = b * hw + hi * w + wi;
                            for ci in 0..c {
                                temporal[sp * num_frames * c + f * c + ci] =
                                    x[src_s * c * hw + ci * hw + hi * w + wi];
                            }
                        }
                    }
                }
            }
        }

        // proj_in: [bhw * f, c] → [bhw * f, d].
        let tokens = bhw * num_frames;
        let mut proj = vec![0.0f32; tokens * d];
        self.proj_in.forward_batch(&temporal, &mut proj);

        // Temporal transformer blocks.
        for block in &self.blocks {
            block.forward(&mut proj, bhw, num_frames);
        }

        // proj_out: [bhw * f, d] → [bhw * f, c].
        let mut proj_back = vec![0.0f32; tokens * c];
        self.proj_out.forward_batch(&proj, &mut proj_back);

        // Reshape [b*h*w, f, c] → [bf, c, h, w] and add to x (residual).
        for b in 0..batch {
            for f in 0..num_frames {
                let dst_s = b * num_frames + f;
                for hi in 0..h {
                    for wi in 0..w {
                        let sp = b * h * w + hi * w + wi;
                        for ci in 0..c {
                            x[dst_s * c * h * w + ci * h * w + hi * w + wi] +=
                                proj_back[sp * num_frames * c + f * c + ci];
                        }
                    }
                }
            }
        }
    }
}

impl TemporalTransformer {
    #[cfg(feature = "metal")]
    pub fn forward_gpu(
        &self,
        x: &mut crate::metal_backend::GpuTensor,
        batch: usize,
        num_frames: usize,
        h: usize,
        w: usize,
    ) {
        use crate::metal_backend::*;
        let c = self.channels;
        let bf = batch * num_frames;

        // Apply exact 5D GroupNorm over [B, C, F, H, W] iff the adapter loaded norm
        // weights (exact parity with CPU `forward` and Diffusers `AnimateDiffTransformer3D`).
        let temporal = if self.has_norm {
            let hw = h * w;
            let ng = weight_f16_buffer(&self.norm.gamma);
            let nb = weight_f16_buffer(&self.norm.beta);
            // [B, F, C, HW] -> [B, C, F, HW]
            let mut x_5d = permute_lh_to_hl_f16_gpu(x, batch, num_frames, c, hw);
            groupnorm_f16_gpu(
                &mut x_5d, &ng, &nb, batch, c, num_frames * h, w,
                self.norm.num_groups, self.norm.eps,
            );
            // [B, C, F, HW] -> [B, F, C, HW] (= [B*F, C, H, W])
            let x_bf = permute_hl_to_lh_f16_gpu(&x_5d, batch, num_frames, c, hw);
            drop(x_5d);
            let t = temporal_reshape_to_f16_gpu(&x_bf, batch, num_frames, c, h, w);
            drop(x_bf);
            t
        } else {
            let _ = bf;
            temporal_reshape_to_f16_gpu(x, batch, num_frames, c, h, w)
        };

        let mut proj = self.proj_in.forward_gpu(&temporal);
        drop(temporal);

        let bhw = batch * h * w;
        for block in &self.blocks {
            block.forward_gpu(&mut proj, bhw, num_frames);
        }

        let proj_back = self.proj_out.forward_gpu(&proj);
        drop(proj);

        let delta = temporal_reshape_from_f16_gpu(&proj_back, batch, num_frames, c, h, w);
        drop(proj_back);

        eadd_f16_gpu(x, &delta);
    }
}

fn build_sinusoidal_pos_embed(max_len: usize, dim: usize) -> Vec<f32> {
    let mut table = vec![0.0f32; max_len * dim];
    let half = dim / 2;
    for pos in 0..max_len {
        for i in 0..half {
            let freq = 1.0 / (10000.0_f32).powf(i as f32 / half as f32);
            let angle = pos as f32 * freq;
            table[pos * dim + i] = angle.sin();
            table[pos * dim + half + i] = angle.cos();
        }
    }
    table
}
