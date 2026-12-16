//! GPU-resident Metal inference and KV-cached autoregressive decoding for
//! [`ImageTransformer`].
//!
//! Uploads all transformer block weights, final norm, and LM head once into
//! bf16 Metal buffers (`GpuTensor`, with fp32 internal accumulation in every
//! GEMM, RMSNorm, RoPE, and FlashAttention kernel). A full forward or
//! autoregressive decode step runs inside a single batched command buffer
//! (`begin_batch()`) with zero intermediate CPU↔GPU synchronization.

use klearu_diffusion::metal_backend::{
    begin_batch, blit_copy_f16, eadd_f16_gpu, flash_attention_causal_metal,
    flash_attention_gqa_f16_gpu, permute_hl_to_lh_f16_gpu, permute_lh_to_hl_f16_gpu,
    rms_norm_f16_gpu, rope_pairs_f16_gpu, sgemm_f16_a_btrans_buf, swiglu_f16_gpu, AttentionMask,
    GpuTensor,
};

use crate::error::{ImageGenError, Result};
use crate::model::{ImageBlock, ImageTransformer, ImageTransformerConfig, RopeState};
use crate::sample::{build_prefix, sample_from_logits, SampleConfig, SplitMix64};

struct GpuImageBlock {
    norm_attn: GpuTensor,
    q_proj: GpuTensor,
    k_proj: GpuTensor,
    v_proj: GpuTensor,
    o_proj: GpuTensor,
    norm_mlp: GpuTensor,
    mlp_gate: GpuTensor,
    mlp_up: GpuTensor,
    mlp_down: GpuTensor,
}

impl GpuImageBlock {
    fn from_block(blk: &ImageBlock) -> Self {
        Self {
            norm_attn: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.norm_attn.gamma.len()],
                &blk.norm_attn.gamma,
            ),
            q_proj: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.q_proj.out_features, blk.q_proj.in_features],
                &blk.q_proj.weight,
            ),
            k_proj: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.k_proj.out_features, blk.k_proj.in_features],
                &blk.k_proj.weight,
            ),
            v_proj: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.v_proj.out_features, blk.v_proj.in_features],
                &blk.v_proj.weight,
            ),
            o_proj: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.o_proj.out_features, blk.o_proj.in_features],
                &blk.o_proj.weight,
            ),
            norm_mlp: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.norm_mlp.gamma.len()],
                &blk.norm_mlp.gamma,
            ),
            mlp_gate: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.mlp_gate.out_features, blk.mlp_gate.in_features],
                &blk.mlp_gate.weight,
            ),
            mlp_up: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.mlp_up.out_features, blk.mlp_up.in_features],
                &blk.mlp_up.weight,
            ),
            mlp_down: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.mlp_down.out_features, blk.mlp_down.in_features],
                &blk.mlp_down.weight,
            ),
        }
    }
}

/// GPU-resident copy of an [`ImageTransformer`]'s weights for fast batched
/// Metal inference and KV-cached autoregressive decoding.
pub struct GpuImageTransformer {
    pub config: ImageTransformerConfig,
    embed: Vec<f32>,
    pos_embed: Vec<f32>,
    blocks: Vec<GpuImageBlock>,
    final_norm: GpuTensor,
    lm_head: GpuTensor,
}

impl GpuImageTransformer {
    /// Upload a CPU [`ImageTransformer`] to Metal bf16 weight buffers.
    pub fn from_model(model: &ImageTransformer) -> Self {
        let blocks = model
            .blocks
            .iter()
            .map(GpuImageBlock::from_block)
            .collect();
        let final_norm = GpuTensor::upload_f32_as_f16_fresh(
            vec![model.final_norm.gamma.len()],
            &model.final_norm.gamma,
        );
        let lm_head = GpuTensor::upload_f32_as_f16_fresh(
            vec![model.lm_head.out_features, model.lm_head.in_features],
            &model.lm_head.weight,
        );
        Self {
            config: model.config.clone(),
            embed: model.embed.clone(),
            pos_embed: model.pos_embed.clone(),
            blocks,
            final_norm,
            lm_head,
        }
    }

    pub fn image_token_to_id(&self, codeword: u32) -> u32 {
        self.config.image_id_offset() + codeword
    }

    /// Create a GPU-resident KV-cached decode session with pre-allocated
    /// `[num_heads, max_seq_len, head_dim]` K/V cache buffers per layer.
    pub fn decode_session(&self) -> GpuDecodeSession<'_> {
        let h = self.config.num_heads;
        let max_seq = self.config.max_seq_len();
        let dh = self.config.head_dim();
        let layers = (0..self.blocks.len())
            .map(|_| {
                (
                    GpuTensor::new_f16(vec![h, max_seq, dh]),
                    GpuTensor::new_f16(vec![h, max_seq, dh]),
                )
            })
            .collect();
        GpuDecodeSession {
            model: self,
            len: 0,
            image_next: None,
            rope_state: RopeState::default(),
            layers,
        }
    }

    fn embed_tokens(&self, ids: &[u32], positions: &[usize]) -> Vec<f32> {
        let n = ids.len();
        let d = self.config.hidden_size;
        let mut x = vec![0.0_f32; n * d];
        if self.config.use_rope_2d {
            for (t, &tid) in ids.iter().enumerate() {
                let off = (tid as usize) * d;
                x[t * d..(t + 1) * d].copy_from_slice(&self.embed[off..off + d]);
            }
        } else {
            for (t, &tid) in ids.iter().enumerate() {
                let eoff = (tid as usize) * d;
                let poff = positions[t] * d;
                let dst = &mut x[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] = self.embed[eoff + c] + self.pos_embed[poff + c];
                }
            }
        }
        x
    }

    /// Full sequence forward pass on Metal GPU, returning `[n_tokens, vocab_image]`
    /// f32 logits. Runs all layers inside a single Metal command batch.
    pub fn forward(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let n = token_ids.len();
        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let m = cfg.mlp_intermediate;
        let v = cfg.vocab_image;
        if n == 0 || n > cfg.max_seq_len() {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("1..={} tokens", cfg.max_seq_len()),
                got: format!("{n}"),
            });
        }
        let unified = cfg.unified_vocab_size();
        if let Some(&bad) = token_ids.iter().find(|&&id| id as usize >= unified) {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("token id < {unified}"),
                got: format!("id={bad}"),
            });
        }
        let (positions, _) = cfg.position_indices(token_ids, 0, None)?;
        let rope_gpu = if cfg.use_rope_2d {
            let (coords, _) = cfg.rope_2d_coords(token_ids, 0, RopeState::default())?;
            let (cos, sin) = cfg.rope_2d_cos_sin(&coords)?;
            Some((
                GpuTensor::upload_f32_as_f16(vec![n, dh], &cos),
                GpuTensor::upload_f32_as_f16(vec![n, dh], &sin),
            ))
        } else {
            None
        };

        let x_cpu = self.embed_tokens(token_ids, &positions);
        let mut x = GpuTensor::upload_f32_as_f16(vec![n, d], &x_cpu);
        let scale = 1.0_f32 / (dh as f32).sqrt();

        begin_batch();
        for blk in &self.blocks {
            let mut xn1 = x.clone_data();
            rms_norm_f16_gpu(&mut xn1, &blk.norm_attn.buffer, n, d, cfg.rms_norm_eps);

            let mut q = GpuTensor::new_f16(vec![n, d]);
            let mut k = GpuTensor::new_f16(vec![n, d]);
            let v_t = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&q.buffer, &xn1.buffer, &blk.q_proj.buffer, n, d, d);
            sgemm_f16_a_btrans_buf(&k.buffer, &xn1.buffer, &blk.k_proj.buffer, n, d, d);
            sgemm_f16_a_btrans_buf(&v_t.buffer, &xn1.buffer, &blk.v_proj.buffer, n, d, d);

            if let Some((ref cos, ref sin)) = rope_gpu {
                rope_pairs_f16_gpu(&mut q, &cos.buffer, &sin.buffer, n, h, dh);
                rope_pairs_f16_gpu(&mut k, &cos.buffer, &sin.buffer, n, h, dh);
            }

            let qh = permute_lh_to_hl_f16_gpu(&q, 1, n, h, dh);
            let kh = permute_lh_to_hl_f16_gpu(&k, 1, n, h, dh);
            let vh = permute_lh_to_hl_f16_gpu(&v_t, 1, n, h, dh);
            let mut oh = GpuTensor::new_f16(vec![h, n, dh]);
            if !flash_attention_gqa_f16_gpu(
                &qh,
                &kh,
                &vh,
                &mut oh,
                1,
                h,
                h,
                n,
                n,
                n,
                dh,
                scale,
                AttentionMask::Causal,
            ) {
                let (qf, kf, vf) = (qh.download_to_f32(), kh.download_to_f32(), vh.download_to_f32());
                let mut of = vec![0.0_f32; h * n * dh];
                flash_attention_causal_metal(&qf, &kf, &vf, &mut of, 1, h, n, n, dh, scale);
                oh = GpuTensor::upload_f32_as_f16(vec![h, n, dh], &of);
                begin_batch();
            }
            let ctx = permute_hl_to_lh_f16_gpu(&oh, 1, n, h, dh);
            let o = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&o.buffer, &ctx.buffer, &blk.o_proj.buffer, n, d, d);
            eadd_f16_gpu(&mut x, &o);

            let mut xn2 = x.clone_data();
            rms_norm_f16_gpu(&mut xn2, &blk.norm_mlp.buffer, n, d, cfg.rms_norm_eps);
            let mut gate = GpuTensor::new_f16(vec![n, m]);
            let up = GpuTensor::new_f16(vec![n, m]);
            sgemm_f16_a_btrans_buf(&gate.buffer, &xn2.buffer, &blk.mlp_gate.buffer, n, m, d);
            sgemm_f16_a_btrans_buf(&up.buffer, &xn2.buffer, &blk.mlp_up.buffer, n, m, d);
            swiglu_f16_gpu(&mut gate, &up);
            let mlp = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&mlp.buffer, &gate.buffer, &blk.mlp_down.buffer, n, d, m);
            eadd_f16_gpu(&mut x, &mlp);
        }

        rms_norm_f16_gpu(&mut x, &self.final_norm.buffer, n, d, cfg.rms_norm_eps);
        let logits = GpuTensor::new_f16(vec![n, v]);
        sgemm_f16_a_btrans_buf(&logits.buffer, &x.buffer, &self.lm_head.buffer, n, v, d);
        Ok(logits.download_to_f32())
    }

    /// Sample a full grid of image tokens autoregressively on GPU (with optional CFG).
    pub fn sample_image_tokens(
        &self,
        text_tokens: &[u32],
        config: &SampleConfig,
    ) -> Result<Vec<u32>> {
        self.sample_image_tokens_from_prefix(text_tokens, &[], config)
    }

    /// Complete a raster-order image-token prefix autoregressively on GPU,
    /// supporting Classifier-Free Guidance (`config.cfg_scale != 1.0`).
    pub fn sample_image_tokens_from_prefix(
        &self,
        text_tokens: &[u32],
        image_prefix: &[u32],
        config: &SampleConfig,
    ) -> Result<Vec<u32>> {
        let mcfg = &self.config;
        let n_image = mcfg.image_grid_h * mcfg.image_grid_w;
        if !config.cfg_scale.is_finite() {
            return Err(ImageGenError::Config("cfg_scale must be finite".into()));
        }
        let mut seq = build_prefix(mcfg, text_tokens)?;
        if image_prefix.len() > n_image
            || image_prefix.iter().any(|&id| id as usize >= mcfg.vocab_image)
        {
            return Err(ImageGenError::Config(
                "Invalid image-token prefix length or codeword".into(),
            ));
        }
        if image_prefix.len() == n_image {
            return Ok(image_prefix.to_vec());
        }
        seq.extend(image_prefix.iter().map(|&id| self.image_token_to_id(id)));
        let use_cfg = (config.cfg_scale - 1.0).abs() > 1e-6 && !text_tokens.is_empty();
        let mut session = self.decode_session();
        let mut row = session.forward(&seq)?;
        let mut uncond_state = if use_cfg {
            let mut uncond_seq = build_prefix(mcfg, &[])?;
            uncond_seq.extend(image_prefix.iter().map(|&id| self.image_token_to_id(id)));
            let mut us = self.decode_session();
            let urow = us.forward(&uncond_seq)?;
            Some((us, urow))
        } else {
            None
        };

        let mut rng = SplitMix64::new(config.seed);
        let mut tokens = image_prefix.to_vec();
        tokens.reserve(n_image - tokens.len());
        let mut guided = if use_cfg { vec![0.0_f32; row.len()] } else { Vec::new() };

        for step in image_prefix.len()..n_image {
            let logits_row: &[f32] = if let Some((_, ref urow)) = uncond_state {
                let s = config.cfg_scale;
                for ((g, &c), &u) in guided.iter_mut().zip(row.iter()).zip(urow.iter()) {
                    *g = u + s * (c - u);
                }
                &guided
            } else {
                &row
            };
            let codeword = sample_from_logits(logits_row, config, &mut rng);
            tokens.push(codeword);
            if step + 1 < n_image {
                let next_id = self.image_token_to_id(codeword);
                row = session.forward(&[next_id])?;
                if let Some((ref mut us, ref mut urow)) = uncond_state {
                    *urow = us.forward(&[next_id])?;
                }
            }
        }
        Ok(tokens)
    }
}

/// GPU-resident KV-cached autoregressive decode session.
pub struct GpuDecodeSession<'a> {
    model: &'a GpuImageTransformer,
    len: usize,
    image_next: Option<usize>,
    rope_state: RopeState,
    /// Per-layer `(k_cache, v_cache)` each pre-allocated as `[num_heads, max_seq_len, head_dim]`.
    layers: Vec<(GpuTensor, GpuTensor)>,
}

impl GpuDecodeSession<'_> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Append `ids` to the KV cache and return the final position's image-vocab logits.
    pub fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let cfg = &self.model.config;
        let n = ids.len();
        let end = self
            .len
            .checked_add(n)
            .ok_or_else(|| ImageGenError::Config("sequence overflow".into()))?;
        if n == 0
            || end > cfg.max_seq_len()
            || ids.iter().any(|&id| id as usize >= cfg.unified_vocab_size())
        {
            return Err(ImageGenError::Config(
                "invalid decode chunk: empty, out-of-range ID, or context exceeded".into(),
            ));
        }
        // Validate position & RoPE metadata upfront so errors never mutate session state.
        let (positions, image_next) = cfg.position_indices(ids, self.len, self.image_next)?;
        let (rope_cs, next_rope_state) = if cfg.use_rope_2d {
            let (coords, st) = cfg.rope_2d_coords(ids, self.len, self.rope_state)?;
            (Some(cfg.rope_2d_cos_sin(&coords)?), st)
        } else {
            (None, self.rope_state)
        };

        // For multi-token appends after prefill, step token-by-token so causal offset
        // is exact without a dedicated offset-causal kernel.
        if self.len > 0 && n > 1 {
            let mut last_logits = Vec::new();
            for &id in ids {
                last_logits = self.forward(&[id])?;
            }
            return Ok(last_logits);
        }

        let d = cfg.hidden_size;
        let h = cfg.num_heads;
        let dh = cfg.head_dim();
        let m = cfg.mlp_intermediate;
        let v = cfg.vocab_image;
        let max_seq = cfg.max_seq_len();
        let scale = 1.0_f32 / (dh as f32).sqrt();

        let rope_gpu = rope_cs.map(|(cos, sin)| {
            (
                GpuTensor::upload_f32_as_f16(vec![n, dh], &cos),
                GpuTensor::upload_f32_as_f16(vec![n, dh], &sin),
            )
        });
        let x_cpu = self.model.embed_tokens(ids, &positions);
        let mut x = GpuTensor::upload_f32_as_f16(vec![n, d], &x_cpu);
        let mask = if n == 1 {
            AttentionMask::None
        } else {
            AttentionMask::Causal
        };

        begin_batch();
        for (blk, (k_cache, v_cache)) in self.model.blocks.iter().zip(&mut self.layers) {
            let mut xn1 = x.clone_data();
            rms_norm_f16_gpu(&mut xn1, &blk.norm_attn.buffer, n, d, cfg.rms_norm_eps);

            let mut q = GpuTensor::new_f16(vec![n, d]);
            let mut k = GpuTensor::new_f16(vec![n, d]);
            let v_t = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&q.buffer, &xn1.buffer, &blk.q_proj.buffer, n, d, d);
            sgemm_f16_a_btrans_buf(&k.buffer, &xn1.buffer, &blk.k_proj.buffer, n, d, d);
            sgemm_f16_a_btrans_buf(&v_t.buffer, &xn1.buffer, &blk.v_proj.buffer, n, d, d);

            if let Some((ref cos, ref sin)) = rope_gpu {
                rope_pairs_f16_gpu(&mut q, &cos.buffer, &sin.buffer, n, h, dh);
                rope_pairs_f16_gpu(&mut k, &cos.buffer, &sin.buffer, n, h, dh);
            }

            let qh = if n == 1 {
                q.reshape(vec![h, 1, dh])
            } else {
                permute_lh_to_hl_f16_gpu(&q, 1, n, h, dh)
            };
            let kh = if n == 1 {
                k.reshape(vec![h, 1, dh])
            } else {
                permute_lh_to_hl_f16_gpu(&k, 1, n, h, dh)
            };
            let vh = if n == 1 {
                v_t.reshape(vec![h, 1, dh])
            } else {
                permute_lh_to_hl_f16_gpu(&v_t, 1, n, h, dh)
            };

            // Append new K/V tokens directly into the pre-allocated GPU cache via blit.
            for hi in 0..h {
                let src_off = hi * n * dh;
                let dst_off = (hi * max_seq + self.len) * dh;
                blit_copy_f16(&kh.buffer, src_off, &k_cache.buffer, dst_off, n * dh);
                blit_copy_f16(&vh.buffer, src_off, &v_cache.buffer, dst_off, n * dh);
            }

            let mut oh = GpuTensor::new_f16(vec![h, n, dh]);
            if !flash_attention_gqa_f16_gpu(
                &qh,
                k_cache,
                v_cache,
                &mut oh,
                1,
                h,
                h,
                n,
                max_seq,
                end,
                dh,
                scale,
                mask,
            ) {
                // Fallback for non-standard test head_dims not in {32, 64, 96, 128}.
                let qf = qh.download_to_f32();
                let kf = k_cache.download_to_f32();
                let vf = v_cache.download_to_f32();
                let mut of = vec![0.0_f32; h * n * dh];
                for hi in 0..h {
                    for qi in 0..n {
                        let allowed = self.len + qi + 1;
                        let q_off = (hi * n + qi) * dh;
                        let mut scores = vec![0.0_f32; allowed];
                        let mut max = f32::NEG_INFINITY;
                        for kj in 0..allowed {
                            let k_off = (hi * max_seq + kj) * dh;
                            let mut s = 0.0_f32;
                            for di in 0..dh {
                                s += qf[q_off + di] * kf[k_off + di];
                            }
                            s *= scale;
                            scores[kj] = s;
                            if s > max {
                                max = s;
                            }
                        }
                        let mut sum = 0.0_f32;
                        for s in &mut scores {
                            *s = (*s - max).exp();
                            sum += *s;
                        }
                        let inv = 1.0 / sum;
                        let o_off = (hi * n + qi) * dh;
                        for (kj, &w) in scores.iter().enumerate() {
                            let w = w * inv;
                            let v_off = (hi * max_seq + kj) * dh;
                            for di in 0..dh {
                                of[o_off + di] += w * vf[v_off + di];
                            }
                        }
                    }
                }
                oh = GpuTensor::upload_f32_as_f16(vec![h, n, dh], &of);
                begin_batch();
            }

            let ctx = if n == 1 {
                oh.reshape(vec![1, d])
            } else {
                permute_hl_to_lh_f16_gpu(&oh, 1, n, h, dh)
            };
            let o = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&o.buffer, &ctx.buffer, &blk.o_proj.buffer, n, d, d);
            eadd_f16_gpu(&mut x, &o);

            let mut xn2 = x.clone_data();
            rms_norm_f16_gpu(&mut xn2, &blk.norm_mlp.buffer, n, d, cfg.rms_norm_eps);
            let mut gate = GpuTensor::new_f16(vec![n, m]);
            let up = GpuTensor::new_f16(vec![n, m]);
            sgemm_f16_a_btrans_buf(&gate.buffer, &xn2.buffer, &blk.mlp_gate.buffer, n, m, d);
            sgemm_f16_a_btrans_buf(&up.buffer, &xn2.buffer, &blk.mlp_up.buffer, n, m, d);
            swiglu_f16_gpu(&mut gate, &up);
            let mlp = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&mlp.buffer, &gate.buffer, &blk.mlp_down.buffer, n, d, m);
            eadd_f16_gpu(&mut x, &mlp);
        }

        // Only project the final position through final_norm + lm_head.
        let mut last = if n == 1 {
            x
        } else {
            let row = GpuTensor::new_f16(vec![1, d]);
            blit_copy_f16(&x.buffer, (n - 1) * d, &row.buffer, 0, d);
            row
        };
        rms_norm_f16_gpu(&mut last, &self.model.final_norm.buffer, 1, d, cfg.rms_norm_eps);
        let logits = GpuTensor::new_f16(vec![1, v]);
        sgemm_f16_a_btrans_buf(&logits.buffer, &last.buffer, &self.model.lm_head.buffer, 1, v, d);
        let out = logits.download_to_f32();
        self.len = end;
        self.image_next = image_next;
        self.rope_state = next_rope_state;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu_test_model(use_rope_2d: bool) -> ImageTransformer {
        // head_dim = 64 exercises the native Apple7 FlashAttention fast kernel!
        let mut cfg = ImageTransformerConfig::pilot();
        cfg.vocab_text = 64;
        cfg.vocab_image = 32;
        cfg.hidden_size = 128;
        cfg.num_layers = 2;
        cfg.num_heads = 2; // head_dim = 64
        cfg.mlp_intermediate = 256;
        cfg.max_text_len = 8;
        cfg.image_grid_h = 2;
        cfg.image_grid_w = 3;
        cfg.bos_token = 64;
        cfg.sep_image_token = 65;
        cfg.eos_token = 66;
        cfg.stable_image_positions = use_rope_2d;
        cfg.use_rope_2d = use_rope_2d;
        let mut m = ImageTransformer::from_config(cfg);
        m.init_random(123);
        m
    }

    #[test]
    fn gpu_forward_and_decode_match_cpu_abs_and_rope_2d() {
        for use_rope_2d in [false, true] {
            let cpu = gpu_test_model(use_rope_2d);
            let gpu = GpuImageTransformer::from_model(&cpu);
            let seq = vec![64, 3, 5, 65, 67, 70, 72, 68, 69];

            let cpu_logits = cpu.forward(&seq).unwrap();
            let gpu_logits = gpu.forward(&seq).unwrap();
            assert_eq!(cpu_logits.len(), gpu_logits.len());
            let max_err = cpu_logits
                .iter()
                .zip(&gpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 2e-2,
                "GPU vs CPU forward max error too high (rope={use_rope_2d}): {max_err}"
            );

            // Prefill + single-token KV-cached decode must match CPU DecodeSession.
            let mut cpu_sess = cpu.decode_session();
            let mut gpu_sess = gpu.decode_session();
            let c0 = cpu_sess.forward(&seq[..4]).unwrap();
            let g0 = gpu_sess.forward(&seq[..4]).unwrap();
            let err0 = c0.iter().zip(&g0).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            assert!(err0 < 2e-2, "prefill max err (rope={use_rope_2d}): {err0}");

            for &tok in &seq[4..] {
                let ci = cpu_sess.forward(&[tok]).unwrap();
                let gi = gpu_sess.forward(&[tok]).unwrap();
                let err = ci.iter().zip(&gi).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                assert!(err < 2e-2, "decode step max err (rope={use_rope_2d}): {err}");
            }
        }
    }
}
