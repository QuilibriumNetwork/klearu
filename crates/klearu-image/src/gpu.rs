//! GPU-resident Metal inference and KV-cached autoregressive decoding for
//! [`ImageTransformer`].
//!
//! Uploads all transformer block weights, final norm, and LM head once into
//! bf16 Metal buffers (`GpuTensor`, with fp32 internal accumulation in every
//! GEMM, RMSNorm, RoPE, and FlashAttention kernel). A full forward or
//! autoregressive decode step runs inside a single batched command buffer
//! (`begin_batch()`) with zero intermediate CPU↔GPU synchronization.

use klearu_accel::etf::ZeroWeightEtfMlp;
use klearu_accel::ldr::LdrOperator;
use klearu_diffusion::metal_backend::{
    begin_batch, blit_copy_f16, cayley_rotor_apply_f16_gpu, compact_wy_apply_inverse_f16_gpu,
    concat_cols_f16_gpu, eadd_f16_gpu, etf_mlp_f16_gpu, etf_sign_masks_u32,
    flash_attention_causal_metal, flash_attention_gqa_f16_gpu, ldr_apply_f16_gpu,
    permute_hl_to_lh_f16_gpu, permute_lh_to_hl_f16_gpu, port_hamiltonian_rk2_fwd_f32_gpu,
    port_hamiltonian_step_f32_metal, rms_norm_f16_gpu, rope_pairs_f16_gpu,
    sgemm_f16_a_btrans_buf, slice_cols_f16_gpu, swiglu_f16_gpu, symplectic_block_forward_f16_gpu,
    tropical_attention_candidates_gpu, upload_f32_tensor, upload_ldr_operator_gpu,
    upload_raw_bytes, AttentionMask, GpuDtype, GpuTensor,
};

use crate::error::{ImageGenError, Result};
use crate::exotic_arch::SymplecticActivation;
use crate::model::{
    precompute_cayley_woodbury, ImageBlock, ImageTransformer, ImageTransformerConfig, RopeState,
};
use crate::port_hamiltonian::{PortHamiltonianBlock, PortHamiltonianConfig, PortHamiltonianStack};
use crate::sample::{build_prefix, sample_from_logits, SampleConfig, SplitMix64};
use crate::sparse_attention::build_tropical_keep_list;

struct GpuCompactWy {
    y: GpuTensor,
    t: GpuTensor,
    k: usize,
}

struct GpuLdrOp {
    g_hat: GpuTensor,
    h_hat: GpuTensor,
    twist: GpuTensor,
    alpha: usize,
    cpu_fallback: Option<LdrOperator>,
}

enum GpuOProj {
    Dense(GpuTensor),
    Ldr(GpuLdrOp),
}

struct GpuCayleyRotor {
    w_uv: GpuTensor,
    m_inv: GpuTensor,
    k2: usize,
}

struct GpuEtfMlp {
    sign_masks: GpuTensor,
    gate_scale: GpuTensor,
    gate_bias: GpuTensor,
    out_scale: GpuTensor,
    num_bases: usize,
    top_k: usize,
    cpu_fallback: Option<ZeroWeightEtfMlp>,
}

struct GpuSymplecticLayer {
    w_v: GpuTensor,
    b_v: GpuTensor,
    w_t: GpuTensor,
    b_t: GpuTensor,
    hidden: usize,
    dt: f32,
    act_kind: u32,
}

enum GpuMlp {
    SwiGlu {
        gate: GpuTensor,
        up: GpuTensor,
        down: GpuTensor,
    },
    Etf(GpuEtfMlp),
    Symplectic(Vec<GpuSymplecticLayer>),
}

struct GpuImageBlock {
    norm_attn: GpuTensor,
    attn_wy: Option<GpuCompactWy>,
    q_proj: GpuTensor,
    k_proj: GpuTensor,
    v_proj: GpuTensor,
    o_proj: GpuOProj,
    cayley_rotor: Option<GpuCayleyRotor>,
    norm_mlp: GpuTensor,
    mlp: GpuMlp,
}

impl GpuImageBlock {
    fn from_block(blk: &ImageBlock) -> Self {
        let attn_wy = blk.attn_wy.as_ref().and_then(|wy| {
            if wy.k > 0 {
                Some(GpuCompactWy {
                    y: GpuTensor::upload_f32_as_f16_fresh(vec![wy.dim, wy.k], &wy.y),
                    t: GpuTensor::upload_f32_as_f16_fresh(vec![wy.k, wy.k], &wy.t),
                    k: wy.k,
                })
            } else {
                None
            }
        });

        let o_proj = if let Some(ref ldr) = blk.o_proj_ldr {
            if ldr.n <= 1024 && ldr.n.is_power_of_two() {
                let (g_b, h_b, t_b) = upload_ldr_operator_gpu(ldr);
                let spec_len = (ldr.alpha * ldr.n * 2).max(2);
                GpuOProj::Ldr(GpuLdrOp {
                    g_hat: GpuTensor::from_buffer(g_b, vec![spec_len], GpuDtype::F32),
                    h_hat: GpuTensor::from_buffer(h_b, vec![spec_len], GpuDtype::F32),
                    twist: GpuTensor::from_buffer(t_b, vec![ldr.n * 2], GpuDtype::F32),
                    alpha: ldr.alpha,
                    cpu_fallback: None,
                })
            } else {
                let dummy = GpuTensor::from_buffer(upload_raw_bytes(&[0u8; 8]), vec![2], GpuDtype::F32);
                let dummy2 = GpuTensor::from_buffer(upload_raw_bytes(&[0u8; 8]), vec![2], GpuDtype::F32);
                let dummy3 = GpuTensor::from_buffer(upload_raw_bytes(&[0u8; 8]), vec![2], GpuDtype::F32);
                GpuOProj::Ldr(GpuLdrOp {
                    g_hat: dummy,
                    h_hat: dummy2,
                    twist: dummy3,
                    alpha: ldr.alpha,
                    cpu_fallback: Some(ldr.clone()),
                })
            }
        } else {
            GpuOProj::Dense(GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.o_proj.out_features, blk.o_proj.in_features],
                &blk.o_proj.weight,
            ))
        };

        let cayley_rotor = blk.cayley_rotor.as_ref().and_then(|rotor| {
            if rotor.rank > 0 {
                let k2 = 2 * rotor.rank;
                let (w_uv, m_inv) = precompute_cayley_woodbury(rotor);
                Some(GpuCayleyRotor {
                    w_uv: GpuTensor::upload_f32_as_f16_fresh(vec![rotor.dim, k2], &w_uv),
                    m_inv: GpuTensor::upload_f32_as_f16_fresh(vec![k2, k2], &m_inv),
                    k2,
                })
            } else {
                None
            }
        });

        let mlp = if let Some(ref etf) = blk.etf_mlp {
            let dim = etf.dim();
            let num_bases = etf.num_bases();
            let atoms = etf.num_atoms();
            if dim >= 4 && dim <= 512 && dim.is_power_of_two() {
                let masks_u32 = etf_sign_masks_u32(dim, num_bases);
                let mut mask_bytes = Vec::with_capacity(masks_u32.len() * 4);
                for w in &masks_u32 {
                    mask_bytes.extend_from_slice(&w.to_le_bytes());
                }
                GpuMlp::Etf(GpuEtfMlp {
                    sign_masks: GpuTensor::from_buffer(
                        upload_raw_bytes(&mask_bytes),
                        vec![masks_u32.len()],
                        GpuDtype::F32,
                    ),
                    gate_scale: GpuTensor::upload_f32_as_f16_fresh(vec![atoms], etf.gate_scale()),
                    gate_bias: GpuTensor::upload_f32_as_f16_fresh(vec![atoms], etf.gate_bias()),
                    out_scale: GpuTensor::upload_f32_as_f16_fresh(vec![atoms], etf.out_scale()),
                    num_bases,
                    top_k: etf.top_k(),
                    cpu_fallback: None,
                })
            } else {
                let dummy = GpuTensor::from_buffer(upload_raw_bytes(&[0u8; 4]), vec![1], GpuDtype::F32);
                GpuMlp::Etf(GpuEtfMlp {
                    sign_masks: dummy,
                    gate_scale: GpuTensor::upload_f32_as_f16_fresh(vec![1], &[0.0]),
                    gate_bias: GpuTensor::upload_f32_as_f16_fresh(vec![1], &[0.0]),
                    out_scale: GpuTensor::upload_f32_as_f16_fresh(vec![1], &[0.0]),
                    num_bases,
                    top_k: etf.top_k(),
                    cpu_fallback: Some(etf.clone()),
                })
            }
        } else if let Some(ref symp) = blk.symplectic {
            let layers = symp
                .blocks
                .iter()
                .map(|sb| {
                    let half_d = sb.half_dim();
                    let act_kind = match sb.activation {
                        SymplecticActivation::Tanh => 0,
                        SymplecticActivation::Sigmoid => 2,
                    };
                    GpuSymplecticLayer {
                        w_v: GpuTensor::upload_f32_as_f16_fresh(vec![sb.hidden_dim, half_d], &sb.w_v),
                        b_v: GpuTensor::upload_f32_as_f16_fresh(vec![sb.hidden_dim], &sb.b_v),
                        w_t: GpuTensor::upload_f32_as_f16_fresh(vec![sb.hidden_dim, half_d], &sb.w_t),
                        b_t: GpuTensor::upload_f32_as_f16_fresh(vec![sb.hidden_dim], &sb.b_t),
                        hidden: sb.hidden_dim,
                        dt: sb.dt,
                        act_kind,
                    }
                })
                .collect();
            GpuMlp::Symplectic(layers)
        } else {
            GpuMlp::SwiGlu {
                gate: GpuTensor::upload_f32_as_f16_fresh(
                    vec![blk.mlp_gate.out_features, blk.mlp_gate.in_features],
                    &blk.mlp_gate.weight,
                ),
                up: GpuTensor::upload_f32_as_f16_fresh(
                    vec![blk.mlp_up.out_features, blk.mlp_up.in_features],
                    &blk.mlp_up.weight,
                ),
                down: GpuTensor::upload_f32_as_f16_fresh(
                    vec![blk.mlp_down.out_features, blk.mlp_down.in_features],
                    &blk.mlp_down.weight,
                ),
            }
        };

        Self {
            norm_attn: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.norm_attn.gamma.len()],
                &blk.norm_attn.gamma,
            ),
            attn_wy,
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
            o_proj,
            cayley_rotor,
            norm_mlp: GpuTensor::upload_f32_as_f16_fresh(
                vec![blk.norm_mlp.gamma.len()],
                &blk.norm_mlp.gamma,
            ),
            mlp,
        }
    }
}

/// GPU-accelerated tropical `(max, +)` candidate-pruned causal attention over head-major
/// `qh [h, n, dh]` and `k_buf, v_buf [h, kv_stride, dh]` (valid keys `0..end`, causal offset
/// `past_len`). Calls `metal_backend::tropical_attention_candidates_gpu` per head and returns
/// `oh [h, n, dh]` on GPU with a fresh command batch opened.
#[allow(clippy::too_many_arguments)]
fn gpu_tropical_causal_attention(
    qh: &GpuTensor,
    k_buf: &GpuTensor,
    v_buf: &GpuTensor,
    h: usize,
    n: usize,
    past_len: usize,
    kv_stride: usize,
    dh: usize,
    scale: f32,
    top_k: usize,
    pinned_prefix: usize,
) -> GpuTensor {
    let end = past_len + n;
    let req_k = if n == 1 {
        (top_k + pinned_prefix + 1).min(end)
    } else {
        end
    };

    let mut per_head_ranked: Vec<Vec<Vec<usize>>> = Vec::with_capacity(h);
    let mut per_head_q: Vec<Vec<f32>> = Vec::with_capacity(h);
    let mut per_head_k: Vec<Vec<f32>> = Vec::with_capacity(h);
    let mut per_head_v: Vec<Vec<f32>> = Vec::with_capacity(h);

    for hi in 0..h {
        let q_head = GpuTensor::new_f16(vec![n, dh]);
        let k_head = GpuTensor::new_f16(vec![end, dh]);
        let v_head = GpuTensor::new_f16(vec![end, dh]);
        blit_copy_f16(&qh.buffer, hi * n * dh, &q_head.buffer, 0, n * dh);
        blit_copy_f16(&k_buf.buffer, hi * kv_stride * dh, &k_head.buffer, 0, end * dh);
        blit_copy_f16(&v_buf.buffer, hi * kv_stride * dh, &v_head.buffer, 0, end * dh);

        let ranked = tropical_attention_candidates_gpu(&q_head, &k_head, n, end, dh, req_k);
        per_head_ranked.push(ranked);
        per_head_q.push(q_head.download_to_f32());
        per_head_k.push(k_head.download_to_f32());
        per_head_v.push(v_head.download_to_f32());
    }

    let mut of = vec![0.0_f32; h * n * dh];
    for hi in 0..h {
        let qf = &per_head_q[hi];
        let kf = &per_head_k[hi];
        let vf = &per_head_v[hi];
        let ranked = &per_head_ranked[hi];
        for t in 0..n {
            let pos = past_len + t;
            let keep = if pos + 1 > top_k {
                build_tropical_keep_list(&ranked[t], pos, pinned_prefix, Some(pos), top_k)
            } else {
                (0..=pos).collect()
            };
            let q_row = &qf[t * dh..(t + 1) * dh];
            let mut scores = vec![0.0_f32; keep.len()];
            let mut max_s = f32::NEG_INFINITY;
            for (idx, &kj) in keep.iter().enumerate() {
                let k_row = &kf[kj * dh..(kj + 1) * dh];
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
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let o_off = (hi * n + t) * dh;
            for (idx, &kj) in keep.iter().enumerate() {
                let w = scores[idx] * inv;
                let v_row = &vf[kj * dh..(kj + 1) * dh];
                for di in 0..dh {
                    of[o_off + di] += w * v_row[di];
                }
            }
        }
    }

    let oh = GpuTensor::upload_f32_as_f16(vec![h, n, dh], &of);
    begin_batch();
    oh
}

/// Shared post-attention projection (dense or LDR FFT), optional non-Abelian `SO(d)` Cayley
/// rotor, residual add, pre-MLP RMSNorm, and MLP dispatch (SwiGLU, ETF, or Symplectic).
fn gpu_post_attn_and_mlp(
    blk: &GpuImageBlock,
    x: &mut GpuTensor,
    ctx: &GpuTensor,
    n: usize,
    cfg: &ImageTransformerConfig,
) {
    let d = cfg.hidden_size;
    let m = cfg.mlp_intermediate;

    let mut o = match &blk.o_proj {
        GpuOProj::Dense(w) => {
            let out = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&out.buffer, &ctx.buffer, &w.buffer, n, d, d);
            out
        }
        GpuOProj::Ldr(ldr) => {
            if let Some(ref cpu_ldr) = ldr.cpu_fallback {
                let ctx_cpu = ctx.download_to_f32();
                let mut out_cpu = vec![0.0_f32; n * d];
                cpu_ldr.forward_batch(&ctx_cpu, n, &mut out_cpu);
                let out = GpuTensor::upload_f32_as_f16(vec![n, d], &out_cpu);
                begin_batch();
                out
            } else {
                ldr_apply_f16_gpu(
                    ctx,
                    &ldr.g_hat.buffer,
                    &ldr.h_hat.buffer,
                    &ldr.twist.buffer,
                    n,
                    d,
                    ldr.alpha,
                )
            }
        }
    };

    if let Some(ref rotor) = blk.cayley_rotor {
        o = cayley_rotor_apply_f16_gpu(&o, &rotor.w_uv, &rotor.m_inv, n, d, rotor.k2);
    }
    eadd_f16_gpu(x, &o);

    let mut xn2 = x.clone_data();
    rms_norm_f16_gpu(&mut xn2, &blk.norm_mlp.buffer, n, d, cfg.rms_norm_eps);

    let mlp = match &blk.mlp {
        GpuMlp::SwiGlu { gate, up, down } => {
            let mut g = GpuTensor::new_f16(vec![n, m]);
            let u = GpuTensor::new_f16(vec![n, m]);
            sgemm_f16_a_btrans_buf(&g.buffer, &xn2.buffer, &gate.buffer, n, m, d);
            sgemm_f16_a_btrans_buf(&u.buffer, &xn2.buffer, &up.buffer, n, m, d);
            swiglu_f16_gpu(&mut g, &u);
            let out = GpuTensor::new_f16(vec![n, d]);
            sgemm_f16_a_btrans_buf(&out.buffer, &g.buffer, &down.buffer, n, d, m);
            out
        }
        GpuMlp::Etf(etf) => {
            if let Some(ref cpu_etf) = etf.cpu_fallback {
                let x_cpu = xn2.download_to_f32();
                let mut out_cpu = vec![0.0_f32; n * d];
                cpu_etf.forward_batch(&x_cpu, n, &mut out_cpu);
                let out = GpuTensor::upload_f32_as_f16(vec![n, d], &out_cpu);
                begin_batch();
                out
            } else {
                etf_mlp_f16_gpu(
                    &xn2,
                    &etf.sign_masks.buffer,
                    &etf.gate_scale.buffer,
                    &etf.gate_bias.buffer,
                    &etf.out_scale.buffer,
                    n,
                    d,
                    etf.num_bases,
                    etf.top_k,
                )
            }
        }
        GpuMlp::Symplectic(layers) => {
            let half_d = d / 2;
            let mut q = slice_cols_f16_gpu(&xn2, n, d, 0, half_d);
            let mut p = slice_cols_f16_gpu(&xn2, n, d, half_d, half_d);
            for layer in layers {
                symplectic_block_forward_f16_gpu(
                    &mut q,
                    &mut p,
                    &layer.w_v.buffer,
                    &layer.b_v.buffer,
                    &layer.w_t.buffer,
                    &layer.b_t.buffer,
                    n,
                    half_d,
                    layer.hidden,
                    layer.dt,
                    layer.act_kind,
                );
            }
            concat_cols_f16_gpu(&q, half_d, &p, half_d, n)
        }
    };
    eadd_f16_gpu(x, &mlp);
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
            pinned_prefix: None,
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
        let pinned_prefix = token_ids
            .iter()
            .position(|&t| t == cfg.sep_image_token)
            .map(|pos| pos + 1)
            .unwrap_or(n);
        let use_tropical = cfg.tropical_attn_topk > 0 && n > cfg.tropical_attn_topk;

        begin_batch();
        for blk in &self.blocks {
            let mut xn1 = x.clone_data();
            rms_norm_f16_gpu(&mut xn1, &blk.norm_attn.buffer, n, d, cfg.rms_norm_eps);
            if let Some(ref wy) = blk.attn_wy {
                xn1 = compact_wy_apply_inverse_f16_gpu(&xn1, &wy.y, &wy.t, n, d, wy.k);
            }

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
            let oh = if use_tropical {
                gpu_tropical_causal_attention(
                    &qh,
                    &kh,
                    &vh,
                    h,
                    n,
                    0,
                    n,
                    dh,
                    scale,
                    cfg.tropical_attn_topk,
                    pinned_prefix,
                )
            } else {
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
                oh
            };
            let ctx = permute_hl_to_lh_f16_gpu(&oh, 1, n, h, dh);
            gpu_post_attn_and_mlp(blk, &mut x, &ctx, n, cfg);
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
    pinned_prefix: Option<usize>,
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

        let next_pinned_prefix = self.pinned_prefix.or_else(|| {
            ids.iter()
                .position(|&id| id == cfg.sep_image_token)
                .map(|pos| self.len + pos + 1)
        });
        let eff_pinned = next_pinned_prefix.unwrap_or(end);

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
        let v = cfg.vocab_image;
        let max_seq = cfg.max_seq_len();
        let scale = 1.0_f32 / (dh as f32).sqrt();
        let use_tropical = cfg.tropical_attn_topk > 0 && end > cfg.tropical_attn_topk;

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
            if let Some(ref wy) = blk.attn_wy {
                xn1 = compact_wy_apply_inverse_f16_gpu(&xn1, &wy.y, &wy.t, n, d, wy.k);
            }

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

            let oh = if use_tropical {
                gpu_tropical_causal_attention(
                    &qh,
                    k_cache,
                    v_cache,
                    h,
                    n,
                    self.len,
                    max_seq,
                    dh,
                    scale,
                    cfg.tropical_attn_topk,
                    eff_pinned,
                )
            } else {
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
                oh
            };

            let ctx = if n == 1 {
                oh.reshape(vec![1, d])
            } else {
                permute_hl_to_lh_f16_gpu(&oh, 1, n, h, dh)
            };
            gpu_post_attn_and_mlp(blk, &mut x, &ctx, n, cfg);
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
        self.pinned_prefix = next_pinned_prefix;
        self.rope_state = next_rope_state;
        Ok(out)
    }
}

// ============================================================================
// GPU-Resident Port-Hamiltonian Dynamical Inference (System V)
// ============================================================================

/// GPU-resident FP32 Port-Hamiltonian dynamical block on Apple Silicon Metal.
///
/// Uses the single-dispatch fused RK2 kernel [`port_hamiltonian_step_f32_metal`]
/// for low-latency inference (`d <= 1024 && batch <= 256`), and automatically
/// switches to the hardware-MMA SGEMM RK2 integrator
/// [`port_hamiltonian_rk2_fwd_f32_gpu`] for wider states or large batches.
pub struct GpuPortHamiltonianBlock {
    pub config: PortHamiltonianConfig,
    u_j: GpuTensor,
    v_j: GpuTensor,
    l_r: GpuTensor,
    h_raw: GpuTensor,
    h_diag: GpuTensor,
    alpha: GpuTensor,
    b_port: Option<GpuTensor>,
}

impl GpuPortHamiltonianBlock {
    /// Upload all parameters of a CPU [`PortHamiltonianBlock`] once into FP32 Metal buffers.
    pub fn from_block(block: &PortHamiltonianBlock) -> Self {
        let cfg = block.config.clone();
        let d = cfg.d_model;
        let rs = cfg.skew_rank;
        let rd = cfg.diss_rank;
        let pm = cfg.port_dim;
        let h_diag_cpu = block.h_diag();
        Self {
            u_j: upload_f32_tensor(vec![d, rs], &block.u_j),
            v_j: upload_f32_tensor(vec![d, rs], &block.v_j),
            l_r: upload_f32_tensor(vec![d, rd], &block.l_r),
            h_raw: upload_f32_tensor(vec![d], &block.h_raw),
            h_diag: upload_f32_tensor(vec![d], &h_diag_cpu),
            alpha: upload_f32_tensor(vec![d], &block.alpha),
            b_port: if pm > 0 {
                Some(upload_f32_tensor(vec![d, pm], &block.b_port))
            } else {
                None
            },
            config: cfg,
        }
    }

    /// Execute all RK2 midpoint substeps entirely on Metal GPU, returning an FP32 `[batch, d_model]` tensor.
    pub fn forward_gpu(
        &self,
        x: &GpuTensor,
        u: Option<&GpuTensor>,
        batch: usize,
    ) -> GpuTensor {
        let d = self.config.d_model;
        let rs = self.config.skew_rank;
        let rd = self.config.diss_rank;
        let pm = self.config.port_dim;
        let substeps = self.config.substeps.max(1);
        if batch == 0 || d == 0 {
            return GpuTensor::new_f32(vec![batch, d]);
        }

        if d <= 1024 && batch <= 256 {
            let h_step = self.config.dt / (substeps as f32);
            let uj_opt = (rs > 0).then_some(&self.u_j);
            let vj_opt = (rs > 0).then_some(&self.v_j);
            let lr_opt = (rd > 0).then_some(&self.l_r);
            let u_opt = if pm > 0 { u } else { None };
            let mut curr = port_hamiltonian_step_f32_metal(
                x,
                uj_opt,
                vj_opt,
                lr_opt,
                &self.h_diag,
                Some(&self.alpha),
                self.b_port.as_ref(),
                u_opt,
                batch,
                d,
                rs,
                rd,
                pm,
                h_step,
            );
            for _ in 1..substeps {
                curr = port_hamiltonian_step_f32_metal(
                    &curr,
                    uj_opt,
                    vj_opt,
                    lr_opt,
                    &self.h_diag,
                    Some(&self.alpha),
                    self.b_port.as_ref(),
                    u_opt,
                    batch,
                    d,
                    rs,
                    rd,
                    pm,
                    h_step,
                );
            }
            curr
        } else {
            let u_opt = if pm > 0 { u } else { None };
            let (out, _cache) = port_hamiltonian_rk2_fwd_f32_gpu(
                x,
                &self.u_j,
                &self.v_j,
                &self.l_r,
                &self.h_raw,
                &self.alpha,
                self.b_port.as_ref(),
                u_opt,
                batch,
                d,
                rs,
                rd,
                pm,
                self.config.dt,
                substeps,
            );
            out
        }
    }

    /// Host convenience wrapper: upload `x` (and optional `u`), run on Metal GPU inside one batch,
    /// and download `[batch, d_model]`.
    pub fn forward_batch(&self, x: &[f32], u: Option<&[f32]>, batch: usize) -> Vec<f32> {
        let d = self.config.d_model;
        let pm = self.config.port_dim;
        assert_eq!(x.len(), batch * d, "x length must equal batch * d_model");
        if batch == 0 || d == 0 {
            return Vec::new();
        }
        let _batch = begin_batch();
        let gx = upload_f32_tensor(vec![batch, d], x);
        let gu = if pm > 0 {
            u.map(|s| {
                assert_eq!(s.len(), batch * pm, "u length must equal batch * port_dim");
                upload_f32_tensor(vec![batch, pm], s)
            })
        } else {
            None
        };
        self.forward_gpu(&gx, gu.as_ref(), batch).download_to_f32()
    }
}

/// Multi-layer GPU-resident stack of [`GpuPortHamiltonianBlock`]s.
pub struct GpuPortHamiltonianStack {
    pub blocks: Vec<GpuPortHamiltonianBlock>,
}

impl GpuPortHamiltonianStack {
    /// Upload an entire CPU [`PortHamiltonianStack`] to Metal GPU buffers.
    pub fn from_stack(stack: &PortHamiltonianStack) -> Self {
        Self {
            blocks: stack
                .blocks
                .iter()
                .map(GpuPortHamiltonianBlock::from_block)
                .collect(),
        }
    }

    /// Execute all blocks sequentially on GPU with zero CPU↔GPU readbacks.
    pub fn forward_gpu(
        &self,
        x: &GpuTensor,
        u: Option<&GpuTensor>,
        batch: usize,
    ) -> GpuTensor {
        assert!(!self.blocks.is_empty(), "GpuPortHamiltonianStack is empty");
        let mut curr = self.blocks[0].forward_gpu(x, u, batch);
        for blk in &self.blocks[1..] {
            curr = blk.forward_gpu(&curr, u, batch);
        }
        curr
    }

    /// Host convenience wrapper running all blocks inside a single Metal command buffer batch.
    pub fn forward_batch(&self, x: &[f32], u: Option<&[f32]>, batch: usize) -> Vec<f32> {
        assert!(!self.blocks.is_empty(), "GpuPortHamiltonianStack is empty");
        let d = self.blocks[0].config.d_model;
        let pm = self.blocks[0].config.port_dim;
        assert_eq!(x.len(), batch * d, "x length must equal batch * d_model");
        if batch == 0 || d == 0 {
            return Vec::new();
        }
        let _batch = begin_batch();
        let gx = upload_f32_tensor(vec![batch, d], x);
        let gu = if pm > 0 {
            u.map(|s| {
                assert_eq!(s.len(), batch * pm, "u length must equal batch * port_dim");
                upload_f32_tensor(vec![batch, pm], s)
            })
        } else {
            None
        };
        self.forward_gpu(&gx, gu.as_ref(), batch).download_to_f32()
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

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn test_gpu_exotic_etf_cayley_ldr_matches_cpu() {
        use crate::model::ExoticMlpType;

        for use_rope_2d in [false, true] {
            let mut cfg = ImageTransformerConfig::pilot();
            cfg.vocab_text = 64;
            cfg.vocab_image = 32;
            cfg.hidden_size = 128; // power-of-2 in 4..=512 (native GPU ETF + LDR FFT)
            cfg.num_layers = 2;
            cfg.num_heads = 2; // head_dim = 64 (native FlashAttention kernel)
            cfg.mlp_intermediate = 256;
            cfg.max_text_len = 8;
            cfg.image_grid_h = 2;
            cfg.image_grid_w = 3;
            cfg.bos_token = 64;
            cfg.sep_image_token = 65;
            cfg.eos_token = 66;
            cfg.stable_image_positions = use_rope_2d;
            cfg.use_rope_2d = use_rope_2d;
            cfg.mlp_type = ExoticMlpType::ZeroWeightEtf {
                num_bases: 4,
                top_k: 64,
            };
            cfg.cayley_rotor_rank = 8;
            cfg.ldr_proj_rank = 4;

            let mut cpu = ImageTransformer::from_config(cfg);
            cpu.init_random(777);
            let gpu = GpuImageTransformer::from_model(&cpu);

            // Confirm native GPU exotic paths are active (no CPU fallbacks).
            for blk in &gpu.blocks {
                assert!(matches!(blk.o_proj, GpuOProj::Ldr(ref l) if l.cpu_fallback.is_none()));
                assert!(blk.cayley_rotor.is_some());
                assert!(matches!(blk.mlp, GpuMlp::Etf(ref e) if e.cpu_fallback.is_none()));
            }

            let seq = vec![64, 3, 5, 65, 67, 70, 72, 68, 69];
            let cpu_logits = cpu.forward(&seq).unwrap();
            let gpu_logits = gpu.forward(&seq).unwrap();
            assert_eq!(cpu_logits.len(), gpu_logits.len());
            let cos = cosine_sim(&cpu_logits, &gpu_logits);
            let max_err = cpu_logits
                .iter()
                .zip(&gpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                cos > 0.995 && max_err < 5e-2,
                "GPU vs CPU ETF+Cayley+LDR forward (rope={use_rope_2d}): cos={cos:.6}, max_err={max_err:.5}"
            );

            // Prefill + multi-step KV-cached GpuDecodeSession vs CPU DecodeSession.
            let mut cpu_sess = cpu.decode_session();
            let mut gpu_sess = gpu.decode_session();
            let c0 = cpu_sess.forward(&seq[..4]).unwrap();
            let g0 = gpu_sess.forward(&seq[..4]).unwrap();
            let err0 = c0.iter().zip(&g0).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            let cos0 = cosine_sim(&c0, &g0);
            assert!(
                cos0 > 0.995 && err0 < 5e-2,
                "ETF+Cayley+LDR prefill (rope={use_rope_2d}): cos={cos0:.6}, max_err={err0:.5}"
            );

            for (step, &tok) in seq[4..].iter().enumerate() {
                let ci = cpu_sess.forward(&[tok]).unwrap();
                let gi = gpu_sess.forward(&[tok]).unwrap();
                let err = ci.iter().zip(&gi).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                let cos_i = cosine_sim(&ci, &gi);
                assert!(
                    cos_i > 0.995 && err < 5e-2,
                    "ETF+Cayley+LDR decode step {step} (rope={use_rope_2d}): cos={cos_i:.6}, max_err={err:.5}"
                );
            }
        }
    }

    #[test]
    fn test_gpu_exotic_symplectic_tropical_wy_matches_cpu() {
        use crate::model::ExoticMlpType;

        let mut cfg = ImageTransformerConfig::pilot();
        cfg.vocab_text = 64;
        cfg.vocab_image = 32;
        cfg.hidden_size = 128;
        cfg.num_layers = 2;
        cfg.num_heads = 2; // head_dim = 64
        cfg.mlp_intermediate = 64;
        cfg.max_text_len = 8;
        cfg.image_grid_h = 3;
        cfg.image_grid_w = 3;
        cfg.bos_token = 64;
        cfg.sep_image_token = 65;
        cfg.eos_token = 66;
        cfg.stable_image_positions = true;
        cfg.use_rope_2d = true;
        cfg.mlp_type = ExoticMlpType::Symplectic {
            num_layers: 3,
            dt: 0.25,
        };
        cfg.tropical_attn_topk = 6;

        let mut cpu = ImageTransformer::from_config(cfg);
        cpu.init_random(919);
        // Inject a strong column outlier to exercise Compact WY preconditioning on GPU.
        for r in 0..cpu.config.hidden_size {
            cpu.blocks[0].q_proj.weight[r * cpu.config.hidden_size + 5] += 3.0;
        }
        cpu.apply_wy_preconditioning(8);
        let gpu = GpuImageTransformer::from_model(&cpu);

        for blk in &gpu.blocks {
            assert!(blk.attn_wy.is_some());
            assert!(matches!(blk.mlp, GpuMlp::Symplectic(ref s) if s.len() == 3));
        }

        // Sequence length 13 > tropical_attn_topk (6) exercises tropical GPU routing!
        let seq = vec![64, 3, 5, 65, 67, 68, 69, 70, 71, 72, 73, 74, 75];
        let cpu_logits = cpu.forward(&seq).unwrap();
        let gpu_logits = gpu.forward(&seq).unwrap();
        assert_eq!(cpu_logits.len(), gpu_logits.len());
        let cos = cosine_sim(&cpu_logits, &gpu_logits);
        let max_err = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            cos > 0.99 && max_err < 1e-1,
            "GPU vs CPU Symplectic+Tropical+WY forward: cos={cos:.6}, max_err={max_err:.5}"
        );

        // Prefill (len=4 <= 6, FlashAttention) + autoregressive steps crossing into Tropical (>6).
        let mut cpu_sess = cpu.decode_session();
        let mut gpu_sess = gpu.decode_session();
        let c0 = cpu_sess.forward(&seq[..4]).unwrap();
        let g0 = gpu_sess.forward(&seq[..4]).unwrap();
        let err0 = c0.iter().zip(&g0).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        let cos0 = cosine_sim(&c0, &g0);
        assert!(
            cos0 > 0.995 && err0 < 5e-2,
            "Symplectic+Tropical+WY prefill: cos={cos0:.6}, max_err={err0:.5}"
        );

        for (step, &tok) in seq[4..].iter().enumerate() {
            let ci = cpu_sess.forward(&[tok]).unwrap();
            let gi = gpu_sess.forward(&[tok]).unwrap();
            let err = ci.iter().zip(&gi).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
            let cos_i = cosine_sim(&ci, &gi);
            assert!(
                cos_i > 0.99 && err < 1e-1,
                "Symplectic+Tropical+WY decode step {step}: cos={cos_i:.6}, max_err={err:.5}"
            );
        }
    }

    #[test]
    fn test_gpu_port_hamiltonian_stack_matches_cpu() {
        let mut state: u64 = 0x5048_6770_7531_u64;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let cases = [
            // (batch, d_model, skew_rank, diss_rank, port_dim, substeps, layers)
            (16usize, 128usize, 8usize, 8usize, 0usize, 3usize, 2usize),
            (24, 256, 12, 10, 16, 2, 2),
            // Large batch (> 256) exercises hardware-MMA SGEMM RK2 forward path
            (300, 128, 16, 12, 8, 2, 2),
        ];

        for &(batch, d, rs, rd, pm, substeps, layers) in &cases {
            let cfg = PortHamiltonianConfig {
                d_model: d,
                skew_rank: rs,
                diss_rank: rd,
                port_dim: pm,
                dt: 0.15,
                substeps,
            };
            let cpu_stack = PortHamiltonianStack::new(layers, cfg, 4242 + d as u64).unwrap();
            let gpu_stack = GpuPortHamiltonianStack::from_stack(&cpu_stack);

            let x: Vec<f32> = (0..batch * d)
                .map(|_| next_f32() * 2.0 - 1.0)
                .collect();
            let u: Option<Vec<f32>> = if pm > 0 {
                Some(
                    (0..batch * pm)
                        .map(|_| next_f32() * 1.4 - 0.7)
                        .collect(),
                )
            } else {
                None
            };

            let (cpu_out, _) = cpu_stack.forward_batch(&x, u.as_deref(), batch);
            let gpu_out = gpu_stack.forward_batch(&x, u.as_deref(), batch);
            assert_eq!(cpu_out.len(), gpu_out.len());
            let cos = cosine_sim(&cpu_out, &gpu_out);
            let max_err = cpu_out
                .iter()
                .zip(&gpu_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                cos > 0.99999 && max_err < 1e-4,
                "GpuPortHamiltonianStack(B={batch}, D={d}, pm={pm}) mismatch: cos={cos:.7}, max_err={max_err:.3e}"
            );
        }
    }
}
