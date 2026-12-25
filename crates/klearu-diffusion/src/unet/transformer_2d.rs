//! Transformer2DModel — applies N transformer blocks to a flattened
//! latent grid, with cross-attention to text.
//!
//! Sequence per BasicTransformerBlock:
//!   - LayerNorm → SelfAttention (residual)
//!   - LayerNorm → CrossAttention (residual)
//!   - LayerNorm → FeedForward (GeGLU) (residual)
//!
//! The outer Transformer2DModel:
//!   - GroupNorm input
//!   - Linear or Conv 1×1 input projection
//!   - reshape [B,C,H,W] → [B,H*W,C]
//!   - N basic blocks
//!   - reshape back
//!   - Linear or Conv 1×1 output projection
//!   - residual + input

use std::sync::OnceLock;

use crate::error::Result;
use crate::layers::{Attention, GroupNorm, LayerNorm, Linear, Conv2d, gelu_inplace};
use crate::weight::{ComponentTensors, load_conv2d, load_group_norm, load_layer_norm, load_linear};

#[inline]
fn btb_trace() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("KLEARU_BTB_TRACE").is_some())
}

#[cfg(feature = "metal")]
#[inline]
fn disable_fused_norms() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("KLEARU_DISABLE_FUSED_NORMS").is_some())
}

#[cfg(feature = "metal")]
#[inline]
fn enable_mpsgraph_geglu() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("KLEARU_ENABLE_MPSGRAPH_GEGLU").is_some())
}

#[cfg(feature = "metal")]
#[inline]
pub(crate) fn disable_gpu_transformer() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("KLEARU_DISABLE_GPU_TRANSFORMER").is_some())
}

/// Reshape [N, C, H*W] → [N, H*W, C]. Spatially transposes the (C, HW) slab
/// for each batch. Parallelised across batches.
fn nchw_to_nhwc(src: &[f32], n: usize, c: usize, hw: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut dst = vec![0.0f32; n * hw * c];
    dst.par_chunks_mut(hw * c).enumerate().for_each(|(ni, dst_n)| {
        let src_n = &src[ni * c * hw..(ni + 1) * c * hw];
        for ci in 0..c {
            let src_row = &src_n[ci * hw..(ci + 1) * hw];
            for j in 0..hw {
                dst_n[j * c + ci] = src_row[j];
            }
        }
    });
    dst
}

/// Reshape [N, H*W, C] → [N, C, H*W]. Inverse of `nchw_to_nhwc`.
fn nhwc_to_nchw(src: &[f32], n: usize, c: usize, hw: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut dst = vec![0.0f32; n * c * hw];
    dst.par_chunks_mut(c * hw).enumerate().for_each(|(ni, dst_n)| {
        let src_n = &src[ni * hw * c..(ni + 1) * hw * c];
        for ci in 0..c {
            let dst_row = &mut dst_n[ci * hw..(ci + 1) * hw];
            for j in 0..hw {
                dst_row[j] = src_n[j * c + ci];
            }
        }
    });
    dst
}

/// Cross-frame Reference-Only self-attention configuration for video diffusion.
///
/// When active (`ref_strength > 0.0`, `num_frames >= 2`, and `n % num_frames == 0`),
/// each spatial self-attention layer lets frame `(b, f)` attend jointly over its own
/// spatial tokens AND anchor frame `(b, 0)` (plus `(b, f - 1)` when `anchor_prev_frame`
/// is enabled and `num_frames >= 3`), locking subject identity across the video window
/// while preserving CFG independence (`uncond` anchors strictly to `uncond` frame 0,
/// `cond` anchors strictly to `cond` frame 0) and keeping frame 0 mathematically
/// identical to standard self-attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoRefAttnConfig {
    /// Number of frames `F` per batch item (`n = B * F`).
    pub num_frames: usize,
    /// Blend strength in `[0.0, 1.0]` between standard self-attention (`0.0`) and
    /// cross-frame reference self-attention (`1.0`).
    pub ref_strength: f32,
    /// When `true` and `num_frames >= 3` (at sequence lengths `<= 1024`), also
    /// include the previous frame `(b, f - 1)` in the KV context alongside `(b, f)`
    /// and anchor `(b, 0)` for smooth frame-to-frame continuity.
    pub anchor_prev_frame: bool,
}

impl VideoRefAttnConfig {
    /// Construct a cross-frame reference self-attention config with `anchor_prev_frame: true`.
    #[inline]
    pub fn new(num_frames: usize, ref_strength: f32) -> Self {
        Self {
            num_frames,
            ref_strength: if ref_strength.is_finite() {
                ref_strength.clamp(0.0, 1.0)
            } else {
                0.0
            },
            anchor_prev_frame: true,
        }
    }

    /// Return a copy with `ref_strength` scaled by `factor` (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn scaled(self, factor: f32) -> Self {
        let s = self.ref_strength * factor;
        Self {
            ref_strength: if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 },
            ..self
        }
    }

    /// Returns `true` iff cross-frame reference attention should activate for batch size `n`.
    #[inline]
    pub fn is_active(&self, n: usize) -> bool {
        self.ref_strength.is_finite()
            && self.ref_strength > 0.0
            && self.num_frames >= 2
            && n >= self.num_frames
            && n % self.num_frames == 0
    }

    /// Returns whether 3-frame KV context `[x_f, x_0, x_{f-1}]` should be used for `seq`.
    /// Capped at `seq <= 1024` so high-resolution `64×64` (`seq = 4096`) attention stays
    /// bounded to 2-frame `[x_f, x_0]`.
    #[inline]
    pub fn use_prev_frame(&self, seq: usize) -> bool {
        self.anchor_prev_frame && self.num_frames >= 3 && seq <= 1024
    }
}

pub struct BasicTransformerBlock {
    pub norm1: LayerNorm,
    pub self_attn: Attention,
    pub norm2: LayerNorm,
    pub cross_attn: Attention,
    pub norm3: LayerNorm,
    pub ff: FeedForwardGeGLU,
    pub dim: usize,
}

impl BasicTransformerBlock {
    pub fn new(dim: usize, num_heads: usize, head_dim: usize, cross_attention_dim: usize) -> Self {
        Self {
            norm1: LayerNorm::new(dim, 1e-5),
            self_attn: Attention::new(dim, dim, num_heads, head_dim, true),
            norm2: LayerNorm::new(dim, 1e-5),
            cross_attn: Attention::new(dim, cross_attention_dim, num_heads, head_dim, true),
            norm3: LayerNorm::new(dim, 1e-5),
            ff: FeedForwardGeGLU::new(dim, 4 * dim),
            dim,
        }
    }

    /// Forward over a [n × seq × dim] tensor (already reshaped from spatial).
    pub fn forward(
        &self,
        x: &mut Vec<f32>,
        n: usize,
        seq: usize,
        text_emb: &[f32],
        text_seq: usize,
    ) {
        self.forward_with_grid(x, n, seq, None, text_emb, text_seq);
    }

    /// Forward over a [n × seq × dim] tensor with optional 2D spatial grid `(h, w)`
    /// (`h * w == seq`) forwarded to self-attention for opt-in FMM attention.
    pub fn forward_with_grid(
        &self,
        x: &mut Vec<f32>,
        n: usize,
        seq: usize,
        grid_hw: Option<(usize, usize)>,
        text_emb: &[f32],
        text_seq: usize,
    ) {
        self.forward_with_grid_and_ref(x, n, seq, grid_hw, text_emb, text_seq, None);
    }

    /// Forward over a `[n × seq × dim]` tensor with optional 2D spatial grid `(h, w)`
    /// and optional cross-frame Reference-Only self-attention (`VideoRefAttnConfig`).
    ///
    /// When `ref_attn` is `None` or inactive (`!cfg.is_active(n)`), executes the
    /// exact standard self-attention path bit-for-bit with zero overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_grid_and_ref(
        &self,
        x: &mut Vec<f32>,
        n: usize,
        seq: usize,
        grid_hw: Option<(usize, usize)>,
        text_emb: &[f32],
        text_seq: usize,
        ref_attn: Option<VideoRefAttnConfig>,
    ) {
        let trace = btb_trace();
        // When n==2 (CFG batch), also logs the per-element mean|batch1 - batch0|
        // — the cond-vs-uncond signal at this point in the network. Should
        // grow at each cross-attn site (where text gets mixed in) and
        // propagate forward.
        let half = if n == 2 { x.len() / 2 } else { 0 };
        let stat = |label: &str, v: &[f32]| {
            if trace {
                let mut mn = f32::INFINITY; let mut mx = f32::NEG_INFINITY;
                let mut nan = 0; let mut inf = 0; let mut sum_abs = 0.0f64;
                for &x in v {
                    if x.is_nan() { nan += 1; }
                    else if x.is_infinite() { inf += 1; }
                    else { mn = mn.min(x); mx = mx.max(x); sum_abs += x.abs() as f64; }
                }
                let extra = if n == 2 && v.len() == 2 * half && half > 0 {
                    let (a, b) = v.split_at(half);
                    let mut diff = 0.0f64;
                    for (u, c) in a.iter().zip(b.iter()) {
                        let d = (c - u).abs();
                        if d.is_finite() { diff += d as f64; }
                    }
                    format!(", mean|c-u|={:.5}", diff / half as f64)
                } else { String::new() };
                eprintln!("        [btb] {label:<24} len={}, min={mn:.3}, max={mx:.3}, mean_abs={:.4}, NaN={nan}, Inf={inf}{extra}",
                          v.len(), sum_abs / v.len() as f64);
            }
        };
        stat("input", x);

        // Self-attention (optionally anchored to Frame 0 / prev frame via VideoRefAttnConfig).
        let mut x_norm = x.clone();
        self.norm1.forward_inplace(&mut x_norm);
        stat("after norm1", &x_norm);
        let active_ref = ref_attn.filter(|cfg| cfg.is_active(n));
        if let Some(cfg) = active_ref {
            let s = cfg.ref_strength.clamp(0.0, 1.0);
            let use_prev = cfg.use_prev_frame(seq);
            let kv_mult = if use_prev { 3 } else { 2 };
            let kv_seq = kv_mult * seq;
            let dim = self.dim;
            let frame_elems = seq * dim;
            let num_frames = cfg.num_frames;
            let mut kv_concat = vec![0.0f32; n * kv_seq * dim];
            for idx in 0..n {
                let b = idx / num_frames;
                let f = idx % num_frames;
                let anchor_idx = b * num_frames;
                let dst_base = idx * kv_mult * frame_elems;
                let cur_src = &x_norm[idx * frame_elems..(idx + 1) * frame_elems];
                let anc_src = &x_norm[anchor_idx * frame_elems..(anchor_idx + 1) * frame_elems];
                kv_concat[dst_base..dst_base + frame_elems].copy_from_slice(cur_src);
                kv_concat[dst_base + frame_elems..dst_base + 2 * frame_elems]
                    .copy_from_slice(anc_src);
                if use_prev {
                    let prev_idx = b * num_frames + f.saturating_sub(1);
                    let prev_src = &x_norm[prev_idx * frame_elems..(prev_idx + 1) * frame_elems];
                    kv_concat[dst_base + 2 * frame_elems..dst_base + 3 * frame_elems]
                        .copy_from_slice(prev_src);
                }
            }
            let mut sa_ref = vec![0.0f32; x.len()];
            self.self_attn.forward(&x_norm, &kv_concat, n, seq, kv_seq, false, &mut sa_ref);
            if s >= 0.999 {
                stat("after self_attn (ref)", &sa_ref);
                for i in 0..x.len() { x[i] += sa_ref[i]; }
            } else {
                let mut sa_self = vec![0.0f32; x.len()];
                self.self_attn.forward_with_grid(
                    &x_norm, &x_norm, n, seq, seq, false, grid_hw, &mut sa_self,
                );
                let inv_s = 1.0 - s;
                for i in 0..x.len() {
                    x[i] += inv_s * sa_self[i] + s * sa_ref[i];
                }
                stat("after self_attn (blend)", &sa_ref);
            }
        } else {
            let mut sa_out = vec![0.0f32; x.len()];
            self.self_attn.forward_with_grid(
                &x_norm, &x_norm, n, seq, seq, false, grid_hw, &mut sa_out,
            );
            stat("after self_attn", &sa_out);
            for i in 0..x.len() { x[i] += sa_out[i]; }
        }
        stat("after self_attn+res", x);

        // Cross-attention
        let mut x_norm = x.clone();
        self.norm2.forward_inplace(&mut x_norm);
        stat("after norm2", &x_norm);
        let mut ca_out = vec![0.0f32; x.len()];
        self.cross_attn.forward(&x_norm, text_emb, n, seq, text_seq, false, &mut ca_out);
        stat("after cross_attn", &ca_out);
        for i in 0..x.len() { x[i] += ca_out[i]; }
        stat("after cross_attn+res", x);

        // FF
        let mut x_norm = x.clone();
        self.norm3.forward_inplace(&mut x_norm);
        stat("after norm3", &x_norm);
        let ff_out = self.ff.forward(&x_norm);
        stat("after ff", &ff_out);
        for i in 0..x.len() { x[i] += ff_out[i]; }
        stat("after ff+res", x);
    }

    /// GPU-resident forward. `x` is fp16 GpuTensor `[N, seq, dim]`;
    /// `text_emb` is fp16 GpuTensor `[N, text_seq, cross_attn_dim]`.
    /// Returns the updated x as a fresh GpuTensor.
    ///
    /// Chains: norm1 → self_attn → residual → norm2 → cross_attn → residual
    ///       → norm3 → GeGLU FF → residual. All ops on GPU.
    #[cfg(feature = "metal")]
    pub fn forward_gpu(
        &self,
        x_gpu: &crate::metal_backend::GpuTensor,
        n: usize,
        seq: usize,
        text_emb_gpu: &crate::metal_backend::GpuTensor,
        text_seq: usize,
    ) -> crate::metal_backend::GpuTensor {
        let mut x = x_gpu.clone_data();
        self.forward_gpu_inplace(&mut x, n, seq, text_emb_gpu, text_seq, None);
        x
    }

    /// In-place GPU-resident forward. Avoids a redundant `clone_data()` blit
    /// between stacked transformer blocks and, when `text_emb_key` is `Some`,
    /// uses `Attention::forward_cross_cached_gpu` to reuse K/V across steps.
    #[cfg(feature = "metal")]
    pub fn forward_gpu_inplace(
        &self,
        x: &mut crate::metal_backend::GpuTensor,
        n: usize,
        seq: usize,
        text_emb_gpu: &crate::metal_backend::GpuTensor,
        text_seq: usize,
        text_emb_key: Option<u64>,
    ) {
        self.forward_gpu_inplace_with_grid(x, n, seq, None, text_emb_gpu, text_seq, text_emb_key);
    }

    /// Like [`Self::forward_gpu_inplace`], passing optional 2D spatial grid `(h, w)`
    /// (`h * w == seq`) to self-attention for opt-in FMM GPU attention.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_inplace_with_grid(
        &self,
        x: &mut crate::metal_backend::GpuTensor,
        n: usize,
        seq: usize,
        grid_hw: Option<(usize, usize)>,
        text_emb_gpu: &crate::metal_backend::GpuTensor,
        text_seq: usize,
        text_emb_key: Option<u64>,
    ) {
        self.forward_gpu_inplace_with_grid_and_ref(
            x,
            n,
            seq,
            grid_hw,
            text_emb_gpu,
            text_seq,
            text_emb_key,
            None,
        );
    }

    /// Like [`Self::forward_gpu_inplace_with_grid`], with optional cross-frame
    /// Reference-Only self-attention (`VideoRefAttnConfig`) executed natively on Metal GPU.
    ///
    /// When `ref_attn` is `None` or inactive (`!cfg.is_active(n)`), dispatches the
    /// exact standard self-attention kernel bit-for-bit with zero overhead.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_inplace_with_grid_and_ref(
        &self,
        x: &mut crate::metal_backend::GpuTensor,
        n: usize,
        seq: usize,
        grid_hw: Option<(usize, usize)>,
        text_emb_gpu: &crate::metal_backend::GpuTensor,
        text_seq: usize,
        text_emb_key: Option<u64>,
        ref_attn: Option<VideoRefAttnConfig>,
    ) {
        use crate::metal_backend::*;
        let dim = self.norm1.normalized_shape;
        // KLEARU_DISABLE_FUSED_NORMS=1 reverts to a clone + in-place LN
        // (separate buffers); default uses the fused out-of-place kernel.
        let disable_fused = disable_fused_norms();

        // norm1 + self-attn + residual.
        let n1_g = weight_f16_buffer(&self.norm1.gamma);
        let n1_b = weight_f16_buffer(&self.norm1.beta);
        let x_norm = if disable_fused {
            let mut t = x.clone_data();
            layer_norm_f16_gpu(&mut t, &n1_g, &n1_b, dim, self.norm1.eps);
            t
        } else {
            layer_norm_f16_gpu_out(x, &n1_g, &n1_b, dim, self.norm1.eps)
        };
        let active_ref = ref_attn.filter(|cfg| cfg.is_active(n));
        if let Some(cfg) = active_ref {
            let s = cfg.ref_strength.clamp(0.0, 1.0);
            let use_prev = cfg.use_prev_frame(seq);
            let kv_mult = if use_prev { 3 } else { 2 };
            let kv_seq = kv_mult * seq;
            let frame_elems = seq * dim;
            let kv_frame_elems = kv_seq * dim;
            let num_frames = cfg.num_frames;

            let h_heads = self.self_attn.num_heads;
            let d_head = self.self_attn.head_dim;
            let uses_tiled_or_flash = matches!(d_head, 32 | 64 | 96 | 128) || force_flash_attn();
            const MAX_SCORES_FLOATS: usize = 64 * 1024 * 1024; // 256 MB f32 score cap

            if s < 0.999 {
                let chunk_self = if uses_tiled_or_flash {
                    n
                } else {
                    let per_sample = h_heads.saturating_mul(seq).saturating_mul(seq).max(1);
                    (MAX_SCORES_FLOATS / per_sample).clamp(1, n)
                };
                if chunk_self >= n {
                    let sa_self = self.self_attn.forward_gpu_self(&x_norm, n, seq);
                    eadd_scaled_f16_gpu(x, &sa_self, 1.0 - s);
                    drop(sa_self);
                } else {
                    let sa_self = GpuTensor::new_f16(vec![n * seq, dim]);
                    let mut start = 0usize;
                    while start < n {
                        let end = (start + chunk_self).min(n);
                        let c_n = end - start;
                        let q_chunk = GpuTensor::new_f16(vec![c_n, seq, dim]);
                        blit_copy_f16(
                            &x_norm.buffer,
                            start * frame_elems,
                            &q_chunk.buffer,
                            0,
                            c_n * frame_elems,
                        );
                        let out_chunk = self.self_attn.forward_gpu_self(&q_chunk, c_n, seq);
                        drop(q_chunk);
                        blit_copy_f16(
                            &out_chunk.buffer,
                            0,
                            &sa_self.buffer,
                            start * frame_elems,
                            c_n * frame_elems,
                        );
                        drop(out_chunk);
                        start = end;
                    }
                    eadd_scaled_f16_gpu(x, &sa_self, 1.0 - s);
                    drop(sa_self);
                }
            }

            let chunk_ref = if uses_tiled_or_flash {
                n
            } else {
                let per_sample = h_heads.saturating_mul(seq).saturating_mul(kv_seq).max(1);
                (MAX_SCORES_FLOATS / per_sample).clamp(1, n)
            };

            let sa_ref = if chunk_ref >= n {
                let kv_concat = GpuTensor::new_f16(vec![n, kv_seq, dim]);
                for idx in 0..n {
                    let b = idx / num_frames;
                    let f = idx % num_frames;
                    let anchor_idx = b * num_frames;
                    let dst_base = idx * kv_frame_elems;
                    blit_copy_f16(
                        &x_norm.buffer,
                        idx * frame_elems,
                        &kv_concat.buffer,
                        dst_base,
                        frame_elems,
                    );
                    blit_copy_f16(
                        &x_norm.buffer,
                        anchor_idx * frame_elems,
                        &kv_concat.buffer,
                        dst_base + frame_elems,
                        frame_elems,
                    );
                    if use_prev {
                        let prev_idx = b * num_frames + f.saturating_sub(1);
                        blit_copy_f16(
                            &x_norm.buffer,
                            prev_idx * frame_elems,
                            &kv_concat.buffer,
                            dst_base + 2 * frame_elems,
                            frame_elems,
                        );
                    }
                }
                let out = self.self_attn.forward_gpu(&x_norm, &kv_concat, n, seq, kv_seq, false);
                drop(kv_concat);
                out
            } else {
                let out_all = GpuTensor::new_f16(vec![n * seq, dim]);
                let mut start = 0usize;
                while start < n {
                    let end = (start + chunk_ref).min(n);
                    let c_n = end - start;
                    let q_chunk = GpuTensor::new_f16(vec![c_n, seq, dim]);
                    blit_copy_f16(
                        &x_norm.buffer,
                        start * frame_elems,
                        &q_chunk.buffer,
                        0,
                        c_n * frame_elems,
                    );
                    let kv_chunk = GpuTensor::new_f16(vec![c_n, kv_seq, dim]);
                    for local in 0..c_n {
                        let idx = start + local;
                        let b = idx / num_frames;
                        let f = idx % num_frames;
                        let anchor_idx = b * num_frames;
                        let dst_base = local * kv_frame_elems;
                        blit_copy_f16(
                            &x_norm.buffer,
                            idx * frame_elems,
                            &kv_chunk.buffer,
                            dst_base,
                            frame_elems,
                        );
                        blit_copy_f16(
                            &x_norm.buffer,
                            anchor_idx * frame_elems,
                            &kv_chunk.buffer,
                            dst_base + frame_elems,
                            frame_elems,
                        );
                        if use_prev {
                            let prev_idx = b * num_frames + f.saturating_sub(1);
                            blit_copy_f16(
                                &x_norm.buffer,
                                prev_idx * frame_elems,
                                &kv_chunk.buffer,
                                dst_base + 2 * frame_elems,
                                frame_elems,
                            );
                        }
                    }
                    let out_chunk =
                        self.self_attn.forward_gpu(&q_chunk, &kv_chunk, c_n, seq, kv_seq, false);
                    drop(q_chunk);
                    drop(kv_chunk);
                    blit_copy_f16(
                        &out_chunk.buffer,
                        0,
                        &out_all.buffer,
                        start * frame_elems,
                        c_n * frame_elems,
                    );
                    drop(out_chunk);
                    start = end;
                }
                out_all
            };

            if s >= 0.999 {
                eadd_f16_gpu(x, &sa_ref);
            } else {
                eadd_scaled_f16_gpu(x, &sa_ref, s);
            }
            drop(sa_ref);
        } else {
            self.self_attn.forward_gpu_self_add_into_with_grid(&x_norm, x, n, seq, grid_hw);
        }
        drop(x_norm);

        // norm2 + cross-attn + residual.
        let n2_g = weight_f16_buffer(&self.norm2.gamma);
        let n2_b = weight_f16_buffer(&self.norm2.beta);
        let x_norm = if disable_fused {
            let mut t = x.clone_data();
            layer_norm_f16_gpu(&mut t, &n2_g, &n2_b, dim, self.norm2.eps);
            t
        } else {
            layer_norm_f16_gpu_out(x, &n2_g, &n2_b, dim, self.norm2.eps)
        };
        match text_emb_key {
            Some(key) => self.cross_attn.forward_cross_cached_gpu_add_into(
                &x_norm, text_emb_gpu, x, n, seq, text_seq, key,
            ),
            None => {
                let ca_out = self.cross_attn.forward_gpu(&x_norm, text_emb_gpu, n, seq, text_seq, false);
                eadd_f16_gpu(x, &ca_out);
            }
        }
        drop(x_norm);

        // norm3 + GeGLU FF + residual.
        let n3_g = weight_f16_buffer(&self.norm3.gamma);
        let n3_b = weight_f16_buffer(&self.norm3.beta);
        let x_norm = if disable_fused {
            let mut t = x.clone_data();
            layer_norm_f16_gpu(&mut t, &n3_g, &n3_b, dim, self.norm3.eps);
            t
        } else {
            layer_norm_f16_gpu_out(x, &n3_g, &n3_b, dim, self.norm3.eps)
        };
        let n_rows = n * seq;
        // KLEARU_ENABLE_MPSGRAPH_GEGLU=1 routes the feed-forward through
        // an MPSGraph-fused FFN. The default split-kernel path is faster
        // at this scale (per-call MPSGraph dispatch overhead exceeds the
        // fusion benefit) and more numerically stable.
        if enable_mpsgraph_geglu() {
            let ff_out = mpsgraph_geglu_ffn_f16_gpu(
                &x_norm,
                &self.ff.proj_in.weight, self.ff.proj_in.bias.as_deref(),
                &self.ff.proj_out.weight, self.ff.proj_out.bias.as_deref(),
                n_rows, dim, self.ff.hidden, dim,
            );
            drop(x_norm);
            eadd_f16_gpu(x, &ff_out);
        } else {
            let h = self.ff.proj_in.forward_gpu(&x_norm);
            drop(x_norm);
            let gated = geglu_split_f16_gpu(&h, n_rows, self.ff.hidden);
            drop(h);
            self.ff.proj_out.forward_gpu_add_into(&gated, x);
        }
    }
}

impl BasicTransformerBlock {
    /// Load weights at HF Diffusers prefix:
    ///   `<prefix>.norm1.{weight,bias}` LayerNorm
    ///   `<prefix>.attn1.{to_q,to_k,to_v,to_out.0}.{weight,bias?}` self-attn
    ///   `<prefix>.norm2.{weight,bias}`
    ///   `<prefix>.attn2.{to_q,to_k,to_v,to_out.0}.{weight,bias?}` cross-attn
    ///   `<prefix>.norm3.{weight,bias}`
    ///   `<prefix>.ff.net.0.proj.{weight,bias}` GeGLU input (proj_in)
    ///   `<prefix>.ff.net.2.{weight,bias}` GeGLU output (proj_out)
    pub fn load_from(&mut self, comp: &ComponentTensors, prefix: &str) -> Result<()> {
        load_layer_norm(comp, &format!("{prefix}.norm1"), &mut self.norm1)?;
        load_linear(comp, &format!("{prefix}.attn1.to_q"), &mut self.self_attn.to_q)?;
        load_linear(comp, &format!("{prefix}.attn1.to_k"), &mut self.self_attn.to_k)?;
        load_linear(comp, &format!("{prefix}.attn1.to_v"), &mut self.self_attn.to_v)?;
        load_linear(comp, &format!("{prefix}.attn1.to_out.0"), &mut self.self_attn.to_out)?;
        load_layer_norm(comp, &format!("{prefix}.norm2"), &mut self.norm2)?;
        load_linear(comp, &format!("{prefix}.attn2.to_q"), &mut self.cross_attn.to_q)?;
        load_linear(comp, &format!("{prefix}.attn2.to_k"), &mut self.cross_attn.to_k)?;
        load_linear(comp, &format!("{prefix}.attn2.to_v"), &mut self.cross_attn.to_v)?;
        load_linear(comp, &format!("{prefix}.attn2.to_out.0"), &mut self.cross_attn.to_out)?;
        load_layer_norm(comp, &format!("{prefix}.norm3"), &mut self.norm3)?;
        load_linear(comp, &format!("{prefix}.ff.net.0.proj"), &mut self.ff.proj_in)?;
        load_linear(comp, &format!("{prefix}.ff.net.2"), &mut self.ff.proj_out)?;
        Ok(())
    }
}

impl Transformer2DModel {
    /// Load at prefix `<...>.attentions.<n>` style.
    /// Names: `<prefix>.norm.{weight,bias}` GroupNorm
    ///        `<prefix>.proj_in.{weight,bias}` (Linear or Conv2d 1×1)
    ///        `<prefix>.transformer_blocks.<i>.{...}`
    ///        `<prefix>.proj_out.{weight,bias}`
    pub fn load_from(&mut self, comp: &ComponentTensors, prefix: &str) -> Result<()> {
        load_group_norm(comp, &format!("{prefix}.norm"), &mut self.norm)?;
        match &mut self.proj_in {
            ProjIn::Conv(c) => load_conv2d(comp, &format!("{prefix}.proj_in"), c)?,
            ProjIn::Linear(l) => load_linear(comp, &format!("{prefix}.proj_in"), l)?,
        }
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.load_from(comp, &format!("{prefix}.transformer_blocks.{i}"))?;
        }
        match &mut self.proj_out {
            ProjOut::Conv(c) => load_conv2d(comp, &format!("{prefix}.proj_out"), c)?,
            ProjOut::Linear(l) => load_linear(comp, &format!("{prefix}.proj_out"), l)?,
        }
        Ok(())
    }
}

/// Feed-forward with GeGLU activation:
///   x → Linear(dim → 2*hidden) → split into [a, b] → a · gelu(b) → Linear(hidden → dim)
pub struct FeedForwardGeGLU {
    pub proj_in: Linear,  // [dim → 2*hidden]
    pub proj_out: Linear, // [hidden → dim]
    pub dim: usize,
    pub hidden: usize,
}

impl FeedForwardGeGLU {
    pub fn new(dim: usize, hidden: usize) -> Self {
        Self {
            proj_in: Linear::new(dim, 2 * hidden, true),
            proj_out: Linear::new(hidden, dim, true),
            dim,
            hidden,
        }
    }
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        let trace = btb_trace();
        let stat = |label: &str, v: &[f32]| {
            if trace {
                let mut mn = f32::INFINITY; let mut mx = f32::NEG_INFINITY;
                let mut nan = 0; let mut inf = 0; let mut sum_abs = 0.0f64;
                for &x in v {
                    if x.is_nan() { nan += 1; }
                    else if x.is_infinite() { inf += 1; }
                    else { mn = mn.min(x); mx = mx.max(x); sum_abs += x.abs() as f64; }
                }
                let extra = if v.len() % 2 == 0 {
                    let half = v.len() / 2;
                    let (a, b) = v.split_at(half);
                    let mut diff = 0.0f64;
                    for (u, c) in a.iter().zip(b.iter()) {
                        let d = (c - u).abs();
                        if d.is_finite() { diff += d as f64; }
                    }
                    format!(", mean|c-u|={:.5}", diff / half as f64)
                } else { String::new() };
                eprintln!("          [ff]  {label:<24} len={}, min={mn:.3}, max={mx:.3}, mean_abs={:.4}, NaN={nan}, Inf={inf}{extra}",
                          v.len(), sum_abs / v.len() as f64);
            }
        };
        let n = x.len() / self.dim;
        let hidden = self.hidden;
        stat("input", x);
        let mut h = vec![0.0f32; n * 2 * hidden];
        self.proj_in.forward_batch(x, &mut h);
        stat("after proj_in", &h);

        // GeGLU: each row of h is [a (hidden) | b (hidden)]; output is a · gelu(b).
        // Split into separate `a` and `b` slabs so we can batch GELU across all
        // n*hidden elements in one pass (hits Metal kernel threshold on SDXL
        // where hidden ≥ 5120).
        let mut a_buf = vec![0.0f32; n * hidden];
        let mut b_buf = vec![0.0f32; n * hidden];
        h.par_chunks(2 * hidden)
            .zip(a_buf.par_chunks_mut(hidden).zip(b_buf.par_chunks_mut(hidden)))
            .for_each(|(h_row, (a_row, b_row))| {
                a_row.copy_from_slice(&h_row[..hidden]);
                b_row.copy_from_slice(&h_row[hidden..]);
            });
        stat("a (linear half)", &a_buf);
        stat("b (gate half)", &b_buf);

        gelu_inplace(&mut b_buf);
        stat("gelu(b)", &b_buf);

        // gated = a * gelu(b), elementwise (parallel).
        let mut gated = a_buf;
        gated.par_iter_mut().zip(b_buf.par_iter()).for_each(|(g, b)| *g *= b);
        stat("a * gelu(b)", &gated);

        let mut out = vec![0.0f32; n * self.dim];
        self.proj_out.forward_batch(&gated, &mut out);
        stat("after proj_out", &out);
        out
    }
}

/// The full Transformer2DModel: norm + proj_in + N blocks + proj_out + residual.
pub struct Transformer2DModel {
    pub norm: GroupNorm,
    pub proj_in: ProjIn,
    pub blocks: Vec<BasicTransformerBlock>,
    pub proj_out: ProjOut,
    pub channels: usize,
    /// Opt-in 2D-strided Token Merging (ToMeSD) for CPU forward (`KLEARU_TOME_RATIO`).
    tome_cfg: Option<crate::token_opt::TomeSdConfig>,
    /// Opt-in ToCa delta-token selective compute for CPU forward (`KLEARU_TOCA_KEEP`).
    toca_cfg: Option<crate::token_opt::TokenCacheConfig>,
    /// Per-layer ToCa token delta cache (inactive and zero-overhead when `toca_cfg` is `None`).
    toca_cache: std::sync::Mutex<crate::token_opt::TokenDeltaCache>,
}

/// SD 1.5 uses Conv 1×1 for proj_in/out; SDXL uses Linear (when use_linear_projection=true).
pub enum ProjIn {
    Conv(Conv2d),
    Linear(Linear),
}
pub enum ProjOut {
    Conv(Conv2d),
    Linear(Linear),
}

impl Transformer2DModel {
    pub fn new(
        channels: usize,
        num_heads: usize,
        head_dim: usize,
        cross_attention_dim: usize,
        num_layers: usize,
        use_linear_projection: bool,
        groups: usize,
    ) -> Self {
        let blocks = (0..num_layers)
            .map(|_| BasicTransformerBlock::new(channels, num_heads, head_dim, cross_attention_dim))
            .collect();
        let proj_in = if use_linear_projection {
            ProjIn::Linear(Linear::new(channels, channels, true))
        } else {
            ProjIn::Conv(Conv2d::new(channels, channels, 1, 1, 0, true))
        };
        let proj_out = if use_linear_projection {
            ProjOut::Linear(Linear::new(channels, channels, true))
        } else {
            ProjOut::Conv(Conv2d::new(channels, channels, 1, 1, 0, true))
        };
        Self {
            norm: GroupNorm::new(groups, channels, 1e-6),
            proj_in,
            blocks,
            proj_out,
            channels,
            tome_cfg: crate::token_opt::TomeSdConfig::from_env(),
            toca_cfg: crate::token_opt::TokenCacheConfig::from_env(),
            toca_cache: std::sync::Mutex::new(crate::token_opt::TokenDeltaCache::new()),
        }
    }

    /// Programmatically enable or disable ToMeSD 2D-strided token merging on CPU.
    pub fn set_tome_config(&mut self, cfg: Option<crate::token_opt::TomeSdConfig>) {
        self.tome_cfg = cfg;
    }

    /// Programmatically enable or disable ToCa delta-token caching on CPU
    /// (resets any previously cached token state).
    pub fn set_toca_config(&mut self, cfg: Option<crate::token_opt::TokenCacheConfig>) {
        self.toca_cfg = cfg;
        self.reset_toca_cache();
    }

    /// Clear cached ToCa token state (e.g. between independent generations).
    pub fn reset_toca_cache(&self) {
        let mut cache = self.toca_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.reset();
    }

    /// Forward [N, C, H, W] → [N, C, H, W] residual.
    /// `text_emb` is [n × text_seq × cross_attention_dim].
    pub fn forward(
        &self,
        input: &[f32],
        n: usize,
        h: usize,
        w: usize,
        text_emb: &[f32],
        text_seq: usize,
    ) -> Vec<f32> {
        self.forward_with_ref(input, n, h, w, text_emb, text_seq, None)
    }

    /// Forward `[N, C, H, W] → [N, C, H, W]` residual with optional cross-frame
    /// Reference-Only self-attention (`VideoRefAttnConfig`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_ref(
        &self,
        input: &[f32],
        n: usize,
        h: usize,
        w: usize,
        text_emb: &[f32],
        text_seq: usize,
        ref_attn: Option<VideoRefAttnConfig>,
    ) -> Vec<f32> {
        let c = self.channels;
        let hw = h * w;

        // norm + proj_in
        let mut x = input.to_vec();
        self.norm.forward_inplace(&mut x, n, h, w);
        let mut x_proj = match &self.proj_in {
            ProjIn::Conv(c) => {
                let mut out = Vec::new();
                c.forward(&x, n, h, w, &mut out);
                out
            }
            ProjIn::Linear(l) => {
                // Linear in spatial form: rearrange [N,C,HW] → [N,HW,C], linear, back.
                let nhwc = nchw_to_nhwc(&x, n, c, hw);
                let mut proj = vec![0.0f32; n * hw * c];
                l.forward_batch(&nhwc, &mut proj);
                nhwc_to_nchw(&proj, n, c, hw)
            }
        };

        // Reshape [N, C, H*W] → [N, H*W, C] (sequence-first for attention)
        let mut seq = nchw_to_nhwc(&x_proj, n, c, hw);

        let ref_active = ref_attn.is_some_and(|cfg| cfg.is_active(n));

        // Apply each transformer block in sequence (with opt-in ToMeSD or ToCa on CPU
        // when cross-frame reference attention is not active).
        if ref_active {
            for block in &self.blocks {
                block.forward_with_grid_and_ref(
                    &mut seq,
                    n,
                    hw,
                    Some((h, w)),
                    text_emb,
                    text_seq,
                    ref_attn,
                );
            }
        } else if let Some(ref cfg) = self.tome_cfg {
            if let Some(plan) = crate::token_opt::TomeSdPlan::build(&seq, n, h, w, c, cfg) {
                let mut merged = plan.merge(&seq, c);
                let merged_len = plan.merged_len();
                for block in &self.blocks {
                    block.forward(&mut merged, n, merged_len, text_emb, text_seq);
                }
                seq = plan.unmerge(&merged, c);
            } else {
                for block in &self.blocks {
                    block.forward_with_grid(&mut seq, n, hw, Some((h, w)), text_emb, text_seq);
                }
            }
        } else if let Some(ref cfg) = self.toca_cfg {
            let active_opt = {
                let mut cache = self.toca_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.select_active_tokens(&seq, n, hw, c, cfg)
            };
            if let Some(active) = active_opt {
                let k = active.first().map_or(0, Vec::len);
                let mut packed =
                    crate::token_opt::TokenDeltaCache::gather_tokens(&seq, &active, hw, c);
                for block in &self.blocks {
                    block.forward(&mut packed, n, k, text_emb, text_seq);
                }
                let mut cache = self.toca_cache.lock().unwrap_or_else(|e| e.into_inner());
                seq = cache.scatter_and_update(&seq, &active, &packed, n, hw, c);
            } else {
                let seq_in = seq.clone();
                for block in &self.blocks {
                    block.forward_with_grid(&mut seq, n, hw, Some((h, w)), text_emb, text_seq);
                }
                let mut cache = self.toca_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.update_full(&seq_in, &seq);
            }
        } else {
            for block in &self.blocks {
                block.forward_with_grid(&mut seq, n, hw, Some((h, w)), text_emb, text_seq);
            }
        }

        // Reshape back [N, H*W, C] → [N, C, H, W]
        x_proj = nhwc_to_nchw(&seq, n, c, hw);

        // proj_out + residual.
        let mut out_proj = match &self.proj_out {
            ProjOut::Conv(c) => {
                let mut out = Vec::new();
                c.forward(&x_proj, n, h, w, &mut out);
                out
            }
            ProjOut::Linear(l) => {
                let nhwc = nchw_to_nhwc(&x_proj, n, c, hw);
                let mut proj = vec![0.0f32; n * hw * c];
                l.forward_batch(&nhwc, &mut proj);
                nhwc_to_nchw(&proj, n, c, hw)
            }
        };

        for (a, b) in out_proj.iter_mut().zip(input.iter()) {
            *a += b;
        }
        out_proj
    }

    /// CPU bridge fallback: download → CPU forward → upload. Selected
    /// when `KLEARU_DISABLE_GPU_TRANSFORMER=1` is set.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn forward_gpu_via_cpu_bridge(
        &self,
        input: &crate::metal_backend::GpuTensor,
        n: usize, h: usize, w: usize,
        text_emb: &[f32],
        text_seq: usize,
        ref_attn: Option<VideoRefAttnConfig>,
    ) -> crate::metal_backend::GpuTensor {
        use crate::metal_backend::GpuTensor;
        let cpu_in = input.download_to_f32();
        let cpu_out = self.forward_with_ref(&cpu_in, n, h, w, text_emb, text_seq, ref_attn);
        GpuTensor::upload_f32_as_f16(input.shape.clone(), &cpu_out)
    }

    /// Full GPU-resident forward. All ops chain on GPU buffers — no CPU
    /// round-trips.
    ///
    /// Sequence (mirrors `forward`):
    ///   1. norm (outer GroupNorm) on input
    ///   2. proj_in (Conv 1×1 OR Linear)
    ///   3. NCHW → NHWC reshape
    ///   4. N BasicTransformerBlock::forward_gpu
    ///   5. NHWC → NCHW reshape
    ///   6. proj_out
    ///   7. residual + input
    ///
    /// `KLEARU_DISABLE_GPU_TRANSFORMER=1` falls back to the CPU bridge
    /// (download → CPU forward → upload).
    #[cfg(feature = "metal")]
    pub fn forward_gpu(
        &self,
        input: &crate::metal_backend::GpuTensor,
        n: usize, h: usize, w: usize,
        text_emb: &[f32],
        text_seq: usize,
    ) -> crate::metal_backend::GpuTensor {
        self.forward_gpu_with_ref(input, n, h, w, text_emb, text_seq, None)
    }

    /// Full GPU-resident forward with optional cross-frame Reference-Only self-attention.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_with_ref(
        &self,
        input: &crate::metal_backend::GpuTensor,
        n: usize, h: usize, w: usize,
        text_emb: &[f32],
        text_seq: usize,
        ref_attn: Option<VideoRefAttnConfig>,
    ) -> crate::metal_backend::GpuTensor {
        if disable_gpu_transformer() {
            return self.forward_gpu_via_cpu_bridge(input, n, h, w, text_emb, text_seq, ref_attn);
        }
        use crate::metal_backend::GpuTensor;
        let text_emb_key = crate::layers::attention::cross_kv_cache_key(text_emb, n, text_seq);
        let text_emb_gpu = GpuTensor::upload_f32_as_f16_cached(
            vec![n, text_seq, text_emb.len() / (n.max(1) * text_seq.max(1))],
            text_emb,
        );
        self.forward_gpu_with_text_and_ref(
            input, n, h, w, &text_emb_gpu, text_seq, text_emb_key, ref_attn,
        )
    }

    /// Full GPU-resident forward taking a pre-uploaded `text_emb_gpu` and its
    /// content hash `text_emb_key`. Eliminates per-block `text_emb` uploads
    /// and enables self-invalidating cross-attention KV caching across steps.
    #[cfg(feature = "metal")]
    pub fn forward_gpu_with_text(
        &self,
        input: &crate::metal_backend::GpuTensor,
        n: usize, h: usize, w: usize,
        text_emb_gpu: &crate::metal_backend::GpuTensor,
        text_seq: usize,
        text_emb_key: u64,
    ) -> crate::metal_backend::GpuTensor {
        self.forward_gpu_with_text_and_ref(
            input, n, h, w, text_emb_gpu, text_seq, text_emb_key, None,
        )
    }

    /// Full GPU-resident forward taking pre-uploaded `text_emb_gpu`, its content
    /// hash `text_emb_key`, and optional cross-frame Reference-Only self-attention.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_with_text_and_ref(
        &self,
        input: &crate::metal_backend::GpuTensor,
        n: usize, h: usize, w: usize,
        text_emb_gpu: &crate::metal_backend::GpuTensor,
        text_seq: usize,
        text_emb_key: u64,
        ref_attn: Option<VideoRefAttnConfig>,
    ) -> crate::metal_backend::GpuTensor {
        use crate::metal_backend::*;
        let c = self.channels;
        let hw = h * w;

        let disable_fused = disable_fused_norms();
        let no_g = weight_f16_buffer(&self.norm.gamma);
        let no_b = weight_f16_buffer(&self.norm.beta);

        // norm + proj_in: Conv 1×1 (SD 1.5) → NCHW→NHWC, OR Linear (SDXL) →
        // fused out-of-place GroupNorm + NCHW→NHWC directly into sequence layout.
        let mut seq = match &self.proj_in {
            ProjIn::Conv(conv) => {
                let mut x = input.clone_data();
                groupnorm_f16_gpu(&mut x, &no_g, &no_b,
                                  n, c, h, w,
                                  self.norm.num_groups, self.norm.eps);
                let (x_proj, _, _) = conv.forward_gpu(&x, n, h, w);
                drop(x);
                nchw_to_nhwc_f16_gpu(&x_proj, n, c, hw)
            }
            ProjIn::Linear(lin) => {
                let nhwc = if disable_fused {
                    let mut x = input.clone_data();
                    groupnorm_f16_gpu(&mut x, &no_g, &no_b,
                                      n, c, h, w,
                                      self.norm.num_groups, self.norm.eps);
                    nchw_to_nhwc_f16_gpu(&x, n, c, hw)
                } else {
                    groupnorm_nchw_to_nhwc_f16_gpu_out(
                        input, &no_g, &no_b, n, c, h, w,
                        self.norm.num_groups, self.norm.eps,
                    )
                };
                lin.forward_gpu(&nhwc).reshape(vec![n, hw, c])
            }
        };

        for block in &self.blocks {
            block.forward_gpu_inplace_with_grid_and_ref(
                &mut seq,
                n,
                hw,
                Some((h, w)),
                text_emb_gpu,
                text_seq,
                Some(text_emb_key),
                ref_attn,
            );
        }

        // proj_out + residual: Linear fuses NHWC→NCHW + residual add in one kernel.
        match &self.proj_out {
            ProjOut::Conv(conv) => {
                let x_proj = nhwc_to_nchw_f16_gpu(&seq, n, c, hw).reshape(vec![n, c, h, w]);
                drop(seq);
                let (mut out, _, _) = conv.forward_gpu(&x_proj, n, h, w);
                eadd_f16_gpu(&mut out, input);
                out
            }
            ProjOut::Linear(lin) => {
                let proj = lin.forward_gpu(&seq).reshape(vec![n, hw, c]);
                drop(seq);
                if disable_fused {
                    let mut out = nhwc_to_nchw_f16_gpu(&proj, n, c, hw).reshape(vec![n, c, h, w]);
                    eadd_f16_gpu(&mut out, input);
                    out
                } else {
                    nhwc_to_nchw_add_f16_gpu(&proj, input, n, c, h, w)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_det(v: &mut [f32], seed: usize, scale: f32) {
        for (i, x) in v.iter_mut().enumerate() {
            *x = (((i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17))) % 29) as f32 / 29.0
                - 0.5)
                * scale;
        }
    }

    fn build_test_t2d(channels: usize, num_heads: usize, cross_dim: usize) -> Transformer2DModel {
        let head_dim = channels / num_heads;
        let mut t = Transformer2DModel::new(channels, num_heads, head_dim, cross_dim, 1, true, 4);
        match &mut t.proj_in {
            ProjIn::Linear(l) => {
                for i in 0..channels {
                    l.weight[i * channels + i] = 0.05;
                }
            }
            ProjIn::Conv(c) => fill_det(&mut c.weight, 1, 0.04),
        }
        // Broad Q/K attention + strong identity V/Out so Frame f attends smoothly
        // across [K_f, K_0] and copies Frame 0's subject features into Frames 1..F-1,
        // while keeping total output magnitude ~0.06 so bf16 parity stays strictly < 1e-3.
        let blk = &mut t.blocks[0];
        for i in 0..channels {
            blk.self_attn.to_q.weight[i * channels + i] = 0.06;
            blk.self_attn.to_k.weight[i * channels + i] = 0.06;
            blk.self_attn.to_v.weight[i * channels + i] = 0.35;
            blk.self_attn.to_out.weight[i * channels + i] = 0.35;
        }
        fill_det(&mut blk.cross_attn.to_q.weight, 11, 0.015);
        fill_det(&mut blk.cross_attn.to_k.weight, 13, 0.015);
        fill_det(&mut blk.cross_attn.to_v.weight, 15, 0.015);
        fill_det(&mut blk.cross_attn.to_out.weight, 17, 0.015);
        fill_det(&mut blk.ff.proj_in.weight, 19, 0.01);
        fill_det(&mut blk.ff.proj_out.weight, 23, 0.01);
        match &mut t.proj_out {
            ProjOut::Linear(l) => {
                for i in 0..channels {
                    l.weight[i * channels + i] = 0.30;
                }
            }
            ProjOut::Conv(c) => fill_det(&mut c.weight, 29, 0.04),
        }
        t
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_transformer_2d_video_ref_attn_cpu_invariants() {
        let channels = 16usize;
        let num_heads = 2usize;
        let cross_dim = 16usize;
        let h = 4usize;
        let w = 4usize;
        let num_frames = 4usize;
        let cfg_batch = 2usize;
        let n = cfg_batch * num_frames;
        let frame_len = channels * h * w;
        let text_seq = 4usize;

        let t2d = build_test_t2d(channels, num_heads, cross_dim);

        // Distinct anchor frame 0 per batch item and orthogonal drifted frames 1..F-1.
        // Patterns are zero-mean within every GroupNorm group (4 channels) AND across all
        // channels (LayerNorm) so both normalizers preserve 100% of the subject signature.
        let mut input = vec![0.0f32; n * frame_len];
        for b in 0..cfg_batch {
            for f in 0..num_frames {
                let idx = b * num_frames + f;
                let off = idx * frame_len;
                let base_sign = if b == 0 { 1.0f32 } else { -1.0f32 };
                for ci in 0..channels {
                    let subj_bias = if f == 0 {
                        // Intra-group pattern [+1, +1, -1, -1]
                        base_sign * if (ci % 4) < 2 { 0.02 } else { -0.02 }
                    } else {
                        // Orthogonal intra-group pattern [+1, -1, +1, -1]
                        base_sign * if (ci % 2) == 0 { 0.02 } else { -0.02 }
                    };
                    for p in 0..(h * w) {
                        let i = ci * h * w + p;
                        let tex = if f == 0 {
                            base_sign * (((i * 7 + 3) % 13) as f32 / 13.0 - 0.5) * 0.01
                        } else {
                            base_sign
                                * (((i * (11 + f * 3) + f * 5) % 17) as f32 / 17.0 - 0.5)
                                * 0.01
                        };
                        input[off + i] = subj_bias + tex;
                    }
                }
            }
        }
        let mut text = vec![0.0f32; n * text_seq * cross_dim];
        fill_det(&mut text, 99, 0.05);

        // 1. ref_strength == 0.0 is bit-exact identical to standard forward (max_diff == 0.0).
        let out_std = t2d.forward(&input, n, h, w, &text, text_seq);
        let out_zero = t2d.forward_with_ref(
            &input,
            n,
            h,
            w,
            &text,
            text_seq,
            Some(VideoRefAttnConfig::new(num_frames, 0.0)),
        );
        assert_eq!(max_abs_diff(&out_std, &out_zero), 0.0);

        // 2. Frame 0 under ref_strength == 1.0 (both 2-frame and 3-frame KV) matches standard Frame 0.
        for anchor_prev in [false, true] {
            let cfg_full = VideoRefAttnConfig {
                num_frames,
                ref_strength: 1.0,
                anchor_prev_frame: anchor_prev,
            };
            let out_ref = t2d.forward_with_ref(&input, n, h, w, &text, text_seq, Some(cfg_full));
            for b in 0..cfg_batch {
                let f0 = (b * num_frames) * frame_len;
                let diff_f0 = max_abs_diff(&out_std[f0..f0 + frame_len], &out_ref[f0..f0 + frame_len]);
                assert!(
                    diff_f0 < 1e-5,
                    "CPU Frame 0 (batch {b}, anchor_prev={anchor_prev}) drifted: {diff_f0}"
                );
            }

            // 3. Frames 1..F-1 pull strictly closer to Frame 0 under ref_strength = 1.0.
            let mut mean_sim_std = 0.0f32;
            let mut mean_sim_ref = 0.0f32;
            let mut count = 0usize;
            for b in 0..cfg_batch {
                let f0 = (b * num_frames) * frame_len;
                for f in 1..num_frames {
                    let ff = (b * num_frames + f) * frame_len;
                    mean_sim_std +=
                        cosine_sim(&out_std[f0..f0 + frame_len], &out_std[ff..ff + frame_len]);
                    mean_sim_ref +=
                        cosine_sim(&out_ref[f0..f0 + frame_len], &out_ref[ff..ff + frame_len]);
                    count += 1;
                }
            }
            mean_sim_std /= count as f32;
            mean_sim_ref /= count as f32;
            assert!(
                mean_sim_ref > mean_sim_std + 0.15,
                "CPU cross-frame cosine similarity did not increase strongly (anchor_prev={anchor_prev}): std={mean_sim_std:.4}, ref={mean_sim_ref:.4}"
            );
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_transformer_2d_video_ref_attn_gpu_parity_and_identity_lock() {
        use crate::metal_backend::GpuTensor;

        // Test BOTH non-tiled SDPA (head_dim=8) AND tiled Apple7 FlashAttention (head_dim=32).
        for &(channels, num_heads) in &[(16usize, 2usize), (64usize, 2usize)] {
            let cross_dim = 16usize;
            let h = 4usize;
            let w = 4usize;
            let num_frames = 4usize;
            let cfg_batch = 2usize;
            let n = cfg_batch * num_frames;
            let frame_len = channels * h * w;
            let text_seq = 4usize;

            let t2d = build_test_t2d(channels, num_heads, cross_dim);
            let mut input = vec![0.0f32; n * frame_len];
            for b in 0..cfg_batch {
                for f in 0..num_frames {
                    let idx = b * num_frames + f;
                    let off = idx * frame_len;
                    let base_sign = if b == 0 { 1.0f32 } else { -1.0f32 };
                    for ci in 0..channels {
                        let subj_bias = if f == 0 {
                            // Intra-group pattern [+1, +1, -1, -1] (zero-mean per GroupNorm group)
                            base_sign * if (ci % 4) < 2 { 0.02 } else { -0.02 }
                        } else {
                            // Orthogonal intra-group pattern [+1, -1, +1, -1]
                            base_sign * if (ci % 2) == 0 { 0.02 } else { -0.02 }
                        };
                        for p in 0..(h * w) {
                            let i = ci * h * w + p;
                            let tex = if f == 0 {
                                base_sign * (((i * 7 + 3) % 13) as f32 / 13.0 - 0.5) * 0.01
                            } else {
                                base_sign
                                    * (((i * (11 + f * 3) + f * 5) % 17) as f32 / 17.0 - 0.5)
                                    * 0.01
                            };
                            input[off + i] = subj_bias + tex;
                        }
                    }
                }
            }
            let mut text = vec![0.0f32; n * text_seq * cross_dim];
            fill_det(&mut text, 99, 0.05);

            let x_gpu = GpuTensor::upload_f32_as_f16(vec![n, channels, h, w], &input);

            // 1. ref_strength == 0.0 is bit-exact identical to forward_gpu.
            crate::metal_backend::begin_batch();
            let gpu_std = t2d.forward_gpu(&x_gpu, n, h, w, &text, text_seq).download_to_f32();
            crate::metal_backend::begin_batch();
            let gpu_zero = t2d
                .forward_gpu_with_ref(
                    &x_gpu,
                    n,
                    h,
                    w,
                    &text,
                    text_seq,
                    Some(VideoRefAttnConfig::new(num_frames, 0.0)),
                )
                .download_to_f32();
            assert_eq!(max_abs_diff(&gpu_std, &gpu_zero), 0.0);

            // 2. Frame 0 invariance under ref_strength == 1.0 (< 1e-3 on Metal) + CPU/GPU parity (< 1e-3).
            for &(strength, anchor_prev) in &[(1.0f32, false), (1.0f32, true), (0.7f32, true)] {
                let cfg = VideoRefAttnConfig {
                    num_frames,
                    ref_strength: strength,
                    anchor_prev_frame: anchor_prev,
                };
                let cpu_ref = t2d.forward_with_ref(&input, n, h, w, &text, text_seq, Some(cfg));
                crate::metal_backend::begin_batch();
                let gpu_ref = t2d
                    .forward_gpu_with_ref(&x_gpu, n, h, w, &text, text_seq, Some(cfg))
                    .download_to_f32();

                let parity = max_abs_diff(&cpu_ref, &gpu_ref);
                assert!(
                    parity < 1e-3,
                    "CPU vs Metal GPU parity exceeded 1e-3 (c={channels}, s={strength}, prev={anchor_prev}): max_diff={parity}"
                );

                for b in 0..cfg_batch {
                    let f0 = (b * num_frames) * frame_len;
                    let diff_f0 =
                        max_abs_diff(&gpu_std[f0..f0 + frame_len], &gpu_ref[f0..f0 + frame_len]);
                    assert!(
                        diff_f0 < 1e-3,
                        "Metal Frame 0 drifted (c={channels}, b={b}, s={strength}, prev={anchor_prev}): {diff_f0}"
                    );
                }

                // 3. Cross-frame cosine similarity increases on Metal GPU for frames 1..F-1.
                let mut mean_sim_std = 0.0f32;
                let mut mean_sim_ref = 0.0f32;
                let mut count = 0usize;
                for b in 0..cfg_batch {
                    let f0 = (b * num_frames) * frame_len;
                    for f in 1..num_frames {
                        let ff = (b * num_frames + f) * frame_len;
                        mean_sim_std +=
                            cosine_sim(&gpu_std[f0..f0 + frame_len], &gpu_std[ff..ff + frame_len]);
                        mean_sim_ref +=
                            cosine_sim(&gpu_ref[f0..f0 + frame_len], &gpu_ref[ff..ff + frame_len]);
                        count += 1;
                    }
                }
                mean_sim_std /= count as f32;
                mean_sim_ref /= count as f32;
                assert!(
                    mean_sim_ref > mean_sim_std + 0.10,
                    "Metal GPU cross-frame cosine similarity did not increase strongly (c={channels}, s={strength}, prev={anchor_prev}): std={mean_sim_std:.4}, ref={mean_sim_ref:.4}"
                );
            }
        }
    }
}
