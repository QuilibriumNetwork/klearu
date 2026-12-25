//! Metal GPU path for the Wan DiT.
//!
//! Mirrors [`super::model`], which is the correctness oracle — and, unusually,
//! an oracle that is itself validated: `wan_reference_matches_diffusers` pins
//! the CPU path against diffusers to ~5e-7, so agreeing with it here is a real
//! guarantee rather than two implementations agreeing on the same mistake.
//!
//! Weights upload once as persistent bf16 buffers (see
//! `feedback_metal_bf16_constraints`: `GpuDtype::F16` denotes bf16 storage).
//! Attention runs through `flash_attention_best_f16_gpu`, which at Wan's
//! head_dim of 128 selects the head-dim-split tiled kernel.
//!
//! Gated by `feature = "metal"` at the module declaration in `wan/mod.rs`.

use metal::Buffer;

use crate::layers::Linear;
use crate::weight::loader::ComponentTensors;
use crate::metal_backend::{
    begin_batch, bias_add_f16_gpu, bias_gelu_f16_gpu, eadd_f16_gpu, final_modulate_f16_gpu,
    flash_attention_best_f16_gpu, flush, gate_rows_add_f16_gpu, gelu_f16_gpu, layer_norm_f16_gpu,
    layer_norm_f16_gpu_out, layer_norm_modulate_f16_gpu_out, permute_hl_to_lh_f16_gpu,
    permute_lh_to_hl_f16_gpu, rms_norm_f16_gpu, rope_pairs_f16_gpu, scoped_f32_sgemm,
    scoped_sgemm_half_io, sgemm_f16_a_btrans_buf, sgemm_f16_buf, sgemm_quant_epilogue_gpu,
    split_3_f16_gpu, transpose_outer_f16_gpu, upload_bf16_bytes, upload_f32_as_f16_buffer,
    GpuDtype, GpuQuantWeight, GpuTensor, ModLayout,
};
use crate::temporal_cache::{extrapolate_f32, TaylorOrder};
use crate::weight::quant::WeightQuant;

use super::config::WanDitConfig;
use super::model::{
    patchify, token_grid, unpatchify, Conditioning, WanAttention, WanBlock, WanDit,
};
use super::rope::RopeTables;
use crate::Result;

/// Linear layer with its weight resident on the GPU as dense half/bf16 or quantized
/// (`Q8_0` / `Q4_0` / `SvdQ4_0` via `KLEARU_WEIGHT_QUANT`).
pub struct GpuLinear {
    pub weight: Option<Buffer>,
    pub quant_weight: Option<GpuQuantWeight>,
    pub bias: Option<Buffer>,
    pub in_f: usize,
    pub out_f: usize,
    /// Call-site name, used only by the `KLEARU_WAN_MAG` magnitude probe.
    pub tag: &'static str,
}

impl GpuLinear {
    fn from_cpu(l: &Linear, tag: &'static str) -> Self {
        let q = WeightQuant::from_env();
        let use_quant = !dit_uses_half()
            && tag != "patch"
            && tag != "proj_out"
            && q.applies_to(l.out_features, l.in_features);
        if use_quant {
            Self {
                weight: None,
                quant_weight: Some(GpuQuantWeight::from_f32(
                    &l.weight,
                    l.out_features,
                    l.in_features,
                    q,
                )),
                bias: l.bias.as_ref().map(|b| upload_dit_weight(b)),
                in_f: l.in_features,
                out_f: l.out_features,
                tag,
            }
        } else {
            Self {
                weight: Some(transpose_weight(&l.weight, l.out_features, l.in_features)),
                quant_weight: None,
                bias: l.bias.as_ref().map(|b| upload_dit_weight(b)),
                in_f: l.in_features,
                out_f: l.out_features,
                tag,
            }
        }
    }

    /// Load straight from the checkpoint into GPU half/bf16 or quantized (`KLEARU_WEIGHT_QUANT`),
    /// with no f32 intermediate for dense/Q8/Q4 paths.
    fn load(
        comp: &ComponentTensors, p: &str, in_f: usize, out_f: usize, tag: &'static str,
    ) -> Result<Self> {
        let w = comp.get_bf16(&format!("{p}.weight"))?;
        let q = WeightQuant::from_env();
        let use_quant =
            !dit_uses_half() && tag != "patch" && tag != "proj_out" && q.applies_to(out_f, in_f);
        let (weight, quant_weight) = if use_quant {
            (None, Some(GpuQuantWeight::from_bf16_bytes(&w, out_f, in_f, q)))
        } else {
            (Some(transpose_weight_bf16(&w, out_f, in_f)), None)
        };
        drop(w);
        let bias = {
            let b = comp.get_bf16(&format!("{p}.bias"))?;
            Some(upload_dit_bf16_bytes(&b))
        };
        Ok(Self { weight, quant_weight, bias, in_f, out_f, tag })
    }

    /// Fuse three CPU `Linear` layers sharing the same input width into a single
    /// `[out0 + out1 + out2, in_f]` projection (quantized or transposed dense).
    fn from_cpu_fused3(l0: &Linear, l1: &Linear, l2: &Linear, tag: &'static str) -> Self {
        assert_eq!(l0.in_features, l1.in_features);
        assert_eq!(l0.in_features, l2.in_features);
        let in_f = l0.in_features;
        let out_f = l0.out_features + l1.out_features + l2.out_features;
        let mut w = Vec::with_capacity(out_f * in_f);
        w.extend_from_slice(&l0.weight);
        w.extend_from_slice(&l1.weight);
        w.extend_from_slice(&l2.weight);
        let q = WeightQuant::from_env();
        let use_quant = !dit_uses_half() && q.applies_to(out_f, in_f);
        let (weight, quant_weight) = if use_quant {
            (None, Some(GpuQuantWeight::from_f32(&w, out_f, in_f, q)))
        } else {
            (Some(transpose_weight(&w, out_f, in_f)), None)
        };
        let bias = match (&l0.bias, &l1.bias, &l2.bias) {
            (None, None, None) => None,
            _ => {
                let mut b = Vec::with_capacity(out_f);
                for l in [l0, l1, l2] {
                    if let Some(lb) = &l.bias {
                        b.extend_from_slice(lb);
                    } else {
                        b.resize(b.len() + l.out_features, 0.0);
                    }
                }
                Some(upload_dit_weight(&b))
            }
        };
        Self { weight, quant_weight, bias, in_f, out_f, tag }
    }

    /// Load and fuse three checkpoint linear layers directly into a single
    /// GPU projection along the `out_f` axis.
    #[allow(clippy::too_many_arguments)]
    fn load_fused3(
        comp: &ComponentTensors,
        p0: &str,
        p1: &str,
        p2: &str,
        in_f: usize,
        out0: usize,
        out1: usize,
        out2: usize,
        tag: &'static str,
    ) -> Result<Self> {
        let out_f = out0 + out1 + out2;
        let mut w = Vec::with_capacity(out_f * in_f * 2);
        w.extend_from_slice(&comp.get_bf16(&format!("{p0}.weight"))?);
        w.extend_from_slice(&comp.get_bf16(&format!("{p1}.weight"))?);
        w.extend_from_slice(&comp.get_bf16(&format!("{p2}.weight"))?);
        let q = WeightQuant::from_env();
        let use_quant = !dit_uses_half() && q.applies_to(out_f, in_f);
        let (weight, quant_weight) = if use_quant {
            (None, Some(GpuQuantWeight::from_bf16_bytes(&w, out_f, in_f, q)))
        } else {
            (Some(transpose_weight_bf16(&w, out_f, in_f)), None)
        };
        drop(w);
        let mut b = Vec::with_capacity(out_f * 2);
        b.extend_from_slice(&comp.get_bf16(&format!("{p0}.bias"))?);
        b.extend_from_slice(&comp.get_bf16(&format!("{p1}.bias"))?);
        b.extend_from_slice(&comp.get_bf16(&format!("{p2}.bias"))?);
        let bias = Some(upload_dit_bf16_bytes(&b));
        Ok(Self { weight, quant_weight, bias, in_f, out_f, tag })
    }

    fn forward(&self, x: &GpuTensor, m: usize) -> GpuTensor {
        if let Some(ref qw) = self.quant_weight {
            let mut out = new_dit_tensor(vec![m, self.out_f]);
            sgemm_quant_epilogue_gpu(
                &mut out,
                x,
                qw,
                self.bias.as_ref(),
                false,
                m,
                self.out_f,
                self.in_f,
            );
            prof::mag(self.tag, x, &out);
            return out;
        }
        let mut out = self.forward_no_bias(x, m);
        if let Some(b) = &self.bias {
            bias_add_f16_gpu(&mut out, b, 1, self.out_f);
        }
        prof::mag(self.tag, x, &out);
        out
    }

    fn forward_no_bias(&self, x: &GpuTensor, m: usize) -> GpuTensor {
        let mut out = new_dit_tensor(vec![m, self.out_f]);
        if let Some(ref qw) = self.quant_weight {
            sgemm_quant_epilogue_gpu(&mut out, x, qw, None, false, m, self.out_f, self.in_f);
            return out;
        }
        let w = self.weight.as_ref().expect("dense weight missing");
        if dit_transpose_weights() {
            sgemm_f16_buf(&out.buffer, &x.buffer, w, m, self.out_f, self.in_f);
        } else {
            sgemm_f16_a_btrans_buf(&out.buffer, &x.buffer, w, m, self.out_f, self.in_f);
        }
        out
    }

    fn forward_gelu(&self, x: &GpuTensor, m: usize) -> GpuTensor {
        let mut out = self.forward_no_bias(x, m);
        if let Some(b) = &self.bias {
            bias_gelu_f16_gpu(&mut out, b, self.out_f);
        } else {
            gelu_f16_gpu(&mut out);
        }
        prof::mag(self.tag, x, &out);
        out
    }
}

/// Upload a `[out, in]` weight transposed to `[in, out]`, on the GPU.
///
/// The transpose runs once per weight at load and lets every `Linear` use the
/// untransposed matmul, which MPS handles far better (see `GpuLinear::forward`).
fn transpose_weight(w: &[f32], out_f: usize, in_f: usize) -> Buffer {
    debug_assert_eq!(w.len(), out_f * in_f);
    let src = upload_dit(vec![out_f, in_f], w);
    if !dit_transpose_weights() {
        return src.into_buffer();
    }
    transpose_outer_f16_gpu(&src, out_f, in_f, 1).into_buffer()
}

/// Same, from the checkpoint's raw bf16 bytes.
fn transpose_weight_bf16(bytes: &[u8], out_f: usize, in_f: usize) -> Buffer {
    debug_assert_eq!(bytes.len(), out_f * in_f * 2);
    let buf = upload_dit_bf16_bytes(bytes);
    if !dit_transpose_weights() {
        return buf;
    }
    let src = GpuTensor::from_buffer(
        buf,
        vec![out_f, in_f],
        if dit_uses_half() { GpuDtype::Half } else { GpuDtype::F16 },
    );
    transpose_outer_f16_gpu(&src, out_f, in_f, 1).into_buffer()
}

/// Storage type for DiT activations.
///
/// IEEE f16 by default (10 mantissa bits vs bfloat's 8, same 2 bytes).
/// Measured against the CPU DiT on real weights, the bfloat path scored
/// cos_sim 0.99943 with a 5% peak relative error — and unlike the VAE, that
/// error lands 100 times per generation with each step feeding the next.
/// `KLEARU_WAN_BF16=1` reverts for A/B.
/// `KLEARU_WAN_NO_TRANSPOSE=1` keeps `Linear` weights in PyTorch's `[out, in]`
/// layout and uses the B-transposed matmul, i.e. the pre-optimisation path.
/// Diagnostic only: it exists to A/B the transpose at generation scale, which
/// is the only place the two can disagree.
pub fn dit_transpose_weights() -> bool {
    thread_local! {
        static T: bool = std::env::var_os("KLEARU_WAN_NO_TRANSPOSE").is_none();
    }
    T.with(|v| *v)
}

thread_local! {
    static DIT_HALF_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

struct DitHalfGuard(Option<bool>);

impl Drop for DitHalfGuard {
    fn drop(&mut self) {
        DIT_HALF_OVERRIDE.with(|c| c.set(self.0));
    }
}

fn scoped_dit_half(use_half: bool) -> DitHalfGuard {
    let prev = DIT_HALF_OVERRIDE.with(|c| c.replace(Some(use_half)));
    DitHalfGuard(prev)
}

pub fn dit_uses_half() -> bool {
    if let Some(v) = DIT_HALF_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    // Dynamic env check so switching `KLEARU_WEIGHT_QUANT` (e.g., SvdQ4_0 / Q8_0 / BF16) at
    // runtime takes effect on reload instead of freezing to startup env on a worker thread.
    std::env::var_os("KLEARU_WAN_BF16").is_none()
        && matches!(WeightQuant::from_env(), WeightQuant::Bf16)
}

fn new_dit_tensor(shape: Vec<usize>) -> GpuTensor {
    if dit_uses_half() { GpuTensor::new_half(shape) } else { GpuTensor::new_f16(shape) }
}

fn upload_dit(shape: Vec<usize>, v: &[f32]) -> GpuTensor {
    if dit_uses_half() {
        GpuTensor::upload_f32_as_half(shape, v)
    } else {
        GpuTensor::upload_f32_as_f16(shape, v)
    }
}

/// Checkpoint weights arrive as raw bf16 bytes; convert when the DiT is
/// running half storage. Skipping this leaves bfloat weights being read as
/// half, which is silent garbage (cos_sim 0.379 when I first missed it).
fn upload_dit_bf16_bytes(b: &[u8]) -> Buffer {
    if dit_uses_half() {
        crate::metal_backend::upload_bf16_bytes_as_half(b)
    } else {
        upload_bf16_bytes(b)
    }
}

fn upload_dit_weight(v: &[f32]) -> Buffer {
    if dit_uses_half() {
        crate::metal_backend::upload_f32_as_half_buffer(v)
    } else {
        upload_f32_as_f16_buffer(v)
    }
}

/// Cos/sin tables for one denoising call, flattened to `[seq, head_dim]`.
pub struct GpuRope {
    pub cos: Buffer,
    pub sin: Buffer,
}

impl GpuRope {
    /// Build from the token grid. `rope_pairs_f16` reads cos and sin at the
    /// same even index, which is equivalent to the reference's
    /// `cos[..0::2]` / `sin[..1::2]` because the tables repeat each value
    /// across the pair it rotates.
    pub fn build(tables: &RopeTables, grid: &[(usize, usize, usize)]) -> Self {
        let d = tables.head_dim;
        let mut cos = Vec::with_capacity(grid.len() * d);
        let mut sin = Vec::with_capacity(grid.len() * d);
        for &(f, y, x) in grid {
            let (c, s) = tables.token(f, y, x);
            cos.extend_from_slice(&c);
            sin.extend_from_slice(&s);
        }
        Self {
            cos: upload_dit_weight(&cos),
            sin: upload_dit_weight(&sin),
        }
    }
}

/// Q/K/V projection storage for [`GpuWanAttention`].
///
/// Self-attention (`attn1`) fuses `to_q`, `to_k`, and `to_v` into a single
/// `[d, 3*d]` linear projection (1 matmul + 1 `split_3_f16_gpu` instead of 3
/// matmuls), dropping the separate Q/K/V buffers so VRAM is not doubled.
/// Cross-attention (`attn2`) keeps separate projections because Q comes from
/// video tokens while K/V come from text tokens and are precomputed once per
/// prompt in [`GpuWanContext`].
pub enum GpuQkvProj {
    Fused {
        qkv: GpuLinear,
    },
    Separate {
        to_q: GpuLinear,
        to_k: GpuLinear,
        to_v: GpuLinear,
    },
}

/// Self- or cross-attention on the GPU.
pub struct GpuWanAttention {
    pub proj: GpuQkvProj,
    pub to_out: GpuLinear,
    pub norm_q: Buffer,
    pub norm_k: Buffer,
    pub heads: usize,
    pub head_dim: usize,
    pub eps: f32,
}

impl GpuWanAttention {
    fn from_cpu(a: &WanAttention, eps: f32) -> Self {
        Self {
            proj: GpuQkvProj::Separate {
                to_q: GpuLinear::from_cpu(&a.to_q, "to_q"),
                to_k: GpuLinear::from_cpu(&a.to_k, "to_k"),
                to_v: GpuLinear::from_cpu(&a.to_v, "to_v"),
            },
            to_out: GpuLinear::from_cpu(&a.to_out, "to_out"),
            norm_q: upload_dit_weight(&a.norm_q.weight),
            norm_k: upload_dit_weight(&a.norm_k.weight),
            heads: a.heads,
            head_dim: a.head_dim,
            eps,
        }
    }

    fn from_cpu_fused(a: &WanAttention, eps: f32) -> Self {
        Self {
            proj: GpuQkvProj::Fused {
                qkv: GpuLinear::from_cpu_fused3(&a.to_q, &a.to_k, &a.to_v, "to_qkv"),
            },
            to_out: GpuLinear::from_cpu(&a.to_out, "to_out"),
            norm_q: upload_dit_weight(&a.norm_q.weight),
            norm_k: upload_dit_weight(&a.norm_k.weight),
            heads: a.heads,
            head_dim: a.head_dim,
            eps,
        }
    }

    fn load(comp: &ComponentTensors, p: &str, cfg: &WanDitConfig) -> Result<Self> {
        let d = cfg.inner_dim();
        let norm = |n: &str| -> Result<Buffer> {
            let v = comp.get_bf16(&format!("{p}.{n}.weight"))?;
            Ok(upload_dit_bf16_bytes(&v))
        };
        Ok(Self {
            proj: GpuQkvProj::Separate {
                to_q: GpuLinear::load(comp, &format!("{p}.to_q"), d, d, "to_q")?,
                to_k: GpuLinear::load(comp, &format!("{p}.to_k"), d, d, "to_k")?,
                to_v: GpuLinear::load(comp, &format!("{p}.to_v"), d, d, "to_v")?,
            },
            to_out: GpuLinear::load(comp, &format!("{p}.to_out.0"), d, d, "to_out")?,
            norm_q: norm("norm_q")?,
            norm_k: norm("norm_k")?,
            heads: cfg.num_attention_heads,
            head_dim: cfg.attention_head_dim,
            eps: cfg.eps,
        })
    }

    fn load_fused(comp: &ComponentTensors, p: &str, cfg: &WanDitConfig) -> Result<Self> {
        let d = cfg.inner_dim();
        let norm = |n: &str| -> Result<Buffer> {
            let v = comp.get_bf16(&format!("{p}.{n}.weight"))?;
            Ok(upload_dit_bf16_bytes(&v))
        };
        Ok(Self {
            proj: GpuQkvProj::Fused {
                qkv: GpuLinear::load_fused3(
                    comp,
                    &format!("{p}.to_q"),
                    &format!("{p}.to_k"),
                    &format!("{p}.to_v"),
                    d,
                    d,
                    d,
                    d,
                    "to_qkv",
                )?,
            },
            to_out: GpuLinear::load(comp, &format!("{p}.to_out.0"), d, d, "to_out")?,
            norm_q: norm("norm_q")?,
            norm_k: norm("norm_k")?,
            heads: cfg.num_attention_heads,
            head_dim: cfg.attention_head_dim,
            eps: cfg.eps,
        })
    }

    /// Precompute head-major cross-attention `(kh, vh)` (`[1, heads, l_kv, head_dim]`)
    /// from the constant text embedding `ctx`.
    pub fn precompute_kv(&self, ctx: &GpuTensor, l_kv: usize) -> (GpuTensor, GpuTensor) {
        let inner = self.heads * self.head_dim;
        let (h, dh) = (self.heads, self.head_dim);
        let (mut k, v) = match &self.proj {
            GpuQkvProj::Separate { to_k, to_v, .. } => {
                (to_k.forward(ctx, l_kv), to_v.forward(ctx, l_kv))
            }
            GpuQkvProj::Fused { qkv } => {
                let qkv_out = qkv.forward(ctx, l_kv);
                let (_q, k, v) = split_3_f16_gpu(&qkv_out, l_kv, inner, inner, inner);
                drop(qkv_out);
                (k, v)
            }
        };
        rms_norm_f16_gpu(&mut k, &self.norm_k, l_kv, inner, self.eps);
        let kh = permute_lh_to_hl_f16_gpu(&k, 1, l_kv, h, dh);
        drop(k);
        let vh = permute_lh_to_hl_f16_gpu(&v, 1, l_kv, h, dh);
        drop(v);
        (kh, vh)
    }

    /// Cross-attention using precomputed `(kh, vh)` from [`Self::precompute_kv`].
    pub fn forward_cross_cached(
        &self,
        x: &GpuTensor,
        kh: &GpuTensor,
        vh: &GpuTensor,
        l_q: usize,
        l_kv: usize,
    ) -> GpuTensor {
        let inner = self.heads * self.head_dim;
        let (h, dh) = (self.heads, self.head_dim);

        prof::phase("attn.qkv_matmul");
        let mut q = match &self.proj {
            GpuQkvProj::Separate { to_q, .. } => to_q.forward(x, l_q),
            GpuQkvProj::Fused { qkv } => {
                let qkv_out = qkv.forward(x, l_q);
                let (q, _k, _v) = split_3_f16_gpu(&qkv_out, l_q, inner, inner, inner);
                drop(qkv_out);
                q
            }
        };

        prof::stage("attn.q_matmul", &q);
        prof::phase("attn.qk_norm");
        rms_norm_f16_gpu(&mut q, &self.norm_q, l_q, inner, self.eps);

        prof::phase("attn.permute");
        let qh = permute_lh_to_hl_f16_gpu(&q, 1, l_q, h, dh);
        drop(q);
        let mut oh = new_dit_tensor(vec![h * l_q * dh]);
        let scale = 1.0 / (dh as f32).sqrt();
        prof::phase("attn.flash");
        flash_attention_best_f16_gpu(&qh, kh, vh, &mut oh, 1, h, l_q, l_kv, dh, scale);

        prof::stage("attn.qh", &qh);
        prof::stage("attn.kh", kh);
        prof::stage("attn.vh", vh);
        prof::stage("attn.flash_out", &oh);
        drop(qh);
        prof::phase("attn.permute");
        let ctx = permute_hl_to_lh_f16_gpu(&oh, 1, l_q, h, dh);
        drop(oh);
        prof::phase("attn.out_matmul");
        let r = self.to_out.forward(&ctx, l_q);
        drop(ctx);
        prof::phase("attn.tail");
        r
    }

    pub fn forward(
        &self,
        x: &GpuTensor,
        n_q: usize,
        kv: &GpuTensor,
        n_kv: usize,
        rope: Option<&GpuRope>,
    ) -> GpuTensor {
        let inner = self.heads * self.head_dim;
        let (h, dh) = (self.heads, self.head_dim);

        prof::phase("attn.qkv_matmul");
        let (mut q, mut k, v) = match &self.proj {
            GpuQkvProj::Fused { qkv } => {
                debug_assert!(
                    std::ptr::eq(x, kv) && n_q == n_kv,
                    "fused QKV attention requires self-attention (x and kv must alias)"
                );
                let qkv_out = qkv.forward(x, n_q);
                let (q, k, v) = split_3_f16_gpu(&qkv_out, n_q, inner, inner, inner);
                drop(qkv_out);
                (q, k, v)
            }
            GpuQkvProj::Separate { to_q, to_k, to_v } => {
                let q = to_q.forward(x, n_q);
                let k = to_k.forward(kv, n_kv);
                let v = to_v.forward(kv, n_kv);
                (q, k, v)
            }
        };

        // "rms_norm_across_heads": one norm over the whole inner_dim, applied
        // before the head split — so `dim` here is `inner`, not `head_dim`.
        prof::stage("attn.q_matmul", &q);
        prof::stage("attn.k_matmul", &k);
        prof::stage("attn.v_matmul", &v);
        prof::phase("attn.qk_norm");
        rms_norm_f16_gpu(&mut q, &self.norm_q, n_q, inner, self.eps);
        rms_norm_f16_gpu(&mut k, &self.norm_k, n_kv, inner, self.eps);

        prof::phase("attn.rope");
        if let Some(r) = rope {
            rope_pairs_f16_gpu(&mut q, &r.cos, &r.sin, n_q, h, dh);
            rope_pairs_f16_gpu(&mut k, &r.cos, &r.sin, n_kv, h, dh);
        }

        // Flash attention wants head-major [h, l, d].
        prof::stage("attn.after_rope_q", &q);
        prof::stage("attn.after_rope_k", &k);
        prof::phase("attn.permute");
        let qh = permute_lh_to_hl_f16_gpu(&q, 1, n_q, h, dh);
        drop(q);
        let kh = permute_lh_to_hl_f16_gpu(&k, 1, n_kv, h, dh);
        drop(k);
        let vh = permute_lh_to_hl_f16_gpu(&v, 1, n_kv, h, dh);
        drop(v);
        let mut oh = new_dit_tensor(vec![h * n_q * dh]);
        let scale = 1.0 / (dh as f32).sqrt();
        prof::phase("attn.flash");
        // FlashAttention natively handles both IEEE half and bfloat16 storage
        // (and arbitrary ragged sequence lengths) with fp32 online-softmax accum.
        flash_attention_best_f16_gpu(&qh, &kh, &vh, &mut oh, 1, h, n_q, n_kv, dh, scale);

        prof::stage("attn.qh", &qh);
        prof::stage("attn.kh", &kh);
        prof::stage("attn.vh", &vh);
        prof::stage("attn.flash_out", &oh);
        drop(qh);
        drop(kh);
        drop(vh);
        prof::phase("attn.permute");
        let ctx = permute_hl_to_lh_f16_gpu(&oh, 1, n_q, h, dh);
        drop(oh);
        prof::phase("attn.out_matmul");
        let r = self.to_out.forward(&ctx, n_q);
        drop(ctx);
        prof::phase("attn.tail");
        r
    }
}

/// One transformer block on the GPU.
pub struct GpuWanBlock {
    pub attn1: GpuWanAttention,
    pub attn2: GpuWanAttention,
    /// norm2's affine parameters; norm1 and norm3 have none.
    pub norm2_gamma: Buffer,
    pub norm2_beta: Buffer,
    pub ffn_proj: GpuLinear,
    pub ffn_out: GpuLinear,
    pub scale_shift_table: Buffer,
    pub dim: usize,
    pub eps: f32,
}

impl GpuWanBlock {
    fn from_cpu(b: &WanBlock, eps: f32) -> Self {
        Self {
            attn1: GpuWanAttention::from_cpu_fused(&b.attn1, eps),
            attn2: GpuWanAttention::from_cpu(&b.attn2, eps),
            norm2_gamma: upload_dit_weight(&b.norm2.gamma),
            norm2_beta: upload_dit_weight(&b.norm2.beta),
            ffn_proj: GpuLinear::from_cpu(&b.ffn_proj, "ffn_proj"),
            ffn_out: GpuLinear::from_cpu(&b.ffn_out, "ffn_out"),
            scale_shift_table: upload_dit_weight(&b.scale_shift_table),
            dim: b.dim,
            eps,
        }
    }

    fn load(comp: &ComponentTensors, p: &str, cfg: &WanDitConfig) -> Result<Self> {
        let d = cfg.inner_dim();
        let raw = |n: &str| -> Result<Buffer> {
            let v = comp.get_bf16(&format!("{p}.{n}"))?;
            Ok(upload_dit_bf16_bytes(&v))
        };
        Ok(Self {
            attn1: GpuWanAttention::load_fused(comp, &format!("{p}.attn1"), cfg)?,
            attn2: GpuWanAttention::load(comp, &format!("{p}.attn2"), cfg)?,
            norm2_gamma: raw("norm2.weight")?,
            norm2_beta: raw("norm2.bias")?,
            ffn_proj: GpuLinear::load(comp, &format!("{p}.ffn.net.0.proj"), d, cfg.ffn_dim, "ffn_proj")?,
            ffn_out: GpuLinear::load(comp, &format!("{p}.ffn.net.2"), cfg.ffn_dim, d, "ffn_out")?,
            scale_shift_table: raw("scale_shift_table")?,
            dim: d,
            eps: cfg.eps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &mut GpuTensor,
        seq: usize,
        enc: &GpuTensor,
        n_ctx: usize,
        cross_kv: Option<&(GpuTensor, GpuTensor)>,
        temb: &Buffer,
        layout: ModLayout,
        rope: &GpuRope,
    ) {
        let d = self.dim;

        // 1. Self-attention: fused non-affine LayerNorm + modulate -> attend -> gate+add.
        prof::phase("block.norm_mod");
        prof::stage("block.input_x", x);
        let h = layer_norm_modulate_f16_gpu_out(
            x, &self.scale_shift_table, temb, seq, d, self.eps, layout, 1, 0,
        );
        prof::stage("block.after_modulate", &h);
        let attn = self.attn1.forward(&h, seq, &h, seq, Some(rope));
        drop(h);
        prof::phase("block.gate_add");
        gate_rows_add_f16_gpu(x, &attn, &self.scale_shift_table, temb, seq, d, layout, 2);
        drop(attn);

        // 2. Cross-attention: norm (affine) -> attend (cached K/V when prepared) -> add.
        prof::phase("block.norm_mod");
        let h = layer_norm_f16_gpu_out(x, &self.norm2_gamma, &self.norm2_beta, d, self.eps);
        let attn = match cross_kv {
            Some((kh, vh)) => self.attn2.forward_cross_cached(&h, kh, vh, seq, n_ctx),
            None => self.attn2.forward(&h, seq, enc, n_ctx, None),
        };
        drop(h);
        prof::phase("block.gate_add");
        eadd_f16_gpu(x, &attn);
        drop(attn);

        // 3. Feed-forward: fused non-affine LayerNorm + modulate -> fused bias+GELU MLP -> gate+add.
        prof::phase("block.norm_mod");
        let h = layer_norm_modulate_f16_gpu_out(
            x, &self.scale_shift_table, temb, seq, d, self.eps, layout, 4, 3,
        );
        prof::phase("ffn.proj_matmul");
        let ff = self.ffn_proj.forward_gelu(&h, seq);
        drop(h);
        prof::phase("ffn.out_matmul");
        let ff = self.ffn_out.forward(&ff, seq);
        prof::phase("block.gate_add");
        gate_rows_add_f16_gpu(x, &ff, &self.scale_shift_table, temb, seq, d, layout, 5);
        drop(ff);
    }
}

/// Env-gated phase profiler (`KLEARU_WAN_PROF=1`).
///
/// Each `phase` call flushes the GPU queue and charges the elapsed wall time
/// to a named bucket. The flushes serialize what would otherwise overlap, so
/// the *total* is inflated; the point is the relative split, which is what
/// tells you which phase to attack.
pub(crate) mod prof {
    use std::cell::RefCell;

    thread_local! {
        static ON: bool = std::env::var("KLEARU_WAN_PROF").is_ok();
        static ACC: RefCell<Vec<(&'static str, f64)>> = const { RefCell::new(Vec::new()) };
        /// The currently *open* phase: the name of the work that follows the
        /// last `phase()` call, and when it started.
        static OPEN: RefCell<Option<(&'static str, std::time::Instant)>>
            = const { RefCell::new(None) };
    }

    pub fn on() -> bool { ON.with(|v| *v) }

    /// Close whatever phase is open — charging its elapsed time to *its own*
    /// name, not to `name` — and open `name` for the code that follows.
    ///
    /// Getting this backwards is easy and silently shifts every attribution by
    /// one call site, which reads as a plausible profile of the wrong thing.
    pub fn phase(name: &'static str) {
        if !on() { return; }
        crate::metal_backend::flush();
        let now = std::time::Instant::now();
        OPEN.with(|l| {
            if let Some((prev_name, prev_t)) = l.borrow_mut().replace((name, now)) {
                let dt = now.duration_since(prev_t).as_secs_f64();
                ACC.with(|a| {
                    let mut a = a.borrow_mut();
                    match a.iter_mut().find(|(n, _)| *n == prev_name) {
                        Some(e) => e.1 += dt,
                        None => a.push((prev_name, dt)),
                    }
                });
            }
        });
    }

    /// Start a fresh measurement window, discarding any open phase.
    pub fn start() {
        if !on() { return; }
        crate::metal_backend::flush();
        OPEN.with(|l| *l.borrow_mut() = None);
    }

    thread_local! {
        static MAG_ON: bool = std::env::var("KLEARU_WAN_MAG").is_ok();
        /// tag -> (max |input|, max |output|)
        static MAG: RefCell<Vec<(&'static str, f32, f32)>> = const { RefCell::new(Vec::new()) };
    }

    /// Record the peak input and output magnitude of one matmul.
    ///
    /// This is what decides whether a matmul can use the fast f16 sgemm
    /// scratch: MPS accumulates in fp32 internally, so only the **output**
    /// cast is limited to 65504. A matmul whose result stays well under that
    /// does not need the 2.6x-slower f32 path.
    pub fn mag(tag: &'static str, x: &crate::metal_backend::GpuTensor,
               out: &crate::metal_backend::GpuTensor) {
        if !MAG_ON.with(|v| *v) { return; }
        let peak = |t: &crate::metal_backend::GpuTensor| {
            t.download_to_f32().iter().fold(0.0_f32, |a, v| {
                if v.is_finite() { a.max(v.abs()) } else { f32::INFINITY }
            })
        };
        let (pi, po) = (peak(x), peak(out));
        MAG.with(|m| {
            let mut m = m.borrow_mut();
            match m.iter_mut().find(|(n, _, _)| *n == tag) {
                Some(e) => { e.1 = e.1.max(pi); e.2 = e.2.max(po); }
                None => m.push((tag, pi, po)),
            }
        });
    }

    fn mag_report() {
        if !MAG_ON.with(|v| *v) { return; }
        MAG.with(|m| {
            let mut m = m.borrow_mut();
            println!("      --- matmul peak magnitudes (f16 output cast clips at 65504) ---");
            for (n, i, o) in m.iter() {
                let verdict = if *o > 60000.0 { "NEEDS f32" } else { "f16 ok" };
                println!("      {n:<14} max|in|={i:11.1}  max|out|={o:11.1}   {verdict}");
            }
            m.clear();
        });
    }


    /// `KLEARU_WAN_STAGE=1`: report the first stage inside a block whose output
    /// goes non-finite. Block-level checking says "block 0 broke"; this says
    /// which of the dozen ops in it did, which is the difference between
    /// reading one kernel and reading all of them.
    pub fn stage(name: &'static str, t: &crate::metal_backend::GpuTensor) {
        thread_local! {
            static ON: bool = std::env::var("KLEARU_WAN_STAGE").is_ok();
            static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        if !ON.with(|v| *v) || DONE.with(|d| d.get()) { return; }
        let v = t.download_to_f32();
        let bad = v.iter().filter(|x| !x.is_finite()).count();
        let mx = v.iter().filter(|x| x.is_finite()).fold(0.0f32, |a, x| a.max(x.abs()));
        if bad > 0 {
            println!("[stage] {name}: {bad}/{} NON-FINITE (max|finite|={mx:.3e})", v.len());
            DONE.with(|d| d.set(true));
        } else {
            println!("[stage] {name}: ok  max={mx:.3e}  n={}", v.len());
        }
    }

    /// Print the accumulated split and reset.
    pub fn report() {
        mag_report();
        if !on() { return; }
        crate::metal_backend::flush();
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            let total: f64 = a.iter().map(|(_, t)| t).sum();
            a.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
            println!("      --- phase profile (total {total:.2}s) ---");
            for (n, t) in a.iter() {
                println!("      {n:<22} {t:7.3}s  {:5.1}%", 100.0 * t / total);
            }
            a.clear();
        });
        OPEN.with(|l| *l.borrow_mut() = None);
    }
}

/// Legacy helper kept unused removed — `layer_norm_f16_gpu_out` handles both
/// bfloat16 and IEEE half directly without an extra clone pass.

/// The part of a forward that depends only on the prompt and the latent grid,
/// not on the timestep.
///
/// Rebuilt once per guidance branch instead of once per step: `embed_text`
/// projects the umT5 context, `rope` builds the 3D RoPE tables, and `cross_kv`
/// precomputes every block's post-norm, head-major cross-attention `(kh, vh)`
/// (`[1, heads, n_ctx, head_dim]`) so `attn2` skips K/V projection, `norm_k`,
/// and permute on every denoising step.
pub struct GpuWanContext {
    pub enc: GpuTensor,
    pub n_ctx: usize,
    pub rope: GpuRope,
    /// Per-block precomputed `(kh, vh)` tensors (`[1, heads, n_ctx, head_dim]`)
    /// for cross-attention (`attn2`), indexed by block index.
    pub cross_kv: Vec<(GpuTensor, GpuTensor)>,
    /// Grid this was built for; `forward_prepared` checks it rather than
    /// trusting the caller to pair them correctly.
    pub grid: (usize, usize, usize),
}

/// Opt-in TeaCache state for one CFG branch (conditional or unconditional).
///
/// Tracks the relative L1 change in the timestep modulation embedding (`e0`,
/// shape `[6, dim]`) across denoising steps. When the accumulated relative L1
/// change stays below `thresh`, all transformer blocks are skipped and the
/// cached block residual (`x_after_blocks - x_before_blocks`) is added to the
/// step's patch-embedded tokens before running the final head.
///
/// Step `0` and step `num_steps - 1` are always computed in full. Keep
/// independent instances for conditional and unconditional CFG branches, and
/// call [`WanTeaCache::reset`] when switching between Wan 2.2 high-noise and
/// low-noise MoE experts.
pub struct WanTeaCache {
    pub prev_mod_in: Option<Vec<f32>>,
    pub prev_residual: Option<Vec<f32>>,
    /// Newest-first ring of `(residual_f32, step_index)` for TaylorSeer 1st/2nd-order extrapolation.
    pub history: Vec<(Vec<f32>, usize)>,
    pub order: TaylorOrder,
    pub accum_dist: f32,
    pub thresh: f32,
    pub step: usize,
    pub num_steps: usize,
    pub skipped_steps: usize,
    pub computed_steps: usize,
}

impl WanTeaCache {
    pub fn new(thresh: f32, num_steps: usize) -> Self {
        let order = TaylorOrder::from_env_keys("KLEARU_WAN_TAYLOR_ORDER", TaylorOrder::Second);
        Self::with_order(thresh, num_steps, order)
    }

    pub fn with_order(thresh: f32, num_steps: usize, order: TaylorOrder) -> Self {
        Self {
            prev_mod_in: None,
            prev_residual: None,
            history: Vec::with_capacity(3),
            order,
            accum_dist: 0.0,
            thresh,
            step: 0,
            num_steps,
            skipped_steps: 0,
            computed_steps: 0,
        }
    }

    /// Clear cached state (e.g. when handing off between Wan 2.2 high-noise
    /// and low-noise MoE experts) and set the new step budget.
    pub fn reset(&mut self, num_steps: usize) {
        self.prev_mod_in = None;
        self.prev_residual = None;
        self.history.clear();
        self.accum_dist = 0.0;
        self.step = 0;
        self.num_steps = num_steps;
    }

    pub fn is_enabled(&self) -> bool {
        self.thresh > 0.0
    }

    /// Record a freshly computed residual for the step that just finished (`self.step - 1`).
    pub fn store_residual(&mut self, residual: Vec<f32>) {
        let step_idx = self.step.saturating_sub(1);
        let max_hist = self.order.max_history();
        if self
            .history
            .first()
            .is_some_and(|(r, _)| r.len() != residual.len())
        {
            self.history.clear();
        }
        self.history.insert(0, (residual.clone(), step_idx));
        if self.history.len() > max_hist {
            self.history.truncate(max_hist);
        }
        self.prev_residual = Some(residual);
    }

    /// Extrapolate the residual for the skipped step (`self.step - 1`) using `self.order`.
    pub fn predict_residual(&self) -> Vec<f32> {
        let target_step = self.step.saturating_sub(1);
        if self.order != TaylorOrder::Zero && self.history.len() >= 2 {
            let refs: Vec<(&[f32], usize)> = self
                .history
                .iter()
                .map(|(v, s)| (v.as_slice(), *s))
                .collect();
            let mut out = vec![0.0f32; refs[0].0.len()];
            extrapolate_f32(&refs, target_step, self.order, &mut out);
            out
        } else if let Some((latest, _)) = self.history.first() {
            latest.clone()
        } else {
            self.prev_residual
                .clone()
                .expect("teacache skip requires prev_residual")
        }
    }

    /// Decide whether to skip the transformer blocks for the current step.
    ///
    /// Updates `prev_mod_in`, `accum_dist`, `step`, and hit/miss counters.
    fn decide(&mut self, cur_mod_in: &[f32], expected_residual_len: usize) -> bool {
        if self.thresh <= 0.0 {
            self.computed_steps += 1;
            self.step += 1;
            return false;
        }

        let is_boundary =
            self.step == 0 || (self.num_steps > 0 && self.step + 1 >= self.num_steps);
        let skip = if is_boundary {
            false
        } else if let (Some(prev_mod), Some(prev_res)) =
            (&self.prev_mod_in, &self.prev_residual)
        {
            if prev_res.len() != expected_residual_len {
                false
            } else {
                let dist = relative_l1(cur_mod_in, prev_mod);
                if self.accum_dist + dist < self.thresh {
                    self.accum_dist += dist;
                    true
                } else {
                    false
                }
            }
        } else {
            false
        };

        self.prev_mod_in = Some(cur_mod_in.to_vec());
        if skip {
            self.skipped_steps += 1;
        } else {
            self.accum_dist = 0.0;
            self.computed_steps += 1;
        }
        self.step += 1;
        skip
    }
}

fn relative_l1(cur: &[f32], prev: &[f32]) -> f32 {
    if cur.len() != prev.len() || cur.is_empty() {
        return f32::INFINITY;
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&c, &p) in cur.iter().zip(prev.iter()) {
        num += (c as f64 - p as f64).abs();
        den += (p as f64).abs();
    }
    if den < 1e-12 {
        if num < 1e-12 { 0.0 } else { f32::INFINITY }
    } else {
        (num / den) as f32
    }
}

fn use_f32_sgemm() -> bool {
    static USE_F32_SGEMM_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE_F32_SGEMM_ENV.get_or_init(|| std::env::var_os("KLEARU_WAN_F32_SGEMM").is_some())
}

/// GPU Wan DiT. Build with [`GpuWanDit::from_cpu`].
pub struct GpuWanDit {
    pub cfg: WanDitConfig,
    pub patch_embedding: GpuLinear,
    pub blocks: Vec<GpuWanBlock>,
    pub proj_out: GpuLinear,
    pub scale_shift_table: Buffer,
    /// The small timestep/text embedders, kept on the host. A few hundred MB
    /// against the blocks' 20 GB, and they run once per step over a few
    /// hundred rows — owning a copy is what lets the f32 `WanDit` be dropped.
    pub cond: Conditioning,
    pub rope: RopeTables,
    /// Identity affine parameters for the three non-affine LayerNorms.
    ones: Buffer,
    zeros: Buffer,
    /// Activation storage precision locked at load time (`true` = IEEE f16, `false` = bf16/quantized).
    use_half: bool,
}

impl GpuWanDit {
    pub fn from_cpu(m: &WanDit) -> Self {
        let use_half = dit_uses_half();
        let _dit_half = scoped_dit_half(use_half);
        let d = m.cfg.inner_dim();
        Self {
            patch_embedding: GpuLinear::from_cpu(&m.patch_embedding, "patch_embed"),
            blocks: m.blocks.iter().map(|b| GpuWanBlock::from_cpu(b, m.cfg.eps)).collect(),
            proj_out: GpuLinear::from_cpu(&m.proj_out, "proj_out"),
            scale_shift_table: upload_dit_weight(&m.scale_shift_table),
            cond: m.cond.clone(),
            rope: m.rope.clone(),
            ones: upload_dit_weight(&vec![1.0_f32; d]),
            zeros: upload_dit_weight(&vec![0.0_f32; d]),
            cfg: m.cfg.clone(),
            use_half,
        }
    }

    /// Load straight from a checkpoint into GPU bf16.
    ///
    /// Peak host memory is one tensor at a time plus the ~350 MB of
    /// conditioning weights, instead of the ~20 GB `WanDit::load` +
    /// `from_cpu` needs (a full f32 model, then a bf16 GPU copy on top of it).
    pub fn load(cfg: WanDitConfig, comp: &ComponentTensors) -> Result<Self> {
        // Validate the whole inventory before uploading anything, so a bad
        // checkpoint fails immediately rather than 20 GB in.
        let probe = WanDit::new_shallow(cfg.clone());
        let missing = probe.missing_tensors(comp);
        if !missing.is_empty() {
            return Err(crate::DiffusionError::Layout(format!(
                "Wan DiT checkpoint is missing {} tensor(s), first few: {:?}",
                missing.len(),
                &missing[..missing.len().min(5)]
            )));
        }
        let bad = probe.mismatched_tensors(comp);
        if !bad.is_empty() {
            return Err(crate::DiffusionError::Layout(format!(
                "Wan DiT checkpoint has {} tensor(s) of unexpected size, first few: {:?}",
                bad.len(),
                &bad[..bad.len().min(5)]
            )));
        }
        drop(probe);

        let use_half = dit_uses_half();
        let _dit_half = scoped_dit_half(use_half);
        let d = cfg.inner_dim();
        let (pt, ph, pw) = cfg.patch();
        let patch_vol = pt * ph * pw;

        let mut cond = Conditioning::new(&cfg);
        super::weight::load_conditioning(&mut cond, comp)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(GpuWanBlock::load(comp, &format!("blocks.{i}"), &cfg)?);
        }

        let sst = comp.get_bf16("scale_shift_table")?;
        Ok(Self {
            patch_embedding: GpuLinear::load(
                comp, "patch_embedding", cfg.in_channels * patch_vol, d, "patch_embed")?,
            blocks,
            proj_out: GpuLinear::load(
                comp, "proj_out", d, patch_vol * cfg.out_channels, "proj_out")?,
            scale_shift_table: upload_dit_bf16_bytes(&sst),
            cond,
            rope: RopeTables::new(&cfg, 10_000.0),
            ones: upload_dit_weight(&vec![1.0_f32; d]),
            zeros: upload_dit_weight(&vec![0.0_f32; d]),
            cfg,
            use_half,
        })
    }

    /// One denoising step, matching [`WanDit::forward`].
    ///
    /// The conditioning MLPs (timestep and text embedders) stay on the CPU:
    /// they run once per step over at most a few hundred rows, against 30
    /// blocks over tens of thousands of tokens.
    /// Build the timestep-independent part of a forward once, including
    /// precomputed per-block cross-attention K/V tensors.
    pub fn prepare(
        &self,
        dims: (usize, usize, usize),
        enc: &[f32],
        n_ctx: usize,
    ) -> GpuWanContext {
        let _dit_half = scoped_dit_half(self.use_half);
        let (pt, ph, pw) = self.cfg.patch();
        let (ppf, pph, ppw) = (dims.0 / pt, dims.1 / ph, dims.2 / pw);
        let enc_proj = self.cond.embed_text(enc, n_ctx);
        let enc_gpu = upload_dit(vec![enc_proj.len()], &enc_proj);
        let grid = token_grid(ppf, pph, ppw);
        let rope = GpuRope::build(&self.rope, &grid);

        let _half_guard = scoped_sgemm_half_io(self.use_half);
        let _f32_guard = scoped_f32_sgemm(use_f32_sgemm());
        if !prof::on() {
            begin_batch();
        }
        let cross_kv: Vec<(GpuTensor, GpuTensor)> = self
            .blocks
            .iter()
            .map(|b| b.attn2.precompute_kv(&enc_gpu, n_ctx))
            .collect();
        flush();

        GpuWanContext {
            enc: enc_gpu,
            n_ctx,
            rope,
            cross_kv,
            grid: (ppf, pph, ppw),
        }
    }

    /// Convenience wrapper that builds the context and throws it away. Prefer
    /// `prepare` + `forward_prepared` in a denoising loop.
    pub fn forward(
        &self,
        z: &[f32],
        dims: (usize, usize, usize),
        timesteps: &[f32],
        enc: &[f32],
        n_ctx: usize,
    ) -> Vec<f32> {
        let ctx = self.prepare(dims, enc, n_ctx);
        self.forward_prepared(z, dims, timesteps, &ctx)
    }

    pub fn forward_prepared(
        &self,
        z: &[f32],
        dims: (usize, usize, usize),
        timesteps: &[f32],
        ctx: &GpuWanContext,
    ) -> Vec<f32> {
        self.forward_prepared_with_teacache(z, dims, timesteps, ctx, None)
    }

    /// Prepared forward with optional opt-in [`WanTeaCache`].
    ///
    /// When `teacache` is `None` or has `thresh <= 0.0`, runs the exact
    /// lossless forward pass with zero extra allocations or downloads.
    pub fn forward_prepared_with_teacache(
        &self,
        z: &[f32],
        dims: (usize, usize, usize),
        timesteps: &[f32],
        ctx: &GpuWanContext,
        mut teacache: Option<&mut WanTeaCache>,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let d = cfg.inner_dim();
        let (pt, ph, pw) = cfg.patch();
        let (t_len, h_len, w_len) = dims;
        let (ppf, pph, ppw) = (t_len / pt, h_len / ph, w_len / pw);
        let seq = ppf * pph * ppw;

        static NAN_CHECK_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let nan_check = *NAN_CHECK_ENV
            .get_or_init(|| std::env::var_os("KLEARU_WAN_NAN_CHECK").is_some());

        let _dit_half = scoped_dit_half(self.use_half);
        let _half_guard = scoped_sgemm_half_io(self.use_half);
        let _f32_guard = scoped_f32_sgemm(use_f32_sgemm());

        assert_eq!(
            ctx.grid, (ppf, pph, ppw),
            "context was prepared for a different latent grid"
        );
        assert_eq!(
            ctx.cross_kv.len(),
            self.blocks.len(),
            "context cross_kv count does not match model block count"
        );
        let enc_gpu = &ctx.enc;
        let n_ctx = ctx.n_ctx;
        let rope = &ctx.rope;

        // Deduplicate timesteps first. Text-to-video passes a uniform slice of
        // length `seq` (all equal to `t`), so checking `uniq.len() > 1` collapses
        // PerToken (440 MB–1.05 GB) to PerSample (84 KB) whenever uniform.
        let mut uniq: Vec<f32> = Vec::new();
        let mut idx_of: Vec<usize> = Vec::with_capacity(timesteps.len());
        for &t in timesteps {
            match uniq.iter().position(|u| u.to_bits() == t.to_bits()) {
                Some(i) => idx_of.push(i),
                None => {
                    uniq.push(t);
                    idx_of.push(uniq.len() - 1);
                }
            }
        }
        let per_token = uniq.len() > 1;
        let layout = if per_token { ModLayout::PerToken } else { ModLayout::PerSample };

        let embedded: Vec<(Vec<f32>, Vec<f32>)> =
            uniq.iter().map(|&t| self.cond.embed_timestep(t)).collect();

        let mut temb_flat = vec![0.0_f32; if per_token { seq * d } else { d }];
        let mut proj_flat = vec![0.0_f32; if per_token { seq * 6 * d } else { 6 * d }];
        if per_token {
            for (i, &u) in idx_of.iter().enumerate() {
                let (te, pr) = &embedded[u];
                temb_flat[i * d..(i + 1) * d].copy_from_slice(te);
                proj_flat[i * 6 * d..(i + 1) * 6 * d].copy_from_slice(pr);
            }
        } else {
            let (te, pr) = &embedded[0];
            temb_flat.copy_from_slice(te);
            proj_flat.copy_from_slice(pr);
        }

        // TeaCache decision on CPU using the active denoising timestep's
        // `[6 * d]` modulation projection (`e0`). For I2V where held frames have
        // `t = 0.0`, picking the maximum timestep tracks the active schedule.
        let (tc_skip, tc_save_residual) = if let Some(tc) = teacache.as_deref_mut() {
            let active_u = uniq
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let skip = tc.decide(&embedded[active_u].1, seq * d);
            let save_res = tc.is_enabled() && !skip && (tc.num_steps == 0 || tc.step < tc.num_steps);
            (skip, save_res)
        } else {
            (false, false)
        };

        // Upload all host inputs BEFORE opening the Metal command batch so
        // `upload_dit` does not flush a freshly opened batch.
        let patches = patchify(cfg, z, cfg.in_channels, t_len, h_len, w_len);
        let pin = upload_dit(vec![patches.len()], &patches);
        let temb_buf = upload_dit_weight(&temb_flat);
        let proj_buf = upload_dit_weight(&proj_flat);
        let cached_res_gpu = if tc_skip {
            let res = teacache
                .as_deref()
                .map(|tc| tc.predict_residual())
                .expect("teacache skip requires prev_residual");
            Some(upload_dit(vec![seq, d], &res))
        } else {
            None
        };

        if nan_check {
            crate::metal_backend::gpu_memory_report("before blocks");
        }
        if !prof::on() && !nan_check {
            begin_batch();
        }
        let mut x = self.patch_embedding.forward(&pin, seq);
        drop(pin);

        prof::start();
        if let Some(res_gpu) = cached_res_gpu {
            // TeaCache hit: skip all transformer blocks and apply cached residual.
            eadd_f16_gpu(&mut x, &res_gpu);
            drop(res_gpu);
        } else {
            let x_in_gpu = if tc_save_residual { Some(x.clone_data()) } else { None };
            for (bi, b) in self.blocks.iter().enumerate() {
                b.forward(
                    &mut x,
                    seq,
                    enc_gpu,
                    n_ctx,
                    Some(&ctx.cross_kv[bi]),
                    &proj_buf,
                    layout,
                    rope,
                );
                if nan_check {
                    let h = x.download_to_f32();
                    let bad = h.iter().filter(|v| !v.is_finite()).count();
                    let m = h.iter().filter(|v| v.is_finite()).fold(0.0_f32, |a, v| a.max(v.abs()));
                    if bad > 0 {
                        eprintln!("[wan] block {bi}: {bad}/{} non-finite, max|finite|={m:.3e}",
                                  h.len());
                        panic!("residual stream went non-finite at block {bi}");
                    }
                    if bi == 0 {
                        crate::metal_backend::gpu_memory_report("after block 0");
                    }
                    if bi % 6 == 0 || bi + 1 == self.blocks.len() {
                        eprintln!("[wan] block {bi}: ok, max|x|={m:.3e}");
                    }
                }
            }
            if let Some(x_in) = x_in_gpu {
                let x_after = x.download_to_f32();
                let x_before = x_in.download_to_f32();
                drop(x_in);
                let residual: Vec<f32> = x_after
                    .iter()
                    .zip(x_before.iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                if let Some(tc) = teacache.as_deref_mut() {
                    tc.store_residual(residual);
                }
                if !prof::on() && !nan_check {
                    begin_batch();
                }
            }
        }

        prof::phase("tail");
        layer_norm_f16_gpu(&mut x, &self.ones, &self.zeros, d, cfg.eps);
        final_modulate_f16_gpu(&mut x, &self.scale_shift_table, &temb_buf, seq, d, layout);
        let tokens = self.proj_out.forward(&x, seq);
        drop(x);
        // `download_to_f32` flushes, closing the batch.
        let out = unpatchify(cfg, &tokens.download_to_f32(), t_len, h_len, w_len);
        prof::phase("tail");
        prof::report();
        out
    }
}
