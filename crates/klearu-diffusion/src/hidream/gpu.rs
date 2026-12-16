//! Metal GPU path for the HiDream-O1 Qwen3-VL decoder.
//!
//! The CPU modules in [`super::model`] are the correctness oracle; this module
//! is the performance path used for real 8B inference. Weights upload once as
//! persistent bf16 buffers with fused QKV (`qkv_proj`) and Gate+Up
//! (`gate_up_proj`) projections.
//!
//! CRITICAL precision note: Qwen3-VL's SwiGLU MLP activations can exceed the
//! IEEE-f16 max of 65504. `qkv_proj`, `o_proj`, and `gate_up_proj` operate on
//! RMS-normalized / bounded inputs and use the faster half-MMA GEMM path
//! (`use_f32 = false`, f32 accumulate, bf16 out), while `down_proj` (and
//! `final_layer2`) scope `scoped_f32_sgemm(true)` for full dynamic range.
//! Attention uses `flash_attention_gqa_f16_gpu`, which reads bf16 and
//! accumulates online softmax in f32.
//!
//! Prompt prefix KV caching ([`HiDreamPreparedT2i`] / [`HiDreamPreparedRef`]):
//! under `HybridPrefixCausal(prefix_len)`, the `0..prefix_len` causal text/VLM
//! prefix (plus DeepStack injections in reference editing) is independent of
//! timestep `t` and noisy image patches `z`. Prefilling it once per prompt and
//! caching per-layer post-QKNorm, post-RoPE `[n_kv_heads, prefix_len, dh]` K/V
//! + suffix RoPE buffers reduces every denoise step to suffix-only compute.
//!
//! Gated behind `feature = "metal"`.
#![cfg(feature = "metal")]

use crate::hidream::config::TextConfig;
use crate::hidream::layers::Linear;
use crate::hidream::model::{Attention, DecoderLayer, Mlp};
use crate::hidream::mrope;
use crate::metal_backend::{
    add_shifted_f16_gpu, begin_batch, bias_add_f16_gpu, blit_copy_f16, concat_seq_hl_f16_gpu,
    eadd_f16_gpu, flash_attention_best_f16_gpu, flash_attention_causal_metal,
    flash_attention_gqa_f16_gpu, gqa_repeat_f16_gpu, permute_hl_to_lh_f16_gpu,
    permute_lh_to_hl_f16_gpu, rms_norm_f16_gpu, rms_norm_f16_gpu_out, rope_apply_f16_gpu,
    scoped_f32_sgemm, sgemm_f16_a_btrans_buf, split_3_f16_gpu, swiglu_split_f16_gpu,
    upload_bf16_bytes, upload_f32_as_f16_buffer, AttentionMask, GpuDtype, GpuTensor,
};
use crate::weight::loader::ComponentTensors;
use crate::Result;
use metal::Buffer;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Profiling: when `HIDREAM_PROF` is set, print per-section timings for the
/// first few layer invocations of a run.
static PROF_COUNT: AtomicUsize = AtomicUsize::new(0);
fn prof_on() -> bool {
    std::env::var("HIDREAM_PROF").is_ok() && PROF_COUNT.load(Ordering::Relaxed) < 6
}

/// Read the first `count` bf16 elements of a GPU tensor into f32 (shared
/// memory; flushes pending GPU work first). Used for the small text-prefix
/// causal fixup without downloading the whole tensor.
fn download_prefix(t: &GpuTensor, count: usize) -> Vec<f32> {
    use half::bf16;
    use half::slice::HalfFloatSliceExt;
    crate::metal_backend::flush();
    let mut out = vec![0.0_f32; count];
    unsafe {
        let p = t.buffer.contents() as *const bf16;
        let s = std::slice::from_raw_parts(p, count);
        s.convert_to_f32_slice(&mut out);
    }
    out
}

/// Overwrite the first `data.len()` bf16 elements of a GPU tensor from f32.
fn write_prefix(t: &GpuTensor, data: &[f32]) {
    use half::bf16;
    use half::slice::HalfFloatSliceExt;
    crate::metal_backend::flush();
    unsafe {
        let p = t.buffer.contents() as *mut bf16;
        let s = std::slice::from_raw_parts_mut(p, data.len());
        s.convert_from_f32_slice(data);
    }
}

/// Load one named tensor into a persistent bf16 GPU buffer, checking that its
/// element count is what the caller expects.
///
/// A tensor whose source dtype is IEEE f16 loses three mantissa bits landing in
/// bf16 storage (see `Bf16Fidelity::Lossy`); that is logged rather than
/// rejected, because the GPU pipeline has no f16 storage path to fall back to.
fn load_bf16_buffer(comp: &ComponentTensors, name: &str, expect_numel: usize) -> Result<Buffer> {
    let numel = comp.numel(name)
        .ok_or_else(|| crate::DiffusionError::MissingTensor(name.to_string()))?;
    if numel != expect_numel {
        return Err(crate::DiffusionError::ShapeMismatch {
            expected: format!("{expect_numel} elements in {name}"),
            got: format!("{numel}"),
        });
    }
    if comp.bf16_fidelity_of(name).is_some_and(|f| f.loses_precision()) {
        tracing::debug!(tensor = name, "f16 source stored as bf16: 3 mantissa bits dropped");
    }
    let bytes = comp.get_bf16(name)?;
    Ok(upload_bf16_bytes(&bytes))
}

/// Load and concatenate multiple named bf16 tensors along their leading
/// (`out_features`) row dimension into one persistent GPU buffer. Since
/// `GpuLinear` stores `[out_features, in_features]` row-major, concatenating
/// along `out_features` is a plain byte append with zero duplicate weights.
fn load_bf16_concat_buffer(comp: &ComponentTensors, tensors: &[(&str, usize)]) -> Result<Buffer> {
    let total_elems: usize = tensors.iter().map(|&(_, n)| n).sum();
    let mut bytes = Vec::with_capacity(total_elems * 2);
    for &(name, expect_numel) in tensors {
        let numel = comp
            .numel(name)
            .ok_or_else(|| crate::DiffusionError::MissingTensor(name.to_string()))?;
        if numel != expect_numel {
            return Err(crate::DiffusionError::ShapeMismatch {
                expected: format!("{expect_numel} elements in {name}"),
                got: format!("{numel}"),
            });
        }
        if comp.bf16_fidelity_of(name).is_some_and(|f| f.loses_precision()) {
            tracing::debug!(tensor = name, "f16 source stored as bf16: 3 mantissa bits dropped");
        }
        let part = comp.get_bf16(name)?;
        bytes.extend_from_slice(&part);
    }
    Ok(upload_bf16_bytes(&bytes))
}

/// A linear layer whose weight is converted to a **persistent bf16 GPU buffer**
/// once at construction (the f32 source is dropped). This keeps the resident
/// footprint at bf16 (~16 GB for the 8B model) instead of holding 32 GB of f32
/// masters. Weight is `[out_features, in_features]` row-major.
pub struct GpuLinear {
    pub weight_buf: Buffer,
    pub bias_buf: Option<Buffer>,
    pub in_features: usize,
    pub out_features: usize,
}

impl GpuLinear {
    pub fn from_f32(weight: &[f32], bias: Option<&[f32]>, in_f: usize, out_f: usize) -> Self {
        debug_assert_eq!(weight.len(), in_f * out_f);
        Self {
            weight_buf: upload_f32_as_f16_buffer(weight),
            bias_buf: bias.map(upload_f32_as_f16_buffer),
            in_features: in_f,
            out_features: out_f,
        }
    }

    pub fn from_cpu(l: &super::layers::Linear) -> Self {
        Self::from_f32(&l.weight, l.bias.as_deref(), l.in_features, l.out_features)
    }

    /// Fuse multiple row-major `[out_i, in_f]` CPU linear layers sharing `in_f`
    /// into a single `[sum(out_i), in_f]` GPU linear layer (zero duplicate weights).
    pub fn from_cpu_concat(linears: &[&super::layers::Linear]) -> Self {
        assert!(!linears.is_empty());
        let in_f = linears[0].in_features;
        let out_f: usize = linears
            .iter()
            .map(|l| {
                debug_assert_eq!(l.in_features, in_f);
                l.out_features
            })
            .sum();
        let mut weight = Vec::with_capacity(in_f * out_f);
        for l in linears {
            weight.extend_from_slice(&l.weight);
        }
        let has_bias = linears.iter().any(|l| l.bias.is_some());
        let bias = if has_bias {
            let mut b = Vec::with_capacity(out_f);
            for l in linears {
                match &l.bias {
                    Some(lb) => b.extend_from_slice(lb),
                    None => b.resize(b.len() + l.out_features, 0.0),
                }
            }
            Some(b)
        } else {
            None
        };
        Self::from_f32(&weight, bias.as_deref(), in_f, out_f)
    }

    /// Load `{prefix}.weight` (+ optional `{prefix}.bias`) straight into bf16
    /// GPU buffers.
    ///
    /// Uses the direct bf16 path: for a bf16-native checkpoint (Qwen3-VL ships
    /// bf16) the weight goes mmap → `MTLBuffer` as one `memcpy`, with no f32
    /// temporary at any point. The older `get_f32` + `upload_f32_as_f16_buffer`
    /// route produced identical bits — bf16 → f32 → bf16 is exact — but
    /// materialised a 2x-sized f32 Vec per tensor on the way.
    pub fn load(comp: &ComponentTensors, prefix: &str, in_f: usize, out_f: usize, bias: bool) -> Result<Self> {
        let wname = format!("{prefix}.weight");
        let weight_buf = load_bf16_buffer(comp, &wname, in_f * out_f)?;
        let bias_buf = if bias {
            Some(load_bf16_buffer(comp, &format!("{prefix}.bias"), out_f)?)
        } else {
            None
        };
        Ok(Self { weight_buf, bias_buf, in_features: in_f, out_features: out_f })
    }

    /// Load and fuse multiple `{prefix_i}.weight` (+ optional `.bias`) tensors
    /// sharing `in_f` into one persistent bf16 `GpuLinear` (zero duplicate weights).
    pub fn load_concat(
        comp: &ComponentTensors,
        parts: &[(&str, usize)],
        in_f: usize,
        bias: bool,
    ) -> Result<Self> {
        let out_f: usize = parts.iter().map(|&(_, o)| o).sum();
        let w_names: Vec<(String, usize)> = parts
            .iter()
            .map(|&(p, o)| (format!("{p}.weight"), o * in_f))
            .collect();
        let w_refs: Vec<(&str, usize)> = w_names.iter().map(|(s, n)| (s.as_str(), *n)).collect();
        let weight_buf = load_bf16_concat_buffer(comp, &w_refs)?;
        let bias_buf = if bias {
            let b_names: Vec<(String, usize)> = parts
                .iter()
                .map(|&(p, o)| (format!("{p}.bias"), o))
                .collect();
            let b_refs: Vec<(&str, usize)> = b_names.iter().map(|(s, n)| (s.as_str(), *n)).collect();
            Some(load_bf16_concat_buffer(comp, &b_refs)?)
        } else {
            None
        };
        Ok(Self { weight_buf, bias_buf, in_features: in_f, out_features: out_f })
    }

    /// `out[m, out_f] = x[m, in_f] · weightᵀ (+ bias)`, all GPU-resident.
    pub fn forward(&self, x: &GpuTensor, m: usize) -> GpuTensor {
        debug_assert_eq!(x.elements(), m * self.in_features);
        let mut out = GpuTensor::new_f16(vec![m, self.out_features]);
        sgemm_f16_a_btrans_buf(&out.buffer, &x.buffer, &self.weight_buf, m, self.out_features, self.in_features);
        if let Some(b) = &self.bias_buf {
            bias_add_f16_gpu(&mut out, b, 1, self.out_features);
        }
        out
    }
}

/// Per-layer cached post-QKNorm, post-RoPE prefix K/V in head-major layout
/// `[n_kv_heads, prefix_len, head_dim]`, invariant across denoise steps.
pub struct HiDreamLayerKv {
    pub k_hl: GpuTensor,
    pub v_hl: GpuTensor,
}

/// Prefix KV cache across all decoder layers for the `0..prefix_len` causal
/// text/VLM tokens.
pub struct HiDreamKvCache {
    pub prefix_len: usize,
    /// Empty when `prefix_len == 0`; otherwise one [`HiDreamLayerKv`] per layer.
    pub layers: Vec<HiDreamLayerKv>,
}

/// Precomputed per-prompt GPU state for text-to-image denoising, reused across
/// every denoise step.
pub struct HiDreamPreparedT2i {
    pub kv_cache: HiDreamKvCache,
    /// Number of causal prefix tokens (`txt_len.saturating_sub(1)`).
    pub prefix_len: usize,
    /// Number of suffix text tokens (`1` when `txt_len > 0`, i.e. `<tms>`).
    pub suffix_txt_len: usize,
    /// Total suffix token count (`suffix_txt_len + image_len`).
    pub suffix_len: usize,
    /// Number of image patch tokens (`h_patches * w_patches`).
    pub image_len: usize,
    /// Last text token id (`Some(text_ids[prefix_len])` when `txt_len > 0`).
    /// Normally `TMS_TOKEN_ID` (replaced with timestep embedding each step).
    pub last_txt_id: Option<u32>,
    /// Pre-uploaded RoPE tables `[suffix_len, head_dim]` for suffix positions.
    pub suffix_cos_buf: Buffer,
    pub suffix_sin_buf: Buffer,
}

/// Precomputed per-prompt GPU state for reference-image editing, reused across
/// every denoise step. Holds the causal prefix KV cache (with VLM vision
/// embeddings and DeepStack injections already applied), cached suffix RoPE
/// tables, and pre-embedded clean reference patches.
pub struct HiDreamPreparedRef {
    pub kv_cache: HiDreamKvCache,
    pub prefix_len: usize,
    pub suffix_txt_len: usize,
    pub suffix_len: usize,
    pub tgt_len: usize,
    pub ref_len: usize,
    pub last_txt_id: Option<u32>,
    pub tms_token_id: u32,
    /// Pre-embedded clean reference patches `[ref_len, hidden]` on GPU (`None` when `ref_len == 0`).
    pub ref_emb_gpu: Option<GpuTensor>,
    pub suffix_cos_buf: Buffer,
    pub suffix_sin_buf: Buffer,
}

/// GPU grouped-query attention — fully GPU-resident. Fused QKV projection +
/// 3-way split, per-head q/k RMSNorm, RoPE, head-major permute, and native GQA
/// FlashAttention all run on-GPU with no intermediate downloads.
pub struct GpuAttention {
    pub qkv_proj: GpuLinear,
    pub o_proj: GpuLinear,
    pub q_norm_buf: Buffer,
    pub k_norm_buf: Buffer,
    pub rms_eps: f32,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl GpuAttention {
    pub fn from_cpu(a: &Attention) -> Self {
        Self {
            qkv_proj: GpuLinear::from_cpu_concat(&[&a.q_proj, &a.k_proj, &a.v_proj]),
            o_proj: GpuLinear::from_cpu(&a.o_proj),
            q_norm_buf: upload_f32_as_f16_buffer(&a.q_norm.weight),
            k_norm_buf: upload_f32_as_f16_buffer(&a.k_norm.weight),
            rms_eps: a.q_norm.eps,
            num_heads: a.num_heads,
            num_kv_heads: a.num_kv_heads,
            head_dim: a.head_dim,
        }
    }

    pub fn load(comp: &ComponentTensors, prefix: &str, cfg: &TextConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let dh = cfg.head_dim();
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let bias = cfg.attention_bias;
        let qn = comp.get_f32(&format!("{prefix}.q_norm.weight"))?;
        let kn = comp.get_f32(&format!("{prefix}.k_norm.weight"))?;
        let q_p = format!("{prefix}.q_proj");
        let k_p = format!("{prefix}.k_proj");
        let v_p = format!("{prefix}.v_proj");
        Ok(Self {
            qkv_proj: GpuLinear::load_concat(
                comp,
                &[(&q_p, nh * dh), (&k_p, nkv * dh), (&v_p, nkv * dh)],
                h,
                bias,
            )?,
            o_proj: GpuLinear::load(comp, &format!("{prefix}.o_proj"), nh * dh, h, bias)?,
            q_norm_buf: upload_f32_as_f16_buffer(&qn),
            k_norm_buf: upload_f32_as_f16_buffer(&kn),
            rms_eps: cfg.rms_norm_eps,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: dh,
        })
    }

    /// Fused QKV projection + 3-way split + per-head Q/K RMSNorm + RoPE.
    /// Returns `(q, k, v)` in `[n, nh*dh]`, `[n, nkv*dh]`, `[n, nkv*dh]`.
    fn project_qkv_rope(
        &self,
        normed: &GpuTensor,
        n: usize,
        cos: &Buffer,
        sin: &Buffer,
    ) -> (GpuTensor, GpuTensor, GpuTensor) {
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;
        let dh = self.head_dim;
        let qkv = self.qkv_proj.forward(normed, n); // [n, (nh + 2*nkv) * dh]
        let (mut q, mut k, v) = split_3_f16_gpu(&qkv, n, nh * dh, nkv * dh, nkv * dh);
        rms_norm_f16_gpu(&mut q, &self.q_norm_buf, n * nh, dh, self.rms_eps);
        rms_norm_f16_gpu(&mut k, &self.k_norm_buf, n * nkv, dh, self.rms_eps);
        rope_apply_f16_gpu(&mut q, cos, sin, n, nh, dh);
        rope_apply_f16_gpu(&mut k, cos, sin, n, nkv, dh);
        (q, k, v)
    }

    /// `normed`: GPU tensor [n, hidden] (already input-layernorm'd). `cos`/`sin`
    /// are the RoPE tables as GPU buffers [n, head_dim]. `txt_len` is the text
    /// prefix length (the last text token is the bidirectional `<tms>`; rows
    /// `0..txt_len-1` are causal). Returns the attention output `[n, hidden]`.
    pub fn forward(
        &self,
        normed: &GpuTensor,
        n: usize,
        cos: &Buffer,
        sin: &Buffer,
        txt_len: usize,
    ) -> GpuTensor {
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;
        let dh = self.head_dim;
        let n_rep = nh / nkv;
        let scale = 1.0_f32 / (dh as f32).sqrt();
        let prof = prof_on();
        let t = std::time::Instant::now();
        macro_rules! lap {
            ($label:expr) => {
                if prof {
                    eprintln!("    [prof] {:<14} {:>7.1}ms", $label, t.elapsed().as_secs_f64() * 1000.0);
                }
            };
        }

        // 1-2. Fused QKV projection + split + per-head q/k RMSNorm + RoPE on GPU.
        let (q, k, v) = self.project_qkv_rope(normed, n, cos, sin);
        lap!("qkv+norm+rope");

        // 3. Head-major permute + GPU hybrid-mask GQA FlashAttention.
        //    For standard head dims (32, 64, 96, 128 — HiDream-O1 uses 128),
        //    a single GPU kernel handles GQA and the hybrid causal/bidirectional
        //    mask with zero gqa_repeat, zero O(L²) score matrix, and zero CPU syncs!
        let q_hl = permute_lh_to_hl_f16_gpu(&q, 1, n, nh, dh); // [nh, n, dh]
        let k_hl0 = permute_lh_to_hl_f16_gpu(&k, 1, n, nkv, dh); // [nkv, n, dh]
        let v_hl0 = permute_lh_to_hl_f16_gpu(&v, 1, n, nkv, dh);
        let mut o_hl = GpuTensor::new_f16(vec![nh * n * dh]);
        let n_text = txt_len.saturating_sub(1);
        let mask = if n_text > 0 {
            AttentionMask::HybridPrefixCausal(n_text)
        } else {
            AttentionMask::None
        };
        let out = if flash_attention_gqa_f16_gpu(
            &q_hl, &k_hl0, &v_hl0, &mut o_hl, 1, nh, nkv, n, n, n, dh, scale, mask,
        ) {
            lap!("attn");
            permute_hl_to_lh_f16_gpu(&o_hl, 1, n, nh, dh)
        } else {
            // Fallback for tiny test head_dims (e.g. dh = 16).
            let mut k_hl = GpuTensor::new_f16(vec![nh * n * dh]);
            let mut v_hl = GpuTensor::new_f16(vec![nh * n * dh]);
            gqa_repeat_f16_gpu(&k_hl0, &mut k_hl, n_rep, n * dh);
            gqa_repeat_f16_gpu(&v_hl0, &mut v_hl, n_rep, n * dh);
            flash_attention_best_f16_gpu(&q_hl, &k_hl, &v_hl, &mut o_hl, 1, nh, n, n, dh, scale);
            let out = permute_hl_to_lh_f16_gpu(&o_hl, 1, n, nh, dh);
            lap!("attn");
            if n_text > 0 {
                let qf = download_prefix(&q, n_text * nh * dh);
                let kf = download_prefix(&k, n_text * nkv * dh);
                let vf = download_prefix(&v, n_text * nkv * dh);
                let mut o_text = vec![0.0_f32; n_text * nh * dh];
                let mut scores = vec![0.0_f32; n_text];
                for qi in 0..n_text {
                    let last = qi + 1;
                    for h in 0..nh {
                        let kv_h = h / n_rep;
                        let q_off = (qi * nh + h) * dh;
                        let mut max = f32::NEG_INFINITY;
                        for (ki, sc) in scores[..last].iter_mut().enumerate() {
                            let k_off = (ki * nkv + kv_h) * dh;
                            let mut s = 0.0_f32;
                            for d in 0..dh { s += qf[q_off + d] * kf[k_off + d]; }
                            s *= scale;
                            *sc = s;
                            if s > max { max = s; }
                        }
                        let mut sum = 0.0_f32;
                        for s in scores[..last].iter_mut() { *s = (*s - max).exp(); sum += *s; }
                        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                        let o_off = (qi * nh + h) * dh;
                        for (ki, &w) in scores[..last].iter().enumerate() {
                            let w = w * inv;
                            let v_off = (ki * nkv + kv_h) * dh;
                            for d in 0..dh { o_text[o_off + d] += w * vf[v_off + d]; }
                        }
                    }
                }
                write_prefix(&out, &o_text);
                begin_batch();
            }
            out
        };
        lap!("text_attn");

        // 5. Output projection (GPU).
        let result = self.o_proj.forward(&out, n);
        lap!("o_proj");
        if prof {
            PROF_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    /// Fully causal self-attention on GPU. Returns `(attn_out [n, hidden],
    /// k_hl [nkv, n, dh], v_hl [nkv, n, dh])`.
    fn forward_causal_with_kv(
        &self,
        normed: &GpuTensor,
        n: usize,
        cos: &Buffer,
        sin: &Buffer,
    ) -> (GpuTensor, GpuTensor, GpuTensor) {
        let (nh, nkv, dh) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let scale = 1.0_f32 / (dh as f32).sqrt();

        let (q, k, v) = self.project_qkv_rope(normed, n, cos, sin);
        let q_hl = permute_lh_to_hl_f16_gpu(&q, 1, n, nh, dh);
        let k_hl = permute_lh_to_hl_f16_gpu(&k, 1, n, nkv, dh);
        let v_hl = permute_lh_to_hl_f16_gpu(&v, 1, n, nkv, dh);

        let mut o_hl = GpuTensor::new_f16(vec![nh * n * dh]);
        if !flash_attention_gqa_f16_gpu(
            &q_hl, &k_hl, &v_hl, &mut o_hl, 1, nh, nkv, n, n, n, dh, scale, AttentionMask::Causal,
        ) {
            // Fallback for unsupported head dims (e.g. dh = 16 in tiny unit tests).
            let mut kh = GpuTensor::new_f16(vec![nh * n * dh]);
            let mut vh = GpuTensor::new_f16(vec![nh * n * dh]);
            gqa_repeat_f16_gpu(&k_hl, &mut kh, nh / nkv, n * dh);
            gqa_repeat_f16_gpu(&v_hl, &mut vh, nh / nkv, n * dh);
            let (qf, kf, vf) = (q_hl.download_to_f32(), kh.download_to_f32(), vh.download_to_f32());
            let mut of = vec![0.0_f32; nh * n * dh];
            flash_attention_causal_metal(&qf, &kf, &vf, &mut of, 1, nh, n, n, dh, scale);
            o_hl = GpuTensor::upload_f32_as_f16(vec![nh * n * dh], &of);
            begin_batch();
        }
        let ctx = permute_hl_to_lh_f16_gpu(&o_hl, 1, n, nh, dh);
        let attn = self.o_proj.forward(&ctx, n);
        (attn, k_hl, v_hl)
    }

    /// Fully causal self-attention on GPU (`[n, hidden]`).
    pub fn forward_causal(
        &self,
        normed: &GpuTensor,
        n: usize,
        cos: &Buffer,
        sin: &Buffer,
    ) -> GpuTensor {
        self.forward_causal_with_kv(normed, n, cos, sin).0
    }

    /// Bidirectional suffix self-attention attending to cached prefix K/V
    /// (`[nkv, prefix_len, dh]`) concatenated with suffix K/V (`[nkv, n_suf, dh]`).
    pub fn forward_with_kv_cache(
        &self,
        normed: &GpuTensor,
        n_suf: usize,
        cos_suf: &Buffer,
        sin_suf: &Buffer,
        prefix_kv: Option<(&HiDreamLayerKv, usize)>,
    ) -> GpuTensor {
        let (nh, nkv, dh) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let scale = 1.0_f32 / (dh as f32).sqrt();

        let (q, k, v) = self.project_qkv_rope(normed, n_suf, cos_suf, sin_suf);
        let q_hl = permute_lh_to_hl_f16_gpu(&q, 1, n_suf, nh, dh);
        let k_suf_hl = permute_lh_to_hl_f16_gpu(&k, 1, n_suf, nkv, dh);
        let v_suf_hl = permute_lh_to_hl_f16_gpu(&v, 1, n_suf, nkv, dh);

        let (k_full, v_full, l_kv) = if let Some((kv, prefix_len)) = prefix_kv {
            let kf = concat_seq_hl_f16_gpu(&kv.k_hl, &k_suf_hl, nkv, prefix_len, n_suf, dh);
            let vf = concat_seq_hl_f16_gpu(&kv.v_hl, &v_suf_hl, nkv, prefix_len, n_suf, dh);
            (kf, vf, prefix_len + n_suf)
        } else {
            (k_suf_hl, v_suf_hl, n_suf)
        };

        let mut o_hl = GpuTensor::new_f16(vec![nh * n_suf * dh]);
        if !flash_attention_gqa_f16_gpu(
            &q_hl,
            &k_full,
            &v_full,
            &mut o_hl,
            1,
            nh,
            nkv,
            n_suf,
            l_kv,
            l_kv,
            dh,
            scale,
            AttentionMask::None,
        ) {
            // Fallback for tiny test head_dims (e.g. dh = 16).
            let mut k_rep = GpuTensor::new_f16(vec![nh * l_kv * dh]);
            let mut v_rep = GpuTensor::new_f16(vec![nh * l_kv * dh]);
            gqa_repeat_f16_gpu(&k_full, &mut k_rep, nh / nkv, l_kv * dh);
            gqa_repeat_f16_gpu(&v_full, &mut v_rep, nh / nkv, l_kv * dh);
            flash_attention_best_f16_gpu(&q_hl, &k_rep, &v_rep, &mut o_hl, 1, nh, n_suf, l_kv, dh, scale);
        }
        let ctx = permute_hl_to_lh_f16_gpu(&o_hl, 1, n_suf, nh, dh);
        self.o_proj.forward(&ctx, n_suf)
    }
}

/// GPU SwiGLU MLP with fused `gate_up_proj` (`[2 * intermediate, hidden]`) +
/// single-pass `swiglu_split_f16_gpu`.
pub struct GpuMlp {
    pub gate_up_proj: GpuLinear,
    pub down_proj: GpuLinear,
    pub intermediate: usize,
}

impl GpuMlp {
    pub fn from_cpu(m: &Mlp) -> Self {
        Self {
            gate_up_proj: GpuLinear::from_cpu_concat(&[&m.gate_proj, &m.up_proj]),
            down_proj: GpuLinear::from_cpu(&m.down_proj),
            intermediate: m.gate_proj.out_features,
        }
    }

    pub fn load(comp: &ComponentTensors, prefix: &str, hidden: usize, inter: usize) -> Result<Self> {
        let g_p = format!("{prefix}.gate_proj");
        let u_p = format!("{prefix}.up_proj");
        Ok(Self {
            gate_up_proj: GpuLinear::load_concat(
                comp,
                &[(&g_p, inter), (&u_p, inter)],
                hidden,
                false,
            )?,
            down_proj: GpuLinear::load(comp, &format!("{prefix}.down_proj"), inter, hidden, false)?,
            intermediate: inter,
        })
    }

    /// SwiGLU, fully GPU-resident: `down(silu(gate(x)) * up(x))` with fused
    /// `gate_up_proj` + `swiglu_split_f16_gpu`. Only `down_proj` scopes
    /// `scoped_f32_sgemm(true)` so `gate_up_proj` uses the faster half-MMA path.
    pub fn forward(&self, x: &GpuTensor, n: usize) -> GpuTensor {
        let gu = self.gate_up_proj.forward(x, n); // [n, 2 * inter]
        let act = swiglu_split_f16_gpu(&gu, n, self.intermediate); // [n, inter]
        // Qwen3-VL's SwiGLU activations can exceed IEEE-f16 max (65504); use
        // full-range f32-MMA GEMM for down_proj only.
        let _f32 = scoped_f32_sgemm(true);
        self.down_proj.forward(&act, n) // [n, hidden]
    }
}

/// GPU decoder layer — fully GPU-resident (out-of-place RMSNorm, attention,
/// MLP, residuals all on-GPU; no per-op downloads or `clone_data()` copies).
pub struct GpuDecoderLayer {
    pub input_ln_buf: Buffer,
    pub post_ln_buf: Buffer,
    pub rms_eps: f32,
    pub hidden: usize,
    pub self_attn: GpuAttention,
    pub mlp: GpuMlp,
}

impl GpuDecoderLayer {
    pub fn from_cpu(l: &DecoderLayer) -> Self {
        Self {
            input_ln_buf: upload_f32_as_f16_buffer(&l.input_layernorm.weight),
            post_ln_buf: upload_f32_as_f16_buffer(&l.post_attention_layernorm.weight),
            rms_eps: l.input_layernorm.eps,
            hidden: l.input_layernorm.weight.len(),
            self_attn: GpuAttention::from_cpu(&l.self_attn),
            mlp: GpuMlp::from_cpu(&l.mlp),
        }
    }

    pub fn load(comp: &ComponentTensors, prefix: &str, cfg: &TextConfig) -> Result<Self> {
        let iln = comp.get_f32(&format!("{prefix}.input_layernorm.weight"))?;
        let pln = comp.get_f32(&format!("{prefix}.post_attention_layernorm.weight"))?;
        Ok(Self {
            input_ln_buf: upload_f32_as_f16_buffer(&iln),
            post_ln_buf: upload_f32_as_f16_buffer(&pln),
            rms_eps: cfg.rms_norm_eps,
            hidden: cfg.hidden_size,
            self_attn: GpuAttention::load(comp, &format!("{prefix}.self_attn"), cfg)?,
            mlp: GpuMlp::load(comp, &format!("{prefix}.mlp"), cfg.hidden_size, cfg.intermediate_size)?,
        })
    }

    /// `hidden`: GPU tensor [n, hidden], updated in place (residual stream).
    pub fn forward(&self, hidden: &mut GpuTensor, n: usize, cos: &Buffer, sin: &Buffer, txt_len: usize) {
        begin_batch();
        let normed = rms_norm_f16_gpu_out(hidden, &self.input_ln_buf, n, self.hidden, self.rms_eps);
        let attn = self.self_attn.forward(&normed, n, cos, sin, txt_len);
        eadd_f16_gpu(hidden, &attn);
        let normed2 = rms_norm_f16_gpu_out(hidden, &self.post_ln_buf, n, self.hidden, self.rms_eps);
        let mlp = self.mlp.forward(&normed2, n);
        eadd_f16_gpu(hidden, &mlp);
    }

    /// Fully causal decoder layer (`hidden`: `[n, hidden]` updated in place).
    /// Used by Krea 2's Qwen3-VL text encoder.
    pub fn forward_causal(&self, hidden: &mut GpuTensor, n: usize, cos: &Buffer, sin: &Buffer) {
        begin_batch();
        let normed = rms_norm_f16_gpu_out(hidden, &self.input_ln_buf, n, self.hidden, self.rms_eps);
        let attn = self.self_attn.forward_causal(&normed, n, cos, sin);
        eadd_f16_gpu(hidden, &attn);
        let normed2 = rms_norm_f16_gpu_out(hidden, &self.post_ln_buf, n, self.hidden, self.rms_eps);
        let mlp = self.mlp.forward(&normed2, n);
        eadd_f16_gpu(hidden, &mlp);
    }

    /// Causal prefix prefill: updates `hidden` `[n, hidden]` in place and
    /// returns the non-pooled cached `(k_hl, v_hl)` (`[nkv, n, dh]`).
    pub fn forward_prefill_causal(
        &self,
        hidden: &mut GpuTensor,
        n: usize,
        cos: &Buffer,
        sin: &Buffer,
    ) -> HiDreamLayerKv {
        begin_batch();
        let normed = rms_norm_f16_gpu_out(hidden, &self.input_ln_buf, n, self.hidden, self.rms_eps);
        let (attn, k_hl, v_hl) = self.self_attn.forward_causal_with_kv(&normed, n, cos, sin);
        eadd_f16_gpu(hidden, &attn);
        let normed2 = rms_norm_f16_gpu_out(hidden, &self.post_ln_buf, n, self.hidden, self.rms_eps);
        let mlp = self.mlp.forward(&normed2, n);
        eadd_f16_gpu(hidden, &mlp);
        let shape = k_hl.shape.clone();
        let dtype = k_hl.dtype;
        HiDreamLayerKv {
            k_hl: GpuTensor::from_buffer(k_hl.into_buffer(), shape.clone(), dtype),
            v_hl: GpuTensor::from_buffer(v_hl.into_buffer(), shape, dtype),
        }
    }

    /// Suffix decode step with cached prefix K/V (`hidden`: `[n_suf, hidden]`
    /// updated in place).
    pub fn forward_with_kv_cache(
        &self,
        hidden: &mut GpuTensor,
        n_suf: usize,
        cos_suf: &Buffer,
        sin_suf: &Buffer,
        prefix_kv: Option<(&HiDreamLayerKv, usize)>,
    ) {
        begin_batch();
        let normed = rms_norm_f16_gpu_out(hidden, &self.input_ln_buf, n_suf, self.hidden, self.rms_eps);
        let attn = self.self_attn.forward_with_kv_cache(&normed, n_suf, cos_suf, sin_suf, prefix_kv);
        eadd_f16_gpu(hidden, &attn);
        let normed2 = rms_norm_f16_gpu_out(hidden, &self.post_ln_buf, n_suf, self.hidden, self.rms_eps);
        let mlp = self.mlp.forward(&normed2, n_suf);
        eadd_f16_gpu(hidden, &mlp);
    }
}

/// GPU bottleneck patch embed (`x_embedder`): two GPU matmuls.
pub struct GpuPatchEmbed {
    pub proj1: GpuLinear,
    pub proj2: GpuLinear,
}

impl GpuPatchEmbed {
    pub fn from_cpu(p: &super::layers::BottleneckPatchEmbed) -> Self {
        Self { proj1: GpuLinear::from_cpu(&p.proj1), proj2: GpuLinear::from_cpu(&p.proj2) }
    }

    pub fn load(comp: &ComponentTensors, prefix: &str, patch_dim: usize, bottleneck: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            proj1: GpuLinear::load(comp, &format!("{prefix}.proj1"), patch_dim, bottleneck, false)?,
            proj2: GpuLinear::load(comp, &format!("{prefix}.proj2"), bottleneck, hidden, true)?,
        })
    }

    /// GPU-resident patch embed on an already-uploaded `[n, PATCH_DIM]` tensor.
    pub fn forward_gpu_tensor(&self, zg: &GpuTensor, n: usize) -> GpuTensor {
        let mid = self.proj1.forward(zg, n);
        self.proj2.forward(&mid, n)
    }

    /// `z`: [n, PATCH_DIM] → GPU tensor `[n, hidden]` (no CPU roundtrip).
    pub fn forward_gpu(&self, z: &[f32], n: usize) -> GpuTensor {
        let zg = GpuTensor::upload_f32_as_f16(vec![n, self.proj1.in_features], z);
        self.forward_gpu_tensor(&zg, n)
    }

    /// `z`: [n, PATCH_DIM] → [n, hidden] (CPU in/out, matmuls on GPU).
    pub fn forward(&self, z: &[f32], n: usize) -> Vec<f32> {
        self.forward_gpu(z, n).download_to_f32()
    }
}

/// Full GPU HiDream-O1 model: the 36 decoder layers + patch embed + final
/// unembed run on the GPU; token embedding lookup, the timestep embedder, and
/// the final RMSNorm (all negligible) stay on the CPU.
pub struct GpuHiDreamModel {
    pub cfg: super::config::HiDreamConfig,
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<GpuDecoderLayer>,
    pub norm_buf: Buffer,
    pub rms_eps: f32,
    pub x_embedder: GpuPatchEmbed,
    pub t_embedder1: super::layers::TimestepEmbedder,
    pub final_layer2: GpuLinear,
}

impl GpuHiDreamModel {
    pub fn from_cpu(m: &super::model::HiDreamModel) -> Self {
        Self {
            cfg: m.cfg.clone(),
            embed_tokens: m.embed_tokens.clone(),
            layers: m.layers.iter().map(GpuDecoderLayer::from_cpu).collect(),
            norm_buf: upload_f32_as_f16_buffer(&m.norm.weight),
            rms_eps: m.norm.eps,
            x_embedder: GpuPatchEmbed::from_cpu(&m.x_embedder),
            t_embedder1: super::layers::TimestepEmbedder {
                lin1: clone_linear(&m.t_embedder1.lin1),
                lin2: clone_linear(&m.t_embedder1.lin2),
                freq_size: m.t_embedder1.freq_size,
            },
            final_layer2: GpuLinear::from_cpu(&m.final_layer2.linear),
        }
    }

    /// Load the full 8B model directly into GPU bf16 buffers from a HiDream-O1
    /// HuggingFace directory (sharded safetensors). The token embedding,
    /// timestep MLP, and final norm stay on the CPU (negligible).
    pub fn load(cfg: super::config::HiDreamConfig, comp: &ComponentTensors) -> Result<Self> {
        use super::config::{FREQ_EMBED_SIZE, PATCH_DIM};
        let tc = &cfg.text_config;
        let hidden = tc.hidden_size;
        let lm = "model.language_model";

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            layers.push(GpuDecoderLayer::load(comp, &format!("{lm}.layers.{i}"), tc)?);
        }
        let norm_w = comp.get_f32(&format!("{lm}.norm.weight"))?;

        // CPU-side small modules: token embedding + timestep MLP.
        let embed_tokens = comp.get_f32(&format!("{lm}.embed_tokens.weight"))?;
        let mut t_embedder1 = super::layers::TimestepEmbedder::new(FREQ_EMBED_SIZE, hidden);
        t_embedder1.lin1.load(comp, "model.t_embedder1.mlp.0")?;
        t_embedder1.lin2.load(comp, "model.t_embedder1.mlp.2")?;

        let bottleneck = hidden / 4;
        let x_embedder = GpuPatchEmbed::load(comp, "model.x_embedder", PATCH_DIM, bottleneck, hidden)?;
        let final_layer2 = GpuLinear::load(comp, "model.final_layer2.linear", hidden, PATCH_DIM, true)?;

        Ok(Self {
            norm_buf: upload_f32_as_f16_buffer(&norm_w),
            rms_eps: tc.rms_norm_eps,
            cfg,
            embed_tokens,
            layers,
            x_embedder,
            t_embedder1,
            final_layer2,
        })
    }

    fn hidden(&self) -> usize {
        self.cfg.text_config.hidden_size
    }

    /// Precompute per-prompt GPU state for text-to-image denoising:
    ///   - Causal prefix KV cache (`0..prefix_len`, where `prefix_len = txt_len - 1`).
    ///   - Cached suffix RoPE buffers (`[suffix_len, head_dim]`).
    pub fn prepare_t2i(
        &self,
        txt_ids: &[u32],
        img_h: usize,
        img_w: usize,
    ) -> HiDreamPreparedT2i {
        use super::config::TMS_TOKEN_ID;
        let hidden = self.hidden();
        let txt_len = txt_ids.len();
        let image_len = img_h * img_w;
        let seq = txt_len + image_len;

        let prefix_len = txt_len.saturating_sub(1);
        let suffix_txt_len = txt_len - prefix_len;
        let suffix_len = suffix_txt_len + image_len;
        let last_txt_id = if suffix_txt_len == 1 { Some(txt_ids[prefix_len]) } else { None };
        debug_assert!(
            !txt_ids[..prefix_len].contains(&TMS_TOKEN_ID),
            "TMS token must be the last text token for prefix KV caching"
        );

        let position_ids = super::model::build_position_ids_t2i(txt_len, img_h, img_w);
        let tc = &self.cfg.text_config;
        let dh = tc.head_dim();
        let rope = mrope::build_tables(&position_ids, seq, dh, tc.rope_theta, &tc.mrope_section());
        let suffix_cos_buf = upload_f32_as_f16_buffer(&rope.cos[prefix_len * dh..]);
        let suffix_sin_buf = upload_f32_as_f16_buffer(&rope.sin[prefix_len * dh..]);

        let kv_cache = if prefix_len > 0 {
            let mut pre_states = vec![0.0_f32; prefix_len * hidden];
            for (i, &id) in txt_ids[..prefix_len].iter().enumerate() {
                let off = id as usize * hidden;
                pre_states[i * hidden..(i + 1) * hidden]
                    .copy_from_slice(&self.embed_tokens[off..off + hidden]);
            }
            let pre_cos_buf = upload_f32_as_f16_buffer(&rope.cos[..prefix_len * dh]);
            let pre_sin_buf = upload_f32_as_f16_buffer(&rope.sin[..prefix_len * dh]);
            let mut hg = GpuTensor::upload_f32_as_f16(vec![prefix_len, hidden], &pre_states);

            begin_batch();
            let mut layer_kvs = Vec::with_capacity(self.layers.len());
            for layer in &self.layers {
                layer_kvs.push(layer.forward_prefill_causal(&mut hg, prefix_len, &pre_cos_buf, &pre_sin_buf));
            }
            crate::metal_backend::flush();
            HiDreamKvCache { prefix_len, layers: layer_kvs }
        } else {
            HiDreamKvCache { prefix_len: 0, layers: Vec::new() }
        };

        HiDreamPreparedT2i {
            kv_cache,
            prefix_len,
            suffix_txt_len,
            suffix_len,
            image_len,
            last_txt_id,
            suffix_cos_buf,
            suffix_sin_buf,
        }
    }

    /// GPU text-to-image forward using precomputed [`HiDreamPreparedT2i`] state.
    /// Returns predicted x₀ patches `[image_len, PATCH_DIM]`.
    pub fn forward_t2i_prepared(
        &self,
        prep: &HiDreamPreparedT2i,
        img_patches: &[f32],
        t: f32,
    ) -> Vec<f32> {
        use super::config::{PATCH_DIM, TMS_TOKEN_ID};
        let hidden = self.hidden();
        debug_assert_eq!(img_patches.len(), prep.image_len * PATCH_DIM);

        let tms_gpu = prep.last_txt_id.map(|last_id| {
            if last_id == TMS_TOKEN_ID {
                let t_emb = self.t_embedder1.forward(t);
                GpuTensor::upload_f32_as_f16(vec![1, hidden], &t_emb)
            } else {
                let off = last_id as usize * hidden;
                GpuTensor::upload_f32_as_f16(vec![1, hidden], &self.embed_tokens[off..off + hidden])
            }
        });
        let z_gpu = GpuTensor::upload_f32_as_f16(vec![prep.image_len, PATCH_DIM], img_patches);

        begin_batch();
        let v_emb_gpu = self.x_embedder.forward_gpu_tensor(&z_gpu, prep.image_len);
        let mut hg = GpuTensor::new_f16(vec![prep.suffix_len, hidden]);
        if let Some(ref tg) = tms_gpu {
            blit_copy_f16(&tg.buffer, 0, &hg.buffer, 0, hidden);
        }
        blit_copy_f16(
            &v_emb_gpu.buffer,
            0,
            &hg.buffer,
            prep.suffix_txt_len * hidden,
            prep.image_len * hidden,
        );

        for (li, layer) in self.layers.iter().enumerate() {
            let prefix_kv = if prep.prefix_len > 0 {
                Some((&prep.kv_cache.layers[li], prep.prefix_len))
            } else {
                None
            };
            layer.forward_with_kv_cache(
                &mut hg,
                prep.suffix_len,
                &prep.suffix_cos_buf,
                &prep.suffix_sin_buf,
                prefix_kv,
            );
        }

        // Slice image positions directly on GPU → final RMSNorm → final_layer2 → download once.
        let mut ig = GpuTensor::new_f16(vec![prep.image_len, hidden]);
        blit_copy_f16(&hg.buffer, prep.suffix_txt_len * hidden, &ig.buffer, 0, prep.image_len * hidden);
        rms_norm_f16_gpu(&mut ig, &self.norm_buf, prep.image_len, hidden, self.rms_eps);
        let _f32 = scoped_f32_sgemm(true);
        let out = self.final_layer2.forward(&ig, prep.image_len).download_to_f32();
        debug_assert_eq!(out.len(), prep.image_len * PATCH_DIM);
        out
    }

    /// GPU text-to-image forward. Returns predicted x₀ patches [image_len, PATCH_DIM].
    /// Mirrors [`super::model::HiDreamModel::forward_t2i`] exactly.
    pub fn forward_t2i(
        &self,
        text_ids: &[u32],
        z: &[f32],
        timestep: f32,
        h_patches: usize,
        w_patches: usize,
    ) -> Vec<f32> {
        use super::config::{PATCH_DIM, TMS_TOKEN_ID};
        let hidden = self.hidden();
        let txt_len = text_ids.len();
        let image_len = h_patches * w_patches;
        let seq = txt_len + image_len;

        // Assemble text prefix on CPU; upload inputs before opening the GPU batch.
        let mut txt_states = vec![0.0_f32; txt_len * hidden];
        for (i, &id) in text_ids.iter().enumerate() {
            let off = id as usize * hidden;
            txt_states[i * hidden..(i + 1) * hidden].copy_from_slice(&self.embed_tokens[off..off + hidden]);
        }
        let t_emb = self.t_embedder1.forward(timestep);
        for (i, &id) in text_ids.iter().enumerate() {
            if id == TMS_TOKEN_ID {
                txt_states[i * hidden..(i + 1) * hidden].copy_from_slice(&t_emb);
            }
        }
        let txt_gpu = GpuTensor::upload_f32_as_f16(vec![txt_len, hidden], &txt_states);
        let z_gpu = GpuTensor::upload_f32_as_f16(vec![image_len, PATCH_DIM], z);

        // RoPE tables → GPU buffers.
        let position_ids = super::model::build_position_ids_t2i(txt_len, h_patches, w_patches);
        let tc = &self.cfg.text_config;
        let rope = mrope::build_tables(&position_ids, seq, tc.head_dim(), tc.rope_theta, &tc.mrope_section());
        let cos_buf = upload_f32_as_f16_buffer(&rope.cos);
        let sin_buf = upload_f32_as_f16_buffer(&rope.sin);

        begin_batch();
        let v_emb_gpu = self.x_embedder.forward_gpu_tensor(&z_gpu, image_len);
        let mut hg = GpuTensor::new_f16(vec![seq, hidden]);
        blit_copy_f16(&txt_gpu.buffer, 0, &hg.buffer, 0, txt_len * hidden);
        blit_copy_f16(&v_emb_gpu.buffer, 0, &hg.buffer, txt_len * hidden, image_len * hidden);
        for layer in &self.layers {
            layer.forward(&mut hg, seq, &cos_buf, &sin_buf, txt_len);
        }

        // Slice image positions directly on GPU → final RMSNorm → final_layer2 → download once.
        let mut ig = GpuTensor::new_f16(vec![image_len, hidden]);
        blit_copy_f16(&hg.buffer, txt_len * hidden, &ig.buffer, 0, image_len * hidden);
        rms_norm_f16_gpu(&mut ig, &self.norm_buf, image_len, hidden, self.rms_eps);
        let _f32 = scoped_f32_sgemm(true);
        let out = self.final_layer2.forward(&ig, image_len).download_to_f32();
        debug_assert_eq!(out.len(), image_len * PATCH_DIM);
        out
    }

    /// Precompute per-prompt GPU state for reference-image editing:
    ///   - Causal prefix KV cache (`0..prefix_len`, with VLM vision embeddings
    ///     scattered and DeepStack features injected after the early layers).
    ///   - Pre-embedded clean reference patches `[ref_len, hidden]` on GPU.
    ///   - Cached suffix RoPE buffers `[suffix_len, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_ref(
        &self,
        text_ids: &[u32],
        vision_embeds: &[f32],
        deepstack: &[Vec<f32>],
        ref_patches: &[f32],
        tgt_len: usize,
        positions: &[i64],
        image_token_id: u32,
        tms_token_id: u32,
    ) -> HiDreamPreparedRef {
        use super::config::PATCH_DIM;
        let hidden = self.hidden();
        let txt_len = text_ids.len();
        let ref_len = ref_patches.len() / PATCH_DIM;
        debug_assert_eq!(ref_patches.len(), ref_len * PATCH_DIM);
        let gen_len = tgt_len + ref_len;
        let seq = txt_len + gen_len;
        debug_assert_eq!(positions.len(), 3 * seq);

        let prefix_len = txt_len.saturating_sub(1);
        let suffix_txt_len = txt_len - prefix_len;
        let suffix_len = suffix_txt_len + gen_len;
        let last_txt_id = if suffix_txt_len == 1 { Some(text_ids[prefix_len]) } else { None };
        debug_assert!(
            !text_ids[..prefix_len].contains(&tms_token_id),
            "TMS token must be the last text token for prefix KV caching"
        );
        debug_assert!(
            last_txt_id != Some(image_token_id),
            "VLM image token cannot be the last text token"
        );

        let tc = &self.cfg.text_config;
        let dh = tc.head_dim();
        let rope = mrope::build_tables(positions, seq, dh, tc.rope_theta, &tc.mrope_section());
        let suffix_cos_buf = upload_f32_as_f16_buffer(&rope.cos[prefix_len * dh..]);
        let suffix_sin_buf = upload_f32_as_f16_buffer(&rope.sin[prefix_len * dh..]);

        // Upload clean reference patches and prefix states before opening the GPU batch.
        let ref_in = if ref_len > 0 {
            Some(GpuTensor::upload_f32_as_f16(vec![ref_len, PATCH_DIM], ref_patches))
        } else {
            None
        };

        let prefix_inputs = if prefix_len > 0 {
            let mut pre_states = vec![0.0_f32; prefix_len * hidden];
            let mut vlm_positions = Vec::new();
            let mut vlm_idx = 0usize;
            for (i, &id) in text_ids[..prefix_len].iter().enumerate() {
                let dst = &mut pre_states[i * hidden..(i + 1) * hidden];
                if id == image_token_id {
                    dst.copy_from_slice(&vision_embeds[vlm_idx * hidden..(vlm_idx + 1) * hidden]);
                    vlm_positions.push(i);
                    vlm_idx += 1;
                } else {
                    let off = id as usize * hidden;
                    dst.copy_from_slice(&self.embed_tokens[off..off + hidden]);
                }
            }
            let pre_cos_buf = upload_f32_as_f16_buffer(&rope.cos[..prefix_len * dh]);
            let pre_sin_buf = upload_f32_as_f16_buffer(&rope.sin[..prefix_len * dh]);
            let ds_bufs: Vec<Buffer> = deepstack
                .iter()
                .map(|ds| upload_f32_as_f16_buffer(ds))
                .collect();
            let hg = GpuTensor::upload_f32_as_f16(vec![prefix_len, hidden], &pre_states);
            Some((hg, pre_cos_buf, pre_sin_buf, ds_bufs, vlm_positions))
        } else {
            None
        };

        begin_batch();
        let ref_emb_gpu = ref_in.map(|ri| {
            let emb = self.x_embedder.forward_gpu_tensor(&ri, ref_len);
            let shape = emb.shape.clone();
            let dtype = emb.dtype;
            GpuTensor::from_buffer(emb.into_buffer(), shape, dtype)
        });

        let kv_cache = if let Some((mut hg, pre_cos_buf, pre_sin_buf, ds_bufs, vlm_positions)) =
            prefix_inputs
        {
            let mut layer_kvs = Vec::with_capacity(self.layers.len());
            for (li, layer) in self.layers.iter().enumerate() {
                layer_kvs.push(layer.forward_prefill_causal(
                    &mut hg,
                    prefix_len,
                    &pre_cos_buf,
                    &pre_sin_buf,
                ));
                if li < ds_bufs.len() && !vlm_positions.is_empty() {
                    inject_deepstack_runs(&hg.buffer, &ds_bufs[li], &vlm_positions, hidden);
                }
            }
            HiDreamKvCache { prefix_len, layers: layer_kvs }
        } else {
            HiDreamKvCache { prefix_len: 0, layers: Vec::new() }
        };

        // Ensure cached KV and ref_emb buffers are materialized before returning.
        crate::metal_backend::flush();

        HiDreamPreparedRef {
            kv_cache,
            prefix_len,
            suffix_txt_len,
            suffix_len,
            tgt_len,
            ref_len,
            last_txt_id,
            tms_token_id,
            ref_emb_gpu,
            suffix_cos_buf,
            suffix_sin_buf,
        }
    }

    /// Reference-editing forward using precomputed [`HiDreamPreparedRef`] state.
    /// Only embeds the noisy target patches `z_target` `[tgt_len, PATCH_DIM]`
    /// and runs the decoder over the suffix (`<tms> + target + ref`) attending
    /// to the cached prefix KV.
    pub fn forward_ref_prepared(
        &self,
        prep: &HiDreamPreparedRef,
        z_target: &[f32],
        timestep: f32,
    ) -> Vec<f32> {
        use super::config::PATCH_DIM;
        let hidden = self.hidden();
        debug_assert_eq!(z_target.len(), prep.tgt_len * PATCH_DIM);

        let tms_gpu = prep.last_txt_id.map(|last_id| {
            if last_id == prep.tms_token_id {
                let t_emb = self.t_embedder1.forward(timestep);
                GpuTensor::upload_f32_as_f16(vec![1, hidden], &t_emb)
            } else {
                let off = last_id as usize * hidden;
                GpuTensor::upload_f32_as_f16(vec![1, hidden], &self.embed_tokens[off..off + hidden])
            }
        });
        let z_gpu = GpuTensor::upload_f32_as_f16(vec![prep.tgt_len, PATCH_DIM], z_target);

        begin_batch();
        let tgt_emb_gpu = self.x_embedder.forward_gpu_tensor(&z_gpu, prep.tgt_len);
        let mut hg = GpuTensor::new_f16(vec![prep.suffix_len, hidden]);
        if let Some(ref tg) = tms_gpu {
            blit_copy_f16(&tg.buffer, 0, &hg.buffer, 0, hidden);
        }
        blit_copy_f16(
            &tgt_emb_gpu.buffer,
            0,
            &hg.buffer,
            prep.suffix_txt_len * hidden,
            prep.tgt_len * hidden,
        );
        if let Some(ref ref_emb) = prep.ref_emb_gpu {
            blit_copy_f16(
                &ref_emb.buffer,
                0,
                &hg.buffer,
                (prep.suffix_txt_len + prep.tgt_len) * hidden,
                prep.ref_len * hidden,
            );
        }

        for (li, layer) in self.layers.iter().enumerate() {
            let prefix_kv = if prep.prefix_len > 0 {
                Some((&prep.kv_cache.layers[li], prep.prefix_len))
            } else {
                None
            };
            layer.forward_with_kv_cache(
                &mut hg,
                prep.suffix_len,
                &prep.suffix_cos_buf,
                &prep.suffix_sin_buf,
                prefix_kv,
            );
        }

        // Unembed at target positions on GPU → single download.
        let mut ig = GpuTensor::new_f16(vec![prep.tgt_len, hidden]);
        blit_copy_f16(&hg.buffer, prep.suffix_txt_len * hidden, &ig.buffer, 0, prep.tgt_len * hidden);
        rms_norm_f16_gpu(&mut ig, &self.norm_buf, prep.tgt_len, hidden, self.rms_eps);
        let _f32 = scoped_f32_sgemm(true);
        let out = self.final_layer2.forward(&ig, prep.tgt_len).download_to_f32();
        debug_assert_eq!(out.len(), prep.tgt_len * PATCH_DIM);
        out
    }

    /// Reference-editing forward (GPU-resident). Mirrors [`super::model::HiDreamModel::forward_ref`]
    /// — the CPU oracle validated at `cos=1.0` — on the GPU layer stack. The
    /// caller supplies the vision encoder's precomputed `vision_embeds` +
    /// `deepstack`; this scatters them at the image-token placeholders, runs the
    /// decoder with the same `txt_len`-based hybrid mask as t2i (VLM-image tokens
    /// are causal text, `<tms>` + target + ref are bidirectional), injects the
    /// DeepStack features after the first 3 layers, and unembeds at the target
    /// positions. Returns x₀ for the target `[tgt_len, PATCH_DIM]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ref(
        &self,
        text_ids: &[u32],
        vision_embeds: &[f32],
        deepstack: &[Vec<f32>],
        vinputs: &[f32],
        gen_len: usize,
        tgt_len: usize,
        positions: &[i64],
        timestep: f32,
        image_token_id: u32,
        tms_token_id: u32,
    ) -> Vec<f32> {
        use super::config::PATCH_DIM;
        let hidden = self.hidden();
        let txt_len = text_ids.len();
        let seq = txt_len + gen_len;

        let mut txt_states = vec![0.0_f32; txt_len * hidden];
        let t_emb = self.t_embedder1.forward(timestep);
        let mut vlm_positions = Vec::new();
        let mut vlm_idx = 0usize;
        for (i, &id) in text_ids.iter().enumerate() {
            let dst = &mut txt_states[i * hidden..(i + 1) * hidden];
            if id == image_token_id {
                dst.copy_from_slice(&vision_embeds[vlm_idx * hidden..(vlm_idx + 1) * hidden]);
                vlm_positions.push(i);
                vlm_idx += 1;
            } else if id == tms_token_id {
                dst.copy_from_slice(&t_emb);
            } else {
                let off = id as usize * hidden;
                dst.copy_from_slice(&self.embed_tokens[off..off + hidden]);
            }
        }
        let txt_gpu = GpuTensor::upload_f32_as_f16(vec![txt_len, hidden], &txt_states);
        let v_in_gpu = GpuTensor::upload_f32_as_f16(vec![gen_len, PATCH_DIM], vinputs);

        let tc = &self.cfg.text_config;
        let rope = mrope::build_tables(positions, seq, tc.head_dim(), tc.rope_theta, &tc.mrope_section());
        let cos_buf = upload_f32_as_f16_buffer(&rope.cos);
        let sin_buf = upload_f32_as_f16_buffer(&rope.sin);

        // Pre-upload DeepStack tensors before opening the batch so injection
        // runs on GPU via `add_shifted_f16_gpu` (zero full-tensor CPU roundtrips).
        let ds_bufs: Vec<Buffer> = deepstack
            .iter()
            .map(|ds| upload_f32_as_f16_buffer(ds))
            .collect();

        begin_batch();
        let v_emb_gpu = self.x_embedder.forward_gpu_tensor(&v_in_gpu, gen_len);
        let mut hg = GpuTensor::new_f16(vec![seq, hidden]);
        blit_copy_f16(&txt_gpu.buffer, 0, &hg.buffer, 0, txt_len * hidden);
        blit_copy_f16(&v_emb_gpu.buffer, 0, &hg.buffer, txt_len * hidden, gen_len * hidden);
        for (li, layer) in self.layers.iter().enumerate() {
            layer.forward(&mut hg, seq, &cos_buf, &sin_buf, txt_len);
            if li < ds_bufs.len() && !vlm_positions.is_empty() {
                inject_deepstack_runs(&hg.buffer, &ds_bufs[li], &vlm_positions, hidden);
            }
        }

        // Unembed at target positions on GPU → single download.
        let mut ig = GpuTensor::new_f16(vec![tgt_len, hidden]);
        blit_copy_f16(&hg.buffer, txt_len * hidden, &ig.buffer, 0, tgt_len * hidden);
        rms_norm_f16_gpu(&mut ig, &self.norm_buf, tgt_len, hidden, self.rms_eps);
        let _f32 = scoped_f32_sgemm(true);
        let out = self.final_layer2.forward(&ig, tgt_len).download_to_f32();
        debug_assert_eq!(out.len(), tgt_len * PATCH_DIM);
        out
    }
}

/// Coalesce contiguous runs of VLM image positions and add DeepStack features
/// into `hg_buf` on GPU.
fn inject_deepstack_runs(
    hg_buf: &Buffer,
    ds_buf: &Buffer,
    vlm_positions: &[usize],
    hidden: usize,
) {
    let mut run_start = 0usize;
    while run_start < vlm_positions.len() {
        let mut run_end = run_start + 1;
        while run_end < vlm_positions.len()
            && vlm_positions[run_end] == vlm_positions[run_end - 1] + 1
        {
            run_end += 1;
        }
        let count = run_end - run_start;
        add_shifted_f16_gpu(
            hg_buf,
            vlm_positions[run_start] * hidden,
            ds_buf,
            run_start * hidden,
            count * hidden,
            GpuDtype::F16,
        );
        run_start = run_end;
    }
}

fn clone_linear(l: &Linear) -> Linear {
    Linear {
        weight: l.weight.clone(),
        bias: l.bias.clone(),
        in_features: l.in_features,
        out_features: l.out_features,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hidream::config::{RopeScaling, TextConfig};
    use crate::hidream::layers::Linear;
    use crate::hidream::model::{Attention, DecoderLayer, Mlp};
    use crate::metal_backend::{upload_f32_as_f16_buffer, GpuTensor};

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0;
        let mut na = 0.0;
        let mut nb = 0.0;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn tiny_cfg() -> TextConfig {
        // head_dim 16 (closer to the real 128 → more averaging) so the bf16
        // SDPA vs f32-CPU gap reflects precision, not a tiny-dim artifact.
        TextConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            vocab_size: 152000, // must cover TMS_TOKEN_ID (151673)
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            attention_bias: false,
            rope_scaling: Some(RopeScaling { mrope_section: Some(vec![4, 2, 2]), rope_type: None }),
            max_position_embeddings: 4096,
        }
    }

    fn fast_attn_cfg() -> TextConfig {
        // head_dim 32 hits `flash_attention_gqa_f16_gpu` (fast native GQA path),
        // and larger dims + M > 8 hit native hardware-MMA GEMM kernels.
        TextConfig {
            hidden_size: 128,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            intermediate_size: 256,
            vocab_size: 152000,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            attention_bias: false,
            rope_scaling: Some(RopeScaling { mrope_section: Some(vec![8, 4, 4]), rope_type: None }),
            max_position_embeddings: 4096,
        }
    }

    fn build_test_model(tc: TextConfig) -> crate::hidream::model::HiDreamModel {
        use crate::hidream::config::HiDreamConfig;
        use crate::hidream::model::HiDreamModel;
        let cfg = HiDreamConfig {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
            text_config: tc,
        };
        let mut cpu = HiDreamModel::new(cfg);
        for (i, w) in cpu.embed_tokens.iter_mut().enumerate() {
            *w = ((i % 13) as f32 - 6.0) * 0.01;
        }
        for (li, layer) in cpu.layers.iter_mut().enumerate() {
            let bump = li as f32 * 0.013;
            fill(&mut layer.self_attn.q_proj, 0.11 + bump);
            fill(&mut layer.self_attn.k_proj, 0.22 + bump);
            fill(&mut layer.self_attn.v_proj, 0.33 + bump);
            fill(&mut layer.self_attn.o_proj, 0.44 + bump);
            fill(&mut layer.mlp.gate_proj, 0.50 + bump);
            fill(&mut layer.mlp.up_proj, 0.60 + bump);
            fill(&mut layer.mlp.down_proj, 0.70 + bump);
            for (i, w) in layer.self_attn.q_norm.weight.iter_mut().enumerate() {
                *w = 1.0 + (i as f32 * 0.02);
            }
            for (i, w) in layer.self_attn.k_norm.weight.iter_mut().enumerate() {
                *w = 1.0 - (i as f32 * 0.015);
            }
        }
        fill(&mut cpu.x_embedder.proj1, 0.8);
        fill(&mut cpu.x_embedder.proj2, 0.9);
        fill(&mut cpu.final_layer2.linear, 0.15);
        fill(&mut cpu.t_embedder1.lin1, 0.25);
        fill(&mut cpu.t_embedder1.lin2, 0.35);
        cpu
    }

    fn fill(l: &mut Linear, seed: f32) {
        for (i, w) in l.weight.iter_mut().enumerate() {
            *w = ((i as f32 * seed).sin()) * 0.08;
        }
        if let Some(b) = l.bias.as_mut() {
            for (i, bv) in b.iter_mut().enumerate() {
                *bv = (i as f32 * 0.01).cos() * 0.05;
            }
        }
    }

    fn rope_for(cfg: &TextConfig, n: usize) -> mrope::RopeTables {
        // Simple sequential positions on all 3 axes.
        let mut pos = vec![0i64; 3 * n];
        for i in 0..n {
            pos[i] = i as i64;
            pos[n + i] = i as i64;
            pos[2 * n + i] = i as i64;
        }
        mrope::build_tables(&pos, n, cfg.head_dim(), cfg.rope_theta, &cfg.mrope_section())
    }

    // GPU tests share the (thread-local) Metal backend + MPSGraph cache and
    // MPSGraph construction is not safe across threads, so all GPU checks run
    // sequentially inside one #[test].
    #[test]
    fn gpu_modules_match_cpu() {
        check_gpu_kernels();
        check_gpu_linear();
        check_gpu_mlp();
        check_gpu_attention();
        check_gpu_decoder_layer();
        check_gpu_load_fused();
        check_gpu_forward_causal();
        check_gpu_massive_activations();
        check_gpu_forward_t2i();
        check_gpu_forward_ref();
        check_gpu_prepared_t2i();
        check_gpu_prepared_ref();
    }

    fn f32_to_bf16_bytes(data: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() * 2);
        for &v in data {
            out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn check_gpu_load_fused() {
        // Verify GpuDecoderLayer::load (fused QKV + fused Gate+Up) and GpuAttention::load
        // with bias=true both match CPU bit-accurately when loaded from safetensors bf16.
        for bias in [false, true] {
            let mut cfg = fast_attn_cfg();
            cfg.attention_bias = bias;
            let mut cpu = DecoderLayer::new(&cfg);
            fill(&mut cpu.self_attn.q_proj, 0.11);
            fill(&mut cpu.self_attn.k_proj, 0.22);
            fill(&mut cpu.self_attn.v_proj, 0.33);
            fill(&mut cpu.self_attn.o_proj, 0.44);
            fill(&mut cpu.mlp.gate_proj, 0.5);
            fill(&mut cpu.mlp.up_proj, 0.6);
            fill(&mut cpu.mlp.down_proj, 0.7);
            for (i, w) in cpu.input_layernorm.weight.iter_mut().enumerate() {
                *w = 1.0 + (i as f32 * 0.01);
            }
            for (i, w) in cpu.post_attention_layernorm.weight.iter_mut().enumerate() {
                *w = 1.0 - (i as f32 * 0.01);
            }
            for (i, w) in cpu.self_attn.q_norm.weight.iter_mut().enumerate() {
                *w = 1.0 + (i as f32 * 0.02);
            }
            for (i, w) in cpu.self_attn.k_norm.weight.iter_mut().enumerate() {
                *w = 1.0 - (i as f32 * 0.02);
            }

            let mut comp = ComponentTensors {
                mmaps: Vec::new(),
                owned: Vec::new(),
                tensors: Default::default(),
            };
            let mut add = |name: &str, data: &[f32]| {
                comp.append_synth_tensor(
                    name,
                    safetensors::Dtype::BF16,
                    vec![data.len()],
                    &f32_to_bf16_bytes(data),
                )
                .unwrap();
            };
            add("l0.input_layernorm.weight", &cpu.input_layernorm.weight);
            add("l0.post_attention_layernorm.weight", &cpu.post_attention_layernorm.weight);
            add("l0.self_attn.q_norm.weight", &cpu.self_attn.q_norm.weight);
            add("l0.self_attn.k_norm.weight", &cpu.self_attn.k_norm.weight);
            add("l0.self_attn.q_proj.weight", &cpu.self_attn.q_proj.weight);
            add("l0.self_attn.k_proj.weight", &cpu.self_attn.k_proj.weight);
            add("l0.self_attn.v_proj.weight", &cpu.self_attn.v_proj.weight);
            add("l0.self_attn.o_proj.weight", &cpu.self_attn.o_proj.weight);
            if bias {
                add("l0.self_attn.q_proj.bias", cpu.self_attn.q_proj.bias.as_ref().unwrap());
                add("l0.self_attn.k_proj.bias", cpu.self_attn.k_proj.bias.as_ref().unwrap());
                add("l0.self_attn.v_proj.bias", cpu.self_attn.v_proj.bias.as_ref().unwrap());
                add("l0.self_attn.o_proj.bias", cpu.self_attn.o_proj.bias.as_ref().unwrap());
            }
            add("l0.mlp.gate_proj.weight", &cpu.mlp.gate_proj.weight);
            add("l0.mlp.up_proj.weight", &cpu.mlp.up_proj.weight);
            add("l0.mlp.down_proj.weight", &cpu.mlp.down_proj.weight);

            let gpu = GpuDecoderLayer::load(&comp, "l0", &cfg).unwrap();
            let n = 12usize;
            let rope = rope_for(&cfg, n);
            let txt_len = 5usize;
            let gen_mask: Vec<bool> = (0..n).map(|i| i >= txt_len - 1).collect();
            let x: Vec<f32> =
                (0..n * cfg.hidden_size).map(|i| (i as f32 * 0.013).sin() * 0.5).collect();

            let mut cpu_h = x.clone();
            cpu.forward(&mut cpu_h, n, &rope, &gen_mask);
            let cos_buf = upload_f32_as_f16_buffer(&rope.cos);
            let sin_buf = upload_f32_as_f16_buffer(&rope.sin);
            let mut hg = GpuTensor::upload_f32_as_f16(vec![n, cfg.hidden_size], &x);
            gpu.forward(&mut hg, n, &cos_buf, &sin_buf, txt_len);
            let gpu_h = hg.download_to_f32();
            let cos = cosine(&cpu_h, &gpu_h);
            println!("gpu_load_fused (bias={bias}) cos={cos:.6}");
            assert!(cos >= 0.999, "gpu_load_fused (bias={bias}) cosine too low: {cos}");
        }
    }

    fn check_gpu_forward_causal() {
        for (label, cfg, n) in [
            ("tiny_dh16", tiny_cfg(), 6usize),
            ("fast_dh32", fast_attn_cfg(), 16usize),
        ] {
            let mut cpu = DecoderLayer::new(&cfg);
            fill(&mut cpu.self_attn.q_proj, 0.11);
            fill(&mut cpu.self_attn.k_proj, 0.22);
            fill(&mut cpu.self_attn.v_proj, 0.33);
            fill(&mut cpu.self_attn.o_proj, 0.44);
            fill(&mut cpu.mlp.gate_proj, 0.5);
            fill(&mut cpu.mlp.up_proj, 0.6);
            fill(&mut cpu.mlp.down_proj, 0.7);
            let gpu = GpuDecoderLayer::from_cpu(&cpu);
            let rope = rope_for(&cfg, n);
            let gen_mask = vec![false; n]; // fully causal
            let x: Vec<f32> =
                (0..n * cfg.hidden_size).map(|i| (i as f32 * 0.019).sin() * 0.5).collect();

            let mut cpu_h = x.clone();
            cpu.forward(&mut cpu_h, n, &rope, &gen_mask);
            let cos_buf = upload_f32_as_f16_buffer(&rope.cos);
            let sin_buf = upload_f32_as_f16_buffer(&rope.sin);
            let mut hg = GpuTensor::upload_f32_as_f16(vec![n, cfg.hidden_size], &x);
            gpu.forward_causal(&mut hg, n, &cos_buf, &sin_buf);
            let gpu_h = hg.download_to_f32();
            let cos = cosine(&cpu_h, &gpu_h);
            println!("gpu_forward_causal ({label}) cos={cos:.6}");
            assert!(cos >= 0.999, "gpu_forward_causal ({label}) cosine too low: {cos}");
        }
    }

    fn check_gpu_massive_activations() {
        // Verify selective scoped_f32_sgemm: qkv/o/gate_up run on half-MMA
        // (use_f32=false) while down_proj uses f32-MMA, so SwiGLU intermediates
        // exceeding IEEE-f16 max (65504) and massive residual outliers produce
        // zero NaNs/Infs and match CPU.
        let cfg = fast_attn_cfg();
        let n = 16usize; // > 8 so native MMA sgemm kernels run (not gemv)
        let mut cpu = DecoderLayer::new(&cfg);
        fill(&mut cpu.self_attn.q_proj, 0.11);
        fill(&mut cpu.self_attn.k_proj, 0.22);
        fill(&mut cpu.self_attn.v_proj, 0.33);
        fill(&mut cpu.self_attn.o_proj, 0.44);
        fill(&mut cpu.mlp.gate_proj, 0.5);
        fill(&mut cpu.mlp.up_proj, 0.6);
        fill(&mut cpu.mlp.down_proj, 0.7);
        // Push gate(norm) and up(norm) to ~400 so silu(gate)*up ~ 160_000 (> 65504).
        for w in cpu.mlp.gate_proj.weight.iter_mut() {
            *w *= 100.0;
        }
        for w in cpu.mlp.up_proj.weight.iter_mut() {
            *w *= 100.0;
        }
        for w in cpu.mlp.down_proj.weight.iter_mut() {
            *w *= 0.001;
        }
        let gpu = GpuDecoderLayer::from_cpu(&cpu);
        let rope = rope_for(&cfg, n);
        let txt_len = 5usize;
        let gen_mask: Vec<bool> = (0..n).map(|i| i >= txt_len - 1).collect();
        let mut x: Vec<f32> =
            (0..n * cfg.hidden_size).map(|i| (i as f32 * 0.017).sin() * 2.0).collect();
        // Inject massive residual outliers (> 65504) in bf16 range.
        for t in 0..n {
            x[t * cfg.hidden_size] = 100_000.0;
        }

        let mut cpu_h = x.clone();
        cpu.forward(&mut cpu_h, n, &rope, &gen_mask);
        let cos_buf = upload_f32_as_f16_buffer(&rope.cos);
        let sin_buf = upload_f32_as_f16_buffer(&rope.sin);
        let mut hg = GpuTensor::upload_f32_as_f16(vec![n, cfg.hidden_size], &x);
        // Deliberately do NOT wrap in outer scoped_f32_sgemm(true).
        gpu.forward(&mut hg, n, &cos_buf, &sin_buf, txt_len);
        let gpu_h = hg.download_to_f32();
        assert!(gpu_h.iter().all(|v| v.is_finite()), "massive activation produced NaN/Inf!");
        let cos = cosine(&cpu_h, &gpu_h);
        println!("gpu_massive_activations cos={cos:.6}");
        assert!(cos >= 0.999, "gpu_massive_activations cosine too low: {cos}");
    }

    fn check_gpu_prepared_t2i() {
        use crate::hidream::config::{PATCH_DIM, TMS_TOKEN_ID};

        for (label, tc, text_ids, hp, wp) in [
            ("tiny_dh16", tiny_cfg(), vec![5u32, 9, 17, TMS_TOKEN_ID], 3usize, 2usize),
            (
                "fast_dh32",
                fast_attn_cfg(),
                vec![5u32, 9, 17, 23, 31, 42, 55, 63, 71, 88, TMS_TOKEN_ID],
                4usize,
                4usize,
            ),
            ("edge_prefix0", fast_attn_cfg(), vec![TMS_TOKEN_ID], 3usize, 3usize),
            ("edge_prefix1", fast_attn_cfg(), vec![42u32, TMS_TOKEN_ID], 3usize, 3usize),
        ] {
            let cpu = build_test_model(tc);
            let gpu = GpuHiDreamModel::from_cpu(&cpu);
            let image_len = hp * wp;
            let prep = gpu.prepare_t2i(&text_ids, hp, wp);

            // Reuse the SAME prepared prompt across two distinct denoise steps.
            for (step, timestep) in [0.25_f32, 0.85_f32].iter().enumerate() {
                let z: Vec<f32> = (0..image_len * PATCH_DIM)
                    .map(|i| ((i as f32 + step as f32 * 13.0) * 0.01).sin() * 0.25)
                    .collect();
                let cpu_out = cpu.forward_t2i(&text_ids, &z, *timestep, hp, wp);
                let gpu_full = gpu.forward_t2i(&text_ids, &z, *timestep, hp, wp);
                let gpu_prep = gpu.forward_t2i_prepared(&prep, &z, *timestep);

                let cos_cpu = cosine(&cpu_out, &gpu_prep);
                let cos_gpu = cosine(&gpu_full, &gpu_prep);
                let diff_gpu = max_abs_diff(&gpu_full, &gpu_prep);
                println!(
                    "gpu_prepared_t2i ({label} step={step}) cos_cpu={cos_cpu:.6} cos_gpu={cos_gpu:.6} max_diff_gpu={diff_gpu:.6}"
                );
                assert!(
                    cos_cpu >= 0.999,
                    "prepared_t2i vs CPU ({label} step={step}) cosine too low: {cos_cpu}"
                );
                assert!(
                    cos_gpu >= 0.9999,
                    "prepared_t2i vs full GPU ({label} step={step}) cosine too low: {cos_gpu}"
                );
                assert!(
                    diff_gpu < 1e-2,
                    "prepared_t2i vs full GPU ({label} step={step}) max diff too large: {diff_gpu}"
                );
            }
        }
    }

    fn check_gpu_prepared_ref() {
        use crate::hidream::config::{PATCH_DIM, TMS_TOKEN_ID};
        const IMG: u32 = 151655;

        for (label, tc, text_ids, tgt_len, ref_len) in [
            (
                "tiny_dh16",
                tiny_cfg(),
                vec![5u32, IMG, IMG, 9, TMS_TOKEN_ID],
                4usize,
                2usize,
            ),
            (
                "fast_dh32_multirun",
                fast_attn_cfg(),
                vec![5u32, IMG, IMG, IMG, 9, 12, IMG, IMG, 15, 20, TMS_TOKEN_ID],
                12usize,
                6usize,
            ),
        ] {
            let hidden = tc.hidden_size;
            let n_ds = tc.num_hidden_layers.min(3);
            let cpu = build_test_model(tc);
            let gpu = GpuHiDreamModel::from_cpu(&cpu);

            let num_vlm = text_ids.iter().filter(|&&id| id == IMG).count();
            let gen_len = tgt_len + ref_len;
            let seq = text_ids.len() + gen_len;
            let vision_embeds: Vec<f32> =
                (0..num_vlm * hidden).map(|i| (i as f32 * 0.03).sin() * 0.1).collect();
            let deepstack: Vec<Vec<f32>> = (0..n_ds)
                .map(|l| (0..num_vlm * hidden).map(|i| ((i + l) as f32 * 0.05).cos() * 0.1).collect())
                .collect();
            let ref_patches: Vec<f32> =
                (0..ref_len * PATCH_DIM).map(|i| (i as f32 * 0.013).cos() * 0.2).collect();
            let mut positions = vec![0i64; 3 * seq];
            for ax in 0..3 {
                for i in 0..seq {
                    positions[ax * seq + i] = i as i64 + ax as i64;
                }
            }

            let prep = gpu.prepare_ref(
                &text_ids, &vision_embeds, &deepstack, &ref_patches, tgt_len, &positions, IMG,
                TMS_TOKEN_ID,
            );

            // Reuse the SAME prepared ref prompt across two distinct denoise steps.
            for (step, timestep) in [0.3_f32, 0.75_f32].iter().enumerate() {
                let z_target: Vec<f32> = (0..tgt_len * PATCH_DIM)
                    .map(|i| ((i as f32 + step as f32 * 17.0) * 0.01).sin() * 0.2)
                    .collect();
                let mut vinputs = Vec::with_capacity(gen_len * PATCH_DIM);
                vinputs.extend_from_slice(&z_target);
                vinputs.extend_from_slice(&ref_patches);

                let cpu_out = cpu.forward_ref(
                    &text_ids, &vision_embeds, &deepstack, &vinputs, gen_len, tgt_len, &positions,
                    *timestep, IMG, TMS_TOKEN_ID,
                );
                let gpu_full = gpu.forward_ref(
                    &text_ids, &vision_embeds, &deepstack, &vinputs, gen_len, tgt_len, &positions,
                    *timestep, IMG, TMS_TOKEN_ID,
                );
                let gpu_prep = gpu.forward_ref_prepared(&prep, &z_target, *timestep);

                let cos_cpu = cosine(&cpu_out, &gpu_prep);
                let cos_gpu = cosine(&gpu_full, &gpu_prep);
                let diff_gpu = max_abs_diff(&gpu_full, &gpu_prep);
                let max_val = gpu_full.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                println!(
                    "gpu_prepared_ref ({label} step={step}) cos_cpu={cos_cpu:.6} cos_gpu={cos_gpu:.6} max_diff_gpu={diff_gpu:.6} max_val={max_val:.4}"
                );
                assert!(
                    cos_cpu >= 0.999,
                    "prepared_ref vs CPU ({label} step={step}) cosine too low: {cos_cpu}"
                );
                assert!(
                    cos_gpu >= 0.9999,
                    "prepared_ref vs full GPU ({label} step={step}) cosine too low: {cos_gpu}"
                );
                assert!(
                    diff_gpu < 0.02 * max_val.max(1.0),
                    "prepared_ref vs full GPU ({label} step={step}) max diff too large: {diff_gpu} (max_val={max_val})"
                );
            }
        }
    }

    fn check_gpu_forward_ref() {
        use crate::hidream::config::{HiDreamConfig, PATCH_DIM, TMS_TOKEN_ID};
        use crate::hidream::model::HiDreamModel;
        const IMG: u32 = 151655;
        let cfg = HiDreamConfig {
            image_token_id: IMG,
            video_token_id: 151656,
            vision_start_token_id: 151652,
            text_config: tiny_cfg(),
        };
        let mut cpu = HiDreamModel::new(cfg);
        for (i, w) in cpu.embed_tokens.iter_mut().enumerate() {
            *w = ((i % 13) as f32 - 6.0) * 0.01;
        }
        for layer in cpu.layers.iter_mut() {
            fill(&mut layer.self_attn.q_proj, 0.11);
            fill(&mut layer.self_attn.k_proj, 0.22);
            fill(&mut layer.self_attn.v_proj, 0.33);
            fill(&mut layer.self_attn.o_proj, 0.44);
            fill(&mut layer.mlp.gate_proj, 0.5);
            fill(&mut layer.mlp.up_proj, 0.6);
            fill(&mut layer.mlp.down_proj, 0.7);
        }
        fill(&mut cpu.x_embedder.proj1, 0.8);
        fill(&mut cpu.x_embedder.proj2, 0.9);
        fill(&mut cpu.final_layer2.linear, 0.15);
        fill(&mut cpu.t_embedder1.lin1, 0.25);
        fill(&mut cpu.t_embedder1.lin2, 0.35);
        let gpu = GpuHiDreamModel::from_cpu(&cpu);

        let hidden = tiny_cfg().hidden_size;
        // text: [tok, <img>, <img>, tok, <tms>] → 2 VLM placeholders.
        let text_ids = vec![5u32, IMG, IMG, 9u32, TMS_TOKEN_ID];
        let (tgt_len, ref_len) = (4usize, 2usize);
        let gen_len = tgt_len + ref_len;
        let seq = text_ids.len() + gen_len;
        let num_vlm = 2usize;
        let vision_embeds: Vec<f32> =
            (0..num_vlm * hidden).map(|i| (i as f32 * 0.03).sin() * 0.1).collect();
        let deepstack: Vec<Vec<f32>> = (0..2)
            .map(|l| (0..num_vlm * hidden).map(|i| ((i + l) as f32 * 0.05).cos() * 0.1).collect())
            .collect();
        let vinputs: Vec<f32> =
            (0..gen_len * PATCH_DIM).map(|i| (i as f32 * 0.01).sin() * 0.2).collect();
        // arbitrary-but-consistent positions (both paths take them as input).
        let mut positions = vec![0i64; 3 * seq];
        for ax in 0..3 {
            for i in 0..seq {
                positions[ax * seq + i] = i as i64;
            }
        }

        let cpu_out = cpu.forward_ref(
            &text_ids, &vision_embeds, &deepstack, &vinputs, gen_len, tgt_len, &positions, 0.5, IMG,
            TMS_TOKEN_ID,
        );
        let gpu_out = gpu.forward_ref(
            &text_ids, &vision_embeds, &deepstack, &vinputs, gen_len, tgt_len, &positions, 0.5, IMG,
            TMS_TOKEN_ID,
        );
        let cos = cosine(&cpu_out, &gpu_out);
        println!("gpu_forward_ref cos={cos:.6}");
        assert!(cos > 0.99, "gpu/cpu forward_ref cosine too low: {cos}");
    }

    fn check_gpu_kernels() {
        use crate::hidream::layers::RmsNorm;
        use crate::metal_backend::{
            emul_f16_gpu, gqa_repeat_f16_gpu, rms_norm_f16_gpu, rope_apply_f16_gpu,
            upload_f32_as_f16_buffer,
        };

        // --- rms_norm (per-token) ---
        let (n_rows, dim) = (5usize, 16usize);
        let x: Vec<f32> = (0..n_rows * dim).map(|i| (i as f32 * 0.1).sin() * 2.0).collect();
        let w: Vec<f32> = (0..dim).map(|i| 1.0 + (i as f32 * 0.05)).collect();
        let mut cpu = RmsNorm { weight: w.clone(), eps: 1e-6 };
        let mut cpu_out = x.clone();
        cpu.apply(&mut cpu_out, n_rows);
        let mut xg = GpuTensor::upload_f32_as_f16(vec![n_rows * dim], &x);
        let wbuf = upload_f32_as_f16_buffer(&w);
        rms_norm_f16_gpu(&mut xg, &wbuf, n_rows, dim, 1e-6);
        let cos1 = cosine(&xg.download_to_f32(), &cpu_out);
        println!("gpu rms_norm cos={cos1:.6}");
        assert!(cos1 > 0.999, "rms_norm {cos1}");
        cpu.weight = w; // silence unused-mut

        // --- rope ---
        let (nn, nh, dh) = (4usize, 2usize, 8usize);
        let mut pos = vec![0i64; 3 * nn];
        for i in 0..nn {
            pos[i] = i as i64;
            pos[nn + i] = i as i64;
            pos[2 * nn + i] = i as i64;
        }
        let tables = mrope::build_tables(&pos, nn, dh, 10000.0, &[2, 1, 1]);
        let q: Vec<f32> = (0..nn * nh * dh).map(|i| (i as f32 * 0.07).cos()).collect();
        let mut q_cpu = q.clone();
        mrope::apply(&mut q_cpu, &tables, nn, nh);
        let mut qg = GpuTensor::upload_f32_as_f16(vec![nn * nh * dh], &q);
        let cosb = upload_f32_as_f16_buffer(&tables.cos);
        let sinb = upload_f32_as_f16_buffer(&tables.sin);
        rope_apply_f16_gpu(&mut qg, &cosb, &sinb, nn, nh, dh);
        let cos2 = cosine(&qg.download_to_f32(), &q_cpu);
        println!("gpu rope cos={cos2:.6}");
        assert!(cos2 > 0.999, "rope {cos2}");

        // --- emul ---
        let a: Vec<f32> = (0..32).map(|i| (i as f32 * 0.2).sin()).collect();
        let b: Vec<f32> = (0..32).map(|i| (i as f32 * 0.3).cos()).collect();
        let mut ag = GpuTensor::upload_f32_as_f16(vec![32], &a);
        let bg = GpuTensor::upload_f32_as_f16(vec![32], &b);
        emul_f16_gpu(&mut ag, &bg);
        let prod: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
        let cos3 = cosine(&ag.download_to_f32(), &prod);
        println!("gpu emul cos={cos3:.6}");
        assert!(cos3 > 0.999, "emul {cos3}");

        // --- gqa_repeat ---
        let (nkv, nrep, block) = (2usize, 3usize, 6usize);
        let nh2 = nkv * nrep;
        let inp: Vec<f32> = (0..nkv * block).map(|i| i as f32).collect();
        let inpg = GpuTensor::upload_f32_as_f16(vec![nkv * block], &inp);
        let mut outg = GpuTensor::new_f16(vec![nh2 * block]);
        gqa_repeat_f16_gpu(&inpg, &mut outg, nrep, block);
        let mut expect = vec![0.0_f32; nh2 * block];
        for h in 0..nh2 {
            let kv = h / nrep;
            expect[h * block..(h + 1) * block].copy_from_slice(&inp[kv * block..(kv + 1) * block]);
        }
        let cos4 = cosine(&outg.download_to_f32(), &expect);
        println!("gpu gqa_repeat cos={cos4:.6}");
        assert!(cos4 > 0.999, "gqa_repeat {cos4}");
    }

    fn check_gpu_forward_t2i() {
        use crate::hidream::config::{HiDreamConfig, PATCH_DIM, TMS_TOKEN_ID};
        use crate::hidream::model::HiDreamModel;
        let cfg = HiDreamConfig {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
            text_config: tiny_cfg(),
        };
        let mut cpu = HiDreamModel::new(cfg);
        for (i, w) in cpu.embed_tokens.iter_mut().enumerate() {
            *w = ((i % 13) as f32 - 6.0) * 0.01;
        }
        for layer in cpu.layers.iter_mut() {
            fill(&mut layer.self_attn.q_proj, 0.11);
            fill(&mut layer.self_attn.k_proj, 0.22);
            fill(&mut layer.self_attn.v_proj, 0.33);
            fill(&mut layer.self_attn.o_proj, 0.44);
            fill(&mut layer.mlp.gate_proj, 0.5);
            fill(&mut layer.mlp.up_proj, 0.6);
            fill(&mut layer.mlp.down_proj, 0.7);
        }
        fill(&mut cpu.x_embedder.proj1, 0.8);
        fill(&mut cpu.x_embedder.proj2, 0.9);
        fill(&mut cpu.final_layer2.linear, 0.15);
        fill(&mut cpu.t_embedder1.lin1, 0.25);
        fill(&mut cpu.t_embedder1.lin2, 0.35);

        let gpu = GpuHiDreamModel::from_cpu(&cpu);
        let (hp, wp) = (3usize, 2usize);
        let image_len = hp * wp;
        let text_ids = vec![5u32, 9u32, TMS_TOKEN_ID];
        let z: Vec<f32> = (0..image_len * PATCH_DIM).map(|i| (i as f32 * 0.01).sin() * 0.2).collect();

        let cpu_out = cpu.forward_t2i(&text_ids, &z, 0.5, hp, wp);
        let gpu_out = gpu.forward_t2i(&text_ids, &z, 0.5, hp, wp);
        let cos = cosine(&cpu_out, &gpu_out);
        println!("gpu_forward_t2i cos={cos:.6}");
        assert!(cos > 0.99, "gpu/cpu forward_t2i cosine too low: {cos}");
    }

    fn check_gpu_attention() {
        let cfg = tiny_cfg();
        let n = 6;
        let mut cpu = Attention::new(&cfg);
        fill(&mut cpu.q_proj, 0.11);
        fill(&mut cpu.k_proj, 0.22);
        fill(&mut cpu.v_proj, 0.33);
        fill(&mut cpu.o_proj, 0.44);
        for (i, w) in cpu.q_norm.weight.iter_mut().enumerate() {
            *w = 1.0 + (i as f32 * 0.05);
        }
        for (i, w) in cpu.k_norm.weight.iter_mut().enumerate() {
            *w = 1.0 - (i as f32 * 0.03);
        }
        let gpu = GpuAttention::from_cpu(&cpu);
        let rope = rope_for(&cfg, n);
        // txt_len=3 → text-causal rows [0,1], <tms> row 2, gen rows [2..].
        // Matches CPU gen_mask `i >= 2`.
        let txt_len = 3usize;
        let gen_mask: Vec<bool> = (0..n).map(|i| i >= 2).collect();
        let x: Vec<f32> = (0..n * cfg.hidden_size).map(|i| (i as f32 * 0.017).sin() * 0.5).collect();

        let cpu_out = cpu.forward(&x, n, &rope, &gen_mask);
        let cos_buf = upload_f32_as_f16_buffer(&rope.cos);
        let sin_buf = upload_f32_as_f16_buffer(&rope.sin);
        let xg = GpuTensor::upload_f32_as_f16(vec![n * cfg.hidden_size], &x);
        let gpu_out = gpu.forward(&xg, n, &cos_buf, &sin_buf, txt_len).download_to_f32();
        let cos = cosine(&cpu_out, &gpu_out);
        println!("gpu_attention cos={cos:.6}");
        assert!(cos > 0.99, "gpu/cpu attention cosine too low: {cos}");
    }

    fn check_gpu_mlp() {
        let n = 5;
        let (hidden, inter) = (32usize, 64usize);
        let mut cpu = Mlp::new(hidden, inter);
        fill(&mut cpu.gate_proj, 0.5);
        fill(&mut cpu.up_proj, 0.6);
        fill(&mut cpu.down_proj, 0.7);
        let gpu = GpuMlp::from_cpu(&cpu);
        let x: Vec<f32> = (0..n * hidden).map(|i| (i as f32 * 0.02).cos() * 0.4).collect();
        let xg = GpuTensor::upload_f32_as_f16(vec![n * hidden], &x);
        let gpu_out = gpu.forward(&xg, n).download_to_f32();
        let cos = cosine(&cpu.forward(&x, n), &gpu_out);
        println!("gpu_mlp cos={cos:.6}");
        assert!(cos > 0.998, "gpu/cpu mlp cosine too low: {cos}");
    }

    fn check_gpu_decoder_layer() {
        let cfg = tiny_cfg();
        let n = 6;
        let mut cpu = DecoderLayer::new(&cfg);
        fill(&mut cpu.self_attn.q_proj, 0.11);
        fill(&mut cpu.self_attn.k_proj, 0.22);
        fill(&mut cpu.self_attn.v_proj, 0.33);
        fill(&mut cpu.self_attn.o_proj, 0.44);
        fill(&mut cpu.mlp.gate_proj, 0.5);
        fill(&mut cpu.mlp.up_proj, 0.6);
        fill(&mut cpu.mlp.down_proj, 0.7);
        for (i, w) in cpu.input_layernorm.weight.iter_mut().enumerate() {
            *w = 1.0 + (i as f32 * 0.01);
        }
        for (i, w) in cpu.post_attention_layernorm.weight.iter_mut().enumerate() {
            *w = 1.0 - (i as f32 * 0.01);
        }
        let gpu = GpuDecoderLayer::from_cpu(&cpu);
        let rope = rope_for(&cfg, n);
        let txt_len = 3usize;
        let gen_mask: Vec<bool> = (0..n).map(|i| i >= 2).collect();
        let x: Vec<f32> = (0..n * cfg.hidden_size).map(|i| (i as f32 * 0.013).sin() * 0.5).collect();

        let mut cpu_h = x.clone();
        cpu.forward(&mut cpu_h, n, &rope, &gen_mask);
        let cos_buf = upload_f32_as_f16_buffer(&rope.cos);
        let sin_buf = upload_f32_as_f16_buffer(&rope.sin);
        let mut hg = GpuTensor::upload_f32_as_f16(vec![n * cfg.hidden_size], &x);
        gpu.forward(&mut hg, n, &cos_buf, &sin_buf, txt_len);
        let cos = cosine(&cpu_h, &hg.download_to_f32());
        println!("gpu_decoder_layer cos={cos:.6}");
        assert!(cos > 0.99, "gpu/cpu decoder layer cosine too low: {cos}");
    }

    fn check_gpu_linear() {
        let (m, inf, outf) = (8usize, 64usize, 48usize);
        let mut cpu = Linear::new(inf, outf, true);
        for (i, w) in cpu.weight.iter_mut().enumerate() {
            *w = ((i as f32 * 0.013).sin()) * 0.1;
        }
        for (i, b) in cpu.bias.as_mut().unwrap().iter_mut().enumerate() {
            *b = (i as f32 * 0.01) - 0.2;
        }
        let x: Vec<f32> = (0..m * inf).map(|i| (i as f32 * 0.007).cos() * 0.5).collect();

        let cpu_out = cpu.forward_vec(&x, m);

        let gpu = GpuLinear::from_cpu(&cpu);
        let xg = GpuTensor::upload_f32_as_f16(vec![m, inf], &x);
        let gpu_out = gpu.forward(&xg, m).download_to_f32();

        let cos = cosine(&cpu_out, &gpu_out);
        println!("gpu_linear cos={cos:.6}");
        assert!(cos > 0.999, "gpu/cpu linear cosine too low: {cos}");
    }
}
