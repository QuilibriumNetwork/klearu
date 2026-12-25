//! Metal GPU implementation of the Flux MMDiT transformer.
//!
//! Mirrors the CPU [`super::flux::FluxTransformer`] math exactly, but runs the
//! 19 double + 38 single blocks GPU-resident (the CPU path is ~12B params of
//! pure-CPU matmuls — impractically slow). Reuses the shared Metal primitives
//! (`sgemm`, MPSGraph SDPA, RMSNorm, LayerNorm, SiLU, residual add, permutes)
//! plus the four Flux-specific kernels (`gelu_erf`, interleaved-pair RoPE,
//! `modulate`, `gate_mul`) and `slice_cols` / `blit_copy` helpers.
//!
//! Gated on `feature = "metal"`. Build the GPU transformer with
//! [`GpuFluxTransformer::from_cpu`] (after the CPU loader has read the weights).

#![cfg(feature = "metal")]

use super::flux::{
    build_rope_2d, timestep_embedding, DoubleBlock, FinalLayer, FluxConfig, FluxTransformer,
    Linear, MLPEmbedder, SingleBlock,
};
use crate::metal_backend::{
    begin_batch, blit_copy_f16, concat_cols_f16_gpu, eadd_f16_gpu, eadd_scaled_f16_gpu,
    flash_attention_best_f16_gpu, flash_attention_gqa_strided_d128_gpu, flush, gate_add_f16_gpu,
    gelu_erf_f16_gpu, layer_norm_modulate_f16_gpu_out, permute_hl_to_lh_f16_gpu,
    permute_lh_to_hl_f16_gpu, rms_norm_f16_gpu, rope_pairs_f16_gpu, scoped_f32_sgemm,
    sgemm_quant_epilogue_gpu, split_3_f16_gpu, split_4_f16_gpu, upload_f32_as_f16_buffer,
    AttentionMask, GpuQuantWeight, GpuTensor, ModLayout,
};
use crate::weight::quant::WeightQuant;
use metal::Buffer;
use std::sync::Mutex;

const EPS: f32 = 1e-6;

/// GPU linear layer: bf16 or block-32 quantized (`Q8_0`/`Q4_0`) weight `[out, in]` + optional bias.
struct GpuLinear {
    weight: GpuQuantWeight,
    bias: Option<Buffer>,
    in_f: usize,
    out_f: usize,
}

impl GpuLinear {
    fn from_cpu(l: &Linear, quant: WeightQuant) -> Self {
        Self {
            weight: GpuQuantWeight::from_f32(&l.weight, l.out_features, l.in_features, quant),
            bias: l.bias.as_ref().map(|b| upload_f32_as_f16_buffer(b)),
            in_f: l.in_features,
            out_f: l.out_features,
        }
    }

    /// Build a low-rank SVD-compressed AdaLN modulation linear (`KLEARU_FLUX_ADALN_RANK`),
    /// falling back to lossless BF16 when `adaln_rank` is `None`.
    fn from_cpu_adaln(l: &Linear, adaln_rank: Option<usize>) -> Self {
        let weight = match adaln_rank {
            Some(rank) => {
                GpuQuantWeight::from_low_rank_f32(&l.weight, l.out_features, l.in_features, rank)
            }
            None => GpuQuantWeight::from_f32(&l.weight, l.out_features, l.in_features, WeightQuant::Bf16),
        };
        Self {
            weight,
            bias: l.bias.as_ref().map(|b| upload_f32_as_f16_buffer(b)),
            in_f: l.in_features,
            out_f: l.out_features,
        }
    }

    /// `x [m, in]` → `[m, out]` with single-dispatch fused bias epilogue.
    fn forward(&self, x: &GpuTensor, m: usize) -> GpuTensor {
        let mut out = GpuTensor::new_f16(vec![m, self.out_f]);
        sgemm_quant_epilogue_gpu(
            &mut out,
            x,
            &self.weight,
            self.bias.as_ref(),
            false,
            m,
            self.out_f,
            self.in_f,
        );
        out
    }
}

/// Fused plain LayerNorm (no affine) + AdaLN modulation `LN(x) * (1 + scale) + shift`.
#[allow(clippy::too_many_arguments)]
fn layer_norm_mod_out(
    x: &GpuTensor,
    n: usize,
    h: usize,
    mod_buf: &Buffer,
    ln_zeros_6: &Buffer,
    scale_i: usize,
    shift_i: usize,
) -> GpuTensor {
    layer_norm_modulate_f16_gpu_out(
        x,
        ln_zeros_6,
        mod_buf,
        n,
        h,
        EPS,
        ModLayout::PerSample,
        scale_i,
        shift_i,
    )
}

/// Joint scaled-dot-product attention over `q,k,v [n, nh·dh]` (no mask).
/// For real Flux (`dh == 128`), runs zero-permute strided FlashAttention directly
/// on LH `[n, nh, 128]` buffers (eliminating all 4 layout permutes per block).
/// When `KLEARU_EXOTIC_ATTN` is active (`maxvol` / `fmm`) and `n >= 64`,
/// dispatches cleanly to the corresponding sub-quadratic GPU attention operator.
fn joint_attention(
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    n: usize,
    nh: usize,
    dh: usize,
    fmm_plan: Option<&crate::exotic_attn::FmmTreePlan>,
) -> GpuTensor {
    if n >= 64 {
        match crate::exotic_attn::ExoticAttnMode::from_env() {
            crate::exotic_attn::ExoticAttnMode::None => {}
            crate::exotic_attn::ExoticAttnMode::MaxVolAca(cfg) => {
                let out = crate::exotic_attn::maxvol_aca_attention_gpu(
                    q, k, v, n, nh, nh, dh, &cfg,
                );
                begin_batch();
                return out;
            }
            crate::exotic_attn::ExoticAttnMode::Fmm(base_cfg) => {
                let out = if let Some(plan) = fmm_plan.filter(|p| p.seq_len == n) {
                    crate::exotic_attn::fmm_attention_gpu(q, k, v, nh, nh, dh, plan)
                } else if let Some((gh, gw)) = crate::layers::attention::infer_grid_2d(n) {
                    let fmm_cfg = crate::exotic_attn::FmmConfig::image_2d(
                        gh,
                        gw,
                        base_cfg.leaf_h,
                        base_cfg.leaf_w,
                    );
                    let plan = crate::exotic_attn::FmmTreePlan::build(fmm_cfg);
                    crate::exotic_attn::fmm_attention_gpu(q, k, v, nh, nh, dh, &plan)
                } else {
                    let fallback = crate::exotic_attn::MaxVolAcaConfig::default();
                    crate::exotic_attn::maxvol_aca_attention_gpu(
                        q, k, v, n, nh, nh, dh, &fallback,
                    )
                };
                begin_batch();
                return out;
            }
        }
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    if dh == 128 {
        let mut out = GpuTensor::new_f16(vec![n, nh * dh]);
        let strides = (nh * dh, dh, n * nh * dh);
        if flash_attention_gqa_strided_d128_gpu(
            q,
            k,
            v,
            &mut out,
            1,
            nh,
            nh,
            n,
            scale,
            strides,
            strides,
            strides,
            strides,
            &[n],
            None,
            (0, nh),
            AttentionMask::None,
        ) {
            return out;
        }
    }
    let q_hl = permute_lh_to_hl_f16_gpu(q, 1, n, nh, dh); // [nh, n, dh]
    let k_hl = permute_lh_to_hl_f16_gpu(k, 1, n, nh, dh);
    let v_hl = permute_lh_to_hl_f16_gpu(v, 1, n, nh, dh);
    let mut o_hl = GpuTensor::new_f16(vec![nh * n * dh]);
    flash_attention_best_f16_gpu(&q_hl, &k_hl, &v_hl, &mut o_hl, 1, nh, n, n, dh, scale);
    permute_hl_to_lh_f16_gpu(&o_hl, 1, n, nh, dh) // [n, nh*dh]
}

/// One stream's QKV → single-dispatch 3-way split + QK-norm.
#[allow(clippy::too_many_arguments)]
fn qkv_split_norm(
    qkv: &GpuTensor, n: usize, h: usize, nh: usize, dh: usize,
    norm_q: &Buffer, norm_k: &Buffer,
) -> (GpuTensor, GpuTensor, GpuTensor) {
    let (mut q, mut k, v) = split_3_f16_gpu(qkv, n, h, h, h);
    rms_norm_f16_gpu(&mut q, norm_q, n * nh, dh, EPS);
    rms_norm_f16_gpu(&mut k, norm_k, n * nh, dh, EPS);
    (q, k, v)
}

/// Concatenate `[txt; img]` along the token axis (contiguous in `[n, h]`).
fn concat_tokens(txt: &GpuTensor, l_txt: usize, img: &GpuTensor, l_img: usize, h: usize) -> GpuTensor {
    let out = GpuTensor::new_f16(vec![l_txt + l_img, h]);
    blit_copy_f16(&txt.buffer, 0, &out.buffer, 0, l_txt * h);
    blit_copy_f16(&img.buffer, 0, &out.buffer, l_txt * h, l_img * h);
    out
}

// ============================================================================
// Double block
// ============================================================================

struct GpuDoubleBlock {
    img_mod: GpuLinear,
    img_qkv: GpuLinear,
    img_nq: Buffer,
    img_nk: Buffer,
    img_proj: GpuLinear,
    img_mlp0: GpuLinear,
    img_mlp2: GpuLinear,
    txt_mod: GpuLinear,
    txt_qkv: GpuLinear,
    txt_nq: Buffer,
    txt_nk: Buffer,
    txt_proj: GpuLinear,
    txt_mlp0: GpuLinear,
    txt_mlp2: GpuLinear,
    h: usize,
    nh: usize,
    dh: usize,
}

/// Parse `KLEARU_FLUX_ADALN_RANK=<rank>` (e.g. `128` compresses Flux's ~6.5 GB of
/// 77 per-block AdaLN modulation linears down to ~500 MB via randomized SVD).
fn flux_adaln_rank_from_env() -> Option<usize> {
    std::env::var("KLEARU_FLUX_ADALN_RANK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&r| r > 0)
}

impl GpuDoubleBlock {
    fn from_cpu(b: &DoubleBlock, quant: WeightQuant, adaln_rank: Option<usize>) -> Self {
        Self {
            // Keep modulation linears in lossless bf16 by default, or low-rank SVD when KLEARU_FLUX_ADALN_RANK is set.
            img_mod: GpuLinear::from_cpu_adaln(&b.img_mod.linear, adaln_rank),
            img_qkv: GpuLinear::from_cpu(&b.img_attn_qkv, quant),
            img_nq: upload_f32_as_f16_buffer(&b.img_attn_norm_q.scale),
            img_nk: upload_f32_as_f16_buffer(&b.img_attn_norm_k.scale),
            img_proj: GpuLinear::from_cpu(&b.img_attn_proj, quant),
            img_mlp0: GpuLinear::from_cpu(&b.img_mlp_0, quant),
            img_mlp2: GpuLinear::from_cpu(&b.img_mlp_2, quant),
            txt_mod: GpuLinear::from_cpu_adaln(&b.txt_mod.linear, adaln_rank),
            txt_qkv: GpuLinear::from_cpu(&b.txt_attn_qkv, quant),
            txt_nq: upload_f32_as_f16_buffer(&b.txt_attn_norm_q.scale),
            txt_nk: upload_f32_as_f16_buffer(&b.txt_attn_norm_k.scale),
            txt_proj: GpuLinear::from_cpu(&b.txt_attn_proj, quant),
            txt_mlp0: GpuLinear::from_cpu(&b.txt_mlp_0, quant),
            txt_mlp2: GpuLinear::from_cpu(&b.txt_mlp_2, quant),
            h: b.hidden,
            nh: b.num_heads,
            dh: b.head_dim,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        img: &mut GpuTensor, l_img: usize,
        txt: &mut GpuTensor, l_txt: usize,
        vec_silu: &GpuTensor,
        cos: &Buffer, sin: &Buffer,
        ln_zeros_6: &Buffer,
        fmm_plan: Option<&crate::exotic_attn::FmmTreePlan>,
    ) {
        let (h, nh, dh) = (self.h, self.nh, self.dh);
        // Modulation chunks: 0 shift_msa, h scale_msa, 2h gate_msa,
        //                    3h shift_mlp, 4h scale_mlp, 5h gate_mlp.
        let im = self.img_mod.forward(vec_silu, 1);
        let tm = self.txt_mod.forward(vec_silu, 1);

        // ---- attention sub-block (fused LN + modulate, half-MMA QKV/proj) ----
        let in_norm = layer_norm_mod_out(img, l_img, h, &im.buffer, ln_zeros_6, 1, 0);
        let tn_norm = layer_norm_mod_out(txt, l_txt, h, &tm.buffer, ln_zeros_6, 1, 0);

        let img_qkv = self.img_qkv.forward(&in_norm, l_img);
        let txt_qkv = self.txt_qkv.forward(&tn_norm, l_txt);
        let (iq, ik, iv) = qkv_split_norm(&img_qkv, l_img, h, nh, dh, &self.img_nq, &self.img_nk);
        let (tq, tk, tv) = qkv_split_norm(&txt_qkv, l_txt, h, nh, dh, &self.txt_nq, &self.txt_nk);

        // Joint [txt, img] for q/k/v, RoPE on q/k, zero-permute attention.
        let l_j = l_txt + l_img;
        let mut q = concat_tokens(&tq, l_txt, &iq, l_img, h);
        let mut k = concat_tokens(&tk, l_txt, &ik, l_img, h);
        let vv = concat_tokens(&tv, l_txt, &iv, l_img, h);
        rope_pairs_f16_gpu(&mut q, cos, sin, l_j, nh, dh);
        rope_pairs_f16_gpu(&mut k, cos, sin, l_j, nh, dh);
        let attn = joint_attention(&q, &k, &vv, l_j, nh, dh, fmm_plan);

        // Split attn → (txt, img), proj, fused gate+residual.
        let txt_attn = GpuTensor::new_f16(vec![l_txt, h]);
        blit_copy_f16(&attn.buffer, 0, &txt_attn.buffer, 0, l_txt * h);
        let img_attn = GpuTensor::new_f16(vec![l_img, h]);
        blit_copy_f16(&attn.buffer, l_txt * h, &img_attn.buffer, 0, l_img * h);

        let img_p = self.img_proj.forward(&img_attn, l_img);
        gate_add_f16_gpu(img, &img_p, &im.buffer, 2 * h, l_img, h);
        let txt_p = self.txt_proj.forward(&txt_attn, l_txt);
        gate_add_f16_gpu(txt, &txt_p, &tm.buffer, 2 * h, l_txt, h);

        // ---- MLP sub-block (fused LN + modulate; f32-MMA only on down-proj for full dynamic range) ----
        let in2 = layer_norm_mod_out(img, l_img, h, &im.buffer, ln_zeros_6, 4, 3);
        let mut ih = self.img_mlp0.forward(&in2, l_img);
        gelu_erf_f16_gpu(&mut ih);
        let io = {
            let _f32 = scoped_f32_sgemm(true);
            self.img_mlp2.forward(&ih, l_img)
        };
        gate_add_f16_gpu(img, &io, &im.buffer, 5 * h, l_img, h);

        let tn2 = layer_norm_mod_out(txt, l_txt, h, &tm.buffer, ln_zeros_6, 4, 3);
        let mut th = self.txt_mlp0.forward(&tn2, l_txt);
        gelu_erf_f16_gpu(&mut th);
        let to = {
            let _f32 = scoped_f32_sgemm(true);
            self.txt_mlp2.forward(&th, l_txt)
        };
        gate_add_f16_gpu(txt, &to, &tm.buffer, 5 * h, l_txt, h);
    }
}

// ============================================================================
// Single block
// ============================================================================

struct GpuSingleBlock {
    modulation: GpuLinear,
    linear1: GpuLinear,
    linear2: GpuLinear,
    nq: Buffer,
    nk: Buffer,
    h: usize,
    mlp_h: usize,
    nh: usize,
    dh: usize,
}

impl GpuSingleBlock {
    fn from_cpu(b: &SingleBlock, quant: WeightQuant, adaln_rank: Option<usize>) -> Self {
        Self {
            modulation: GpuLinear::from_cpu_adaln(&b.modulation.linear, adaln_rank),
            linear1: GpuLinear::from_cpu(&b.linear1, quant),
            linear2: GpuLinear::from_cpu(&b.linear2, quant),
            nq: upload_f32_as_f16_buffer(&b.norm_q.scale),
            nk: upload_f32_as_f16_buffer(&b.norm_k.scale),
            h: b.hidden,
            mlp_h: b.mlp_h,
            nh: b.num_heads,
            dh: b.head_dim,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &mut GpuTensor, l: usize,
        vec_silu: &GpuTensor,
        cos: &Buffer, sin: &Buffer,
        ln_zeros_6: &Buffer,
        fmm_plan: Option<&crate::exotic_attn::FmmTreePlan>,
    ) {
        let (h, mlp_h, nh, dh) = (self.h, self.mlp_h, self.nh, self.dh);
        // chunks: 0 shift, h scale, 2h gate.
        let m = self.modulation.forward(vec_silu, 1);

        let xn = layer_norm_mod_out(x, l, h, &m.buffer, ln_zeros_6, 1, 0);

        // linear1 → [l, 3h + mlp_h]; single-dispatch 4-way split.
        let fused = self.linear1.forward(&xn, l);
        let (mut q, mut k, v, mut mlp_in) = split_4_f16_gpu(&fused, l, h, h, h, mlp_h);
        drop(fused);

        rms_norm_f16_gpu(&mut q, &self.nq, l * nh, dh, EPS);
        rms_norm_f16_gpu(&mut k, &self.nk, l * nh, dh, EPS);
        rope_pairs_f16_gpu(&mut q, cos, sin, l, nh, dh);
        rope_pairs_f16_gpu(&mut k, cos, sin, l, nh, dh);
        let attn = joint_attention(&q, &k, &v, l, nh, dh, fmm_plan); // [l, h]

        gelu_erf_f16_gpu(&mut mlp_in); // [l, mlp_h]

        let combined = concat_cols_f16_gpu(&attn, h, &mlp_in, mlp_h, l);
        let update = {
            let _f32 = scoped_f32_sgemm(true);
            self.linear2.forward(&combined, l)
        };
        gate_add_f16_gpu(x, &update, &m.buffer, 2 * h, l, h);
    }
}

// ============================================================================
// Final layer
// ============================================================================

struct GpuFinalLayer {
    ada_ln: GpuLinear, // h → 2h
    linear: GpuLinear, // h → p²·out_c
    h: usize,
}

impl GpuFinalLayer {
    fn from_cpu(f: &FinalLayer, adaln_rank: Option<usize>) -> Self {
        Self {
            ada_ln: GpuLinear::from_cpu_adaln(&f.ada_ln_modulation, adaln_rank),
            linear: GpuLinear::from_cpu(&f.linear, WeightQuant::Bf16),
            h: f.ada_ln_modulation.in_features,
        }
    }

    fn forward(&self, img: &GpuTensor, l_img: usize, vec_silu: &GpuTensor, ln_zeros_6: &Buffer) -> GpuTensor {
        let h = self.h;
        let m = self.ada_ln.forward(vec_silu, 1); // [1, 2h]: shift@0, scale@h
        let x = layer_norm_mod_out(img, l_img, h, &m.buffer, ln_zeros_6, 1, 0);
        let _f32 = scoped_f32_sgemm(true);
        self.linear.forward(&x, l_img)
    }
}

// ============================================================================
// Per-prompt prepared context & opt-in TeaCache
// ============================================================================

/// Timestep-independent per-prompt GPU state for [`GpuFluxTransformer`]:
/// pre-projected T5 tokens (`txt_in`), pre-projected `vector_in(pooled_clip)`,
/// and cached 2D RoPE buffers. Build once per prompt via [`GpuFluxTransformer::prepare_context`].
pub struct FluxPreparedContext {
    /// Pre-projected text stream `[l_txt, hidden]` on GPU.
    pub txt_emb: GpuTensor,
    pub l_txt: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    /// Precomputed `vector_in(pooled_clip)` on CPU `[hidden]`.
    pub pooled_emb: Vec<f32>,
    pub cos_buf: Buffer,
    pub sin_buf: Buffer,
}

/// Opt-in TeaCache / TaylorSeer / Rational AAA & Loewner temporal extrapolation
/// cache for [`GpuFluxTransformer`].
///
/// Off by default (100% lossless). Enable via:
/// - `KLEARU_FLUX_TAYLOR=<f32>` (2nd-order TaylorSeer extrapolation by default;
///   override mode via `KLEARU_FLUX_TAYLOR_MODE=taylor|aaa|loewner` or
///   `KLEARU_TAYLOR_MODE=taylor|aaa|loewner`)
/// - `KLEARU_FLUX_TEACACHE=<f32>` (0th-order classic TeaCache by default; override via
///   `KLEARU_FLUX_TAYLOR_ORDER=0|1|2`, `KLEARU_TAYLOR_ORDER=0|1|2`,
///   `KLEARU_FLUX_TAYLOR_MODE`, or `KLEARU_TAYLOR_MODE`).
pub struct FluxTeaCache {
    pub threshold: f32,
    pub order: crate::temporal_cache::TaylorOrder,
    pub mode: crate::temporal_cache::ExtrapolationMode,
    prev_vec: Option<Vec<f32>>,
    accum_delta: f32,
    step_idx: usize,
    /// Newest-first ring of `(detached residual, step_idx)` up to `mode.max_history()`.
    history: Vec<(GpuTensor, usize)>,
    /// Newest-first CPU `vec_cond` snapshots at cached keyframes (only populated for rational modes).
    cond_history: Vec<Vec<f32>>,
    pub hits: usize,
    pub total: usize,
}

impl FluxTeaCache {
    pub fn new(threshold: f32) -> Self {
        Self::with_order(threshold, crate::temporal_cache::TaylorOrder::Zero)
    }

    pub fn with_order(threshold: f32, order: crate::temporal_cache::TaylorOrder) -> Self {
        Self::with_mode(threshold, crate::temporal_cache::ExtrapolationMode::Taylor(order))
    }

    pub fn with_mode(threshold: f32, mode: crate::temporal_cache::ExtrapolationMode) -> Self {
        let cap = mode.max_history();
        Self {
            threshold,
            order: mode.taylor_order(),
            mode,
            prev_vec: None,
            accum_delta: 0.0,
            step_idx: 0,
            history: Vec::with_capacity(cap),
            cond_history: if mode.is_rational() {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            },
            hits: 0,
            total: 0,
        }
    }

    /// Build from `KLEARU_FLUX_TAYLOR=<f32>` (default 2nd-order TaylorSeer) or
    /// legacy `KLEARU_FLUX_TEACACHE=<f32>` (default 0th-order TeaCache), honoring
    /// `KLEARU_FLUX_TAYLOR_MODE` / `KLEARU_TAYLOR_MODE` (`taylor|aaa|loewner`).
    pub fn from_env() -> Option<Self> {
        use crate::temporal_cache::{ExtrapolationMode, TaylorOrder};
        if let Some(t) = std::env::var("KLEARU_FLUX_TAYLOR")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            let mode = ExtrapolationMode::from_env_keys(
                "KLEARU_FLUX_TAYLOR_MODE",
                "KLEARU_FLUX_TAYLOR_ORDER",
                TaylorOrder::Second,
            );
            return Some(Self::with_mode(t, mode));
        }
        std::env::var("KLEARU_FLUX_TEACACHE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|t| {
                let mode = ExtrapolationMode::from_env_keys(
                    "KLEARU_FLUX_TAYLOR_MODE",
                    "KLEARU_FLUX_TAYLOR_ORDER",
                    TaylorOrder::Zero,
                );
                Self::with_mode(t, mode)
            })
    }

    fn rel_l1(a: &[f32], b: &[f32]) -> f32 {
        let (mut num, mut den) = (0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b) {
            num += (x - y).abs() as f64;
            den += y.abs() as f64;
        }
        if den > 1e-12 { (num / den) as f32 } else { f32::INFINITY }
    }

    fn should_skip(&mut self, vec_cond: &[f32], can_skip: bool, expected_elems: usize) -> bool {
        self.total += 1;
        let delta = match &self.prev_vec {
            Some(prev) if prev.len() == vec_cond.len() => Self::rel_l1(vec_cond, prev),
            _ => f32::INFINITY,
        };
        self.prev_vec = Some(vec_cond.to_vec());
        if self
            .history
            .first()
            .is_some_and(|(r, _)| r.elements() != expected_elems)
        {
            self.history.clear();
            self.cond_history.clear();
        }
        let has_cache = !self.history.is_empty();
        if can_skip && has_cache && (self.accum_delta + delta) < self.threshold {
            self.accum_delta += delta;
            self.hits += 1;
            true
        } else {
            self.accum_delta = 0.0;
            false
        }
    }

    fn apply_cached_residual(&mut self, img: &mut GpuTensor) {
        use crate::temporal_cache::extrapolate_gpu_with_mode;
        let target_step = self.step_idx;
        if !self.mode.is_zero_order() && self.history.len() >= 2 {
            let refs: Vec<(&GpuTensor, usize)> =
                self.history.iter().map(|(t, s)| (t, *s)).collect();
            let pred = if self.mode.is_rational() && self.cond_history.len() == self.history.len()
            {
                let cond_refs: Vec<&[f32]> =
                    self.cond_history.iter().map(|c| c.as_slice()).collect();
                extrapolate_gpu_with_mode(&refs, Some(&cond_refs), target_step, self.mode)
            } else {
                extrapolate_gpu_with_mode(&refs, None, target_step, self.mode)
            };
            eadd_f16_gpu(img, &pred);
        } else {
            eadd_f16_gpu(img, &self.history[0].0);
        }
        self.step_idx += 1;
    }

    fn store_residual(&mut self, res: GpuTensor) {
        let max_hist = self.mode.max_history();
        self.history.insert(0, (res, self.step_idx));
        if self.history.len() > max_hist {
            self.history.truncate(max_hist);
        }
        if self.mode.is_rational() {
            if let Some(cond) = &self.prev_vec {
                self.cond_history.insert(0, cond.clone());
                self.cond_history.truncate(max_hist);
            }
        }
        self.step_idx += 1;
    }
}

// ============================================================================
// Top-level GPU transformer
// ============================================================================

pub struct GpuFluxTransformer {
    cfg: FluxConfig,
    img_in: GpuLinear,
    txt_in: GpuLinear,
    time_in: MLPEmbedder,
    vector_in: MLPEmbedder,
    guidance_in: Option<MLPEmbedder>,
    double_blocks: Vec<GpuDoubleBlock>,
    single_blocks: Vec<GpuSingleBlock>,
    final_layer: GpuFinalLayer,
    /// `[6 * hidden]` zeros table so `layer_norm_modulate_f16_gpu_out` applies
    /// Flux's standalone AdaLN modulation cleanly in a single fused kernel.
    ln_zeros_6: Buffer,
    rope_cache: Mutex<Option<((usize, usize, usize), Buffer, Buffer)>>,
}

impl GpuFluxTransformer {
    /// Build from a (CPU-loaded) [`FluxTransformer`], uploading weights to GPU
    /// (respecting `KLEARU_WEIGHT_QUANT=q8|q4|bf16`).
    pub fn from_cpu(m: &FluxTransformer) -> Self {
        let h = m.cfg.hidden_size;
        let quant = WeightQuant::from_env();
        let adaln_rank = flux_adaln_rank_from_env();
        Self {
            cfg: m.cfg.clone(),
            img_in: GpuLinear::from_cpu(&m.img_in, WeightQuant::Bf16),
            txt_in: GpuLinear::from_cpu(&m.txt_in, WeightQuant::Bf16),
            time_in: m.time_in.clone(),
            vector_in: m.vector_in.clone(),
            guidance_in: m.guidance_in.clone(),
            double_blocks: m
                .double_blocks
                .iter()
                .map(|b| GpuDoubleBlock::from_cpu(b, quant, adaln_rank))
                .collect(),
            single_blocks: m
                .single_blocks
                .iter()
                .map(|b| GpuSingleBlock::from_cpu(b, quant, adaln_rank))
                .collect(),
            final_layer: GpuFinalLayer::from_cpu(&m.final_layer, adaln_rank),
            ln_zeros_6: upload_f32_as_f16_buffer(&vec![0.0_f32; 6 * h]),
            rope_cache: Mutex::new(None),
        }
    }

    /// Load weights directly to GPU from a checkpoint component, block by
    /// block, dropping each CPU block's f32 after converting it to bf16/Q8/Q4/SvdQ4.
    pub fn load(cfg: FluxConfig, comp: &crate::weight::loader::ComponentTensors) -> crate::Result<Self> {
        let h = cfg.hidden_size;
        let quant = WeightQuant::from_env();
        let adaln_rank = flux_adaln_rank_from_env();
        if !matches!(quant, WeightQuant::Bf16) || adaln_rank.is_some() {
            tracing::info!(?quant, ?adaln_rank, "flux: loading compressed transformer weights");
        }
        let load_lin = |prefix: &str, in_f: usize, out_f: usize, bias: bool| -> crate::Result<GpuLinear> {
            let mut l = Linear::new(in_f, out_f, bias);
            l.load(comp, prefix)?;
            Ok(GpuLinear::from_cpu(&l, WeightQuant::Bf16))
        };
        let img_in = load_lin("img_in", cfg.in_channels * cfg.patch_size * cfg.patch_size, h, true)?;
        let txt_in = load_lin("txt_in", cfg.t5_dim, h, true)?;
        let mut time_in = MLPEmbedder::new(cfg.time_emb_dim, h);
        time_in.load(comp, "time_in")?;
        let mut vector_in = MLPEmbedder::new(cfg.pooled_clip_dim, h);
        vector_in.load(comp, "vector_in")?;
        let guidance_in = if cfg.guidance_embeds {
            let mut g = MLPEmbedder::new(cfg.time_emb_dim, h);
            g.load(comp, "guidance_in")?;
            Some(g)
        } else {
            None
        };
        let mut double_blocks = Vec::with_capacity(cfg.num_double_blocks);
        for i in 0..cfg.num_double_blocks {
            let mut b = DoubleBlock::new(&cfg);
            b.load(comp, i)?;
            double_blocks.push(GpuDoubleBlock::from_cpu(&b, quant, adaln_rank));
        }
        let mut single_blocks = Vec::with_capacity(cfg.num_single_blocks);
        for i in 0..cfg.num_single_blocks {
            let mut b = SingleBlock::new(&cfg);
            b.load(comp, i)?;
            single_blocks.push(GpuSingleBlock::from_cpu(&b, quant, adaln_rank));
        }
        let mut fl = FinalLayer::new(&cfg);
        fl.load(comp)?;
        Ok(Self {
            cfg: cfg.clone(),
            img_in,
            txt_in,
            time_in,
            vector_in,
            guidance_in,
            double_blocks,
            single_blocks,
            final_layer: GpuFinalLayer::from_cpu(&fl, adaln_rank),
            ln_zeros_6: upload_f32_as_f16_buffer(&vec![0.0_f32; 6 * h]),
            rope_cache: Mutex::new(None),
        })
    }

    fn rope_buffers(&self, l_txt: usize, h_p: usize, w_p: usize) -> (Buffer, Buffer) {
        let rope_key = (l_txt, h_p, w_p);
        let mut guard = self.rope_cache.lock().unwrap();
        if let Some((_, cb, sb)) = guard.as_ref().filter(|(k, _, _)| *k == rope_key) {
            return (cb.clone(), sb.clone());
        }
        let mut seq_ids: Vec<(u32, u32, u32)> = Vec::with_capacity(l_txt + h_p * w_p);
        for _ in 0..l_txt { seq_ids.push((0, 0, 0)); }
        for hi in 0..h_p {
            for wi in 0..w_p { seq_ids.push((0, hi as u32, wi as u32)); }
        }
        let (cos, sin) = build_rope_2d(&seq_ids, self.cfg.head_dim, self.cfg.axes_dim, self.cfg.rope_theta);
        let cb = upload_f32_as_f16_buffer(&cos);
        let sb = upload_f32_as_f16_buffer(&sin);
        *guard = Some((rope_key, cb.clone(), sb.clone()));
        (cb, sb)
    }

    /// Precompute timestep-independent prompt state (`txt_in`, `vector_in`, RoPE)
    /// once per prompt so multi-step loops don't re-upload/re-project T5 every step.
    pub fn prepare_context(
        &self,
        t5_embed: &[f32],
        l_txt: usize,
        pooled_clip: &[f32],
        latent_h: usize,
        latent_w: usize,
    ) -> FluxPreparedContext {
        let p = self.cfg.patch_size;
        let (h_p, w_p) = (latent_h / p, latent_w / p);
        let (cos_buf, sin_buf) = self.rope_buffers(l_txt, h_p, w_p);
        let pooled_emb = self.vector_in.forward(pooled_clip);
        let t5_gpu = GpuTensor::upload_f32_as_f16(vec![l_txt, self.cfg.t5_dim], t5_embed);
        begin_batch();
        let txt_proj = self.txt_in.forward(&t5_gpu, l_txt);
        flush();
        // Detach from scratch pool so the persistent prompt buffer isn't recycled.
        let shape = txt_proj.shape.clone();
        let dtype = txt_proj.dtype;
        let txt_emb = GpuTensor::from_buffer(txt_proj.into_buffer(), shape, dtype);
        FluxPreparedContext {
            txt_emb,
            l_txt,
            latent_h,
            latent_w,
            pooled_emb,
            cos_buf,
            sin_buf,
        }
    }

    /// Forward pass using a precomputed [`FluxPreparedContext`] and optional [`FluxTeaCache`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_with_cache(
        &self,
        latent: &[f32],
        ctx: &FluxPreparedContext,
        timestep: f32,
        guidance: f32,
        mut cache: Option<&mut FluxTeaCache>,
        can_skip: bool,
    ) -> Vec<f32> {
        let force_f32 = std::env::var_os("KLEARU_FLUX_F32_SGEMM").is_some();
        let _f32_guard = scoped_f32_sgemm(force_f32);
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let p = cfg.patch_size;
        let (latent_h, latent_w) = (ctx.latent_h, ctx.latent_w);
        let (h_p, w_p) = (latent_h / p, latent_w / p);
        let l_img = h_p * w_p;
        let l_txt = ctx.l_txt;
        let in_c = cfg.in_channels;
        let patch_dim = in_c * p * p;

        // ---- patchify (CPU) ----
        let mut img_tokens = vec![0.0_f32; l_img * patch_dim];
        for hi in 0..h_p {
            for wi in 0..w_p {
                let toff = (hi * w_p + wi) * patch_dim;
                let mut kk = 0;
                for c in 0..in_c {
                    for dy in 0..p {
                        for dx in 0..p {
                            let li = c * latent_h * latent_w + (hi * p + dy) * latent_w + (wi * p + dx);
                            img_tokens[toff + kk] = latent[li];
                            kk += 1;
                        }
                    }
                }
            }
        }

        // ---- conditioning vec (CPU) ----
        let t_emb = timestep_embedding(timestep, cfg.time_emb_dim, 10_000.0);
        let mut vec_cond = self.time_in.forward(&t_emb);
        for (a, b) in vec_cond.iter_mut().zip(ctx.pooled_emb.iter()) { *a += b; }
        if let Some(gi) = &self.guidance_in {
            let g_emb = timestep_embedding(guidance * 1000.0, cfg.time_emb_dim, 10_000.0);
            let g = gi.forward(&g_emb);
            for (a, b) in vec_cond.iter_mut().zip(g.iter()) { *a += b; }
        }
        let skip = cache
            .as_deref_mut()
            .is_some_and(|tc| tc.should_skip(&vec_cond, can_skip, l_img * h));
        for v in vec_cond.iter_mut() { *v /= 1.0 + (-*v).exp(); } // silu

        let img_tok_gpu = GpuTensor::upload_f32_as_f16(vec![l_img, patch_dim], &img_tokens);
        let vec_silu = GpuTensor::upload_f32_as_f16(vec![1, h], &vec_cond);

        begin_batch();
        let mut img = self.img_in.forward(&img_tok_gpu, l_img);

        let img_final = if skip {
            cache
                .as_deref_mut()
                .unwrap()
                .apply_cached_residual(&mut img);
            img
        } else {
            let img_in_saved = if cache.is_some() { Some(img.clone_data()) } else { None };
            let mut txt = ctx.txt_emb.clone_data();
            let l_total = l_txt + l_img;
            let fmm_plan = if l_total >= 64 {
                match crate::exotic_attn::ExoticAttnMode::from_env() {
                    crate::exotic_attn::ExoticAttnMode::Fmm(base_cfg) if h_p > 0 && w_p > 0 => {
                        let fmm_cfg = crate::exotic_attn::FmmConfig::image_2d(
                            h_p,
                            w_p,
                            base_cfg.leaf_h,
                            base_cfg.leaf_w,
                        )
                        .with_text(l_txt, false);
                        Some(crate::exotic_attn::FmmTreePlan::build(fmm_cfg))
                    }
                    _ => None,
                }
            } else {
                None
            };

            // ---- double blocks ----
            for blk in &self.double_blocks {
                blk.forward(
                    &mut img, l_img, &mut txt, l_txt, &vec_silu,
                    &ctx.cos_buf, &ctx.sin_buf, &self.ln_zeros_6,
                    fmm_plan.as_ref(),
                );
            }

            // ---- concat → single blocks ----
            let mut joint = concat_tokens(&txt, l_txt, &img, l_img, h);
            drop(txt);
            drop(img);
            for blk in &self.single_blocks {
                blk.forward(
                    &mut joint, l_total, &vec_silu, &ctx.cos_buf, &ctx.sin_buf,
                    &self.ln_zeros_6, fmm_plan.as_ref(),
                );
            }

            let img_f = GpuTensor::new_f16(vec![l_img, h]);
            blit_copy_f16(&joint.buffer, l_txt * h, &img_f.buffer, 0, l_img * h);
            drop(joint);

            if let (Some(tc), Some(img_in_tok)) = (cache, img_in_saved) {
                let mut res = img_f.clone_data();
                eadd_scaled_f16_gpu(&mut res, &img_in_tok, -1.0);
                // Detach cached residual from the scratch buffer pool so it survives across steps.
                let shape = res.shape.clone();
                let dtype = res.dtype;
                let res_owned = GpuTensor::from_buffer(res.into_buffer(), shape, dtype);
                tc.store_residual(res_owned);
            }
            img_f
        };

        let img_out = self
            .final_layer
            .forward(&img_final, l_img, &vec_silu, &self.ln_zeros_6)
            .download_to_f32();

        // ---- unpatchify (CPU) ----
        let out_c = cfg.out_channels;
        let p2c = out_c * p * p;
        let mut out = vec![0.0_f32; out_c * latent_h * latent_w];
        for hi in 0..h_p {
            for wi in 0..w_p {
                let tidx = hi * w_p + wi;
                let mut kk = 0;
                for c in 0..out_c {
                    for dy in 0..p {
                        for dx in 0..p {
                            let li = c * latent_h * latent_w + (hi * p + dy) * latent_w + (wi * p + dx);
                            out[li] = img_out[tidx * p2c + kk];
                            kk += 1;
                        }
                    }
                }
            }
        }
        out
    }

    /// One forward pass — same signature/semantics as the CPU
    /// [`FluxTransformer::forward`]. Returns `[out_c, H, W]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        latent: &[f32], latent_h: usize, latent_w: usize,
        t5_embed: &[f32], l_txt: usize,
        pooled_clip: &[f32],
        timestep: f32, guidance: f32,
    ) -> Vec<f32> {
        let ctx = self.prepare_context(t5_embed, l_txt, pooled_clip, latent_h, latent_w);
        self.forward_prepared_with_cache(latent, &ctx, timestep, guidance, None, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> FluxConfig {
        FluxConfig {
            in_channels: 4,
            out_channels: 4,
            hidden_size: 32,
            num_heads: 4,
            head_dim: 8,
            mlp_ratio: 2,
            num_double_blocks: 2,
            num_single_blocks: 2,
            patch_size: 2,
            time_emb_dim: 8,
            pooled_clip_dim: 8,
            t5_dim: 16,
            guidance_embeds: false,
            rope_theta: 100.0,
            axes_dim: (2, 3, 3),
        }
    }

    fn fill(weight: &mut [f32], seed: f32) {
        for (i, w) in weight.iter_mut().enumerate() {
            *w = ((i as f32 * seed).sin()) * 0.05;
        }
    }

    fn randomize(m: &mut FluxTransformer) {
        let mut s = 0.11_f32;
        let mut next = || { s += 0.013; s };
        let mut do_lin = |l: &mut Linear| {
            fill(&mut l.weight, next());
            if let Some(b) = l.bias.as_mut() { fill(b, next()); }
        };
        do_lin(&mut m.img_in);
        do_lin(&mut m.txt_in);
        for e in [&mut m.time_in, &mut m.vector_in] {
            do_lin(&mut e.in_layer);
            do_lin(&mut e.out_layer);
        }
        for blk in m.double_blocks.iter_mut() {
            do_lin(&mut blk.img_mod.linear); do_lin(&mut blk.img_attn_qkv);
            do_lin(&mut blk.img_attn_proj); do_lin(&mut blk.img_mlp_0); do_lin(&mut blk.img_mlp_2);
            do_lin(&mut blk.txt_mod.linear); do_lin(&mut blk.txt_attn_qkv);
            do_lin(&mut blk.txt_attn_proj); do_lin(&mut blk.txt_mlp_0); do_lin(&mut blk.txt_mlp_2);
            for nq in [&mut blk.img_attn_norm_q.scale, &mut blk.img_attn_norm_k.scale,
                       &mut blk.txt_attn_norm_q.scale, &mut blk.txt_attn_norm_k.scale] {
                for v in nq.iter_mut() { *v = 1.0; }
            }
        }
        for blk in m.single_blocks.iter_mut() {
            do_lin(&mut blk.modulation.linear); do_lin(&mut blk.linear1); do_lin(&mut blk.linear2);
            for nq in [&mut blk.norm_q.scale, &mut blk.norm_k.scale] {
                for v in nq.iter_mut() { *v = 1.0; }
            }
        }
        fill(&mut m.final_layer.ada_ln_modulation.weight, next());
        if let Some(b) = m.final_layer.ada_ln_modulation.bias.as_mut() { fill(b, next()); }
        fill(&mut m.final_layer.linear.weight, next());
        if let Some(b) = m.final_layer.linear.bias.as_mut() { fill(b, next()); }
    }

    /// Loads the real flux_dev transformer to GPU and runs one forward at a
    /// modest resolution — validates the production `load()` (12B params → GPU
    /// bf16, prefix correctness) and the forward at real scale (finite, no OOM).
    /// Gated on `KLEARU_FLUX_REAL=1` + the checkpoint being present. Run with
    /// `--release`.
    #[test]
    fn real_flux_load_and_forward() {
        if std::env::var("KLEARU_FLUX_REAL").is_err() {
            eprintln!("SKIP real_flux_load_and_forward (set KLEARU_FLUX_REAL=1)");
            return;
        }
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/flux_dev.safetensors");
        if !path.exists() {
            eprintln!("SKIP: {} not present", path.display());
            return;
        }
        use crate::weight::flux_checkpoint::transformer_component_from_loader;
        use crate::weight::SingleFileLoader;
        let loader = SingleFileLoader::open(&path).expect("open flux bundle");
        let comp = transformer_component_from_loader(&loader).expect("transformer comp");
        let cfg = FluxConfig::flux_dev();
        let t0 = std::time::Instant::now();
        let gpu = GpuFluxTransformer::load(cfg.clone(), &comp).expect("load to GPU");
        eprintln!("[flux-real] loaded 12B transformer to GPU in {:.1}s", t0.elapsed().as_secs_f32());
        drop(comp);
        drop(loader);

        // 512² → latent 64×64; l_txt = 512 (real T5 length).
        let (lh, lw) = (64usize, 64usize);
        let l_txt = 512usize;
        let latent: Vec<f32> = (0..cfg.in_channels * lh * lw).map(|i| (i as f32 * 0.001).sin()).collect();
        let t5: Vec<f32> = (0..l_txt * cfg.t5_dim).map(|i| (i as f32 * 0.0007).cos() * 0.1).collect();
        let pooled: Vec<f32> = (0..cfg.pooled_clip_dim).map(|i| (i as f32 * 0.01).sin() * 0.1).collect();
        let f0 = std::time::Instant::now();
        let out = gpu.forward(&latent, lh, lw, &t5, l_txt, &pooled, 0.8, 3.5);
        let nan = out.iter().filter(|v| !v.is_finite()).count();
        eprintln!("[flux-real] one forward in {:.1}s, out.len={}, nonfinite={nan}", f0.elapsed().as_secs_f32(), out.len());
        assert_eq!(out.len(), cfg.out_channels * lh * lw);
        assert_eq!(nan, 0, "real Flux GPU forward produced NaN/Inf");
    }

    #[test]
    fn gpu_flux_matches_cpu() {
        let cfg = tiny_cfg();
        let mut cpu = FluxTransformer::from_config(cfg.clone());
        randomize(&mut cpu);
        let gpu = GpuFluxTransformer::from_cpu(&cpu);

        let (lh, lw) = (4usize, 4usize);
        let l_txt = 3usize;
        let latent: Vec<f32> = (0..cfg.in_channels * lh * lw).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let t5: Vec<f32> = (0..l_txt * cfg.t5_dim).map(|i| (i as f32 * 0.07).cos() * 0.2).collect();
        let pooled: Vec<f32> = (0..cfg.pooled_clip_dim).map(|i| (i as f32 * 0.1).sin() * 0.2).collect();

        let cpu_out = cpu.forward(&latent, lh, lw, &t5, l_txt, &pooled, 0.5, 1.0);
        let gpu_out = gpu.forward(&latent, lh, lw, &t5, l_txt, &pooled, 0.5, 1.0);
        assert_eq!(cpu_out.len(), gpu_out.len());
        let mut dot = 0.0f64; let mut nc = 0.0f64; let mut ng = 0.0f64;
        for (c, g) in cpu_out.iter().zip(gpu_out.iter()) {
            dot += *c as f64 * *g as f64; nc += (*c as f64).powi(2); ng += (*g as f64).powi(2);
        }
        let cos = dot / (nc.sqrt() * ng.sqrt() + 1e-12);
        println!("gpu_flux cos={cos:.6}");
        assert!(cos > 0.999, "gpu/cpu Flux transformer cosine too low: {cos}");
    }
}
