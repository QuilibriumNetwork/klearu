//! Metal GPU path for the Krea 2 transformer.
//!
//! Mirrors [`super::model`], the f32 CPU oracle, with one deliberate change of
//! layout: the joint sequence is **image first**, `[image | text | padding]`,
//! where diffusers uses `[text | image]`. Nothing in a block depends on token
//! order — attention has no causal mask and rotary phases come from explicit
//! positions (text tokens all sit at the origin) — so the reorder is exact,
//! and it buys two things:
//!
//! * The final layer reads the image rows as a contiguous prefix.
//! * Padding rows go at the end, where limiting attention's key length to the
//!   real rows masks them exactly. That lets both CFG branches run at one
//!   sequence length even though their prompts differ, so the second branch
//!   reuses the first branch's pooled buffers instead of allocating its own.
//!
//! Storage is bf16 (`GpuDtype::F16` — see `feedback_metal_bf16_constraints`).
//! Norm scales stay f32 on the GPU: they are stored zero-centred and the
//! effective `1 + w` does not survive bf16.
//!
//! Gated by `feature = "metal"` at the module declaration.

use metal::Buffer;

use super::config::Krea2Config;
use super::model::{check_inventory, get_checked, image_positions, Rope, TimeEmbed};
use crate::metal_backend::{
    begin_batch, blit_copy_f16, eadd_f16_gpu, eadd_scaled_f16_gpu, final_modulate_f16_gpu,
    flash_attention_best_f16_gpu, flash_attention_gqa_f16_gpu,
    flash_attention_gqa_strided_d128_gpu, gate_rows_add_f16_gpu, gelu_f16_gpu, gqa_repeat_f16_gpu,
    permute_hl_to_lh_f16_gpu, permute_lh_to_hl_f16_gpu, rms_norm_wf32_f16_gpu,
    rms_norm_wf32_modulate_f16_gpu_out, rope_pairs_f16_gpu, scoped_f32_sgemm,
    sgemm_quant_epilogue_gpu, sigmoid_gate_f16_gpu, split_4_f16_gpu, swiglu_split_f16_gpu,
    upload_bf16_bytes, upload_f32_as_f16_buffer, upload_f32_buffer, zero_range_gpu, AttentionMask,
    GpuQuantWeight, GpuTensor, ModLayout,
};
use crate::wan::gpu::prof;
use crate::weight::loader::ComponentTensors;
use crate::weight::quant::WeightQuant;
use crate::{DiffusionError, Result};

/// Diagnostic magnitude probes: `KLEARU_KREA2_MAG=1` records the largest
/// |value| at each matmul boundary in every block and prints, per forward,
/// each site's peak against fp16's 65504 — the limit of the MPS f16 matmul
/// path these tensors pass through. Each probe downloads its tensor, so a
/// probed forward is several times slower.
pub mod mag {
    use std::cell::{Cell, RefCell};

    use crate::metal_backend::GpuTensor;

    thread_local! {
        static ON: Cell<bool> = Cell::new(std::env::var_os("KLEARU_KREA2_MAG").is_some());
        static BLOCK: Cell<usize> = const { Cell::new(0) };
        /// (site, block, max |finite value|, non-finite count)
        static SEEN: RefCell<Vec<(&'static str, usize, f32, usize)>> = const { RefCell::new(Vec::new()) };
    }

    pub fn on() -> bool {
        ON.with(|v| v.get())
    }

    /// Switch probing on or off at runtime, e.g. to rerun one failing forward.
    pub fn set_on(v: bool) {
        ON.with(|c| c.set(v));
    }

    pub fn set_block(i: usize) {
        BLOCK.with(|b| b.set(i));
    }

    /// Drop what earlier passes (e.g. the text head's) recorded.
    pub fn reset() {
        SEEN.with(|s| s.borrow_mut().clear());
    }

    /// Record the first `n` elements of `t` under `site`.
    pub fn probe(site: &'static str, t: &GpuTensor, n: usize) {
        if !on() {
            return;
        }
        let v = t.download_to_f32();
        let (mut max, mut bad) = (0.0f32, 0usize);
        for &a in &v[..n] {
            if a.is_finite() { max = max.max(a.abs()) } else { bad += 1 }
        }
        let block = BLOCK.with(|b| b.get());
        SEEN.with(|s| s.borrow_mut().push((site, block, max, bad)));
    }

    /// Print each site's peak (and the first non-finite site), then reset.
    pub fn report() {
        if !on() {
            return;
        }
        let seen = SEEN.with(|s| std::mem::take(&mut *s.borrow_mut()));
        let mut sites: Vec<&'static str> = Vec::new();
        for (site, ..) in &seen {
            if !sites.contains(site) {
                sites.push(site);
            }
        }
        println!("[krea2 mag] per-site peak |value| (fp16 max 65504):");
        for site in sites {
            let (blk, max) = seen
                .iter()
                .filter(|e| e.0 == site)
                .map(|e| (e.1, e.2))
                .fold((0, 0.0f32), |acc, e| if e.1 > acc.1 { e } else { acc });
            println!("  {site:10} {max:12.1} (block {blk})");
        }
        if let Some((site, blk, _, bad)) = seen.iter().find(|e| e.3 > 0) {
            println!("  first non-finite: {site} in block {blk} ({bad} values)");
        }
    }
}

/// Linear layer stored directly in row-major `[out, in]` layout as either
/// lossless `bf16` or block-32 quantized `Q8_0` / `Q4_0` (`KLEARU_WEIGHT_QUANT=q8|q4`),
/// executed via native Apple7 NT hardware-MMA kernels with fused bias epilogues
/// and zero load-time transpose overhead.
pub struct GpuLinear {
    pub weight: GpuQuantWeight,
    pub bias: Option<Buffer>,
    pub in_f: usize,
    pub out_f: usize,
}

impl GpuLinear {
    /// Load `{p}.weight` (+ `{p}.bias`) directly into GPU memory using `quant`.
    pub fn load_with_quant(
        comp: &ComponentTensors,
        p: &str,
        in_f: usize,
        out_f: usize,
        bias: bool,
        quant: WeightQuant,
    ) -> Result<Self> {
        let name = format!("{p}.weight");
        expect_numel(comp, &name, in_f * out_f)?;
        let raw = comp.get_bf16(&name)?;
        let weight = GpuQuantWeight::from_bf16_bytes(&raw, out_f, in_f, quant);
        drop(raw);
        let bias = if bias {
            let name = format!("{p}.bias");
            expect_numel(comp, &name, out_f)?;
            Some(upload_bf16_bytes(&comp.get_bf16(&name)?))
        } else {
            None
        };
        Ok(Self { weight, bias, in_f, out_f })
    }

    pub fn load(comp: &ComponentTensors, p: &str, in_f: usize, out_f: usize, bias: bool) -> Result<Self> {
        Self::load_with_quant(comp, p, in_f, out_f, bias, WeightQuant::Bf16)
    }

    /// Load and vertically fuse multiple bias-free linears sharing `in_f` into
    /// a single row-major `[sum(out_i), in_f]` GPU weight (`bf16`, `Q8_0`, or `Q4_0`)
    /// with zero load-time transpose.
    pub fn load_fused_with_quant(
        comp: &ComponentTensors,
        parts: &[(&str, usize)],
        in_f: usize,
        quant: WeightQuant,
    ) -> Result<Self> {
        let out_total: usize = parts.iter().map(|&(_, o)| o).sum();
        for &(p, out_f) in parts {
            expect_numel(comp, &format!("{p}.weight"), in_f * out_f)?;
        }
        let mut raw_all = Vec::with_capacity(out_total * in_f * 2);
        for &(p, out_f) in parts {
            let raw = comp.get_bf16(&format!("{p}.weight"))?;
            debug_assert_eq!(raw.len(), in_f * out_f * 2);
            raw_all.extend_from_slice(&raw);
        }
        let weight = GpuQuantWeight::from_bf16_bytes(&raw_all, out_total, in_f, quant);
        Ok(Self { weight, bias: None, in_f, out_f: out_total })
    }

    pub fn load_fused(comp: &ComponentTensors, parts: &[(&str, usize)], in_f: usize) -> Result<Self> {
        Self::load_fused_with_quant(comp, parts, in_f, WeightQuant::Bf16)
    }

    /// `y[m, out] = x[:m] · W^T (+ b)` with single-dispatch fused bias epilogue
    /// and automatic chunking inside `sgemm_quant_epilogue_gpu`.
    pub fn forward(&self, x: &GpuTensor, m: usize) -> GpuTensor {
        debug_assert!(x.elements() >= m * self.in_f);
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

/// Attention work per GPU dispatch, in FLOPs: ~0.5 s at the register
/// kernel's ~2.75 TF/s, comfortably inside the GPU watchdog's patience.
/// `KLEARU_KREA2_ATTN_FLOPS` overrides it (read once per thread — `getenv`
/// takes a process-wide lock).
fn attn_flops_per_call() -> f64 {
    thread_local! {
        static V: f64 = std::env::var("KLEARU_KREA2_ATTN_FLOPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.5e12);
    }
    V.with(|v| *v)
}

fn expect_numel(comp: &ComponentTensors, name: &str, want: usize) -> Result<()> {
    match comp.numel(name) {
        None => Err(DiffusionError::MissingTensor(name.to_string())),
        Some(n) if n != want => Err(DiffusionError::ShapeMismatch {
            expected: format!("{want} elements in {name}"),
            got: format!("{n}"),
        }),
        _ => Ok(()),
    }
}

/// Zero-centred RMSNorm with its `1 + w` multiplier held in f32.
pub struct GpuRmsNorm {
    pub weight: Buffer,
    pub dim: usize,
    pub eps: f32,
}

impl GpuRmsNorm {
    pub fn load(comp: &ComponentTensors, name: &str, dim: usize, eps: f32) -> Result<Self> {
        let w: Vec<f32> = get_checked(comp, name, dim)?.iter().map(|v| 1.0 + v).collect();
        Ok(Self { weight: upload_f32_buffer(&w), dim, eps })
    }

    pub fn forward(&self, x: &mut GpuTensor, rows: usize) {
        rms_norm_wf32_f16_gpu(x, &self.weight, rows, self.dim, self.eps);
    }
}

/// Rotary tables for one sequence, `[rows, head_dim]` bf16.
pub struct GpuRope {
    pub cos: Buffer,
    pub sin: Buffer,
}

impl GpuRope {
    pub fn from_cpu(r: &Rope) -> Self {
        Self { cos: upload_f32_as_f16_buffer(&r.cos), sin: upload_f32_as_f16_buffer(&r.sin) }
    }
}

/// Gated grouped-query attention.
pub struct GpuAttention {
    /// Vertically fused `[to_q | to_k | to_v | to_gate]`:
    /// `[dim, heads*dh + kv_heads*dh + kv_heads*dh + dim]`.
    pub qkvg: GpuLinear,
    pub to_out: GpuLinear,
    pub norm_q: GpuRmsNorm,
    pub norm_k: GpuRmsNorm,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl GpuAttention {
    pub fn load(
        comp: &ComponentTensors, p: &str, dim: usize, heads: usize, kv_heads: usize, eps: f32,
    ) -> Result<Self> {
        Self::load_with_quant(comp, p, dim, heads, kv_heads, eps, WeightQuant::Bf16)
    }

    pub fn load_with_quant(
        comp: &ComponentTensors, p: &str, dim: usize, heads: usize, kv_heads: usize, eps: f32,
        quant: WeightQuant,
    ) -> Result<Self> {
        let dh = dim / heads;
        let q_p = format!("{p}.to_q");
        let k_p = format!("{p}.to_k");
        let v_p = format!("{p}.to_v");
        let g_p = format!("{p}.to_gate");
        Ok(Self {
            qkvg: GpuLinear::load_fused_with_quant(
                comp,
                &[
                    (&q_p, heads * dh),
                    (&k_p, kv_heads * dh),
                    (&v_p, kv_heads * dh),
                    (&g_p, dim),
                ],
                dim,
                quant,
            )?,
            to_out: GpuLinear::load_with_quant(comp, &format!("{p}.to_out.0"), dim, dim, false, quant)?,
            norm_q: GpuRmsNorm::load(comp, &format!("{p}.norm_q.weight"), dh, eps)?,
            norm_k: GpuRmsNorm::load(comp, &format!("{p}.norm_k.weight"), dh, eps)?,
            heads,
            kv_heads,
            head_dim: dh,
        })
    }

    /// `x` holds `groups` independent sequences of `seq` rows each, all sharing
    /// valid key length `seq_kv <= seq`.
    pub fn forward(
        &self, x: &GpuTensor, groups: usize, seq: usize, seq_kv: usize, rope: Option<&GpuRope>,
    ) -> GpuTensor {
        self.forward_grouped(x, groups, seq, &[seq_kv], rope)
    }

    /// `x` holds `groups` independent sequences of `seq` rows each. Group `g`
    /// attends only over its first `seq_kvs[g]` keys (or `seq_kvs[0]` when
    /// `seq_kvs.len() == 1`); padding rows past that are zeroed and masked out
    /// per group so batched CFG (`groups == 2`) stays exact even when the
    /// conditional and unconditional prompts have different lengths.
    pub fn forward_grouped(
        &self, x: &GpuTensor, groups: usize, seq: usize, seq_kvs: &[usize], rope: Option<&GpuRope>,
    ) -> GpuTensor {
        self.forward_grouped_with_grid(x, groups, seq, seq_kvs, rope, None)
    }

    /// Like [`Self::forward_grouped`], accepting optional `(grid_h, grid_w)`
    /// image grid dimensions for opt-in `KLEARU_EXOTIC_ATTN=fmm...` on the
    /// `[image | text]` Krea 2 GPU layout (`text_at_end = true`).
    pub fn forward_grouped_with_grid(
        &self,
        x: &GpuTensor,
        groups: usize,
        seq: usize,
        seq_kvs: &[usize],
        rope: Option<&GpuRope>,
        grid: Option<(usize, usize)>,
    ) -> GpuTensor {
        assert!(seq_kvs.len() == 1 || seq_kvs.len() == groups);
        let kv_for = |g: usize| if seq_kvs.len() == 1 { seq_kvs[0] } else { seq_kvs[g] };
        for g in 0..groups {
            assert!(kv_for(g) <= seq);
        }
        let all_same_kv = seq_kvs.len() == 1 || seq_kvs.iter().all(|&kv| kv == seq_kvs[0]);
        let (h, kvh, dh) = (self.heads, self.kv_heads, self.head_dim);
        let dim = self.qkvg.in_f;
        let rows = groups * seq;

        prof::phase("attn.qkvg_matmul");
        mag::probe("attn.in", x, rows * dim);
        // Single fused GEMM for [Q | K | V | Gate] followed by a single-dispatch 4-way split.
        let qkvg = self.qkvg.forward(x, rows);
        let (mut q, mut k, v, gate) = split_4_f16_gpu(&qkvg, rows, h * dh, kvh * dh, kvh * dh, dim);
        drop(qkvg);
        for (site, t) in [("attn.q", &q), ("attn.k", &k), ("attn.v", &v), ("attn.gate", &gate)] {
            mag::probe(site, t, t.elements());
        }

        prof::phase("attn.qknorm_rope");
        self.norm_q.forward(&mut q, rows * h);
        self.norm_k.forward(&mut k, rows * kvh);
        if let Some(r) = rope {
            rope_pairs_f16_gpu(&mut q, &r.cos, &r.sin, rows, h, dh);
            rope_pairs_f16_gpu(&mut k, &r.cos, &r.sin, rows, kvh, dh);
        }
        for g in 0..groups {
            let seq_kv = kv_for(g);
            if seq_kv < seq {
                // Padding rows carry no signal, and nothing bounds what they grow
                // into over 28 blocks — f16 overflow included. The masked kernel
                // gives them P == 0, but 0 x inf is NaN in the P·V product, so
                // zero each group's padding keys and values outright.
                let off = (g * seq + seq_kv) * kvh * dh * 2;
                let len = (seq - seq_kv) * kvh * dh * 2;
                zero_range_gpu(&k.buffer, off, len);
                zero_range_gpu(&v.buffer, off, len);
            }
        }

        prof::phase("attn.flash");
        let scale = 1.0 / (dh as f32).sqrt();
        let max_flops = attn_flops_per_call();

        // Opt-in sub-quadratic GPU GQA attention (`KLEARU_EXOTIC_ATTN=maxvol|fmm`).
        let min_kv = (0..groups).map(kv_for).min().unwrap_or(0);
        let exotic_mode = if seq >= 64 && min_kv >= 64 {
            crate::exotic_attn::ExoticAttnMode::from_env()
        } else {
            crate::exotic_attn::ExoticAttnMode::None
        };
        let mut ctx = if exotic_mode != crate::exotic_attn::ExoticAttnMode::None {
            let q_dim = h * dh;
            let kv_dim = kvh * dh;
            let out_lh = GpuTensor::new_f16(vec![rows, q_dim]);
            for g in 0..groups {
                let seq_kv = kv_for(g);
                let (qg_owned, kg_owned, vg_owned);
                let (qg, kg, vg): (&GpuTensor, &GpuTensor, &GpuTensor) =
                    if groups == 1 && seq_kv == seq {
                        (&q, &k, &v)
                    } else {
                        qg_owned = GpuTensor::new_f16(vec![seq_kv, q_dim]);
                        kg_owned = GpuTensor::new_f16(vec![seq_kv, kv_dim]);
                        vg_owned = GpuTensor::new_f16(vec![seq_kv, kv_dim]);
                        blit_copy_f16(&q.buffer, g * seq * q_dim, &qg_owned.buffer, 0, seq_kv * q_dim);
                        blit_copy_f16(&k.buffer, g * seq * kv_dim, &kg_owned.buffer, 0, seq_kv * kv_dim);
                        blit_copy_f16(&v.buffer, g * seq * kv_dim, &vg_owned.buffer, 0, seq_kv * kv_dim);
                        (&qg_owned, &kg_owned, &vg_owned)
                    };
                let og = match exotic_mode {
                    crate::exotic_attn::ExoticAttnMode::MaxVolAca(cfg) => {
                        crate::exotic_attn::maxvol_aca_attention_gpu(
                            qg, kg, vg, seq_kv, h, kvh, dh, &cfg,
                        )
                    }
                    crate::exotic_attn::ExoticAttnMode::Fmm(base_cfg) => {
                        let resolved = grid
                            .filter(|&(gh, gw)| gh > 0 && gw > 0 && gh * gw <= seq_kv)
                            .map(|(gh, gw)| (gh, gw, seq_kv - gh * gw, true))
                            .or_else(|| {
                                crate::layers::attention::infer_grid_2d(seq_kv)
                                    .map(|(gh, gw)| (gh, gw, 0, true))
                            });
                        if let Some((gh, gw, text_len, text_at_end)) = resolved {
                            let fmm_cfg = crate::exotic_attn::FmmConfig::image_2d(
                                gh,
                                gw,
                                base_cfg.leaf_h,
                                base_cfg.leaf_w,
                            )
                            .with_text(text_len, text_at_end);
                            let plan = crate::exotic_attn::FmmTreePlan::build(fmm_cfg);
                            crate::exotic_attn::fmm_attention_gpu(qg, kg, vg, h, kvh, dh, &plan)
                        } else {
                            let fallback = crate::exotic_attn::MaxVolAcaConfig::default();
                            crate::exotic_attn::maxvol_aca_attention_gpu(
                                qg, kg, vg, seq_kv, h, kvh, dh, &fallback,
                            )
                        }
                    }
                    crate::exotic_attn::ExoticAttnMode::None => unreachable!(),
                };
                blit_copy_f16(&og.buffer, 0, &out_lh.buffer, g * seq * q_dim, seq_kv * q_dim);
                if seq_kv < seq {
                    let pad_off = (g * seq + seq_kv) * q_dim * 2;
                    let pad_len = (seq - seq_kv) * q_dim * 2;
                    zero_range_gpu(&out_lh.buffer, pad_off, pad_len);
                }
            }
            begin_batch();
            Some(out_lh)
        } else if dh == 128 && groups <= 4 {
            let mut out_lh = GpuTensor::new_f16(vec![rows, h * dh]);
            let q_s = (h * dh, dh, seq * h * dh);
            let kv_s = (kvh * dh, dh, seq * kvh * dh);
            let mut suf_valids = [0usize; 4];
            let mut max_kv = 0usize;
            for g in 0..groups {
                let kv = kv_for(g);
                suf_valids[g] = kv;
                max_kv = max_kv.max(kv);
            }
            let per_head = groups as f64 * (4.0 * seq as f64 * max_kv as f64 * dh as f64);
            let hpc = ((max_flops / per_head.max(1.0)) as usize).clamp(1, h);
            let mut h0 = 0usize;
            let mut ok = true;
            while h0 < h {
                let hn = hpc.min(h - h0);
                if !flash_attention_gqa_strided_d128_gpu(
                    &q, &k, &v, &mut out_lh, groups, h, kvh, seq, scale,
                    q_s, kv_s, kv_s, q_s,
                    &suf_valids[..groups], None, (h0, hn), AttentionMask::None,
                ) {
                    ok = false;
                    break;
                }
                h0 += hn;
            }
            if ok { Some(out_lh) } else { None }
        } else {
            None
        };

        let mut ctx = match ctx.take() {
            Some(c) => c,
            None => {
                prof::phase("attn.permute_gqa");
                let qh = permute_lh_to_hl_f16_gpu(&q, groups, seq, h, dh);
                let kh0 = permute_lh_to_hl_f16_gpu(&k, groups, seq, kvh, dh);
                let vh0 = permute_lh_to_hl_f16_gpu(&v, groups, seq, kvh, dh);
                let mut oh = GpuTensor::new_f16(vec![groups * h * seq * dh]);
                prof::phase("attn.flash");

                let n_rep = h / kvh;
                let batched_flops =
                    groups as f64 * h as f64 * (4.0 * seq as f64 * seq_kvs[0] as f64 * dh as f64);
                let gqa_ok = if all_same_kv && (groups > 2 || batched_flops <= max_flops) {
                    flash_attention_gqa_f16_gpu(
                        &qh, &kh0, &vh0, &mut oh, groups, h, kvh, seq, seq, seq_kvs[0], dh, scale,
                        AttentionMask::None,
                    )
                } else {
                    let slice_h = |t: &GpuTensor, start_h: usize, cnt_h: usize| {
                        let out = GpuTensor::new_f16(vec![cnt_h * seq * dh]);
                        blit_copy_f16(&t.buffer, start_h * seq * dh, &out.buffer, 0, cnt_h * seq * dh);
                        out
                    };
                    let mut all = true;
                    'groups: for g in 0..groups {
                        let seq_kv = kv_for(g);
                        let per_head = 4.0 * seq as f64 * seq_kv as f64 * dh as f64;
                        let hpc = ((max_flops / per_head) as usize).clamp(1, h);
                        if groups == 1 && hpc == h {
                            if !flash_attention_gqa_f16_gpu(
                                &qh, &kh0, &vh0, &mut oh, 1, h, kvh, seq, seq, seq_kv, dh, scale,
                                AttentionMask::None,
                            ) {
                                all = false;
                                break;
                            }
                            continue;
                        }
                        let step = if hpc >= n_rep { (hpc / n_rep) * n_rep } else { hpc };
                        let mut h0 = 0;
                        while h0 < h {
                            let hn = if hpc >= n_rep {
                                step.min(h - h0)
                            } else {
                                let kv_end = (h0 / n_rep + 1) * n_rep;
                                step.min(kv_end - h0).min(h - h0)
                            };
                            let kv0 = h0 / n_rep;
                            let kvn = (hn / n_rep).max(1);
                            let qs = slice_h(&qh, g * h + h0, hn);
                            let ks = slice_h(&kh0, g * kvh + kv0, kvn);
                            let vs = slice_h(&vh0, g * kvh + kv0, kvn);
                            let mut os = GpuTensor::new_f16(vec![hn * seq * dh]);
                            if !flash_attention_gqa_f16_gpu(
                                &qs, &ks, &vs, &mut os, 1, hn, kvn, seq, seq, seq_kv, dh, scale,
                                AttentionMask::None,
                            ) {
                                all = false;
                                break 'groups;
                            }
                            blit_copy_f16(&os.buffer, 0, &oh.buffer, (g * h + h0) * seq * dh, hn * seq * dh);
                            h0 += hn;
                        }
                    }
                    all
                };
                if !gqa_ok {
                    if all_same_kv && (groups == 1 || seq_kvs[0] == seq) {
                        let seq_kv = seq_kvs[0];
                        let kh_small = permute_lh_to_hl_f16_gpu(&k, groups, seq_kv, kvh, dh);
                        let vh_small = permute_lh_to_hl_f16_gpu(&v, groups, seq_kv, kvh, dh);
                        let (kh, vh) = if h == kvh {
                            (kh_small, vh_small)
                        } else {
                            let mut kh = GpuTensor::new_f16(vec![groups * h * seq_kv * dh]);
                            let mut vh = GpuTensor::new_f16(vec![groups * h * seq_kv * dh]);
                            gqa_repeat_f16_gpu(&kh_small, &mut kh, n_rep, seq_kv * dh);
                            gqa_repeat_f16_gpu(&vh_small, &mut vh, n_rep, seq_kv * dh);
                            (kh, vh)
                        };
                        flash_attention_best_f16_gpu(&qh, &kh, &vh, &mut oh, groups, h, seq, seq_kv, dh, scale);
                    } else {
                        for g in 0..groups {
                            let seq_kv = kv_for(g);
                            let qg = GpuTensor::new_f16(vec![h * seq * dh]);
                            blit_copy_f16(&qh.buffer, g * h * seq * dh, &qg.buffer, 0, h * seq * dh);
                            let kg_lh = GpuTensor::new_f16(vec![seq_kv, kvh * dh]);
                            let vg_lh = GpuTensor::new_f16(vec![seq_kv, kvh * dh]);
                            blit_copy_f16(&k.buffer, g * seq * kvh * dh, &kg_lh.buffer, 0, seq_kv * kvh * dh);
                            blit_copy_f16(&v.buffer, g * seq * kvh * dh, &vg_lh.buffer, 0, seq_kv * kvh * dh);
                            let kh_small = permute_lh_to_hl_f16_gpu(&kg_lh, 1, seq_kv, kvh, dh);
                            let vh_small = permute_lh_to_hl_f16_gpu(&vg_lh, 1, seq_kv, kvh, dh);
                            let (kh, vh) = if h == kvh {
                                (kh_small, vh_small)
                            } else {
                                let mut kh = GpuTensor::new_f16(vec![h * seq_kv * dh]);
                                let mut vh = GpuTensor::new_f16(vec![h * seq_kv * dh]);
                                gqa_repeat_f16_gpu(&kh_small, &mut kh, n_rep, seq_kv * dh);
                                gqa_repeat_f16_gpu(&vh_small, &mut vh, n_rep, seq_kv * dh);
                                (kh, vh)
                            };
                            let mut og = GpuTensor::new_f16(vec![h * seq * dh]);
                            flash_attention_best_f16_gpu(&qg, &kh, &vh, &mut og, 1, h, seq, seq_kv, dh, scale);
                            blit_copy_f16(&og.buffer, 0, &oh.buffer, g * h * seq * dh, h * seq * dh);
                        }
                    }
                }
                prof::phase("attn.permute_gate");
                let mut c = permute_hl_to_lh_f16_gpu(&oh, groups, seq, h, dh);
                c.shape = vec![rows, h * dh];
                c
            }
        };

        prof::phase("attn.gate");
        sigmoid_gate_f16_gpu(&mut ctx, &gate);
        mag::probe("attn.ctx", &ctx, ctx.elements());
        prof::phase("attn.out_matmul");
        let out = self.to_out.forward(&ctx, rows);
        mag::probe("attn.out", &out, out.elements());
        out
    }
}

/// `down(silu(gate(x)) * up(x))`.
pub struct GpuSwiGlu {
    /// Vertically fused `[gate | up]`: `[dim, 2 * inter]`.
    pub gate_up: GpuLinear,
    pub down: GpuLinear,
    pub inter: usize,
}

impl GpuSwiGlu {
    pub fn load(comp: &ComponentTensors, p: &str, dim: usize, inter: usize) -> Result<Self> {
        Self::load_with_quant(comp, p, dim, inter, WeightQuant::Bf16)
    }

    pub fn load_with_quant(
        comp: &ComponentTensors,
        p: &str,
        dim: usize,
        inter: usize,
        quant: WeightQuant,
    ) -> Result<Self> {
        let gate_p = format!("{p}.gate");
        let up_p = format!("{p}.up");
        Ok(Self {
            gate_up: GpuLinear::load_fused_with_quant(comp, &[(&gate_p, inter), (&up_p, inter)], dim, quant)?,
            down: GpuLinear::load_with_quant(comp, &format!("{p}.down"), inter, dim, false, quant)?,
            inter,
        })
    }

    pub fn forward(&self, x: &GpuTensor, rows: usize) -> GpuTensor {
        prof::phase("ffn.gate_up_matmul");
        mag::probe("ff.in", x, rows * self.gate_up.in_f);
        let gu = self.gate_up.forward(x, rows);
        mag::probe("ff.gate_up", &gu, gu.elements());
        prof::phase("ffn.silu_mul");
        let mid = swiglu_split_f16_gpu(&gu, rows, self.inter);
        drop(gu);
        mag::probe("ff.mid", &mid, mid.elements());
        prof::phase("ffn.down_matmul");
        let out = self.down.forward(&mid, rows);
        mag::probe("ff.out", &out, out.elements());
        out
    }
}

/// Text fusion block: pre-norm, no modulation, no rotary embedding.
pub struct GpuTextFusionBlock {
    pub norm1: GpuRmsNorm,
    pub norm2: GpuRmsNorm,
    pub attn: GpuAttention,
    pub ff: GpuSwiGlu,
}

impl GpuTextFusionBlock {
    pub fn load(comp: &ComponentTensors, p: &str, cfg: &Krea2Config) -> Result<Self> {
        let d = cfg.text_hidden_dim;
        Ok(Self {
            norm1: GpuRmsNorm::load(comp, &format!("{p}.norm1.weight"), d, cfg.norm_eps)?,
            norm2: GpuRmsNorm::load(comp, &format!("{p}.norm2.weight"), d, cfg.norm_eps)?,
            attn: GpuAttention::load(
                comp, &format!("{p}.attn"), d, cfg.text_num_attention_heads,
                cfg.text_num_key_value_heads, cfg.norm_eps,
            )?,
            ff: GpuSwiGlu::load(comp, &format!("{p}.ff"), d, cfg.text_intermediate_size)?,
        })
    }

    pub fn forward(&self, x: &mut GpuTensor, groups: usize, seq: usize) {
        let rows = groups * seq;
        let mut h = x.clone_data();
        self.norm1.forward(&mut h, rows);
        let a = self.attn.forward(&h, groups, seq, seq, None);
        eadd_f16_gpu(x, &a);
        let mut h = x.clone_data();
        self.norm2.forward(&mut h, rows);
        let f = self.ff.forward(&h, rows);
        eadd_f16_gpu(x, &f);
    }
}

/// One single-stream block.
pub struct GpuBlock {
    /// `[6, d]`: prescale, preshift, pregate, postscale, postshift, postgate.
    pub table: Buffer,
    pub norm1: GpuRmsNorm,
    pub norm2: GpuRmsNorm,
    pub attn: GpuAttention,
    pub ff: GpuSwiGlu,
    pub dim: usize,
}

impl GpuBlock {
    pub fn load(comp: &ComponentTensors, p: &str, cfg: &Krea2Config) -> Result<Self> {
        let d = cfg.hidden();
        let quant = WeightQuant::from_env();
        let name = format!("{p}.scale_shift_table");
        expect_numel(comp, &name, 6 * d)?;
        Ok(Self {
            table: upload_bf16_bytes(&comp.get_bf16(&name)?),
            norm1: GpuRmsNorm::load(comp, &format!("{p}.norm1.weight"), d, cfg.norm_eps)?,
            norm2: GpuRmsNorm::load(comp, &format!("{p}.norm2.weight"), d, cfg.norm_eps)?,
            attn: GpuAttention::load_with_quant(
                comp, &format!("{p}.attn"), d, cfg.num_attention_heads,
                cfg.num_key_value_heads, cfg.norm_eps, quant,
            )?,
            ff: GpuSwiGlu::load_with_quant(comp, &format!("{p}.ff"), d, cfg.intermediate_size, quant)?,
            dim: d,
        })
    }

    /// `x` is the residual stream `[rows, d]`; the first `n_kv` rows are real
    /// tokens and the rest padding.
    pub fn forward(&self, x: &mut GpuTensor, rows: usize, n_kv: usize, temb_mod: &Buffer, rope: &GpuRope) {
        self.forward_grouped(x, 1, rows, &[n_kv], temb_mod, rope);
    }

    /// Batched forward over `groups` independent sequences of `seq` rows each
    /// (`x` is `[groups * seq, d]`), sharing one `temb_mod` (`[6, d]`). Group
    /// `g` attends only over its first `seq_kvs[g]` keys.
    pub fn forward_grouped(
        &self, x: &mut GpuTensor, groups: usize, seq: usize, seq_kvs: &[usize],
        temb_mod: &Buffer, rope: &GpuRope,
    ) {
        self.forward_grouped_with_grid(x, groups, seq, seq_kvs, temb_mod, rope, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_grouped_with_grid(
        &self,
        x: &mut GpuTensor,
        groups: usize,
        seq: usize,
        seq_kvs: &[usize],
        temb_mod: &Buffer,
        rope: &GpuRope,
        grid: Option<(usize, usize)>,
    ) {
        let d = self.dim;
        let rows = groups * seq;
        let lay = ModLayout::PerSample;
        prof::phase("block.norm_mod");
        // Krea 2's scale_shift_table is scale-first: [prescale(0), preshift(1), pregate(2),
        // postscale(3), postshift(4), postgate(5)].
        let h = rms_norm_wf32_modulate_f16_gpu_out(
            x, &self.norm1.weight, &self.table, temb_mod, rows, d, self.norm1.eps, lay, 0, 1,
        );
        let a = self.attn.forward_grouped_with_grid(&h, groups, seq, seq_kvs, Some(rope), grid);
        drop(h);
        prof::phase("block.gate_add");
        gate_rows_add_f16_gpu(x, &a, &self.table, temb_mod, rows, d, lay, 2);
        drop(a);

        prof::phase("block.norm_mod");
        let h = rms_norm_wf32_modulate_f16_gpu_out(
            x, &self.norm2.weight, &self.table, temb_mod, rows, d, self.norm2.eps, lay, 3, 4,
        );
        let f = self.ff.forward(&h, rows);
        drop(h);
        prof::phase("block.gate_add");
        gate_rows_add_f16_gpu(x, &f, &self.table, temb_mod, rows, d, lay, 5);
    }
}

/// Text fusion + `txt_in` on the GPU. Runs once per prompt.
pub struct GpuTextHead {
    pub layerwise: Vec<GpuTextFusionBlock>,
    pub projector: Vec<f32>,
    pub refiner: Vec<GpuTextFusionBlock>,
    pub txt_norm: GpuRmsNorm,
    pub txt_l1: GpuLinear,
    pub txt_l2: GpuLinear,
    pub num_layers: usize,
    pub text_dim: usize,
    pub hidden: usize,
}

impl GpuTextHead {
    pub fn load(comp: &ComponentTensors, cfg: &Krea2Config) -> Result<Self> {
        let td = cfg.text_hidden_dim;
        let d = cfg.hidden();
        let blocks = |kind: &str, n: usize| -> Result<Vec<GpuTextFusionBlock>> {
            (0..n)
                .map(|i| GpuTextFusionBlock::load(comp, &format!("text_fusion.{kind}.{i}"), cfg))
                .collect()
        };
        Ok(Self {
            layerwise: blocks("layerwise_blocks", cfg.num_layerwise_text_blocks)?,
            projector: get_checked(comp, "text_fusion.projector.weight", cfg.num_text_layers)?,
            refiner: blocks("refiner_blocks", cfg.num_refiner_text_blocks)?,
            txt_norm: GpuRmsNorm::load(comp, "txt_in.norm.weight", td, cfg.norm_eps)?,
            txt_l1: GpuLinear::load(comp, "txt_in.linear_1", td, d, true)?,
            txt_l2: GpuLinear::load(comp, "txt_in.linear_2", d, d, true)?,
            num_layers: cfg.num_text_layers,
            text_dim: td,
            hidden: d,
        })
    }

    /// `taps` `[n_tokens, num_layers, text_dim]` -> text tokens `[n_tokens,
    /// hidden]`, matching [`super::model::TextEncoderHead::forward`].
    pub fn forward(&self, taps: &[f32], n_tokens: usize) -> Vec<f32> {
        let (nl, td) = (self.num_layers, self.text_dim);
        assert_eq!(taps.len(), n_tokens * nl * td, "taps must be [n_tokens, layers, dim]");
        // The taps include raw residual streams from deep in Qwen3-VL, whose
        // "massive activations" exceed f16's 65504; keep the matmul scratch
        // f32. This runs once per prompt, so the cost is irrelevant.
        crate::metal_backend::set_use_f32_sgemm(true);
        let barrier = crate::metal_backend::set_mps_barrier(true);

        let mut x = GpuTensor::upload_f32_as_f16(vec![n_tokens * nl, td], taps);
        for b in &self.layerwise {
            b.forward(&mut x, n_tokens, nl);
        }
        // Collapse the tap axis. A 12-wide weighted sum per element; cheaper
        // to do here than to write a kernel for.
        let xs = x.download_to_f32();
        let mut fused = vec![0.0_f32; n_tokens * td];
        for (t, out) in fused.chunks_mut(td).enumerate() {
            for (l, w) in self.projector.iter().enumerate() {
                let src = &xs[(t * nl + l) * td..][..td];
                out.iter_mut().zip(src).for_each(|(o, s)| *o += w * s);
            }
        }
        let mut y = GpuTensor::upload_f32_as_f16(vec![n_tokens, td], &fused);
        for b in &self.refiner {
            b.forward(&mut y, 1, n_tokens);
        }
        self.txt_norm.forward(&mut y, n_tokens);
        let mut h = self.txt_l1.forward(&y, n_tokens);
        gelu_f16_gpu(&mut h);
        let out = self.txt_l2.forward(&h, n_tokens).download_to_f32();
        crate::metal_backend::set_use_f32_sgemm(false);
        crate::metal_backend::set_mps_barrier(barrier);
        out
    }
}

/// The timestep-independent part of a forward: text tokens on the GPU and the
/// rotary tables for the whole padded sequence. Build once per prompt (and
/// per CFG branch) with [`GpuKrea2Transformer::prepare`].
pub struct Krea2Context {
    pub txt: GpuTensor,
    pub n_txt: usize,
    /// Rows past `n_img + n_txt`, there only to equalise sequence lengths.
    pub n_pad: usize,
    pub grid: (usize, usize),
    pub rope: GpuRope,
}

impl Krea2Context {
    pub fn rows(&self) -> usize {
        self.grid.0 * self.grid.1 + self.n_txt + self.n_pad
    }
}

/// Pre-concatenated two-branch CFG context (`groups = 2`) for
/// [`GpuKrea2Transformer`]. Built once per prompt via
/// [`GpuKrea2Transformer::prepare_cfg`] so every denoising step runs both
/// conditional and unconditional branches through all 28 blocks in a single
/// batched pass, reading transformer weights once per step instead of twice.
pub struct Krea2CfgContext {
    /// Zero-padded conditional text+pad tail `[seq - n_img, d]` (bf16).
    pub tail_c: Option<GpuTensor>,
    /// Zero-padded unconditional text+pad tail `[seq - n_img, d]` (bf16).
    pub tail_u: Option<GpuTensor>,
    pub n_txt_c: usize,
    pub n_txt_u: usize,
    /// Per-branch padded sequence length (multiple of 8).
    pub seq: usize,
    pub grid: (usize, usize),
    /// Concatenated rotary tables `[2 * seq, dh]` (branch 0 followed by branch 1).
    pub rope: GpuRope,
}

impl Krea2CfgContext {
    pub fn n_img(&self) -> usize {
        self.grid.0 * self.grid.1
    }
}

/// Opt-in TeaCache / TaylorSeer / Rational AAA & Loewner temporal cache across
/// denoising steps for [`GpuKrea2Transformer`].
///
/// Off by default (100% lossless). Enable via:
/// - `KLEARU_KREA2_TAYLOR=<f32>` (default 2nd-order TaylorSeer extrapolation;
///   override order with `KLEARU_KREA2_TAYLOR_ORDER=0|1|2` or `KLEARU_TAYLOR_ORDER`,
///   and mode with `KLEARU_KREA2_TAYLOR_MODE=taylor|aaa|loewner` or `KLEARU_TAYLOR_MODE`), or
/// - legacy `KLEARU_KREA2_TEACACHE=<f32>` (default 0th-order hold; optionally
///   upgrade with `KLEARU_KREA2_TAYLOR_ORDER` / `KLEARU_KREA2_TAYLOR_MODE` /
///   `KLEARU_TAYLOR_MODE`).
///
/// On interior steps (`can_skip = true`), tracks the accumulated relative L1
/// change in `temb`; when below `threshold`, skips all 28 transformer blocks
/// and reuses or extrapolates the cached `(x_out_img - x_in_img)` residual
/// before running `final_norm + final_modulate + final_linear`.
pub struct Krea2TeaCache {
    pub threshold: f32,
    pub order: crate::temporal_cache::TaylorOrder,
    pub mode: crate::temporal_cache::ExtrapolationMode,
    prev_temb: Option<Vec<f32>>,
    accum_delta: f32,
    step_idx: usize,
    /// Newest-first ring of `(detached_residual, step_idx)` (up to `mode.max_history()`).
    history: Vec<(GpuTensor, usize)>,
    /// Newest-first CPU `temb` snapshots at cached keyframes (only populated for rational modes).
    cond_history: Vec<Vec<f32>>,
    pub hits: usize,
    pub total: usize,
}

impl Krea2TeaCache {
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
            prev_temb: None,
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

    /// Build from `KLEARU_KREA2_TAYLOR=<f32>` (default 2nd-order TaylorSeer) or
    /// legacy `KLEARU_KREA2_TEACACHE=<f32>` (default 0th-order TeaCache), honoring
    /// `KLEARU_KREA2_TAYLOR_MODE` / `KLEARU_TAYLOR_MODE` (`taylor|aaa|loewner`).
    pub fn from_env() -> Option<Self> {
        use crate::temporal_cache::{ExtrapolationMode, TaylorOrder};
        let parse_pos = |key: &str| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
        };
        if let Some(thresh) = parse_pos("KLEARU_KREA2_TAYLOR") {
            let mode = ExtrapolationMode::from_env_keys(
                "KLEARU_KREA2_TAYLOR_MODE",
                "KLEARU_KREA2_TAYLOR_ORDER",
                TaylorOrder::Second,
            );
            return Some(Self::with_mode(thresh, mode));
        }
        parse_pos("KLEARU_KREA2_TEACACHE").map(|thresh| {
            let mode = ExtrapolationMode::from_env_keys(
                "KLEARU_KREA2_TAYLOR_MODE",
                "KLEARU_KREA2_TAYLOR_ORDER",
                TaylorOrder::Zero,
            );
            Self::with_mode(thresh, mode)
        })
    }

    fn rel_l1(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            num += (x - y).abs() as f64;
            den += y.abs() as f64;
        }
        if den > 1e-12 { (num / den) as f32 } else { f32::INFINITY }
    }

    fn should_skip(&mut self, temb: &[f32], can_skip: bool, expected_elems: usize) -> bool {
        self.step_idx = self.total;
        self.total += 1;
        let step_delta = match &self.prev_temb {
            Some(prev) if prev.len() == temb.len() => Self::rel_l1(temb, prev),
            _ => f32::INFINITY,
        };
        self.prev_temb = Some(temb.to_vec());
        if self.history.first().is_some_and(|(r, _)| r.elements() != expected_elems) {
            self.history.clear();
            self.cond_history.clear();
        }
        let has_cache = !self.history.is_empty();
        if can_skip && has_cache && (self.accum_delta + step_delta) < self.threshold {
            self.accum_delta += step_delta;
            self.hits += 1;
            true
        } else {
            self.accum_delta = 0.0;
            false
        }
    }

    fn apply_cached_residual(&self, dst: &mut GpuTensor) {
        use crate::temporal_cache::extrapolate_gpu_with_mode;
        if !self.mode.is_zero_order() && self.history.len() >= 2 {
            let refs: Vec<(&GpuTensor, usize)> =
                self.history.iter().map(|(t, s)| (t, *s)).collect();
            let extrap = if self.mode.is_rational() && self.cond_history.len() == self.history.len()
            {
                let cond_refs: Vec<&[f32]> =
                    self.cond_history.iter().map(|c| c.as_slice()).collect();
                extrapolate_gpu_with_mode(&refs, Some(&cond_refs), self.step_idx, self.mode)
            } else {
                extrapolate_gpu_with_mode(&refs, None, self.step_idx, self.mode)
            };
            eadd_f16_gpu(dst, &extrap);
        } else {
            let (latest, _) = self.history.first().expect("cache hit requires non-empty history");
            eadd_f16_gpu(dst, latest);
        }
    }

    fn store_residual(&mut self, res: GpuTensor) {
        // Detach cached residual from the scratch buffer pool so it survives across steps.
        let shape = res.shape.clone();
        let dtype = res.dtype;
        let detached = GpuTensor::from_buffer(res.into_buffer(), shape, dtype);
        if self.history.first().is_some_and(|(r, _)| r.elements() != detached.elements()) {
            self.history.clear();
            self.cond_history.clear();
        }
        let max_hist = self.mode.max_history();
        self.history.insert(0, (detached, self.step_idx));
        self.history.truncate(max_hist);
        if self.mode.is_rational() {
            if let Some(cond) = &self.prev_temb {
                self.cond_history.insert(0, cond.clone());
                self.cond_history.truncate(max_hist);
            }
        }
    }
}

/// The full transformer on the GPU.
pub struct GpuKrea2Transformer {
    pub cfg: Krea2Config,
    pub img_in: GpuLinear,
    /// Timestep MLPs stay on the CPU: one row per step against tens of
    /// thousands of tokens through the blocks.
    pub time: TimeEmbed,
    pub text: GpuTextHead,
    pub blocks: Vec<GpuBlock>,
    /// Stored as `[shift row, scale row]` so `final_modulate_f16_gpu` (which
    /// reads shift first, Wan's order) applies Krea's scale-first table.
    pub final_table: Buffer,
    pub final_norm: GpuRmsNorm,
    pub final_linear: GpuLinear,
}

impl GpuKrea2Transformer {
    /// Load straight from a checkpoint into GPU bf16, one tensor at a time.
    /// Peak host memory is one tensor plus the ~1.1 GB of f32 timestep MLPs —
    /// against ~52 GB for an f32 [`super::model::Krea2Transformer`].
    ///
    /// `on_block(i, n)` is called after each transformer block uploads.
    pub fn load(
        cfg: Krea2Config, comp: &ComponentTensors, mut on_block: impl FnMut(usize, usize),
    ) -> Result<Self> {
        // Validate everything before uploading anything, so a bad checkpoint
        // fails in milliseconds rather than 25 GB in.
        let problems = check_inventory(&cfg, comp);
        if !problems.is_empty() {
            return Err(DiffusionError::Layout(format!(
                "Krea 2 transformer checkpoint has {} problem(s), first few: {:?}",
                problems.len(),
                &problems[..problems.len().min(5)]
            )));
        }
        let d = cfg.hidden();
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(GpuBlock::load(comp, &format!("transformer_blocks.{i}"), &cfg)?);
            on_block(i + 1, cfg.num_layers);
        }
        let ft = get_checked(comp, "final_layer.scale_shift_table", 2 * d)?;
        let swapped: Vec<f32> = ft[d..].iter().chain(&ft[..d]).copied().collect();
        Ok(Self {
            img_in: GpuLinear::load(comp, "img_in", cfg.in_channels, d, true)?,
            time: TimeEmbed::load(comp, &cfg)?,
            text: GpuTextHead::load(comp, &cfg)?,
            blocks,
            final_table: upload_f32_as_f16_buffer(&swapped),
            final_norm: GpuRmsNorm::load(comp, "final_layer.norm.weight", d, cfg.norm_eps)?,
            final_linear: GpuLinear::load(comp, "final_layer.linear", d, cfg.in_channels, true)?,
            cfg,
        })
    }

    /// Text conditioning for one prompt: taps `[n, layers, text_dim]` ->
    /// text tokens `[n, hidden]`.
    pub fn encode_text(&self, taps: &[f32], n_tokens: usize) -> Vec<f32> {
        self.text.forward(taps, n_tokens)
    }

    /// Upload one branch's text tokens and build its rotary tables, padded to
    /// `pad_txt_to` text rows (pass the longer branch's length to make both
    /// CFG branches the same size, or `n_txt` for no padding).
    pub fn prepare(&self, txt: &[f32], grid: (usize, usize), pad_txt_to: usize) -> Krea2Context {
        let d = self.cfg.hidden();
        let n_txt = txt.len() / d;
        assert!(pad_txt_to >= n_txt);
        // Round the whole sequence up to a multiple of 8 rows: the fastest
        // attention kernel needs that stride (see `GpuAttention::forward`).
        // Rounding the *padded* length keeps CFG branches equal.
        let n_img = grid.0 * grid.1;
        let n_pad = (n_img + pad_txt_to).next_multiple_of(8) - n_img - n_txt;
        let mut pos = image_positions(grid.0, grid.1);
        pos.extend(std::iter::repeat_n([0.0; 3], n_txt + n_pad));
        let rope = Rope::new(&pos, self.cfg.axes_dims_rope, self.cfg.rope_theta);
        Krea2Context {
            txt: GpuTensor::upload_f32_as_f16(vec![n_txt, d], txt),
            n_txt,
            n_pad,
            grid,
            rope: GpuRope::from_cpu(&rope),
        }
    }

    /// Build a batched CFG (`groups = 2`) context from conditional and
    /// unconditional [`Krea2Context`]s. Pads the shorter branch's text tail and
    /// concatenates both branches' rotary tables once before the denoising loop.
    pub fn prepare_cfg(&self, ctx_c: &Krea2Context, ctx_u: &Krea2Context) -> Krea2CfgContext {
        assert_eq!(ctx_c.grid, ctx_u.grid, "CFG branches must share the same latent grid");
        let d = self.cfg.hidden();
        let grid = ctx_c.grid;
        let n_img = grid.0 * grid.1;
        let seq = ctx_c.rows().max(ctx_u.rows()).next_multiple_of(8);
        let tail_rows = seq - n_img;

        let make_tail = |ctx: &Krea2Context| -> Option<GpuTensor> {
            if tail_rows == 0 {
                return None;
            }
            let buf = GpuTensor::new_f16(vec![tail_rows, d]);
            let pad_rows = tail_rows - ctx.n_txt;
            if pad_rows > 0 {
                zero_range_gpu(&buf.buffer, ctx.n_txt * d * 2, pad_rows * d * 2);
            }
            if ctx.n_txt > 0 {
                blit_copy_f16(&ctx.txt.buffer, 0, &buf.buffer, 0, ctx.n_txt * d);
            }
            Some(buf)
        };
        let tail_c = make_tail(ctx_c);
        let tail_u = make_tail(ctx_u);

        let mut pos = image_positions(grid.0, grid.1);
        pos.extend(std::iter::repeat_n([0.0; 3], tail_rows));
        let r1 = Rope::new(&pos, self.cfg.axes_dims_rope, self.cfg.rope_theta);
        let mut cos = Vec::with_capacity(r1.cos.len() * 2);
        cos.extend_from_slice(&r1.cos);
        cos.extend_from_slice(&r1.cos);
        let mut sin = Vec::with_capacity(r1.sin.len() * 2);
        sin.extend_from_slice(&r1.sin);
        sin.extend_from_slice(&r1.sin);
        let rope = GpuRope {
            cos: upload_f32_as_f16_buffer(&cos),
            sin: upload_f32_as_f16_buffer(&sin),
        };

        Krea2CfgContext {
            tail_c,
            tail_u,
            n_txt_c: ctx_c.n_txt,
            n_txt_u: ctx_u.n_txt,
            seq,
            grid,
            rope,
        }
    }

    /// Velocity for packed image tokens `img` `[gh * gw, in_channels]` at flow
    /// time `t` (1 = noise). Matches [`super::model::Krea2Transformer::forward`].
    pub fn forward(&self, img: &[f32], t: f32, ctx: &Krea2Context) -> Vec<f32> {
        self.forward_with_cache(img, t, ctx, None, false)
    }

    /// Single-branch forward with optional TeaCache state.
    pub fn forward_with_cache(
        &self, img: &[f32], t: f32, ctx: &Krea2Context,
        mut cache: Option<&mut Krea2TeaCache>, can_skip: bool,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let d = cfg.hidden();
        let n_img = ctx.grid.0 * ctx.grid.1;
        let n_kv = n_img + ctx.n_txt;
        let rows = ctx.rows();
        assert_eq!(img.len(), n_img * cfg.in_channels, "image tokens do not match the context grid");

        // Diagnostic: `KLEARU_KREA2_F32_SGEMM=1` runs the matmuls through the
        // full f32-range bf16 MMA kernel instead of half-MMA bf16.
        let f32_sgemm = std::env::var_os("KLEARU_KREA2_F32_SGEMM").is_some();
        let _f32_guard = scoped_f32_sgemm(f32_sgemm);

        let (temb, temb_mod) = self.time.forward(t);
        let skip = cache
            .as_deref_mut()
            .is_some_and(|tc| tc.should_skip(&temb, can_skip, n_img * d));
        let temb_buf = upload_f32_as_f16_buffer(&temb);

        let img_g = GpuTensor::upload_f32_as_f16(vec![n_img, cfg.in_channels], img);
        begin_batch();
        let mut img_tok = self.img_in.forward(&img_g, n_img);
        if skip {
            cache.as_ref().unwrap().apply_cached_residual(&mut img_tok);
            prof::phase("tail");
            self.final_norm.forward(&mut img_tok, n_img);
            final_modulate_f16_gpu(&mut img_tok, &self.final_table, &temb_buf, n_img, d, ModLayout::PerSample);
            let out = self.final_linear.forward(&img_tok, n_img).download_to_f32();
            prof::phase("tail");
            return out;
        }

        let mod_buf = upload_f32_as_f16_buffer(&temb_mod);
        let mut x = GpuTensor::new_f16(vec![rows, d]);
        if ctx.n_pad > 0 {
            // Zero only the padding tail (n_img + n_txt are overwritten right below).
            zero_range_gpu(&x.buffer, n_kv * d * 2, ctx.n_pad * d * 2);
        }
        blit_copy_f16(&img_tok.buffer, 0, &x.buffer, 0, n_img * d);
        if ctx.n_txt > 0 {
            blit_copy_f16(&ctx.txt.buffer, 0, &x.buffer, n_img * d, ctx.n_txt * d);
        }
        let img_in_saved = if cache.is_some() { Some(img_tok) } else { drop(img_tok); None };

        prof::start();
        mag::reset();
        for (i, b) in self.blocks.iter().enumerate() {
            mag::set_block(i);
            b.forward_grouped_with_grid(&mut x, 1, rows, &[n_kv], &mod_buf, &ctx.rope, Some(ctx.grid));
            mag::probe("residual", &x, x.elements());
        }
        mag::report();

        if let (Some(tc), Some(img_in_tok)) = (cache, img_in_saved) {
            let mut res = GpuTensor::new_f16(vec![n_img, d]);
            blit_copy_f16(&x.buffer, 0, &res.buffer, 0, n_img * d);
            eadd_scaled_f16_gpu(&mut res, &img_in_tok, -1.0);
            tc.store_residual(res);
        }

        prof::phase("tail");
        // Only the first `n_img` rows are unembedded — skip norm/mod on text+pad tail.
        self.final_norm.forward(&mut x, n_img);
        final_modulate_f16_gpu(&mut x, &self.final_table, &temb_buf, n_img, d, ModLayout::PerSample);
        let out = self.final_linear.forward(&x, n_img).download_to_f32();
        prof::phase("tail");
        prof::report();
        out
    }

    /// Batched CFG (`groups = 2`) forward returning `(v_cond, v_uncond)` in one
    /// pass through all 28 transformer blocks. For multi-step loops, build a
    /// [`Krea2CfgContext`] once via [`Self::prepare_cfg`] and call
    /// [`Self::forward_cfg_prepared`].
    pub fn forward_cfg(
        &self, img: &[f32], t: f32, ctx_c: &Krea2Context, ctx_u: &Krea2Context,
    ) -> (Vec<f32>, Vec<f32>) {
        let cfg_ctx = self.prepare_cfg(ctx_c, ctx_u);
        self.forward_cfg_prepared(img, t, &cfg_ctx)
    }

    /// Batched CFG (`groups = 2`) forward using a prebuilt [`Krea2CfgContext`].
    pub fn forward_cfg_prepared(
        &self, img: &[f32], t: f32, cfg_ctx: &Krea2CfgContext,
    ) -> (Vec<f32>, Vec<f32>) {
        self.forward_cfg_prepared_with_cache(img, t, cfg_ctx, None, false)
    }

    /// Batched CFG (`groups = 2`) forward with optional TeaCache state.
    pub fn forward_cfg_prepared_with_cache(
        &self, img: &[f32], t: f32, cfg_ctx: &Krea2CfgContext,
        mut cache: Option<&mut Krea2TeaCache>, can_skip: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let d = cfg.hidden();
        let n_img = cfg_ctx.n_img();
        let seq = cfg_ctx.seq;
        let tail_rows = seq - n_img;
        let seq_kvs = [n_img + cfg_ctx.n_txt_c, n_img + cfg_ctx.n_txt_u];
        assert_eq!(img.len(), n_img * cfg.in_channels, "image tokens do not match the context grid");

        let f32_sgemm = std::env::var_os("KLEARU_KREA2_F32_SGEMM").is_some();
        let _f32_guard = scoped_f32_sgemm(f32_sgemm);

        let (temb, temb_mod) = self.time.forward(t);
        let skip = cache
            .as_deref_mut()
            .is_some_and(|tc| tc.should_skip(&temb, can_skip, 2 * n_img * d));
        let temb_buf = upload_f32_as_f16_buffer(&temb);

        let img_g = GpuTensor::upload_f32_as_f16(vec![n_img, cfg.in_channels], img);
        begin_batch();
        let img_tok = self.img_in.forward(&img_g, n_img);
        if skip {
            let mut img_out = GpuTensor::new_f16(vec![2 * n_img, d]);
            blit_copy_f16(&img_tok.buffer, 0, &img_out.buffer, 0, n_img * d);
            blit_copy_f16(&img_tok.buffer, 0, &img_out.buffer, n_img * d, n_img * d);
            cache.as_ref().unwrap().apply_cached_residual(&mut img_out);
            prof::phase("tail");
            self.final_norm.forward(&mut img_out, 2 * n_img);
            final_modulate_f16_gpu(&mut img_out, &self.final_table, &temb_buf, 2 * n_img, d, ModLayout::PerSample);
            let both = self.final_linear.forward(&img_out, 2 * n_img).download_to_f32();
            prof::phase("tail");
            let split = n_img * cfg.in_channels;
            let v_uncond = both[split..].to_vec();
            let mut v_cond = both;
            v_cond.truncate(split);
            return (v_cond, v_uncond);
        }

        let mod_buf = upload_f32_as_f16_buffer(&temb_mod);
        let mut x = GpuTensor::new_f16(vec![2 * seq, d]);
        // Branch 0: [img | txt_c | pad]
        blit_copy_f16(&img_tok.buffer, 0, &x.buffer, 0, n_img * d);
        if let Some(tail_c) = &cfg_ctx.tail_c {
            blit_copy_f16(&tail_c.buffer, 0, &x.buffer, n_img * d, tail_rows * d);
        }
        // Branch 1: [img | txt_u | pad]
        blit_copy_f16(&img_tok.buffer, 0, &x.buffer, seq * d, n_img * d);
        if let Some(tail_u) = &cfg_ctx.tail_u {
            blit_copy_f16(&tail_u.buffer, 0, &x.buffer, (seq + n_img) * d, tail_rows * d);
        }
        let img_in_saved = if cache.is_some() { Some(img_tok) } else { drop(img_tok); None };

        prof::start();
        mag::reset();
        for (i, b) in self.blocks.iter().enumerate() {
            mag::set_block(i);
            b.forward_grouped_with_grid(
                &mut x,
                2,
                seq,
                &seq_kvs,
                &mod_buf,
                &cfg_ctx.rope,
                Some(cfg_ctx.grid),
            );
            mag::probe("residual", &x, x.elements());
        }
        mag::report();

        prof::phase("tail");
        let mut img_out = GpuTensor::new_f16(vec![2 * n_img, d]);
        blit_copy_f16(&x.buffer, 0, &img_out.buffer, 0, n_img * d);
        blit_copy_f16(&x.buffer, seq * d, &img_out.buffer, n_img * d, n_img * d);
        drop(x);

        if let (Some(tc), Some(img_in_tok)) = (cache, img_in_saved) {
            let mut res = img_out.clone_data();
            let img_in_both = GpuTensor::new_f16(vec![2 * n_img, d]);
            blit_copy_f16(&img_in_tok.buffer, 0, &img_in_both.buffer, 0, n_img * d);
            blit_copy_f16(&img_in_tok.buffer, 0, &img_in_both.buffer, n_img * d, n_img * d);
            eadd_scaled_f16_gpu(&mut res, &img_in_both, -1.0);
            tc.store_residual(res);
        }

        self.final_norm.forward(&mut img_out, 2 * n_img);
        final_modulate_f16_gpu(&mut img_out, &self.final_table, &temb_buf, 2 * n_img, d, ModLayout::PerSample);
        let both = self.final_linear.forward(&img_out, 2 * n_img).download_to_f32();
        prof::phase("tail");
        prof::report();

        let split = n_img * cfg.in_channels;
        let v_uncond = both[split..].to_vec();
        let mut v_cond = both;
        v_cond.truncate(split);
        (v_cond, v_uncond)
    }
}
