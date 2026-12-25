//! Unified Metal / CUDA / ROCm-HIP BF16 GPU accelerator for **Suno Bark**
//! (`BarkCausalModel` semantic & coarse transformers + `BarkFineModel` bidirectional transformer).
//!
//! Built directly on `klearu_accel::gpu::nn::ComputeDevice`, giving Apple Silicon Metal,
//! NVIDIA CUDA, and AMD ROCm/HIP hardware acceleration through one single code path:
//!
//! - Splits fused QKV projections (`[3*H, H]`) into contiguous `(Q, K, V)` weight matrices once
//!   at upload time so single-token decode executes all 12–24 layers + `ln_final` + `lm_head`
//!   inside a **single Metal compute encoder** with **zero `split_3` allocations and zero
//!   compute-to-blit encoder switches**.
//! - Uses fused residual accumulation (`sgemm_bf16_nt(..., add_c = true)`) on output & MLP-out
//!   projections and pre-allocated per-layer HL KV caches `[n_heads, max_seq, head_dim]` paired
//!   with `flash_attention_gqa_bf16` (`Causal` for semantic/coarse, `None` for fine).
//! - Automatically falls back cleanly to CPU if no GPU is available or if `KLEARU_BARK_CPU=1` is set.

use std::fmt;
use std::sync::{Arc, OnceLock};

use klearu_accel::gpu::nn::{AttentionMaskMode, ComputeBuffer, ComputeDevice};
use klearu_accel::gpu::{GpuBackendKind, GpuError};

use crate::bark::{BarkBlock, BarkCausalModel, BarkFineModel, BarkLayerNorm, BarkLinear};
use crate::error::{AudioError, Result};

fn gpu_err(ctx: &str, e: GpuError) -> AudioError {
    AudioError::InvalidConfig(format!("Bark GPU ({ctx}): {e}"))
}

fn bark_cpu_forced() -> bool {
    std::env::var("KLEARU_BARK_CPU")
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Shared lazy-initialized GPU compute device reused across Bark's semantic, coarse, and fine stages.
pub(crate) fn shared_gpu_device() -> Option<Arc<ComputeDevice>> {
    if bark_cpu_forced() {
        return None;
    }
    static DEVICE: OnceLock<Option<Arc<ComputeDevice>>> = OnceLock::new();
    DEVICE
        .get_or_init(|| match ComputeDevice::auto_detect(0) {
            Ok(dev) => {
                tracing::info!(
                    backend = ?dev.backend_kind(),
                    device = dev.device_name(),
                    "Suno Bark GPU BF16 accelerator initialized"
                );
                Some(Arc::new(dev))
            }
            Err(e) => {
                tracing::debug!(error = %e, "Suno Bark GPU unavailable; using CPU fallback");
                None
            }
        })
        .clone()
}

pub(crate) fn backend_label_for(dev: &ComputeDevice) -> &'static str {
    match dev.backend_kind() {
        GpuBackendKind::Metal => "Metal GPU BF16",
        GpuBackendKind::Cuda => "CUDA GPU BF16",
        GpuBackendKind::Hip => "HIP GPU BF16",
    }
}

struct GpuLayerNorm {
    weight: ComputeBuffer,
    bias: Option<ComputeBuffer>,
    eps: f32,
}

impl GpuLayerNorm {
    fn upload(dev: &ComputeDevice, ln: &BarkLayerNorm) -> Result<Self> {
        let weight = dev
            .upload_f32_as_bf16(&ln.weight)
            .map_err(|e| gpu_err("upload ln.weight", e))?;
        let bias = match &ln.bias {
            Some(b) => Some(
                dev.upload_f32_as_bf16(b)
                    .map_err(|e| gpu_err("upload ln.bias", e))?,
            ),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            eps: ln.eps,
        })
    }
}

struct GpuLinear {
    in_features: usize,
    out_features: usize,
    weight: ComputeBuffer,
    bias: Option<ComputeBuffer>,
}

impl GpuLinear {
    fn upload(dev: &ComputeDevice, lin: &BarkLinear) -> Result<Self> {
        let weight = dev
            .upload_f32_as_bf16(&lin.weight)
            .map_err(|e| gpu_err("upload linear.weight", e))?;
        let bias = match &lin.bias {
            Some(b) => Some(
                dev.upload_f32_as_bf16(b)
                    .map_err(|e| gpu_err("upload linear.bias", e))?,
            ),
            None => None,
        };
        Ok(Self {
            in_features: lin.in_features,
            out_features: lin.out_features,
            weight,
            bias,
        })
    }

    fn upload_slice(
        dev: &ComputeDevice,
        out_features: usize,
        in_features: usize,
        weight_slice: &[f32],
        bias_slice: Option<&[f32]>,
    ) -> Result<Self> {
        let weight = dev
            .upload_f32_as_bf16(weight_slice)
            .map_err(|e| gpu_err("upload linear_slice.weight", e))?;
        let bias = match bias_slice {
            Some(b) => Some(
                dev.upload_f32_as_bf16(b)
                    .map_err(|e| gpu_err("upload linear_slice.bias", e))?,
            ),
            None => None,
        };
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }
}

struct GpuBarkBlock {
    ln_1: GpuLayerNorm,
    q_proj: GpuLinear,
    k_proj: GpuLinear,
    v_proj: GpuLinear,
    out_proj: GpuLinear,
    ln_2: GpuLayerNorm,
    mlp_in: GpuLinear,
    mlp_out: GpuLinear,
}

impl GpuBarkBlock {
    fn upload(dev: &ComputeDevice, blk: &BarkBlock) -> Result<Self> {
        let h = blk.hidden_size;
        let qkv_chunk = h * h;
        if blk.att_proj.weight.len() != 3 * qkv_chunk {
            return Err(AudioError::DimensionMismatch {
                expected: 3 * qkv_chunk,
                actual: blk.att_proj.weight.len(),
                context: "GpuBarkBlock att_proj weight".to_string(),
            });
        }
        let att_b = blk.att_proj.bias.as_deref();
        let q_proj = GpuLinear::upload_slice(
            dev,
            h,
            h,
            &blk.att_proj.weight[0..qkv_chunk],
            att_b.map(|b| &b[0..h]),
        )?;
        let k_proj = GpuLinear::upload_slice(
            dev,
            h,
            h,
            &blk.att_proj.weight[qkv_chunk..2 * qkv_chunk],
            att_b.map(|b| &b[h..2 * h]),
        )?;
        let v_proj = GpuLinear::upload_slice(
            dev,
            h,
            h,
            &blk.att_proj.weight[2 * qkv_chunk..3 * qkv_chunk],
            att_b.map(|b| &b[2 * h..3 * h]),
        )?;

        Ok(Self {
            ln_1: GpuLayerNorm::upload(dev, &blk.ln_1)?,
            q_proj,
            k_proj,
            v_proj,
            out_proj: GpuLinear::upload(dev, &blk.out_proj)?,
            ln_2: GpuLayerNorm::upload(dev, &blk.ln_2)?,
            mlp_in: GpuLinear::upload(dev, &blk.mlp_in)?,
            mlp_out: GpuLinear::upload(dev, &blk.mlp_out)?,
        })
    }
}

struct GpuLayerKvCache {
    k: ComputeBuffer, // [num_heads, max_seq, head_dim] BF16
    v: ComputeBuffer, // [num_heads, max_seq, head_dim] BF16
}

/// GPU-resident KV cache and pre-allocated single-token decode scratch buffers for [`GpuBarkCausal`].
pub(crate) struct GpuBarkKvCache {
    layers: Vec<GpuLayerKvCache>,
    max_seq: usize,
    len: usize,
    // Pre-allocated decode scratch buffers (`m = 1`, zero per-token allocation!).
    norm_buf: ComputeBuffer,
    q_buf: ComputeBuffer,
    k_buf: ComputeBuffer,
    v_buf: ComputeBuffer,
    attn_buf: ComputeBuffer,
    mlp_buf: ComputeBuffer,
    logits_buf: ComputeBuffer,
}

impl GpuBarkKvCache {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    fn new(
        dev: &ComputeDevice,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        hidden_size: usize,
        mlp_dim: usize,
        out_vocab: usize,
        max_seq: usize,
    ) -> Result<Self> {
        let kv_bytes = num_heads * max_seq * head_dim * 2;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let k = dev.alloc(kv_bytes).map_err(|e| gpu_err("alloc k_cache", e))?;
            let v = dev.alloc(kv_bytes).map_err(|e| gpu_err("alloc v_cache", e))?;
            layers.push(GpuLayerKvCache { k, v });
        }
        Ok(Self {
            layers,
            max_seq,
            len: 0,
            norm_buf: dev
                .alloc(hidden_size * 2)
                .map_err(|e| gpu_err("alloc norm_buf", e))?,
            q_buf: dev
                .alloc(hidden_size * 2)
                .map_err(|e| gpu_err("alloc q_buf", e))?,
            k_buf: dev
                .alloc(hidden_size * 2)
                .map_err(|e| gpu_err("alloc k_buf", e))?,
            v_buf: dev
                .alloc(hidden_size * 2)
                .map_err(|e| gpu_err("alloc v_buf", e))?,
            attn_buf: dev
                .alloc(hidden_size * 2)
                .map_err(|e| gpu_err("alloc attn_buf", e))?,
            mlp_buf: dev
                .alloc(mlp_dim * 2)
                .map_err(|e| gpu_err("alloc mlp_buf", e))?,
            logits_buf: dev
                .alloc(out_vocab * 2)
                .map_err(|e| gpu_err("alloc logits_buf", e))?,
        })
    }
}

/// GPU-resident BF16 causal GPT transformer for Bark Stage 1 (`semantic`) & Stage 2 (`coarse`).
pub(crate) struct GpuBarkCausal {
    dev: Arc<ComputeDevice>,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    mlp_dim: usize,
    layers: Vec<GpuBarkBlock>,
    ln_final: GpuLayerNorm,
    lm_head: GpuLinear,
}

impl fmt::Debug for GpuBarkCausal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuBarkCausal")
            .field("backend", &self.dev.backend_kind())
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.hidden_size)
            .finish()
    }
}

impl GpuBarkCausal {
    pub(crate) fn from_cpu(cpu: &BarkCausalModel) -> Option<Self> {
        let dev = shared_gpu_device()?;
        let h = cpu.config.hidden_size;
        let num_heads = cpu.config.num_heads;
        if h == 0 || num_heads == 0 || !h.is_multiple_of(num_heads) {
            return None;
        }
        let head_dim = h / num_heads;
        if head_dim == 0 || head_dim > 256 {
            return None;
        }
        let mlp_dim = cpu
            .layers
            .first()
            .map_or(4 * h, |l| l.mlp_in.out_features);
        let mut layers = Vec::with_capacity(cpu.layers.len());
        for blk in &cpu.layers {
            layers.push(GpuBarkBlock::upload(&dev, blk).ok()?);
        }
        let ln_final = GpuLayerNorm::upload(&dev, &cpu.ln_final).ok()?;
        let lm_head = GpuLinear::upload(&dev, &cpu.lm_head).ok()?;
        Some(Self {
            dev,
            hidden_size: h,
            num_heads,
            head_dim,
            mlp_dim,
            layers,
            ln_final,
            lm_head,
        })
    }

    pub(crate) fn backend_label(&self) -> &'static str {
        backend_label_for(&self.dev)
    }

    /// Run causal prefill over `[seq_len, hidden_size]` embeddings (already including position embeds)
    /// and return `(final_token_logits, populated_gpu_kv_cache)`.
    pub(crate) fn prefill_embeds(
        &self,
        embeds_with_pos: &[f32],
        seq_len: usize,
        max_cache_len: usize,
    ) -> Result<(Vec<f32>, GpuBarkKvCache)> {
        let h = self.hidden_size;
        let hd = self.head_dim;
        let nh = self.num_heads;
        let max_seq = max_cache_len.max(seq_len);
        let scale = 1.0 / (hd as f32).sqrt();

        let mut cache = GpuBarkKvCache::new(
            &self.dev,
            self.layers.len(),
            nh,
            hd,
            h,
            self.mlp_dim,
            self.lm_head.out_features,
            max_seq,
        )?;

        let x_buf = self
            .dev
            .upload_f32_as_bf16(&embeds_with_pos[..seq_len * h])
            .map_err(|e| gpu_err("upload prefill x", e))?;
        let norm_buf = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill norm", e))?;
        let q_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill q_lh", e))?;
        let k_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill k_lh", e))?;
        let v_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill v_lh", e))?;
        let q_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill q_hl", e))?;
        let k_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill k_hl", e))?;
        let v_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill v_hl", e))?;
        let attn_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill attn_hl", e))?;
        let attn_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc prefill attn_lh", e))?;
        let mlp_buf = self
            .dev
            .alloc(seq_len * self.mlp_dim * 2)
            .map_err(|e| gpu_err("alloc prefill mlp", e))?;

        for (layer, l_cache) in self.layers.iter().zip(cache.layers.iter()) {
            self.dev
                .layer_norm_bf16(
                    &x_buf,
                    Some(&layer.ln_1.weight),
                    layer.ln_1.bias.as_ref(),
                    &norm_buf,
                    seq_len,
                    h,
                    layer.ln_1.eps,
                )
                .map_err(|e| gpu_err("prefill ln1", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.q_proj.weight,
                    &q_lh,
                    seq_len,
                    h,
                    h,
                    layer.q_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("prefill q_proj", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.k_proj.weight,
                    &k_lh,
                    seq_len,
                    h,
                    h,
                    layer.k_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("prefill k_proj", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.v_proj.weight,
                    &v_lh,
                    seq_len,
                    h,
                    h,
                    layer.v_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("prefill v_proj", e))?;

            if seq_len > 1 {
                self.dev
                    .permute_lh_to_hl_bf16(&q_lh, &q_hl, seq_len, nh, hd)
                    .map_err(|e| gpu_err("prefill permute q", e))?;
                self.dev
                    .permute_lh_to_hl_bf16(&k_lh, &k_hl, seq_len, nh, hd)
                    .map_err(|e| gpu_err("prefill permute k", e))?;
                self.dev
                    .permute_lh_to_hl_bf16(&v_lh, &v_hl, seq_len, nh, hd)
                    .map_err(|e| gpu_err("prefill permute v", e))?;
                self.dev
                    .kv_cache_append_bf16(&k_hl, &l_cache.k, nh, seq_len, max_seq, 0, hd)
                    .map_err(|e| gpu_err("prefill kv_append k", e))?;
                self.dev
                    .kv_cache_append_bf16(&v_hl, &l_cache.v, nh, seq_len, max_seq, 0, hd)
                    .map_err(|e| gpu_err("prefill kv_append v", e))?;
                self.dev
                    .flash_attention_gqa_bf16(
                        &q_hl,
                        &l_cache.k,
                        &l_cache.v,
                        &attn_hl,
                        seq_len,
                        max_seq,
                        nh,
                        nh,
                        hd,
                        scale,
                        AttentionMaskMode::Causal.into(),
                        0,
                    )
                    .map_err(|e| gpu_err("prefill flash_attn", e))?;
                self.dev
                    .permute_hl_to_lh_bf16(&attn_hl, &attn_lh, seq_len, nh, hd)
                    .map_err(|e| gpu_err("prefill permute attn", e))?;
            } else {
                self.dev
                    .kv_cache_append_bf16(&k_lh, &l_cache.k, nh, 1, max_seq, 0, hd)
                    .map_err(|e| gpu_err("prefill1 kv_append k", e))?;
                self.dev
                    .kv_cache_append_bf16(&v_lh, &l_cache.v, nh, 1, max_seq, 0, hd)
                    .map_err(|e| gpu_err("prefill1 kv_append v", e))?;
                self.dev
                    .flash_attention_gqa_bf16(
                        &q_lh,
                        &l_cache.k,
                        &l_cache.v,
                        &attn_lh,
                        1,
                        max_seq,
                        nh,
                        nh,
                        hd,
                        scale,
                        AttentionMaskMode::Causal.into(),
                        0,
                    )
                    .map_err(|e| gpu_err("prefill1 flash_attn", e))?;
            }

            self.dev
                .sgemm_bf16_nt(
                    &attn_lh,
                    &layer.out_proj.weight,
                    &x_buf,
                    seq_len,
                    h,
                    h,
                    layer.out_proj.bias.as_ref(),
                    true,
                )
                .map_err(|e| gpu_err("prefill out_proj", e))?;

            self.dev
                .layer_norm_bf16(
                    &x_buf,
                    Some(&layer.ln_2.weight),
                    layer.ln_2.bias.as_ref(),
                    &norm_buf,
                    seq_len,
                    h,
                    layer.ln_2.eps,
                )
                .map_err(|e| gpu_err("prefill ln2", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.mlp_in.weight,
                    &mlp_buf,
                    seq_len,
                    layer.mlp_in.out_features,
                    layer.mlp_in.in_features,
                    layer.mlp_in.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("prefill mlp_in", e))?;
            self.dev
                .gelu_bf16(&mlp_buf, seq_len * layer.mlp_in.out_features)
                .map_err(|e| gpu_err("prefill gelu", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &mlp_buf,
                    &layer.mlp_out.weight,
                    &x_buf,
                    seq_len,
                    layer.mlp_out.out_features,
                    layer.mlp_out.in_features,
                    layer.mlp_out.bias.as_ref(),
                    true,
                )
                .map_err(|e| gpu_err("prefill mlp_out", e))?;
        }

        cache.len = seq_len;

        // Extract final token row and project through `ln_final` + `lm_head`.
        let last_tok_buf = self
            .dev
            .alloc(h * 2)
            .map_err(|e| gpu_err("alloc last_tok", e))?;
        self.dev
            .copy_d2d(&last_tok_buf, 0, &x_buf, (seq_len - 1) * h * 2, h * 2)
            .map_err(|e| gpu_err("copy last_tok", e))?;
        self.dev
            .layer_norm_bf16(
                &last_tok_buf,
                Some(&self.ln_final.weight),
                self.ln_final.bias.as_ref(),
                &cache.norm_buf,
                1,
                h,
                self.ln_final.eps,
            )
            .map_err(|e| gpu_err("prefill ln_final", e))?;
        self.dev
            .sgemm_bf16_nt(
                &cache.norm_buf,
                &self.lm_head.weight,
                &cache.logits_buf,
                1,
                self.lm_head.out_features,
                self.lm_head.in_features,
                self.lm_head.bias.as_ref(),
                false,
            )
            .map_err(|e| gpu_err("prefill lm_head", e))?;

        let logits = self
            .dev
            .download_bf16_as_f32(&cache.logits_buf, self.lm_head.out_features)
            .map_err(|e| gpu_err("download prefill logits", e))?;
        Ok((logits, cache))
    }

    /// Single-token cached causal decode step (`m = 1`): runs all layers + `ln_final` + `lm_head`
    /// in a single compute encoder with zero blit switches and zero per-layer scratch allocations.
    pub(crate) fn decode_step(
        &self,
        embed_with_pos: &[f32],
        cache: &mut GpuBarkKvCache,
    ) -> Result<Vec<f32>> {
        let pos = cache.len;
        if pos >= cache.max_seq {
            return Err(AudioError::InvalidConfig(format!(
                "GpuBarkCausal KV-cache overflow at pos={pos} (max_seq={})",
                cache.max_seq
            )));
        }
        let h = self.hidden_size;
        let hd = self.head_dim;
        let nh = self.num_heads;
        let max_seq = cache.max_seq;
        let scale = 1.0 / (hd as f32).sqrt();

        let x_buf = self
            .dev
            .upload_f32_as_bf16(&embed_with_pos[..h])
            .map_err(|e| gpu_err("upload decode x", e))?;

        for (layer, l_cache) in self.layers.iter().zip(cache.layers.iter()) {
            self.dev
                .layer_norm_bf16(
                    &x_buf,
                    Some(&layer.ln_1.weight),
                    layer.ln_1.bias.as_ref(),
                    &cache.norm_buf,
                    1,
                    h,
                    layer.ln_1.eps,
                )
                .map_err(|e| gpu_err("decode ln1", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &cache.norm_buf,
                    &layer.q_proj.weight,
                    &cache.q_buf,
                    1,
                    h,
                    h,
                    layer.q_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("decode q_proj", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &cache.norm_buf,
                    &layer.k_proj.weight,
                    &cache.k_buf,
                    1,
                    h,
                    h,
                    layer.k_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("decode k_proj", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &cache.norm_buf,
                    &layer.v_proj.weight,
                    &cache.v_buf,
                    1,
                    h,
                    h,
                    layer.v_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("decode v_proj", e))?;
            // For `seq_len = 1`, `[1, nh, hd]` is byte-identical to `[nh, 1, hd]` — zero permute!
            self.dev
                .kv_cache_append_bf16(&cache.k_buf, &l_cache.k, nh, 1, max_seq, pos, hd)
                .map_err(|e| gpu_err("decode kv_append k", e))?;
            self.dev
                .kv_cache_append_bf16(&cache.v_buf, &l_cache.v, nh, 1, max_seq, pos, hd)
                .map_err(|e| gpu_err("decode kv_append v", e))?;
            self.dev
                .flash_attention_gqa_bf16(
                    &cache.q_buf,
                    &l_cache.k,
                    &l_cache.v,
                    &cache.attn_buf,
                    1,
                    max_seq,
                    nh,
                    nh,
                    hd,
                    scale,
                    AttentionMaskMode::Causal.into(),
                    pos,
                )
                .map_err(|e| gpu_err("decode flash_attn", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &cache.attn_buf,
                    &layer.out_proj.weight,
                    &x_buf,
                    1,
                    h,
                    h,
                    layer.out_proj.bias.as_ref(),
                    true,
                )
                .map_err(|e| gpu_err("decode out_proj", e))?;

            self.dev
                .layer_norm_bf16(
                    &x_buf,
                    Some(&layer.ln_2.weight),
                    layer.ln_2.bias.as_ref(),
                    &cache.norm_buf,
                    1,
                    h,
                    layer.ln_2.eps,
                )
                .map_err(|e| gpu_err("decode ln2", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &cache.norm_buf,
                    &layer.mlp_in.weight,
                    &cache.mlp_buf,
                    1,
                    layer.mlp_in.out_features,
                    layer.mlp_in.in_features,
                    layer.mlp_in.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("decode mlp_in", e))?;
            self.dev
                .gelu_bf16(&cache.mlp_buf, layer.mlp_in.out_features)
                .map_err(|e| gpu_err("decode gelu", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &cache.mlp_buf,
                    &layer.mlp_out.weight,
                    &x_buf,
                    1,
                    layer.mlp_out.out_features,
                    layer.mlp_out.in_features,
                    layer.mlp_out.bias.as_ref(),
                    true,
                )
                .map_err(|e| gpu_err("decode mlp_out", e))?;
        }

        cache.len += 1;

        self.dev
            .layer_norm_bf16(
                &x_buf,
                Some(&self.ln_final.weight),
                self.ln_final.bias.as_ref(),
                &cache.norm_buf,
                1,
                h,
                self.ln_final.eps,
            )
            .map_err(|e| gpu_err("decode ln_final", e))?;
        self.dev
            .sgemm_bf16_nt(
                &cache.norm_buf,
                &self.lm_head.weight,
                &cache.logits_buf,
                1,
                self.lm_head.out_features,
                self.lm_head.in_features,
                self.lm_head.bias.as_ref(),
                false,
            )
            .map_err(|e| gpu_err("decode lm_head", e))?;

        self.dev
            .download_bf16_as_f32(&cache.logits_buf, self.lm_head.out_features)
            .map_err(|e| gpu_err("download decode logits", e))
    }
}

/// GPU-resident BF16 bidirectional transformer for Bark Stage 3 (`fine_acoustics`, codebooks 2..8).
pub(crate) struct GpuBarkFine {
    dev: Arc<ComputeDevice>,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    mlp_dim: usize,
    layers: Vec<GpuBarkBlock>,
    ln_final: GpuLayerNorm,
    lm_heads: Vec<GpuLinear>,
}

impl fmt::Debug for GpuBarkFine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuBarkFine")
            .field("backend", &self.dev.backend_kind())
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.hidden_size)
            .finish()
    }
}

impl GpuBarkFine {
    pub(crate) fn from_cpu(cpu: &BarkFineModel) -> Option<Self> {
        let dev = shared_gpu_device()?;
        let h = cpu.config.hidden_size;
        let num_heads = cpu.config.num_heads;
        if h == 0 || num_heads == 0 || !h.is_multiple_of(num_heads) {
            return None;
        }
        let head_dim = h / num_heads;
        if head_dim == 0 || head_dim > 256 {
            return None;
        }
        let mlp_dim = cpu
            .layers
            .first()
            .map_or(4 * h, |l| l.mlp_in.out_features);
        let mut layers = Vec::with_capacity(cpu.layers.len());
        for blk in &cpu.layers {
            layers.push(GpuBarkBlock::upload(&dev, blk).ok()?);
        }
        let ln_final = GpuLayerNorm::upload(&dev, &cpu.ln_final).ok()?;
        let mut lm_heads = Vec::with_capacity(cpu.lm_heads.len());
        for head in &cpu.lm_heads {
            lm_heads.push(GpuLinear::upload(&dev, head).ok()?);
        }
        Some(Self {
            dev,
            hidden_size: h,
            num_heads,
            head_dim,
            mlp_dim,
            layers,
            ln_final,
            lm_heads,
        })
    }

    pub(crate) fn forward_embeds(
        &self,
        embeds_with_pos: &[f32],
        seq_len: usize,
        head_idx: usize,
    ) -> Result<Vec<f32>> {
        let lm_head = self.lm_heads.get(head_idx).ok_or_else(|| {
            AudioError::InvalidConfig(format!(
                "GpuBarkFine head_idx {head_idx} out of bounds (len={})",
                self.lm_heads.len()
            ))
        })?;
        let h = self.hidden_size;
        let hd = self.head_dim;
        let nh = self.num_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let x_buf = self
            .dev
            .upload_f32_as_bf16(&embeds_with_pos[..seq_len * h])
            .map_err(|e| gpu_err("upload fine x", e))?;
        let norm_buf = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine norm", e))?;
        let q_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine q_lh", e))?;
        let k_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine k_lh", e))?;
        let v_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine v_lh", e))?;
        let q_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine q_hl", e))?;
        let k_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine k_hl", e))?;
        let v_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine v_hl", e))?;
        let attn_hl = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine attn_hl", e))?;
        let attn_lh = self
            .dev
            .alloc(seq_len * h * 2)
            .map_err(|e| gpu_err("alloc fine attn_lh", e))?;
        let mlp_buf = self
            .dev
            .alloc(seq_len * self.mlp_dim * 2)
            .map_err(|e| gpu_err("alloc fine mlp", e))?;

        for layer in &self.layers {
            self.dev
                .layer_norm_bf16(
                    &x_buf,
                    Some(&layer.ln_1.weight),
                    layer.ln_1.bias.as_ref(),
                    &norm_buf,
                    seq_len,
                    h,
                    layer.ln_1.eps,
                )
                .map_err(|e| gpu_err("fine ln1", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.q_proj.weight,
                    &q_lh,
                    seq_len,
                    h,
                    h,
                    layer.q_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("fine q_proj", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.k_proj.weight,
                    &k_lh,
                    seq_len,
                    h,
                    h,
                    layer.k_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("fine k_proj", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.v_proj.weight,
                    &v_lh,
                    seq_len,
                    h,
                    h,
                    layer.v_proj.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("fine v_proj", e))?;

            if seq_len > 1 {
                self.dev
                    .permute_lh_to_hl_bf16(&q_lh, &q_hl, seq_len, nh, hd)
                    .map_err(|e| gpu_err("fine permute q", e))?;
                self.dev
                    .permute_lh_to_hl_bf16(&k_lh, &k_hl, seq_len, nh, hd)
                    .map_err(|e| gpu_err("fine permute k", e))?;
                self.dev
                    .permute_lh_to_hl_bf16(&v_lh, &v_hl, seq_len, nh, hd)
                    .map_err(|e| gpu_err("fine permute v", e))?;
                self.dev
                    .flash_attention_gqa_bf16(
                        &q_hl,
                        &k_hl,
                        &v_hl,
                        &attn_hl,
                        seq_len,
                        seq_len,
                        nh,
                        nh,
                        hd,
                        scale,
                        AttentionMaskMode::None.into(),
                        0,
                    )
                    .map_err(|e| gpu_err("fine flash_attn", e))?;
                self.dev
                    .permute_hl_to_lh_bf16(&attn_hl, &attn_lh, seq_len, nh, hd)
                    .map_err(|e| gpu_err("fine permute attn", e))?;
            } else {
                self.dev
                    .flash_attention_gqa_bf16(
                        &q_lh,
                        &k_lh,
                        &v_lh,
                        &attn_lh,
                        1,
                        1,
                        nh,
                        nh,
                        hd,
                        scale,
                        AttentionMaskMode::None.into(),
                        0,
                    )
                    .map_err(|e| gpu_err("fine1 flash_attn", e))?;
            }

            self.dev
                .sgemm_bf16_nt(
                    &attn_lh,
                    &layer.out_proj.weight,
                    &x_buf,
                    seq_len,
                    h,
                    h,
                    layer.out_proj.bias.as_ref(),
                    true,
                )
                .map_err(|e| gpu_err("fine out_proj", e))?;

            self.dev
                .layer_norm_bf16(
                    &x_buf,
                    Some(&layer.ln_2.weight),
                    layer.ln_2.bias.as_ref(),
                    &norm_buf,
                    seq_len,
                    h,
                    layer.ln_2.eps,
                )
                .map_err(|e| gpu_err("fine ln2", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &norm_buf,
                    &layer.mlp_in.weight,
                    &mlp_buf,
                    seq_len,
                    layer.mlp_in.out_features,
                    layer.mlp_in.in_features,
                    layer.mlp_in.bias.as_ref(),
                    false,
                )
                .map_err(|e| gpu_err("fine mlp_in", e))?;
            self.dev
                .gelu_bf16(&mlp_buf, seq_len * layer.mlp_in.out_features)
                .map_err(|e| gpu_err("fine gelu", e))?;
            self.dev
                .sgemm_bf16_nt(
                    &mlp_buf,
                    &layer.mlp_out.weight,
                    &x_buf,
                    seq_len,
                    layer.mlp_out.out_features,
                    layer.mlp_out.in_features,
                    layer.mlp_out.bias.as_ref(),
                    true,
                )
                .map_err(|e| gpu_err("fine mlp_out", e))?;
        }

        self.dev
            .layer_norm_bf16(
                &x_buf,
                Some(&self.ln_final.weight),
                self.ln_final.bias.as_ref(),
                &norm_buf,
                seq_len,
                h,
                self.ln_final.eps,
            )
            .map_err(|e| gpu_err("fine ln_final", e))?;

        let logits_buf = self
            .dev
            .alloc(seq_len * lm_head.out_features * 2)
            .map_err(|e| gpu_err("alloc fine logits", e))?;
        self.dev
            .sgemm_bf16_nt(
                &norm_buf,
                &lm_head.weight,
                &logits_buf,
                seq_len,
                lm_head.out_features,
                lm_head.in_features,
                lm_head.bias.as_ref(),
                false,
            )
            .map_err(|e| gpu_err("fine lm_head", e))?;

        self.dev
            .download_bf16_as_f32(&logits_buf, seq_len * lm_head.out_features)
            .map_err(|e| gpu_err("download fine logits", e))
    }
}
