//! Text encoders for diffusion-pipeline prompt → embedding paths.
//!
//! - **CLIP-L / CLIP-G** (this file): pre-norm Transformer with LayerNorm +
//!   multi-head self-attention + quick_gelu MLP. Learned absolute position
//!   embeddings (77 max). Causal mask during attention. Used by SD 1.5 /
//!   SDXL / Flux (Flux uses CLIP-L for the pooled vector input).
//! - **T5** (`t5` submodule): T5-XXL encoder used by Flux for the bulk of
//!   the text conditioning (4096-dim per-token embedding, 256–512 tokens).

pub mod t5;

pub use t5::{
    text_encoder_e8_bits_from_env, text_encoder_leech_bits_from_env, text_encoder_wy_rank_from_env,
    TextEncoderQuant,
};

use crate::config::CLIPTextConfig;
use crate::error::{DiffusionError, Result};
use crate::layers::{Attention, LayerNorm, Linear, gelu_inplace, quick_gelu_inplace};
use crate::weight::{ComponentTensors, load_embedding, load_layer_norm, load_linear};

/// CLIP MLP activation. CLIP-L uses `quick_gelu` (OpenAI's Hendrycks-Gimpel
/// approximation); CLIP-G (OpenCLIP) uses true `gelu`.
#[derive(Clone, Copy, Debug)]
pub enum CLIPActivation {
    QuickGelu,
    Gelu,
}

impl CLIPActivation {
    pub fn from_name(s: &str) -> Self {
        match s {
            "gelu" | "GELU" | "gelu_pytorch_tanh" => CLIPActivation::Gelu,
            // Default and "quick_gelu" → QuickGelu
            _ => CLIPActivation::QuickGelu,
        }
    }
    fn apply(self, x: &mut [f32]) {
        match self {
            CLIPActivation::QuickGelu => quick_gelu_inplace(x),
            CLIPActivation::Gelu => gelu_inplace(x),
        }
    }
}

pub struct CLIPMLP {
    pub fc1: Linear,
    pub fc2: Linear,
    pub activation: CLIPActivation,
}

impl CLIPMLP {
    pub fn new(hidden: usize, intermediate: usize, activation: CLIPActivation) -> Self {
        Self {
            fc1: Linear::new(hidden, intermediate, true),
            fc2: Linear::new(intermediate, hidden, true),
            activation,
        }
    }
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / self.fc1.in_features;
        let mut hidden_buf = Vec::new();
        let mut out = vec![0.0f32; n * self.fc2.out_features];
        self.forward_into(x, &mut hidden_buf, &mut out);
        out
    }

    pub fn forward_into(&self, x: &[f32], hidden_buf: &mut Vec<f32>, out: &mut [f32]) {
        let n = x.len() / self.fc1.in_features;
        hidden_buf.resize(n * self.fc1.out_features, 0.0);
        self.fc1.forward_batch(x, hidden_buf);
        self.activation.apply(hidden_buf);
        self.fc2.forward_batch(hidden_buf, out);
    }
}

pub struct CLIPEncoderLayer {
    pub layer_norm1: LayerNorm,
    pub self_attn: Attention,
    pub layer_norm2: LayerNorm,
    pub mlp: CLIPMLP,
}

impl CLIPEncoderLayer {
    pub fn new(
        hidden: usize,
        num_heads: usize,
        head_dim: usize,
        intermediate: usize,
        eps: f32,
        activation: CLIPActivation,
    ) -> Self {
        Self {
            layer_norm1: LayerNorm::new(hidden, eps),
            // OpenAI CLIP has biases on q_proj/k_proj/v_proj (unlike SD's UNet
            // attention). Without qkv_bias=true, load_linear silently drops the
            // bias values from the safetensors, producing wildly off CLIP
            // embeddings (~cos_sim 0.4 vs diffusers' reference).
            self_attn: Attention::new_with_qkv_bias(
                hidden, hidden, num_heads, head_dim, true, true,
            ),
            layer_norm2: LayerNorm::new(hidden, eps),
            mlp: CLIPMLP::new(hidden, intermediate, activation),
        }
    }

    /// Forward over [n × seq × hidden].
    pub fn forward(&self, x: &mut Vec<f32>, n: usize, seq: usize) {
        let mut x_norm = Vec::with_capacity(x.len());
        let mut tmp = vec![0.0f32; x.len()];
        let mut mlp_hidden = Vec::new();
        self.forward_with_scratch(x, n, seq, &mut x_norm, &mut tmp, &mut mlp_hidden);
    }

    /// Forward over `[n × seq × hidden]` reusing caller-owned scratch buffers
    /// across all encoder layers (eliminates ~96 heap allocations per encode).
    pub fn forward_with_scratch(
        &self,
        x: &mut [f32],
        n: usize,
        seq: usize,
        x_norm: &mut Vec<f32>,
        tmp: &mut Vec<f32>,
        mlp_hidden: &mut Vec<f32>,
    ) {
        // pre-norm + self-attn (causal)
        x_norm.clear();
        x_norm.extend_from_slice(x);
        self.layer_norm1.forward_inplace(x_norm);
        tmp.resize(x.len(), 0.0);
        self.self_attn.forward(x_norm, x_norm, n, seq, seq, /*causal=*/ true, tmp);
        for (dst, &src) in x.iter_mut().zip(tmp.iter()) {
            *dst += src;
        }

        // pre-norm + mlp
        x_norm.clear();
        x_norm.extend_from_slice(x);
        self.layer_norm2.forward_inplace(x_norm);
        self.mlp.forward_into(x_norm, mlp_hidden, tmp);
        for (dst, &src) in x.iter_mut().zip(tmp.iter()) {
            *dst += src;
        }
    }
}

pub struct CLIPTextModel {
    pub config: CLIPTextConfig,
    pub token_embedding: Vec<f32>,    // [vocab_size × hidden_size]
    pub position_embedding: Vec<f32>, // [max_position × hidden_size]
    pub layers: Vec<CLIPEncoderLayer>,
    pub final_layer_norm: LayerNorm,
    /// SDXL's CLIP-G has a learned text_projection that produces the pooled
    /// embedding consumed by the SDXL UNet. CLIP-L for SD 1.5 doesn't use it.
    pub text_projection: Option<Linear>,
}

impl CLIPTextModel {
    pub fn from_config(config: CLIPTextConfig) -> Self {
        let head_dim = config.hidden_size / config.num_attention_heads;
        let activation = CLIPActivation::from_name(&config.hidden_act);
        let layers = (0..config.num_hidden_layers)
            .map(|_| CLIPEncoderLayer::new(
                config.hidden_size,
                config.num_attention_heads,
                head_dim,
                config.intermediate_size,
                config.layer_norm_eps,
                activation,
            ))
            .collect();
        Self {
            token_embedding: vec![0.0; config.vocab_size * config.hidden_size],
            position_embedding: vec![0.0; config.max_position_embeddings * config.hidden_size],
            layers,
            final_layer_norm: LayerNorm::new(config.hidden_size, config.layer_norm_eps),
            text_projection: None,
            config,
        }
    }

    /// Encode tokenized prompt → final hidden states [seq_len × hidden_size]
    /// (after `final_layer_norm`). Used for SD 1.5 cross-attention and for
    /// the SDXL pooled-projection path.
    pub fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>> {
        self.forward_layers(input_ids, None)
    }

    /// Quantize all transformer attention and MLP linear projections in this CLIP
    /// encoder to Hadamard + zero-LUT $E_8$ lattice format (`Bit3` = 3.25 bpw /
    /// ~9.8× smaller than f32, `Bit2` = 2.25 bpw / ~14× smaller than f32).
    pub fn quantize_to_e8(&mut self, bits: klearu_accel::e8::E8Bits) {
        for layer in &mut self.layers {
            layer.self_attn.to_q.quantize_to_e8(bits);
            layer.self_attn.to_k.quantize_to_e8(bits);
            layer.self_attn.to_v.quantize_to_e8(bits);
            layer.self_attn.to_out.quantize_to_e8(bits);
            layer.mlp.fc1.quantize_to_e8(bits);
            layer.mlp.fc2.quantize_to_e8(bits);
        }
        if let Some(ref mut proj) = self.text_projection {
            proj.quantize_to_e8(bits);
        }
    }

    /// Quantize all transformer attention and MLP linear projections in this CLIP
    /// encoder to optional Compact WY + Hadamard + zero-LUT Leech $\Lambda_{24}$ format
    /// (`Bit1_5` = 1.667 bpw, `Bit2_5` = 2.667 bpw).
    pub fn quantize_to_leech(&mut self, bits: klearu_accel::leech::LeechBits, wy_rank: usize) {
        for layer in &mut self.layers {
            layer.self_attn.to_q.quantize_to_leech(bits, wy_rank);
            layer.self_attn.to_k.quantize_to_leech(bits, wy_rank);
            layer.self_attn.to_v.quantize_to_leech(bits, wy_rank);
            layer.self_attn.to_out.quantize_to_leech(bits, wy_rank);
            layer.mlp.fc1.quantize_to_leech(bits, wy_rank);
            layer.mlp.fc2.quantize_to_leech(bits, wy_rank);
        }
        if let Some(ref mut proj) = self.text_projection {
            proj.quantize_to_leech(bits, wy_rank);
        }
    }

    /// Quantize CLIP weights if `KLEARU_TEXT_ENCODER_LEECH=1.5|2.5` (with optional
    /// `KLEARU_TEXT_ENCODER_WY=<k>`) or `KLEARU_TEXT_ENCODER_E8=3|2` is set.
    /// Leech takes precedence over E8 when both are configured.
    pub fn maybe_quantize_from_env(&mut self) -> Option<TextEncoderQuant> {
        if let Some(bits) = text_encoder_leech_bits_from_env() {
            let wy_rank = text_encoder_wy_rank_from_env();
            self.quantize_to_leech(bits, wy_rank);
            return Some(TextEncoderQuant::Leech { bits, wy_rank });
        }
        let bits = text_encoder_e8_bits_from_env()?;
        self.quantize_to_e8(bits);
        Some(TextEncoderQuant::E8(bits))
    }

    fn embed_batch(&self, batch_ids: &[&[u32]]) -> Result<(Vec<f32>, usize)> {
        if batch_ids.is_empty() {
            return Err(DiffusionError::ShapeMismatch {
                expected: "≥1 sequence".into(),
                got: "0".into(),
            });
        }
        let seq = batch_ids[0].len();
        if seq > self.config.max_position_embeddings {
            return Err(DiffusionError::Unsupported(
                format!("seq_len {seq} > max_position {}", self.config.max_position_embeddings),
            ));
        }
        for ids in &batch_ids[1..] {
            if ids.len() != seq {
                return Err(DiffusionError::ShapeMismatch {
                    expected: format!("uniform batch seq_len {seq}"),
                    got: format!("{}", ids.len()),
                });
            }
        }
        let h = self.config.hidden_size;
        let n = batch_ids.len();
        let mut x = vec![0.0f32; n * seq * h];
        for (bi, ids) in batch_ids.iter().enumerate() {
            let b_off = bi * seq * h;
            for (i, &tok) in ids.iter().enumerate() {
                let tok = tok as usize;
                if tok >= self.config.vocab_size {
                    return Err(DiffusionError::Unsupported(
                        format!("token id {tok} >= vocab_size {}", self.config.vocab_size),
                    ));
                }
                let dst = &mut x[b_off + i * h..b_off + (i + 1) * h];
                let tok_row = &self.token_embedding[tok * h..(tok + 1) * h];
                let pos_row = &self.position_embedding[i * h..(i + 1) * h];
                for ((d, &t), &p) in dst.iter_mut().zip(tok_row.iter()).zip(pos_row.iter()) {
                    *d = t + p;
                }
            }
        }
        Ok((x, seq))
    }

    /// Batched encode over `N` equal-length sequences (`batch_ids`). Sweeps
    /// encoder weights once across the entire batch (halving ~2.8 GB CLIP-G
    /// weight reads when batching cond + uncond for CFG).
    pub fn forward_layers_batch(
        &self,
        batch_ids: &[&[u32]],
        return_layer_index: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        let (mut x, seq) = self.embed_batch(batch_ids)?;
        let n = batch_ids.len();
        let h = self.config.hidden_size;

        let stop_at = return_layer_index.unwrap_or(self.layers.len() - 1);
        let stop_at = stop_at.min(self.layers.len() - 1);
        let mut x_norm = Vec::with_capacity(x.len());
        let mut tmp = vec![0.0f32; x.len()];
        let mut mlp_hidden = Vec::new();
        for layer in self.layers.iter().take(stop_at + 1) {
            layer.forward_with_scratch(&mut x, n, seq, &mut x_norm, &mut tmp, &mut mlp_hidden);
        }

        if return_layer_index.is_none() {
            self.final_layer_norm.forward_inplace(&mut x);
        }

        let stride = seq * h;
        Ok((0..n)
            .map(|bi| x[bi * stride..(bi + 1) * stride].to_vec())
            .collect())
    }

    /// Generalised encode: returns the hidden state at `return_layer_index`
    /// (0-indexed; `Some(n_layers - 2)` is the penultimate hidden used by
    /// SDXL for cross-attention; `None` means apply all layers AND
    /// `final_layer_norm`, matching the original `forward` semantics).
    ///
    /// SDXL convention: cross-attn embedding = hidden_states[-2] = the
    /// pre-final-norm hidden after the last-but-one encoder layer. The
    /// final layer-norm is skipped for that path.
    pub fn forward_layers(
        &self,
        input_ids: &[u32],
        return_layer_index: Option<usize>,
    ) -> Result<Vec<f32>> {
        let mut batch = self.forward_layers_batch(&[input_ids], return_layer_index)?;
        Ok(batch.pop().unwrap())
    }

    /// Batched single-pass encode returning intermediate hidden states at
    /// `return_layer_index` for EVERY item in `batch_ids`, plus final pooled
    /// EOS projections only for the items listed in `pooled_indices`.
    fn forward_layers_with_selected_pooled_batch(
        &self,
        batch_ids: &[&[u32]],
        return_layer_index: usize,
        pooled_indices: &[usize],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let (mut x, seq) = self.embed_batch(batch_ids)?;
        let n = batch_ids.len();
        let h = self.config.hidden_size;
        let stride = seq * h;

        let capture_at = return_layer_index.min(self.layers.len() - 1);
        let mut x_norm = Vec::with_capacity(x.len());
        let mut tmp = vec![0.0f32; x.len()];
        let mut mlp_hidden = Vec::new();
        for layer in self.layers.iter().take(capture_at + 1) {
            layer.forward_with_scratch(&mut x, n, seq, &mut x_norm, &mut tmp, &mut mlp_hidden);
        }

        let intermediates: Vec<Vec<f32>> = (0..n)
            .map(|bi| x[bi * stride..(bi + 1) * stride].to_vec())
            .collect();

        if pooled_indices.is_empty() {
            return Ok((intermediates, Vec::new()));
        }

        let n_pool = pooled_indices.len();
        let mut x_pool = Vec::with_capacity(n_pool * stride);
        for &idx in pooled_indices {
            x_pool.extend_from_slice(&x[idx * stride..(idx + 1) * stride]);
        }
        for layer in &self.layers[capture_at + 1..] {
            layer.forward_with_scratch(&mut x_pool, n_pool, seq, &mut x_norm, &mut tmp, &mut mlp_hidden);
        }
        self.final_layer_norm.forward_inplace(&mut x_pool);

        let mut pooled_out = Vec::with_capacity(n_pool);
        for (pi, &batch_idx) in pooled_indices.iter().enumerate() {
            let ids = batch_ids[batch_idx];
            let eos_pos = ids
                .iter()
                .position(|&t| t == 49407 /* CLIP <|endoftext|> */)
                .unwrap_or(ids.len() - 1);
            let pooled = &x_pool[pi * stride + eos_pos * h..pi * stride + (eos_pos + 1) * h];
            let proj = match &self.text_projection {
                Some(p) => {
                    let mut out = vec![0.0f32; p.out_features];
                    p.forward(pooled, &mut out);
                    out
                }
                None => pooled.to_vec(),
            };
            pooled_out.push(proj);
        }
        Ok((intermediates, pooled_out))
    }

    /// Batched single-pass encode returning `(intermediate, pooled)` for every
    /// sequence in `batch_ids`.
    pub fn forward_layers_with_pooled_batch(
        &self,
        batch_ids: &[&[u32]],
        return_layer_index: usize,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let indices: Vec<usize> = (0..batch_ids.len()).collect();
        let (inter, pooled) = self.forward_layers_with_selected_pooled_batch(
            batch_ids,
            return_layer_index,
            &indices,
        )?;
        Ok(inter.into_iter().zip(pooled).collect())
    }

    /// Single-pass encode returning both the hidden state after `return_layer_index`
    /// (pre-`final_layer_norm`) and the final pooled EOS projection. Avoids running
    /// CLIP-G's encoder stack twice in SDXL dual encoding.
    pub fn forward_layers_with_pooled(
        &self,
        input_ids: &[u32],
        return_layer_index: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut batch = self.forward_layers_with_pooled_batch(&[input_ids], return_layer_index)?;
        Ok(batch.pop().unwrap())
    }

    /// Load weights from an opened CLIP component (text_encoder/ or text_encoder_2/).
    /// Tensor naming follows HF transformers CLIPTextModel convention.
    pub fn load_from(&mut self, comp: &ComponentTensors) -> Result<()> {
        // Embeddings
        load_embedding(comp, "text_model.embeddings.token_embedding.weight",
            &mut self.token_embedding)?;
        load_embedding(comp, "text_model.embeddings.position_embedding.weight",
            &mut self.position_embedding)?;
        // Encoder layers
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let p = format!("text_model.encoder.layers.{i}");
            load_layer_norm(comp, &format!("{p}.layer_norm1"), &mut layer.layer_norm1)?;
            load_linear(comp, &format!("{p}.self_attn.q_proj"), &mut layer.self_attn.to_q)?;
            load_linear(comp, &format!("{p}.self_attn.k_proj"), &mut layer.self_attn.to_k)?;
            load_linear(comp, &format!("{p}.self_attn.v_proj"), &mut layer.self_attn.to_v)?;
            load_linear(comp, &format!("{p}.self_attn.out_proj"), &mut layer.self_attn.to_out)?;
            load_layer_norm(comp, &format!("{p}.layer_norm2"), &mut layer.layer_norm2)?;
            load_linear(comp, &format!("{p}.mlp.fc1"), &mut layer.mlp.fc1)?;
            load_linear(comp, &format!("{p}.mlp.fc2"), &mut layer.mlp.fc2)?;
        }
        load_layer_norm(comp, "text_model.final_layer_norm", &mut self.final_layer_norm)?;
        // CLIP-G has a learned projection used for the pooled output.
        if comp.has("text_projection.weight") {
            let mut proj = Linear::new(self.config.hidden_size, self.config.hidden_size, false);
            load_linear(comp, "text_projection", &mut proj)?;
            self.text_projection = Some(proj);
        }
        let _ = self.maybe_quantize_from_env();
        Ok(())
    }

    /// CLIP-G's pooled embedding: take the hidden state at the EOS position,
    /// project through `text_projection`. SDXL feeds this into TextTimeEmbedding.
    /// `eos_token_position` is the index of the EOS token in `input_ids`.
    pub fn pooled_forward(&self, input_ids: &[u32]) -> Result<Vec<f32>> {
        let h_states = self.forward(input_ids)?;
        let eos_pos = input_ids.iter()
            .position(|&t| t == 49407 /* CLIP <|endoftext|> */)
            .unwrap_or(input_ids.len() - 1);
        let h = self.config.hidden_size;
        let pooled = &h_states[eos_pos * h..(eos_pos + 1) * h];
        let proj = match &self.text_projection {
            Some(p) => {
                let mut out = vec![0.0f32; p.out_features];
                p.forward(pooled, &mut out);
                out
            }
            None => pooled.to_vec(),
        };
        Ok(proj)
    }
}

impl CLIPTextModel {
    /// Long-prompt chunked forward. Batches all chunks through the encoder in a
    /// single weight sweep and concatenates the resulting hidden states along
    /// the sequence axis. Each chunk must be `max_position_embeddings` long
    /// (typically 77). Returns `[chunks.len() * max_position, hidden]`.
    pub fn forward_chunked(
        &self,
        chunks: &[Vec<u32>],
        return_layer_index: Option<usize>,
    ) -> Result<Vec<f32>> {
        if chunks.is_empty() {
            return Err(DiffusionError::ShapeMismatch {
                expected: "≥1 chunk".into(),
                got: "0".into(),
            });
        }
        let h = self.config.hidden_size;
        let seq = self.config.max_position_embeddings;
        for chunk in chunks {
            if chunk.len() != seq {
                return Err(DiffusionError::ShapeMismatch {
                    expected: format!("{seq} tokens per chunk"),
                    got: format!("{}", chunk.len()),
                });
            }
        }
        let refs: Vec<&[u32]> = chunks.iter().map(|c| c.as_slice()).collect();
        let parts = self.forward_layers_batch(&refs, return_layer_index)?;
        let mut out = Vec::with_capacity(chunks.len() * seq * h);
        for part in parts {
            out.extend_from_slice(&part);
        }
        Ok(out)
    }

    /// Batched chunked forward for a `(cond, uncond)` CFG prompt pair. Sweeps
    /// model weights once across all `cond` + `uncond` chunks.
    pub fn forward_chunked_pair(
        &self,
        cond_chunks: &[Vec<u32>],
        uncond_chunks: &[Vec<u32>],
        return_layer_index: Option<usize>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if cond_chunks.is_empty() || uncond_chunks.is_empty() {
            return Err(DiffusionError::ShapeMismatch {
                expected: "≥1 chunk for both cond and uncond".into(),
                got: format!("cond={}, uncond={}", cond_chunks.len(), uncond_chunks.len()),
            });
        }
        let h = self.config.hidden_size;
        let seq = self.config.max_position_embeddings;
        for chunk in cond_chunks.iter().chain(uncond_chunks.iter()) {
            if chunk.len() != seq {
                return Err(DiffusionError::ShapeMismatch {
                    expected: format!("{seq} tokens per chunk"),
                    got: format!("{}", chunk.len()),
                });
            }
        }
        let mut refs: Vec<&[u32]> = Vec::with_capacity(cond_chunks.len() + uncond_chunks.len());
        refs.extend(cond_chunks.iter().map(|c| c.as_slice()));
        refs.extend(uncond_chunks.iter().map(|c| c.as_slice()));
        let parts = self.forward_layers_batch(&refs, return_layer_index)?;
        let n_cond = cond_chunks.len();
        let mut cond_out = Vec::with_capacity(n_cond * seq * h);
        for part in &parts[..n_cond] {
            cond_out.extend_from_slice(part);
        }
        let mut uncond_out = Vec::with_capacity(uncond_chunks.len() * seq * h);
        for part in &parts[n_cond..] {
            uncond_out.extend_from_slice(part);
        }
        Ok((cond_out, uncond_out))
    }
}

/// SDXL dual encoder: CLIP-L (text_encoder) + CLIP-G (text_encoder_2).
/// Returns concatenated hidden states + CLIP-G pooled embedding.
pub struct SDXLDualTextEncoder {
    pub clip_l: CLIPTextModel,
    pub clip_g: CLIPTextModel,
}

impl SDXLDualTextEncoder {
    pub fn from_configs(clip_l: CLIPTextConfig, clip_g: CLIPTextConfig) -> Self {
        Self {
            clip_l: CLIPTextModel::from_config(clip_l),
            clip_g: CLIPTextModel::from_config(clip_g),
        }
    }

    /// Quantize both CLIP-L and CLIP-G linear layers to Hadamard + $E_8$.
    pub fn quantize_to_e8(&mut self, bits: klearu_accel::e8::E8Bits) {
        self.clip_l.quantize_to_e8(bits);
        self.clip_g.quantize_to_e8(bits);
    }

    /// Quantize both CLIP-L and CLIP-G linear layers to optional Compact WY + Hadamard + Leech $\Lambda_{24}$.
    pub fn quantize_to_leech(&mut self, bits: klearu_accel::leech::LeechBits, wy_rank: usize) {
        self.clip_l.quantize_to_leech(bits, wy_rank);
        self.clip_g.quantize_to_leech(bits, wy_rank);
    }

    /// Quantize both CLIP encoders if `KLEARU_TEXT_ENCODER_LEECH=1.5|2.5` (with optional
    /// `KLEARU_TEXT_ENCODER_WY=<k>`) or `KLEARU_TEXT_ENCODER_E8=3|2` is set.
    pub fn maybe_quantize_from_env(&mut self) -> Option<TextEncoderQuant> {
        if let Some(bits) = text_encoder_leech_bits_from_env() {
            let wy_rank = text_encoder_wy_rank_from_env();
            self.quantize_to_leech(bits, wy_rank);
            return Some(TextEncoderQuant::Leech { bits, wy_rank });
        }
        let bits = text_encoder_e8_bits_from_env()?;
        self.quantize_to_e8(bits);
        Some(TextEncoderQuant::E8(bits))
    }

    /// Returns (concat_hidden [seq × 2048], pooled_g [1280]).
    ///
    /// SDXL convention: cross-attention conditioning uses the *penultimate*
    /// hidden state (pre-final-norm) of both CLIP-L and CLIP-G. The pooled
    /// embedding for time-text conditioning uses the *final* hidden of
    /// CLIP-G at the EOS position, projected through `text_projection`.
    pub fn forward(&self, ids_l: &[u32], ids_g: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        // Penultimate-layer hidden states for cross-attention.
        let penult_l = self.clip_l.config.num_hidden_layers.saturating_sub(2);
        let penult_g = self.clip_g.config.num_hidden_layers.saturating_sub(2);
        let h_l = self.clip_l.forward_layers(ids_l, Some(penult_l))?;
        let (h_g, pooled_g) = self.clip_g.forward_layers_with_pooled(ids_g, penult_g)?;

        let dl = self.clip_l.config.hidden_size;
        let dg = self.clip_g.config.hidden_size;
        let nl = h_l.len() / dl;
        let ng = h_g.len() / dg;
        if nl != ng {
            return Err(DiffusionError::ShapeMismatch {
                expected: format!("CLIP-L tokens == CLIP-G tokens"),
                got: format!("L={nl}, G={ng}"),
            });
        }
        let total = dl + dg;
        let mut out = vec![0.0f32; nl * total];
        for i in 0..nl {
            out[i * total..i * total + dl].copy_from_slice(&h_l[i * dl..(i + 1) * dl]);
            out[i * total + dl..i * total + total].copy_from_slice(&h_g[i * dg..(i + 1) * dg]);
        }
        Ok((out, pooled_g))
    }

    /// Chunked dual forward for long prompts.
    ///
    /// Both encoders share the same BPE tokenizer (vocab 49408), so the
    /// caller passes one chunk list per encoder — typically `chunks_l`
    /// padded with EOS=49407, `chunks_g` padded with id=0 per SDXL
    /// convention. The two lists MUST have the same length; the caller
    /// is responsible for matching them (chunk both prompts through the
    /// same tokenizer with identical chunk boundaries).
    ///
    /// Returns:
    ///   - concat_hidden: `[chunks * 77, 2048]` (CLIP-L 768 + CLIP-G 1280)
    ///   - pooled_g: `[1280]` from the **first chunk only** (Comfy convention —
    ///     the most semantically important content is at the front).
    pub fn forward_chunked(
        &self,
        chunks_l: &[Vec<u32>],
        chunks_g: &[Vec<u32>],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if chunks_l.len() != chunks_g.len() {
            return Err(DiffusionError::ShapeMismatch {
                expected: "chunks_l.len() == chunks_g.len()".into(),
                got: format!("L={}, G={}", chunks_l.len(), chunks_g.len()),
            });
        }
        if chunks_l.is_empty() {
            return Err(DiffusionError::ShapeMismatch {
                expected: "≥1 chunk".into(),
                got: "0".into(),
            });
        }
        let penult_l = self.clip_l.config.num_hidden_layers.saturating_sub(2);
        let penult_g = self.clip_g.config.num_hidden_layers.saturating_sub(2);

        let dl = self.clip_l.config.hidden_size;
        let dg = self.clip_g.config.hidden_size;
        let seq_g = self.clip_g.config.max_position_embeddings;
        for chunk in chunks_g {
            if chunk.len() != seq_g {
                return Err(DiffusionError::ShapeMismatch {
                    expected: format!("{seq_g} tokens per CLIP-G chunk"),
                    got: format!("{}", chunk.len()),
                });
            }
        }

        let h_l = self.clip_l.forward_chunked(chunks_l, Some(penult_l))?;
        let refs_g: Vec<&[u32]> = chunks_g.iter().map(|c| c.as_slice()).collect();
        let (parts_g, mut pooled_vec) = self
            .clip_g
            .forward_layers_with_selected_pooled_batch(&refs_g, penult_g, &[0])?;
        let pooled_g = pooled_vec.pop().unwrap();
        let mut h_g = Vec::with_capacity(chunks_g.len() * seq_g * dg);
        for part in parts_g {
            h_g.extend_from_slice(&part);
        }

        let out = concat_dual_hidden(&h_l, dl, &h_g, dg)?;
        Ok((out, pooled_g))
    }

    /// Batched dual chunked forward for a CFG `(cond, uncond)` prompt pair.
    /// Packs `[cond_chunks..., uncond_chunks...]` through CLIP-L and CLIP-G in
    /// one batched weight sweep each (halving ~3.3 GB of CLIP weight reads per
    /// generation) while producing results identical to two separate
    /// `forward_chunked` calls.
    #[allow(clippy::type_complexity)]
    pub fn forward_chunked_pair(
        &self,
        cond_chunks_l: &[Vec<u32>],
        cond_chunks_g: &[Vec<u32>],
        uncond_chunks_l: &[Vec<u32>],
        uncond_chunks_g: &[Vec<u32>],
    ) -> Result<((Vec<f32>, Vec<f32>), (Vec<f32>, Vec<f32>))> {
        if cond_chunks_l.len() != cond_chunks_g.len()
            || uncond_chunks_l.len() != uncond_chunks_g.len()
        {
            return Err(DiffusionError::ShapeMismatch {
                expected: "matching CLIP-L and CLIP-G chunk counts".into(),
                got: format!(
                    "cond L/G={}/{}, uncond L/G={}/{}",
                    cond_chunks_l.len(),
                    cond_chunks_g.len(),
                    uncond_chunks_l.len(),
                    uncond_chunks_g.len()
                ),
            });
        }
        if cond_chunks_l.is_empty() || uncond_chunks_l.is_empty() {
            return Err(DiffusionError::ShapeMismatch {
                expected: "≥1 chunk for cond and uncond".into(),
                got: format!(
                    "cond={}, uncond={}",
                    cond_chunks_l.len(),
                    uncond_chunks_l.len()
                ),
            });
        }

        let penult_l = self.clip_l.config.num_hidden_layers.saturating_sub(2);
        let penult_g = self.clip_g.config.num_hidden_layers.saturating_sub(2);
        let dl = self.clip_l.config.hidden_size;
        let dg = self.clip_g.config.hidden_size;
        let seq_g = self.clip_g.config.max_position_embeddings;

        for chunk in cond_chunks_g.iter().chain(uncond_chunks_g.iter()) {
            if chunk.len() != seq_g {
                return Err(DiffusionError::ShapeMismatch {
                    expected: format!("{seq_g} tokens per CLIP-G chunk"),
                    got: format!("{}", chunk.len()),
                });
            }
        }

        let (cond_l, uncond_l) =
            self.clip_l
                .forward_chunked_pair(cond_chunks_l, uncond_chunks_l, Some(penult_l))?;

        let n_cond = cond_chunks_g.len();
        let mut refs_g: Vec<&[u32]> = Vec::with_capacity(n_cond + uncond_chunks_g.len());
        refs_g.extend(cond_chunks_g.iter().map(|c| c.as_slice()));
        refs_g.extend(uncond_chunks_g.iter().map(|c| c.as_slice()));

        let (parts_g, mut pooled_pair) = self
            .clip_g
            .forward_layers_with_selected_pooled_batch(&refs_g, penult_g, &[0, n_cond])?;
        let uncond_pooled = pooled_pair.pop().unwrap();
        let cond_pooled = pooled_pair.pop().unwrap();

        let mut cond_g = Vec::with_capacity(n_cond * seq_g * dg);
        for part in &parts_g[..n_cond] {
            cond_g.extend_from_slice(part);
        }
        let mut uncond_g = Vec::with_capacity(uncond_chunks_g.len() * seq_g * dg);
        for part in &parts_g[n_cond..] {
            uncond_g.extend_from_slice(part);
        }

        let cond_emb = concat_dual_hidden(&cond_l, dl, &cond_g, dg)?;
        let uncond_emb = concat_dual_hidden(&uncond_l, dl, &uncond_g, dg)?;
        Ok(((cond_emb, cond_pooled), (uncond_emb, uncond_pooled)))
    }
}

fn concat_dual_hidden(h_l: &[f32], dl: usize, h_g: &[f32], dg: usize) -> Result<Vec<f32>> {
    let n = h_l.len() / dl;
    let ng = h_g.len() / dg;
    if n != ng {
        return Err(DiffusionError::ShapeMismatch {
            expected: "CLIP-L and CLIP-G sequence lengths".into(),
            got: format!("L={n}, G={ng}"),
        });
    }
    let total = dl + dg;
    let mut out = vec![0.0f32; n * total];
    for i in 0..n {
        out[i * total..i * total + dl].copy_from_slice(&h_l[i * dl..(i + 1) * dl]);
        out[i * total + dl..i * total + total].copy_from_slice(&h_g[i * dg..(i + 1) * dg]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> CLIPTextConfig {
        CLIPTextConfig {
            vocab_size: 100,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            max_position_embeddings: 16,
            layer_norm_eps: 1e-5,
            hidden_act: "quick_gelu".into(),
        }
    }

    #[test]
    fn clip_forward_correct_shape() {
        let model = CLIPTextModel::from_config(tiny_config());
        let ids = vec![1u32, 2, 3, 4];
        let out = model.forward(&ids).unwrap();
        assert_eq!(out.len(), 4 * 16);
    }

    #[test]
    fn clip_dual_concat() {
        let mut cfg_l = tiny_config(); cfg_l.hidden_size = 8;
        let mut cfg_g = tiny_config(); cfg_g.hidden_size = 16;
        let dual = SDXLDualTextEncoder::from_configs(cfg_l, cfg_g);
        let ids = vec![1u32, 2, 3, 4];
        let (concat, _) = dual.forward(&ids, &ids).unwrap();
        // 4 tokens × (8+16) = 96
        assert_eq!(concat.len(), 4 * 24);
    }

    #[test]
    fn clip_dual_forward_chunked_pair_matches_separate_calls() {
        fn init_clip(m: &mut CLIPTextModel, seed: usize) {
            let fill = |v: &mut [f32], s: usize, scale: f32| {
                for (i, x) in v.iter_mut().enumerate() {
                    *x = (((i * 29 + s * 13) % 31) as f32 / 31.0 - 0.5) * scale;
                }
            };
            let fill_lin = |l: &mut Linear, s: usize| {
                fill(&mut l.weight, s, 0.2);
                if let Some(b) = &mut l.bias {
                    fill(b, s + 1, 0.05);
                }
            };
            fill(&mut m.token_embedding, seed + 1, 0.5);
            fill(&mut m.position_embedding, seed + 2, 0.2);
            for (li, layer) in m.layers.iter_mut().enumerate() {
                let s = seed + 10 + li * 20;
                fill_lin(&mut layer.self_attn.to_q, s);
                fill_lin(&mut layer.self_attn.to_k, s + 2);
                fill_lin(&mut layer.self_attn.to_v, s + 4);
                fill_lin(&mut layer.self_attn.to_out, s + 6);
                fill_lin(&mut layer.mlp.fc1, s + 8);
                fill_lin(&mut layer.mlp.fc2, s + 10);
            }
            let mut proj = Linear::new(m.config.hidden_size, m.config.hidden_size, false);
            fill_lin(&mut proj, seed + 99);
            m.text_projection = Some(proj);
        }

        let mut cfg_l = tiny_config();
        cfg_l.hidden_size = 8;
        cfg_l.intermediate_size = 16;
        cfg_l.num_hidden_layers = 3;
        let mut cfg_g = tiny_config();
        cfg_g.hidden_size = 16;
        cfg_g.intermediate_size = 32;
        cfg_g.num_hidden_layers = 3;
        cfg_g.hidden_act = "gelu".into();

        let mut dual = SDXLDualTextEncoder::from_configs(cfg_l, cfg_g);
        init_clip(&mut dual.clip_l, 1);
        init_clip(&mut dual.clip_g, 50);

        // Two chunks each (exercises multi-chunk + pooled-index selection).
        let cond_l = vec![
            vec![1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61],
            vec![2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62],
        ];
        let cond_g = vec![
            vec![1, 5, 9, 13, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            vec![2, 6, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ];
        let uncond_l = vec![
            vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63],
            vec![4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64],
        ];
        let uncond_g = vec![
            vec![3, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ];

        let (ref_cond_emb, ref_cond_pool) = dual.forward_chunked(&cond_l, &cond_g).unwrap();
        let (ref_uncond_emb, ref_uncond_pool) = dual.forward_chunked(&uncond_l, &uncond_g).unwrap();

        let ((bat_cond_emb, bat_cond_pool), (bat_uncond_emb, bat_uncond_pool)) = dual
            .forward_chunked_pair(&cond_l, &cond_g, &uncond_l, &uncond_g)
            .unwrap();

        for (label, got, want) in [
            ("cond_emb", &bat_cond_emb, &ref_cond_emb),
            ("cond_pool", &bat_cond_pool, &ref_cond_pool),
            ("uncond_emb", &bat_uncond_emb, &ref_uncond_emb),
            ("uncond_pool", &bat_uncond_pool, &ref_uncond_pool),
        ] {
            assert_eq!(got.len(), want.len(), "{label} length mismatch");
            let max_diff = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "{label} batched vs separate mismatch: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn clip_text_model_leech_wy_quantization_preserves_outputs() {
        let cfg = CLIPTextConfig {
            vocab_size: 64,
            hidden_size: 96,
            intermediate_size: 192,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            max_position_embeddings: 16,
            layer_norm_eps: 1e-5,
            hidden_act: "quick_gelu".into(),
        };
        let mut model = CLIPTextModel::from_config(cfg);
        let mut s = 0x1122_3344_5566_7788u64;
        let mut fill = |v: &mut [f32], scale: f32| {
            for x in v.iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *x = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale;
            }
        };
        fill(&mut model.token_embedding, 0.8);
        fill(&mut model.position_embedding, 0.2);
        let w_scale = 1.0 / (96.0f32).sqrt();
        for layer in &mut model.layers {
            for lin in [
                &mut layer.self_attn.to_q,
                &mut layer.self_attn.to_k,
                &mut layer.self_attn.to_v,
                &mut layer.self_attn.to_out,
                &mut layer.mlp.fc1,
                &mut layer.mlp.fc2,
            ] {
                fill(&mut lin.weight, w_scale);
                if let Some(ref mut b) = lin.bias {
                    fill(b, 0.05);
                }
            }
        }
        let ids = [1u32, 7, 13, 21, 33, 42];
        let out_ref = model.forward(&ids).unwrap();
        model.quantize_to_leech(klearu_accel::leech::LeechBits::Bit2_5, 4);
        assert!(model.layers[0].self_attn.to_q.is_leech());
        let out_leech = model.forward(&ids).unwrap();

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in out_ref.iter().zip(out_leech.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        assert!(cos > 0.985, "CLIP Leech2.5+WY cosine too low: {cos:.5}");
    }
}
