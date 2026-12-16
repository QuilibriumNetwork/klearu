//! Image transformer: decoder-only autoregressive model over a mixed
//! sequence of text BPE tokens (prefix) followed by image VQ tokens.
//!
//! Phase 1 design: dense baseline, no sparsity yet. The point is to have
//! a known-good architecture we can swap pieces into as we sparsify in
//! Phase 2+. Token mixing across modalities is via a unified embedding
//! lookup: text tokens occupy ids `[0, vocab_text)`, image tokens occupy
//! ids `[vocab_text, vocab_text + vocab_image)`. The output head only
//! produces logits over the image-token range — we never predict text.
//!
//! Position encoding (Phase 1 simplification): single learned absolute
//! position embedding table covering the entire sequence. RoPE / 2D
//! grid embeddings are Phase 2+ refinements.
//!
//! Sequence layout per training sample:
//!   [BOS] text_tokens... [SEP_IMAGE] img_tokens... [EOS]
//! Cross-entropy is computed on the image-token positions only.

use crate::error::{ImageGenError, Result};

/// Hyperparameters for the image transformer.
#[derive(Debug, Clone)]
pub struct ImageTransformerConfig {
    /// Text BPE vocabulary size (e.g., 32000 for SmolLM tokenizer).
    pub vocab_text: usize,
    /// Image VQ vocabulary size (e.g., 8192 for MUSE / RQ-VAE tokenizers).
    pub vocab_image: usize,
    /// Hidden dim (model width). 512 for the 50M-param baseline.
    pub hidden_size: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Number of attention heads (head_dim = hidden_size / num_heads).
    pub num_heads: usize,
    /// SwiGLU MLP intermediate size. Typically 4 * hidden_size, but a
    /// 2.67× multiplier (matching LLaMA family) is a tighter param fit
    /// when params are tight.
    pub mlp_intermediate: usize,
    /// Max text-token prefix length.
    pub max_text_len: usize,
    /// Image token grid: width and height.
    pub image_grid_h: usize,
    pub image_grid_w: usize,
    /// Special token ids in the unified vocab.
    pub bos_token: u32,
    pub sep_image_token: u32,
    pub eos_token: u32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base frequency (used when `use_rope_2d` is true).
    pub rope_theta: f32,
    /// Anchor SEP/image raster positions independently of caption length.
    /// False preserves legacy checkpoint behavior.
    pub stable_image_positions: bool,
    /// Use 2D rotary position embeddings (M-RoPE style: `(t, t)` for text/BOS/SEP
    /// and `(base + row, base + col)` for image grid tokens) instead of additive
    /// 1D learned `pos_embed`. False preserves legacy checkpoint behavior.
    pub use_rope_2d: bool,
}

impl ImageTransformerConfig {
    /// First training experiment on a single M1 Max. Keep the image format
    /// identical to the baseline so the encoded corpus can be reused.
    pub fn pilot() -> Self {
        Self { hidden_size: 256, num_layers: 6, num_heads: 4,
            mlp_intermediate: 704, ..Self::baseline_50m() }
    }
    /// Default 50M-param baseline (12 layers × 512 hidden × 8 heads).
    /// Image tokens at [16, 16] = 256 per image. Text prefix max 64 tokens.
    pub fn baseline_50m() -> Self {
        let vocab_text = 32_000;
        let vocab_image = 8192;
        // Reserve three slots after text vocab for BOS / SEP_IMAGE / EOS.
        let bos = vocab_text as u32;
        let sep = vocab_text as u32 + 1;
        let eos = vocab_text as u32 + 2;
        Self {
            vocab_text,
            vocab_image,
            hidden_size: 512,
            num_layers: 12,
            num_heads: 8,
            mlp_intermediate: 1408, // 2.67× LLaMA convention
            max_text_len: 64,
            image_grid_h: 16,
            image_grid_w: 16,
            bos_token: bos,
            sep_image_token: sep,
            eos_token: eos,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            stable_image_positions: false,
            use_rope_2d: false,
        }
    }

    /// Total unified-vocab size. Includes 3 special tokens (BOS, SEP, EOS)
    /// inserted after the text-vocab range, then the image-token range.
    pub fn unified_vocab_size(&self) -> usize {
        self.vocab_text + 3 + self.vocab_image
    }

    /// Start of the image-token range in the unified vocab. Image VQ
    /// codeword `c` maps to unified id `image_id_offset() + c`.
    pub fn image_id_offset(&self) -> u32 {
        (self.vocab_text + 3) as u32
    }

    /// Max sequence length the model sees: text prefix + image tokens +
    /// the three special tokens.
    pub fn max_seq_len(&self) -> usize {
        self.max_text_len + self.image_grid_h * self.image_grid_w + 3
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Shared position lookup for dense training, inference and cached chunks.
    /// SEP uses max_text_len+1; subsequent image tokens use consecutive slots.
    pub fn position_indices(&self, ids: &[u32], start: usize, mut image_next: Option<usize>)
        -> Result<(Vec<usize>, Option<usize>)> {
        let mut positions = Vec::with_capacity(ids.len());
        for (i, &id) in ids.iter().enumerate() {
            let position = if self.stable_image_positions {
                if id == self.sep_image_token {
                    if image_next.is_some() {
                        return Err(ImageGenError::Config("Repeated image separator".into()));
                    }
                    image_next = Some(self.max_text_len + 1);
                }
                if let Some(next) = image_next {
                    image_next = Some(next + 1);
                    next
                } else { start + i }
            } else { start + i };
            if position >= self.max_seq_len() {
                return Err(ImageGenError::Config("Position exceeds embedding table".into()));
            }
            positions.push(position);
        }
        Ok((positions, image_next))
    }

    /// Compute 2D RoPE coordinates `(y, x)` for each token in `ids`.
    ///
    /// Text tokens (and BOS/SEP) receive diagonal 1D coordinates `(pos, pos)` so
    /// text-to-text attention uses standard 1D RoPE. Image tokens after SEP receive
    /// 2D grid coordinates `(base + row, base + col)` so image-to-image attention
    /// depends purely on 2D relative displacement `(Δrow, Δcol)`.
    pub fn rope_2d_coords(
        &self,
        ids: &[u32],
        start: usize,
        mut state: RopeState,
    ) -> Result<(Vec<(usize, usize)>, RopeState)> {
        let mut coords = Vec::with_capacity(ids.len());
        let n_img = self.image_grid_h * self.image_grid_w;
        for (i, &id) in ids.iter().enumerate() {
            if id == self.sep_image_token {
                if state.img_base.is_some() {
                    return Err(ImageGenError::Config("Repeated image separator".into()));
                }
                let sep_pos = if self.stable_image_positions {
                    self.max_text_len + 1
                } else {
                    start + i
                };
                coords.push((sep_pos, sep_pos));
                state.img_base = Some(sep_pos + 1);
                state.img_count = 0;
            } else if let Some(base) = state.img_base {
                if id == self.eos_token {
                    coords.push((base + self.image_grid_h, base + self.image_grid_w));
                } else {
                    if state.img_count >= n_img {
                        return Err(ImageGenError::Config(
                            "Image tokens exceed configured grid".into(),
                        ));
                    }
                    let r = state.img_count / self.image_grid_w;
                    let c = state.img_count % self.image_grid_w;
                    coords.push((base + r, base + c));
                    state.img_count += 1;
                }
            } else {
                let pos = start + i;
                if pos >= self.max_seq_len() {
                    return Err(ImageGenError::Config(
                        "Position exceeds sequence budget".into(),
                    ));
                }
                coords.push((pos, pos));
            }
        }
        Ok((coords, state))
    }

    /// Precompute interleaved-pair 2D RoPE `(cos, sin)` tables of shape `[n, head_dim]`.
    /// First `head_dim/2` dims encode `y` (row); second `head_dim/2` dims encode `x` (col).
    pub fn rope_2d_cos_sin(&self, coords: &[(usize, usize)]) -> Result<(Vec<f32>, Vec<f32>)> {
        let dh = self.head_dim();
        if !dh.is_multiple_of(4) || dh == 0 {
            return Err(ImageGenError::Config(format!(
                "2D RoPE requires non-zero head_dim divisible by 4, got {dh}"
            )));
        }
        let half = dh / 2;
        let quarter = dh / 4;
        let inv_freq: Vec<f32> = (0..quarter)
            .map(|j| self.rope_theta.powf(-(2.0 * j as f32) / (half as f32)))
            .collect();
        let n = coords.len();
        let mut cos = vec![0.0_f32; n * dh];
        let mut sin = vec![0.0_f32; n * dh];
        for (t, &(y, x)) in coords.iter().enumerate() {
            let base = t * dh;
            let yf = y as f32;
            let xf = x as f32;
            for j in 0..quarter {
                let (sy, cy) = (yf * inv_freq[j]).sin_cos();
                cos[base + 2 * j] = cy;
                cos[base + 2 * j + 1] = cy;
                sin[base + 2 * j] = sy;
                sin[base + 2 * j + 1] = sy;

                let (sx, cx) = (xf * inv_freq[j]).sin_cos();
                cos[base + half + 2 * j] = cx;
                cos[base + half + 2 * j + 1] = cx;
                sin[base + half + 2 * j] = sx;
                sin[base + half + 2 * j + 1] = sx;
            }
        }
        Ok((cos, sin))
    }
}

/// Incremental 2D RoPE tracking state across cached decode chunks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RopeState {
    pub img_base: Option<usize>,
    pub img_count: usize,
}

/// Apply interleaved-pair RoPE in place on `x` shaped `[n, num_heads * head_dim]`.
pub fn apply_rope_pairs_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let d = num_heads * head_dim;
    let pairs = head_dim / 2;
    debug_assert_eq!(x.len(), n * d);
    debug_assert_eq!(cos.len(), n * head_dim);
    debug_assert_eq!(sin.len(), n * head_dim);
    for t in 0..n {
        let c_row = &cos[t * head_dim..(t + 1) * head_dim];
        let s_row = &sin[t * head_dim..(t + 1) * head_dim];
        for hi in 0..num_heads {
            let h = &mut x[t * d + hi * head_dim..t * d + (hi + 1) * head_dim];
            for k in 0..pairs {
                let a = h[2 * k];
                let b = h[2 * k + 1];
                let c = c_row[2 * k];
                let s = s_row[2 * k];
                h[2 * k] = a * c - b * s;
                h[2 * k + 1] = a * s + b * c;
            }
        }
    }
}

/// Exact transpose of [`apply_rope_pairs_inplace`] (rotates by `-θ`) for backprop.
pub fn apply_rope_pairs_backward_inplace(
    grad: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let d = num_heads * head_dim;
    let pairs = head_dim / 2;
    debug_assert_eq!(grad.len(), n * d);
    debug_assert_eq!(cos.len(), n * head_dim);
    debug_assert_eq!(sin.len(), n * head_dim);
    for t in 0..n {
        let c_row = &cos[t * head_dim..(t + 1) * head_dim];
        let s_row = &sin[t * head_dim..(t + 1) * head_dim];
        for hi in 0..num_heads {
            let g = &mut grad[t * d + hi * head_dim..t * d + (hi + 1) * head_dim];
            for k in 0..pairs {
                let ga = g[2 * k];
                let gb = g[2 * k + 1];
                let c = c_row[2 * k];
                let s = s_row[2 * k];
                g[2 * k] = ga * c + gb * s;
                g[2 * k + 1] = -ga * s + gb * c;
            }
        }
    }
}

/// Linear without bias — standard for modern decoder transformers.
pub struct LinearNoBias {
    pub weight: Vec<f32>, // [out, in]
    pub in_features: usize,
    pub out_features: usize,
}

impl LinearNoBias {
    pub fn new(in_f: usize, out_f: usize) -> Self {
        Self {
            weight: vec![0.0; in_f * out_f],
            in_features: in_f,
            out_features: out_f,
        }
    }
}

/// RMSNorm: y = x / sqrt(mean(x²) + eps) · γ
pub struct RmsNorm {
    pub gamma: Vec<f32>, // [dim]
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self { gamma: vec![1.0; dim], eps }
    }
}

/// One transformer block: pre-norm self-attention + SwiGLU MLP, with
/// residual connections.
pub struct ImageBlock {
    pub norm_attn: RmsNorm,
    pub q_proj: LinearNoBias,
    pub k_proj: LinearNoBias,
    pub v_proj: LinearNoBias,
    pub o_proj: LinearNoBias,
    pub norm_mlp: RmsNorm,
    /// SwiGLU has two parallel input projections (gate + up) and one
    /// output projection (down).
    pub mlp_gate: LinearNoBias,
    pub mlp_up: LinearNoBias,
    pub mlp_down: LinearNoBias,
}

impl ImageBlock {
    pub fn new(cfg: &ImageTransformerConfig) -> Self {
        let d = cfg.hidden_size;
        let m = cfg.mlp_intermediate;
        Self {
            norm_attn: RmsNorm::new(d, cfg.rms_norm_eps),
            q_proj: LinearNoBias::new(d, d),
            k_proj: LinearNoBias::new(d, d),
            v_proj: LinearNoBias::new(d, d),
            o_proj: LinearNoBias::new(d, d),
            norm_mlp: RmsNorm::new(d, cfg.rms_norm_eps),
            mlp_gate: LinearNoBias::new(d, m),
            mlp_up: LinearNoBias::new(d, m),
            mlp_down: LinearNoBias::new(m, d),
        }
    }
}

/// The full image transformer model.
pub struct ImageTransformer {
    pub conditioning: crate::conditioning::Conditioning,
    pub config: ImageTransformerConfig,
    /// Unified token embedding table. Rows 0..vocab_text = text BPE,
    /// vocab_text..vocab_text+3 = BOS/SEP/EOS, then vocab_image rows for
    /// VQ codewords.
    pub embed: Vec<f32>, // [unified_vocab_size, hidden_size]
    /// Learned absolute position embeddings for the full sequence.
    /// Shape: [max_seq_len, hidden_size]. Added to token embeddings at
    /// every position before the first transformer block.
    pub pos_embed: Vec<f32>,
    pub blocks: Vec<ImageBlock>,
    pub final_norm: RmsNorm,
    /// Output projection. Produces logits over the image vocab only
    /// (vocab_image entries) — we never predict text. Untied weights.
    pub lm_head: LinearNoBias,
}

impl ImageTransformer {
    /// Deterministic small-weight initialization for training and benchmarks.
    pub fn init_random(&mut self, seed: u64) {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut fill = |v: &mut [f32]| {
            for x in v { *x = rng.gen_range(-0.02..0.02); }
        };
        fill(&mut self.embed);
        fill(&mut self.pos_embed);
        for b in &mut self.blocks {
            for w in [&mut b.q_proj, &mut b.k_proj, &mut b.v_proj, &mut b.o_proj,
                &mut b.mlp_gate, &mut b.mlp_up, &mut b.mlp_down] { fill(&mut w.weight); }
        }
        fill(&mut self.lm_head.weight);
    }

    pub fn decode_session(&self) -> DecodeSession<'_> {
        DecodeSession {
            model: self,
            len: 0,
            image_next: None,
            rope_state: RopeState::default(),
            layers: (0..self.blocks.len()).map(|_| {
                (vec![Vec::new(); self.config.num_heads], vec![Vec::new(); self.config.num_heads])
            }).collect(),
        }
    }
    pub fn from_config(config: ImageTransformerConfig) -> Self {
        let unified = config.unified_vocab_size();
        let d = config.hidden_size;
        let blocks: Vec<_> = (0..config.num_layers)
            .map(|_| ImageBlock::new(&config))
            .collect();
        let max_seq = config.max_seq_len();
        let lm_head = LinearNoBias::new(d, config.vocab_image);
        Self {
            conditioning: Default::default(),
            embed: vec![0.0; unified * d],
            pos_embed: vec![0.0; max_seq * d],
            blocks,
            final_norm: RmsNorm::new(d, config.rms_norm_eps),
            lm_head,
            config,
        }
    }

    /// Param count, useful for budgeting.
    pub fn param_count(&self) -> usize {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let m = cfg.mlp_intermediate;
        let block_params = 4 * d * d        // q, k, v, o
            + 3 * d * m                     // gate, up, down
            + 2 * d;                        // two RMSNorms
        let embed = cfg.unified_vocab_size() * d;
        let pos_embed = cfg.max_seq_len() * d;
        let lm_head = d * cfg.vocab_image;
        let final_norm = d;
        embed + pos_embed + block_params * cfg.num_layers + final_norm + lm_head
    }

    /// Map a VQ codeword (0..vocab_image) into the unified vocab.
    pub fn image_token_to_id(&self, codeword: u32) -> u32 {
        self.config.image_id_offset() + codeword
    }

    /// Decode a unified id back to a VQ codeword (or None if it isn't an
    /// image token).
    pub fn id_to_image_token(&self, id: u32) -> Option<u32> {
        let off = self.config.image_id_offset();
        if id >= off && id < off + self.config.vocab_image as u32 {
            Some(id - off)
        } else { None }
    }
}

/// Cache tied to an immutable model borrow: weights cannot change mid-decode.
/// Head-major K/V buffers append only the new chunk. Supports batched prefill
/// followed by single-token decode, or arbitrary consecutive chunks.
pub struct DecodeSession<'a> {
    model: &'a ImageTransformer,
    len: usize,
    image_next: Option<usize>,
    rope_state: RopeState,
    layers: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
}

impl DecodeSession<'_> {
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Return only the final position's image-vocabulary logits.
    pub fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let cfg = &self.model.config;
        let n = ids.len();
        let end = self.len.checked_add(n).ok_or_else(|| ImageGenError::Config("sequence overflow".into()))?;
        if n == 0 || end > cfg.max_seq_len() || ids.iter().any(|&id| id as usize >= cfg.unified_vocab_size()) {
            return Err(ImageGenError::Config("invalid decode chunk: empty, out-of-range ID, or context exceeded".into()));
        }
        let (positions, image_next) = cfg.position_indices(ids, self.len, self.image_next)?;
        let (rope_cs, next_rope_state) = if cfg.use_rope_2d {
            let (coords, st) = cfg.rope_2d_coords(ids, self.len, self.rope_state)?;
            (Some(cfg.rope_2d_cos_sin(&coords)?), st)
        } else {
            (None, self.rope_state)
        };
        let d = cfg.hidden_size;
        let dh = cfg.head_dim();
        let mut x = vec![0.0; n * d];
        if cfg.use_rope_2d {
            for (t, &id) in ids.iter().enumerate() {
                let off = id as usize * d;
                x[t * d..(t + 1) * d].copy_from_slice(&self.model.embed[off..off + d]);
            }
        } else {
            for (t, &id) in ids.iter().enumerate() {
                for c in 0..d {
                    x[t*d+c] = self.model.embed[id as usize*d+c] + self.model.pos_embed[positions[t]*d+c];
                }
            }
        }
        for (blk, (keys, values)) in self.model.blocks.iter().zip(&mut self.layers) {
            let mut xn = x.clone();
            rms_norm_apply(&mut xn, &blk.norm_attn, n);
            let mut q = vec![0.0; n*d];
            let mut k = vec![0.0; n*d];
            let mut v = vec![0.0; n*d];
            linear_no_bias_forward(&blk.q_proj, &xn, n, &mut q);
            linear_no_bias_forward(&blk.k_proj, &xn, n, &mut k);
            linear_no_bias_forward(&blk.v_proj, &xn, n, &mut v);
            if let Some((ref cos, ref sin)) = rope_cs {
                apply_rope_pairs_inplace(&mut q, cos, sin, n, cfg.num_heads, dh);
                apply_rope_pairs_inplace(&mut k, cos, sin, n, cfg.num_heads, dh);
            }
            let mut out = vec![0.0; n*d];
            let mut qh = vec![0.0; n*dh];
            let mut scores = vec![0.0; n*end];
            let mut oh = vec![0.0; n*dh];
            for hi in 0..cfg.num_heads {
                for t in 0..n {
                    let off = t*d+hi*dh;
                    qh[t*dh..(t+1)*dh].copy_from_slice(&q[off..off+dh]);
                    keys[hi].extend_from_slice(&k[off..off+dh]);
                    values[hi].extend_from_slice(&v[off..off+dh]);
                }
                sgemm_a_btrans(n, end, dh, &qh, &keys[hi], &mut scores);
                for t in 0..n {
                    let row = &mut scores[t*end..(t+1)*end];
                    let allowed = self.len+t+1;
                    for s in &mut row[..allowed] { *s /= (dh as f32).sqrt(); }
                    let max = row[..allowed].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for s in &mut row[..allowed] { *s = (*s-max).exp(); sum += *s; }
                    for s in &mut row[..allowed] { *s /= sum; }
                    row[allowed..].fill(0.0);
                }
                sgemm_row_major(n, dh, end, 1.0, &scores, end, &values[hi], dh, 0.0, &mut oh, dh);
                for t in 0..n { out[t*d+hi*dh..t*d+(hi+1)*dh].copy_from_slice(&oh[t*dh..(t+1)*dh]); }
            }
            let mut projected = vec![0.0; n*d];
            linear_no_bias_forward(&blk.o_proj, &out, n, &mut projected);
            for (xi, oi) in x.iter_mut().zip(projected) { *xi += oi; }
            let mlp = swiglu_forward(blk, &x, n);
            for (xi, mi) in x.iter_mut().zip(mlp) { *xi += mi; }
        }
        let last = &mut x[(n-1)*d..];
        rms_norm_apply(last, &self.model.final_norm, 1);
        let mut logits = vec![0.0; cfg.vocab_image];
        linear_no_bias_forward(&self.model.lm_head, last, 1, &mut logits);
        self.len = end;
        self.image_next = image_next;
        self.rope_state = next_rope_state;
        Ok(logits)
    }
}

// ============================================================================
// Forward pass primitives (Phase 1 dense baseline).
// ============================================================================
//
// All matmuls go through `klearu_diffusion::blas::sgemm_a_btrans` which
// auto-picks Accelerate sgemm under the `accelerate` workspace feature
// (default for klearu-diffusion). At our scale (50M params, seq~320)
// total per-step compute is dominated by the four Linears in each block.

use klearu_diffusion::blas::{sgemm_a_btrans, sgemm_row_major};

/// y[t, ·] = x[t, ·] · W^T   for x [n_tokens, in] · W [out, in]^T → y [n_tokens, out]
fn linear_no_bias_forward(
    w: &LinearNoBias, x: &[f32], n_tokens: usize, out: &mut [f32],
) {
    debug_assert_eq!(x.len(), n_tokens * w.in_features);
    debug_assert_eq!(out.len(), n_tokens * w.out_features);
    sgemm_a_btrans(
        n_tokens, w.out_features, w.in_features,
        x, &w.weight, out,
    );
}

/// RMSNorm applied per row (each row is one token's hidden vector) in FP32 on CPU.
/// For GPU-resident Metal inference, see [`crate::gpu::GpuImageTransformer`].
fn rms_norm_apply(x: &mut [f32], norm: &RmsNorm, n_tokens: usize) {
    let d = norm.gamma.len();
    debug_assert_eq!(x.len(), n_tokens * d);
    for t in 0..n_tokens {
        let row = &mut x[t * d..(t + 1) * d];
        let mut s = 0.0_f64;
        for &v in row.iter() { s += (v as f64) * (v as f64); }
        let inv = ((s / d as f64) + norm.eps as f64).sqrt().recip() as f32;
        for (xi, &g) in row.iter_mut().zip(norm.gamma.iter()) {
            *xi = *xi * inv * g;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

/// SwiGLU MLP forward: `down(silu(gate(x)) ⊙ up(x))`.
/// Returns the residual to add back to the input (caller does `x += swiglu(x)`).
fn swiglu_forward(blk: &ImageBlock, x: &[f32], n_tokens: usize) -> Vec<f32> {
    let d = blk.norm_mlp.gamma.len();
    let m = blk.mlp_gate.out_features;

    // Pre-norm.
    let mut xn = x.to_vec();
    rms_norm_apply(&mut xn, &blk.norm_mlp, n_tokens);

    let mut gate = vec![0.0_f32; n_tokens * m];
    let mut up = vec![0.0_f32; n_tokens * m];
    linear_no_bias_forward(&blk.mlp_gate, &xn, n_tokens, &mut gate);
    linear_no_bias_forward(&blk.mlp_up, &xn, n_tokens, &mut up);
    // SwiGLU: silu(gate) * up, elementwise.
    for i in 0..gate.len() {
        gate[i] = silu(gate[i]) * up[i];
    }
    let mut out = vec![0.0_f32; n_tokens * d];
    linear_no_bias_forward(&blk.mlp_down, &gate, n_tokens, &mut out);
    out
}

/// Multi-head self-attention with causal mask. Q, K, V projections,
/// optional 2D RoPE, scaled-dot-product, output projection. Returns the
/// residual to add back to the input.
fn attention_forward(
    blk: &ImageBlock, x: &[f32], n_tokens: usize,
    cfg: &ImageTransformerConfig,
    rope_cs: Option<&(Vec<f32>, Vec<f32>)>,
) -> Vec<f32> {
    let d = cfg.hidden_size;
    let h = cfg.num_heads;
    let dh = cfg.head_dim();
    debug_assert_eq!(d, h * dh);

    let mut xn = x.to_vec();
    rms_norm_apply(&mut xn, &blk.norm_attn, n_tokens);

    let mut q = vec![0.0_f32; n_tokens * d];
    let mut k = vec![0.0_f32; n_tokens * d];
    let mut v = vec![0.0_f32; n_tokens * d];
    linear_no_bias_forward(&blk.q_proj, &xn, n_tokens, &mut q);
    linear_no_bias_forward(&blk.k_proj, &xn, n_tokens, &mut k);
    linear_no_bias_forward(&blk.v_proj, &xn, n_tokens, &mut v);

    if let Some((cos, sin)) = rope_cs {
        apply_rope_pairs_inplace(&mut q, cos, sin, n_tokens, h, dh);
        apply_rope_pairs_inplace(&mut k, cos, sin, n_tokens, h, dh);
    }

    let (_, attn_out) = crate::attention::forward(cfg, &q, &k, &v, n_tokens);

    let mut o = vec![0.0_f32; n_tokens * d];
    linear_no_bias_forward(&blk.o_proj, &attn_out, n_tokens, &mut o);
    o
}

impl ImageTransformer {
    /// Forward pass.
    ///
    /// Input: `token_ids` is the full sequence in unified-vocab ids.
    /// Output: `[n_tokens, vocab_image]` logits row-major. Caller picks
    /// the rows corresponding to image-token-prediction positions and
    /// computes cross-entropy against the next-image-token targets.
    pub fn forward(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let n = token_ids.len();
        let d = self.config.hidden_size;
        let max = self.config.max_seq_len();
        if n == 0 {
            return Err(ImageGenError::ShapeMismatch {
                expected: "non-empty token sequence".into(),
                got: "0 tokens".into(),
            });
        }
        if n > max {
            return Err(ImageGenError::ShapeMismatch {
                expected: format!("≤ max_seq_len = {max}"),
                got: format!("{n}"),
            });
        }
        let unified = self.config.unified_vocab_size();
        let (positions, _) = self.config.position_indices(token_ids, 0, None)?;
        let rope_cs = if self.config.use_rope_2d {
            let (coords, _) = self.config.rope_2d_coords(token_ids, 0, RopeState::default())?;
            Some(self.config.rope_2d_cos_sin(&coords)?)
        } else {
            None
        };

        // 1. Token-embedding lookup (+ additive position embedding when not using 2D RoPE).
        let mut x = vec![0.0_f32; n * d];
        for (i, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= unified {
                return Err(ImageGenError::ShapeMismatch {
                    expected: format!("token id < unified vocab ({unified})"),
                    got: format!("id={tid} at position {i}"),
                });
            }
            let emb_off = (tid as usize) * d;
            let dst = &mut x[i * d..(i + 1) * d];
            if self.config.use_rope_2d {
                dst.copy_from_slice(&self.embed[emb_off..emb_off + d]);
            } else {
                let pos_off = positions[i] * d;
                for k in 0..d {
                    dst[k] = self.embed[emb_off + k] + self.pos_embed[pos_off + k];
                }
            }
        }

        // 2. Transformer blocks (each = pre-norm attention + pre-norm SwiGLU).
        for blk in &self.blocks {
            let attn = attention_forward(blk, &x, n, &self.config, rope_cs.as_ref());
            for (xi, ai) in x.iter_mut().zip(attn.iter()) { *xi += ai; }
            let mlp = swiglu_forward(blk, &x, n);
            for (xi, mi) in x.iter_mut().zip(mlp.iter()) { *xi += mi; }
        }

        // 3. Final RMSNorm.
        rms_norm_apply(&mut x, &self.final_norm, n);

        // 4. LM head: project every position to image-vocab logits.
        let mut logits = vec![0.0_f32; n * self.config.vocab_image];
        linear_no_bias_forward(&self.lm_head, &x, n, &mut logits);
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_50m_param_count_in_target_range() {
        let cfg = ImageTransformerConfig::baseline_50m();
        let model = ImageTransformer::from_config(cfg);
        let p = model.param_count();
        // We're shooting for ~50M; allow 30–80M range as the design space.
        assert!(p >= 30_000_000 && p <= 80_000_000,
            "param count {p} outside target 30–80M");
    }

    #[test]
    fn forward_runs_with_zero_weights() {
        // Tiny model so the test runs quickly.
        let cfg = ImageTransformerConfig {
            vocab_text: 100,
            vocab_image: 64,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            mlp_intermediate: 64,
            max_text_len: 8,
            image_grid_h: 4,
            image_grid_w: 4,
            bos_token: 100,
            sep_image_token: 101,
            eos_token: 102,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            stable_image_positions: false,
            use_rope_2d: false,
        };
        let model = ImageTransformer::from_config(cfg.clone());
        // [BOS, text*3, SEP, img*4] = 9 tokens.
        let seq: Vec<u32> = vec![
            cfg.bos_token,
            5, 6, 7,
            cfg.sep_image_token,
            cfg.image_id_offset(),
            cfg.image_id_offset() + 1,
            cfg.image_id_offset() + 2,
            cfg.image_id_offset() + 3,
        ];
        let logits = model.forward(&seq).expect("forward");
        assert_eq!(logits.len(), seq.len() * cfg.vocab_image);
        // Zero weights → zero hidden → zero logits, but exp(0) is 1; the
        // important property is no NaN/Inf and the right shape.
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn unified_vocab_round_trip() {
        let cfg = ImageTransformerConfig::baseline_50m();
        let model = ImageTransformer::from_config(cfg);
        for cw in [0, 1, 4095, 8191] {
            let id = model.image_token_to_id(cw);
            assert_eq!(model.id_to_image_token(id), Some(cw));
        }
        // BOS/SEP/EOS are NOT image tokens.
        assert_eq!(model.id_to_image_token(model.config.bos_token), None);
        assert_eq!(model.id_to_image_token(model.config.sep_image_token), None);
        assert_eq!(model.id_to_image_token(model.config.eos_token), None);
    }
}
