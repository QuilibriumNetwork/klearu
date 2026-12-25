use klearu_accel::simd::{axpy_simd, dense_dot_dense_simd};
use klearu_accel::tropical::{tropical_attention_candidates, tropical_matmul_nt_f32};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::kv_cache::{KvCache, KV_SUMMARY_BLOCK_SIZE};
use super::linear::Linear;
use super::rope::RotaryEmbedding;

/// Configuration for long-context KV-cache sparsity (attention sinks + local
/// sliding window + Quest-style top-k middle block selection or multiplier-free
/// Tropical $(\max, +)$ candidate routing).
///
/// Off by default (`enabled: false`, 100% lossless). When enabled and
/// `seq_len >= min_seq_len`, each query head attends to:
/// 1. The first `sink_tokens` positions (attention sinks),
/// 2. Either the `top_k_blocks` highest-scoring middle blocks of size `block_size`
///    (Quest min/max upper bound), OR when `tropical_candidates` is `true`, the
///    top `effective_tropical_top_k()` middle-window keys selected via multiplier-free
///    Tropical $(\max, +)$ attention routing,
/// 3. The most recent `window_tokens` positions (local window).
///
/// Because each query head selects independently over its GQA KV head without
/// mutating the KV cache, GQA sharing and future tokens remain intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSparsityConfig {
    pub enabled: bool,
    pub min_seq_len: usize,
    pub sink_tokens: usize,
    pub window_tokens: usize,
    pub block_size: usize,
    pub top_k_blocks: usize,
    /// Use multiplier-free Tropical $(\max, +)$ candidate routing instead of Quest block summaries.
    #[serde(default)]
    pub tropical_candidates: bool,
    /// Exact middle-window token budget for Tropical KV routing (`0` = `top_k_blocks * block_size`).
    #[serde(default)]
    pub tropical_top_k: usize,
}

impl Default for KvSparsityConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_seq_len: 512,
            sink_tokens: 4,
            window_tokens: 128,
            block_size: KV_SUMMARY_BLOCK_SIZE,
            top_k_blocks: 16,
            tropical_candidates: false,
            tropical_top_k: 0,
        }
    }
}

impl KvSparsityConfig {
    /// Preset enabling long-context KV sparsity with sensible defaults.
    pub fn enabled_default() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Preset enabling long-context Tropical $(\max, +)$ KV candidate routing.
    /// Pass `top_k = 0` to inherit `top_k_blocks * block_size`.
    pub fn tropical_default(top_k: usize) -> Self {
        Self {
            enabled: true,
            tropical_candidates: true,
            tropical_top_k: top_k,
            ..Self::default()
        }
    }

    /// Effective middle-window token budget when `tropical_candidates` is enabled.
    #[inline]
    pub fn effective_tropical_top_k(&self) -> usize {
        if self.tropical_top_k > 0 {
            self.tropical_top_k
        } else {
            self.top_k_blocks.saturating_mul(self.block_size)
        }
    }

    /// Parse optional KV sparsity configuration from environment variables:
    /// - `KLEARU_LLM_KV_SPARSE=1|true`
    /// - `KLEARU_LLM_KV_MIN_SEQ=<usize>`
    /// - `KLEARU_LLM_KV_SINKS=<usize>`
    /// - `KLEARU_LLM_KV_WINDOW=<usize>`
    /// - `KLEARU_LLM_KV_BLOCK_SIZE=<usize>`
    /// - `KLEARU_LLM_KV_TOPK_BLOCKS=<usize>`
    /// - `KLEARU_LLM_KV_TROPICAL=1|true`
    /// - `KLEARU_LLM_TROPICAL_TOPK=<usize>` (when `> 0`, automatically enables `enabled` and `tropical_candidates`)
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        let explicit_sparse = std::env::var("KLEARU_LLM_KV_SPARSE").ok();
        if let Some(ref val) = explicit_sparse {
            let v = val.trim().to_ascii_lowercase();
            cfg.enabled = matches!(v.as_str(), "1" | "true" | "yes" | "on");
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_KV_MIN_SEQ") {
            if let Ok(n) = v.trim().parse() {
                cfg.min_seq_len = n;
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_KV_SINKS") {
            if let Ok(n) = v.trim().parse() {
                cfg.sink_tokens = n;
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_KV_WINDOW") {
            if let Ok(n) = v.trim().parse() {
                cfg.window_tokens = n;
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_KV_BLOCK_SIZE") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n > 0 {
                    cfg.block_size = n;
                }
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_KV_TOPK_BLOCKS") {
            if let Ok(n) = v.trim().parse() {
                cfg.top_k_blocks = n;
            }
        }
        if let Ok(val) = std::env::var("KLEARU_LLM_KV_TROPICAL") {
            let v = val.trim().to_ascii_lowercase();
            cfg.tropical_candidates = matches!(v.as_str(), "1" | "true" | "yes" | "on");
            if cfg.tropical_candidates && explicit_sparse.is_none() {
                cfg.enabled = true;
            }
        }
        if let Ok(v) = std::env::var("KLEARU_LLM_TROPICAL_TOPK") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.tropical_top_k = n;
                if n > 0 {
                    cfg.enabled = true;
                    cfg.tropical_candidates = true;
                }
            }
        }
        cfg
    }
}

/// Multi-head attention with Grouped Query Attention (GQA), KV cache,
/// optional QKV/O biases (Qwen2 / Qwen2.5), standard or one-plus Q/K RMSNorm
/// (Qwen3 / Qwen3.5), and optional Qwen3.5 sigmoid output gate & partial RoPE.
pub struct Attention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    /// Optional Q projection bias `[q_proj.out_features()]` (Qwen2 / Qwen2.5).
    pub q_bias: Option<Vec<f32>>,
    /// Optional K projection bias `[num_kv_heads * head_dim]` (Qwen2 / Qwen2.5).
    pub k_bias: Option<Vec<f32>>,
    /// Optional V projection bias `[num_kv_heads * head_dim]` (Qwen2 / Qwen2.5).
    pub v_bias: Option<Vec<f32>>,
    /// Optional O projection bias `[hidden_size]`.
    pub o_bias: Option<Vec<f32>>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gqa_group_size: usize,

    // Qwen3 / Qwen3.5 full-attention features
    /// If true, q_proj output is doubled: first half = query, second half = sigmoid gate (Qwen3.5).
    pub output_gate: bool,
    /// Per-head_dim RMSNorm for Q (`x / rms * w` for Qwen3, `x / rms * (1 + w)` for Qwen3.5).
    pub q_norm_weight: Option<Vec<f32>>,
    /// Per-head_dim RMSNorm for K (`x / rms * w` for Qwen3, `x / rms * (1 + w)` for Qwen3.5).
    pub k_norm_weight: Option<Vec<f32>>,
    /// Epsilon for Q/K RMSNorm.
    pub qk_norm_eps: f32,
    /// Whether Q/K RMSNorm uses `(1.0 + weight)` one-plus scaling (`true` for Qwen3.5, `false` for Qwen3).
    pub qk_norm_one_plus: bool,
}

impl Attention {
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn new(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        Self {
            q_proj: Linear::new(hidden_size, q_dim),
            k_proj: Linear::new(hidden_size, kv_dim),
            v_proj: Linear::new(hidden_size, kv_dim),
            o_proj: Linear::new(q_dim, hidden_size),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            num_heads,
            num_kv_heads,
            head_dim,
            gqa_group_size: num_heads / num_kv_heads,
            output_gate: false,
            q_norm_weight: None,
            k_norm_weight: None,
            qk_norm_eps: 1e-6,
            qk_norm_one_plus: true,
        }
    }

    pub(crate) fn new_placeholder(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        Self {
            q_proj: Linear::new_placeholder(hidden_size, q_dim),
            k_proj: Linear::new_placeholder(hidden_size, kv_dim),
            v_proj: Linear::new_placeholder(hidden_size, kv_dim),
            o_proj: Linear::new_placeholder(q_dim, hidden_size),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            num_heads,
            num_kv_heads,
            head_dim,
            gqa_group_size: num_heads / num_kv_heads,
            output_gate: false,
            q_norm_weight: None,
            k_norm_weight: None,
            qk_norm_eps: 1e-6,
            qk_norm_one_plus: true,
        }
    }

    /// Create an attention layer with per-head Q/K RMSNorm (no output gate).
    ///
    /// Used by Qwen3 (`one_plus = false`, standard RMSNorm `x / rms * w`, weights
    /// initialized to `1.0`) and ungated Qwen3.5 full-attention layers (`one_plus = true`,
    /// one-plus RMSNorm `x / rms * (1 + w)`, weights initialized to `0.0`).
    /// Cleanly supports non-square `q_dim = num_heads * head_dim != hidden_size`.
    pub fn new_with_qk_norm(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
        one_plus: bool,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let init_val = if one_plus { 0.0 } else { 1.0 };

        Self {
            q_proj: Linear::new(hidden_size, q_dim),
            k_proj: Linear::new(hidden_size, kv_dim),
            v_proj: Linear::new(hidden_size, kv_dim),
            o_proj: Linear::new(q_dim, hidden_size),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            num_heads,
            num_kv_heads,
            head_dim,
            gqa_group_size: num_heads / num_kv_heads,
            output_gate: false,
            q_norm_weight: Some(vec![init_val; head_dim]),
            k_norm_weight: Some(vec![init_val; head_dim]),
            qk_norm_eps: rms_norm_eps,
            qk_norm_one_plus: one_plus,
        }
    }

    pub(crate) fn new_with_qk_norm_placeholder(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
        one_plus: bool,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let init_val = if one_plus { 0.0 } else { 1.0 };

        Self {
            q_proj: Linear::new_placeholder(hidden_size, q_dim),
            k_proj: Linear::new_placeholder(hidden_size, kv_dim),
            v_proj: Linear::new_placeholder(hidden_size, kv_dim),
            o_proj: Linear::new_placeholder(q_dim, hidden_size),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            num_heads,
            num_kv_heads,
            head_dim,
            gqa_group_size: num_heads / num_kv_heads,
            output_gate: false,
            q_norm_weight: Some(vec![init_val; head_dim]),
            k_norm_weight: Some(vec![init_val; head_dim]),
            qk_norm_eps: rms_norm_eps,
            qk_norm_one_plus: one_plus,
        }
    }

    /// Create an attention layer for Qwen3.5 gated full attention.
    /// q_proj is doubled (2 * num_heads * head_dim) for the output gate.
    pub fn new_gated(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        Self {
            // q_proj output is doubled: query + gate
            q_proj: Linear::new(hidden_size, q_dim * 2),
            k_proj: Linear::new(hidden_size, kv_dim),
            v_proj: Linear::new(hidden_size, kv_dim),
            o_proj: Linear::new(q_dim, hidden_size),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            num_heads,
            num_kv_heads,
            head_dim,
            gqa_group_size: num_heads / num_kv_heads,
            output_gate: true,
            q_norm_weight: Some(vec![0.0; head_dim]),
            k_norm_weight: Some(vec![0.0; head_dim]),
            qk_norm_eps: rms_norm_eps,
            qk_norm_one_plus: true,
        }
    }

    pub(crate) fn new_gated_placeholder(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        Self {
            q_proj: Linear::new_placeholder(hidden_size, q_dim * 2),
            k_proj: Linear::new_placeholder(hidden_size, kv_dim),
            v_proj: Linear::new_placeholder(hidden_size, kv_dim),
            o_proj: Linear::new_placeholder(q_dim, hidden_size),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            num_heads,
            num_kv_heads,
            head_dim,
            gqa_group_size: num_heads / num_kv_heads,
            output_gate: true,
            q_norm_weight: Some(vec![0.0; head_dim]),
            k_norm_weight: Some(vec![0.0; head_dim]),
            qk_norm_eps: rms_norm_eps,
            qk_norm_one_plus: true,
        }
    }

    /// Forward pass for a single token at `position`.
    /// Returns attention output of size `[hidden_size]`.
    pub fn forward(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
    ) -> Vec<f32> {
        let hidden_size = self.o_proj.out_features();
        let mut output = vec![0.0f32; hidden_size];
        self.forward_into(input, position, rope, kv_cache, &mut output);
        output
    }

    /// Forward pass writing into a pre-allocated output buffer.
    pub fn forward_into(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
    ) {
        self.forward_into_opt(input, position, rope, kv_cache, output, None, None, None);
    }

    /// Forward pass with optional long-context KV-cache sparsity.
    pub fn forward_into_with_kv_sparsity(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
        kv_sparsity: Option<&KvSparsityConfig>,
    ) {
        self.forward_into_opt(
            input,
            position,
            rope,
            kv_cache,
            output,
            None,
            None,
            kv_sparsity,
        );
    }

    /// Forward pass that also records the exact per-head L2 norm of each head's
    /// attention output (`||head_out[h]||_2`, after optional output gating)
    /// into `head_norms_out` (length == `num_heads`). Used by DejaVu sparsity
    /// calibration.
    pub fn forward_into_with_head_norms(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
        head_norms_out: &mut [f32],
    ) {
        assert_eq!(
            head_norms_out.len(),
            self.num_heads,
            "head_norms_out.len() ({}) must equal num_heads ({})",
            head_norms_out.len(),
            self.num_heads
        );
        self.forward_into_opt(
            input,
            position,
            rope,
            kv_cache,
            output,
            None,
            Some(head_norms_out),
            None,
        );
    }

    /// Forward pass that additionally records the Shannon entropy of each
    /// head's softmax attention weights at this query position into
    /// `entropy_out`. `entropy_out.len()` must equal `num_heads`; values
    /// range in `[0, ln(seq_len)]`. Used by research tooling for the
    /// attention-dominance stratification.
    pub fn forward_into_with_entropy(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
        entropy_out: &mut [f32],
    ) {
        assert_eq!(
            entropy_out.len(),
            self.num_heads,
            "entropy_out.len() ({}) must equal num_heads ({})",
            entropy_out.len(),
            self.num_heads
        );
        self.forward_into_opt(
            input,
            position,
            rope,
            kv_cache,
            output,
            Some(entropy_out),
            None,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_into_opt(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
        mut entropy_out: Option<&mut [f32]>,
        mut head_norms_out: Option<&mut [f32]>,
        kv_sparsity: Option<&KvSparsityConfig>,
    ) {
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        // Project K, V (same for both standard and gated)
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.k_proj.forward(input, &mut k);
        if let Some(ref kb) = self.k_bias {
            add_bias_inplace(&mut k, kb);
        }
        self.v_proj.forward(input, &mut v);
        if let Some(ref vb) = self.v_bias {
            add_bias_inplace(&mut v, vb);
        }

        // Project Q (and gate if output_gate)
        let (mut q, gate) = if self.output_gate {
            let mut q_gate = vec![0.0f32; q_dim * 2];
            self.q_proj.forward(input, &mut q_gate);
            if let Some(ref qb) = self.q_bias {
                add_bias_inplace(&mut q_gate, qb);
            }
            let mut q = vec![0.0f32; q_dim];
            let mut gate = vec![0.0f32; q_dim];
            for h in 0..self.num_heads {
                let src_offset = h * self.head_dim * 2;
                let dst_offset = h * self.head_dim;
                q[dst_offset..dst_offset + self.head_dim]
                    .copy_from_slice(&q_gate[src_offset..src_offset + self.head_dim]);
                gate[dst_offset..dst_offset + self.head_dim].copy_from_slice(
                    &q_gate[src_offset + self.head_dim..src_offset + self.head_dim * 2],
                );
            }
            (q, Some(gate))
        } else {
            let mut q = vec![0.0f32; q_dim];
            self.q_proj.forward(input, &mut q);
            if let Some(ref qb) = self.q_bias {
                add_bias_inplace(&mut q, qb);
            }
            (q, None)
        };

        // Apply per-head Q/K RMSNorm if present (standard for Qwen3, 1+weight for Qwen3.5)
        if let Some(ref qw) = self.q_norm_weight {
            for h in 0..self.num_heads {
                let offset = h * self.head_dim;
                apply_qk_norm_head(
                    &mut q[offset..offset + self.head_dim],
                    qw,
                    self.qk_norm_eps,
                    self.qk_norm_one_plus,
                );
            }
        }
        if let Some(ref kw) = self.k_norm_weight {
            for h in 0..self.num_kv_heads {
                let offset = h * self.head_dim;
                apply_qk_norm_head(
                    &mut k[offset..offset + self.head_dim],
                    kw,
                    self.qk_norm_eps,
                    self.qk_norm_one_plus,
                );
            }
        }

        // Apply RoPE to each Q head
        for h in 0..self.num_heads {
            let offset = h * self.head_dim;
            rope.apply(&mut q[offset..offset + self.head_dim], position);
        }

        // Apply RoPE to each K head
        for h in 0..self.num_kv_heads {
            let offset = h * self.head_dim;
            rope.apply(&mut k[offset..offset + self.head_dim], position);
        }

        // Append to KV cache
        kv_cache.append(&k, &v);

        let seq_len = kv_cache.current_len();
        let inv_sqrt_dk = 1.0 / (self.head_dim as f32).sqrt();
        let mut attn_concat = vec![0.0f32; q_dim];

        #[cfg(feature = "parallel")]
        let use_parallel =
            entropy_out.is_none() && self.num_heads >= 4 && seq_len * self.head_dim >= 4096;
        #[cfg(not(feature = "parallel"))]
        let use_parallel = false;

        if use_parallel {
            #[cfg(feature = "parallel")]
            {
                let head_dim = self.head_dim;
                let gqa_group_size = self.gqa_group_size;
                attn_concat
                    .par_chunks_mut(head_dim)
                    .enumerate()
                    .for_each(|(h, head_out)| {
                        let kv_h = h / gqa_group_size;
                        let q_head = &q[h * head_dim..(h + 1) * head_dim];
                        let mut scores = Vec::new();
                        let mut pos_buf = Vec::new();
                        compute_head_attention_into(
                            q_head,
                            kv_cache,
                            kv_h,
                            seq_len,
                            inv_sqrt_dk,
                            kv_sparsity,
                            &mut scores,
                            &mut pos_buf,
                            head_out,
                            None,
                        );
                    });
            }
        } else {
            let mut scores = vec![0.0f32; seq_len];
            let mut pos_buf = Vec::new();
            for h in 0..self.num_heads {
                let kv_h = h / self.gqa_group_size;
                let q_head = &q[h * self.head_dim..(h + 1) * self.head_dim];
                let head_out = &mut attn_concat[h * self.head_dim..(h + 1) * self.head_dim];
                let ent_slot = entropy_out.as_mut().map(|buf| &mut buf[h]);
                compute_head_attention_into(
                    q_head,
                    kv_cache,
                    kv_h,
                    seq_len,
                    inv_sqrt_dk,
                    kv_sparsity,
                    &mut scores,
                    &mut pos_buf,
                    head_out,
                    ent_slot,
                );
            }
        }

        // Apply output gate: output *= sigmoid(gate)
        if let Some(ref gate) = gate {
            for (o, &g) in attn_concat.iter_mut().zip(gate.iter()) {
                *o *= sigmoid(g);
            }
        }

        // Optional exact per-head L2 norm capture (post-gate, pre-o_proj).
        if let Some(ref mut norms) = head_norms_out {
            for h in 0..self.num_heads {
                let slice = &attn_concat[h * self.head_dim..(h + 1) * self.head_dim];
                norms[h] = dense_dot_dense_simd(slice, slice).sqrt();
            }
        }

        // Output projection
        output.iter_mut().for_each(|v| *v = 0.0);
        self.o_proj.forward(&attn_concat, output);
        if let Some(ref ob) = self.o_bias {
            let hidden_size = self.o_proj.out_features();
            add_bias_inplace(&mut output[..hidden_size], ob);
        }
    }

    /// Forward pass using pre-allocated scratch buffers (dense KV attention).
    /// Avoids all heap allocation in the hot decode path.
    pub fn forward_into_buffered(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
        scratch: &mut AttentionScratch,
    ) {
        self.forward_into_buffered_with_kv_sparsity(
            input, position, rope, kv_cache, output, scratch, None,
        );
    }

    /// Forward pass using pre-allocated scratch buffers and optional long-context KV sparsity.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_into_buffered_with_kv_sparsity(
        &self,
        input: &[f32],
        position: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
        scratch: &mut AttentionScratch,
        kv_sparsity: Option<&KvSparsityConfig>,
    ) {
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        // Project K, V
        self.k_proj.forward(input, &mut scratch.k[..kv_dim]);
        if let Some(ref kb) = self.k_bias {
            add_bias_inplace(&mut scratch.k[..kv_dim], kb);
        }
        self.v_proj.forward(input, &mut scratch.v[..kv_dim]);
        if let Some(ref vb) = self.v_bias {
            add_bias_inplace(&mut scratch.v[..kv_dim], vb);
        }

        // Project Q (and gate if output_gate)
        let has_gate = if self.output_gate {
            self.q_proj.forward(input, &mut scratch.q_gate[..q_dim * 2]);
            if let Some(ref qb) = self.q_bias {
                add_bias_inplace(&mut scratch.q_gate[..q_dim * 2], qb);
            }
            for h in 0..self.num_heads {
                let src_offset = h * self.head_dim * 2;
                let dst_offset = h * self.head_dim;
                scratch.q[dst_offset..dst_offset + self.head_dim]
                    .copy_from_slice(&scratch.q_gate[src_offset..src_offset + self.head_dim]);
                scratch.gate[dst_offset..dst_offset + self.head_dim].copy_from_slice(
                    &scratch.q_gate[src_offset + self.head_dim..src_offset + self.head_dim * 2],
                );
            }
            true
        } else {
            self.q_proj.forward(input, &mut scratch.q[..q_dim]);
            if let Some(ref qb) = self.q_bias {
                add_bias_inplace(&mut scratch.q[..q_dim], qb);
            }
            false
        };

        // Apply per-head Q/K RMSNorm if present
        if let Some(ref qw) = self.q_norm_weight {
            for h in 0..self.num_heads {
                let offset = h * self.head_dim;
                apply_qk_norm_head(
                    &mut scratch.q[offset..offset + self.head_dim],
                    qw,
                    self.qk_norm_eps,
                    self.qk_norm_one_plus,
                );
            }
        }
        if let Some(ref kw) = self.k_norm_weight {
            for h in 0..self.num_kv_heads {
                let offset = h * self.head_dim;
                apply_qk_norm_head(
                    &mut scratch.k[offset..offset + self.head_dim],
                    kw,
                    self.qk_norm_eps,
                    self.qk_norm_one_plus,
                );
            }
        }

        // Apply RoPE
        for h in 0..self.num_heads {
            let offset = h * self.head_dim;
            rope.apply(&mut scratch.q[offset..offset + self.head_dim], position);
        }
        for h in 0..self.num_kv_heads {
            let offset = h * self.head_dim;
            rope.apply(&mut scratch.k[offset..offset + self.head_dim], position);
        }

        // Append to KV cache
        kv_cache.append(&scratch.k[..kv_dim], &scratch.v[..kv_dim]);

        let seq_len = kv_cache.current_len();
        let inv_sqrt_dk = 1.0 / (self.head_dim as f32).sqrt();
        scratch.attn_concat[..q_dim].fill(0.0);

        #[cfg(feature = "parallel")]
        let use_parallel = self.num_heads >= 4 && seq_len * self.head_dim >= 4096;
        #[cfg(not(feature = "parallel"))]
        let use_parallel = false;

        if use_parallel {
            #[cfg(feature = "parallel")]
            {
                let head_dim = self.head_dim;
                let gqa_group_size = self.gqa_group_size;
                let q_ref = &scratch.q[..q_dim];
                scratch.attn_concat[..q_dim]
                    .par_chunks_mut(head_dim)
                    .enumerate()
                    .for_each(|(h, head_out)| {
                        let kv_h = h / gqa_group_size;
                        let q_head = &q_ref[h * head_dim..(h + 1) * head_dim];
                        let mut scores = Vec::new();
                        let mut pos_buf = Vec::new();
                        compute_head_attention_into(
                            q_head,
                            kv_cache,
                            kv_h,
                            seq_len,
                            inv_sqrt_dk,
                            kv_sparsity,
                            &mut scores,
                            &mut pos_buf,
                            head_out,
                            None,
                        );
                    });
            }
        } else {
            for h in 0..self.num_heads {
                let kv_h = h / self.gqa_group_size;
                let q_head = &scratch.q[h * self.head_dim..(h + 1) * self.head_dim];
                let head_out = &mut scratch.attn_concat[h * self.head_dim..(h + 1) * self.head_dim];
                compute_head_attention_into(
                    q_head,
                    kv_cache,
                    kv_h,
                    seq_len,
                    inv_sqrt_dk,
                    kv_sparsity,
                    &mut scratch.scores,
                    &mut scratch.positions,
                    head_out,
                    None,
                );
            }
        }

        // Apply output gate
        if has_gate {
            for (o, &g) in scratch.attn_concat[..q_dim]
                .iter_mut()
                .zip(scratch.gate.iter())
            {
                *o *= sigmoid(g);
            }
        }

        // Output projection
        output.iter_mut().for_each(|v| *v = 0.0);
        self.o_proj.forward(&scratch.attn_concat[..q_dim], output);
        if let Some(ref ob) = self.o_bias {
            let hidden_size = self.o_proj.out_features();
            add_bias_inplace(&mut output[..hidden_size], ob);
        }
    }

    /// Batched causal prefill forward pass for `batch_len` contiguous tokens starting
    /// at sequence position `start_pos`.
    ///
    /// Projects Q/K/V/O via `Linear::forward_batch` (Apple Accelerate AMX `cblas_sgemm`),
    /// eliminating token-by-token weight re-streaming during prompt prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_into(
        &self,
        input: &[f32],
        batch_len: usize,
        start_pos: usize,
        rope: &RotaryEmbedding,
        kv_cache: &mut KvCache,
        output: &mut [f32],
        kv_sparsity: Option<&KvSparsityConfig>,
    ) {
        let hidden_size = self.o_proj.out_features();
        debug_assert_eq!(input.len(), batch_len * self.k_proj.in_features());
        debug_assert!(output.len() >= batch_len * hidden_size);
        if batch_len == 0 {
            return;
        }
        if batch_len == 1 {
            self.forward_into_with_kv_sparsity(
                input,
                start_pos,
                rope,
                kv_cache,
                output,
                kv_sparsity,
            );
            return;
        }

        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        // 1. Batched K, V projections
        let mut k_all = vec![0.0f32; batch_len * kv_dim];
        let mut v_all = vec![0.0f32; batch_len * kv_dim];
        self.k_proj.forward_batch(input, batch_len, &mut k_all);
        if let Some(ref kb) = self.k_bias {
            for t in 0..batch_len {
                add_bias_inplace(&mut k_all[t * kv_dim..(t + 1) * kv_dim], kb);
            }
        }
        self.v_proj.forward_batch(input, batch_len, &mut v_all);
        if let Some(ref vb) = self.v_bias {
            for t in 0..batch_len {
                add_bias_inplace(&mut v_all[t * kv_dim..(t + 1) * kv_dim], vb);
            }
        }

        // 2. Batched Q (and optional output gate) projection
        let (mut q_all, gate_all) = if self.output_gate {
            let mut qg_all = vec![0.0f32; batch_len * q_dim * 2];
            self.q_proj.forward_batch(input, batch_len, &mut qg_all);
            if let Some(ref qb) = self.q_bias {
                for t in 0..batch_len {
                    add_bias_inplace(&mut qg_all[t * q_dim * 2..(t + 1) * q_dim * 2], qb);
                }
            }
            let mut q_all = vec![0.0f32; batch_len * q_dim];
            let mut gate_all = vec![0.0f32; batch_len * q_dim];
            for t in 0..batch_len {
                let qg_tok = &qg_all[t * q_dim * 2..(t + 1) * q_dim * 2];
                let q_tok = &mut q_all[t * q_dim..(t + 1) * q_dim];
                let g_tok = &mut gate_all[t * q_dim..(t + 1) * q_dim];
                for h in 0..self.num_heads {
                    let src = h * self.head_dim * 2;
                    let dst = h * self.head_dim;
                    q_tok[dst..dst + self.head_dim]
                        .copy_from_slice(&qg_tok[src..src + self.head_dim]);
                    g_tok[dst..dst + self.head_dim]
                        .copy_from_slice(&qg_tok[src + self.head_dim..src + self.head_dim * 2]);
                }
            }
            (q_all, Some(gate_all))
        } else {
            let mut q_all = vec![0.0f32; batch_len * q_dim];
            self.q_proj.forward_batch(input, batch_len, &mut q_all);
            if let Some(ref qb) = self.q_bias {
                for t in 0..batch_len {
                    add_bias_inplace(&mut q_all[t * q_dim..(t + 1) * q_dim], qb);
                }
            }
            (q_all, None)
        };

        // 3. Per-token Q/K RMSNorm + RoPE + KV cache append
        let base_cache_len = kv_cache.current_len();
        for t in 0..batch_len {
            let pos = start_pos + t;
            let q_tok = &mut q_all[t * q_dim..(t + 1) * q_dim];
            let k_tok = &mut k_all[t * kv_dim..(t + 1) * kv_dim];
            let v_tok = &v_all[t * kv_dim..(t + 1) * kv_dim];

            if let Some(ref qw) = self.q_norm_weight {
                for h in 0..self.num_heads {
                    let off = h * self.head_dim;
                    apply_qk_norm_head(
                        &mut q_tok[off..off + self.head_dim],
                        qw,
                        self.qk_norm_eps,
                        self.qk_norm_one_plus,
                    );
                }
            }
            if let Some(ref kw) = self.k_norm_weight {
                for h in 0..self.num_kv_heads {
                    let off = h * self.head_dim;
                    apply_qk_norm_head(
                        &mut k_tok[off..off + self.head_dim],
                        kw,
                        self.qk_norm_eps,
                        self.qk_norm_one_plus,
                    );
                }
            }

            for h in 0..self.num_heads {
                let off = h * self.head_dim;
                rope.apply(&mut q_tok[off..off + self.head_dim], pos);
            }
            for h in 0..self.num_kv_heads {
                let off = h * self.head_dim;
                rope.apply(&mut k_tok[off..off + self.head_dim], pos);
            }

            kv_cache.append(k_tok, v_tok);
        }

        // 4. Causal attention across all (t, h) pairs
        let inv_sqrt_dk = 1.0 / (self.head_dim as f32).sqrt();
        let mut attn_concat = vec![0.0f32; batch_len * q_dim];
        let head_dim = self.head_dim;
        let num_heads = self.num_heads;
        let gqa_group_size = self.gqa_group_size;

        #[cfg(feature = "parallel")]
        let use_parallel = batch_len * num_heads >= 4;
        #[cfg(not(feature = "parallel"))]
        let use_parallel = false;

        let tropical_batch_cfg = kv_sparsity.filter(|cfg| {
            if !cfg.enabled || !cfg.tropical_candidates {
                return false;
            }
            let max_len = base_cache_len + batch_len;
            if max_len < cfg.min_seq_len {
                return false;
            }
            let sink = cfg.sink_tokens.min(max_len);
            let window = cfg.window_tokens.min(max_len.saturating_sub(sink));
            let mid_end = max_len.saturating_sub(window);
            mid_end > sink && (mid_end - sink) > cfg.effective_tropical_top_k()
        });

        if let Some(cfg) = tropical_batch_cfg {
            // Amortize K log-magnitude lifting once per KV head across all active batch queries
            // and GQA query heads, while preserving exact causal mid-window bounds per token t.
            let k_budget = cfg.effective_tropical_top_k();
            let total_seq = base_cache_len + batch_len;
            let t_active_start = (0..batch_len)
                .find(|&t| {
                    let causal_len = base_cache_len + t + 1;
                    if causal_len < cfg.min_seq_len {
                        return false;
                    }
                    let sink = cfg.sink_tokens.min(causal_len);
                    let window = cfg.window_tokens.min(causal_len.saturating_sub(sink));
                    let mid_end = causal_len.saturating_sub(window);
                    mid_end > sink && (mid_end - sink) > k_budget
                })
                .expect("tropical_batch_cfg guaranteed at least one active token");

            let num_active_t = batch_len - t_active_start;
            let num_active_q = num_active_t * gqa_group_size;
            let sink = cfg.sink_tokens;
            let mid_start = sink;
            let max_mid_end = total_seq - cfg.window_tokens;
            let max_mid_len = max_mid_end - mid_start;
            let dim2 = head_dim * 2;

            for kv_h in 0..self.num_kv_heads {
                let h_start = kv_h * gqa_group_size;

                // Lift middle-window keys once per KV head and run batched tropical matmuls.
                let (s_pos, s_neg) = if k_budget > 0 && head_dim > 0 {
                    let k_all = kv_cache.k_head_positions(kv_h, total_seq);
                    let k_mid = &k_all[mid_start * head_dim..max_mid_end * head_dim];
                    let (k_pos_neg, k_neg_pos) =
                        lift_tropical_keys_signed(k_mid, max_mid_len, head_dim);

                    let mut q_pos_neg = vec![TROPICAL_FLOOR; num_active_q * dim2];
                    for t_off in 0..num_active_t {
                        let t = t_active_start + t_off;
                        for local_h in 0..gqa_group_size {
                            let h = h_start + local_h;
                            let q_head = &q_all
                                [(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
                            let q_idx = t_off * gqa_group_size + local_h;
                            lift_tropical_query_into(
                                q_head,
                                head_dim,
                                &mut q_pos_neg[q_idx * dim2..(q_idx + 1) * dim2],
                            );
                        }
                    }

                    let mut s_pos = vec![0.0f32; num_active_q * max_mid_len];
                    let mut s_neg = vec![0.0f32; num_active_q * max_mid_len];
                    tropical_matmul_nt_f32(
                        &q_pos_neg,
                        &k_pos_neg,
                        num_active_q,
                        max_mid_len,
                        dim2,
                        &mut s_pos,
                    );
                    tropical_matmul_nt_f32(
                        &q_pos_neg,
                        &k_neg_pos,
                        num_active_q,
                        max_mid_len,
                        dim2,
                        &mut s_neg,
                    );
                    (s_pos, s_neg)
                } else {
                    (Vec::new(), Vec::new())
                };

                let run_token = |t: usize, tok_out: &mut [f32]| {
                    let causal_len = base_cache_len + t + 1;
                    let mut scores = Vec::new();
                    let mut pos_buf = Vec::new();
                    if t < t_active_start {
                        for local_h in 0..gqa_group_size {
                            let h = h_start + local_h;
                            let q_head = &q_all
                                [(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
                            let head_out = &mut tok_out[h * head_dim..(h + 1) * head_dim];
                            compute_head_attention_into(
                                q_head,
                                kv_cache,
                                kv_h,
                                causal_len,
                                inv_sqrt_dk,
                                None,
                                &mut scores,
                                &mut pos_buf,
                                head_out,
                                None,
                            );
                        }
                    } else {
                        let t_off = t - t_active_start;
                        let mid_end = causal_len - cfg.window_tokens;
                        let mid_len = mid_end - mid_start;
                        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(mid_len);
                        for local_h in 0..gqa_group_size {
                            let h = h_start + local_h;
                            let q_head = &q_all
                                [(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
                            let head_out = &mut tok_out[h * head_dim..(h + 1) * head_dim];

                            pos_buf.clear();
                            pos_buf.extend(0..sink);
                            if k_budget > 0 {
                                if head_dim == 0 {
                                    let k_sel = k_budget.min(mid_len);
                                    pos_buf.extend((0..k_sel).map(|j| j + mid_start));
                                } else {
                                    let q_idx = t_off * gqa_group_size + local_h;
                                    let row_off = q_idx * max_mid_len;
                                    scored.clear();
                                    for j in 0..mid_len {
                                        let sc = tropical_signed_score(
                                            s_pos[row_off + j],
                                            s_neg[row_off + j],
                                        );
                                        scored.push((j, sc));
                                    }
                                    let k_sel = k_budget.min(mid_len);
                                    if k_sel < mid_len {
                                        scored.select_nth_unstable_by(k_sel - 1, |a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                        scored.truncate(k_sel);
                                    }
                                    let mid_pos_start = pos_buf.len();
                                    pos_buf.extend(scored.iter().map(|&(j, _)| j + mid_start));
                                    pos_buf[mid_pos_start..].sort_unstable();
                                }
                            }
                            pos_buf.extend(mid_end..causal_len);

                            compute_head_attention_over_positions(
                                q_head,
                                kv_cache,
                                kv_h,
                                &pos_buf,
                                inv_sqrt_dk,
                                &mut scores,
                                head_out,
                                None,
                            );
                        }
                    }
                };

                #[cfg(feature = "parallel")]
                if use_parallel {
                    attn_concat
                        .par_chunks_mut(q_dim)
                        .enumerate()
                        .for_each(|(t, tok_out)| run_token(t, tok_out));
                } else {
                    for (t, tok_out) in attn_concat.chunks_mut(q_dim).enumerate() {
                        run_token(t, tok_out);
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (t, tok_out) in attn_concat.chunks_mut(q_dim).enumerate() {
                    run_token(t, tok_out);
                }
            }
        } else if use_parallel {
            #[cfg(feature = "parallel")]
            {
                attn_concat
                    .par_chunks_mut(head_dim)
                    .enumerate()
                    .for_each(|(th, head_out)| {
                        let t = th / num_heads;
                        let h = th % num_heads;
                        let kv_h = h / gqa_group_size;
                        let causal_len = base_cache_len + t + 1;
                        let q_head = &q_all[th * head_dim..(th + 1) * head_dim];
                        let mut scores = Vec::new();
                        let mut pos_buf = Vec::new();
                        compute_head_attention_into(
                            q_head,
                            kv_cache,
                            kv_h,
                            causal_len,
                            inv_sqrt_dk,
                            kv_sparsity,
                            &mut scores,
                            &mut pos_buf,
                            head_out,
                            None,
                        );
                    });
            }
        } else {
            let mut scores = Vec::new();
            let mut pos_buf = Vec::new();
            for t in 0..batch_len {
                let causal_len = base_cache_len + t + 1;
                for h in 0..num_heads {
                    let th = t * num_heads + h;
                    let kv_h = h / gqa_group_size;
                    let q_head = &q_all[th * head_dim..(th + 1) * head_dim];
                    let head_out = &mut attn_concat[th * head_dim..(th + 1) * head_dim];
                    compute_head_attention_into(
                        q_head,
                        kv_cache,
                        kv_h,
                        causal_len,
                        inv_sqrt_dk,
                        kv_sparsity,
                        &mut scores,
                        &mut pos_buf,
                        head_out,
                        None,
                    );
                }
            }
        }

        // 5. Optional sigmoid output gate
        if let Some(ref gate) = gate_all {
            for (o, &g) in attn_concat.iter_mut().zip(gate.iter()) {
                *o *= sigmoid(g);
            }
        }

        // 6. Batched output projection
        self.o_proj.forward_batch(&attn_concat, batch_len, output);
        if let Some(ref ob) = self.o_bias {
            for t in 0..batch_len {
                add_bias_inplace(&mut output[t * hidden_size..(t + 1) * hidden_size], ob);
            }
        }
    }
}

/// Compute single-head causal attention into `head_out` using SIMD dot products,
/// SIMD V-accumulation (`axpy_simd`), and optional long-context KV sparsity
/// (sinks + sliding window + Quest top-k middle blocks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_head_attention_into(
    q_head: &[f32],
    kv_cache: &KvCache,
    kv_h: usize,
    seq_len: usize,
    inv_sqrt_dk: f32,
    kv_sparsity: Option<&KvSparsityConfig>,
    scores_buf: &mut Vec<f32>,
    pos_buf: &mut Vec<usize>,
    head_out: &mut [f32],
    entropy_out: Option<&mut f32>,
) {
    head_out.fill(0.0);
    if seq_len == 0 {
        if let Some(e) = entropy_out {
            *e = 0.0;
        }
        return;
    }

    // Check whether sparse KV selection applies.
    if let Some(cfg) = kv_sparsity {
        if cfg.enabled && seq_len >= cfg.min_seq_len {
            let sink = cfg.sink_tokens.min(seq_len);
            let window = cfg.window_tokens.min(seq_len.saturating_sub(sink));
            let mid_start = sink;
            let mid_end = seq_len.saturating_sub(window);
            if mid_start < mid_end {
                let should_prune = if cfg.tropical_candidates {
                    (mid_end - mid_start) > cfg.effective_tropical_top_k()
                } else {
                    let block_size = cfg.block_size.max(1);
                    let num_mid_blocks = mid_end.div_ceil(block_size) - (mid_start / block_size);
                    num_mid_blocks > cfg.top_k_blocks
                };
                if should_prune {
                    compute_head_attention_sparse_kv(
                        q_head,
                        kv_cache,
                        kv_h,
                        seq_len,
                        inv_sqrt_dk,
                        sink,
                        mid_start,
                        mid_end,
                        cfg,
                        scores_buf,
                        pos_buf,
                        head_out,
                        entropy_out,
                    );
                    return;
                }
            }
        }
    }

    // Exact dense attention over 0..seq_len.
    if scores_buf.len() < seq_len {
        scores_buf.resize(seq_len, 0.0);
    }
    let scores = &mut scores_buf[..seq_len];
    for j in 0..seq_len {
        let k_j = kv_cache.k_at(kv_h, j);
        scores[j] = dense_dot_dense_simd(q_head, k_j) * inv_sqrt_dk;
    }

    softmax_inplace(scores);

    if let Some(e) = entropy_out {
        let mut s = 0.0f32;
        for &p in scores.iter() {
            if p > 0.0 {
                s -= p * p.ln();
            }
        }
        *e = s;
    }

    for (j, &score) in scores.iter().enumerate() {
        let v_j = kv_cache.v_at(kv_h, j);
        axpy_simd(head_out, v_j, score);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_head_attention_sparse_kv(
    q_head: &[f32],
    kv_cache: &KvCache,
    kv_h: usize,
    seq_len: usize,
    inv_sqrt_dk: f32,
    sink: usize,
    mid_start: usize,
    mid_end: usize,
    cfg: &KvSparsityConfig,
    scores_buf: &mut Vec<f32>,
    pos_buf: &mut Vec<usize>,
    head_out: &mut [f32],
    entropy_out: Option<&mut f32>,
) {
    if cfg.tropical_candidates {
        let d = q_head.len();
        let k_all = kv_cache.k_head_positions(kv_h, seq_len);
        let mid_len = mid_end - mid_start;
        let k_mid = &k_all[mid_start * d..mid_end * d];
        let k_budget = cfg.effective_tropical_top_k();

        pos_buf.clear();
        pos_buf.extend(0..sink);
        if k_budget > 0 {
            let mut cands = tropical_attention_candidates(q_head, k_mid, 1, mid_len, d, k_budget);
            if let Some(mut selected_mid) = cands.pop() {
                for idx in &mut selected_mid {
                    *idx += mid_start;
                }
                selected_mid.sort_unstable();
                pos_buf.extend_from_slice(&selected_mid);
            }
        }
        pos_buf.extend(mid_end..seq_len);
    } else {
        let block_size = cfg.block_size.max(1);
        let top_k_blocks = cfg.top_k_blocks;
        // Partition [mid_start, mid_end) along block_size page boundaries so every interior
        // block aligns cleanly to KV_SUMMARY_BLOCK_SIZE (16) with zero cross-block summary overlap.
        let first_page = mid_start / block_size;
        let end_page = mid_end.div_ceil(block_size);
        let mut block_scores: Vec<(usize, usize, f32)> = Vec::with_capacity(end_page - first_page);

        for page in first_page..end_page {
            let b_start = (page * block_size).max(mid_start);
            let b_end = ((page + 1) * block_size).min(mid_end);
            if b_start >= b_end {
                continue;
            }

            // Use Quest O(1) min/max block upper-bound summary when [b_start, b_end) is
            // an exact union of 16-token summary blocks (zero tokens outside [b_start, b_end)).
            let exact_summary_aligned = b_start.is_multiple_of(KV_SUMMARY_BLOCK_SIZE)
                && b_end.is_multiple_of(KV_SUMMARY_BLOCK_SIZE);

            let score = if exact_summary_aligned {
                let sb_first = b_start / KV_SUMMARY_BLOCK_SIZE;
                let sb_last = (b_end / KV_SUMMARY_BLOCK_SIZE) - 1;
                let mut best = f32::NEG_INFINITY;
                for sb in sb_first..=sb_last {
                    let s = kv_cache.quest_block_score(kv_h, sb, q_head);
                    if s > best {
                        best = s;
                    }
                }
                best
            } else {
                let mut best = f32::NEG_INFINITY;
                for j in b_start..b_end {
                    let s = dense_dot_dense_simd(q_head, kv_cache.k_at(kv_h, j));
                    if s > best {
                        best = s;
                    }
                }
                best
            };
            block_scores.push((b_start, b_end, score));
        }

        // Select top_k_blocks highest-scoring middle blocks.
        if top_k_blocks == 0 {
            block_scores.clear();
        } else if top_k_blocks < block_scores.len() {
            block_scores.select_nth_unstable_by(top_k_blocks, |a, b| {
                b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0))
            });
            block_scores.truncate(top_k_blocks);
        }
        block_scores.sort_unstable_by_key(|&(start, _, _)| start);

        // Gather sorted selected positions: [0..sink] ∪ selected blocks ∪ [mid_end..seq_len].
        pos_buf.clear();
        pos_buf.extend(0..sink);
        for &(b_start, b_end, _) in &block_scores {
            pos_buf.extend(b_start..b_end);
        }
        pos_buf.extend(mid_end..seq_len);
    }

    compute_head_attention_over_positions(
        q_head,
        kv_cache,
        kv_h,
        pos_buf,
        inv_sqrt_dk,
        scores_buf,
        head_out,
        entropy_out,
    );
}

/// Run exact SIMD dot scoring, softmax, optional Shannon entropy, and V-AXPY over
/// a chosen slice of KV cache positions.
#[allow(clippy::too_many_arguments)]
fn compute_head_attention_over_positions(
    q_head: &[f32],
    kv_cache: &KvCache,
    kv_h: usize,
    positions: &[usize],
    inv_sqrt_dk: f32,
    scores_buf: &mut Vec<f32>,
    head_out: &mut [f32],
    entropy_out: Option<&mut f32>,
) {
    head_out.fill(0.0);
    let sel_len = positions.len();
    if sel_len == 0 {
        if let Some(e) = entropy_out {
            *e = 0.0;
        }
        return;
    }
    if scores_buf.len() < sel_len {
        scores_buf.resize(sel_len, 0.0);
    }
    let scores = &mut scores_buf[..sel_len];

    for (idx, &pos) in positions.iter().enumerate() {
        let k_j = kv_cache.k_at(kv_h, pos);
        scores[idx] = dense_dot_dense_simd(q_head, k_j) * inv_sqrt_dk;
    }

    softmax_inplace(scores);

    if let Some(e) = entropy_out {
        let mut s = 0.0f32;
        for &p in scores.iter() {
            if p > 0.0 {
                s -= p * p.ln();
            }
        }
        *e = s;
    }

    for (&pos, &score) in positions.iter().zip(scores.iter()) {
        let v_j = kv_cache.v_at(kv_h, pos);
        axpy_simd(head_out, v_j, score);
    }
}

const TROPICAL_EPS: f32 = 1e-7;
const TROPICAL_FLOOR: f32 = -1000.0;
const TROPICAL_LOG_MIN: f32 = -18.0;
const TROPICAL_LOG_MAX: f32 = 18.0;

#[inline]
fn lift_tropical_query_into(qrow: &[f32], head_dim: usize, dst: &mut [f32]) {
    for p in 0..head_dim {
        let v = qrow[p];
        if v > TROPICAL_EPS {
            dst[p] = v.ln().clamp(TROPICAL_LOG_MIN, TROPICAL_LOG_MAX);
        } else if v < -TROPICAL_EPS {
            dst[head_dim + p] = (-v).ln().clamp(TROPICAL_LOG_MIN, TROPICAL_LOG_MAX);
        }
    }
}

fn lift_tropical_keys_signed(k: &[f32], seq_k: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let dim2 = head_dim * 2;
    let mut k_pos_neg = vec![TROPICAL_FLOOR; seq_k * dim2];
    let mut k_neg_pos = vec![TROPICAL_FLOOR; seq_k * dim2];
    for j in 0..seq_k {
        let krow = &k[j * head_dim..(j + 1) * head_dim];
        let dst_same = &mut k_pos_neg[j * dim2..(j + 1) * dim2];
        let dst_opp = &mut k_neg_pos[j * dim2..(j + 1) * dim2];
        for p in 0..head_dim {
            let v = krow[p];
            if v > TROPICAL_EPS {
                let lv = v.ln().clamp(TROPICAL_LOG_MIN, TROPICAL_LOG_MAX);
                dst_same[p] = lv;
                dst_opp[head_dim + p] = lv;
            } else if v < -TROPICAL_EPS {
                let lv = (-v).ln().clamp(TROPICAL_LOG_MIN, TROPICAL_LOG_MAX);
                dst_same[head_dim + p] = lv;
                dst_opp[p] = lv;
            }
        }
    }
    (k_pos_neg, k_neg_pos)
}

#[inline]
fn tropical_signed_score(sp: f32, sn: f32) -> f32 {
    let has_pos = sp > -500.0;
    let has_neg = sn > -500.0;
    match (has_pos, has_neg) {
        (true, false) => 100.0 + sp,
        (false, true) => -100.0 - sn,
        (false, false) => 0.0,
        (true, true) => {
            if sp > sn {
                let margin = (1.0 - (sn - sp).exp()).max(1e-7).ln();
                100.0 + sp + margin
            } else if sn > sp {
                let margin = (1.0 - (sp - sn).exp()).max(1e-7).ln();
                -100.0 - (sn + margin)
            } else {
                0.0
            }
        }
    }
}

/// Pre-allocated scratch buffers for attention forward pass.
/// Reuse across layers and tokens to avoid per-call heap allocation.
pub struct AttentionScratch {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub q: Vec<f32>,
    pub q_gate: Vec<f32>,
    pub gate: Vec<f32>,
    pub attn_concat: Vec<f32>,
    pub scores: Vec<f32>,
    pub positions: Vec<usize>,
}

impl AttentionScratch {
    pub fn new(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        output_gate: bool,
    ) -> Self {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        Self {
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            q: vec![0.0; q_dim],
            q_gate: if output_gate {
                vec![0.0; q_dim * 2]
            } else {
                Vec::new()
            },
            gate: if output_gate {
                vec![0.0; q_dim]
            } else {
                Vec::new()
            },
            attn_concat: vec![0.0; q_dim],
            scores: vec![0.0; max_seq_len],
            positions: Vec::new(),
        }
    }
}

#[inline]
fn add_bias_inplace(dst: &mut [f32], bias: &[f32]) {
    debug_assert_eq!(dst.len(), bias.len());
    for (d, &b) in dst.iter_mut().zip(bias.iter()) {
        *d += b;
    }
}

/// In-place standard RMSNorm: `x_i = x_i / rms * weight_i` (Qwen3 per-head Q/K norm).
pub(crate) fn rms_norm_standard(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    debug_assert_eq!(n, weight.len());

    let sum_sq = dense_dot_dense_simd(x, x);
    let rms = (sum_sq / n as f32 + eps).sqrt();
    let inv_rms = 1.0 / rms;

    for (xi, &wi) in x.iter_mut().zip(weight.iter()) {
        *xi = *xi * inv_rms * wi;
    }
}

/// In-place RMSNorm with (1 + weight) scaling (Qwen3.5 per-head Q/K norm; shared with sparse_attention).
pub(crate) fn rms_norm_one_plus(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    debug_assert_eq!(n, weight.len());

    let sum_sq = dense_dot_dense_simd(x, x);
    let rms = (sum_sq / n as f32 + eps).sqrt();
    let inv_rms = 1.0 / rms;

    for (xi, &wi) in x.iter_mut().zip(weight.iter()) {
        *xi = *xi * inv_rms * (1.0 + wi);
    }
}

#[inline]
fn apply_qk_norm_head(x: &mut [f32], weight: &[f32], eps: f32, one_plus: bool) {
    if one_plus {
        rms_norm_one_plus(x, weight, eps);
    } else {
        rms_norm_standard(x, weight, eps);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// In-place softmax over a slice (shared with sparse_attention).
pub(crate) fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

#[cfg(test)]
mod tests {
    use super::super::kv_cache::KvCache;
    use super::*;

    #[test]
    fn test_softmax() {
        let mut x = vec![1.0, 2.0, 3.0];
        softmax_inplace(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(x[0] < x[1]);
        assert!(x[1] < x[2]);
    }

    #[test]
    fn entropy_uniform_approaches_ln_n() {
        let n = 8;
        let mut scores = vec![0.0f32; n];
        softmax_inplace(&mut scores);
        let mut h = 0.0f32;
        for &p in &scores {
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        let expected = (n as f32).ln();
        assert!(
            (h - expected).abs() < 1e-5,
            "entropy of uniform softmax = {h}, expected ln({n}) = {expected}"
        );
    }

    #[test]
    fn entropy_peaky_approaches_zero() {
        let mut scores = vec![0.0f32; 8];
        scores[3] = 50.0;
        softmax_inplace(&mut scores);
        let mut h = 0.0f32;
        for &p in &scores {
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        assert!(h < 1e-5, "entropy of peaky softmax = {h}, expected ≈ 0");
    }

    #[test]
    fn test_softmax_single() {
        let mut x = vec![5.0];
        softmax_inplace(&mut x);
        assert!((x[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_gqa_head_mapping() {
        let attn = Attention::new(16, 4, 2, 4);
        assert_eq!(attn.gqa_group_size, 2);
        let g = attn.gqa_group_size;
        let mappings: Vec<usize> = (0..4).map(|h| h / g).collect();
        assert_eq!(mappings, vec![0, 0, 1, 1]);
    }

    #[test]
    fn test_attention_output_finite() {
        let hidden_size = 16;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 4;

        let attn = Attention::new(hidden_size, num_heads, num_kv_heads, head_dim);
        let rope = RotaryEmbedding::new(head_dim, 32, 10000.0);
        let mut kv_cache = KvCache::new(num_kv_heads, 32, head_dim);

        let input = vec![0.1; hidden_size];
        let output = attn.forward(&input, 0, &rope, &mut kv_cache);

        assert_eq!(output.len(), hidden_size);
        assert!(output.iter().all(|x| x.is_finite()));
        assert_eq!(kv_cache.current_len(), 1);
    }

    #[test]
    fn test_causal_independence() {
        let hidden_size = 16;
        let num_heads = 2;
        let num_kv_heads = 2;
        let head_dim = 8;

        let attn = Attention::new(hidden_size, num_heads, num_kv_heads, head_dim);
        let rope = RotaryEmbedding::new(head_dim, 32, 10000.0);

        let mut kv1 = KvCache::new(num_kv_heads, 32, head_dim);
        let input0 = vec![0.1; hidden_size];
        let out0_alone = attn.forward(&input0, 0, &rope, &mut kv1);

        let mut kv2 = KvCache::new(num_kv_heads, 32, head_dim);
        let out0_with_next = attn.forward(&input0, 0, &rope, &mut kv2);

        for (a, b) in out0_alone.iter().zip(out0_with_next.iter()) {
            assert!((a - b).abs() < 1e-6, "Causal violation: {a} != {b}");
        }
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(100.0) > 0.999);
        assert!(sigmoid(-100.0) < 0.001);
    }

    #[test]
    fn test_rms_norm_one_plus() {
        let weight = vec![0.0; 4];
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let expected_rms = (7.5f32 + 1e-6).sqrt();
        let expected: Vec<f32> = [1.0, 2.0, 3.0, 4.0]
            .iter()
            .map(|&v| v / expected_rms)
            .collect();
        rms_norm_one_plus(&mut x, &weight, 1e-6);
        for (a, b) in x.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn test_rms_norm_standard_vs_one_plus() {
        let weight = vec![0.5, 1.5, 2.0, -0.5];
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let expected_rms = (7.5f32 + 1e-6).sqrt();

        let mut x_std = input.clone();
        rms_norm_standard(&mut x_std, &weight, 1e-6);
        for i in 0..4 {
            let expected = input[i] / expected_rms * weight[i];
            assert!((x_std[i] - expected).abs() < 1e-5, "std[{i}]: {} != {expected}", x_std[i]);
        }

        let mut x_op = input.clone();
        rms_norm_one_plus(&mut x_op, &weight, 1e-6);
        for i in 0..4 {
            let expected = input[i] / expected_rms * (1.0 + weight[i]);
            assert!((x_op[i] - expected).abs() < 1e-5, "one_plus[{i}]: {} != {expected}", x_op[i]);
            assert!((x_std[i] - x_op[i]).abs() > 0.1, "std and one_plus must differ");
        }
    }

    #[test]
    fn test_gated_attention_output_finite() {
        let hidden_size = 16;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 4;

        let attn = Attention::new_gated(hidden_size, num_heads, num_kv_heads, head_dim, 1e-6);
        let rope = RotaryEmbedding::new(head_dim, 32, 10000.0);
        let mut kv_cache = KvCache::new(num_kv_heads, 32, head_dim);

        let input = vec![0.1; hidden_size];
        let output = attn.forward(&input, 0, &rope, &mut kv_cache);

        assert_eq!(output.len(), hidden_size);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_kv_sparsity_exact_below_threshold_and_finds_needle_above() {
        let num_kv_heads = 1;
        let head_dim = 8;
        let seq_len = 80;
        let mut kv = KvCache::new(num_kv_heads, 128, head_dim);

        // Populate 80 positions: all keys near zero except a strong "needle" at pos 37
        // (inside middle block [32..48)), with distinctive value vector [42.0; 8].
        let q = vec![1.0f32; head_dim];
        let needle_pos = 37usize;
        for pos in 0..seq_len {
            let k = if pos == needle_pos {
                vec![5.0f32; head_dim]
            } else {
                vec![0.01f32 * ((pos % 5) as f32 - 2.0); head_dim]
            };
            let v = if pos == needle_pos {
                vec![42.0f32; head_dim]
            } else {
                vec![0.1f32; head_dim]
            };
            kv.append(&k, &v);
        }

        let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();
        let mut scores = Vec::new();
        let mut pos_buf = Vec::new();

        // 1. Exact match when seq_len < min_seq_len
        let cfg_inactive = KvSparsityConfig {
            enabled: true,
            min_seq_len: 128,
            sink_tokens: 4,
            window_tokens: 16,
            block_size: 16,
            top_k_blocks: 1,
            ..KvSparsityConfig::default()
        };
        let mut out_dense = vec![0.0f32; head_dim];
        let mut out_below = vec![0.0f32; head_dim];
        compute_head_attention_into(
            &q,
            &kv,
            0,
            seq_len,
            inv_sqrt_dk,
            None,
            &mut scores,
            &mut pos_buf,
            &mut out_dense,
            None,
        );
        compute_head_attention_into(
            &q,
            &kv,
            0,
            seq_len,
            inv_sqrt_dk,
            Some(&cfg_inactive),
            &mut scores,
            &mut pos_buf,
            &mut out_below,
            None,
        );
        for d in 0..head_dim {
            assert!(
                (out_dense[d] - out_below[d]).abs() < 1e-6,
                "below threshold must be exact: {} vs {}",
                out_dense[d],
                out_below[d]
            );
        }

        // 2. Active KV sparsity: keeps sink [0..4], 1 top middle block (must pick needle block!),
        //    and window [64..80]. Output must match dense needle value closely.
        let cfg_active = KvSparsityConfig {
            enabled: true,
            min_seq_len: 64,
            sink_tokens: 4,
            window_tokens: 16,
            block_size: 16,
            top_k_blocks: 1,
            ..KvSparsityConfig::default()
        };
        let mut out_sparse = vec![0.0f32; head_dim];
        compute_head_attention_into(
            &q,
            &kv,
            0,
            seq_len,
            inv_sqrt_dk,
            Some(&cfg_active),
            &mut scores,
            &mut pos_buf,
            &mut out_sparse,
            None,
        );
        assert!(
            pos_buf.contains(&needle_pos),
            "Quest block selection must include needle at pos {needle_pos}, got {:?}",
            pos_buf
        );
        // Sinks and window must be preserved.
        for s in 0..4 {
            assert!(pos_buf.contains(&s));
        }
        for w in (seq_len - 16)..seq_len {
            assert!(pos_buf.contains(&w));
        }
        // Selected set is strictly smaller than full seq_len.
        assert!(pos_buf.len() < seq_len);
        // Because needle dominates softmax, sparse output should be nearly identical to dense.
        for d in 0..head_dim {
            assert!(
                (out_dense[d] - out_sparse[d]).abs() < 0.05,
                "dim {d}: dense={} sparse={}",
                out_dense[d],
                out_sparse[d]
            );
        }
    }

    #[test]
    fn test_attention_batch_matches_sequential() {
        let (hidden_size, num_heads, num_kv_heads, head_dim) = (16, 4, 2, 4);
        let mut attn = Attention::new(hidden_size, num_heads, num_kv_heads, head_dim);
        for r in 0..attn.q_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size).map(|c| ((r * 3 + c) as f32 * 0.1).sin() * 0.2).collect();
            attn.q_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.k_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size).map(|c| ((r * 5 + c) as f32 * 0.1).cos() * 0.2).collect();
            attn.k_proj.weights.set_weights(r, &row);
            attn.v_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.o_proj.out_features() {
            let row: Vec<f32> = (0..attn.o_proj.in_features()).map(|c| ((r + c * 2) as f32 * 0.1).sin() * 0.2).collect();
            attn.o_proj.weights.set_weights(r, &row);
        }

        let rope = RotaryEmbedding::new(head_dim, 32, 10000.0);
        let seq_len = 6;
        let inputs: Vec<f32> = (0..seq_len * hidden_size)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();

        let mut kv_seq = KvCache::new(num_kv_heads, 32, head_dim);
        let mut seq_out = vec![0.0f32; seq_len * hidden_size];
        for t in 0..seq_len {
            attn.forward_into(
                &inputs[t * hidden_size..(t + 1) * hidden_size],
                t,
                &rope,
                &mut kv_seq,
                &mut seq_out[t * hidden_size..(t + 1) * hidden_size],
            );
        }

        let mut kv_batch = KvCache::new(num_kv_heads, 32, head_dim);
        let mut batch_out = vec![0.0f32; seq_len * hidden_size];
        attn.forward_batch_into(&inputs, seq_len, 0, &rope, &mut kv_batch, &mut batch_out, None);

        for i in 0..seq_out.len() {
            assert!(
                (seq_out[i] - batch_out[i]).abs() < 1e-4,
                "idx {i}: seq={} batch={}",
                seq_out[i],
                batch_out[i]
            );
        }
    }

    #[test]
    fn test_tropical_kv_sparsity_high_cosine_and_preserves_sinks_window() {
        let num_kv_heads = 1;
        let head_dim = 16;
        let seq_len = 256;
        let sink_tokens = 4;
        let window_tokens = 32;
        let tropical_top_k = 24;
        let mut kv = KvCache::new(num_kv_heads, seq_len, head_dim);

        let mut seed = 0x7777_8888_9999_AAAAu64;
        let mut next = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };

        let q: Vec<f32> = (0..head_dim).map(|_| next() * 0.8 + 0.15).collect();
        let spiked_positions = [29usize, 107, 183];
        let anti_positions = [55usize, 141];

        for pos in 0..seq_len {
            let mut k: Vec<f32> = (0..head_dim).map(|_| next() * 0.25).collect();
            let mut v: Vec<f32> = (0..head_dim).map(|_| next() * 0.2).collect();
            if spiked_positions.contains(&pos) {
                for d in 0..head_dim {
                    k[d] = q[d] * 5.0;
                    v[d] = 10.0 * (((pos + d) as f32 * 0.37).sin());
                }
            } else if anti_positions.contains(&pos) {
                for d in 0..head_dim {
                    k[d] = -q[d] * 5.0;
                    v[d] = -20.0;
                }
            }
            kv.append(&k, &v);
        }

        let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();
        let mut scores = Vec::new();
        let mut pos_buf = Vec::new();

        let mut out_dense = vec![0.0f32; head_dim];
        compute_head_attention_into(
            &q,
            &kv,
            0,
            seq_len,
            inv_sqrt_dk,
            None,
            &mut scores,
            &mut pos_buf,
            &mut out_dense,
            None,
        );

        let cfg = KvSparsityConfig {
            enabled: true,
            min_seq_len: 64,
            sink_tokens,
            window_tokens,
            block_size: 16,
            top_k_blocks: 4,
            tropical_candidates: true,
            tropical_top_k,
        };
        assert_eq!(cfg.effective_tropical_top_k(), tropical_top_k);
        assert_eq!(
            KvSparsityConfig {
                tropical_top_k: 0,
                ..cfg
            }
            .effective_tropical_top_k(),
            64
        );

        let mut out_tropical = vec![0.0f32; head_dim];
        compute_head_attention_into(
            &q,
            &kv,
            0,
            seq_len,
            inv_sqrt_dk,
            Some(&cfg),
            &mut scores,
            &mut pos_buf,
            &mut out_tropical,
            None,
        );

        // Must preserve all sinks [0..4), all recent window [224..256), and all spiked middle keys.
        assert_eq!(pos_buf.len(), sink_tokens + tropical_top_k + window_tokens);
        for w in pos_buf.windows(2) {
            assert!(w[0] < w[1], "pos_buf must be strictly sorted ascending: {:?}", pos_buf);
        }
        for s in 0..sink_tokens {
            assert!(pos_buf.contains(&s), "missing sink position {s}");
        }
        for w in (seq_len - window_tokens)..seq_len {
            assert!(pos_buf.contains(&w), "missing recent window position {w}");
        }
        for &sp in &spiked_positions {
            assert!(
                pos_buf.contains(&sp),
                "Tropical KV routing missed spiked key at pos {sp}"
            );
        }
        for &ap in &anti_positions {
            assert!(
                !pos_buf.contains(&ap),
                "Tropical KV routing selected anti-aligned key at pos {ap}"
            );
        }

        let cos = crate::similarity::cosine_similarity(&out_dense, &out_tropical).unwrap();
        assert!(
            cos > 0.98,
            "Tropical KV attention cosine similarity too low: {cos:.5}"
        );
    }

    #[test]
    fn test_tropical_kv_batch_prefill_matches_sequential() {
        let (hidden_size, num_heads, num_kv_heads, head_dim) = (16, 4, 2, 4);
        let mut attn = Attention::new(hidden_size, num_heads, num_kv_heads, head_dim);
        for r in 0..attn.q_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size)
                .map(|c| ((r * 3 + c) as f32 * 0.11).sin() * 0.25)
                .collect();
            attn.q_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.k_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size)
                .map(|c| ((r * 5 + c) as f32 * 0.13).cos() * 0.25)
                .collect();
            attn.k_proj.weights.set_weights(r, &row);
            attn.v_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.o_proj.out_features() {
            let row: Vec<f32> = (0..attn.o_proj.in_features())
                .map(|c| ((r + c * 2) as f32 * 0.09).sin() * 0.25)
                .collect();
            attn.o_proj.weights.set_weights(r, &row);
        }

        let seq_len = 80;
        let rope = RotaryEmbedding::new(head_dim, 128, 10000.0);
        let inputs: Vec<f32> = (0..seq_len * hidden_size)
            .map(|i| ((i as f32) * 0.17).sin() + 0.1 * ((i as f32) * 0.03).cos())
            .collect();

        let cfg = KvSparsityConfig {
            enabled: true,
            min_seq_len: 32,
            sink_tokens: 4,
            window_tokens: 12,
            block_size: 8,
            top_k_blocks: 2,
            tropical_candidates: true,
            tropical_top_k: 10,
        };

        let mut kv_seq = KvCache::new(num_kv_heads, 128, head_dim);
        let mut seq_out = vec![0.0f32; seq_len * hidden_size];
        for t in 0..seq_len {
            attn.forward_into_with_kv_sparsity(
                &inputs[t * hidden_size..(t + 1) * hidden_size],
                t,
                &rope,
                &mut kv_seq,
                &mut seq_out[t * hidden_size..(t + 1) * hidden_size],
                Some(&cfg),
            );
        }

        // Run batched prefill in two chunks: chunk 1 crosses min_seq_len, chunk 2 is fully active.
        let mut kv_batch = KvCache::new(num_kv_heads, 128, head_dim);
        let mut batch_out = vec![0.0f32; seq_len * hidden_size];
        attn.forward_batch_into(
            &inputs[..48 * hidden_size],
            48,
            0,
            &rope,
            &mut kv_batch,
            &mut batch_out[..48 * hidden_size],
            Some(&cfg),
        );
        attn.forward_batch_into(
            &inputs[48 * hidden_size..],
            seq_len - 48,
            48,
            &rope,
            &mut kv_batch,
            &mut batch_out[48 * hidden_size..],
            Some(&cfg),
        );

        for i in 0..seq_out.len() {
            assert!(
                (seq_out[i] - batch_out[i]).abs() < 1e-4,
                "tropical batch mismatch at idx {i}: seq={} batch={}",
                seq_out[i],
                batch_out[i]
            );
        }
    }

    #[test]
    fn test_attention_qkv_and_o_bias_buffered_and_batch_parity() {
        let (hidden_size, num_heads, num_kv_heads, head_dim) = (16, 4, 2, 4);
        let mut attn = Attention::new(hidden_size, num_heads, num_kv_heads, head_dim);
        for r in 0..attn.q_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size)
                .map(|c| ((r * 3 + c) as f32 * 0.1).sin() * 0.2)
                .collect();
            attn.q_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.k_proj.out_features() {
            let row: Vec<f32> = (0..hidden_size)
                .map(|c| ((r * 5 + c) as f32 * 0.1).cos() * 0.2)
                .collect();
            attn.k_proj.weights.set_weights(r, &row);
            attn.v_proj.weights.set_weights(r, &row);
        }
        for r in 0..attn.o_proj.out_features() {
            let row: Vec<f32> = (0..attn.o_proj.in_features())
                .map(|c| ((r + c * 2) as f32 * 0.1).sin() * 0.2)
                .collect();
            attn.o_proj.weights.set_weights(r, &row);
        }
        attn.q_bias = Some((0..num_heads * head_dim).map(|i| (i as f32 * 0.19).sin() * 0.3).collect());
        attn.k_bias = Some((0..num_kv_heads * head_dim).map(|i| (i as f32 * 0.23).cos() * 0.3).collect());
        attn.v_bias = Some((0..num_kv_heads * head_dim).map(|i| (i as f32 * 0.17).sin() * 0.4).collect());
        attn.o_bias = Some((0..hidden_size).map(|i| (i as f32 * 0.29).cos() * 0.25).collect());

        let rope = RotaryEmbedding::new(head_dim, 32, 10000.0);
        let seq_len = 6;
        let inputs: Vec<f32> = (0..seq_len * hidden_size)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();

        let mut kv_seq = KvCache::new(num_kv_heads, 32, head_dim);
        let mut seq_out = vec![0.0f32; seq_len * hidden_size];
        for t in 0..seq_len {
            attn.forward_into(
                &inputs[t * hidden_size..(t + 1) * hidden_size],
                t,
                &rope,
                &mut kv_seq,
                &mut seq_out[t * hidden_size..(t + 1) * hidden_size],
            );
        }

        let mut kv_buf = KvCache::new(num_kv_heads, 32, head_dim);
        let mut buf_out = vec![0.0f32; seq_len * hidden_size];
        let mut scratch = AttentionScratch::new(num_heads, num_kv_heads, head_dim, 32, false);
        for t in 0..seq_len {
            attn.forward_into_buffered(
                &inputs[t * hidden_size..(t + 1) * hidden_size],
                t,
                &rope,
                &mut kv_buf,
                &mut buf_out[t * hidden_size..(t + 1) * hidden_size],
                &mut scratch,
            );
        }

        let mut kv_batch = KvCache::new(num_kv_heads, 32, head_dim);
        let mut batch_out = vec![0.0f32; seq_len * hidden_size];
        attn.forward_batch_into(&inputs, seq_len, 0, &rope, &mut kv_batch, &mut batch_out, None);

        for i in 0..seq_out.len() {
            assert!(
                (seq_out[i] - buf_out[i]).abs() < 1e-6,
                "buffered mismatch at {i}: seq={} buf={}",
                seq_out[i],
                buf_out[i]
            );
            assert!(
                (seq_out[i] - batch_out[i]).abs() < 1e-4,
                "batch mismatch at {i}: seq={} batch={}",
                seq_out[i],
                batch_out[i]
            );
        }
    }
}
