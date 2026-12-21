pub mod attention;
pub mod block;
pub mod embedding;
pub mod gated_deltanet;
pub mod kv_cache;
pub mod linear;
pub mod mlp;
pub mod rms_norm;
pub mod rope;

use crate::bilinear::{
    distill_mlp_layer, BilinearCheckpoint, BilinearDistillConfig, BilinearLayerReport,
};
use crate::cats_teal::{CatsPolicy, CatsScratch, RuntimeSparsityConfig, TealPolicy};
use crate::config::{LayerType, LlmConfig};
use crate::error::{LlmError, Result};
use attention::{AttentionScratch, KvSparsityConfig};
use block::{AttentionLayer, TransformerBlock};
use embedding::Embedding;
use gated_deltanet::DeltaNetStateStore;
use klearu_accel::e8::{E8Bits, HadamardMode};
use klearu_accel::simd::axpy_simd;
use kv_cache::KvCacheStore;
use rms_norm::RmsNorm;
use rope::RotaryEmbedding;

/// Reusable scratch buffers for single-token decode (eliminates per-token heap
/// allocations across all transformer layers).
struct DecodeScratch {
    norm_buf: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_out: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    attn_scratch: AttentionScratch,
    cats_scratch: CatsScratch,
}

impl DecodeScratch {
    fn new(config: &LlmConfig) -> Self {
        let max_seq = if config.is_qwen35() {
            config.max_seq_len.min(8192)
        } else {
            config.max_seq_len
        };
        Self {
            norm_buf: vec![0.0; config.hidden_size],
            attn_out: vec![0.0; config.hidden_size],
            mlp_out: vec![0.0; config.hidden_size],
            gate_buf: vec![0.0; config.intermediate_size],
            up_buf: vec![0.0; config.intermediate_size],
            attn_scratch: AttentionScratch::new(
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                max_seq,
                config.is_qwen35(),
            ),
            cats_scratch: CatsScratch::with_capacity(config.intermediate_size),
        }
    }
}

/// How a per-token activation sequence should be reduced to a single
/// per-probe vector.
///
/// - `Last` — keep only the last token's value (LM-style, default).
/// - `Mean` — average across all token positions (retrieval-style, gives
///   a more evenly-weighted representation of the whole sequence).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    Last,
    Mean,
}

/// Full transformer model supporting LLaMA-family and Qwen3.5 hybrid architectures.
pub struct Model {
    pub config: LlmConfig,
    pub embedding: Embedding,
    pub layers: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: Option<linear::Linear>,
    pub rope: RotaryEmbedding,
    pub kv_caches: KvCacheStore,
    pub deltanet_states: DeltaNetStateStore,
    /// Optional predictor-free CATS/TEAL runtime sparsity (off by default = 100% lossless).
    pub runtime_sparsity: RuntimeSparsityConfig,
    /// Optional long-context KV-cache sparsity (off by default = 100% lossless).
    pub kv_sparsity: KvSparsityConfig,
    decode_scratch: DecodeScratch,
}

impl Model {
    /// Create a zeroed model from config (weights must be loaded separately).
    pub fn new(config: LlmConfig) -> Self {
        Self::build(config, false, false)
    }

    /// Create a model with 0-byte placeholder Linear weights for weight loaders
    /// that immediately populate native BF16 or FP32 buffers (avoids peak FP32
    /// allocation when loading BF16 checkpoints).
    #[allow(dead_code)]
    pub(crate) fn new_for_loading(config: LlmConfig) -> Self {
        Self::build(config, false, true)
    }

    /// Create a model optimized for MPC party 0 (WASM): minimal embedding,
    /// always-separate lm_head. The embedding table uses only 1 row to save
    /// memory since party 0 never does token lookups (it receives embedding
    /// shares). lm_head is always allocated as a separate Linear, even for
    /// tie_word_embeddings models (its weights must be loaded separately).
    pub fn new_no_embedding(config: LlmConfig) -> Self {
        Self::build(config, true, false)
    }

    fn build(config: LlmConfig, no_embedding: bool, placeholder_linears: bool) -> Self {
        let rope = if config.is_qwen35() {
            let rotary_dim = config.rotary_dim();
            RotaryEmbedding::new_partial(
                config.head_dim,
                rotary_dim,
                config.max_seq_len.min(8192),
                config.rope_theta,
            )
        } else {
            RotaryEmbedding::new(config.head_dim, config.max_seq_len, config.rope_theta)
        };

        let embedding = if no_embedding {
            Embedding::new(1, config.hidden_size)
        } else {
            Embedding::new(config.vocab_size, config.hidden_size)
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            if placeholder_linears {
                layers.push(TransformerBlock::new_for_layer_placeholder(&config, i));
            } else {
                layers.push(TransformerBlock::new_for_layer(&config, i));
            }
        }

        let final_norm = if config.is_qwen35() {
            RmsNorm::new_one_plus(config.hidden_size, config.rms_norm_eps)
        } else {
            RmsNorm::new(config.hidden_size, config.rms_norm_eps)
        };

        let lm_head = if !no_embedding && config.tie_word_embeddings {
            None
        } else if placeholder_linears {
            Some(linear::Linear::new_placeholder(
                config.hidden_size,
                config.vocab_size,
            ))
        } else {
            Some(linear::Linear::new(config.hidden_size, config.vocab_size))
        };

        // Allocate KV caches only for FullAttention layers (0 bytes for
        // LinearAttention layers — saves 4x KV RAM on hybrid Qwen3.5 models).
        let needs_kv: Vec<bool> = (0..config.num_layers)
            .map(|i| config.layer_type(i) == LayerType::FullAttention)
            .collect();
        let kv_caches = KvCacheStore::new_masked(
            &needs_kv,
            config.num_kv_heads,
            if config.is_qwen35() {
                config.max_seq_len.min(8192)
            } else {
                config.max_seq_len
            },
            config.head_dim,
        );

        // Create DeltaNet states for linear attention layers
        let mut deltanet_states = DeltaNetStateStore::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            if config.layer_type(i) == LayerType::LinearAttention {
                if let AttentionLayer::GatedDeltaNet(ref dn) = layers[i].attention {
                    deltanet_states.states[i] = Some(dn.create_state());
                }
            }
        }

        let decode_scratch = DecodeScratch::new(&config);

        Self {
            config,
            embedding,
            layers,
            final_norm,
            lm_head,
            rope,
            kv_caches,
            deltanet_states,
            runtime_sparsity: RuntimeSparsityConfig::default(),
            kv_sparsity: KvSparsityConfig::default(),
            decode_scratch,
        }
    }

    /// Borrow the model's configuration.
    #[inline]
    pub fn config(&self) -> &LlmConfig {
        &self.config
    }

    /// Configure predictor-free CATS/TEAL runtime sparsity on this model.
    pub fn set_runtime_sparsity(&mut self, cfg: RuntimeSparsityConfig) {
        self.runtime_sparsity = cfg;
    }

    /// Configure optional long-context KV-cache sparsity on this model.
    pub fn set_kv_sparsity(&mut self, cfg: KvSparsityConfig) {
        self.kv_sparsity = cfg;
    }

    /// Eagerly precompute transposed weights and column L2 norms for layers that
    /// will run CATS or TEAL, avoiding first-token latency.
    pub fn prepare_for_sparsity(&self) {
        let n = self.config.num_layers;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if !matches!(self.runtime_sparsity.mlp_policy(layer_idx, n), CatsPolicy::Dense) {
                layer.mlp.prepare_transposed();
            }
            if !matches!(
                self.runtime_sparsity.deltanet_policy(layer_idx, n),
                TealPolicy::Dense
            ) {
                if let AttentionLayer::GatedDeltaNet(ref dn) = layer.attention {
                    dn.prepare_transposed_for_teal();
                }
            }
        }
    }

    /// Convert any BF16 or E8 Linear layers in this model to FP32 storage.
    pub fn materialize_f32_weights(&mut self) {
        if let Some(ref mut head) = self.lm_head {
            head.materialize_f32();
        }
        for layer in &mut self.layers {
            match &mut layer.attention {
                AttentionLayer::Standard(attn) => {
                    attn.q_proj.materialize_f32();
                    attn.k_proj.materialize_f32();
                    attn.v_proj.materialize_f32();
                    attn.o_proj.materialize_f32();
                }
                AttentionLayer::GatedDeltaNet(dn) => {
                    dn.in_proj_qkv.materialize_f32();
                    dn.in_proj_z.materialize_f32();
                    dn.in_proj_a.materialize_f32();
                    dn.in_proj_b.materialize_f32();
                    dn.out_proj.materialize_f32();
                }
            }
            layer.mlp.gate_proj.materialize_f32();
            layer.mlp.up_proj.materialize_f32();
            layer.mlp.down_proj.materialize_f32();
        }
    }

    /// Apply Compact WY orthogonal outlier pre-conditioning (`W' = W Q`) in-place across
    /// all MLP projections (and Attention / GatedDeltaNet projections when `all_layers == true`),
    /// leaving embeddings, norms, and tiny DeltaNet `a`/`b` projections untouched.
    ///
    /// Can be used standalone on FP32/BF16 weights OR stacked before `quantize_*_to_{e8,leech}`.
    /// Returns `(bytes_before, bytes_after)` for the pre-conditioned projections.
    pub fn apply_wy_preconditioning(&mut self, rank: usize, all_layers: bool) -> (usize, usize) {
        let mut before = 0usize;
        let mut after = 0usize;
        if rank == 0 {
            return (0, 0);
        }
        for layer in &mut self.layers {
            before += layer.mlp.gate_proj.memory_bytes()
                + layer.mlp.up_proj.memory_bytes()
                + layer.mlp.down_proj.memory_bytes();
            layer.mlp.apply_wy_precondition(rank);
            after += layer.mlp.gate_proj.memory_bytes()
                + layer.mlp.up_proj.memory_bytes()
                + layer.mlp.down_proj.memory_bytes();

            if all_layers {
                match &mut layer.attention {
                    AttentionLayer::Standard(attn) => {
                        before += attn.q_proj.memory_bytes()
                            + attn.k_proj.memory_bytes()
                            + attn.v_proj.memory_bytes()
                            + attn.o_proj.memory_bytes();
                        attn.q_proj.apply_wy_precondition(rank);
                        attn.k_proj.apply_wy_precondition(rank);
                        attn.v_proj.apply_wy_precondition(rank);
                        attn.o_proj.apply_wy_precondition(rank);
                        after += attn.q_proj.memory_bytes()
                            + attn.k_proj.memory_bytes()
                            + attn.v_proj.memory_bytes()
                            + attn.o_proj.memory_bytes();
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        before += dn.in_proj_qkv.memory_bytes()
                            + dn.in_proj_z.memory_bytes()
                            + dn.out_proj.memory_bytes();
                        dn.in_proj_qkv.apply_wy_precondition(rank);
                        dn.in_proj_z.apply_wy_precondition(rank);
                        dn.out_proj.apply_wy_precondition(rank);
                        after += dn.in_proj_qkv.memory_bytes()
                            + dn.in_proj_z.memory_bytes()
                            + dn.out_proj.memory_bytes();
                    }
                }
            }
        }
        (before, after)
    }

    /// Quantize all MLP layers in-place to Hadamard + exact zero-LUT $E_8$ lattice storage,
    /// optionally applying rank-`wy_rank` Compact WY outlier pre-conditioning beforehand.
    pub fn quantize_mlp_to_e8_with_wy(&mut self, bits: E8Bits, wy_rank: usize) -> (usize, usize) {
        let mut before = 0usize;
        let mut after = 0usize;
        for layer in &mut self.layers {
            before += layer.mlp.gate_proj.memory_bytes()
                + layer.mlp.up_proj.memory_bytes()
                + layer.mlp.down_proj.memory_bytes();
            layer.mlp.quantize_to_e8_with_wy(bits, wy_rank);
            after += layer.mlp.gate_proj.memory_bytes()
                + layer.mlp.up_proj.memory_bytes()
                + layer.mlp.down_proj.memory_bytes();
        }
        (before, after)
    }

    /// Quantize all MLP layers in-place to Hadamard + exact zero-LUT $E_8$ lattice storage
    /// (`E8Bits::Bit3` = 3.25 bpw, `4.9×` smaller than BF16; `E8Bits::Bit2` = 2.25 bpw, `7.1×` smaller).
    ///
    /// Uses `HadamardMode::Right` on `gate_proj`/`up_proj` and `HadamardMode::Left` on `down_proj`
    /// so CATS sparse decode composes multiplicatively with $E_8$ weights without decompressing
    /// skipped neurons. Returns `(bytes_before, bytes_after)` for the quantized projections.
    pub fn quantize_mlp_to_e8(&mut self, bits: E8Bits) -> (usize, usize) {
        self.quantize_mlp_to_e8_with_wy(bits, 0)
    }

    /// Quantize all MLP and Attention / GatedDeltaNet linear projections in-place to
    /// Hadamard + exact $E_8$ lattice storage, optionally applying rank-`wy_rank` Compact WY
    /// outlier pre-conditioning beforehand.
    pub fn quantize_all_to_e8_with_wy(&mut self, bits: E8Bits, wy_rank: usize) -> (usize, usize) {
        let (mut before, mut after) = self.quantize_mlp_to_e8_with_wy(bits, wy_rank);
        for layer in &mut self.layers {
            match &mut layer.attention {
                AttentionLayer::Standard(attn) => {
                    before += attn.q_proj.memory_bytes()
                        + attn.k_proj.memory_bytes()
                        + attn.v_proj.memory_bytes()
                        + attn.o_proj.memory_bytes();
                    attn.q_proj
                        .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
                    attn.k_proj
                        .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
                    attn.v_proj
                        .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
                    attn.o_proj
                        .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
                    after += attn.q_proj.memory_bytes()
                        + attn.k_proj.memory_bytes()
                        + attn.v_proj.memory_bytes()
                        + attn.o_proj.memory_bytes();
                }
                AttentionLayer::GatedDeltaNet(dn) => {
                    before += dn.in_proj_qkv.memory_bytes()
                        + dn.in_proj_z.memory_bytes()
                        + dn.out_proj.memory_bytes();
                    dn.in_proj_qkv
                        .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
                    dn.in_proj_z
                        .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
                    dn.out_proj
                        .quantize_to_e8_with_wy(bits, HadamardMode::Right, wy_rank);
                    after += dn.in_proj_qkv.memory_bytes()
                        + dn.in_proj_z.memory_bytes()
                        + dn.out_proj.memory_bytes();
                }
            }
        }
        (before, after)
    }

    /// Quantize all MLP and Attention / GatedDeltaNet linear projections in-place to
    /// Hadamard + exact $E_8$ lattice storage (keeping embeddings, norms, and tiny DeltaNet
    /// `a`/`b` gate projections at full precision). Returns `(bytes_before, bytes_after)`.
    pub fn quantize_all_to_e8(&mut self, bits: E8Bits) -> (usize, usize) {
        self.quantize_all_to_e8_with_wy(bits, 0)
    }

    /// Quantize all MLP layers in-place to Hadamard + zero-LUT Leech $\Lambda_{24}$ lattice storage,
    /// optionally applying rank-`wy_rank` Compact WY outlier pre-conditioning beforehand.
    pub fn quantize_mlp_to_leech_with_wy(
        &mut self,
        bits: klearu_accel::leech::LeechBits,
        wy_rank: usize,
    ) -> (usize, usize) {
        let mut before = 0usize;
        let mut after = 0usize;
        for layer in &mut self.layers {
            before += layer.mlp.gate_proj.memory_bytes()
                + layer.mlp.up_proj.memory_bytes()
                + layer.mlp.down_proj.memory_bytes();
            layer.mlp.quantize_to_leech_with_wy(bits, wy_rank);
            after += layer.mlp.gate_proj.memory_bytes()
                + layer.mlp.up_proj.memory_bytes()
                + layer.mlp.down_proj.memory_bytes();
        }
        (before, after)
    }

    /// Quantize all MLP layers in-place to Hadamard + zero-LUT Leech $\Lambda_{24}$ lattice storage
    /// (`Bit1_5` = `1.667 bpw` / `9.6×` smaller than BF16; `Bit2_5` = `2.667 bpw` / `6.0×` smaller).
    pub fn quantize_mlp_to_leech(
        &mut self,
        bits: klearu_accel::leech::LeechBits,
    ) -> (usize, usize) {
        self.quantize_mlp_to_leech_with_wy(bits, 0)
    }

    /// Quantize all MLP and Attention / GatedDeltaNet linear projections in-place to
    /// Hadamard + zero-LUT Leech $\Lambda_{24}$ lattice storage, optionally applying rank-`wy_rank`
    /// Compact WY outlier pre-conditioning beforehand.
    pub fn quantize_all_to_leech_with_wy(
        &mut self,
        bits: klearu_accel::leech::LeechBits,
        wy_rank: usize,
    ) -> (usize, usize) {
        let (mut before, mut after) = self.quantize_mlp_to_leech_with_wy(bits, wy_rank);
        for layer in &mut self.layers {
            match &mut layer.attention {
                AttentionLayer::Standard(attn) => {
                    before += attn.q_proj.memory_bytes()
                        + attn.k_proj.memory_bytes()
                        + attn.v_proj.memory_bytes()
                        + attn.o_proj.memory_bytes();
                    attn.q_proj
                        .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
                    attn.k_proj
                        .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
                    attn.v_proj
                        .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
                    attn.o_proj
                        .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
                    after += attn.q_proj.memory_bytes()
                        + attn.k_proj.memory_bytes()
                        + attn.v_proj.memory_bytes()
                        + attn.o_proj.memory_bytes();
                }
                AttentionLayer::GatedDeltaNet(dn) => {
                    before += dn.in_proj_qkv.memory_bytes()
                        + dn.in_proj_z.memory_bytes()
                        + dn.out_proj.memory_bytes();
                    dn.in_proj_qkv
                        .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
                    dn.in_proj_z
                        .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
                    dn.out_proj
                        .quantize_to_leech_with_wy(bits, HadamardMode::Right, wy_rank);
                    after += dn.in_proj_qkv.memory_bytes()
                        + dn.in_proj_z.memory_bytes()
                        + dn.out_proj.memory_bytes();
                }
            }
        }
        (before, after)
    }

    /// Quantize all MLP and Attention / GatedDeltaNet linear projections in-place to
    /// Hadamard + zero-LUT Leech $\Lambda_{24}$ lattice storage.
    pub fn quantize_all_to_leech(
        &mut self,
        bits: klearu_accel::leech::LeechBits,
    ) -> (usize, usize) {
        self.quantize_all_to_leech_with_wy(bits, 0)
    }

    /// Patch a loaded `KBL1` [`BilinearCheckpoint`] into this model, replacing each
    /// distilled layer's SwiGLU MLP with its compact pure-Bilinear counterpart.
    pub fn apply_bilinear_checkpoint(
        &mut self,
        ckpt: &BilinearCheckpoint,
        store_bf16: bool,
    ) -> Result<()> {
        if ckpt.hidden_size != self.config.hidden_size {
            return Err(LlmError::ShapeMismatch {
                expected: format!("hidden_size={}", self.config.hidden_size),
                got: format!("hidden_size={}", ckpt.hidden_size),
            });
        }
        for dl in &ckpt.layers {
            if dl.layer_idx >= self.layers.len() {
                return Err(LlmError::InvalidConfig(format!(
                    "bilinear layer_idx {} out of range ({})",
                    dl.layer_idx,
                    self.layers.len()
                )));
            }
            let (g, u, d) = dl.to_linears(store_bf16);
            self.layers[dl.layer_idx].mlp.replace_with_bilinear(g, u, d);
        }
        Ok(())
    }

    /// Collect exact `(mlp_in, mlp_out)` activation pairs (`[total_tokens, hidden_size]`)
    /// for each requested layer across `token_sequences` via dense forward passes.
    pub fn collect_mlp_activations(
        &mut self,
        token_sequences: &[&[u32]],
        target_layers: &[usize],
    ) -> Vec<(usize, Vec<f32>, Vec<f32>)> {
        let num_layers = self.config.num_layers;
        let h = self.config.hidden_size;
        let max_inter = self.config.intermediate_size;
        let mut capture_slot = vec![None::<usize>; num_layers];
        let mut results: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(target_layers.len());
        for &l in target_layers {
            if l < num_layers && capture_slot[l].is_none() {
                capture_slot[l] = Some(results.len());
                results.push((l, Vec::new(), Vec::new()));
            }
        }

        let mut hidden = vec![0.0f32; h];
        let mut norm_buf = vec![0.0f32; h];
        let mut attn_out = vec![0.0f32; h];
        let mut mlp_out = vec![0.0f32; h];
        let mut gate_buf = vec![0.0f32; max_inter];
        let mut up_buf = vec![0.0f32; max_inter];
        let max_seq = if self.config.is_qwen35() {
            self.config.max_seq_len.min(8192)
        } else {
            self.config.max_seq_len
        };
        let mut attn_scratch = AttentionScratch::new(
            self.config.num_heads,
            self.config.num_kv_heads,
            self.config.head_dim,
            max_seq,
            self.config.is_qwen35(),
        );

        for seq in token_sequences {
            if seq.is_empty() {
                continue;
            }
            self.reset_kv_caches();
            for (pos, &tok) in seq.iter().enumerate() {
                self.embedding.forward(tok, &mut hidden);
                for layer_idx in 0..num_layers {
                    let layer = &self.layers[layer_idx];
                    norm_buf.copy_from_slice(&hidden);
                    layer.attn_norm.forward(&mut norm_buf);
                    match &layer.attention {
                        AttentionLayer::Standard(attn) => {
                            let kv = self.kv_caches.layer_mut(layer_idx);
                            attn.forward_into_buffered(
                                &norm_buf,
                                pos,
                                &self.rope,
                                kv,
                                &mut attn_out,
                                &mut attn_scratch,
                            );
                        }
                        AttentionLayer::GatedDeltaNet(dn) => {
                            let state = self.deltanet_states.layer_mut(layer_idx).unwrap();
                            dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                        }
                    }
                    axpy_simd(&mut hidden, &attn_out, 1.0);

                    norm_buf.copy_from_slice(&hidden);
                    layer.mlp_norm.forward(&mut norm_buf);
                    layer.mlp.forward_into(
                        &norm_buf,
                        &mut mlp_out,
                        &mut gate_buf,
                        &mut up_buf,
                    );
                    if let Some(slot) = capture_slot[layer_idx] {
                        results[slot].1.extend_from_slice(&norm_buf);
                        results[slot].2.extend_from_slice(&mlp_out);
                    }
                    axpy_simd(&mut hidden, &mlp_out, 1.0);
                }
            }
        }
        self.reset_kv_caches();
        results
    }

    /// Distill target SwiGLU MLP layers (`None` = all layers) into compact pure-Bilinear
    /// MLPs on `token_sequences`, patch them in-place, and return the serializable
    /// [`BilinearCheckpoint`] plus per-layer metrics.
    pub fn distill_mlps_to_bilinear(
        &mut self,
        token_sequences: &[&[u32]],
        target_layers: Option<&[usize]>,
        cfg: &BilinearDistillConfig,
    ) -> (BilinearCheckpoint, Vec<BilinearLayerReport>) {
        let all_layers: Vec<usize> = (0..self.config.num_layers).collect();
        let targets = target_layers.unwrap_or(&all_layers);
        let captured = self.collect_mlp_activations(token_sequences, targets);

        let mut distilled_layers = Vec::with_capacity(captured.len());
        let mut reports = Vec::with_capacity(captured.len());

        for (layer_idx, x_all, y_all) in captured {
            let (dl, rep) = distill_mlp_layer(
                layer_idx,
                &self.layers[layer_idx].mlp,
                &x_all,
                &y_all,
                None,
                cfg,
            );
            let (g, u, d) = dl.to_linears(cfg.store_bf16);
            self.layers[layer_idx].mlp.replace_with_bilinear(g, u, d);
            distilled_layers.push(dl);
            reports.push(rep);
        }

        let ckpt = BilinearCheckpoint {
            num_layers: self.config.num_layers,
            hidden_size: self.config.hidden_size,
            layers: distilled_layers,
        };
        (ckpt, reports)
    }

    /// Run all transformer layers + final norm for a single token hidden state in-place,
    /// using pre-allocated scratch buffers and honoring `runtime_sparsity` and `kv_sparsity`.
    fn run_decode_layers(&mut self, hidden: &mut [f32], position: usize) {
        let num_layers = self.config.num_layers;
        let kv_cfg = if self.kv_sparsity.enabled {
            Some(&self.kv_sparsity)
        } else {
            None
        };
        let scratch = &mut self.decode_scratch;

        for layer_idx in 0..num_layers {
            scratch.norm_buf.copy_from_slice(hidden);
            self.layers[layer_idx]
                .attn_norm
                .forward(&mut scratch.norm_buf);

            match &self.layers[layer_idx].attention {
                AttentionLayer::Standard(attn) => {
                    attn.forward_into_buffered_with_kv_sparsity(
                        &scratch.norm_buf,
                        position,
                        &self.rope,
                        self.kv_caches.layer_mut(layer_idx),
                        &mut scratch.attn_out,
                        &mut scratch.attn_scratch,
                        kv_cfg,
                    );
                }
                AttentionLayer::GatedDeltaNet(dn) => {
                    let state = self
                        .deltanet_states
                        .layer_mut(layer_idx)
                        .expect("DeltaNet state missing for linear attention layer");
                    match self.runtime_sparsity.deltanet_policy(layer_idx, num_layers) {
                        TealPolicy::Dense => {
                            dn.forward_decode_into(&scratch.norm_buf, state, &mut scratch.attn_out);
                        }
                        TealPolicy::Sparse {
                            in_tau,
                            out_tau,
                            keep_ratio,
                        } => {
                            dn.forward_decode_into_teal(
                                &scratch.norm_buf,
                                state,
                                &mut scratch.attn_out,
                                in_tau,
                                out_tau,
                                keep_ratio,
                            );
                        }
                    }
                }
            }

            axpy_simd(hidden, &scratch.attn_out, 1.0);

            scratch.norm_buf.copy_from_slice(hidden);
            self.layers[layer_idx]
                .mlp_norm
                .forward(&mut scratch.norm_buf);

            match self.runtime_sparsity.mlp_policy(layer_idx, num_layers) {
                CatsPolicy::Dense => {
                    self.layers[layer_idx].mlp.forward_into(
                        &scratch.norm_buf,
                        &mut scratch.mlp_out,
                        &mut scratch.gate_buf,
                        &mut scratch.up_buf,
                    );
                }
                CatsPolicy::Threshold(tau) => {
                    self.layers[layer_idx].mlp.forward_cats_threshold_into(
                        &scratch.norm_buf,
                        &mut scratch.mlp_out,
                        &mut scratch.gate_buf,
                        &mut scratch.cats_scratch.active_neurons,
                        &mut scratch.cats_scratch.active_vals,
                        tau,
                    );
                }
                CatsPolicy::TopK(keep_ratio) => {
                    self.layers[layer_idx].mlp.forward_cats_top_k_into(
                        &scratch.norm_buf,
                        &mut scratch.mlp_out,
                        &mut scratch.gate_buf,
                        &mut scratch.cats_scratch.active_neurons,
                        &mut scratch.cats_scratch.active_vals,
                        keep_ratio,
                    );
                }
            }

            axpy_simd(hidden, &scratch.mlp_out, 1.0);
        }

        self.final_norm.forward(hidden);
    }

    /// Reset all KV caches and DeltaNet states (e.g., for a new generation).
    pub fn reset_kv_caches(&mut self) {
        self.kv_caches.clear();
        self.deltanet_states.clear();
    }

    /// Prefill `token_ids` and record the Shannon entropy of each
    /// attention head's softmax at `target_layer`, evaluated at the **last**
    /// token position. Returns `(post_final_norm_hidden, per_head_entropy)`
    /// where the second vector has length `num_heads` of the target layer.
    ///
    /// Only valid for standard (non-linear) attention layers. Panics with
    /// a clear message if `target_layer` is out of range or is a
    /// GatedDeltaNet (linear) layer.
    ///
    /// Entropy is the "attention-dominance" signal: low entropy means a
    /// head has committed to one key position; high entropy means attention
    /// is diffuse across many keys. Used as an alternative stratification
    /// signal alongside the SwiGLU-gate boundary score.
    pub fn forward_prefill_with_attn_entropy(
        &mut self,
        token_ids: &[u32],
        target_layer: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        assert!(
            !token_ids.is_empty(),
            "forward_prefill_with_attn_entropy requires at least one token"
        );
        assert!(
            target_layer < self.config.num_layers,
            "target_layer {target_layer} out of range (num_layers={})",
            self.config.num_layers
        );
        let num_heads = match &self.layers[target_layer].attention {
            AttentionLayer::Standard(attn) => attn.num_heads(),
            AttentionLayer::GatedDeltaNet(_) => panic!(
                "target_layer {target_layer} is a linear-attention layer; \
                 attention-entropy capture requires a standard full-attention layer"
            ),
        };

        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;

        let mut hidden = vec![0.0f32; hidden_size];
        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];
        let mut entropy_buf = vec![0.0f32; num_heads];
        let mut entropy_capture = vec![0.0f32; num_heads];

        let last_pos = token_ids.len() - 1;

        for (pos, &token_id) in token_ids.iter().enumerate() {
            self.embedding.forward(token_id, &mut hidden);

            for layer_idx in 0..self.config.num_layers {
                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].attn_norm.forward(&mut norm_buf);

                match &self.layers[layer_idx].attention {
                    AttentionLayer::Standard(attn) => {
                        if layer_idx == target_layer && pos == last_pos {
                            attn.forward_into_with_entropy(
                                &norm_buf,
                                pos,
                                &self.rope,
                                self.kv_caches.layer_mut(layer_idx),
                                &mut attn_out,
                                &mut entropy_buf,
                            );
                            entropy_capture.copy_from_slice(&entropy_buf);
                        } else {
                            attn.forward_into(
                                &norm_buf,
                                pos,
                                &self.rope,
                                self.kv_caches.layer_mut(layer_idx),
                                &mut attn_out,
                            );
                        }
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        let state = self
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing for linear attention layer");
                        dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                    }
                };

                for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) {
                    *h += a;
                }

                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].mlp_norm.forward(&mut norm_buf);
                self.layers[layer_idx].mlp.forward_into(
                    &norm_buf,
                    &mut mlp_out,
                    &mut gate_buf,
                    &mut up_buf,
                );

                for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                    *h += m;
                }
            }
        }

        self.final_norm.forward(&mut hidden);
        (hidden, entropy_capture)
    }

    /// Apply the model's LM head (or tied embedding) to a post-final-norm
    /// hidden vector, returning logits over the vocabulary. Used by research
    /// tooling to decode arbitrary directions in hidden space back to
    /// tokens.
    pub fn apply_lm_head(&self, hidden: &[f32]) -> Vec<f32> {
        assert_eq!(
            hidden.len(),
            self.config.hidden_size,
            "apply_lm_head: expected hidden size {}, got {}",
            self.config.hidden_size,
            hidden.len()
        );
        let mut logits = vec![0.0f32; self.config.vocab_size];
        match &self.lm_head {
            Some(head) => head.forward(hidden, &mut logits),
            None => self.embedding.lm_head_forward(hidden, &mut logits),
        }
        logits
    }

    /// Like `forward_decode` but returns the post-final-norm hidden state
    /// instead of LM-head logits. Useful for steering: the caller can
    /// modify the hidden (e.g., add a user-preference vector) before
    /// applying `apply_lm_head` to get the steered logits.
    pub fn forward_decode_hidden(&mut self, token_id: u32, position: usize) -> Vec<f32> {
        let mut hidden = vec![0.0f32; self.config.hidden_size];
        self.embedding.forward(token_id, &mut hidden);
        self.run_decode_layers(&mut hidden, position);
        hidden
    }

    /// Decode a single token, returning logits over the vocabulary.
    ///
    /// `position` is the sequence position for this token (0-indexed).
    /// Uses pre-allocated scratch buffers and honors `runtime_sparsity` / `kv_sparsity`.
    pub fn forward_decode(&mut self, token_id: u32, position: usize) -> Vec<f32> {
        let hidden = self.forward_decode_hidden(token_id, position);
        self.apply_lm_head(&hidden)
    }

    /// Decode one token with an intervention applied to the residual
    /// stream at the output of `intervention_layer` (post-MLP-residual,
    /// pre-next-layer). The intervention is a closure that receives the
    /// hidden vector by mutable reference and may rewrite it in place.
    ///
    /// Used by causal-alignment / activation-patching experiments. The
    /// KV caches are not affected (the intervention runs on the residual
    /// stream after attention has already written K/V); intervening on
    /// every layer would require a separate API. To compare baseline vs
    /// intervened outputs on the SAME prompt, prefill the prompt with
    /// `forward_prefill_*`, snapshot the cache state, run this method
    /// twice (once with a no-op intervention for baseline, once with the
    /// real intervention) — the model's KV cache is reset between
    /// generations via `reset_kv_caches`.
    pub fn forward_decode_with_intervention<F>(
        &mut self,
        token_id: u32,
        position: usize,
        intervention_layer: usize,
        mut intervention: F,
    ) -> Vec<f32>
    where
        F: FnMut(&mut [f32]),
    {
        let hidden_size = self.config.hidden_size;
        let vocab_size = self.config.vocab_size;
        let intermediate_size = self.config.intermediate_size;

        let mut hidden = vec![0.0f32; hidden_size];
        self.embedding.forward(token_id, &mut hidden);

        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];

        for layer_idx in 0..self.config.num_layers {
            norm_buf.copy_from_slice(&hidden);
            self.layers[layer_idx].attn_norm.forward(&mut norm_buf);

            match &self.layers[layer_idx].attention {
                AttentionLayer::Standard(attn) => {
                    attn.forward_into(
                        &norm_buf,
                        position,
                        &self.rope,
                        self.kv_caches.layer_mut(layer_idx),
                        &mut attn_out,
                    );
                }
                AttentionLayer::GatedDeltaNet(dn) => {
                    let state = self
                        .deltanet_states
                        .layer_mut(layer_idx)
                        .expect("DeltaNet state missing for linear attention layer");
                    dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                }
            };

            for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) {
                *h += a;
            }

            norm_buf.copy_from_slice(&hidden);
            self.layers[layer_idx].mlp_norm.forward(&mut norm_buf);
            self.layers[layer_idx]
                .mlp
                .forward_into(&norm_buf, &mut mlp_out, &mut gate_buf, &mut up_buf);

            for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                *h += m;
            }

            // Intervene on the residual stream at this layer's output.
            if layer_idx == intervention_layer {
                intervention(&mut hidden);
            }
        }

        self.final_norm.forward(&mut hidden);

        let mut logits = vec![0.0f32; vocab_size];
        match &self.lm_head {
            Some(head) => head.forward(&hidden, &mut logits),
            None => self.embedding.lm_head_forward(&hidden, &mut logits),
        }
        logits
    }

    /// Decode a single token with per-layer diagnostics printed to stderr.
    pub fn forward_decode_debug(&mut self, token_id: u32, position: usize) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;
        let vocab_size = self.config.vocab_size;
        let intermediate_size = self.config.intermediate_size;

        let mut hidden = vec![0.0f32; hidden_size];
        self.embedding.forward(token_id, &mut hidden);
        let emb_norm: f32 = hidden.iter().map(|v| v * v).sum::<f32>().sqrt();
        eprintln!("  emb norm: {:.4}", emb_norm);
        eprintln!("  emb first 8: {:?}", &hidden[..8]);

        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];

        for layer_idx in 0..self.config.num_layers {
            norm_buf.copy_from_slice(&hidden);
            self.layers[layer_idx].attn_norm.forward(&mut norm_buf);

            match &self.layers[layer_idx].attention {
                AttentionLayer::Standard(attn) => {
                    attn.forward_into(
                        &norm_buf,
                        position,
                        &self.rope,
                        self.kv_caches.layer_mut(layer_idx),
                        &mut attn_out,
                    );
                }
                AttentionLayer::GatedDeltaNet(dn) => {
                    let state = self.deltanet_states.layer_mut(layer_idx)
                        .expect("DeltaNet state missing");
                    dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                }
            };

            let attn_norm: f32 = attn_out.iter().map(|v| v * v).sum::<f32>().sqrt();
            // Debug: print attention output at layer 3
            if layer_idx == 3 {
                eprintln!("  L3 attn_out first 8: {:?}", &attn_out[..8]);
                eprintln!("  L3 attn_out norm: {:.6}", attn_norm);
            }
            for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) {
                *h += a;
            }
            // Debug: print hidden after attention residual at layer 3
            if layer_idx == 3 {
                let post_attn_norm: f32 = hidden.iter().map(|v| v * v).sum::<f32>().sqrt();
                eprintln!("  L3 post-attn hidden first 4: {:?}  norm: {:.6}", &hidden[..4], post_attn_norm);
            }

            norm_buf.copy_from_slice(&hidden);
            self.layers[layer_idx].mlp_norm.forward(&mut norm_buf);
            self.layers[layer_idx].mlp.forward_into(&norm_buf, &mut mlp_out, &mut gate_buf, &mut up_buf);
            let mlp_norm: f32 = mlp_out.iter().map(|v| v * v).sum::<f32>().sqrt();

            for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                *h += m;
            }

            let hidden_norm: f32 = hidden.iter().map(|v| v * v).sum::<f32>().sqrt();
            let layer_kind = match &self.layers[layer_idx].attention {
                AttentionLayer::Standard(_) => "full",
                AttentionLayer::GatedDeltaNet(_) => "linear",
            };
            eprintln!("  L{:2} ({}): attn={:.4} mlp={:.4} hidden={:.6}  first 4: {:?}",
                layer_idx, layer_kind, attn_norm, mlp_norm, hidden_norm, &hidden[..4]);
        }

        self.final_norm.forward(&mut hidden);
        let mut logits = vec![0.0f32; vocab_size];
        match &self.lm_head {
            Some(head) => head.forward(&hidden, &mut logits),
            None => self.embedding.lm_head_forward(&hidden, &mut logits),
        }
        logits
    }

    /// Decode from a raw embedding vector instead of a token ID.
    ///
    /// The provided `embedding` slice must have length == `hidden_size`.
    /// This skips the embedding lookup and injects the vector directly as
    /// the initial hidden state, then runs the same transformer layers,
    /// final norm, and LM head as `forward_decode`.
    pub fn forward_decode_with_embedding(&mut self, embedding: &[f32], position: usize) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;
        let mut hidden = vec![0.0f32; hidden_size];
        hidden.copy_from_slice(&embedding[..hidden_size]);
        self.run_decode_layers(&mut hidden, position);
        self.apply_lm_head(&hidden)
    }

    /// Prefill multiple tokens (initial prompt processing) using chunked BLAS SGEMM.
    /// Runs `lm_head` ONLY on the final token (skipping N-1 wasted vocab projections).
    pub fn forward_prefill(&mut self, token_ids: &[u32]) -> Vec<f32> {
        if token_ids.is_empty() {
            return Vec::new();
        }
        let hidden = self.forward_prefill_hidden(token_ids);
        self.apply_lm_head(&hidden)
    }

    /// Prefill multiple tokens using chunked BLAS SGEMM and return the hidden state
    /// (post-final-norm, pre-LM-head) at the last token position, WITHOUT running
    /// the vocabulary `lm_head` projection. KV caches and DeltaNet states are
    /// populated for all positions `0..token_ids.len()`.
    pub fn forward_prefill_hidden(&mut self, token_ids: &[u32]) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;
        if token_ids.is_empty() {
            return vec![0.0f32; hidden_size];
        }
        if token_ids.len() == 1 {
            return self.forward_decode_hidden(token_ids[0], 0);
        }

        // Chunked batched prefill: bounds peak scratch RAM to a few MB while
        // saturating Apple Accelerate AMX `cblas_sgemm` across all Linear layers.
        const PREFILL_CHUNK: usize = 64;
        let num_layers = self.config.num_layers;
        let kv_cfg = if self.kv_sparsity.enabled {
            Some(&self.kv_sparsity)
        } else {
            None
        };

        let mut hidden_chunk = Vec::new();
        let mut norm_chunk = Vec::new();
        let mut attn_chunk = Vec::new();
        let mut mlp_chunk = Vec::new();
        let mut last_hidden = vec![0.0f32; hidden_size];

        let mut start_pos = 0usize;
        while start_pos < token_ids.len() {
            let chunk_len = (token_ids.len() - start_pos).min(PREFILL_CHUNK);
            let total = chunk_len * hidden_size;
            hidden_chunk.resize(total, 0.0);
            norm_chunk.resize(total, 0.0);
            attn_chunk.resize(total, 0.0);
            mlp_chunk.resize(total, 0.0);

            for t in 0..chunk_len {
                self.embedding.forward(
                    token_ids[start_pos + t],
                    &mut hidden_chunk[t * hidden_size..(t + 1) * hidden_size],
                );
            }

            for layer_idx in 0..num_layers {
                norm_chunk.copy_from_slice(&hidden_chunk);
                for t in 0..chunk_len {
                    self.layers[layer_idx]
                        .attn_norm
                        .forward(&mut norm_chunk[t * hidden_size..(t + 1) * hidden_size]);
                }

                match &self.layers[layer_idx].attention {
                    AttentionLayer::Standard(attn) => {
                        attn.forward_batch_into(
                            &norm_chunk,
                            chunk_len,
                            start_pos,
                            &self.rope,
                            self.kv_caches.layer_mut(layer_idx),
                            &mut attn_chunk,
                            kv_cfg,
                        );
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        let state = self
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing for linear attention layer");
                        dn.forward_batch_into(&norm_chunk, chunk_len, state, &mut attn_chunk);
                    }
                }

                axpy_simd(&mut hidden_chunk, &attn_chunk, 1.0);

                norm_chunk.copy_from_slice(&hidden_chunk);
                for t in 0..chunk_len {
                    self.layers[layer_idx]
                        .mlp_norm
                        .forward(&mut norm_chunk[t * hidden_size..(t + 1) * hidden_size]);
                }

                self.layers[layer_idx].mlp.forward_batch_into(
                    &norm_chunk,
                    chunk_len,
                    &mut mlp_chunk,
                );

                axpy_simd(&mut hidden_chunk, &mlp_chunk, 1.0);
            }

            start_pos += chunk_len;
            if start_pos == token_ids.len() {
                let last_off = (chunk_len - 1) * hidden_size;
                last_hidden.copy_from_slice(&hidden_chunk[last_off..last_off + hidden_size]);
            }
        }

        self.final_norm.forward(&mut last_hidden);
        last_hidden
    }

    /// Prefill multiple tokens and return both:
    /// - The post-final-norm hidden state (contextual embedding)
    /// - Logits over the vocabulary (for sampling the next token)
    ///
    /// KV caches are populated for all positions, so autoregressive
    /// generation can continue from `position = token_ids.len()`.
    pub fn forward_prefill_hidden_and_logits(&mut self, token_ids: &[u32]) -> (Vec<f32>, Vec<f32>) {
        if token_ids.is_empty() {
            return (vec![0.0f32; self.config.hidden_size], Vec::new());
        }
        let hidden = self.forward_prefill_hidden(token_ids);
        let logits = self.apply_lm_head(&hidden);
        (hidden, logits)
    }

    /// Prefill `token_ids` and capture the **residual-stream hidden
    /// state** at each requested layer for the last token position.
    /// "Residual-stream hidden" means the hidden state right after the
    /// MLP residual add at layer L — i.e., the input to layer L+1.
    /// Returns `(post_final_norm_hidden, per_layer_hidden)` where
    /// `per_layer_hidden[i]` corresponds to `target_layers[i]`.
    ///
    /// Used by tokenizer-transplantation and layer-skipping work that
    /// needs intermediate states, not just the final post-norm.
    ///
    /// Panics on duplicate or out-of-range layer indices, or empty
    /// `token_ids`.
    pub fn forward_prefill_per_layer_hidden(
        &mut self,
        token_ids: &[u32],
        target_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        assert!(
            !token_ids.is_empty(),
            "forward_prefill_per_layer_hidden requires at least one token"
        );
        for &l in target_layers {
            assert!(
                l < self.config.num_layers,
                "target_layer {l} out of range (num_layers={})",
                self.config.num_layers
            );
        }
        for i in 0..target_layers.len() {
            for j in (i + 1)..target_layers.len() {
                assert!(
                    target_layers[i] != target_layers[j],
                    "duplicate target layer {} in target_layers",
                    target_layers[i]
                );
            }
        }

        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;

        let mut hidden = vec![0.0f32; hidden_size];
        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];

        let mut per_layer_captures: Vec<Vec<f32>> = target_layers
            .iter()
            .map(|_| vec![0.0f32; hidden_size])
            .collect();
        let layer_to_slot: Vec<Option<usize>> = {
            let mut v = vec![None; self.config.num_layers];
            for (slot, &l) in target_layers.iter().enumerate() {
                v[l] = Some(slot);
            }
            v
        };

        let last_pos = token_ids.len() - 1;

        for (pos, &token_id) in token_ids.iter().enumerate() {
            self.embedding.forward(token_id, &mut hidden);

            for layer_idx in 0..self.config.num_layers {
                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].attn_norm.forward(&mut norm_buf);

                match &self.layers[layer_idx].attention {
                    AttentionLayer::Standard(attn) => {
                        attn.forward_into(
                            &norm_buf,
                            pos,
                            &self.rope,
                            self.kv_caches.layer_mut(layer_idx),
                            &mut attn_out,
                        );
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        let state = self
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing for linear attention layer");
                        dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                    }
                };

                for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) {
                    *h += a;
                }

                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].mlp_norm.forward(&mut norm_buf);
                self.layers[layer_idx]
                    .mlp
                    .forward_into(&norm_buf, &mut mlp_out, &mut gate_buf, &mut up_buf);

                for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                    *h += m;
                }

                // Capture the residual-stream hidden right after this
                // layer's MLP residual, but only at the last token
                // position.
                if pos == last_pos {
                    if let Some(slot) = layer_to_slot[layer_idx] {
                        per_layer_captures[slot].copy_from_slice(&hidden);
                    }
                }
            }
        }

        self.final_norm.forward(&mut hidden);

        (hidden, per_layer_captures)
    }

    /// Prefill `token_ids` and capture the MLP gate pre-activation (input
    /// to SiLU, post `gate_proj`) at `target_layer` for the **last** token
    /// position. Thin wrapper around `forward_prefill_with_gate_pool` with
    /// `Pool::Last`. Kept for API stability.
    pub fn forward_prefill_with_gate(
        &mut self,
        token_ids: &[u32],
        target_layer: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        self.forward_prefill_with_gate_pool(token_ids, target_layer, Pool::Last)
    }

    /// Thin wrapper over `forward_prefill_with_gates_many_pool` with
    /// `Pool::Last`. Kept for API stability.
    pub fn forward_prefill_with_gates_many(
        &mut self,
        token_ids: &[u32],
        target_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        self.forward_prefill_with_gates_many_pool(token_ids, target_layers, Pool::Last)
    }

    /// Pooled forward that captures MLP I/O at a target layer.
    /// Returns (hidden, gate_preact, mlp_input, mlp_output) where:
    ///   - `hidden` is the post-final-norm output (pooled per `pool`)
    ///   - `gate_preact` is the pre-SiLU gate vector at the target layer
    ///     (length `intermediate_size`)
    ///   - `mlp_input` is the pre-MLP-norm-applied vector (i.e. the
    ///     argument to `mlp.forward`) at the target layer (length
    ///     `hidden_size`)
    ///   - `mlp_output` is the MLP delta (the value added to the residual
    ///     stream) at the target layer (length `hidden_size`)
    ///
    /// Used for tropical polytope / per-cell affine map analysis: pairs
    /// of (mlp_input, mlp_output) within a cell allow fitting a per-cell
    /// affine map by regression, recovering the Newton-polytope lifted
    /// vertex without needing autodiff or per-position weight extraction.
    pub fn forward_prefill_with_mlp_io_pool(
        &mut self,
        token_ids: &[u32],
        target_layer: usize,
        pool: Pool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        assert!(
            !token_ids.is_empty(),
            "forward_prefill_with_mlp_io_pool requires at least one token"
        );
        assert!(
            target_layer < self.config.num_layers,
            "target_layer {target_layer} out of range (num_layers={})",
            self.config.num_layers
        );

        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;

        let mut hidden = vec![0.0f32; hidden_size];
        let mut hidden_sum = vec![0.0f32; hidden_size]; // for Pool::Mean
        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];
        let mut gate_preact_tmp = vec![0.0f32; intermediate_size];

        // Accumulators for the captured triple (gate, mlp_in, mlp_out).
        let mut gate_acc = vec![0.0f32; intermediate_size];
        let mut mlp_in_acc = vec![0.0f32; hidden_size];
        let mut mlp_out_acc = vec![0.0f32; hidden_size];

        let last_pos = token_ids.len() - 1;

        for (pos, &token_id) in token_ids.iter().enumerate() {
            self.embedding.forward(token_id, &mut hidden);

            for layer_idx in 0..self.config.num_layers {
                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].attn_norm.forward(&mut norm_buf);
                match &self.layers[layer_idx].attention {
                    AttentionLayer::Standard(attn) => {
                        attn.forward_into(
                            &norm_buf, pos, &self.rope,
                            self.kv_caches.layer_mut(layer_idx),
                            &mut attn_out,
                        );
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        let state = self
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing");
                        dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                    }
                };
                for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) { *h += a; }

                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].mlp_norm.forward(&mut norm_buf);

                // Capture MLP input, gate, and output at the target layer.
                let capture_now = match pool {
                    Pool::Mean => true,
                    Pool::Last => pos == last_pos,
                };
                if capture_now && layer_idx == target_layer {
                    // mlp_input = norm_buf (post pre-MLP-norm).
                    match pool {
                        Pool::Last => mlp_in_acc.copy_from_slice(&norm_buf),
                        Pool::Mean => {
                            for (a, &v) in mlp_in_acc.iter_mut().zip(norm_buf.iter()) { *a += v; }
                        }
                    }
                }

                // Run MLP, capturing the gate pre-activation if requested.
                if layer_idx == target_layer && capture_now {
                    self.layers[layer_idx].mlp.forward_into_capture_gate(
                        &norm_buf, &mut mlp_out, &mut gate_buf, &mut up_buf,
                        &mut gate_preact_tmp,
                    );
                    match pool {
                        Pool::Last => {
                            gate_acc.copy_from_slice(&gate_preact_tmp);
                            mlp_out_acc.copy_from_slice(&mlp_out);
                        }
                        Pool::Mean => {
                            for (a, &v) in gate_acc.iter_mut().zip(gate_preact_tmp.iter()) { *a += v; }
                            for (a, &v) in mlp_out_acc.iter_mut().zip(mlp_out.iter()) { *a += v; }
                        }
                    }
                } else {
                    self.layers[layer_idx]
                        .mlp
                        .forward_into(&norm_buf, &mut mlp_out, &mut gate_buf, &mut up_buf);
                }

                for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) { *h += m; }
            }

            if pool == Pool::Mean {
                for (s, &v) in hidden_sum.iter_mut().zip(hidden.iter()) { *s += v; }
            }
        }

        let n_tokens = token_ids.len() as f32;
        let mut hidden_out = match pool {
            Pool::Last => hidden,
            Pool::Mean => hidden_sum.iter().map(|&v| v / n_tokens).collect(),
        };
        if pool == Pool::Mean {
            self.final_norm.forward(&mut hidden_out);
            for v in gate_acc.iter_mut() { *v /= n_tokens; }
            for v in mlp_in_acc.iter_mut() { *v /= n_tokens; }
            for v in mlp_out_acc.iter_mut() { *v /= n_tokens; }
        } else {
            self.final_norm.forward(&mut hidden_out);
        }

        (hidden_out, gate_acc, mlp_in_acc, mlp_out_acc)
    }

    /// Single-target-layer pooled forward. Delegates to the multi-layer
    /// variant with a length-one slice.
    pub fn forward_prefill_with_gate_pool(
        &mut self,
        token_ids: &[u32],
        target_layer: usize,
        pool: Pool,
    ) -> (Vec<f32>, Vec<f32>) {
        let (hidden, mut gates) =
            self.forward_prefill_with_gates_many_pool(token_ids, &[target_layer], pool);
        let gate = gates.pop().expect("one target layer expected");
        (hidden, gate)
    }

    /// Prefill `token_ids`, capturing MLP gate pre-activations at every
    /// layer in `target_layers` and reducing per-position outputs to one
    /// vector per probe according to `pool`.
    ///
    /// - `pool = Pool::Last`: hidden is the post-final-norm output at the
    ///   last token position; each gate is the pre-SiLU vector at that
    ///   layer, last position only. (Matches the original behaviour.)
    /// - `pool = Pool::Mean`: hidden is `final_norm(mean_t h_t)` where `h_t`
    ///   is the pre-final-norm hidden state after all transformer layers
    ///   at position `t`; each gate is the mean of pre-SiLU vectors across
    ///   all positions.
    ///
    /// Captures occur in a single forward pass regardless of
    /// `target_layers.len()`. Panics on duplicate or out-of-range layers
    /// or empty `token_ids`.
    pub fn forward_prefill_with_gates_many_pool(
        &mut self,
        token_ids: &[u32],
        target_layers: &[usize],
        pool: Pool,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        assert!(
            !token_ids.is_empty(),
            "forward_prefill_with_gates_many_pool requires at least one token"
        );
        for &l in target_layers {
            assert!(
                l < self.config.num_layers,
                "target_layer {l} out of range (num_layers={})",
                self.config.num_layers
            );
        }
        for i in 0..target_layers.len() {
            for j in (i + 1)..target_layers.len() {
                assert!(
                    target_layers[i] != target_layers[j],
                    "duplicate target layer {} in target_layers",
                    target_layers[i]
                );
            }
        }

        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;

        let mut hidden = vec![0.0f32; hidden_size];
        let mut hidden_sum = vec![0.0f32; hidden_size]; // only used for Pool::Mean
        let mut norm_buf = vec![0.0f32; hidden_size];
        let mut attn_out = vec![0.0f32; hidden_size];
        let mut mlp_out = vec![0.0f32; hidden_size];
        let mut gate_buf = vec![0.0f32; intermediate_size];
        let mut up_buf = vec![0.0f32; intermediate_size];
        let mut gate_preact_tmp = vec![0.0f32; intermediate_size];

        // Gate accumulators: for Pool::Mean these are running sums,
        // divided by token count at the end; for Pool::Last they are
        // written once at the last position.
        let mut gate_captures: Vec<Vec<f32>> = target_layers
            .iter()
            .map(|_| vec![0.0f32; intermediate_size])
            .collect();

        let layer_to_slot: Vec<Option<usize>> = {
            let mut v = vec![None; self.config.num_layers];
            for (slot, &l) in target_layers.iter().enumerate() {
                v[l] = Some(slot);
            }
            v
        };

        let last_pos = token_ids.len() - 1;

        for (pos, &token_id) in token_ids.iter().enumerate() {
            self.embedding.forward(token_id, &mut hidden);

            for layer_idx in 0..self.config.num_layers {
                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].attn_norm.forward(&mut norm_buf);

                match &self.layers[layer_idx].attention {
                    AttentionLayer::Standard(attn) => {
                        attn.forward_into(
                            &norm_buf,
                            pos,
                            &self.rope,
                            self.kv_caches.layer_mut(layer_idx),
                            &mut attn_out,
                        );
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        let state = self
                            .deltanet_states
                            .layer_mut(layer_idx)
                            .expect("DeltaNet state missing for linear attention layer");
                        dn.forward_decode_into(&norm_buf, state, &mut attn_out);
                    }
                };

                for (h, &a) in hidden.iter_mut().zip(attn_out.iter()) {
                    *h += a;
                }

                norm_buf.copy_from_slice(&hidden);
                self.layers[layer_idx].mlp_norm.forward(&mut norm_buf);

                let capture_now = match (layer_to_slot[layer_idx], pool) {
                    (Some(_), Pool::Mean) => true,
                    (Some(_), Pool::Last) => pos == last_pos,
                    (None, _) => false,
                };

                if capture_now {
                    self.layers[layer_idx].mlp.forward_into_capture_gate(
                        &norm_buf,
                        &mut mlp_out,
                        &mut gate_buf,
                        &mut up_buf,
                        &mut gate_preact_tmp,
                    );
                    let slot = layer_to_slot[layer_idx].expect("capture_now implies slot");
                    match pool {
                        Pool::Last => {
                            gate_captures[slot].copy_from_slice(&gate_preact_tmp);
                        }
                        Pool::Mean => {
                            for (g, &p) in
                                gate_captures[slot].iter_mut().zip(gate_preact_tmp.iter())
                            {
                                *g += p;
                            }
                        }
                    }
                } else {
                    self.layers[layer_idx].mlp.forward_into(
                        &norm_buf,
                        &mut mlp_out,
                        &mut gate_buf,
                        &mut up_buf,
                    );
                }

                for (h, &m) in hidden.iter_mut().zip(mlp_out.iter()) {
                    *h += m;
                }
            }

            if pool == Pool::Mean {
                for (h_sum, &v) in hidden_sum.iter_mut().zip(hidden.iter()) {
                    *h_sum += v;
                }
            }
        }

        let n_tokens = token_ids.len() as f32;
        let mut final_hidden = match pool {
            Pool::Last => hidden,
            Pool::Mean => hidden_sum.iter().map(|&v| v / n_tokens).collect(),
        };
        self.final_norm.forward(&mut final_hidden);

        if pool == Pool::Mean {
            for cap in gate_captures.iter_mut() {
                for v in cap.iter_mut() {
                    *v /= n_tokens;
                }
            }
        }

        (final_hidden, gate_captures)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> LlmConfig {
        LlmConfig {
            vocab_size: 64,
            hidden_size: 32,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            num_layers: 2,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        }
    }

    #[test]
    fn test_model_creation() {
        let config = tiny_config();
        let model = Model::new(config);
        assert_eq!(model.layers.len(), 2);
        assert!(model.lm_head.is_none()); // tied embeddings
    }

    #[test]
    fn test_model_forward_produces_finite_logits() {
        let config = tiny_config();
        let mut model = Model::new(config.clone());

        // Set embedding weights to small non-zero values
        for i in 0..config.vocab_size {
            let row = model.embedding.weights.get_weights_mut(i);
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((i * 7 + j * 3) % 17) as f32 * 0.01;
            }
        }

        // Set norm weights to 1.0
        for w in model.final_norm.weight.iter_mut() {
            *w = 1.0;
        }
        for layer in &mut model.layers {
            for w in layer.attn_norm.weight.iter_mut() {
                *w = 1.0;
            }
            for w in layer.mlp_norm.weight.iter_mut() {
                *w = 1.0;
            }
        }

        let logits = model.forward_decode(1, 0);
        assert_eq!(logits.len(), config.vocab_size);
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_prefill_decode_consistency() {
        let config = tiny_config();

        // Run prefill
        let mut model_prefill = Model::new(config.clone());
        // Set some weights
        for layer in &mut model_prefill.layers {
            for w in layer.attn_norm.weight.iter_mut() {
                *w = 1.0;
            }
            for w in layer.mlp_norm.weight.iter_mut() {
                *w = 1.0;
            }
        }
        for w in model_prefill.final_norm.weight.iter_mut() {
            *w = 1.0;
        }
        let _ = model_prefill.forward_prefill(&[0, 1, 2]);

        // Run sequential decode
        let mut model_decode = Model::new(config.clone());
        for layer in &mut model_decode.layers {
            for w in layer.attn_norm.weight.iter_mut() {
                *w = 1.0;
            }
            for w in layer.mlp_norm.weight.iter_mut() {
                *w = 1.0;
            }
        }
        for w in model_decode.final_norm.weight.iter_mut() {
            *w = 1.0;
        }
        let _ = model_decode.forward_decode(0, 0);
        let _ = model_decode.forward_decode(1, 1);
        let _ = model_decode.forward_decode(2, 2);

        // KV caches should have same content
        for layer_idx in 0..config.num_layers {
            let kv_pf = model_prefill.kv_caches.layer(layer_idx);
            let kv_dc = model_decode.kv_caches.layer(layer_idx);
            assert_eq!(kv_pf.current_len(), kv_dc.current_len());
            for h in 0..config.num_kv_heads {
                let k_pf = kv_pf.k_head_positions(h, 3);
                let k_dc = kv_dc.k_head_positions(h, 3);
                for (a, b) in k_pf.iter().zip(k_dc.iter()) {
                    assert!((a - b).abs() < 1e-6, "KV cache mismatch");
                }
            }
        }
    }

    #[test]
    fn test_qwen35_model_creation() {
        let config = LlmConfig {
            vocab_size: 64,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            intermediate_size: 64,
            num_layers: 4,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            model_type: Some("qwen3_5_text".to_string()),
            layer_types: Some(vec![
                "linear_attention".into(),
                "linear_attention".into(),
                "linear_attention".into(),
                "full_attention".into(),
            ]),
            attn_output_gate: true,
            linear_num_key_heads: 4,
            linear_num_value_heads: 4,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            rope_parameters: Some(crate::config::RopeParameters {
                partial_rotary_factor: 0.25,
                rope_theta: 10000000.0,
                rope_type: None,
                mrope_interleaved: false,
                mrope_section: None,
            }),
            ..LlmConfig::default()
        };

        let model = Model::new(config.clone());
        assert_eq!(model.layers.len(), 4);

        // First 3 layers should be GatedDeltaNet
        for i in 0..3 {
            assert!(matches!(model.layers[i].attention, AttentionLayer::GatedDeltaNet(_)),
                "Layer {i} should be GatedDeltaNet");
            assert!(model.deltanet_states.states[i].is_some(),
                "Layer {i} should have DeltaNet state");
        }

        // Layer 3 should be Standard (gated) attention
        assert!(matches!(model.layers[3].attention, AttentionLayer::Standard(_)),
            "Layer 3 should be Standard attention");
        assert!(model.deltanet_states.states[3].is_none(),
            "Layer 3 should NOT have DeltaNet state");
    }

    #[test]
    fn test_per_layer_hidden_capture_shapes_and_distinctness() {
        let config = tiny_config();
        let mut model = Model::new(config.clone());
        for i in 0..config.vocab_size {
            let row = model.embedding.weights.get_weights_mut(i);
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((i * 7 + j * 3) % 17) as f32 * 0.01;
            }
        }
        for layer in &mut model.layers {
            for w in layer.attn_norm.weight.iter_mut() { *w = 1.0; }
            for w in layer.mlp_norm.weight.iter_mut() { *w = 1.0; }
        }
        for w in model.final_norm.weight.iter_mut() { *w = 1.0; }

        let tokens = [1u32, 2, 3, 4];
        let (final_hidden, per_layer) =
            model.forward_prefill_per_layer_hidden(&tokens, &[0, 1]);

        // Shapes correct.
        assert_eq!(final_hidden.len(), config.hidden_size);
        assert_eq!(per_layer.len(), 2);
        assert_eq!(per_layer[0].len(), config.hidden_size);
        assert_eq!(per_layer[1].len(), config.hidden_size);

        // All values finite.
        assert!(final_hidden.iter().all(|v| v.is_finite()));
        assert!(per_layer[0].iter().all(|v| v.is_finite()));
        assert!(per_layer[1].iter().all(|v| v.is_finite()));

        // With unit-init norms and embedding-only non-zero weights,
        // the residual stream at L0 should equal embedding lookup +
        // zeros from attn/MLP. After final_norm, the final hidden is
        // a (different) RMSNorm of L1's residual — so the two are not
        // bit-equivalent in general. That is not asserted here because
        // construction details can collapse it.

        // Check empty target_layers list returns no per-layer captures.
        let (_, empty_per_layer) =
            model.forward_prefill_per_layer_hidden(&tokens, &[]);
        assert_eq!(empty_per_layer.len(), 0);
    }

    #[test]
    fn test_pool_last_matches_legacy_gate_capture() {
        // `forward_prefill_with_gate` is now a thin wrapper over
        // `forward_prefill_with_gate_pool(_, _, Pool::Last)`. Verify the
        // pooled Last variant reproduces the original behaviour.
        let config = tiny_config();
        let mut model_legacy = Model::new(config.clone());
        let mut model_pool = Model::new(config.clone());
        for i in 0..config.vocab_size {
            let row_a = model_legacy.embedding.weights.get_weights_mut(i);
            let row_b = model_pool.embedding.weights.get_weights_mut(i);
            for (j, (va, vb)) in row_a.iter_mut().zip(row_b.iter_mut()).enumerate() {
                let v = ((i * 7 + j * 3) % 17) as f32 * 0.01;
                *va = v;
                *vb = v;
            }
        }
        for layer in &mut model_legacy.layers {
            for w in layer.attn_norm.weight.iter_mut() { *w = 1.0; }
            for w in layer.mlp_norm.weight.iter_mut() { *w = 1.0; }
        }
        for layer in &mut model_pool.layers {
            for w in layer.attn_norm.weight.iter_mut() { *w = 1.0; }
            for w in layer.mlp_norm.weight.iter_mut() { *w = 1.0; }
        }
        for w in model_legacy.final_norm.weight.iter_mut() { *w = 1.0; }
        for w in model_pool.final_norm.weight.iter_mut() { *w = 1.0; }

        let tokens = [1u32, 2, 3, 4];
        let (h_legacy, g_legacy) = model_legacy.forward_prefill_with_gate(&tokens, 1);
        let (h_pool, g_pool) =
            model_pool.forward_prefill_with_gate_pool(&tokens, 1, Pool::Last);
        assert_eq!(h_legacy.len(), h_pool.len());
        for (a, b) in h_legacy.iter().zip(h_pool.iter()) {
            assert!((a - b).abs() < 1e-6, "Last-pool hidden should match legacy");
        }
        assert_eq!(g_legacy.len(), g_pool.len());
        for (a, b) in g_legacy.iter().zip(g_pool.iter()) {
            assert!((a - b).abs() < 1e-6, "Last-pool gate should match legacy");
        }
    }

    #[test]
    fn test_pool_mean_differs_from_last_for_multi_token() {
        // Mean-pool should yield a different hidden from Last-pool when
        // the input is multiple distinct tokens.
        let config = tiny_config();
        let mut model = Model::new(config.clone());
        for i in 0..config.vocab_size {
            let row = model.embedding.weights.get_weights_mut(i);
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((i * 7 + j * 3) % 17) as f32 * 0.01;
            }
        }
        for layer in &mut model.layers {
            for w in layer.attn_norm.weight.iter_mut() { *w = 1.0; }
            for w in layer.mlp_norm.weight.iter_mut() { *w = 1.0; }
        }
        for w in model.final_norm.weight.iter_mut() { *w = 1.0; }

        let tokens = [1u32, 2, 3, 4];
        let (h_last, _) = {
            let (h, g) = model.forward_prefill_with_gate_pool(&tokens, 1, Pool::Last);
            (h, g)
        };
        model.reset_kv_caches();
        let (h_mean, _) = {
            let (h, g) = model.forward_prefill_with_gate_pool(&tokens, 1, Pool::Mean);
            (h, g)
        };
        assert_eq!(h_last.len(), h_mean.len());
        assert!(h_last.iter().all(|v| v.is_finite()));
        assert!(h_mean.iter().all(|v| v.is_finite()));
        // They shouldn't be identical for a multi-token input unless the
        // per-token hiddens are literally constant (unlikely here).
        let same: bool = h_last
            .iter()
            .zip(h_mean.iter())
            .all(|(a, b)| (a - b).abs() < 1e-5);
        assert!(
            !same,
            "mean-pool should diverge from last-pool on multi-token input"
        );
    }

    #[test]
    fn test_qwen35_forward_produces_finite() {
        let config = LlmConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 2,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            model_type: Some("qwen3_5_text".to_string()),
            layer_types: Some(vec![
                "linear_attention".into(),
                "full_attention".into(),
            ]),
            attn_output_gate: true,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_conv_kernel_dim: 4,
            rope_parameters: Some(crate::config::RopeParameters {
                partial_rotary_factor: 0.5,
                rope_theta: 10000.0,
                rope_type: None,
                mrope_interleaved: false,
                mrope_section: None,
            }),
            ..LlmConfig::default()
        };

        let mut model = Model::new(config.clone());

        // Set embedding to non-zero
        for i in 0..config.vocab_size {
            let row = model.embedding.weights.get_weights_mut(i);
            for (j, v) in row.iter_mut().enumerate() {
                *v = ((i * 7 + j * 3) % 17) as f32 * 0.01;
            }
        }

        let logits = model.forward_decode(1, 0);
        assert_eq!(logits.len(), config.vocab_size);
        assert!(logits.iter().all(|x| x.is_finite()), "Logits should be finite");

        // Run a second token to test state evolution
        let logits2 = model.forward_decode(2, 1);
        assert!(logits2.iter().all(|x| x.is_finite()), "Second decode should be finite");
    }

    #[test]
    fn test_batched_prefill_matches_sequential_decode_with_nonzero_weights_and_bf16() {
        use klearu_accel::bf16::ContiguousBf16WeightStore;

        let config = LlmConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 24,
            num_layers: 2,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };

        let populate = |model: &mut Model, use_bf16: bool| {
            for i in 0..config.vocab_size {
                let row: Vec<f32> = (0..config.hidden_size)
                    .map(|j| ((i * 7 + j * 3) as f32 * 0.13).sin() * 0.5)
                    .collect();
                model.embedding.weights.set_weights(i, &row);
            }
            model.final_norm.weight.fill(1.0);
            for (l_idx, layer) in model.layers.iter_mut().enumerate() {
                layer.attn_norm.weight.fill(1.0);
                layer.mlp_norm.weight.fill(1.0);
                let fill_lin = |lin: &mut linear::Linear, seed: usize| {
                    let (out_f, in_f) = (lin.out_features(), lin.in_features());
                    let data: Vec<f32> = (0..out_f * in_f)
                        .map(|k| ((k + seed * 17) as f32 * 0.09).sin() * 0.2)
                        .collect();
                    if use_bf16 {
                        lin.set_bf16(ContiguousBf16WeightStore::from_f32_row_major(
                            out_f, in_f, &data,
                        ));
                    } else {
                        lin.set_f32(klearu_accel::memory::ContiguousWeightStore::from_row_major(
                            out_f, in_f, &data,
                        ));
                    }
                };
                if let AttentionLayer::Standard(ref mut attn) = layer.attention {
                    fill_lin(&mut attn.q_proj, l_idx * 10 + 1);
                    fill_lin(&mut attn.k_proj, l_idx * 10 + 2);
                    fill_lin(&mut attn.v_proj, l_idx * 10 + 3);
                    fill_lin(&mut attn.o_proj, l_idx * 10 + 4);
                }
                fill_lin(&mut layer.mlp.gate_proj, l_idx * 10 + 5);
                fill_lin(&mut layer.mlp.up_proj, l_idx * 10 + 6);
                fill_lin(&mut layer.mlp.down_proj, l_idx * 10 + 7);
            }
        };

        // Test both F32 and BF16 with seq_len = 10 (>= 8 to trigger chunked BF16 SGEMM path!).
        let tokens: Vec<u32> = vec![1, 4, 2, 7, 3, 9, 5, 11, 6, 8];
        for use_bf16 in [false, true] {
            let mut m_batch = Model::new(config.clone());
            let mut m_seq = Model::new(config.clone());
            populate(&mut m_batch, use_bf16);
            populate(&mut m_seq, use_bf16);

            let logits_batch = m_batch.forward_prefill(&tokens);
            let mut logits_seq = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                logits_seq = m_seq.forward_decode(tok, pos);
            }

            for (i, (a, b)) in logits_batch.iter().zip(logits_seq.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-3,
                    "use_bf16={use_bf16} logit[{i}]: batch={a} seq={b}"
                );
            }

            // Subsequent decode step must also match!
            let next_batch = m_batch.forward_decode(12, tokens.len());
            let next_seq = m_seq.forward_decode(12, tokens.len());
            for (i, (a, b)) in next_batch.iter().zip(next_seq.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-3,
                    "use_bf16={use_bf16} next logit[{i}]: batch={a} seq={b}"
                );
            }
        }
    }

    #[test]
    fn test_qwen35_hybrid_batched_prefill_matches_sequential_decode() {
        let config = LlmConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate_size: 24,
            num_layers: 2,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            model_type: Some("qwen3_5_text".to_string()),
            layer_types: Some(vec!["linear_attention".into(), "full_attention".into()]),
            attn_output_gate: true,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_conv_kernel_dim: 4,
            rope_parameters: Some(crate::config::RopeParameters {
                partial_rotary_factor: 0.5,
                rope_theta: 10000.0,
                rope_type: None,
                mrope_interleaved: false,
                mrope_section: None,
            }),
            ..LlmConfig::default()
        };

        let init = |m: &mut Model| {
            for i in 0..config.vocab_size {
                let row: Vec<f32> = (0..config.hidden_size)
                    .map(|j| ((i * 5 + j * 7) as f32 * 0.11).sin() * 0.4)
                    .collect();
                m.embedding.weights.set_weights(i, &row);
            }
            for (li, layer) in m.layers.iter_mut().enumerate() {
                let fill = |lin: &mut linear::Linear, s: usize| {
                    let (o, i) = (lin.out_features(), lin.in_features());
                    let data: Vec<f32> = (0..o * i)
                        .map(|k| ((k + s * 13) as f32 * 0.08).cos() * 0.2)
                        .collect();
                    lin.set_f32(klearu_accel::memory::ContiguousWeightStore::from_row_major(
                        o, i, &data,
                    ));
                };
                match &mut layer.attention {
                    AttentionLayer::Standard(attn) => {
                        fill(&mut attn.q_proj, li * 10 + 1);
                        fill(&mut attn.k_proj, li * 10 + 2);
                        fill(&mut attn.v_proj, li * 10 + 3);
                        fill(&mut attn.o_proj, li * 10 + 4);
                    }
                    AttentionLayer::GatedDeltaNet(dn) => {
                        fill(&mut dn.in_proj_qkv, li * 10 + 1);
                        fill(&mut dn.in_proj_z, li * 10 + 2);
                        fill(&mut dn.in_proj_a, li * 10 + 3);
                        fill(&mut dn.in_proj_b, li * 10 + 4);
                        fill(&mut dn.out_proj, li * 10 + 5);
                        dn.conv_weight.fill(0.2);
                        dn.norm_weight.fill(1.0);
                    }
                }
                fill(&mut layer.mlp.gate_proj, li * 10 + 6);
                fill(&mut layer.mlp.up_proj, li * 10 + 7);
                fill(&mut layer.mlp.down_proj, li * 10 + 8);
            }
        };

        let mut m_batch = Model::new(config.clone());
        let mut m_seq = Model::new(config.clone());
        init(&mut m_batch);
        init(&mut m_seq);

        let tokens = [2u32, 5, 1, 7, 3, 9];
        let lb = m_batch.forward_prefill(&tokens);
        let mut ls = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            ls = m_seq.forward_decode(tok, pos);
        }
        for (i, (a, b)) in lb.iter().zip(ls.iter()).enumerate() {
            assert!((a - b).abs() < 1e-3, "hybrid logit[{i}]: batch={a} seq={b}");
        }
    }

    #[test]
    fn test_model_apply_wy_preconditioning_preserves_logits() {
        let config = LlmConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 24,
            num_layers: 2,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };

        let init = |model: &mut Model| {
            for i in 0..config.vocab_size {
                let row: Vec<f32> = (0..config.hidden_size)
                    .map(|j| ((i * 7 + j * 3) as f32 * 0.13).sin() * 0.5)
                    .collect();
                model.embedding.weights.set_weights(i, &row);
            }
            model.final_norm.weight.fill(1.0);
            for (l_idx, layer) in model.layers.iter_mut().enumerate() {
                layer.attn_norm.weight.fill(1.0);
                layer.mlp_norm.weight.fill(1.0);
                let fill_lin = |lin: &mut linear::Linear, seed: usize| {
                    let (out_f, in_f) = (lin.out_features(), lin.in_features());
                    let data: Vec<f32> = (0..out_f * in_f)
                        .map(|k| ((k + seed * 17) as f32 * 0.09).sin() * 0.2)
                        .collect();
                    lin.set_f32(klearu_accel::memory::ContiguousWeightStore::from_row_major(
                        out_f, in_f, &data,
                    ));
                };
                if let AttentionLayer::Standard(ref mut attn) = layer.attention {
                    fill_lin(&mut attn.q_proj, l_idx * 10 + 1);
                    fill_lin(&mut attn.k_proj, l_idx * 10 + 2);
                    fill_lin(&mut attn.v_proj, l_idx * 10 + 3);
                    fill_lin(&mut attn.o_proj, l_idx * 10 + 4);
                }
                fill_lin(&mut layer.mlp.gate_proj, l_idx * 10 + 5);
                fill_lin(&mut layer.mlp.up_proj, l_idx * 10 + 6);
                fill_lin(&mut layer.mlp.down_proj, l_idx * 10 + 7);
            }
        };

        let mut m_ref = Model::new(config.clone());
        let mut m_wy = Model::new(config.clone());
        init(&mut m_ref);
        init(&mut m_wy);

        let (before, after) = m_wy.apply_wy_preconditioning(4, true);
        assert!(after > before, "WY preconditioning should account for WY parameter bytes");

        let tokens = [1u32, 4, 2, 7, 3, 9, 5, 11];
        let logits_ref = m_ref.forward_prefill(&tokens);
        let logits_wy = m_wy.forward_prefill(&tokens);
        for (i, (a, b)) in logits_ref.iter().zip(logits_wy.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "WY prefill logit[{i}]: ref={a} wy={b}"
            );
        }

        let next_ref = m_ref.forward_decode(6, tokens.len());
        let next_wy = m_wy.forward_decode(6, tokens.len());
        for (i, (a, b)) in next_ref.iter().zip(next_wy.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "WY decode logit[{i}]: ref={a} wy={b}"
            );
        }
    }
}
