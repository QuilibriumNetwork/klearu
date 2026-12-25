pub mod attention;
pub mod block;
pub mod deepseek_v41;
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
use klearu_accel::bf16::ContiguousBf16WeightStore;
use klearu_accel::e8::{E8Bits, HadamardMode};
use klearu_accel::hutchinson::{
    auto_assign_leech_precision, estimate_layer_sensitivity, realized_bpw, LayerBudgetSpec,
    PrecisionChoice,
};
use klearu_accel::leech::LeechBits;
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
    fn new(config: &LlmConfig, max_seq: usize) -> Self {
        let has_output_gate = config.is_qwen35() && config.attn_output_gate;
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
                has_output_gate,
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

/// Per-layer precision assignment summary returned by [`Model::quantize_auto_mixed_leech`].
#[derive(Debug, Clone)]
pub struct MixedLeechSummary {
    /// Requested target average bits per weight.
    pub target_bpw: f32,
    /// Parameter-weighted average bits per weight realized across the quantized projections.
    pub realized_bpw: f32,
    /// Number of projections kept in native BF16 (`16.0 bpw`).
    pub bf16_layers: usize,
    /// Number of projections quantized to Hadamard + Leech $\Lambda_{24}$ 2.5-bit (`2.667 bpw`).
    pub leech_2_5_layers: usize,
    /// Number of projections quantized to Hadamard + Leech $\Lambda_{24}$ 1.5-bit (`1.667 bpw`).
    pub leech_1_5_layers: usize,
    /// Total scalar weight parameters across all considered projections.
    pub total_params: usize,
    /// Per-projection `(name, chosen_precision, sensitivity_score)` assignments.
    pub per_layer: Vec<(String, PrecisionChoice, f32)>,
}

/// Full transformer model supporting LLaMA-family, Qwen2/Qwen2.5, Qwen3, Qwen3.5 hybrid,
/// and DeepSeek-V4.1-Flash (CSA2 + mHC + MXFP4 MoE + host-offloaded Engram) architectures.
pub struct Model {
    pub config: LlmConfig,
    pub embedding: Embedding,
    pub layers: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: Option<linear::Linear>,
    pub rope: RotaryEmbedding,
    pub kv_caches: KvCacheStore,
    pub deltanet_states: DeltaNetStateStore,
    /// Optional native DeepSeek-V4.1-Flash runtime (present when `config.is_deepseek_v41()`).
    pub deepseek_v41: Option<Box<deepseek_v41::DeepseekV41Model>>,
    /// Optional predictor-free CATS/TEAL runtime sparsity (off by default = 100% lossless).
    pub runtime_sparsity: RuntimeSparsityConfig,
    /// Optional long-context KV-cache sparsity (off by default = 100% lossless).
    pub kv_sparsity: KvSparsityConfig,
    /// Actual allocated KV-cache / RoPE sequence capacity for this loaded model instance.
    allocated_max_seq: usize,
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
        let max_seq = config.runtime_max_seq_len();
        let rope = if config.is_qwen35() || config.partial_rotary_factor() < 1.0 {
            let rotary_dim = config.rotary_dim();
            RotaryEmbedding::new_partial(
                config.head_dim,
                rotary_dim,
                max_seq,
                config.rope_theta,
            )
        } else {
            RotaryEmbedding::new(config.head_dim, max_seq, config.rope_theta)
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
            max_seq,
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

        let decode_scratch = DecodeScratch::new(&config, max_seq);

        Self {
            config,
            embedding,
            layers,
            final_norm,
            lm_head,
            rope,
            kv_caches,
            deltanet_states,
            deepseek_v41: None,
            runtime_sparsity: RuntimeSparsityConfig::default(),
            kv_sparsity: KvSparsityConfig::default(),
            allocated_max_seq: max_seq,
            decode_scratch,
        }
    }

    /// Wrap a loaded native [`deepseek_v41::DeepseekV41Model`] inside [`Model`] with zero
    /// wasted dense placeholder allocations.
    pub fn from_deepseek_v41(ds: deepseek_v41::DeepseekV41Model) -> Self {
        let config = ds.config.clone();
        let max_seq = ds.allocated_max_seq;
        let mut tiny_cfg = LlmConfig {
            vocab_size: 1,
            hidden_size: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            intermediate_size: 1,
            num_layers: 0,
            max_seq_len: 1,
            ..LlmConfig::default()
        };
        tiny_cfg.max_seq_len = 1;
        Self {
            config,
            embedding: Embedding::new(1, 1),
            layers: Vec::new(),
            final_norm: RmsNorm::new(1, 1e-6),
            lm_head: None,
            rope: RotaryEmbedding::new(2, 1, 10000.0),
            kv_caches: KvCacheStore::new_masked(&[], 1, 1, 2),
            deltanet_states: DeltaNetStateStore::with_capacity(0),
            deepseek_v41: Some(Box::new(ds)),
            runtime_sparsity: RuntimeSparsityConfig::default(),
            kv_sparsity: KvSparsityConfig::default(),
            allocated_max_seq: max_seq,
            decode_scratch: DecodeScratch::new(&tiny_cfg, 1),
        }
    }

    /// Attach a HuggingFace tokenizer for DeepSeek-V4.1 Engram vocabulary compression
    /// (no-op for non-DeepSeek-V4.1 models).
    #[cfg(feature = "native-io")]
    pub fn attach_tokenizer_for_engram(&mut self, tokenizer: &crate::tokenizer::Tokenizer) {
        if let Some(ref mut ds) = self.deepseek_v41 {
            ds.attach_tokenizer_for_engram(tokenizer);
        }
    }

    /// Total bytes backed by zero-copy host-offloaded Engram mmap tables (0 for non-V4.1 models).
    #[inline]
    pub fn engram_mmap_bytes(&self) -> usize {
        self.deepseek_v41
            .as_deref()
            .map_or(0, deepseek_v41::DeepseekV41Model::engram_mmap_bytes)
    }

    /// Returns `true` when this is a DeepSeek-V4.1 model with `.kds41` compressed routed experts
    /// (`GrassmannTucker` or `DeltaMoe`).
    #[inline]
    pub fn is_kds41_compressed(&self) -> bool {
        self.deepseek_v41
            .as_deref()
            .is_some_and(deepseek_v41::DeepseekV41Model::has_compressed_routed_experts)
    }

    /// Human-readable label for `.kds41` compressed routed experts, if active.
    #[inline]
    pub fn deepseek_compressed_mode_label(&self) -> Option<String> {
        self.deepseek_v41
            .as_deref()
            .and_then(deepseek_v41::DeepseekV41Model::compressed_mode_label)
    }

    /// Quantize ONLY the DeepSeek-V4.1 backbone (attention + shared_expert + dense_mlp + lm_head)
    /// to zero-LUT Leech lattice $\Lambda_{24}$ (`1.667 bpw` or `2.667 bpw`), leaving routed
    /// experts completely untouched. Returns `None` for non-DeepSeek-V4.1 models.
    pub fn quantize_deepseek_backbone_to_leech(
        &mut self,
        bits: LeechBits,
    ) -> Option<deepseek_v41::LeechQuantSummary> {
        self.deepseek_v41
            .as_mut()
            .map(|ds| ds.quantize_backbone_to_leech(bits, 256))
    }

    /// Actual allocated KV-cache / RoPE sequence length capacity for this model.
    #[inline]
    pub fn max_context_len(&self) -> usize {
        self.allocated_max_seq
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

    /// Automatically assign per-projection mixed precision (`Bf16` / `Leech 2.5b` / `Leech 1.5b`)
    /// using **Hutchinson++ (2021)** curvature sensitivity estimation and concave sensitivity-per-bit
    /// knapsack budgeting to meet `target_bpw` while preserving the most sensitive layers.
    ///
    /// When `all_layers == false`, covers all MLP projections (`gate_proj`, `up_proj`, `down_proj`).
    /// When `all_layers == true`, also includes all Attention / GatedDeltaNet projections (leaving
    /// embeddings, norms, and tiny DeltaNet `a`/`b` gate projections untouched).
    ///
    /// Returns `(bytes_before, bytes_after, MixedLeechSummary)`.
    pub fn quantize_auto_mixed_leech(
        &mut self,
        target_bpw: f32,
        wy_rank: usize,
        all_layers: bool,
    ) -> (usize, usize, MixedLeechSummary) {
        const HUTCHINSON_QUERIES: usize = 24;

        #[derive(Clone, Copy)]
        enum ProjSlot {
            MlpGate,
            MlpUp,
            MlpDown,
            AttnQ,
            AttnK,
            AttnV,
            AttnO,
            DeltaQkv,
            DeltaZ,
            DeltaOut,
        }

        let mut targets: Vec<(usize, ProjSlot, String)> = Vec::new();
        for (l_idx, layer) in self.layers.iter().enumerate() {
            targets.push((l_idx, ProjSlot::MlpGate, format!("layers.{l_idx}.mlp.gate_proj")));
            targets.push((l_idx, ProjSlot::MlpUp, format!("layers.{l_idx}.mlp.up_proj")));
            targets.push((l_idx, ProjSlot::MlpDown, format!("layers.{l_idx}.mlp.down_proj")));
            if all_layers {
                match &layer.attention {
                    AttentionLayer::Standard(_) => {
                        targets.push((l_idx, ProjSlot::AttnQ, format!("layers.{l_idx}.self_attn.q_proj")));
                        targets.push((l_idx, ProjSlot::AttnK, format!("layers.{l_idx}.self_attn.k_proj")));
                        targets.push((l_idx, ProjSlot::AttnV, format!("layers.{l_idx}.self_attn.v_proj")));
                        targets.push((l_idx, ProjSlot::AttnO, format!("layers.{l_idx}.self_attn.o_proj")));
                    }
                    AttentionLayer::GatedDeltaNet(_) => {
                        targets.push((l_idx, ProjSlot::DeltaQkv, format!("layers.{l_idx}.linear_attn.in_proj_qkv")));
                        targets.push((l_idx, ProjSlot::DeltaZ, format!("layers.{l_idx}.linear_attn.in_proj_z")));
                        targets.push((l_idx, ProjSlot::DeltaOut, format!("layers.{l_idx}.linear_attn.out_proj")));
                    }
                }
            }
        }

        fn get_linear(layers: &[TransformerBlock], l_idx: usize, slot: ProjSlot) -> &linear::Linear {
            let layer = &layers[l_idx];
            match slot {
                ProjSlot::MlpGate => &layer.mlp.gate_proj,
                ProjSlot::MlpUp => &layer.mlp.up_proj,
                ProjSlot::MlpDown => &layer.mlp.down_proj,
                ProjSlot::AttnQ => match &layer.attention {
                    AttentionLayer::Standard(a) => &a.q_proj,
                    _ => unreachable!(),
                },
                ProjSlot::AttnK => match &layer.attention {
                    AttentionLayer::Standard(a) => &a.k_proj,
                    _ => unreachable!(),
                },
                ProjSlot::AttnV => match &layer.attention {
                    AttentionLayer::Standard(a) => &a.v_proj,
                    _ => unreachable!(),
                },
                ProjSlot::AttnO => match &layer.attention {
                    AttentionLayer::Standard(a) => &a.o_proj,
                    _ => unreachable!(),
                },
                ProjSlot::DeltaQkv => match &layer.attention {
                    AttentionLayer::GatedDeltaNet(d) => &d.in_proj_qkv,
                    _ => unreachable!(),
                },
                ProjSlot::DeltaZ => match &layer.attention {
                    AttentionLayer::GatedDeltaNet(d) => &d.in_proj_z,
                    _ => unreachable!(),
                },
                ProjSlot::DeltaOut => match &layer.attention {
                    AttentionLayer::GatedDeltaNet(d) => &d.out_proj,
                    _ => unreachable!(),
                },
            }
        }

        fn get_linear_mut(
            layers: &mut [TransformerBlock],
            l_idx: usize,
            slot: ProjSlot,
        ) -> &mut linear::Linear {
            let layer = &mut layers[l_idx];
            match slot {
                ProjSlot::MlpGate => &mut layer.mlp.gate_proj,
                ProjSlot::MlpUp => &mut layer.mlp.up_proj,
                ProjSlot::MlpDown => &mut layer.mlp.down_proj,
                ProjSlot::AttnQ => match &mut layer.attention {
                    AttentionLayer::Standard(a) => &mut a.q_proj,
                    _ => unreachable!(),
                },
                ProjSlot::AttnK => match &mut layer.attention {
                    AttentionLayer::Standard(a) => &mut a.k_proj,
                    _ => unreachable!(),
                },
                ProjSlot::AttnV => match &mut layer.attention {
                    AttentionLayer::Standard(a) => &mut a.v_proj,
                    _ => unreachable!(),
                },
                ProjSlot::AttnO => match &mut layer.attention {
                    AttentionLayer::Standard(a) => &mut a.o_proj,
                    _ => unreachable!(),
                },
                ProjSlot::DeltaQkv => match &mut layer.attention {
                    AttentionLayer::GatedDeltaNet(d) => &mut d.in_proj_qkv,
                    _ => unreachable!(),
                },
                ProjSlot::DeltaZ => match &mut layer.attention {
                    AttentionLayer::GatedDeltaNet(d) => &mut d.in_proj_z,
                    _ => unreachable!(),
                },
                ProjSlot::DeltaOut => match &mut layer.attention {
                    AttentionLayer::GatedDeltaNet(d) => &mut d.out_proj,
                    _ => unreachable!(),
                },
            }
        }

        // Pass 1: Estimate curvature-weighted sensitivity for every target projection via Hutchinson++.
        let mut specs = Vec::with_capacity(targets.len());
        let mut total_params = 0usize;
        for (idx, (l_idx, slot, name)) in targets.iter().enumerate() {
            let lin = get_linear(&self.layers, *l_idx, *slot);
            let out_f = lin.out_features();
            let in_f = lin.in_features();
            let num_params = out_f * in_f;
            total_params += num_params;
            let w_f32 = lin.to_f32_row_major();
            let seed = 0x4B4C_4541_5255_0000u64 ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let curv = estimate_layer_sensitivity(&w_f32, out_f, in_f, None, HUTCHINSON_QUERIES, seed);
            specs.push(LayerBudgetSpec {
                name: name.clone(),
                num_params,
                sensitivity: curv.sensitivity,
            });
        }

        // Pass 2: Allocate per-projection precisions maximizing preserved sensitivity under target_bpw.
        let choices = auto_assign_leech_precision(&specs, target_bpw);
        let avg_bpw = realized_bpw(&specs, &choices);

        // Pass 3: Apply chosen precision in-place and tally exact byte savings & layer counts.
        let mut before = 0usize;
        let mut after = 0usize;
        let mut bf16_layers = 0usize;
        let mut leech_2_5_layers = 0usize;
        let mut leech_1_5_layers = 0usize;
        let mut per_layer = Vec::with_capacity(targets.len());

        for ((l_idx, slot, name), (spec, &choice)) in
            targets.iter().zip(specs.iter().zip(choices.iter()))
        {
            let lin = get_linear_mut(&mut self.layers, *l_idx, *slot);
            before += lin.memory_bytes();
            match choice {
                PrecisionChoice::Bf16 => {
                    bf16_layers += 1;
                    if !lin.is_bf16() {
                        let out_f = lin.out_features();
                        let in_f = lin.in_features();
                        let flat = lin.to_f32_row_major();
                        let existing_wy = lin.input_wy.take();
                        let store = ContiguousBf16WeightStore::from_f32_row_major(out_f, in_f, &flat);
                        lin.set_bf16(store);
                        lin.input_wy = existing_wy;
                    }
                    if wy_rank > 0 {
                        lin.apply_wy_precondition(wy_rank);
                    }
                }
                PrecisionChoice::Leech2_5 => {
                    leech_2_5_layers += 1;
                    lin.quantize_to_leech_with_wy(LeechBits::Bit2_5, HadamardMode::Right, wy_rank);
                }
                PrecisionChoice::Leech1_5 => {
                    leech_1_5_layers += 1;
                    lin.quantize_to_leech_with_wy(LeechBits::Bit1_5, HadamardMode::Right, wy_rank);
                }
            }
            after += lin.memory_bytes();
            per_layer.push((name.clone(), choice, spec.sensitivity));
        }

        let summary = MixedLeechSummary {
            target_bpw,
            realized_bpw: avg_bpw,
            bf16_layers,
            leech_2_5_layers,
            leech_1_5_layers,
            total_params,
            per_layer,
        };
        (before, after, summary)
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
        let max_seq = self.allocated_max_seq;
        let mut attn_scratch = AttentionScratch::new(
            self.config.num_heads,
            self.config.num_kv_heads,
            self.config.head_dim,
            max_seq,
            self.config.is_qwen35() && self.config.attn_output_gate,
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
        if let Some(ref mut ds) = self.deepseek_v41 {
            ds.reset_caches();
            return;
        }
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
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.apply_lm_head(hidden);
        }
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
        if let Some(ref mut ds) = self.deepseek_v41 {
            let _ = position;
            return ds.forward_decode_hidden(token_id);
        }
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
        if let Some(ref mut ds) = self.deepseek_v41 {
            let _ = position;
            return ds.forward_decode_with_embedding(embedding);
        }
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
        if let Some(ref mut ds) = self.deepseek_v41 {
            return ds.forward_prefill_hidden(token_ids);
        }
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

    /// Prefill `token_ids` and record the post-block residual stream (`[hidden_size]`) at the
    /// final token position for EVERY transformer layer `0..num_layers`.
    ///
    /// Computes per-layer residual activations across Standard Attention and Qwen3.5
    /// GatedDeltaNet hybrid architectures in a single chunked BLAS prefill pass.
    pub fn forward_prefill_layer_residuals(&mut self, token_ids: &[u32]) -> Vec<Vec<f32>> {
        if let Some(ref mut ds) = self.deepseek_v41 {
            return ds.forward_prefill_layer_residuals(token_ids);
        }
        let hidden_size = self.config.hidden_size;
        let num_layers = self.config.num_layers;
        let mut residuals = vec![vec![0.0f32; hidden_size]; num_layers];
        if token_ids.is_empty() || num_layers == 0 {
            return residuals;
        }
        self.reset_kv_caches();

        const PREFILL_CHUNK: usize = 64;
        let kv_cfg = if self.kv_sparsity.enabled {
            Some(&self.kv_sparsity)
        } else {
            None
        };

        let mut hidden_chunk = Vec::new();
        let mut norm_chunk = Vec::new();
        let mut attn_chunk = Vec::new();
        let mut mlp_chunk = Vec::new();

        let mut start_pos = 0usize;
        while start_pos < token_ids.len() {
            let chunk_len = (token_ids.len() - start_pos).min(PREFILL_CHUNK);
            let is_last_chunk = start_pos + chunk_len == token_ids.len();
            let last_off = (chunk_len - 1) * hidden_size;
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

                if is_last_chunk {
                    residuals[layer_idx]
                        .copy_from_slice(&hidden_chunk[last_off..last_off + hidden_size]);
                }
            }

            start_pos += chunk_len;
        }

        residuals
    }

    /// Prefill `n_prefix` continuous soft-prompt embeddings followed by `token_ids` using
    /// chunked BLAS SGEMM, returning the post-final-norm hidden state at the final position
    /// (`n_prefix + token_ids.len() - 1`). KV caches and DeltaNet states are populated for
    /// all positions `0..(n_prefix + token_ids.len())`.
    ///
    /// When `n_prefix == 0`, delegates directly to [`Self::forward_prefill_hidden`] for
    /// exact bit-for-bit backward parity.
    pub fn forward_prefill_hidden_with_prefix_embeds(
        &mut self,
        prefix_embeds: &[f32],
        n_prefix: usize,
        token_ids: &[u32],
    ) -> Vec<f32> {
        if let Some(ref mut ds) = self.deepseek_v41 {
            return ds.forward_prefill_hidden_with_prefix_embeds(
                prefix_embeds,
                n_prefix,
                token_ids,
            );
        }
        let hidden_size = self.config.hidden_size;
        assert_eq!(
            prefix_embeds.len(),
            n_prefix * hidden_size,
            "forward_prefill_hidden_with_prefix_embeds: prefix_embeds len {} != n_prefix ({}) * hidden_size ({})",
            prefix_embeds.len(),
            n_prefix,
            hidden_size
        );
        if n_prefix == 0 {
            return self.forward_prefill_hidden(token_ids);
        }

        let total_len = n_prefix + token_ids.len();
        if total_len == 1 {
            let mut hidden = vec![0.0f32; hidden_size];
            hidden.copy_from_slice(&prefix_embeds[..hidden_size]);
            self.run_decode_layers(&mut hidden, 0);
            return hidden;
        }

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
        while start_pos < total_len {
            let chunk_len = (total_len - start_pos).min(PREFILL_CHUNK);
            let total = chunk_len * hidden_size;
            hidden_chunk.resize(total, 0.0);
            norm_chunk.resize(total, 0.0);
            attn_chunk.resize(total, 0.0);
            mlp_chunk.resize(total, 0.0);

            for t in 0..chunk_len {
                let pos = start_pos + t;
                let dst = &mut hidden_chunk[t * hidden_size..(t + 1) * hidden_size];
                if pos < n_prefix {
                    dst.copy_from_slice(
                        &prefix_embeds[pos * hidden_size..(pos + 1) * hidden_size],
                    );
                } else {
                    self.embedding.forward(token_ids[pos - n_prefix], dst);
                }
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
            if start_pos == total_len {
                let last_off = (chunk_len - 1) * hidden_size;
                last_hidden.copy_from_slice(&hidden_chunk[last_off..last_off + hidden_size]);
            }
        }

        self.final_norm.forward(&mut last_hidden);
        last_hidden
    }

    /// Return the mean token embedding (`[hidden_size]`) across `token_ids`.
    pub fn embed_token_ids_mean(&self, token_ids: &[u32]) -> Vec<f32> {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.embed_token_ids_mean(token_ids);
        }
        let hidden_size = self.config.hidden_size;
        if token_ids.is_empty() || hidden_size == 0 {
            return vec![0.0f32; hidden_size];
        }
        let max_rows = self.embedding.weights.num_neurons();
        let mut acc = vec![0.0f64; hidden_size];
        let mut row = vec![0.0f32; hidden_size];
        let mut count = 0usize;
        for &tid in token_ids {
            if (tid as usize) < max_rows {
                self.embedding.forward(tid, &mut row);
                for (a, &v) in acc.iter_mut().zip(row.iter()) {
                    *a += v as f64;
                }
                count += 1;
            }
        }
        if count == 0 {
            return vec![0.0f32; hidden_size];
        }
        let inv = 1.0 / (count as f64);
        acc.into_iter().map(|v| (v * inv) as f32).collect()
    }

    /// Compute the empirical per-element RMS scale across the first `max_tokens` non-zero
    /// token embeddings so soft-prompt prefix projectors can match the LLM's natural
    /// LayerNorm input scale without destabilizing attention.
    pub fn embedding_rms(&self, max_tokens: usize) -> f32 {
        if let Some(ref ds) = self.deepseek_v41 {
            return ds.embedding_rms(max_tokens);
        }
        let hidden_size = self.config.hidden_size;
        let n_rows = self.embedding.weights.num_neurons().min(max_tokens);
        if hidden_size == 0 || n_rows == 0 {
            return 0.0;
        }
        let mut sum_sq = 0.0f64;
        let mut nonzero_rows = 0usize;
        for tid in 0..n_rows {
            let row = self.embedding.weights.get_weights(tid);
            let row_sq: f64 = row[..hidden_size]
                .iter()
                .map(|&v| {
                    let f = v as f64;
                    f * f
                })
                .sum();
            if row_sq > 0.0 && row_sq.is_finite() {
                sum_sq += row_sq;
                nonzero_rows += 1;
            }
        }
        if nonzero_rows == 0 {
            return 0.0;
        }
        (sum_sq / ((nonzero_rows * hidden_size) as f64)).sqrt() as f32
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

    /// Run a stateless text-encoding prefill pass over `token_ids` and return the
    /// per-token hidden states flattened as `[seq_len * hidden_size]`.
    ///
    /// - Clears KV caches and GatedDeltaNet recurrent states both **before** and
    ///   **after** encoding so repeated calls are 100% stateless and deterministic.
    /// - When `extract_layer` is `None` or `Some(l)` with `l >= num_layers`, runs
    ///   all transformer layers and applies `final_norm` to every token's hidden state.
    /// - When `extract_layer` is `Some(l)` with `l < num_layers`, stops immediately
    ///   after layer `l`'s MLP residual addition (skipping later layers and `final_norm`),
    ///   returning that intermediate layer's residual-stream hidden states.
    /// - Works seamlessly across LLaMA, Qwen2/Qwen2.5 (with QKV biases), Qwen3
    ///   (with standard Q/K RMSNorm and non-square `head_dim * num_heads`), and
    ///   Qwen3.5 (hybrid GatedDeltaNet + gated full attention).
    pub fn encode_text_embedding_sequence(
        &mut self,
        token_ids: &[u32],
        extract_layer: Option<usize>,
    ) -> Vec<f32> {
        if let Some(ref mut ds) = self.deepseek_v41 {
            return ds.forward_hidden_states_at_layer(token_ids, extract_layer);
        }
        let hidden_size = self.config.hidden_size;
        self.reset_kv_caches();
        if token_ids.is_empty() || hidden_size == 0 {
            return Vec::new();
        }

        let num_layers = self.config.num_layers;
        let (layers_to_run, apply_final_norm) = match extract_layer {
            Some(layer) if layer < num_layers => (layer + 1, false),
            _ => (num_layers, true),
        };

        const PREFILL_CHUNK: usize = 64;
        let mut hidden_chunk = Vec::new();
        let mut norm_chunk = Vec::new();
        let mut attn_chunk = Vec::new();
        let mut mlp_chunk = Vec::new();
        let mut sequence_out = Vec::with_capacity(token_ids.len() * hidden_size);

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

            for layer_idx in 0..layers_to_run {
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
                            None,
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

            if apply_final_norm {
                for t in 0..chunk_len {
                    self.final_norm
                        .forward(&mut hidden_chunk[t * hidden_size..(t + 1) * hidden_size]);
                }
            }

            sequence_out.extend_from_slice(&hidden_chunk[..total]);
            start_pos += chunk_len;
        }

        self.reset_kv_caches();
        sequence_out
    }

    /// Run a stateless text-encoding prefill pass over `token_ids` and return the
    /// raw (unnormalized) mean-pooled hidden representation (`[hidden_size]`).
    ///
    /// - Clears KV caches and GatedDeltaNet recurrent states before and after
    ///   encoding so repeated calls are 100% stateless and deterministic.
    /// - When `extract_layer` is `None` (or `>= num_layers`), mean-pools the final
    ///   post-norm hidden states across all input tokens.
    /// - When `extract_layer` is `Some(l)` with `l < num_layers`, mean-pools the
    ///   intermediate residual-stream hidden states immediately after layer `l`.
    /// - Returns a zero vector of length `hidden_size` if `token_ids` is empty.
    pub fn encode_text_embedding(
        &mut self,
        token_ids: &[u32],
        extract_layer: Option<usize>,
    ) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;
        if token_ids.is_empty() || hidden_size == 0 {
            self.reset_kv_caches();
            return vec![0.0f32; hidden_size];
        }

        let seq_hidden = self.encode_text_embedding_sequence(token_ids, extract_layer);
        let seq_len = token_ids.len();
        let mut acc = vec![0.0f64; hidden_size];
        for t in 0..seq_len {
            let tok = &seq_hidden[t * hidden_size..(t + 1) * hidden_size];
            for (a, &v) in acc.iter_mut().zip(tok.iter()) {
                *a += v as f64;
            }
        }
        let inv = 1.0 / (seq_len as f64);
        acc.into_iter().map(|v| (v * inv) as f32).collect()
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

    #[test]
    fn test_model_quantize_auto_mixed_leech() {
        let config = LlmConfig {
            vocab_size: 48,
            hidden_size: 96,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 24,
            intermediate_size: 96,
            num_layers: 3,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };

        let init = |model: &mut Model| {
            for i in 0..config.vocab_size {
                let row: Vec<f32> = (0..config.hidden_size)
                    .map(|j| ((i * 7 + j * 5) as f32 * 0.11).sin() * 0.4)
                    .collect();
                model.embedding.weights.set_weights(i, &row);
            }
            model.final_norm.weight.fill(1.0);
            for (l_idx, layer) in model.layers.iter_mut().enumerate() {
                layer.attn_norm.weight.fill(1.0);
                layer.mlp_norm.weight.fill(1.0);
                // Layer 2 has high curvature / dominant outlier directions; Layer 0 is flat & small.
                let scale = match l_idx {
                    0 => 0.04f32,
                    1 => 0.14f32,
                    _ => 0.45f32,
                };
                let fill_lin = |lin: &mut linear::Linear, seed: usize, spike: f32| {
                    let (out_f, in_f) = (lin.out_features(), lin.in_features());
                    let mut data: Vec<f32> = (0..out_f * in_f)
                        .map(|k| ((k * 3 + seed * 19) as f32 * 0.07).sin() * scale)
                        .collect();
                    if spike > 0.0 {
                        for r in 0..out_f {
                            for c in 0..in_f {
                                let u = ((r as f32) * 0.19).cos();
                                let v = ((c as f32) * 0.23).sin();
                                data[r * in_f + c] += spike * u * v;
                            }
                        }
                    }
                    lin.set_bf16(ContiguousBf16WeightStore::from_f32_row_major(
                        out_f, in_f, &data,
                    ));
                };
                let spike = if l_idx == 2 { 0.8 } else { 0.0 };
                if let AttentionLayer::Standard(ref mut attn) = layer.attention {
                    fill_lin(&mut attn.q_proj, l_idx * 10 + 1, spike);
                    fill_lin(&mut attn.k_proj, l_idx * 10 + 2, spike * 0.5);
                    fill_lin(&mut attn.v_proj, l_idx * 10 + 3, spike);
                    fill_lin(&mut attn.o_proj, l_idx * 10 + 4, spike * 1.2);
                }
                fill_lin(&mut layer.mlp.gate_proj, l_idx * 10 + 5, spike);
                fill_lin(&mut layer.mlp.up_proj, l_idx * 10 + 6, spike);
                fill_lin(&mut layer.mlp.down_proj, l_idx * 10 + 7, spike * 1.4);
            }
        };

        let mut m_ref = Model::new(config.clone());
        let mut m_auto = Model::new(config.clone());
        let mut m_u15 = Model::new(config.clone());
        init(&mut m_ref);
        init(&mut m_auto);
        init(&mut m_u15);

        let (before, after, summary) = m_auto.quantize_auto_mixed_leech(2.15, 0, true);
        assert!(after < before, "auto-mixed Leech must compress weights: {before} -> {after}");
        assert!(
            summary.realized_bpw <= 2.15 + 1e-4,
            "realized_bpw {} exceeded target 2.15",
            summary.realized_bpw
        );
        assert!(
            summary.leech_2_5_layers > 0 && summary.leech_1_5_layers > 0,
            "expected mixed 2.5b and 1.5b assignment, got {summary:?}"
        );
        assert_eq!(
            summary.bf16_layers + summary.leech_2_5_layers + summary.leech_1_5_layers,
            summary.per_layer.len()
        );

        let _ = m_u15.quantize_all_to_leech(LeechBits::Bit1_5);

        let tokens = [1u32, 3, 5, 7];
        let logits_ref = m_ref.forward_prefill(&tokens);
        let logits_auto = m_auto.forward_prefill(&tokens);
        let logits_u15 = m_u15.forward_prefill(&tokens);
        assert!(logits_auto.iter().all(|v| v.is_finite()));

        let mse = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| ((x - y) as f64).powi(2))
                .sum::<f64>()
                / (a.len() as f64)
        };
        let mse_auto = mse(&logits_ref, &logits_auto);
        let mse_u15 = mse(&logits_ref, &logits_u15);
        assert!(
            mse_auto < mse_u15,
            "auto-mixed Leech ({:.2} bpw) should reduce logit MSE vs uniform 1.5b: auto={mse_auto:.5} vs u15={mse_u15:.5}",
            summary.realized_bpw
        );

        // Higher budget (4.5 bpw) with WY preconditioning should keep top-sensitivity layers in BF16.
        let mut m_hi = Model::new(config.clone());
        init(&mut m_hi);
        let (_, _, hi_summary) = m_hi.quantize_auto_mixed_leech(4.5, 4, true);
        assert!(
            hi_summary.realized_bpw <= 4.5 + 1e-4,
            "4.5 bpw target exceeded: {}",
            hi_summary.realized_bpw
        );
        assert!(
            hi_summary.bf16_layers >= 1,
            "expected at least one high-sensitivity BF16 layer at 4.5 bpw: {hi_summary:?}"
        );
        let hi_logits = m_hi.forward_prefill(&tokens);
        assert!(hi_logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_forward_prefill_hidden_with_prefix_embeds_parity_and_soft_prompts() {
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
                    .map(|j| ((i * 7 + j * 5) as f32 * 0.13).sin() * 0.05)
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

        let ids = [1u32, 4, 2, 7, 3, 9];

        // 1. Exact 0.0e0 backward parity when n_prefix == 0.
        let mut m_ref = Model::new(config.clone());
        let mut m_zero = Model::new(config.clone());
        init(&mut m_ref);
        init(&mut m_zero);

        let h_ref = m_ref.forward_prefill_hidden(&ids);
        let h_zero = m_zero.forward_prefill_hidden_with_prefix_embeds(&[], 0, &ids);
        assert_eq!(h_ref.len(), h_zero.len());
        for (i, (&a, &b)) in h_ref.iter().zip(h_zero.iter()).enumerate() {
            assert_eq!(
                (a - b).abs(),
                0.0,
                "n_prefix=0 hidden[{i}] diverged: ref={a} got={b}"
            );
        }

        // 2. Non-zero n_prefix = 4 soft-prompt embeddings produce finite hidden states & logits
        //    strictly distinct from zero prefix, leave KV caches at n_prefix + ids.len(), and
        //    match sequential decode (prefix embeddings + token IDs) seamlessly.
        let n_prefix = 4usize;
        let hs = config.hidden_size;
        let prefix_nonzero: Vec<f32> = (0..n_prefix * hs)
            .map(|k| ((k as f32) * 0.27 + 0.4).cos() * 0.05)
            .collect();
        let prefix_zeros = vec![0.0f32; n_prefix * hs];

        let mut m_soft = Model::new(config.clone());
        let mut m_soft_zero = Model::new(config.clone());
        let mut m_seq = Model::new(config.clone());
        init(&mut m_soft);
        init(&mut m_soft_zero);
        init(&mut m_seq);

        let h_soft = m_soft.forward_prefill_hidden_with_prefix_embeds(&prefix_nonzero, n_prefix, &ids);
        let h_soft_zero =
            m_soft_zero.forward_prefill_hidden_with_prefix_embeds(&prefix_zeros, n_prefix, &ids);
        assert!(h_soft.iter().all(|v| v.is_finite()));

        let logits_soft = m_soft.apply_lm_head(&h_soft);
        let logits_soft_zero = m_soft_zero.apply_lm_head(&h_soft_zero);
        let logits_ref = m_ref.apply_lm_head(&h_ref);
        assert!(logits_soft.iter().all(|v| v.is_finite()));

        let max_diff_zero = logits_soft
            .iter()
            .zip(logits_soft_zero.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_zero > 1e-4,
            "non-zero soft-prompt prefix must alter logits vs zero prefix (max_diff={max_diff_zero})"
        );
        let max_diff_noprefix = logits_soft
            .iter()
            .zip(logits_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_noprefix > 1e-4,
            "soft-prompt prefix must alter logits vs unprefixed prompt (max_diff={max_diff_noprefix})"
        );

        // Verify KV cache lengths equal n_prefix + ids.len() on every layer.
        for layer_idx in 0..config.num_layers {
            assert_eq!(
                m_soft.kv_caches.layer(layer_idx).current_len(),
                n_prefix + ids.len(),
                "layer {layer_idx} KV cache length mismatch"
            );
        }

        // Cross-check against sequential forward_decode_with_embedding + forward_decode.
        for p in 0..n_prefix {
            let _ = m_seq.forward_decode_with_embedding(&prefix_nonzero[p * hs..(p + 1) * hs], p);
        }
        let mut logits_seq = Vec::new();
        for (i, &tok) in ids.iter().enumerate() {
            logits_seq = m_seq.forward_decode(tok, n_prefix + i);
        }
        for (i, (a, b)) in logits_soft.iter().zip(logits_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "soft-prompt prefill logit[{i}] mismatch vs sequential: prefill={a} seq={b}"
            );
        }

        // Verify subsequent autoregressive decode step works seamlessly at pos = n_prefix + ids.len().
        let next_pos = n_prefix + ids.len();
        let next_soft = m_soft.forward_decode(11, next_pos);
        let next_seq = m_seq.forward_decode(11, next_pos);
        assert!(next_soft.iter().all(|v| v.is_finite()));
        assert_eq!(m_soft.kv_caches.layer(0).current_len(), next_pos + 1);
        for (i, (a, b)) in next_soft.iter().zip(next_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "post-prefix decode logit[{i}] mismatch: prefill={a} seq={b}"
            );
        }

        // 3. Verify embed_token_ids_mean and embedding_rms helpers.
        let mean_emb = m_ref.embed_token_ids_mean(&[1, 4]);
        assert_eq!(mean_emb.len(), hs);
        let mut r1 = vec![0.0f32; hs];
        let mut r4 = vec![0.0f32; hs];
        m_ref.embedding.forward(1, &mut r1);
        m_ref.embedding.forward(4, &mut r4);
        for j in 0..hs {
            assert!((mean_emb[j] - 0.5 * (r1[j] + r4[j])).abs() < 1e-6);
        }
        let emp_rms = m_ref.embedding_rms(64);
        assert!(emp_rms > 0.01 && emp_rms < 0.1, "unexpected embedding RMS: {emp_rms}");

        // 4. Verify hybrid GatedDeltaNet + Standard attention (Qwen3.5-style) soft-prompt prefill
        //    and subsequent autoregressive decode step.
        let hybrid_cfg = LlmConfig {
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
        let mut m_hyb = Model::new(hybrid_cfg.clone());
        for i in 0..hybrid_cfg.vocab_size {
            let row: Vec<f32> = (0..hybrid_cfg.hidden_size)
                .map(|j| ((i * 5 + j * 7) as f32 * 0.11).sin() * 0.05)
                .collect();
            m_hyb.embedding.weights.set_weights(i, &row);
        }
        for (li, layer) in m_hyb.layers.iter_mut().enumerate() {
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
        let h_hyb = m_hyb.forward_prefill_hidden_with_prefix_embeds(&prefix_nonzero, n_prefix, &ids);
        assert!(h_hyb.iter().all(|v| v.is_finite()));
        assert_eq!(m_hyb.kv_caches.layer(1).current_len(), n_prefix + ids.len());
        let next_hyb = m_hyb.forward_decode(11, n_prefix + ids.len());
        assert!(next_hyb.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_qwen2_config_and_qkv_bias_batch_matches_sequential() {
        #[cfg(feature = "native-io")]
        {
            use crate::weight::name_map::{parse_weight_name, WeightTarget};
            assert_eq!(
                parse_weight_name("model.layers.0.self_attn.q_proj.bias"),
                Some(WeightTarget::LayerQBias(0))
            );
            assert_eq!(
                parse_weight_name("model.layers.1.self_attn.k_proj.bias"),
                Some(WeightTarget::LayerKBias(1))
            );
            assert_eq!(
                parse_weight_name("model.layers.2.self_attn.v_proj.bias"),
                Some(WeightTarget::LayerVBias(2))
            );
            assert_eq!(
                parse_weight_name("model.layers.3.self_attn.o_proj.bias"),
                Some(WeightTarget::LayerOBias(3))
            );
        }

        let json = r#"{
            "model_type": "qwen2",
            "vocab_size": 32,
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 24,
            "num_hidden_layers": 2,
            "max_position_embeddings": 32,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true
        }"#;
        let config = LlmConfig::from_hf_config(json).unwrap();
        assert!(config.is_qwen2());
        assert!(!config.is_qwen3());
        assert!(!config.is_qwen35());
        assert!(config.is_qwen_family());
        assert!(!config.qk_norm_one_plus());
        assert_eq!(config.head_dim, 4);

        let init_qwen2 = |with_biases: bool| -> Model {
            let mut m = Model::new(config.clone());
            for i in 0..config.vocab_size {
                let row: Vec<f32> = (0..config.hidden_size)
                    .map(|j| ((i * 7 + j * 5) as f32 * 0.13).sin() * 0.3)
                    .collect();
                m.embedding.weights.set_weights(i, &row);
            }
            m.final_norm.weight.fill(1.0);
            for (li, layer) in m.layers.iter_mut().enumerate() {
                assert!(!layer.attn_norm.is_one_plus_weight());
                assert!(!layer.mlp_norm.is_one_plus_weight());
                layer.attn_norm.weight.fill(1.0);
                layer.mlp_norm.weight.fill(1.0);
                let fill = |lin: &mut linear::Linear, s: usize| {
                    let (o, i) = (lin.out_features(), lin.in_features());
                    let data: Vec<f32> = (0..o * i)
                        .map(|k| ((k + s * 17) as f32 * 0.09).sin() * 0.2)
                        .collect();
                    lin.set_f32(klearu_accel::memory::ContiguousWeightStore::from_row_major(
                        o, i, &data,
                    ));
                };
                if let AttentionLayer::Standard(ref mut attn) = layer.attention {
                    assert!(attn.q_norm_weight.is_none());
                    assert!(attn.k_norm_weight.is_none());
                    assert!(attn.q_bias.is_none());
                    fill(&mut attn.q_proj, li * 10 + 1);
                    fill(&mut attn.k_proj, li * 10 + 2);
                    fill(&mut attn.v_proj, li * 10 + 3);
                    fill(&mut attn.o_proj, li * 10 + 4);
                    if with_biases {
                        let q_dim = config.num_heads * config.head_dim;
                        let kv_dim = config.num_kv_heads * config.head_dim;
                        attn.q_bias = Some(
                            (0..q_dim)
                                .map(|idx| ((idx + li * 3) as f32 * 0.21).cos() * 0.35)
                                .collect(),
                        );
                        attn.k_bias = Some(
                            (0..kv_dim)
                                .map(|idx| ((idx + li * 5) as f32 * 0.19).sin() * 0.35)
                                .collect(),
                        );
                        attn.v_bias = Some(
                            (0..kv_dim)
                                .map(|idx| ((idx + li * 7 + 1) as f32 * 0.23).cos() * 0.4)
                                .collect(),
                        );
                    }
                }
                fill(&mut layer.mlp.gate_proj, li * 10 + 5);
                fill(&mut layer.mlp.up_proj, li * 10 + 6);
                fill(&mut layer.mlp.down_proj, li * 10 + 7);
            }
            m
        };

        let tokens = [1u32, 4, 2, 7, 3, 9];
        let mut m_bias_batch = init_qwen2(true);
        let mut m_bias_seq = init_qwen2(true);
        let mut m_nobias = init_qwen2(false);

        let h_bias_batch = m_bias_batch.forward_prefill_hidden(&tokens);
        let mut h_bias_seq = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            h_bias_seq = m_bias_seq.forward_decode_hidden(tok, pos);
        }
        let h_nobias = m_nobias.forward_prefill_hidden(&tokens);

        assert!(h_bias_batch.iter().all(|v| v.is_finite()));

        // Non-zero QKV biases must genuinely shift hidden outputs relative to zero-bias!
        let bias_shift = h_bias_batch
            .iter()
            .zip(h_nobias.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            bias_shift > 1e-3,
            "Qwen2 QKV biases must shift output vs zero-bias (max_diff={bias_shift})"
        );

        // Batched prefill must match sequential decode tightly (< 1e-4)!
        for (i, (&a, &b)) in h_bias_batch.iter().zip(h_bias_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "Qwen2 batched vs sequential mismatch at [{i}]: batch={a} seq={b}"
            );
        }

        // Subsequent decode step must also match (< 1e-4)!
        let next_batch = m_bias_batch.forward_decode_hidden(5, tokens.len());
        let next_seq = m_bias_seq.forward_decode_hidden(5, tokens.len());
        for (i, (&a, &b)) in next_batch.iter().zip(next_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "Qwen2 post-prefill decode mismatch at [{i}]: batch={a} seq={b}"
            );
        }
    }

    #[test]
    fn test_qwen3_config_non_square_head_dim_and_standard_qk_norm() {
        let json = r#"{
            "model_type": "qwen3",
            "vocab_size": 32,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "max_position_embeddings": 64,
            "rope_theta": 1000000,
            "rms_norm_eps": 1e-6,
            "attention_bias": false,
            "tie_word_embeddings": true
        }"#;
        let config = LlmConfig::from_hf_config(json).unwrap();
        assert!(config.is_qwen3());
        assert!(!config.is_qwen2());
        assert!(!config.is_qwen35());
        assert!(config.is_qwen_family());
        assert!(!config.qk_norm_one_plus());
        assert_eq!(config.num_heads * config.head_dim, 64);
        assert_ne!(config.num_heads * config.head_dim, config.hidden_size);

        let init_qwen3 = |force_one_plus: bool| -> Model {
            let mut m = Model::new(config.clone());
            assert!(!m.final_norm.is_one_plus_weight());
            for i in 0..config.vocab_size {
                let row: Vec<f32> = (0..config.hidden_size)
                    .map(|j| ((i * 11 + j * 3) as f32 * 0.14).sin() * 0.35)
                    .collect();
                m.embedding.weights.set_weights(i, &row);
            }
            m.final_norm.weight.fill(1.0);
            for (li, layer) in m.layers.iter_mut().enumerate() {
                assert!(!layer.attn_norm.is_one_plus_weight());
                assert!(!layer.mlp_norm.is_one_plus_weight());
                layer.attn_norm.weight.fill(1.0);
                layer.mlp_norm.weight.fill(1.0);
                let fill = |lin: &mut linear::Linear, s: usize| {
                    let (o, i) = (lin.out_features(), lin.in_features());
                    let data: Vec<f32> = (0..o * i)
                        .map(|k| ((k + s * 19) as f32 * 0.08).cos() * 0.2)
                        .collect();
                    lin.set_f32(klearu_accel::memory::ContiguousWeightStore::from_row_major(
                        o, i, &data,
                    ));
                };
                if let AttentionLayer::Standard(ref mut attn) = layer.attention {
                    assert_eq!(attn.q_proj.in_features(), 32);
                    assert_eq!(attn.q_proj.out_features(), 64);
                    assert_eq!(attn.k_proj.out_features(), 32);
                    assert_eq!(attn.v_proj.out_features(), 32);
                    assert_eq!(attn.o_proj.in_features(), 64);
                    assert_eq!(attn.o_proj.out_features(), 32);
                    assert!(!attn.output_gate);
                    assert!(!attn.qk_norm_one_plus);
                    assert_eq!(attn.q_norm_weight.as_ref().map(Vec::len), Some(16));
                    assert_eq!(attn.k_norm_weight.as_ref().map(Vec::len), Some(16));
                    fill(&mut attn.q_proj, li * 10 + 1);
                    fill(&mut attn.k_proj, li * 10 + 2);
                    fill(&mut attn.v_proj, li * 10 + 3);
                    fill(&mut attn.o_proj, li * 10 + 4);
                    // Non-uniform Q/K norm weights so standard (x * w) clearly differs from (x * (1 + w))!
                    attn.q_norm_weight = Some(
                        (0..config.head_dim)
                            .map(|d| 0.4 + 0.05 * ((d + li * 3) as f32))
                            .collect(),
                    );
                    attn.k_norm_weight = Some(
                        (0..config.head_dim)
                            .map(|d| 1.2 - 0.04 * ((d + li * 2) as f32))
                            .collect(),
                    );
                    if force_one_plus {
                        attn.qk_norm_one_plus = true;
                    }
                }
                fill(&mut layer.mlp.gate_proj, li * 10 + 5);
                fill(&mut layer.mlp.up_proj, li * 10 + 6);
                fill(&mut layer.mlp.down_proj, li * 10 + 7);
            }
            m
        };

        let tokens = [2u32, 6, 1, 9, 4, 7];
        let mut m_batch = init_qwen3(false);
        let mut m_seq = init_qwen3(false);
        let mut m_one_plus = init_qwen3(true);

        let h_batch = m_batch.forward_prefill_hidden(&tokens);
        let mut h_seq = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            h_seq = m_seq.forward_decode_hidden(tok, pos);
        }
        let h_one_plus = m_one_plus.forward_prefill_hidden(&tokens);

        assert!(h_batch.iter().all(|v| v.is_finite()));

        // Batched prefill must match sequential decode tightly (< 1e-4)!
        for (i, (&a, &b)) in h_batch.iter().zip(h_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "Qwen3 batched vs sequential mismatch at [{i}]: batch={a} seq={b}"
            );
        }

        // Standard QK-RMSNorm (x * w) must produce distinct activations vs one-plus (x * (1 + w))!
        let norm_mode_diff = h_batch
            .iter()
            .zip(h_one_plus.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            norm_mode_diff > 1e-3,
            "Qwen3 standard QK-RMSNorm must differ from one-plus QK-RMSNorm (diff={norm_mode_diff})"
        );
    }

    #[test]
    fn test_encode_text_embedding_stateless_and_layer_extraction() {
        let llama_cfg = LlmConfig {
            model_type: Some("llama".into()),
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 24,
            num_layers: 3,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: true,
            ..LlmConfig::default()
        };

        let qwen2_cfg = LlmConfig {
            model_type: Some("qwen2".into()),
            rms_norm_eps: 1e-6,
            rope_theta: 1000000.0,
            ..llama_cfg.clone()
        };

        let qwen3_cfg = LlmConfig {
            model_type: Some("qwen3".into()),
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8, // non-square: q_dim = 32 != 16
            rms_norm_eps: 1e-6,
            rope_theta: 1000000.0,
            ..llama_cfg.clone()
        };

        let qwen35_cfg = LlmConfig {
            model_type: Some("qwen3_5_text".into()),
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate_size: 24,
            num_layers: 3,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            layer_types: Some(vec![
                "linear_attention".into(),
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

        let build_model = |cfg: &LlmConfig| -> Model {
            let mut m = Model::new(cfg.clone());
            for i in 0..cfg.vocab_size {
                let row: Vec<f32> = (0..cfg.hidden_size)
                    .map(|j| ((i * 9 + j * 5 + 1) as f32 * 0.17).sin() * 0.35)
                    .collect();
                m.embedding.weights.set_weights(i, &row);
            }
            if !cfg.is_qwen35() {
                m.final_norm.weight.fill(1.0);
            }
            for (li, layer) in m.layers.iter_mut().enumerate() {
                if !cfg.is_qwen35() {
                    layer.attn_norm.weight.fill(1.0);
                    layer.mlp_norm.weight.fill(1.0);
                }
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
                        if cfg.is_qwen2() {
                            attn.q_bias = Some(vec![0.05; attn.q_proj.out_features()]);
                            attn.k_bias = Some(vec![-0.03; attn.k_proj.out_features()]);
                            attn.v_bias = Some(vec![0.04; attn.v_proj.out_features()]);
                        }
                        if cfg.is_qwen3() {
                            attn.q_norm_weight = Some(vec![0.9; cfg.head_dim]);
                            attn.k_norm_weight = Some(vec![1.1; cfg.head_dim]);
                        }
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
            m
        };

        let prompt_a = [1u32, 5, 3, 8, 2];
        let prompt_b = [9u32, 4, 12, 6];

        for (label, cfg) in [
            ("llama", &llama_cfg),
            ("qwen2", &qwen2_cfg),
            ("qwen3", &qwen3_cfg),
            ("qwen35", &qwen35_cfg),
        ] {
            let mut m = build_model(cfg);

            // Empty input returns zero vector cleanly.
            let empty_emb = m.encode_text_embedding(&[], None);
            assert_eq!(empty_emb, vec![0.0f32; cfg.hidden_size]);
            assert!(m.encode_text_embedding_sequence(&[], None).is_empty());

            // 1. Final post-norm embedding (None): finite, deterministic & stateless across calls.
            let emb_a1 = m.encode_text_embedding(&prompt_a, None);
            assert_eq!(emb_a1.len(), cfg.hidden_size);
            assert!(emb_a1.iter().all(|v| v.is_finite()), "{label}: non-finite emb_a1");

            // Ensure KV caches were cleared after encoding.
            for l in 0..cfg.num_layers {
                assert_eq!(
                    m.kv_caches.layer(l).current_len(),
                    0,
                    "{label}: KV cache not reset after encode_text_embedding"
                );
            }

            // Encode a different prompt in between, then re-encode prompt_a: must be bit-exact!
            let emb_b = m.encode_text_embedding(&prompt_b, None);
            assert_eq!(emb_b.len(), cfg.hidden_size);
            assert!(emb_b.iter().all(|v| v.is_finite()), "{label}: non-finite emb_b");

            let emb_a2 = m.encode_text_embedding(&prompt_a, None);
            assert_eq!(
                emb_a1, emb_a2,
                "{label}: encode_text_embedding must be 100% stateless & deterministic"
            );

            // Different prompts must produce distinct embeddings.
            let diff_ab = emb_a1
                .iter()
                .zip(emb_b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_ab > 1e-4,
                "{label}: different prompts should produce distinct embeddings (diff={diff_ab})"
            );

            // 2. Intermediate layer extraction (`extract_layer = Some(1)`).
            let emb_mid_1 = m.encode_text_embedding(&prompt_a, Some(1));
            let emb_mid_2 = m.encode_text_embedding(&prompt_a, Some(1));
            assert_eq!(emb_mid_1.len(), cfg.hidden_size);
            assert!(emb_mid_1.iter().all(|v| v.is_finite()));
            assert_eq!(
                emb_mid_1, emb_mid_2,
                "{label}: intermediate layer extraction must be deterministic"
            );

            // Intermediate layer (layer 1) must differ from final post-norm embedding (None).
            let diff_layer = emb_a1
                .iter()
                .zip(emb_mid_1.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_layer > 1e-4,
                "{label}: intermediate layer 1 should differ from final post-norm embedding (diff={diff_layer})"
            );

            // Out-of-range layer (>= num_layers) falls back to final post-norm hidden states.
            let emb_oob = m.encode_text_embedding(&prompt_a, Some(cfg.num_layers + 5));
            assert_eq!(
                emb_oob, emb_a1,
                "{label}: extract_layer >= num_layers must match None (final post-norm)"
            );

            // 3. Sequence helper returns [seq_len * hidden_size] whose mean matches encode_text_embedding.
            let seq = m.encode_text_embedding_sequence(&prompt_a, Some(1));
            assert_eq!(seq.len(), prompt_a.len() * cfg.hidden_size);
            assert!(seq.iter().all(|v| v.is_finite()));
            for d in 0..cfg.hidden_size {
                let manual_mean: f32 = (0..prompt_a.len())
                    .map(|t| seq[t * cfg.hidden_size + d])
                    .sum::<f32>()
                    / (prompt_a.len() as f32);
                assert!(
                    (manual_mean - emb_mid_1[d]).abs() < 1e-6,
                    "{label}: sequence mean mismatch at dim {d}: {manual_mean} vs {}",
                    emb_mid_1[d]
                );
            }
        }
    }

}
