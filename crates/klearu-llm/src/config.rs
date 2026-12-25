use serde::{Deserialize, Serialize};

use crate::error::{LlmError, Result};

/// Layer type for hybrid attention models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    /// Standard full attention (LLaMA-style or Qwen3.5 gated full attention).
    FullAttention,
    /// GatedDeltaNet linear attention (Qwen3.5).
    LinearAttention,
}

/// Static per-layer attention mode in DeepSeek-V4.1's Compressed Sparse Attention 2 (CSA2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Csa2LayerMode {
    /// Local sliding-window attention (`compress_ratios[i] == 0`, e.g., layers 0..2).
    SlidingWindow,
    /// Global anchor layer (`i in kv_source_layer_ids`): computes & caches compressed KV + indexer keys + top-K indices.
    Full,
    /// Re-indexing layer (`i in index_source_layer_ids`): borrows shared KV & indexer keys, computes fresh top-K indices.
    Reindex,
    /// Reuse layer: borrows both shared KV and top-K sparse indices from earlier source layers.
    Reuse,
}

/// DeepSeek-V4.1 checkpoint quantization configuration (`quantization_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepseekV41QuantConfig {
    #[serde(default = "default_fp8_quant_method")]
    pub quant_method: String,
    #[serde(default = "default_dynamic_activation")]
    pub activation_scheme: String,
    #[serde(default = "default_weight_block_size")]
    pub weight_block_size: [usize; 2],
    #[serde(default = "default_scale_fmt")]
    pub scale_fmt: String,
    #[serde(default = "default_expert_dtype")]
    pub expert_dtype: String,
}

fn default_fp8_quant_method() -> String {
    "fp8".to_string()
}
fn default_dynamic_activation() -> String {
    "dynamic".to_string()
}
fn default_weight_block_size() -> [usize; 2] {
    [32, 32]
}
fn default_scale_fmt() -> String {
    "ue8m0".to_string()
}
fn default_expert_dtype() -> String {
    "fp4".to_string()
}

impl Default for DeepseekV41QuantConfig {
    fn default() -> Self {
        Self {
            quant_method: default_fp8_quant_method(),
            activation_scheme: default_dynamic_activation(),
            weight_block_size: default_weight_block_size(),
            scale_fmt: default_scale_fmt(),
            expert_dtype: default_expert_dtype(),
        }
    }
}

/// YaRN RoPE scaling parameters for DeepSeek-V4.1 compressed attention layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepseekRopeScalingConfig {
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default = "default_ds41_rope_factor")]
    pub factor: f32,
    #[serde(default = "default_ds41_beta_fast")]
    pub beta_fast: f32,
    #[serde(default = "default_ds41_beta_slow")]
    pub beta_slow: f32,
    #[serde(default = "default_ds41_orig_max_pos", alias = "original_seq_len")]
    pub original_max_position_embeddings: usize,
}

fn default_ds41_rope_factor() -> f32 { 16.0 }
fn default_ds41_beta_fast() -> f32 { 32.0 }
fn default_ds41_beta_slow() -> f32 { 1.0 }
fn default_ds41_orig_max_pos() -> usize { 65536 }

impl Default for DeepseekRopeScalingConfig {
    fn default() -> Self {
        Self {
            rope_type: Some("yarn".to_string()),
            factor: default_ds41_rope_factor(),
            beta_fast: default_ds41_beta_fast(),
            beta_slow: default_ds41_beta_slow(),
            original_max_position_embeddings: default_ds41_orig_max_pos(),
        }
    }
}

/// Architecture-specific configuration for `DeepSeek-V4.1-Flash` (`model_type: "deepseek_v41"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepseekV41Config {
    #[serde(default = "default_ds41_moe_intermediate")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_ds41_qk_rope_head_dim")]
    pub qk_rope_head_dim: usize,
    #[serde(default = "default_ds41_q_lora_rank")]
    pub q_lora_rank: usize,
    #[serde(default)]
    pub kv_lora_rank: usize,
    #[serde(default = "default_ds41_o_lora_rank")]
    pub o_lora_rank: usize,
    #[serde(default = "default_ds41_o_groups")]
    pub o_groups: usize,
    #[serde(default = "default_ds41_swiglu_limit")]
    pub swiglu_limit: f32,
    #[serde(default = "default_ds41_n_routed_experts", alias = "num_local_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_ds41_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_ds41_n_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default = "default_ds41_routed_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_ds41_scoring_func")]
    pub scoring_func: String,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_one_usize")]
    pub n_group: usize,
    #[serde(default = "default_one_usize")]
    pub topk_group: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_ds41_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_ds41_sinkhorn_iters")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_ds41_hc_eps")]
    pub hc_eps: f32,
    #[serde(default = "default_ds41_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_ds41_compress_rope_theta")]
    pub compress_rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<DeepseekRopeScalingConfig>,
    #[serde(default = "default_ds41_index_topk")]
    pub index_topk: usize,
    #[serde(default = "default_ds41_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "default_ds41_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default, alias = "candidate_source_layer")]
    pub candidate_source_layer_id: Option<usize>,
    #[serde(default)]
    pub candidate_topk_blocks: usize,
    #[serde(default)]
    pub candidate_block_size: usize,
    #[serde(default)]
    pub compress_ratios: Vec<usize>,
    #[serde(default)]
    pub kv_source_layer_ids: Vec<usize>,
    #[serde(default)]
    pub index_source_layer_ids: Vec<usize>,
    #[serde(default = "default_ds41_engram_layers")]
    pub engram_layer_ids: Vec<usize>,
    #[serde(default)]
    pub engram_num_embeddings: Vec<usize>,
    #[serde(default = "default_ds41_engram_max_ngram")]
    pub engram_max_ngram_size: usize,
    #[serde(default = "default_ds41_engram_vocab_size")]
    pub engram_vocab_size: usize,
    #[serde(default = "default_ds41_engram_heads", alias = "engram_n_heads")]
    pub engram_n_heads_per_ngram: usize,
    #[serde(default = "default_ds41_engram_head_dim", alias = "engram_head_dim")]
    pub engram_embed_dim: usize,
    #[serde(default = "default_ds41_engram_pad_token_id", alias = "engram_pad_id")]
    pub engram_pad_token_id: u32,
    #[serde(default = "default_ds41_engram_compressed_vocab_size")]
    pub engram_compressed_vocab_size: usize,
    #[serde(default = "default_ds41_engram_clamp")]
    pub engram_clamp_value: f32,
    #[serde(default = "default_ds41_image_token_id")]
    pub image_token_id: u32,
    /// Native DeepSeek-V4.1 DSpark Multi-Token Prediction (MTP) stage count (`mtp.0..mtp.{N-1}`).
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    /// Number of parallel draft tokens proposed per DSpark MTP forward pass (official: `5`).
    #[serde(default)]
    pub dspark_block_size: usize,
    /// Masked placeholder token ID placed in draft slots `1..dspark_block_size` (official: `128799`).
    #[serde(default = "default_ds41_dspark_noise_token_id")]
    pub dspark_noise_token_id: u32,
    /// Main backbone layer indices whose pre-attention stream means feed `mtp.0.main_proj` (official: `[37, 38, 39]`).
    #[serde(default)]
    pub dspark_target_layer_ids: Vec<usize>,
    /// Low-rank bottleneck dimension of `mtp.{last}.markov_head` (official: `256`).
    #[serde(default = "default_ds41_dspark_markov_rank")]
    pub dspark_markov_rank: usize,
    /// Number of routed MXFP4 experts per DSpark MTP stage (official: `128`).
    #[serde(default = "default_ds41_dspark_n_routed_experts")]
    pub dspark_n_routed_experts: usize,
    /// Active top-K routed experts per token inside each DSpark MTP stage (official: `3`).
    #[serde(default = "default_ds41_dspark_experts_per_tok")]
    pub dspark_num_experts_per_tok: usize,
    #[serde(default)]
    pub quantization: Option<DeepseekV41QuantConfig>,
}

fn default_true() -> bool { true }
fn default_ds41_moe_intermediate() -> usize { 2304 }
fn default_ds41_qk_rope_head_dim() -> usize { 64 }
fn default_ds41_q_lora_rank() -> usize { 1280 }
fn default_ds41_o_lora_rank() -> usize { 1024 }
fn default_ds41_o_groups() -> usize { 8 }
fn default_ds41_swiglu_limit() -> f32 { 10.0 }
fn default_ds41_n_routed_experts() -> usize { 384 }
fn default_ds41_experts_per_tok() -> usize { 6 }
fn default_ds41_n_shared_experts() -> usize { 1 }
fn default_ds41_routed_scaling() -> f32 { 1.5 }
fn default_ds41_scoring_func() -> String { "sqrtsoftplus".to_string() }
fn default_one_usize() -> usize { 1 }
fn default_ds41_hc_mult() -> usize { 4 }
fn default_ds41_sinkhorn_iters() -> usize { 20 }
fn default_ds41_hc_eps() -> f32 { 1e-6 }
fn default_ds41_sliding_window() -> usize { 128 }
fn default_ds41_compress_rope_theta() -> f32 { 160000.0 }
fn default_ds41_index_topk() -> usize { 512 }
fn default_ds41_index_n_heads() -> usize { 32 }
fn default_ds41_index_head_dim() -> usize { 128 }
fn default_ds41_engram_layers() -> Vec<usize> { vec![1, 14] }
fn default_ds41_engram_max_ngram() -> usize { 4 }
fn default_ds41_engram_vocab_size() -> usize { 16_000_000 }
fn default_ds41_engram_heads() -> usize { 8 }
fn default_ds41_engram_head_dim() -> usize { 256 }
fn default_ds41_engram_pad_token_id() -> u32 { 2 }
fn default_ds41_engram_compressed_vocab_size() -> usize { 99092 }
fn default_ds41_engram_clamp() -> f32 { 1e-6 }
fn default_ds41_image_token_id() -> u32 { 129264 }
fn default_ds41_dspark_noise_token_id() -> u32 { 128799 }
fn default_ds41_dspark_markov_rank() -> usize { 256 }
fn default_ds41_dspark_n_routed_experts() -> usize { 128 }
fn default_ds41_dspark_experts_per_tok() -> usize { 3 }

impl Default for DeepseekV41Config {
    fn default() -> Self {
        Self {
            moe_intermediate_size: default_ds41_moe_intermediate(),
            qk_rope_head_dim: default_ds41_qk_rope_head_dim(),
            q_lora_rank: default_ds41_q_lora_rank(),
            kv_lora_rank: 0,
            o_lora_rank: default_ds41_o_lora_rank(),
            o_groups: default_ds41_o_groups(),
            swiglu_limit: default_ds41_swiglu_limit(),
            n_routed_experts: default_ds41_n_routed_experts(),
            num_experts_per_tok: default_ds41_experts_per_tok(),
            n_shared_experts: default_ds41_n_shared_experts(),
            routed_scaling_factor: default_ds41_routed_scaling(),
            scoring_func: default_ds41_scoring_func(),
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
            first_k_dense_replace: 0,
            hc_mult: default_ds41_hc_mult(),
            hc_sinkhorn_iters: default_ds41_sinkhorn_iters(),
            hc_eps: default_ds41_hc_eps(),
            sliding_window: default_ds41_sliding_window(),
            compress_rope_theta: default_ds41_compress_rope_theta(),
            rope_scaling: None,
            index_topk: default_ds41_index_topk(),
            index_n_heads: default_ds41_index_n_heads(),
            index_head_dim: default_ds41_index_head_dim(),
            candidate_source_layer_id: None,
            candidate_topk_blocks: 0,
            candidate_block_size: 0,
            compress_ratios: Vec::new(),
            kv_source_layer_ids: Vec::new(),
            index_source_layer_ids: Vec::new(),
            engram_layer_ids: default_ds41_engram_layers(),
            engram_num_embeddings: Vec::new(),
            engram_max_ngram_size: default_ds41_engram_max_ngram(),
            engram_vocab_size: default_ds41_engram_vocab_size(),
            engram_n_heads_per_ngram: default_ds41_engram_heads(),
            engram_embed_dim: default_ds41_engram_head_dim(),
            engram_pad_token_id: default_ds41_engram_pad_token_id(),
            engram_compressed_vocab_size: default_ds41_engram_compressed_vocab_size(),
            engram_clamp_value: default_ds41_engram_clamp(),
            image_token_id: default_ds41_image_token_id(),
            num_nextn_predict_layers: 0,
            dspark_block_size: 0,
            dspark_noise_token_id: default_ds41_dspark_noise_token_id(),
            dspark_target_layer_ids: Vec::new(),
            dspark_markov_rank: default_ds41_dspark_markov_rank(),
            dspark_n_routed_experts: default_ds41_dspark_n_routed_experts(),
            dspark_num_experts_per_tok: default_ds41_dspark_experts_per_tok(),
            quantization: None,
        }
    }
}

/// LLaMA-compatible model configuration, extended for Qwen2 / Qwen2.5, Qwen3, Qwen3.5,
/// and DeepSeek-V4.1-Flash (`deepseek_v41`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    #[serde(alias = "num_attention_heads")]
    pub num_heads: usize,
    #[serde(alias = "num_key_value_heads")]
    pub num_kv_heads: usize,
    #[serde(default)]
    pub head_dim: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    #[serde(alias = "num_hidden_layers")]
    pub num_layers: usize,
    #[serde(alias = "max_position_embeddings", default = "default_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Whether attention projections include bias terms (e.g., Qwen2 / Qwen2.5 QKV biases).
    /// Even when omitted or `false` in `config.json`, the weight loader automatically
    /// attaches any `self_attn.{q,k,v,o}_proj.bias` tensors found in safetensors files.
    #[serde(default)]
    pub attention_bias: bool,

    // --- Qwen-family / hybrid architecture fields ---

    /// Model type identifier (e.g., "llama", "qwen2", "qwen3", "qwen3_5_text").
    #[serde(default)]
    pub model_type: Option<String>,

    /// Per-layer attention type: "linear_attention" or "full_attention".
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    /// Interval between full attention layers (default 4).
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,

    /// Number of key heads for linear attention layers.
    #[serde(default)]
    pub linear_num_key_heads: usize,

    /// Number of value heads for linear attention layers.
    #[serde(default)]
    pub linear_num_value_heads: usize,

    /// Key head dimension for linear attention layers.
    #[serde(default)]
    pub linear_key_head_dim: usize,

    /// Value head dimension for linear attention layers.
    #[serde(default)]
    pub linear_value_head_dim: usize,

    /// Depthwise conv kernel size for linear attention (default 4).
    #[serde(default = "default_conv_kernel_dim")]
    pub linear_conv_kernel_dim: usize,

    /// Whether full-attention layers use a sigmoid output gate (doubled q_proj).
    #[serde(default)]
    pub attn_output_gate: bool,

    /// Nested rope_parameters for partial rotation factor etc.
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,

    /// Optional DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`) architecture config.
    #[serde(default)]
    pub deepseek_v41: Option<DeepseekV41Config>,
}

/// Nested RoPE configuration (Qwen3.5 style).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_rope_theta_nested")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
}

/// Wrapper for nested HuggingFace config.json formats (Qwen3.5 and DeepSeek-V4.1).
#[derive(Deserialize)]
struct NestedConfigWrapper {
    #[serde(default)]
    model_type: Option<String>,
    text_config: serde_json::Value,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    quantization_config: Option<DeepseekV41QuantConfig>,
    #[serde(default)]
    image_token_id: Option<u32>,
}

fn default_max_seq_len() -> usize {
    2048
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_full_attention_interval() -> usize {
    4
}
fn default_conv_kernel_dim() -> usize {
    4
}
fn default_partial_rotary_factor() -> f32 {
    1.0
}
fn default_rope_theta_nested() -> f32 {
    10000.0
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 2048,
            num_heads: 32,
            num_kv_heads: 4,
            head_dim: 64,
            intermediate_size: 5632,
            num_layers: 22,
            max_seq_len: 2048,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: false,
            attention_bias: false,
            model_type: None,
            layer_types: None,
            full_attention_interval: 4,
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 4,
            attn_output_gate: false,
            rope_parameters: None,
            deepseek_v41: None,
        }
    }
}

/// Default runtime KV-cache / RoPE sequence cap when neither a desktop setting nor
/// `KLEARU_LLM_MAX_CONTEXT` overrides it.
pub const DEFAULT_RUNTIME_MAX_CONTEXT: usize = 8192;

static RUNTIME_MAX_CONTEXT_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

static VRAM_EXPERT_CACHE_MB_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Wired/VRAM expert cache quantization & precision tiering mode for DeepSeek-V4.1 host-offloaded MoE.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertCacheMode {
    /// Automatic selection: `Q2` on Apple Metal 3.2+ wired disk-offload, exact `MxFp4` otherwise.
    #[default]
    Auto,
    /// Exact native 4.25-bpw `MXFP4` (`18.8 MB/expert`).
    MxFp4,
    /// 2.25-bpw symmetric 2-bit `Q2_UE8M0` (`9.95 MB/expert`, ~1.89x wired capacity, `cos=0.941`).
    Q2,
    /// 1.85-bpw 1.58-bit ternary `T158_UE8M0` (`7.81 MiB/expert`, ~2.41x wired capacity, `cos=0.895`).
    T158,
    /// Mixed precision: boundary layers (`< 4` / `>= L-4`) & super-hot experts in `Q2`, warm middle layers in `T158`.
    Mixed,
}

impl ExpertCacheMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "mxfp4" | "fp4" | "exact" | "4bit" => Some(Self::MxFp4),
            "q2" | "q2_ue8m0" | "2bit" => Some(Self::Q2),
            "t158" | "t158_ue8m0" | "ternary" | "1.58" | "1.58bit" | "158" => Some(Self::T158),
            "mixed" | "hybrid" | "q2_t158" | "q2+t158" => Some(Self::Mixed),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::MxFp4 => "mxfp4",
            Self::Q2 => "q2",
            Self::T158 => "t158",
            Self::Mixed => "mixed",
        }
    }

    #[inline]
    fn to_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::MxFp4 => 1,
            Self::Q2 => 2,
            Self::T158 => 3,
            Self::Mixed => 4,
        }
    }

    #[inline]
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::MxFp4),
            2 => Some(Self::Q2),
            3 => Some(Self::T158),
            4 => Some(Self::Mixed),
            _ => None,
        }
    }
}

static DS41_EXPERT_CACHE_MODE_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);
// 0 = unset/auto, 1 = false, 2 = true
static DS41_S3FIFO_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static DS41_ADAPTIVE_K_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static DS41_ROUTER_PREFETCH_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);
// f32 bits; u32::MAX means unset
static DS41_COLD_SKIP_THRESH_OVERRIDE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);
static DS41_COLD_MIN_KEEP_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn ds41_sidecar_lock() -> &'static std::sync::RwLock<Option<std::path::PathBuf>> {
    static CELL: std::sync::OnceLock<std::sync::RwLock<Option<std::path::PathBuf>>> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| std::sync::RwLock::new(None))
}

fn ds41_mask_lock() -> &'static std::sync::RwLock<Option<std::path::PathBuf>> {
    static CELL: std::sync::OnceLock<std::sync::RwLock<Option<std::path::PathBuf>>> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| std::sync::RwLock::new(None))
}

/// Set a process-wide runtime max-context ceiling (`None` or `Some(0)` resets to env/default;
/// `Some(usize::MAX)` unlocks the model's full native `max_position_embeddings`).
pub fn set_runtime_max_context_override(tokens: Option<usize>) {
    RUNTIME_MAX_CONTEXT_OVERRIDE.store(tokens.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// Set a process-wide runtime MoE wired/VRAM expert LRU cache budget override in MiB
/// (`None` or `Some(0)` resets to `KLEARU_VRAM_EXPERT_CACHE_MB` env / auto device budget;
/// e.g. `Some(12_288)` for co-residency mode).
pub fn set_vram_expert_cache_mb_override(mb: Option<usize>) {
    VRAM_EXPERT_CACHE_MB_OVERRIDE.store(mb.unwrap_or(0), std::sync::atomic::Ordering::SeqCst);
}

/// Return the active runtime MoE expert cache budget override in MiB, if set.
pub fn vram_expert_cache_mb_override() -> Option<usize> {
    match VRAM_EXPERT_CACHE_MB_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        0 => None,
        v => Some(v),
    }
}

/// Set process-wide DeepSeek-V4.1 wired expert cache mode (`None` / `Some(Auto)` resets to env/auto).
pub fn set_ds41_expert_cache_mode_override(mode: Option<ExpertCacheMode>) {
    let code = mode.map_or(0, ExpertCacheMode::to_u8);
    DS41_EXPERT_CACHE_MODE_OVERRIDE.store(code, std::sync::atomic::Ordering::SeqCst);
}

pub fn ds41_expert_cache_mode_override() -> Option<ExpertCacheMode> {
    ExpertCacheMode::from_u8(DS41_EXPERT_CACHE_MODE_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst))
}

/// Set process-wide DeepSeek-V4.1 S3-FIFO probation admission pool toggle (`None` = env/default).
pub fn set_ds41_s3fifo_override(enabled: Option<bool>) {
    let code = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    DS41_S3FIFO_OVERRIDE.store(code, std::sync::atomic::Ordering::SeqCst);
}

pub fn ds41_s3fifo_override() -> Option<bool> {
    match DS41_S3FIFO_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Set process-wide DeepSeek-V4.1 adaptive speculative draft length `K` toggle (`None` = env/default).
pub fn set_ds41_adaptive_k_override(enabled: Option<bool>) {
    let code = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    DS41_ADAPTIVE_K_OVERRIDE.store(code, std::sync::atomic::Ordering::SeqCst);
}

pub fn ds41_adaptive_k_override() -> Option<bool> {
    match DS41_ADAPTIVE_K_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Set process-wide DeepSeek-V4.1 Layer-(L+1) router-ahead async NVMe prefetch toggle (`None` = env/default).
pub fn set_ds41_router_prefetch_override(enabled: Option<bool>) {
    let code = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    DS41_ROUTER_PREFETCH_OVERRIDE.store(code, std::sync::atomic::Ordering::SeqCst);
}

pub fn ds41_router_prefetch_override() -> Option<bool> {
    match DS41_ROUTER_PREFETCH_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Set process-wide DeepSeek-V4.1 cold-miss weight-thresholded skip (`None` = env/default; `Some(0.0)` = disabled).
pub fn set_ds41_cold_skip_thresh_override(thresh: Option<f32>) {
    let bits = match thresh {
        Some(v) if v.is_finite() => v.clamp(0.0, 0.45).to_bits(),
        _ => u32::MAX,
    };
    DS41_COLD_SKIP_THRESH_OVERRIDE.store(bits, std::sync::atomic::Ordering::SeqCst);
}

pub fn ds41_cold_skip_thresh_override() -> Option<f32> {
    let bits = DS41_COLD_SKIP_THRESH_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst);
    if bits == u32::MAX {
        None
    } else {
        Some(f32::from_bits(bits))
    }
}

/// Set minimum routed experts kept per token when cold-miss skipping is enabled (`None` or `Some(0)` = env/default `3`).
pub fn set_ds41_cold_min_keep_override(min_keep: Option<usize>) {
    DS41_COLD_MIN_KEEP_OVERRIDE.store(min_keep.unwrap_or(0), std::sync::atomic::Ordering::SeqCst);
}

pub fn ds41_cold_min_keep_override() -> Option<usize> {
    match DS41_COLD_MIN_KEEP_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        0 => None,
        v => Some(v),
    }
}

/// Set optional pre-packed `.kdsx` expert sidecar path override (`None` = env `KLEARU_DS41_EXPERT_SIDECAR`).
pub fn set_ds41_expert_sidecar_override(path: Option<std::path::PathBuf>) {
    if let Ok(mut g) = ds41_sidecar_lock().write() {
        *g = path;
    }
}

pub fn ds41_expert_sidecar_override() -> Option<std::path::PathBuf> {
    ds41_sidecar_lock().read().ok().and_then(|g| g.clone())
}

/// Set optional runtime domain-specialized `ExpertPruneMask` JSON path override (`None` = env `KLEARU_DS41_EXPERT_MASK`).
pub fn set_ds41_expert_mask_override(path: Option<std::path::PathBuf>) {
    if let Ok(mut g) = ds41_mask_lock().write() {
        *g = path;
    }
}

pub fn ds41_expert_mask_override() -> Option<std::path::PathBuf> {
    ds41_mask_lock().read().ok().and_then(|g| g.clone())
}

/// Resolve the active runtime KV-cache / RoPE sequence cap (Desktop override ->
/// `KLEARU_LLM_MAX_CONTEXT` env -> `DEFAULT_RUNTIME_MAX_CONTEXT`).
pub fn runtime_max_context_cap() -> usize {
    let ov = RUNTIME_MAX_CONTEXT_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if ov > 0 {
        return ov;
    }
    if let Ok(raw) = std::env::var("KLEARU_LLM_MAX_CONTEXT") {
        let trimmed = raw.trim().to_ascii_lowercase();
        if matches!(trimmed.as_str(), "max" | "model" | "full" | "unlimited") {
            return usize::MAX;
        }
        if let Ok(v) = trimmed.parse::<usize>() {
            if v >= 256 {
                return v;
            }
        }
    }
    DEFAULT_RUNTIME_MAX_CONTEXT
}

fn strip_null_fields(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                if !v.is_null() {
                    out.insert(k.clone(), v.clone());
                }
            }
            serde_json::Value::Object(out)
        }
        other => other.clone(),
    }
}

fn json_usize(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<usize> {
    let v = obj.get(key)?;
    v.as_u64()
        .map(|n| n as usize)
        .or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as usize))
}

fn json_f32(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<f32> {
    obj.get(key)?.as_f64().map(|f| f as f32)
}

fn json_usize_vec(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<Vec<usize>> {
    let arr = obj.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(n) = item.as_u64() {
            out.push(n as usize);
        } else if let Some(f) = item.as_f64() {
            if f >= 0.0 {
                out.push(f.round() as usize);
            }
        }
    }
    Some(out)
}

impl DeepseekV41Config {
    /// Resilient parser that strips `null` JSON fields and falls back to per-field
    /// extraction so a single unexpected or null HuggingFace field never silently wipes
    /// `compress_ratios`, `kv_source_layer_ids`, or `engram_layer_ids` to empty defaults.
    pub fn from_json_resilient(val: &serde_json::Value) -> Self {
        let cleaned = strip_null_fields(val);
        if let Ok(ds) = serde_json::from_value::<Self>(cleaned.clone()) {
            return ds;
        }
        let mut ds = Self::default();
        let Some(obj) = cleaned.as_object() else {
            return ds;
        };
        if let Some(v) = json_usize(obj, "moe_intermediate_size") { ds.moe_intermediate_size = v; }
        if let Some(v) = json_usize(obj, "qk_rope_head_dim") { ds.qk_rope_head_dim = v; }
        if let Some(v) = json_usize(obj, "q_lora_rank") { ds.q_lora_rank = v; }
        if let Some(v) = json_usize(obj, "kv_lora_rank") { ds.kv_lora_rank = v; }
        if let Some(v) = json_usize(obj, "o_lora_rank") { ds.o_lora_rank = v; }
        if let Some(v) = json_usize(obj, "o_groups") { ds.o_groups = v; }
        if let Some(v) = json_f32(obj, "swiglu_limit") { ds.swiglu_limit = v; }
        if let Some(v) = json_usize(obj, "n_routed_experts").or_else(|| json_usize(obj, "num_local_experts")) {
            ds.n_routed_experts = v;
        }
        if let Some(v) = json_usize(obj, "num_experts_per_tok") { ds.num_experts_per_tok = v; }
        if let Some(v) = json_usize(obj, "n_shared_experts") { ds.n_shared_experts = v; }
        if let Some(v) = json_f32(obj, "routed_scaling_factor") { ds.routed_scaling_factor = v; }
        if let Some(s) = obj.get("scoring_func").and_then(|v| v.as_str()) {
            ds.scoring_func = s.to_string();
        }
        if let Some(b) = obj.get("norm_topk_prob").and_then(|v| v.as_bool()) {
            ds.norm_topk_prob = b;
        }
        if let Some(v) = json_usize(obj, "n_group") { ds.n_group = v; }
        if let Some(v) = json_usize(obj, "topk_group") { ds.topk_group = v; }
        if let Some(v) = json_usize(obj, "first_k_dense_replace") { ds.first_k_dense_replace = v; }
        if let Some(v) = json_usize(obj, "hc_mult") { ds.hc_mult = v; }
        if let Some(v) = json_usize(obj, "hc_sinkhorn_iters") { ds.hc_sinkhorn_iters = v; }
        if let Some(v) = json_f32(obj, "hc_eps") { ds.hc_eps = v; }
        if let Some(v) = json_usize(obj, "sliding_window") { ds.sliding_window = v; }
        if let Some(v) = json_f32(obj, "compress_rope_theta") { ds.compress_rope_theta = v; }
        if let Some(rs_val) = obj.get("rope_scaling") {
            if let Ok(rs) = serde_json::from_value::<DeepseekRopeScalingConfig>(strip_null_fields(rs_val)) {
                ds.rope_scaling = Some(rs);
            }
        }
        if let Some(v) = json_usize(obj, "index_topk") { ds.index_topk = v; }
        if let Some(v) = json_usize(obj, "index_n_heads") { ds.index_n_heads = v; }
        if let Some(v) = json_usize(obj, "index_head_dim") { ds.index_head_dim = v; }
        if let Some(v) = json_usize(obj, "candidate_source_layer_id")
            .or_else(|| json_usize(obj, "candidate_source_layer"))
        {
            ds.candidate_source_layer_id = Some(v);
        }
        if let Some(v) = json_usize(obj, "candidate_topk_blocks") { ds.candidate_topk_blocks = v; }
        if let Some(v) = json_usize(obj, "candidate_block_size") { ds.candidate_block_size = v; }
        if let Some(v) = json_usize_vec(obj, "compress_ratios") { ds.compress_ratios = v; }
        if let Some(v) = json_usize_vec(obj, "kv_source_layer_ids") { ds.kv_source_layer_ids = v; }
        if let Some(v) = json_usize_vec(obj, "index_source_layer_ids") { ds.index_source_layer_ids = v; }
        if let Some(v) = json_usize_vec(obj, "engram_layer_ids") { ds.engram_layer_ids = v; }
        if let Some(v) = json_usize_vec(obj, "engram_num_embeddings") { ds.engram_num_embeddings = v; }
        if let Some(v) = json_usize(obj, "engram_max_ngram_size") { ds.engram_max_ngram_size = v; }
        if let Some(v) = json_usize(obj, "engram_vocab_size") { ds.engram_vocab_size = v; }
        if let Some(v) = json_usize(obj, "engram_n_heads_per_ngram")
            .or_else(|| json_usize(obj, "engram_n_heads"))
        {
            ds.engram_n_heads_per_ngram = v;
        }
        if let Some(v) = json_usize(obj, "engram_embed_dim")
            .or_else(|| json_usize(obj, "engram_head_dim"))
        {
            ds.engram_embed_dim = v;
        }
        if let Some(v) = json_usize(obj, "engram_pad_token_id")
            .or_else(|| json_usize(obj, "engram_pad_id"))
        {
            ds.engram_pad_token_id = v as u32;
        }
        if let Some(v) = json_usize(obj, "engram_compressed_vocab_size") {
            ds.engram_compressed_vocab_size = v;
        }
        if let Some(v) = json_f32(obj, "engram_clamp_value") { ds.engram_clamp_value = v; }
        if let Some(v) = json_usize(obj, "image_token_id") { ds.image_token_id = v as u32; }
        if let Some(v) = json_usize(obj, "num_nextn_predict_layers") { ds.num_nextn_predict_layers = v; }
        if let Some(v) = json_usize(obj, "dspark_block_size") { ds.dspark_block_size = v; }
        if let Some(v) = json_usize(obj, "dspark_noise_token_id") { ds.dspark_noise_token_id = v as u32; }
        if let Some(v) = json_usize_vec(obj, "dspark_target_layer_ids") { ds.dspark_target_layer_ids = v; }
        if let Some(v) = json_usize(obj, "dspark_markov_rank") { ds.dspark_markov_rank = v; }
        if let Some(v) = json_usize(obj, "dspark_n_routed_experts") { ds.dspark_n_routed_experts = v; }
        if let Some(v) = json_usize(obj, "dspark_num_experts_per_tok") { ds.dspark_num_experts_per_tok = v; }
        ds
    }
}

impl LlmConfig {
    /// Effective runtime sequence capacity for KV-cache & RoPE allocation:
    /// `self.max_seq_len.min(runtime_max_context_cap()).max(1)`.
    #[inline]
    pub fn runtime_max_seq_len(&self) -> usize {
        self.max_seq_len.min(runtime_max_context_cap()).max(1)
    }

    /// Load config from a HuggingFace `config.json` string.
    pub fn from_hf_config(json: &str) -> Result<Self> {
        let root_val: serde_json::Value = serde_json::from_str(json).map_err(LlmError::Json)?;
        let root_has_ds41_arch = root_val
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                arr.iter().any(|a| {
                    a.as_str().is_some_and(|s| {
                        let lo = s.to_ascii_lowercase();
                        lo.starts_with("deepseekv41") || lo.starts_with("deepseek_v41")
                    })
                })
            });

        // Try flat config first (LLaMA-family / flat DeepSeek-V4.1 text config).
        let flat_cleaned = strip_null_fields(&root_val);
        let flat_result: std::result::Result<LlmConfig, _> =
            serde_json::from_value(flat_cleaned);

        let (mut config, raw_text_val, top_quant, top_model_type, top_image_tok) = match flat_result {
            Ok(cfg) if cfg.vocab_size > 0 && cfg.hidden_size > 0 => {
                let top_quant = root_val
                    .get("quantization_config")
                    .and_then(|v| {
                        serde_json::from_value::<DeepseekV41QuantConfig>(strip_null_fields(v)).ok()
                    });
                let top_mt = root_val
                    .get("model_type")
                    .and_then(|v| v.as_str())
                    .map(String::from);
                let top_img = root_val
                    .get("image_token_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32);
                (cfg, root_val, top_quant, top_mt, top_img)
            }
            _ => {
                // Nested multimodal format (Qwen3.5 & DeepSeek-V4.1): { "text_config": { ... } }
                let wrapper: NestedConfigWrapper =
                    serde_json::from_value(strip_null_fields(&root_val)).map_err(LlmError::Json)?;
                let mut cfg: LlmConfig =
                    serde_json::from_value(strip_null_fields(&wrapper.text_config))
                        .map_err(LlmError::Json)?;
                if !cfg.tie_word_embeddings && wrapper.tie_word_embeddings {
                    cfg.tie_word_embeddings = wrapper.tie_word_embeddings;
                }
                if cfg.model_type.is_none() {
                    cfg.model_type = wrapper.model_type.clone();
                }
                (
                    cfg,
                    wrapper.text_config,
                    wrapper.quantization_config,
                    wrapper.model_type,
                    wrapper.image_token_id,
                )
            }
        };

        // Detect & hydrate DeepSeek-V4.1 configuration fields cleanly.
        let is_ds41 = root_has_ds41_arch
            || config
                .model_type
                .as_deref()
                .is_some_and(|t| t.starts_with("deepseek_v41"))
            || top_model_type
                .as_deref()
                .is_some_and(|t| t.starts_with("deepseek_v41"));
        if is_ds41 {
            let mut ds = config
                .deepseek_v41
                .take()
                .unwrap_or_else(|| DeepseekV41Config::from_json_resilient(&raw_text_val));
            if ds.quantization.is_none() {
                ds.quantization = top_quant.or_else(|| {
                    raw_text_val.get("quantization_config").and_then(|v| {
                        serde_json::from_value::<DeepseekV41QuantConfig>(strip_null_fields(v)).ok()
                    })
                });
            }
            if let Some(img_id) = top_image_tok {
                ds.image_token_id = img_id;
            }
            if config.intermediate_size == 0 {
                config.intermediate_size = ds.moe_intermediate_size.max(1);
            }
            if config.max_seq_len == default_max_seq_len()
                && raw_text_val.get("max_position_embeddings").is_none()
            {
                config.max_seq_len = 1_048_576;
            }
            config.deepseek_v41 = Some(ds);
        }

        // Compute head_dim if not explicitly set
        if config.head_dim == 0 {
            if config.num_heads == 0 {
                return Err(LlmError::InvalidConfig("num_heads is 0".into()));
            }
            config.head_dim = config.hidden_size / config.num_heads;
        }

        // For Qwen3.5, pick up rope_theta from nested rope_parameters if available
        if let Some(ref rp) = config.rope_parameters {
            if config.rope_theta == default_rope_theta() && rp.rope_theta != default_rope_theta() {
                config.rope_theta = rp.rope_theta;
            }
        }

        config.validate()?;
        Ok(config)
    }

    /// Load config from a HuggingFace `config.json` file.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)?;
        Self::from_hf_config(&json)
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 {
            return Err(LlmError::InvalidConfig("hidden_size is 0".into()));
        }
        if self.num_heads == 0 {
            return Err(LlmError::InvalidConfig("num_heads is 0".into()));
        }
        if self.num_kv_heads == 0 {
            return Err(LlmError::InvalidConfig("num_kv_heads is 0".into()));
        }
        if self.head_dim == 0 {
            return Err(LlmError::InvalidConfig("head_dim is 0".into()));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(LlmError::InvalidConfig(format!(
                "num_heads ({}) must be divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            )));
        }
        // For Qwen3, Qwen3.5, and DeepSeek-V4.1, head_dim * num_heads differs from hidden_size
        // (e.g., Qwen3-0.6B: 128*16 = 2048 != 1024; DeepSeek-V4.1: 512*64 = 32768 != 5120).
        if !self.is_qwen3()
            && !self.is_qwen35()
            && !self.is_deepseek_v41()
            && self.head_dim * self.num_heads != self.hidden_size
        {
            return Err(LlmError::InvalidConfig(format!(
                "head_dim ({}) * num_heads ({}) != hidden_size ({})",
                self.head_dim, self.num_heads, self.hidden_size
            )));
        }
        if let Some(ref lt) = self.layer_types {
            if lt.len() != self.num_layers {
                return Err(LlmError::InvalidConfig(format!(
                    "layer_types length ({}) != num_layers ({})",
                    lt.len(),
                    self.num_layers
                )));
            }
        }
        Ok(())
    }

    /// Number of query heads sharing each KV head.
    pub fn gqa_group_size(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    /// Whether this is a Qwen2 / Qwen2.5-family model (`model_type` starts with `"qwen2"`).
    pub fn is_qwen2(&self) -> bool {
        self.model_type
            .as_deref()
            .is_some_and(|t| t.starts_with("qwen2"))
    }

    /// Whether this is a Qwen3-family model (excluding Qwen3.5).
    ///
    /// Matches `"qwen3"` or `"qwen3_*"` variants other than `"qwen3_5*"`.
    pub fn is_qwen3(&self) -> bool {
        self.model_type
            .as_deref()
            .is_some_and(|t| (t == "qwen3" || t.starts_with("qwen3_")) && !t.starts_with("qwen3_5"))
    }

    /// Whether this is a Qwen3.5-family model.
    pub fn is_qwen35(&self) -> bool {
        self.model_type
            .as_deref()
            .is_some_and(|t| t.starts_with("qwen3_5"))
    }

    /// Whether this model belongs to the Qwen family (Qwen2 / Qwen2.5, Qwen3, or Qwen3.5).
    pub fn is_qwen_family(&self) -> bool {
        self.is_qwen2() || self.is_qwen3() || self.is_qwen35()
    }

    /// Whether this model is a DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`) architecture.
    pub fn is_deepseek_v41(&self) -> bool {
        self.deepseek_v41.is_some()
            || self
                .model_type
                .as_deref()
                .is_some_and(|t| t.starts_with("deepseek_v41"))
    }

    /// Borrow DeepSeek-V4.1 architecture config when present.
    pub fn deepseek_v41(&self) -> Option<&DeepseekV41Config> {
        self.deepseek_v41.as_ref()
    }

    /// Resolve the static CSA2 attention layer mode for `layer_idx` per DeepSeek-V4.1's
    /// official `config.json` rules (`compress_ratios`, `kv_source_layer_ids`, `index_source_layer_ids`).
    pub fn csa2_layer_mode(&self, layer_idx: usize) -> Csa2LayerMode {
        let Some(ref ds) = self.deepseek_v41 else {
            return Csa2LayerMode::Full;
        };
        if ds.compress_ratios.get(layer_idx).copied() == Some(0) {
            return Csa2LayerMode::SlidingWindow;
        }
        if ds.kv_source_layer_ids.is_empty() && ds.index_source_layer_ids.is_empty() {
            return Csa2LayerMode::Full;
        }
        if ds.kv_source_layer_ids.contains(&layer_idx) {
            Csa2LayerMode::Full
        } else if ds.index_source_layer_ids.contains(&layer_idx) {
            Csa2LayerMode::Reindex
        } else {
            Csa2LayerMode::Reuse
        }
    }

    /// Whether per-head Q/K RMSNorm uses `(1.0 + weight)` one-plus scaling.
    ///
    /// Returns `true` ONLY for Qwen3.5 (`is_qwen35()`). Qwen3 (`is_qwen3()`) uses
    /// standard `RMSNorm` (`x / rms * weight`).
    pub fn qk_norm_one_plus(&self) -> bool {
        self.is_qwen35()
    }

    /// Get the layer type for a given layer index.
    pub fn layer_type(&self, idx: usize) -> LayerType {
        if let Some(ref lt) = self.layer_types {
            if idx < lt.len() {
                return match lt[idx].as_str() {
                    "linear_attention" => LayerType::LinearAttention,
                    _ => LayerType::FullAttention,
                };
            }
        }
        LayerType::FullAttention
    }

    /// The fraction of head_dim to which RoPE is applied (1.0 = full).
    pub fn partial_rotary_factor(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map_or(1.0, |rp| rp.partial_rotary_factor)
    }

    /// The rotary embedding dimension (head_dim * partial_rotary_factor, rounded to even).
    pub fn rotary_dim(&self) -> usize {
        let raw = (self.head_dim as f32 * self.partial_rotary_factor()) as usize;
        // Must be even for RoPE pairs
        raw & !1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = LlmConfig::default();
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 2048);
        assert_eq!(config.gqa_group_size(), 8);
        config.validate().unwrap();
    }

    #[test]
    fn test_from_hf_json() {
        let json = r#"{
            "vocab_size": 32000,
            "hidden_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "intermediate_size": 5632,
            "num_hidden_layers": 22,
            "max_position_embeddings": 2048,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false
        }"#;
        let config = LlmConfig::from_hf_config(json).unwrap();
        assert_eq!(config.num_heads, 32);
        assert_eq!(config.num_kv_heads, 4);
        assert_eq!(config.head_dim, 64);
        assert_eq!(config.num_layers, 22);
        assert!(!config.is_qwen35());
    }

    #[test]
    fn test_invalid_gqa() {
        let json = r#"{
            "vocab_size": 32000,
            "hidden_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 5,
            "intermediate_size": 5632,
            "num_hidden_layers": 22
        }"#;
        assert!(LlmConfig::from_hf_config(json).is_err());
    }

    #[test]
    fn test_roundtrip_serde() {
        let config = LlmConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        let _: serde_json::Value = serde_json::from_str(&json).unwrap();
    }

    #[test]
    fn test_qwen35_nested_config() {
        let json = r#"{
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "intermediate_size": 3584,
                "num_hidden_layers": 24,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "attn_output_gate": true,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000
                }
            }
        }"#;
        let config = LlmConfig::from_hf_config(json).unwrap();
        assert!(config.is_qwen35());
        assert_eq!(config.vocab_size, 248320);
        assert_eq!(config.hidden_size, 1024);
        assert_eq!(config.num_heads, 8);
        assert_eq!(config.num_kv_heads, 2);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.num_layers, 24);
        assert!(config.tie_word_embeddings);
        assert!(config.attn_output_gate);
        assert_eq!(config.linear_num_key_heads, 16);
        assert_eq!(config.linear_key_head_dim, 128);
        assert_eq!(config.layer_type(0), LayerType::LinearAttention);
        assert_eq!(config.layer_type(3), LayerType::FullAttention);
        assert_eq!(config.layer_type(23), LayerType::FullAttention);
        assert_eq!(config.partial_rotary_factor(), 0.25);
        assert_eq!(config.rotary_dim(), 64); // 256 * 0.25 = 64
        assert_eq!(config.rope_theta, 10000000.0);
    }

    #[test]
    fn test_layer_type_default() {
        let config = LlmConfig::default();
        assert_eq!(config.layer_type(0), LayerType::FullAttention);
        assert_eq!(config.layer_type(100), LayerType::FullAttention);
    }

    #[test]
    fn test_qwen2_and_qwen3_family_helpers() {
        // Qwen2 / Qwen2.5 config (no explicit head_dim -> computed as hidden_size / num_heads)
        let qwen2_json = r#"{
            "model_type": "qwen2",
            "vocab_size": 151936,
            "hidden_size": 896,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "intermediate_size": 4864,
            "num_hidden_layers": 24,
            "max_position_embeddings": 32768,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true
        }"#;
        let q2 = LlmConfig::from_hf_config(qwen2_json).unwrap();
        assert!(q2.is_qwen2());
        assert!(!q2.is_qwen3());
        assert!(!q2.is_qwen35());
        assert!(q2.is_qwen_family());
        assert!(!q2.qk_norm_one_plus());
        assert_eq!(q2.head_dim, 64);

        // Qwen3-0.6B config: head_dim * num_heads (128 * 16 = 2048) != hidden_size (1024)
        let qwen3_json = r#"{
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "max_position_embeddings": 40960,
            "rope_theta": 1000000,
            "rms_norm_eps": 1e-6,
            "attention_bias": false,
            "tie_word_embeddings": true
        }"#;
        let q3 = LlmConfig::from_hf_config(qwen3_json).unwrap();
        assert!(!q3.is_qwen2());
        assert!(q3.is_qwen3());
        assert!(!q3.is_qwen35());
        assert!(q3.is_qwen_family());
        assert!(!q3.qk_norm_one_plus());
        assert_eq!(q3.head_dim, 128);
        assert_eq!(q3.head_dim * q3.num_heads, 2048);

        // Qwen3.5 must NOT match is_qwen3() and MUST have qk_norm_one_plus() == true
        let q35 = LlmConfig {
            model_type: Some("qwen3_5_text".to_string()),
            ..LlmConfig::default()
        };
        assert!(!q35.is_qwen2());
        assert!(!q35.is_qwen3());
        assert!(q35.is_qwen35());
        assert!(q35.is_qwen_family());
        assert!(q35.qk_norm_one_plus());

        // LLaMA must NOT match any Qwen helper
        let llama = LlmConfig {
            model_type: Some("llama".to_string()),
            ..LlmConfig::default()
        };
        assert!(!llama.is_qwen2());
        assert!(!llama.is_qwen3());
        assert!(!llama.is_qwen35());
        assert!(!llama.is_qwen_family());
        assert!(!llama.qk_norm_one_plus());
        assert!(!llama.is_deepseek_v41());
    }

    #[test]
    fn test_deepseek_v41_official_config_parsing() {
        let json = r#"{
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "dtype": "bfloat16",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 129264,
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "moe_intermediate_size": 2304,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "hidden_act": "silu",
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "n_routed_experts": 384,
                "num_experts_per_tok": 6,
                "n_shared_experts": 1,
                "routed_scaling_factor": 1.5,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "sliding_window": 128,
                "index_topk": 512,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "compress_ratios": [0, 0, 1, 1, 1, 1],
                "kv_source_layer_ids": [2],
                "index_source_layer_ids": [4],
                "engram_layer_ids": [1, 14]
            }
        }"#;
        let cfg = LlmConfig::from_hf_config(json).unwrap();
        assert!(cfg.is_deepseek_v41());
        assert_eq!(cfg.vocab_size, 129280);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(cfg.num_heads, 64);
        assert_eq!(cfg.num_kv_heads, 1);
        assert_eq!(cfg.head_dim, 512);
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.intermediate_size, 2304);
        let ds = cfg.deepseek_v41().unwrap();
        assert_eq!(ds.n_routed_experts, 384);
        assert_eq!(ds.num_experts_per_tok, 6);
        assert_eq!(ds.hc_mult, 4);
        assert_eq!(ds.o_groups, 8);
        assert_eq!(ds.o_lora_rank, 1024);
        assert_eq!(ds.engram_layer_ids, vec![1, 14]);
        assert_eq!(ds.image_token_id, 129264);
        let q = ds.quantization.as_ref().unwrap();
        assert_eq!(q.weight_block_size, [32, 32]);
        assert_eq!(q.scale_fmt, "ue8m0");
        assert_eq!(q.expert_dtype, "fp4");
        assert_eq!(cfg.csa2_layer_mode(0), Csa2LayerMode::SlidingWindow);
        assert_eq!(cfg.csa2_layer_mode(1), Csa2LayerMode::SlidingWindow);
        assert_eq!(cfg.csa2_layer_mode(2), Csa2LayerMode::Full);
        assert_eq!(cfg.csa2_layer_mode(3), Csa2LayerMode::Reuse);
        assert_eq!(cfg.csa2_layer_mode(4), Csa2LayerMode::Reindex);
    }

    #[test]
    fn test_deepseek_v41_config_resilient_to_null_and_float_fields() {
        let json = r#"{
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "kv_lora_rank": null,
                "first_k_dense_replace": null,
                "engram_embed_dim": null,
                "scoring_func": null,
                "compress_ratios": [0.0, 0.0, 1.0, 1.0, 1.0],
                "kv_source_layer_ids": [2, 8, 14, 20],
                "index_source_layer_ids": [4, 10],
                "engram_layer_ids": [1, 14]
            }
        }"#;
        let cfg = LlmConfig::from_hf_config(json).unwrap();
        assert!(cfg.is_deepseek_v41());
        let ds = cfg.deepseek_v41().unwrap();
        assert_eq!(ds.kv_source_layer_ids, vec![2, 8, 14, 20]);
        assert_eq!(ds.index_source_layer_ids, vec![4, 10]);
        assert_eq!(ds.engram_layer_ids, vec![1, 14]);
        assert_eq!(cfg.csa2_layer_mode(0), Csa2LayerMode::SlidingWindow);
        assert_eq!(cfg.csa2_layer_mode(2), Csa2LayerMode::Full);
        assert_eq!(cfg.csa2_layer_mode(3), Csa2LayerMode::Reuse);
        assert_eq!(cfg.csa2_layer_mode(4), Csa2LayerMode::Reindex);
    }
}
